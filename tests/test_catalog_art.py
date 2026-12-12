"""Offline checks for the optional local Russian Wikipedia thumbnail cache."""
from email.message import Message
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import MagicMock, Mock, patch
from urllib.parse import parse_qs, urlsplit

from scripts import catalog_art as art


TITLE = "Мой фильм (фильм, 2007)"
TARGET = "ruwiki-train:356"
URL = "https://thumb.wikimedia.org/wikipedia/ru/thumb/a/ab/A_poster.jpg/250px-A_poster.jpg?utm_source=ru.wikipedia.org"


def article(lead="{{Фильм\n | Изображение = a poster.jpg\n}}", **changes):
    page = dict(pageid=1, ns=0, title=TITLE, pageprops={"wikibase_item": "Q42"},
                templates=[{"title": "Шаблон:Фильм"}], pageimage="A_poster.jpg",
                revisions=[{"slots": {"main": {"content": lead}}}], thumbnail={"source": URL})
    return page | changes


def response(status, data, delay=None):
    item = MagicMock(status=status)
    item.__enter__.return_value = item
    item.headers = Message()
    item.headers["Content-Type"] = "image/jpeg"
    item.getheader.return_value = delay
    item.read.return_value = data
    return item


class CatalogueTests(unittest.TestCase):
    def test_only_the_locked_pilot_can_be_sent(self):
        with TemporaryDirectory() as tmp, patch.object(art, "PILOT", Path(tmp)):
            (Path(tmp) / "manifest.json").write_text('{"release_id":"private"}')
            with patch.object(art.Client, "get") as fetch, self.assertRaises(ValueError):
                art.build(Path(tmp))
            fetch.assert_not_called()

    def test_exact_titles_with_years_and_no_redirects(self):
        other = "Мой фильм (фильм, 1964)"
        items = {TARGET: TITLE, "ruwiki-train:14": other}
        query = parse_qs(urlsplit(art.query_url(items.values())).query)
        self.assertEqual(query["titles"], [TITLE + "|" + other])
        self.assertNotIn("redirects", query)
        self.assertEqual(query["rvsection"], ["0"])
        self.assertEqual(query["pilicense"], ["any"])
        with patch.object(art, "metadata", return_value=[article(), article(title="Мой фильм")]):
            self.assertEqual(dict(art.candidates(None, None, items)), {TITLE: URL, other: None})
        with patch.object(art, "metadata", return_value=[article(), article(pageid=2)]):
            self.assertIsNone(dict(art.candidates(None, None, items))[TITLE])

    def test_reject_ambiguous_titles_other_art_and_wrong_template(self):
        self.assertEqual(art.thumbnail(article()), URL)
        for page in [article(pageprops={"disambiguation": ""}), article(redirect=True),
                     article(missing=True), article(ns=1), article(templates=[]),
                     article(lead="{{Телесериал\n| Изображение = A poster.jpg\n}}"),
                     article(lead="{{Фильм\n| Изображение = A poster.jpg\n| Изображение = B.jpg\n}}"),
                     article(lead="{{Фильм\n<!--\n|Изображение = A poster.jpg\n-->\n}}"),
                     article(pageimage="Wrong.jpg"), article(thumbnail={}),
                     article(thumbnail={"source": URL.replace("250px-A_poster", "250px-Other")})]:
            with self.subTest(page=page):
                self.assertIsNone(art.thumbnail(page))

    def test_media_destinations_and_redirects(self):
        for url in [URL.replace("https:", "http:"), URL.replace(".org", ".org.example"),
                    URL.replace("thumb.", "user@thumb."), URL + "#fragment", "file:///tmp/test.jpg"]:
            with self.assertRaises(ValueError):
                art.Client().get(url)
        connection = MagicMock()
        connection.getresponse.return_value = response(302, b"")
        with patch.object(art, "HTTPSConnection", return_value=connection), self.assertRaises(ValueError):
            art.Client().get(URL)
        self.assertEqual(connection.request.call_count, 1)

    def test_retry_after_applies_before_requesting_again(self):
        connection = MagicMock()
        connection.getresponse.side_effect = [response(429, b"", "71"), response(200, b"ok")]
        with patch.object(art, "HTTPSConnection", return_value=connection), patch("builtins.print"), \
                patch.object(art.time, "monotonic", return_value=100), patch.object(art.time, "sleep") as pause:
            self.assertEqual(art.Client().get(URL), b"ok")
        pause.assert_called_with(71)

    def test_incomplete_batch_is_never_cached(self):
        with TemporaryDirectory() as tmp:
            client = Mock()
            client.get.return_value = b'{"continue":{},"query":{"pages":[]}}'
            with self.assertRaises(ValueError):
                art.metadata(client, Path(tmp), [TITLE])
            self.assertFalse(any(Path(tmp).iterdir()))


class FileTests(unittest.TestCase):
    def setUp(self):
        try:
            from PIL import Image
        except ImportError:
            self.skipTest("Optional Pillow dependency unavailable")
        stream = BytesIO()
        Image.new("RGB", (150, 210)).save(stream, "JPEG")
        self.jpeg = stream.getvalue()

    def test_only_complete_size_limited_jpegs(self):
        art.validate_jpeg(self.jpeg)
        for blob in (b"<html>", b"\xff\xd8\xffnot-an-image\xff\xd9", self.jpeg[:-20],
                     self.jpeg[:-2] + bytes(art.MAX_BYTES) + self.jpeg[-2:]):
            with self.assertRaises((ValueError, OSError)):
                art.validate_jpeg(blob)

    def test_resume_uses_cached_metadata_and_revalidates_hashes(self):
        raw = json.dumps({"batchcomplete": True, "query": {"pages": [article()]}}).encode()
        with TemporaryDirectory() as tmp, patch.object(art, "movies", return_value={TARGET: TITLE}), \
                patch.object(art.Client, "get", side_effect=[raw, self.jpeg, self.jpeg]) as fetch, \
                patch("builtins.print"):
            out = Path(tmp).resolve()
            refs = art.build(out)
            row = json.loads((out / "posters.jsonl").read_bytes())
            self.assertEqual(row, refs[TARGET])
            digest = sha256(self.jpeg).hexdigest()
            self.assertEqual(row["path"], f"images/356-{digest[:16]}.jpg")
            self.assertEqual(row["sha256"], digest)
            self.assertEqual(row["source_url"], URL)
            self.assertEqual(row["title"], TITLE)
            self.assertEqual(art.build(out), refs)
            self.assertEqual(fetch.call_count, 2)
            (out / row["path"]).write_bytes(b"corrupt")
            self.assertEqual(art.build(out), refs)
            fetch.assert_called_with(URL)
            self.assertEqual((out / row["path"]).read_bytes(), self.jpeg)
            with patch.object(art, "metadata", return_value=[article(redirect=True)]):
                self.assertEqual(art.build(out), {})
            self.assertEqual((out / "posters.jsonl").read_bytes(), b"")


if __name__ == "__main__":
    unittest.main()
