"""Use disposable images and an atomic local manifest. No models or network."""
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Lock
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from src.cover_art import CoverArt, Image
from src.server import Backend


@unittest.skipIf(Image is None, "Pillow unavailable")
class CoverArtTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        (self.root / "images").mkdir()
        self.manifest = self.root / "posters.jsonl"
        self.enterContext(patch("src.cover_art.POSTERS", self.manifest))
        self.clock = self.enterContext(patch("src.cover_art.monotonic", return_value=100.))
        self.search = SimpleNamespace(
            lexical=SimpleNamespace(size=2, group=lambda pos: pos),
            hit=lambda pos, score: dict(target_id=f"ruwiki-train:{pos}", title=f"Film {pos}",
                                        target_scope="movie", text="Plot"))

    def poster(self, index, size=(500, 1000), raw=None):
        if raw is None:
            data = BytesIO()
            image = Image.new("RGB", size, "orange")
            exif = Image.Exif()
            exif[270] = "private data"
            image.save(data, "JPEG", exif=exif, comment=b"private data")
            raw = data.getvalue()
        digest = sha256(raw).hexdigest()
        path = f"images/{index}-{digest[:16]}.jpg"
        (self.root / path).write_bytes(raw)
        return dict(target_id=f"ruwiki-train:{index}", title=f"Film {index}", source="ruwiki",
                    source_url="https://upload.wikimedia.org/wikipedia/ru/poster.jpg",
                    page_url=f"https://ru.wikipedia.org/wiki/Film_{index}", sha256=digest, path=path)

    def publish(self, *rows):
        temp = self.manifest.with_suffix(".tmp")
        temp.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
        temp.replace(self.manifest)

    def pattern(self, quality=95, tint=0):
        image = Image.new("RGB", (192, 288))
        for i in range(12):
            for j in range(18):
                color = ((i * 47 + j * 29) % 206 + tint, (j * 73) % 256, (i * 51) % 256)
                image.paste(color, (i * 16, j * 16, (i + 1) * 16, (j + 1) * 16))
        data = BytesIO()
        image.save(data, "JPEG", quality=quality)
        return data.getvalue()

    def test_photos_never_mix_shows_duplicate_a_poster_or_return_changed_files(self):
        def art_file(i):
            data = self.pattern(tint=i)
            path = self.root / "images" / f"gallery-{i}.jpg"
            path.write_bytes(data)
            return path, sha256(data).hexdigest()

        one, two, three, unlisted = (art_file(i) for i in range(4))
        target = "tt0000001"
        shows = SimpleNamespace(images={target:one, "tt0000002":two})
        gallery = SimpleNamespace(stills={target:(two, three), "tt0000002":(two, three),
                                          "tt0000003":(unlisted, three)})
        clip = SimpleNamespace(previews={}, series_scenes=gallery, series_posters=shows)
        with patch("src.film_art.FilmArt.optional", return_value=None):
            art = CoverArt(self.search, clip)
        self.assertEqual(len(art), 2)
        self.assertEqual(len(set(art.photos(target))), 3)
        self.assertEqual(art.photos(target)[0], art.thumbnail(target))
        self.assertEqual(art.photos(target)[1:], art.photos("tt0000002"))
        self.assertFalse(art.photos("tt0000003"))
        self.assertFalse(art.photos("not a target"))
        two[0].write_bytes(unlisted[0].read_bytes())
        self.assertEqual(len(art.photos(target)), 2)
        self.assertFalse(art.photos("tt0000002"))
        three[0].unlink()
        three[0].symlink_to(unlisted[0])
        self.assertEqual(art.photos(target), (art.thumbnail(target),))
        one[0].unlink()
        self.assertFalse(art.photos(target))

    def test_existing_movie_previews_keep_their_order_and_expose_a_distinct_poster(self):
        def make(index):
            data = self.pattern(tint=index)
            path = self.root / f"{index}.jpg"
            path.write_bytes(data)
            return path, sha256(data).hexdigest()
        first, second = "tt1000001", "tt1000002"
        poster, backdrop = make(1), make(2)
        movies = SimpleNamespace(images={first:poster, second:poster},
                                 backdrops={first:backdrop, second:backdrop})
        clip = SimpleNamespace(previews={first:backdrop}, series_scenes=SimpleNamespace())
        with patch("src.film_art.FilmArt.optional", return_value=movies):
            art = CoverArt(self.search, clip)
        self.assertEqual(len(art.photos(first)), 2)
        self.assertEqual(art.photos(first), art.photos(second)[::-1])
        self.assertEqual(art.photos(first)[0], art.thumbnail(first))
        self.assertEqual(art.photos(second)[0], art.thumbnail(second))
        backdrop[0].unlink()
        self.assertEqual(art.photos(first), ())
        self.assertEqual(art.photos(second), (art.thumbnail(second),))

    def test_poster_copy_promotes_only_a_matching_frame(self):
        self.publish(self.poster(0, raw=self.pattern()))
        backend = Backend.__new__(Backend)
        backend.search, backend.search_lock, backend.corpus_mode = self.search, Lock(), "pilot"
        backend.local_clip = SimpleNamespace(previews={}, first={0: 0, 1: 1}, ref_groups=[],
                                             mode="clip+plots", top=lambda _: [self.search.hit(1, .2)])
        backend.cover_art = CoverArt(self.search, backend.local_clip)
        self.assertEqual(backend.cover_art.poster_copy_count, 1)
        first = backend.find_local("", [self.pattern(81)])["hits"][0]
        self.assertEqual(first["target_id"], "ruwiki-train:0")
        self.assertTrue(first["poster_copy"] and first["near_duplicate"] and first["reference"])
        other = self.pattern(81, tint=40)
        for frames in ([other], [self.pattern(81), other]):
            top = backend.find_local("", frames)["hits"][0]
            self.assertEqual(top["target_id"], "ruwiki-train:1")
            self.assertNotIn("poster_copy", top)

    def test_poster_copy_rejects_ambiguous_titles_and_file_replacement(self):
        first = self.poster(0, raw=self.pattern())
        second = self.poster(1, raw=self.pattern(90))
        self.publish(first, second)
        art = CoverArt(self.search, SimpleNamespace(previews={}))
        self.assertEqual(art.poster_copy_count, 2)
        self.assertIsNone(art.match_poster([self.pattern()]))
        self.publish(first)
        self.clock.return_value += 6
        self.assertEqual(art.match_poster([self.pattern()]), 0)
        (self.root / first["path"]).write_bytes(b"replaced")
        self.assertIsNone(art.match_poster([self.pattern()]))

    def test_solid_color_is_not_a_poster_copy(self):
        solid = self.poster(0)
        self.publish(solid, self.poster(1, raw=self.pattern()))
        art = CoverArt(self.search, SimpleNamespace(previews={}))
        self.assertEqual(art.poster_copy_count, 1)
        self.assertIsNone(art.match_poster([(self.root / solid["path"]).read_bytes()]))

    def test_poster_replacement_and_removal_without_restart(self):
        art = CoverArt(self.search, None)
        self.assertEqual(len(art), 0)
        first = self.poster(0)
        self.publish(first)
        self.clock.return_value += 6
        self.assertEqual(len(art), 1)
        data = art.thumbnail(first["target_id"])
        self.assertNotIn(b"private data", data)
        self.assertLessEqual(len(data), 256 * 1024)
        with Image.open(BytesIO(data)) as image:
            self.assertEqual((image.format, image.size), ("JPEG", (180, 360)))
            self.assertFalse(image.getexif())
        second = dict(self.poster(1), source_url="https://thumb.wikimedia.org/wikipedia/ru/p.jpg?utm_source=x")
        self.publish(first, second)
        self.assertEqual(len(art), 1)
        self.clock.return_value += 6
        self.assertEqual(len(art), 2)
        self.assertIs(data, art.thumbnail(first["target_id"]))
        self.assertTrue(art.thumbnail(second["target_id"]))
        self.publish(second)
        self.clock.return_value += 6
        self.assertIsNone(art.thumbnail(first["target_id"]))
        self.assertEqual(len(art), 1)

    def test_only_public_clip_previews_and_no_stale_thumbnail_after_file_change(self):
        row = self.poster(0, (1560, 780))
        path = self.root / row["path"]
        clip = SimpleNamespace(previews={"tt0000001": (path, row["sha256"])}, ref_groups=[1, 2])
        art = CoverArt(self.search, clip)
        self.assertEqual(len(art), 1)
        self.assertIsNone(art.thumbnail("tt0000002"))
        with Image.open(BytesIO(art.thumbnail("tt0000001"))) as image:
            self.assertEqual(image.size, (520, 260))
        path.write_bytes(b"replaced")
        self.assertIsNone(art.thumbnail("tt0000001"))

    def test_rejects_unverified_posters_and_symlinks(self):
        row = self.poster(0)
        bad = self.poster(1, raw=b"\xff\xd8\xffjunk\xff\xd9")
        unknown = self.poster(2)
        self.publish(bad, unknown, [], dict(row, title="Wrong title"), dict(row, source="private"),
                     dict(row, source_url="http://upload.wikimedia.org/not-https"),
                     dict(row, page_url="https://ru.wikipedia.org.invalid/wiki/Film_0"),
                     dict(row, source_url="https://upload.wikimedia.org.invalid/img.jpg"),
                     dict(row, path="../private.jpg"),
                     dict(row, sha256=row["sha256"][:16] + "0" * 48))
        self.assertEqual(len(CoverArt(self.search, None)), 0)
        self.publish(row)
        path = self.root / row["path"]
        other = path.rename(self.root / "private.jpg")
        path.symlink_to(other)
        self.assertEqual(len(CoverArt(self.search, None)), 0)
