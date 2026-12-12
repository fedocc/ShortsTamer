"""Use tiny synthetic JPEGs. No web access, user images or model weights."""
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Lock
from types import SimpleNamespace
from unittest import TestCase, skipIf
from unittest.mock import Mock, patch

from scripts import series_posters as source
from src.cover_art import CoverArt
from src.local_clip import ImageEncoder, LocalClip
from src.series_posters import SeriesPosters
from src.server import Backend

try:
    import numpy as np
    from PIL import Image
except ImportError:
    np = None


class PosterSourceTests(TestCase):
    def test_only_unique_targets_from_the_locked_public_list(self):
        rows = source.posters()
        self.assertGreater(len(rows), 2)
        self.assertEqual(len({r.target for r in rows}), len(rows))
        self.assertTrue(all(r.url.startswith(source.BASE_URL) for r in rows))
        self.assertEqual(len({r.digest for r in rows}), len(rows))

    def test_reject_changed_mapping_untrusted_url_and_duplicate_art(self):
        with TemporaryDirectory() as folder, patch.object(source.Client, "read", side_effect=AssertionError):
            manifest = Path(folder) / "posters.json"
            sample = list(source.selection())[:2]
            row = [sample[0], 42, "1/20.jpg", "a" * 64]
            for other in [[sample[1], 44, "../preview.jpg", "b"*64],
                          [sample[1], 42, "1/21.jpg", "b"*64],
                          [sample[1], 43, "1/21.jpg", "a"*64],
                          ["tt111111111111", 43, "1/22.jpg", "b"*64]]:
                raw = json.dumps({"rows": [row, other]}).encode()
                manifest.write_bytes(raw)
                with patch.object(source, "MANIFEST", manifest):
                    with self.assertRaises(ValueError):
                        source.posters()
                    with patch.object(source, "MANIFEST_SHA", sha256(raw).hexdigest()), self.assertRaises(ValueError):
                        source.posters()


@skipIf(np is None, "Install the local image search dependencies")
class PosterIndexTests(TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name).resolve()
        (self.folder / "images").mkdir()
        self.rows = []
        for i, colour in enumerate(("blue", "orange"), 1):
            buffer = BytesIO()
            Image.new("RGB", (110, 150), colour).save(buffer, "JPEG", comment=b"private metadata")
            data = buffer.getvalue()
            row = source.Poster(f"tt000000{i}", f"Show {i}", source.BASE_URL + f"1/{i}.jpg",
                                sha256(data).hexdigest())
            row.path(self.folder).write_bytes(data)
            self.rows.append(row)
        self.raw = np.eye(2, 512, dtype="<f4").tobytes()
        self.index = self.folder / "v1.f32"
        self.digest = self.folder / "v1.sha256"
        self.index.write_bytes(self.raw)
        self.digest.write_bytes(source.checksum(self.raw))
        mock = patch("src.series_posters.posters", return_value=self.rows)
        mock.start()
        self.addCleanup(mock.stop)
        self.catalogue = SeriesPosters.optional(self.folder)

    def test_identity_filters_and_number_of_competitors(self):
        model = self.catalogue
        self.assertIsNone(model.hint("movie:tt0000001"))
        self.assertIsNone(model.hint("series:tt0000003"))
        self.assertEqual(model.hint("series:tt0000001"), {
            "target_id":"tt0000001", "series_imdb_id":"tt0000001", "title":"Show 1"})
        for a,b,yes in [(.65,.60,True), (.59,.3,False), (.63,.62,False), (.66,.66,False),
                        (.52,.75,False), (np.nan,.5,False)]:
            vector = np.zeros(512)
            vector[:2] = [a,b]
            self.assertEqual(model.supports("series:tt0000001", vector), yes)
            self.assertFalse(model.supports("movie:tt0000001", vector))

    def test_cache_integrity_and_offline_operation(self):
        with patch.object(source, "FOLDER", self.folder), patch.object(source.Client, "read", side_effect=AssertionError):
            client = source.Client(self.folder)
            self.assertIsNotNone(source.obtain(client, self.rows[0], True))
            for raw in [self.raw[:-1], self.raw+b"!", bytes(len(self.raw))]:
                self.index.write_bytes(raw)
                self.digest.write_bytes(source.checksum(raw))
                self.assertIsNone(SeriesPosters.optional(self.folder))
            self.index.write_bytes(self.raw)
            self.assertIsNone(SeriesPosters.optional(self.folder))
            self.digest.write_bytes(source.checksum(self.raw))
            self.assertIsNotNone(SeriesPosters.optional(self.folder))
            path = self.rows[0].path(self.folder)
            second = self.folder / 'copy.jpg'
            path.rename(second)
            with self.assertRaises(ValueError):
                source.obtain(client, self.rows[0], True)
            self.assertIsNone(SeriesPosters.optional(self.folder))
            path.symlink_to(second)
            self.assertIsNone(SeriesPosters.optional(self.folder))

    def test_only_a_validated_show_poster_can_reach_the_client(self):
        row = dict(target_scope="movie", target_id="tt3333333", title="A film", text="Plot fragment.")
        query = {"key":"series:tt0000001", "clear":True, "poster":True, "hint":{"title":"Injected"}}
        hits = [dict(row, series_check=query), dict(row, target_id="tt4444444", series_check=query)]
        api = Backend.__new__(Backend)
        api.search = SimpleNamespace(lexical=SimpleNamespace(size=0))
        api.search_lock, api.corpus_mode = Lock(), "pilot"
        api.local_clip = SimpleNamespace(previews={}, first={}, ref_groups=[], series_posters=self.catalogue,
                                         mode='clip+plots', top=lambda _: hits)
        api.cover_art = CoverArt(api.search, api.local_clip)
        self.assertEqual(len(api.cover_art), 2)
        self.assertEqual(api.cover_art.poster_copy_count, 0)
        thumb = api.cover_art.thumbnail("tt0000001")
        self.assertNotIn(b"private metadata", thumb)
        one,two = api.find_local("", [b"img"])["hits"]
        self.assertNotIn("series_check", two)
        self.assertTrue(one["series_check"]["poster"])
        self.assertEqual(one["series_check"]["hint"]["title"], "Show 1")
        self.rows[0].path(self.folder).write_bytes(b"mismatch")
        self.assertIsNone(api.cover_art.thumbnail("tt0000001"))
        self.assertEqual(api.find_local("", [b"img"])["hits"][0]["series_check"],
                         {"key":"series:tt0000001","clear":True})
        hits[0]["near_duplicate"] = True
        self.assertNotIn("series_check", api.find_local("", [b"img"])["hits"][0])

    def test_portrait_padding_preserves_centre_crop_and_aspect(self):
        enc = ImageEncoder.__new__(ImageEncoder)
        enc.mean, enc.std = np.zeros(3, dtype='float32'), np.ones(3, dtype='float32')
        enc.output = "test"
        enc.vision = Mock()
        enc.vision.run.return_value = [np.ones((1,512),dtype='float32')]
        data = self.rows[0].path(self.folder).read_bytes()
        enc.encode(data)
        raw = enc.vision.run.call_args.args[1]["pixel_values"]
        enc.encode(data, padded=True)
        padded = enc.vision.run.call_args.args[1]["pixel_values"]
        self.assertEqual(raw.shape, (1,3,224,224))
        self.assertEqual(raw.shape,padded.shape)
        self.assertGreater(raw[0,2,112,0],.9)
        np.testing.assert_allclose(padded[0,:,112,0], 127/255, atol=.01)
        np.testing.assert_allclose(padded[0,:,112,112],raw[0,:,112,112],atol=.01)

    def test_no_extra_query_encoding_without_a_matching_title(self):
        clip = LocalClip.__new__(LocalClip)
        clip.index = np.ones((1,512))
        clip.refs = None
        clip.cached = Mock(return_value=np.eye(1,512)[0])
        clip.encode = Mock(return_value=np.eye(1,512)[0])
        clip.search = Mock()
        clip.search.lexical.group.return_value = 0
        clip.search.hit.side_effect = lambda pos, weight: {"pos":pos}
        clip.series_posters = self.catalogue
        clip.series_titles = Mock()
        clip.series_titles.vote.side_effect = [None, {"key":"series:tt3333333"}, {"key":"series:tt0000001"}]
        clip.top([b"x",b"y"])
        clip.top([b"x"])
        clip.top([b"x"])
        clip.encode.assert_not_called()
        self.assertTrue(clip.top([b"z"])[0]["series_check"]["poster"])
        clip.encode.assert_called_once_with(b"z", padded=True)
        clip.series_titles.vote.side_effect = [
            {"key":"series:tt0000002", "partial":True}, {"key":"series:tt0000001", "partial":True}]
        rejected = clip.top([b"z"])[0]
        self.assertNotIn("series_caution", rejected)
        self.assertNotIn("series_check", rejected)
        caution = clip.top([b"z"])[0]
        self.assertEqual(caution["series_caution"], "series:tt0000001")
        self.assertNotIn("series_check", caution)
