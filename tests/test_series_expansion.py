"""Verify new scene and show ownership, partition safety and atomic fallback."""
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase, skipIf
from unittest.mock import Mock, patch

from scripts import series_expansion as source
from scripts import series_posters as art
from scripts import series_scenes as base
from src import series_expansion as gallery
from src.series_posters import SeriesPosters
from src.series_scenes import SeriesScenes, title_support, context_leader, stills_for_display
from src.series_titles import SeriesTitles

try:
    import numpy as np
except ImportError:
    np = None


class SupplementTests(TestCase):
    def test_new_posters_must_belong_to_distinct_unambiguous_shows(self):
        labels = {"tt1234567":"Existing", "tt1234568":"Without poster"}
        existing = [["tt1234567", 7, "9/22.jpg", "a"*64]]
        valid = ["tt9876543", 9, "New title", "9/27.jpg", "b"*64]
        self.assertEqual(source.extra_covers([valid], existing, labels)[0],
                         art.Poster(valid[0], valid[2], art.BASE_URL + valid[3], valid[4], valid[1]))
        for i, bad in [(0, "tt1234568"), (0, "tt7654"), (1, 7), (1, True), (2, "<label>"),
                       (2, "with\nbreak"), (2, "spoof\u202e"), (2, " x"), (2, "Z"*121),
                       (3, "../9/27.jpg"), (3, "9/22.jpg"), (4, "a"*64), (4, "A"*64)]:
            row = valid.copy()
            row[i] = bad
            with self.subTest(field=i, bad=bad), self.assertRaises(ValueError):
                source.extra_covers([row], existing, labels)
        with self.assertRaises(ValueError):
            source.extra_covers([valid, valid], existing, labels)

    def test_supplement_never_uses_an_original_or_evaluation_image_for_retrieval(self):
        covers, rows = source.catalogue()
        original = base.catalogue() + list(base.prior.records("test"))
        self.assertTrue({k for k, _ in rows}.isdisjoint(k for k, _ in original))
        for name in ("source_url", "tvmaze_episode_id", "sha256"):
            self.assertTrue({r[name] for _, r in rows}.isdisjoint(r[name] for _, r in original))
        self.assertEqual(len(covers), 57)
        self.assertEqual(len(set(p.target for p in covers)), len(covers))
        self.assertTrue({p.target for p in covers}.isdisjoint(base.selection()))
        self.assertTrue({p.digest for p in covers}.isdisjoint(r["sha256"] for _, r in rows))
        self.assertEqual(len({k for k, _ in base.references(rows)}), 154)
        self.assertEqual(Counter(r["split"] for _, r in rows), dict(ref=1806, dev=452, test=452))

    def test_checksum_version_and_previous_test_rows_block_cross_split_contamination(self):
        obj = json.loads(source.MANIFEST.read_bytes())
        with TemporaryDirectory() as tmp, patch.object(art.Client, "read", side_effect=AssertionError):
            path = Path(tmp) / "manifest.json"
            for mode in ("hash", "base", "version", "old test", "poster", "old show"):
                altered = json.loads(json.dumps(obj))
                if mode == "base":
                    altered["base_manifest_sha256"] = "0"*64
                if mode == "version":
                    altered["version"] = 1
                if mode == "old test":
                    altered["rows"][0][5] = next(base.prior.records("test"))[1]["sha256"]
                if mode == "poster":
                    altered["rows"][0][5] = altered["posters"][0][4]
                if mode == "old show":
                    altered["rows"][0][1] = 0
                raw = json.dumps(altered).encode()
                path.write_bytes(raw)
                expected = source.MANIFEST_SHA if mode == "hash" else sha256(raw).hexdigest()
                with (self.subTest(mode), patch.object(source, "MANIFEST", path),
                      patch.object(source, "MANIFEST_SHA", expected), self.assertRaises(ValueError)):
                    source.catalogue()


@skipIf(np is None, "Install NumPy for local index tests")
class CrossCheckTests(TestCase):
    def test_still_selection_balances_similarity_and_diversity_without_using_evaluation_data(self):
        keys = ["series:tt0000001"] * 3 + ["series:tt0000002"] * 3
        rows = [(k, {"sha256":str(i)*64, "split":"ref"}) for i, k in enumerate(keys)]
        groups = [np.arange(3), np.arange(3, 6)]
        centers = np.array([[1., 0.], [-1., 0.]])
        vectors = np.array([[.9, .436], [.89, .456], [.8, -.6], [-.91, .42], [-.9, .43], [-.85, -.52]])
        def pictures():
            return stills_for_display(keys, rows, groups, centers, vectors)
        choices = pictures()
        self.assertEqual(choices, pictures())
        self.assertEqual([digest for _, digest in choices["tt0000001"]], ["0"*64, "2"*64])
        self.assertEqual([digest for _, digest in choices["tt0000002"]], ["3"*64, "5"*64])
        for split in ("test", "dev", "outside"):
            rows[1][1]["split"] = split
            with self.assertRaises(ValueError):
                pictures()
        rows[1][1]["split"] = "ref"
        rows[1] = (keys[3], rows[1][1])
        with self.assertRaises(ValueError):
            pictures()
        rows[1] = (keys[1], rows[1][1])
        rows[1][1]["sha256"] = "../bad.jpg"
        with self.assertRaises(ValueError):
            pictures()

    def test_title_support_needs_a_unique_pictured_name_and_independent_image_scores(self):
        strong = np.array([.40, .39, .38, .37])
        names = np.array([.3, .26, .24, .38, .19])
        indices = (0, 1, 3, 4)
        self.assertEqual(title_support(strong, strong, strong, names, indices), 2)
        self.assertEqual(title_support(strong, strong, strong, names, (3, 0, 1, 4)), 0)
        for labels, positions in ((names, (0, 1, None, 4)), (names, (0, 1, 2, 4)),
                                  (names, (3, 1, 3, 4)), (names, (0, 1, 4, 3)),
                                  (names*0, indices), (names*np.nan, indices)):
            self.assertIsNone(title_support(strong, strong, strong, labels, positions))
        for scores in (strong - .2, np.array([.7, .39, .38, .37]), strong*0+.45, strong*np.nan):
            self.assertIsNone(title_support(scores, scores, strong, names, indices))
        self.assertIsNone(title_support(strong, strong, strong[:2], names, indices))

    def test_one_picture_can_support_a_different_name_without_changing_its_vote(self):
        with patch.object(SeriesScenes, "scores", return_value=(
            np.array([.47, .40, .34]), np.array([.47, .40, .26]),
            np.array([.46, .42, .27]), np.array([.26, .37, .31]))):
            scenes = object.__new__(SeriesScenes)
            scenes.keys = ("one", "two", "three")
            scenes.title_positions = (0, 1, 2)
            vote, support = scenes.assess(None, None)
            self.assertEqual(vote["key"], "one")
            self.assertTrue(vote["clear"])
            self.assertEqual(support, "two")
            self.assertEqual(scenes.vote(None, None), vote)

    def test_both_large_image_comparisons_can_flag_a_conflict_but_cannot_supply_a_vote(self):
        a = np.array([.285, .250, .235])
        b = np.array([.270, .255, .241])
        self.assertEqual(context_leader(a, b), 0)
        for x, y in ((a, b[::-1]), (a, b[:2]), (a - .2, b), (a, b*np.nan), (a[:1], b[:1]),
                     (a, b*0+.26), (np.array([.32, .319]), np.array([.31, .307]))):
            self.assertIsNone(context_leader(x, y))
        with patch.object(SeriesScenes, 'scores', return_value=(a, b, b, np.zeros(3))):
            scenes = object.__new__(SeriesScenes)
            scenes.keys = ("one", "two", "three")
            scenes.title_positions = (0, 1, 2)
            self.assertEqual(scenes.assess(None, None), (None, None))
            self.assertEqual(scenes.compare(None, None), (None, None, "one"))
            self.assertIsNone(scenes.vote(None, None))


@skipIf(np is None, "Install NumPy for local index tests")
class AttachedIndexTests(TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.folder = Path(temp.name).resolve()
        (self.folder/"images").mkdir()
        self.posters = []
        for i, name in enumerate(("Pilot", "Other", "New show"), 1):
            data = name.encode()
            row = art.Poster(f"tt{i:07d}", name, art.BASE_URL+f"1/{i}.jpg", sha256(data).hexdigest(), i)
            row.path(self.folder).write_bytes(data)
            self.posters.append(row)
        large, small = np.eye(3, 768, dtype="<f4"), np.eye(3, 512, dtype="<f4")
        self.large, self.small = large, small
        labels = {p.target:p.title for p in self.posters[:2]}
        self.original_titles = SeriesTitles(labels, np.tile(small[:2], (2, 2, 1, 1)))
        self.original_posters = SeriesPosters(self.posters[:2], self.folder, small[:2])
        keys = ["series:" + k for k in labels for _ in range(3)]
        parts = (keys, large[:2].repeat(3, axis=0), small[:2].repeat(3, axis=0),
                 labels, np.tile(large[:2], (2, 1, 1)), Mock(), None)
        self.key = "series:" + self.posters[-1].target
        extra_rows = [(self.key, {"split":part}) for part in ("ref", "ref", "ref", "dev", "test")]
        for p in (patch.object(SeriesScenes, "base_index", return_value=parts),
                  patch.object(source, "catalogue", return_value=(self.posters[2:], extra_rows)),
                  patch.object(art, "posters", return_value=self.posters[:2]),
                  patch.object(art.Client, "read", side_effect=AssertionError("network"))):
            p.start()
            self.addCleanup(p.stop)
        images = np.column_stack([large[2:], small[2:]]).repeat(3, axis=0)
        self.raw = images.tobytes() + large[2].tobytes()*2 + small[2].tobytes()*5
        self.index = self.folder/"v2.f32"
        self.digest = self.folder/"v2.sha256"
        self.index.write_bytes(self.raw)
        self.digest.write_bytes(source.checksum(self.raw))

    def load(self):
        return gallery.load(self.original_titles, self.original_posters, self.folder, self.folder)

    def assert_base(self):
        titles, posters, scenes = self.load()
        self.assertIs(titles, self.original_titles)
        self.assertIs(posters, self.original_posters)
        self.assertEqual((scenes.count, len(scenes.keys)), (6, 2))
        self.assertNotIn(self.key, scenes.keys)

    def test_new_vectors_are_appended_without_shifting_existing_ids_or_reusing_test_rows(self):
        titles, posters, scenes = self.load()
        self.assertEqual((scenes.count, len(scenes.keys)), (9, 3))
        self.assertEqual(titles.keys, scenes.keys)
        self.assertEqual(scenes.title_positions, (0, 1, 2))
        self.assertEqual(titles.vote(self.small[2])["key"], self.key)
        self.assertTrue(posters.supports(self.key, self.small[2]))
        self.assertEqual(posters.hint(self.key)["title"], "New show")
        self.assertEqual(posters.hint(self.key)["tvmaze_show_id"], 3)
        self.assertEqual(scenes.catalogue_titles[self.posters[-1].target], "New show")
        for i, key in enumerate(scenes.keys):
            self.assertEqual(scenes.vote(self.large[i], self.small[i])["key"], key)
        np.testing.assert_array_equal(titles.vectors[:, :, :2], self.original_titles.vectors)
        self.assertNotIn(self.key, self.original_titles.keys)

    def test_corruption_or_missing_files_keep_the_entire_original_gallery(self):
        for broken in (self.raw[:-1], self.raw+b"!", bytes(len(self.raw)), b"\xff"*len(self.raw)):
            self.index.write_bytes(broken)
            self.digest.write_bytes(source.checksum(broken))
            self.assert_base()
        self.index.write_bytes(self.raw)
        self.digest.write_bytes(b"0"*64)
        self.assert_base()
        self.digest.write_bytes(source.checksum(self.raw))
        photo = self.posters[-1].path(self.folder)
        photo.write_bytes(b"replaced")
        self.assert_base()
        photo.unlink()
        self.assert_base()
        self.index.unlink()
        self.assert_base()
        with patch.object(SeriesScenes, "base_index", return_value=None):
            self.assertIsNone(self.load()[2])
