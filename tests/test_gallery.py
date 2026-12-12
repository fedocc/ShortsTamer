"""Temporal agreement, gallery isolation, and local inputs. No external data or models."""
from pathlib import Path
from unittest import TestCase
from unittest.mock import patch
import unittest

try:
    import numpy as np
except ImportError:
    np = None


class NewTrailers(TestCase):
    def setUp(self):
        self.cutoffs = dict(margin=.05, min_similarity=.80, min_hits=3, tolerance=1.25)
        self.known = {"A", "B"}
        self.sources = [{"file_id": 41, "gallery_id": None}, {"file_id": 42, "gallery_id": "A"}]
        self.rows = [dict(file_id=r["file_id"], delays_ms=[16.5] * 12,
                          vertical=[["A", .82, .09, 0] for _ in range(12)],
                          full=[["B", .80, .04, 0] for _ in range(12)]) for r in self.sources]

    def score(self):
        from scripts.gallery_controls import summarize
        return summarize(self.rows, self.sources, self.known, self.cutoffs)

    def test_one_transient_false_leader_counts_even_after_recovery(self):
        self.rows[0]["vertical"][2][3] = 3
        self.rows[1]["vertical"][-1][3] = 6
        result = self.score()
        self.assertEqual((result["vertical"]["false_final"], result["vertical"]["false_any"]), (0, 1))
        self.assertEqual(result["vertical"]["correct_final"], 1)
        self.assertEqual(result["full"]["correct_final"], 0)

    def test_end_and_early_decisions_are_separate(self):
        self.rows[1]["full"][3] = ["B", .82, .05, 4]
        self.rows[1]["full"][-1] = ["A", .82, .06, 3]
        counts = self.score()["full"]
        self.assertEqual((counts["correct_final"], counts["wrong_final"], counts["early_mistake"]), (1, 0, 1))

    def test_control_rejects_relabeling_or_threshold_tuning(self):
        self.rows[1]["vertical"][0][3] = 2
        with self.assertRaises(ValueError):
            self.score()
        self.rows[1]["vertical"][0][3] = 0
        self.cutoffs["min_hits"] = 2
        with self.assertRaises(ValueError):
            self.score()


class LocalRequest(TestCase):
    def test_exact_repeat_keeps_first_time_and_real_gap_before_new_frame(self):
        from unittest.mock import patch
        from src.server import RequestError, decode_frames, decode_timed_frames
        with patch("src.server.is_jpeg", return_value=True):
            images, times = decode_timed_frames(["YQ==", "YQ==", "Yg==", "YQ==", "Yw=="],
                                               [500, 1500, 2500, 3500, 4500])
            self.assertEqual((images, times), ([b"a", b"b", b"c"], [0., 2., 4.]))
            self.assertEqual(decode_frames(["YQ==", "YQ=="]), [b"a"])
            self.assertEqual(decode_timed_frames(["YQ=="]*12, list(range(12))), ([b"a"], [0.]))
            # Invalid offsets and input length are rejected before deduplication.
            for bad in ([100, 100], [100], [100, 12001]):
                with self.assertRaises(RequestError):
                    decode_timed_frames(["YQ=="]*2, bad)
            with self.assertRaises(RequestError):
                decode_timed_frames(["YQ=="]*13, list(range(13)))

    def test_strict_local_timing(self):
        from src.server import RequestError, frame_offsets
        self.assertEqual(frame_offsets([500, 1500, 3500], 3), [0., 1., 3.])
        for bad in ([1, 0], [1, 1], [True, 2], [-1, 500], [0, 12001], ["1", 2], None, [0], [0, 2, 4]):
            with self.assertRaises(RequestError):
                frame_offsets(bad, 2)
        with self.assertRaises(RequestError):
            frame_offsets(list(range(13)), 13)

    def test_thumb_whitelist_does_not_allow_arbitrary_names_or_paths(self):
        from src.cover_art import THUMB
        self.assertTrue(THUMB.fullmatch("/thumb/wiki:216072.jpg"))
        for path in ("/thumb/wiki:1/2.jpg", "/thumb/wiki:..jpg", "/thumb/wiki:1.png", "/thumb/123.jpg"):
            self.assertIsNone(THUMB.fullmatch(path))


@unittest.skipUnless(np is not None, "NumPy CPU environment required")
class ReferenceGallery(TestCase):
    def setUp(self):
        from src.trailer_gallery import Gallery
        self.vectors = np.eye(512, dtype="f")[:16].reshape(8, 2, 512)
        self.gallery = Gallery(["one", "two"], [0., 1., 2., 3.]*2, [4, 4], self.vectors)

    def test_temporal_margin_and_rejection_without_target(self):
        query = self.vectors[:4, 1]
        answer = self.gallery.search(query, [0., 1., 2., 3.])
        self.assertEqual(answer.verified, ["one"])
        self.assertEqual(answer.support, 4)
        self.assertFalse(self.gallery.search(query, [0., 1., 2., 3.], full_only=True).verified)
        self.assertNotIn("one", self.gallery.search(query, [0., 1., 2., 3.], exclude="one").order)
        self.assertFalse(self.gallery.search(query, [0., 3., 6., 9.]).verified)

    def test_a_repeated_still_cannot_make_three_matches(self):
        query = np.repeat(self.vectors[:1, 1], 3, axis=0)
        answer = self.gallery.search(query, [0., .1, .2])
        self.assertEqual(answer.support, 1)
        self.assertEqual(answer.verified, [])
        with self.assertRaises(ValueError):
            self.gallery.search(query, [0.])

    def test_ambiguous_or_damaged_vectors(self):
        from src.trailer_gallery import Gallery
        self.vectors[4:] = self.vectors[:4]
        result = self.gallery.search(self.vectors[:4, 0], list(range(4)))
        self.assertEqual(result.margin, 0)
        self.assertEqual(result.verified, [])
        self.vectors[0, 0, 0] = np.nan
        with self.assertRaises(ValueError):
            Gallery(["one", "two"], list(range(8)), [4, 4], self.vectors)

    def test_equal_coverage_both_sides_and_buffer(self):
        from src.trailer_gallery import separate_indices
        t = np.arange(.25, 50)
        keep = separate_indices(t, 19, 31)
        self.assertEqual(len(set(keep)), 24)
        self.assertTrue(all(t[i] <= 14 for i in keep[:12]))
        self.assertTrue(all(t[i] >= 36 for i in keep[12:]))
        with self.assertRaises(ValueError):
            separate_indices(t, 8, 20)

    def test_year_required_and_ambiguous_art_not_attached(self):
        from scripts.movie_art import exact_pairs
        records = [("one", "First", 1950), ("two", "First", 1980),
                   ("three", "Third", 2010), ("four", "Third", 2010)]
        pool = {"a": ("first", 1950), "b": ("Third", 2010), "c": ("First", 1979)}
        self.assertEqual(exact_pairs(records, pool), {"a": "one"})

    def test_serving_does_not_replace_text_by_an_unconfirmed_frame(self):
        from threading import Lock
        from types import SimpleNamespace
        from src.server import Backend
        from src.trailer_gallery import Match
        backend = Backend.__new__(Backend)
        backend.article_model = {"selected": "test"}
        backend.search_lock = Lock()
        backend.ranking = "test"
        backend.translator = None
        backend.scene_index = None
        backend.movie_pictures = SimpleNamespace(encode=lambda f: f, match=lambda f: ["two", "three"],
            names={"one", "two", "three"}, describe=lambda k: {"target_id":k, "via":["clip"]})
        backend.cover_art = SimpleNamespace(thumbnail=lambda k: None)
        text = [{"target_id":"one", "text":"words"}]
        with patch("src.movie_translate.expanded_live", return_value=(text, {}, 1, "")):
            for support, target in ((1, "one"), (3, "two")):
                backend.trailer_gallery = SimpleNamespace(ids=["one", "two"],
                    search=lambda f, t: Match(["two"], .97, .12, support))
                result = backend.movie_results("example", ["A", "B", "C"], offsets=[0., 1., 2.])
                self.assertEqual(result["hits"][0]["target_id"], target)
                self.assertEqual(result["local_visual"]["verified"], support == 3)
                if support == 3:
                    self.assertEqual(len(result["hits"]), 1)


if __name__ == "__main__":
    unittest.main()
