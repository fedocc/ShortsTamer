"""Offline tests for frame diagnostics. No live server, catalogue or model required."""
from base64 import b64decode
from hashlib import sha256
import json
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from scripts import check_frame_matches as check
from src.server import is_jpeg


def hit(target, series=None):
    row = dict(target_id=target, target_scope="episode" if series else "movie", title=f"Work {target}")
    if series:
        row["series_imdb_id"] = series
    return row


def response(*hits):
    return {"hits": list(hits), "match": None, "local_visual": {"frames": 1}}


class FrameCheckTests(unittest.TestCase):
    def test_subset_is_seeded_and_stable_across_reordering(self):
        ids = [str(i) for i in range(39)]
        selected = check.sample(ids, 6, 42)
        self.assertEqual(selected, check.sample(reversed(ids), 10, 42)[:6])
        self.assertNotEqual(selected, check.sample(ids, 6, 43))
        self.assertEqual(check.sample(ids, 0, 42), [])

    def test_first_target_scope_and_parent_series_scored_separately(self):
        catalog = {"a": hit("a", "s"), "b": hit("b", "s"), "c": hit("c"), "d": hit("d")}
        replies = iter([response(catalog["b"], catalog["a"]), response(catalog["b"]),
                        response(dict(catalog["c"], target_scope="series")), response()])

        def search(payload):
            self.assertEqual(set(payload), {"localFrames", "localConsent"})
            self.assertIs(payload["localConsent"], True)
            self.assertEqual(b64decode(payload["localFrames"][0]), b"frame")
            return next(replies)

        result = check.summarize([(key, b"frame") for key in catalog], catalog, search, 1)
        self.assertEqual(result["correct_top1"], 1)
        self.assertEqual(result["hit_at_1"], .25)
        self.assertEqual(result["episodes"], 2)
        self.assertEqual(result["series_hit_at_1"], 1.)
        self.assertEqual(result["misses"], 3)
        self.assertEqual(len(result["examples_of_misses"]), 1)
        self.assertTrue(result["examples_of_misses"][0]["same_series"])

    def test_absence_candidates_are_distinct_from_explicit_matches(self):
        movie = hit("movie")
        replies = iter([response(movie), response(), response(movie) | {"match": {"title": "Work"}}])
        cases = [(name, b"frame") for name in ("black", "gray", "white")]
        stats = check.summarize(cases, {"movie": movie}, lambda _: next(replies), 0, negative=True)
        self.assertEqual(stats["with_candidates"], 2)
        self.assertEqual(stats["empty_results"], 1)
        self.assertEqual(stats["explicit_matches"], 1)
        self.assertNotIn("hit_at_1", stats)
        self.assertEqual(stats["unexpected_candidates"], [])

    def test_reference_errors_are_retained_in_short_reports(self):
        catalog = {key: hit(key) for key in ("first", "second", "wrong")}
        replies = iter([response(catalog["wrong"]), response(dict(catalog["wrong"], reference=True))])
        cases = [("first", b"one"), ("second", b"two")]
        stats = check.summarize(cases, catalog, lambda _: next(replies), 1)
        self.assertEqual(stats["misses"], 2)
        self.assertEqual(stats["top1_reference"], 1)
        self.assertEqual(stats["examples_of_misses"][0]["query"], "second")

    def test_known_poster_copy_signal_is_counted_separately(self):
        catalog = {"a": hit("a"), "b": hit("b")}
        replies = iter([response(dict(catalog["a"], reference=True, near_duplicate=True, poster_copy=True)),
                        response(dict(catalog["b"], reference=True, near_duplicate=True))])
        stats = check.summarize([("a", b"one"), ("b", b"two")], catalog, lambda _: next(replies), 1)
        self.assertEqual(stats["correct_top1"], 2)
        self.assertEqual(stats["top1_poster_copy"], 1)
        self.assertEqual(stats["top1_near_duplicate"], 2)

    def test_loopback_only_and_no_redirects(self):
        with patch.object(check, "HTTPConnection") as connect:
            conn = connect.return_value
            conn.getresponse.return_value.status = 302
            with self.assertRaisesRegex(ValueError, "302"):
                check.request(7340, "/search", {"localConsent": True})
            connect.assert_called_once_with("127.0.0.1", 7340, timeout=15)
            method, route, body, headers = conn.request.call_args.args
            self.assertEqual((method, route, headers["X-ShortsTamer"]), ("POST", "/search", "1"))
            self.assertEqual(json.loads(body), {"localConsent": True})
            conn.close.assert_called_once()

    def test_synthetic_frames_and_reference_integrity(self):
        try:
            cases = check.probes()
        except ImportError:
            self.skipTest("Pillow unavailable")
        frames = [data for group in cases.values() for _, data in group]
        self.assertEqual(len(set(frames)), 5)
        self.assertTrue(all(is_jpeg(raw) and len(raw) <= 180 * 1024 for raw in frames))
        args = SimpleNamespace(seed=42, port=7340)
        refs = {"tt1234567": {"sha256": sha256(frames[0]).hexdigest()}}
        with patch.object(check, "request", side_effect=[frames[0], frames[1]]):
            target, jpeg = next(check.artwork(refs, 1, args, reference=True))
            self.assertEqual(target, "tt1234567")
            self.assertTrue(is_jpeg(jpeg))
            with self.assertRaisesRegex(ValueError, "differs"):
                next(check.artwork(refs, 1, args, reference=True))
