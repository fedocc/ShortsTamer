"""Verify programme identities, split isolation and voting without downloaded media."""
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase, skipIf
from unittest.mock import patch, Mock

from scripts import series_scenes as source
from scripts import series_gallery as prior
from scripts import check_series_scenes as benchmark
from src.series_scenes import SeriesScenes, evidence

try:
    import numpy as np
except ImportError:
    np = None


class SceneManifestTests(TestCase):
    def test_locked_partitions_and_legacy_images(self):
        rows = source.catalogue()
        refs = source.references(rows)
        known = {key for key, _ in refs}
        self.assertEqual(len(known), 141)
        self.assertEqual(sum(bool(r.get("original")) for _, r in refs), 103)
        self.assertTrue(all(r["split"] == "ref" for _, r in refs))
        outside = {k for k, r in rows if r["split"] == "outside"}
        self.assertEqual(len(outside), 16)
        self.assertFalse(known.intersection(outside))
        for field in ("tvmaze_episode_id", "source_url", "sha256"):
            self.assertEqual(len({r[field] for _, r in rows}), len(rows))
            self.assertTrue({r[field] for _, r in prior.records("test")}
                            .isdisjoint(r[field] for _, r in rows))

    def test_reject_invalid_ownership_cross_split_leaks_and_unsafe_sources(self):
        ids = {"tt0000001": 10, "tt0000002": 20}
        rows = [["tt0000001", 10, i, f"20/{i}.jpg", split, str(i) * 64]
                for i, split in enumerate(("ref", "ref", "ref", "dev", "test"), 1)]
        valid = source.validate(rows, ids, [])
        self.assertEqual(len(source.references(valid)), 3)
        for pos, val in [(0, "tt0000002"), (1, 11), (2, True), (2, 1),
                         (3, "20/1.jpg"), (3, "20/1.jpg?x"), (3, "../7.jpg"),
                         (4, "ref"), (4, "other"), (5, "1"*64), (5, "abc")]:
            changed = [r.copy() for r in rows]
            changed[-1][pos] = val
            with self.assertRaises(ValueError):
                source.validate(changed, ids, [])
        with self.assertRaises(ValueError):
            source.validate(rows, ids, valid[:1])
        with self.assertRaises(ValueError):
            source.validate(rows + [["tt0000001", 10, 7, "20/7.jpg", "outside", "7"*64]], ids, [])

    def test_changed_manifest_or_missing_offline_photo_never_triggers_network(self):
        with TemporaryDirectory() as tmp, patch.object(prior.Client, "read", side_effect=AssertionError):
            dest = Path(tmp).resolve()
            path = dest / "index.json"
            path.write_bytes(b'{}')
            with patch.object(source, "MANIFEST", path), self.assertRaises(ValueError):
                source.catalogue()
            _, row = next(prior.records())
            with self.assertRaises(ValueError):
                prior.obtain(prior.Client(dest), dest, row, offline=True)

    def test_pilot_exclusions_do_not_depend_on_optional_downloads(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "references.jsonl"
            with patch.object(benchmark, "PUBLIC_REFERENCES", path):
                prior = list(benchmark.excluded_previews())
                self.assertEqual(len(prior), 39)
                self.assertEqual(sum("tvmaze_id" in item for item in prior), 19)
                item = next(item for item in prior if "tvmaze_id" in item)
                row = dict(tvmaze_episode_id=item["tvmaze_id"], sha256="a"*64, source_url="new")
                with self.assertRaisesRegex(ValueError, "Overlapping"):
                    benchmark.verify_split([("title", row)])
                path.write_bytes(b'{}\n')
                with patch.object(benchmark, "EXCLUSIONS", path), self.assertRaisesRegex(
                        ValueError, "Unexpected pilot"):
                    benchmark.verify_split([])

    def test_evaluation_detects_pilot_overlap_even_before_image_scoring(self):
        item = {"source_url":"https://example.invalid/a", "sha256":"a"*64, "tvmaze_id":42}
        fresh = {"source_url":"https://example.invalid/b", "sha256":"b"*64, "tvmaze_episode_id":11}
        with patch.object(benchmark, "PUBLIC_REFERENCES", Path(__file__)), \
                patch.object(benchmark, "read_rows", return_value=[item]):
            benchmark.verify_split([("title", fresh)])
            self.assertEqual(len(list(benchmark.excluded_previews())), 40)
            for change in (dict(tvmaze_episode_id=42), dict(sha256=item["sha256"]),
                           dict(source_url=item["source_url"])):
                with self.assertRaises(ValueError):
                    benchmark.verify_split([("title", fresh | change)])


@skipIf(np is None, "Install the local image search dependencies")
class SceneVoteTests(TestCase):
    def test_distinct_neighbours_and_support_not_one_large_cosine(self):
        p = np.array([.50, .33, .25, .22])
        nearest = np.array([.46, .38, .32, .20])
        small = np.array([.39, .31, .30, .30])
        titles = np.array([.26, .24, .20, .23])
        def result(a=p, b=nearest, c=small, n=titles, ix=range(4)):
            return evidence(a, b, c, n, ix)
        self.assertEqual(result(), (0, {"clear": True, "named": True, "supported": True, "visual": True}))
        self.assertIsNone(result(p/2, nearest/2))
        self.assertIsNone(result(a=np.full(4, .45), b=np.full(4, .45)))
        self.assertIsNone(result(a=np.array([.5, np.nan, .1, .2])))
        self.assertIsNone(result(n=np.array([np.inf]*4)))
        self.assertFalse(result(ix=[None]*4)[1]["named"])
        self.assertFalse(result(n=np.full(4, .2))[1]["named"])
        self.assertFalse(result(c=np.full(4, .2))[1]["supported"])
        self.assertFalse(result(c=np.full(4, .2))[1]["visual"])
        self.assertFalse(result(b=np.array([.36, .37, .1, .2]))[1]["visual"])
        weak = np.array([.36, .30, .25, .20])
        self.assertFalse(result(weak, weak)[1]["clear"])
        self.assertIsNone(result(weak, weak, np.full(4, .2), np.full(4, .2)))
        self.assertIsNone(result(a=p[:1], b=nearest[:1], c=small[:1]))

    def test_means_are_balanced_missing_neighbors_do_not_receive_votes(self):
        titles = {"tt0000001":"Same", "tt0000002":"SAME", "tt0000003":"Other"}
        ids = ["series:" + k for k in titles]
        keys = [ids[0]]*3 + [ids[1]]*7 + [ids[2]]*4
        axis = np.eye(3, dtype=np.float32)
        matrix = np.stack([axis[ids.index(k)] for k in keys])
        model = SeriesScenes(keys, matrix, matrix, titles, np.stack([axis, axis]), Mock())
        np.testing.assert_allclose(model.center, np.ones(3)/3, atol=1e-6)
        self.assertEqual(model.title_positions, (None, None, 2))
        self.assertIsNone(model.vote(model.center, axis[1]))
        self.assertIsNone(model.vote(axis[0], axis[0]*np.nan))
        for i in range(3):
            row = model.vote(axis[i], axis[i])
            self.assertEqual(row["key"], ids[i])
            self.assertEqual(row["named"], i == 2)
            self.assertTrue(row["clear"] and row["supported"])
        model.encoder.encode.return_value = axis[0]
        model.check(b"sample", axis[0])
        model.encoder.encode.assert_called_once_with(b"sample", padded=True)

    def test_reject_missing_or_malformed_index_and_missing_poster(self):
        with TemporaryDirectory() as tmp:
            dest = Path(tmp).resolve()
            titles = {"tt0000001":"One", "tt0000002":"Two"}
            rows = [("series:"+k, {"split":"ref"}) for k in titles for _ in range(3)]
            images = np.eye(2, 768, dtype="<f4")
            small = np.eye(2, 512, dtype="<f4")
            raw = np.repeat(np.column_stack([images, small]), 3, axis=0).tobytes() + images.tobytes()*2
            posts = Mock()
            with (patch.object(source, "catalogue", return_value=rows),
                  patch.object(source, "selection", return_value=titles),
                  patch.object(source, "visual_encoder") as encoder):
                self.assertIsNone(SeriesScenes.optional(posts, dest))
                for data in [raw[:-1], raw+b"x", bytes(len(raw)), b"\xff"*len(raw), raw]:
                    (dest/"v1.f32").write_bytes(data)
                    (dest/"v1.sha256").write_bytes(source.checksum(data) if data != raw else sha256(raw).hexdigest().encode())
                    self.assertIsNone(SeriesScenes.optional(posts, dest))
                (dest/"v1.sha256").write_bytes(source.checksum(raw))
                posts.hint.return_value = None
                self.assertIsNone(SeriesScenes.optional(posts, dest))
                encoder.assert_not_called()
                posts.hint.return_value = {"title":"known"}
                self.assertEqual(SeriesScenes.optional(posts, dest).count, 6)
                self.assertIsNone(SeriesScenes.optional(None, dest))
