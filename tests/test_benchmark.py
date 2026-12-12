"""Small deterministic tests. All queries and documents here are invented."""
import json
from hashlib import sha256
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory
import unittest

from src.benchmark import benchmark, _Compressed, _ms, _query
from src.search import Search
from src.semantic import DenseIndex
from src.ivf import IVFIndex

try:
    import numpy as np
    import sklearn
except ImportError:
    np = None


class Encoder:
    def encode(self, texts, **kwargs):
        return np.array([[float(word in text) for word in ("train", "boat", "house", "ticket", "red")]
                         for text in texts], dtype=np.float32)


class Reranker:
    def predict(self, pairs, **kwargs):
        return [len(set(q.split()).intersection(text.split())) for q, text in pairs]


class BenchmarkTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        rows = [{"document_id": str(i), "target_id": f"tt{min(i, 3):07d}", "target_scope": "movie",
                 "release_id": "invented", "retrieval_text": text, "record_type": "subtitle_fragment",
                 "title": f"Movie {i}", "year": 2000}
                for i, text in enumerate(["red train ticket station", "boat ticket", "house on a hill",
                                          "old train", "empty embedding", "old train"])]
        blob = "".join(json.dumps(r) + "\n" for r in rows).encode()
        (self.root / "docs.jsonl").write_bytes(blob)
        manifest = {"status": "validated", "release_id": "invented",
                    "files": [{"path": "docs.jsonl", "rows": len(rows), "record_type": "subtitle_fragment",
                               "sha256": sha256(blob).hexdigest()}]}
        (self.root / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
        db = sqlite3.connect(":memory:")
        self.addCleanup(db.close)
        self.search = Search(self.root, db)
        self.queries = [
            {"query_id": "A", "expected_behavior": "retrieve", "text": "red train ticket station",
             "acceptable_target_ids": ["tt0000000"], "family_id": "same", "duration_seconds": 5},
            {"query_id": "B", "expected_behavior": "retrieve", "text": "boat", "family_id": "same",
             "acceptable_target_ids": ["tt0000001"], "target_scope": "episode"},
            {"query_id": "C", "expected_behavior": "abstain_out_of_catalog", "text": "forest bird"},
            {"query_id": "D", "expected_behavior": "abstain_insufficient_evidence", "text": "ticket"}]

    def dense(self):
        return DenseIndex(self.search.texts(), self.search.lexical.size, self.root / "matrix", "fixture",
                          model=Encoder())

    def test_scopes_and_absence_are_scored_separately(self):
        report = benchmark(self.search, None, None, self.queries, repeats=2)
        stats = report["results"]["bm25"]
        self.assertEqual(stats["queries"], 2)
        self.assertEqual(stats["hit_at_1"], .5)
        self.assertEqual(report["by_duration"]["5"]["bm25"]["hit_at_1"], 1.)
        self.assertEqual(report["worst_queries"][0]["query_id"], "B")
        self.assertIsNone(report["worst_queries"][0]["rank"])
        self.assertEqual(report["negative"]["bm25"]["underspecified"]["with_candidates"], 1)
        self.assertEqual(report["negative"]["bm25"]["underspecified"]["abstention_rate"], 1.)
        self.assertEqual(report["positive_decisions"]["bm25"]["confirmed_correct"], 1)
        self.assertNotIn("hill", json.dumps(report, allow_nan=False))

    def test_does_not_inflate_quality_on_negatives(self):
        report = benchmark(self.search, None, None, self.queries[2:])
        self.assertIsNone(report["results"]["bm25"]["mrr_at_10"])
        self.assertIsNone(report["paired_final_vs_bm25"])

    def test_input_guards_and_nearest_rank(self):
        for bad in ([], self.queries + self.queries, [dict(self.queries[0], usage="technical_only")],
                    [dict(self.queries[0], acceptable_target_ids=[])],
                    [dict(self.queries[0], duration_seconds=-1)],
                    [dict(self.queries[0], partition="validation_proxy"), dict(self.queries[1], partition="test_proxy")]):
            with self.assertRaises(ValueError):
                benchmark(self.search, None, None, bad)
        self.assertEqual(_ms([3_000_000, 1_000_000, 2_000_000]), {"p50_ms": 2., "p95_ms": 3.})

    @unittest.skipIf(np is None, "requires numpy and scikit-learn")
    def test_seven_methods_report_valid_json_and_repeat_quality_once(self):
        report = benchmark(self.search, self.dense(), Reranker(), self.queries, clusters=3, repeats=2)
        json.dumps(report, allow_nan=False)
        self.assertEqual(len(report["results"]), 7)
        self.assertEqual(len(report["ablations_delta_vs_final"]), 2)
        self.assertEqual(report["paired_final_vs_bm25"]["n"], 2)
        self.assertEqual(report["paired_family_macro_vs_bm25"]["n"], 1)
        self.assertEqual(report["ivf"]["summary"][-1]["recall_at_10"], 1.)
        self.assertEqual(report["int8"]["index_bytes"], 6 * (5 + 4))
        for row in report["results"].values():
            self.assertGreaterEqual(row["p95_ms"], row["p50_ms"])
        self.assertEqual(len(report["per_query"]), len(self.queries))
        self.assertTrue(all(x["abstention_rate"] == 1 for x in report["negative"]["dense"].values()))

    @unittest.skipIf(np is None, "requires numpy and scikit-learn")
    def test_rankings_have_same_ids_as_production_including_ties(self):
        dense = self.dense()
        ivf = IVFIndex(dense, 2)
        compressed = _Compressed(dense, self.root)
        for q in self.queries:
            text = q["text"]
            vector = dense.embed(text)
            self.assertEqual(dense.search(vector, 5), compressed.search(vector, 5))
            for reranker in (None, Reranker()):
                original = self.search.compare(text, 10, dense, 512, reranker)
                actual, _, _, _ = _query(self.search, dense, reranker, text, ivf, [1, 2], compressed)
                for method, expected in original.items():
                    self.assertEqual(actual[method], expected)
                for method in ("hybrid_ivf", "hybrid_int8"):
                    self.assertEqual(actual[method], original["hybrid"])
