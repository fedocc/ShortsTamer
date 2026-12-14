"""Small regressions for the fixed-query scale study, without network or models."""
import json
from pathlib import Path
import unittest

from scripts.audit_defense import check_catalog_sizes

try:
    import numpy as np
except ImportError:
    np = None


class PublishedScale(unittest.TestCase):
    def setUp(self):
        folder = Path(__file__).resolve().parents[1] / "experiments"
        self.data = json.loads((folder / "catalog-scale.json").read_text())
        self.base = json.loads((folder / "defense/baseline.json").read_text())["dev"]

    def test_reference_agrees(self):
        check_catalog_sizes(self.data, self.base)

    def test_reject_swapped_order(self):
        self.data["rows"][-1]["top10_sha256"] = "0" * 64
        with self.assertRaisesRegex(ValueError, "scalar baseline"):
            check_catalog_sizes(self.data, self.base)

    def test_reject_incomplete_times(self):
        self.data["rows"][1]["search_ns"].pop()
        with self.assertRaisesRegex(ValueError, "timings"):
            check_catalog_sizes(self.data, self.base)

    def test_reject_modified_percentile(self):
        self.data["rows"][0]["timing"]["p95_ms"] += 1
        with self.assertRaisesRegex(ValueError, "percentile"):
            check_catalog_sizes(self.data, self.base)


@unittest.skipIf(np is None, "NumPy needed for vectorized BM25")
class CatalogSelection(unittest.TestCase):
    def test_order_does_not_depend_on_file_order(self):
        from scripts.catalog_scale import stable_order
        movies = ["wiki:" + str(n) for n in range(50)]
        self.assertEqual(stable_order(movies), stable_order(reversed(movies)))

    def test_order_and_grouping_match_scalar_index(self):
        from scripts.catalog_scale import make_index, rank
        catalog = {"a": "snow " * 49, "b": "river", "c": "lake snow", "d": "lake snow"}
        index, movies, starts = make_index(catalog, {"a", "c", "d"})
        self.assertEqual(movies, ["a", "c", "d"])
        self.assertGreater(index.size, len(movies))
        for query in ("", "river", "lake", "snow snow", "snow lake"):
            expected = [movies[index.group(i)] for i, _ in index.search(query, 10, distinct=True)]
            self.assertEqual(rank(index, movies, starts, query), expected)

    def test_missing_target_stays_in_denominator(self):
        from scripts.catalog_scale import benchmark
        questions = [{"query_id": k, "text": "snow", "correct": k} for k in ("a", "b")]
        result = benchmark({"a": "snow", "b": "river"}, {"a"}, questions, 2)
        self.assertEqual(result["covered"], 1)
        self.assertEqual(len(result["search_ns"]), 4)
        self.assertEqual(result["metrics"]["hit_at_10"], .5)
