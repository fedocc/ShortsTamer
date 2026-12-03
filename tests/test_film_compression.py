from unittest import TestCase, skipUnless
from importlib.util import find_spec
from math import isclose

from scripts import film_compression as impact


class CompressionEvidence(TestCase):
    def evidence(self):
        return impact.read(impact.PUBLISHED)

    def test_declared_sizes_and_exact_answer_ids(self):
        report = self.evidence()
        config = report["config"]
        self.assertEqual(config, impact.config())
        self.assertEqual(config["per_method_bytes"]["sq8"], config["n"] * (config["d"] + 4))
        self.assertEqual(config["per_method_bytes"]["pq100"],
                         config["per_method_bytes"]["pq"] + config["per_method_bytes"]["exact"])
        self.assertEqual(impact.aggregate(report["rows"]), report["summary"])
        expected = impact.read(impact.BASE / "third-dev.json")["results"]["half_bge"]
        exact = report["summary"]["results"]["exact"]
        for key in ("ndcg_at_10", "mrr_at_10", "map_at_10", "hit_at_10"):
            self.assertTrue(isclose(exact[key], expected[key], abs_tol=1e-12))
        self.assertEqual(exact["same_first"], 90)

    def test_wrong_population_shortlist_and_timings_rejected(self):
        for mutation in ("exact", "shortlist", "timing", "cohort"):
            rows = self.evidence()["rows"]
            if mutation == "exact":
                rows[0]["order"]["exact"].reverse()
            if mutation == "shortlist":
                rows[1]["order"]["pq100"][1] = "wiki:999999999"
            if mutation == "timing":
                rows[2]["ns"]["pca"].pop()
            if mutation == "cohort":
                rows.pop()
            with self.assertRaises(ValueError, msg=mutation):
                impact.aggregate(rows)

    @skipUnless(find_spec("numpy"), "Only the online probe needs NumPy")
    def test_max_then_mean_omits_leads_and_full_query_for_split_text(self):
        import numpy as np
        starts = np.array([0, 3, 5])
        # Each film starts with a high-scoring lead that must be omitted.
        vectors = np.array([[9,9,9],[7,1,2],[8,3,1],[9,9,9],[7,3,3],[9,9,9],[4,2,4],[1,1,5]],
                           dtype=np.float32)
        query = np.eye(3, dtype=np.float32)
        chosen = np.array([2,0])
        for batch, wanted in ((query,[2.5,3,3.5]), (query[:1],[8,7,4])):
            pooled = impact.combine(vectors @ batch.T, starts)
            np.testing.assert_array_equal(pooled, wanted)
            refined = impact.selected_scores(vectors, batch, starts, chosen)
            np.testing.assert_array_equal(refined, pooled[chosen])

    @skipUnless(find_spec("numpy"), "Only the online probe needs NumPy")
    def test_int8_and_pca_products_include_scale_and_mean(self):
        import numpy as np
        from types import SimpleNamespace
        impl = impact.Compression.__new__(impact.Compression)
        impl.matrix = np.array([[1.,-2.], [3.,-4.], [1.,0.]], dtype=np.float32)
        impl.sq = SimpleNamespace(block=2, scales=np.array([.5,.25,1.], dtype=np.float32),
                                  codes=np.array([[2,-4],[12,-16],[1,0]], dtype=np.int8))
        impl.pq = SimpleNamespace(mean=np.array([.125,1.], dtype=np.float32),
                                  rotation=np.eye(2, dtype=np.float32))
        impl.pca = impl.matrix - impl.pq.mean
        vectors = np.array([[1., 1.],[2.,-3.]], dtype=np.float32)
        for key in ("sq8","pca"):
            np.testing.assert_allclose(impl.products(key,vectors), impl.products("exact",vectors))
