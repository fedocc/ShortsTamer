import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from scripts.evaluate_retrieval import benchmark, summarize
from scripts.retrieval_data import Group, load, save
from scripts.train_retrieval import metrics, select, select_negatives, tree
from src.retrieval.candidates import FEATURES
from src.retrieval.lambdamart import LambdaMART, order


def group():
    ids = [f"wiki:{i}" for i in range(160)]
    matrix = np.zeros((len(ids), len(FEATURES)))
    matrix[:, 0] = np.arange(160)
    return Group("tot23-train-1", ids[90], True, ids, matrix, {"proposal": 91})


def model(**extra):
    return {**dict(catalog_sha256="ABC", features=list(FEATURES), objective="lambdarank",
                   schema=1, trees=[[0, 89.5, -.8, [0, 90., 2., -.5]], .25], mix=1.), **extra}


class LambdaTests(unittest.TestCase):
    def test_numeric_threshold_equality_and_portable_scoring(self):
        matrix = group().features
        scorer = LambdaMART(model(), "ABC")
        raw = scorer.predict(matrix)
        np.testing.assert_allclose(raw[[0, 89, 90, 91]], [-.55, -.55, 2.25, -.25])
        self.assertEqual(order(scorer.scores(matrix), matrix)[0], 90)
        np.testing.assert_allclose(scorer.scores(matrix), 1./(1.+np.exp(-raw)))
        self.assertEqual(tree(dict(decision_type="<=", missing_type="None", split_feature=2, threshold=.1,
                                   left_child={"leaf_value": 1.}, right_child={"leaf_value": 2.})),
                         [2, .1, 1., 2.])
        with self.assertRaises(ValueError):
            tree({"decision_type": "=="})

    def test_reject_stale_model_bad_tree_and_nonfinite_data(self):
        for bad in (dict(features=[]), dict(catalog_sha256="other"), dict(schema=0), dict(mix=1.1),
                    dict(mix=True), dict(mix=0), dict(trees=[[]]), dict(trees=[[0, float("nan"), 1, 2]]),
                    dict(trees=[[len(FEATURES), 0, 1, 2]]), dict(trees=[float("inf")])):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                LambdaMART(model(**bad), "ABC")
        for matrix in (np.zeros(1), np.empty((1, 0)), np.full((2, len(FEATURES)), np.nan)):
            with self.assertRaises(ValueError):
                LambdaMART(model(), "ABC").predict(matrix)

    def test_deterministic_ties_preserve_hybrid_order(self):
        rows = group().features[:4].copy()
        rows[:, 0] = [1., 1., 0., 1.]
        self.assertEqual(order(np.ones(4), rows).tolist(), [0, 1, 3, 2])

    def test_sampling_no_injected_positive_and_same_negative_budget(self):
        row = group()
        for policy in ("random", "hard", "mixed", "weighted", "all"):
            x, y = select_negatives(row, np.random.default_rng(42), policy)
            size = 160 if policy == "all" else 49
            self.assertEqual(len(x), size)
            self.assertEqual(list(x[y == 1, 0]), [90])
            self.assertEqual(len(set(x[:, 0])), size)
            if policy in ("hard", "mixed"):
                self.assertEqual(list(x[:24, 0]), list(range(24)))
            if policy == "hard":
                self.assertEqual(list(x[:-1, 0]), list(range(48)))
            np.testing.assert_equal(x, select_negatives(row, np.random.default_rng(42), policy)[0])
        row.correct = "wiki:9999"
        self.assertIsNone(select_negatives(row, np.random.default_rng(42), "hard"))

    def test_training_refuses_overlap_and_other_years_before_loading_lightgbm(self):
        first, second = group(), group()
        second.query_id = "tot24-1"
        with self.assertRaisesRegex(ValueError, "disjoint"):
            select([first], [second], "ABC")
        second.correct = "another"
        second.query_id = "tot25-1"
        with self.assertRaisesRegex(ValueError, "disjoint"):
            select([first], [second], "ABC")

    def test_roundtrip_keeps_group_boundaries(self):
        with TemporaryDirectory() as temp:
            path = Path(temp) / "train.npz"
            rows = [group(), group()]
            rows[1].ids = rows[1].ids[:125]
            rows[1].features = rows[1].features[:125]
            save(path, "ABC", rows)
            fingerprint, restored = load(path)
            self.assertEqual(fingerprint, "ABC")
            for old, new in zip(rows, restored, strict=True):
                np.testing.assert_equal(old.features, new.features)
                self.assertEqual(old.ids, new.ids)
            rows[1].features[0, 0] = np.nan
            save(path, "ABC", rows)
            with self.assertRaises(ValueError):
                load(path)

    def test_absence_counts_as_a_miss_even_if_old_catalog_did_not_cover(self):
        row = group()
        row.ranks.update(dict.fromkeys(("bm25", "dense", "hybrid", "broad", "focus", "intro", "rrf",
                                      "strict_hybrid", "story", "opening")))
        record, elapsed = benchmark(row, LambdaMART(model(), "ABC"), {})
        self.assertEqual(record["v4"], 1)
        self.assertFalse(record["in_v3"])
        self.assertGreaterEqual(elapsed, 0.)
        more = dict(record, covered=False, v4=None, proposal=None)
        stats = summarize([record, more])
        self.assertEqual(stats["v4"]["ndcg10"], .5)
        self.assertEqual(stats["v3"]["hit10"], 0)
        self.assertNotIn("hit160", stats["v3"])
        self.assertEqual(stats["new_top10"], 1)
        self.assertEqual(metrics([1, 2, 11, None])["mrr10"], .375)

    def test_bundled_models(self):
        for name in ("core", "wide"):
            path = Path("experiments/retrieval") / f"{name}.json"
            spec = json.loads(path.read_bytes())
            self.assertIn(spec["policy"], {"hard", "mixed", "weighted", "all", "random"})
            self.assertGreater(spec["groups"], 0)
            budget = 255 if spec["policy"] == "all" else 48
            self.assertEqual(spec["groups"]*budget, spec["negatives"])
            self.assertEqual(len(spec["catalog_sha256"]), 64)
            LambdaMART(spec, spec["catalog_sha256"])
