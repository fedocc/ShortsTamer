from types import SimpleNamespace
import unittest

import numpy as np

from scripts.wide_catalog import extra, supplement
from src.bm25 import BM25
from src.movie_rank import normalize, terms
from src.retrieval.candidates import (CandidateSearch, CHANNELS, DEPTH, FEATURES, focus_query,
                                     propose, proximity, sparse)
from src.retrieval.catalog import Catalog
from src.scene_rank import top


class FakeEncoder:
    def encode(self, texts):
        return np.array([[1., 0.] if "fox" in text else [0., 1.] for text in texts], dtype=np.float32)


def catalog():
    field = BM25()
    texts = ("red fox hides", "astronaut reads a paper", "hides an old compass", "red red barn")
    rows = []
    for i, t in enumerate(texts):
        field.add(terms(t), i)
        rows.append(dict(title=f"Film {i}", year=2010+i, article_plot=t))
    base = SimpleNamespace(fields={"enriched": field}, rows=rows)
    core = SimpleNamespace(base=base, encoder=FakeEncoder(), ids=[f"wiki:{i}" for i in range(len(rows))],
                           starts=np.arange(0, 8, 2), vectors=np.array(
                               [[0., 1.], [1., 0.], [0., 1.], [0., 1.], [.8, .6], [.6, .8],
                                [1., 0.], [.8, .6]], dtype=np.float32))
    return Catalog(core)


class RetrievalTests(unittest.TestCase):
    def test_sparse_matches_reference_bm25(self):
        index = catalog()
        tokens = terms("the red fox fox hides", query=True).split()
        scores, weights = sparse(index, tokens)
        expected = np.zeros(len(index.ids))
        for i, value in index.field.search(" ".join(tokens), 100):
            expected[i] = value
        np.testing.assert_allclose(scores["bm25"], normalize(expected), rtol=1e-10)
        self.assertAlmostEqual(scores["idf_share"][0], 1.)
        self.assertGreater(weights["fox"], weights["red"])

    def test_shared_numeric_positions_and_constant_feature_order(self):
        index = catalog()
        result = CandidateSearch(index).retrieve("red fox hides")
        self.assertEqual(result.ids[0], 0)
        self.assertEqual(len(result.ids), len(set(result.ids)))
        self.assertEqual(result.features.shape, (len(result.ids), len(FEATURES)))
        self.assertEqual(result.values["dense"].argmax(), 0)
        self.assertEqual(result.values["intro"].argmax(), 3)
        self.assertGreater(result.features[0, FEATURES.index("pairs")], 0.)
        np.testing.assert_allclose(result.values["hybrid"], .5*(result.values["bm25"]+result.values["dense"]))
        for i, key in enumerate(FEATURES):
            if key in result.values:
                np.testing.assert_array_equal(result.features[:, i], result.values[key][result.ids])
        self.assertTrue(np.isfinite(result.features).all())

    def test_union_is_bounded_even_when_channels_disagree(self):
        rng = np.random.default_rng(42)
        values = {name: rng.random(2000) for name in CHANNELS}
        answer = propose(values)
        self.assertEqual(len(set(answer)), DEPTH)
        self.assertEqual(len(answer), DEPTH)
        for name in CHANNELS:
            self.assertTrue(set(top(values[name], 10)).issubset(answer), name)
        np.testing.assert_array_equal(propose(values), answer)
        self.assertEqual(len(propose({key: np.zeros(13) for key in CHANNELS})), 0)

    def test_duplicate_catalog_id_fails_and_offsets_do_not_collide(self):
        core = catalog().core
        extra_rows = SimpleNamespace(ids=["wiki:0"], lengths=np.array([2], np.uint32),
                                     posting=lambda word: np.array([0, 2], np.uint32).tobytes())
        with self.assertRaises(ValueError):
            Catalog(core, extra_rows)
        extra_rows.ids = ["wiki:77"]
        combined = Catalog(core, extra_rows)
        docs, tf = combined.postings("fox")
        self.assertEqual(docs.tolist(), [0, 4])
        self.assertEqual(tf.tolist(), [1, 2])
        self.assertNotEqual(combined.fingerprint, Catalog(core).fingerprint)

    def test_cleanup_keeps_facts_not_reader_requests(self):
        text = "Please help me. I think the red fox hides behind a fountain. Thanks in advance!"
        focus = focus_query(text)
        self.assertIn("red fox", focus)
        self.assertNotIn("help", focus.lower())
        self.assertEqual(focus_query("fox"), "fox")
        self.assertEqual(proximity({"title": "", "year": 1963}, [], {}, {1963}), (1, 0., 0., 0., 0., 1))

    def test_broad_article_filter_uses_no_topic_list(self):
        from unittest.mock import patch
        fields = dict(page_title="One", lead="One is a 2001 film.", article_plot="A large forest.", cast="")
        data = [{"doc_id": key} for key in ("1", "2", "2")]
        with patch("scripts.wide_catalog.select_sections", return_value=fields):
            items = list(supplement(data, {"wiki:1"}))
            self.assertEqual(len(items), 1)
            self.assertEqual(items[0]["year"], 2001)
            self.assertEqual(items[0]["target_scope"], "movie")
            fields["lead"] = "One is a photographer."
            self.assertIsNone(extra(data[0]))
            fields["lead"] = "One is an episode of a television series."
            self.assertEqual(extra(data[0])["target_scope"], "tv_article")
