"""V3 split isolation, soft refusal, section scoring and online/offline parity."""
from unittest import TestCase, skipUnless
from types import SimpleNamespace
import json

from scripts.movie_links import count_links
from scripts.third_metrics import by_exposure, decision, selective, threshold_on_dev
from scripts.tot25 import partition
try:
    import numpy as np
except ImportError:
    np = None


class SplitTests(TestCase):
    def test_preview_removes_target_and_question_even_when_id_changes(self):
        def query(qid, target, text, group="community"):
            return dict(qid=str(qid), text=text, doc=target, group=group)
        rows = [query(3000, "x", "header", None), query(3001, "b", "first"),
                query(3002, "b", "repeat"), query(3003, "c", "First!"),
                query(3004, "old", "new"), query(3005, "old2", "Old question"),
                query(3006, "demo", "our demo"), query(3008, "one", "request two"),
                query(3007, "one", "good"), query(3999, "two", "other"),
                query(3010, "two", "other wording", "elicited"),
                query(3011, "three", "GOOD", "elicited"), query(3012, "four", "mention", "elicited")]
        groups, info = partition(rows, {"one", "four"}, [("old", "old QUESTION?")], {"demo"})
        self.assertEqual([(r["correct"], r["covered"]) for r in groups["community"]],
                         [("one", True), ("two", False)])
        self.assertEqual([r["correct"] for r in groups["elicited"]], ["four"])
        self.assertEqual(info["counts"]["community"]["preview"], 3)
        self.assertEqual(info["counts"]["community"]["earlier"], 2)
        self.assertNotIn("other wording", json.dumps(info))

    def test_unknown_text_label_rejected(self):
        with self.assertRaises(ValueError):
            partition([dict(qid="1", text="??", doc="x", group="community")], set(), [], set())

    def test_incoming_links_count_each_source_once_and_skip_self_or_ambiguous(self):
        films = [dict(target_id="wiki:"+str(i), page_title=t)
                 for i, t in enumerate(("One movie", "Two", "two", "Last"), start=1)]
        pages = [dict(doc_id="1", page_source="[[One movie]] [[Two]] [[Last|Z]] [[Last]]"),
                 dict(doc_id="8", page_source="[[one_movie]] [[One movie#X|again]] [[Two]]"),
                 dict(doc_id="8", page_source="[[One movie]]")]
        self.assertEqual(count_links(pages, films), ([1, 0, 0, 1], 2, 2))

    def test_first_adequate_cut_and_no_evidence_fallback(self):
        def note(ok, margin, known=True):
            return dict(correct="A", covered=known, decisions=dict(m=dict(first="A" if ok else "B", margin=margin)))
        examples = [note(True, .05)]*4 + [note(False, .01, False), note(False, .045)]
        self.assertEqual(threshold_on_dev(examples, "m"), .025)
        self.assertEqual(selective(examples, "m", .025)["precision"], .8)
        self.assertEqual(selective(examples, "m", 0.)["false_rate_missing"], 1.)
        self.assertIsNone(threshold_on_dev(examples[:4], "m"))
        self.assertIsNone(selective(examples, "m", None)["precision"])
        self.assertIsNone(decision([(3, 1.)]))
        with self.assertRaises(ValueError):
            decision([(1, 0.), (2, 1.)])

    def test_inlink_strata(self):
        sample = [dict(inlinks=0, ranks=dict(m=1)), dict(inlinks=10, ranks=dict(m=2)),
                  dict(inlinks=20, ranks=dict(m=None))]
        result = by_exposure(sample, ["m"])
        self.assertEqual(result["no_inlinks"]["results"]["m"]["ndcg_at_10"], 1.)
        self.assertEqual(result["linked"]["results"]["m"]["hit10"], 1)
        self.assertAlmostEqual(result["linked"]["results"]["m"]["ndcg_at_10"], .31546487678572877)


@skipUnless(np is not None, "NumPy required for model invariants")
class RetrievalTests(TestCase):
    def setUp(self):
        from src.third_rank import ALL, VARIANTS, ThirdIndex
        from src.movie_rank import ArticleIndex, FEATURES
        rng = np.random.default_rng(20260605)
        matrix = rng.normal(size=(6, 8)).astype(np.float32)
        matrix /= np.linalg.norm(matrix, axis=1, keepdims=True)
        self.matrix = matrix
        self.rows = [dict(target_id=str(i), original=text, title="Example "+str(i), year=1990)
                     for i, text in enumerate(("The boy and the shark", "The shark", "A girl and a dog"))]
        self.calls = []
        def encode(texts):
            self.calls.extend(texts)
            return matrix[[1]*len(texts)]
        encoder = SimpleNamespace(encode=encode)
        base = ArticleIndex(self.rows, encoder, matrix, [2, 2, 2], {})
        self.index = ThirdIndex(base, encoder, matrix, [0, 1, 4])
        self.model = dict(version=3, selected="joint", models={
            name: dict(features=list(fields), weights=[1.]*len(fields)) for name, fields in VARIANTS.items()},
            v2={"movie_ltr": dict(features=list(FEATURES), weights=[1.]*len(FEATURES))})
        self.fields = ALL

    def test_implicit_center_cosine_matches_full_centered_matrix(self):
        from src.third_rank import Center
        x, q = self.matrix, (self.matrix[2] + self.matrix[1])*.5
        mu = x.astype(float).mean(axis=0)
        expected = (x - mu) @ (q - mu) / np.linalg.norm(x-mu, axis=1)
        np.testing.assert_allclose(Center(x).apply(x @ q), expected, atol=1e-6)
        with self.assertRaises(ValueError):
            Center(x).apply(np.array([2.]))

    def test_all_methods_and_same_covered_pairs(self):
        from src.third_rank import METHODS, rank, pairs
        from src.bge import INSTRUCTION
        ev = self.index.evidence("A boy and a shark")
        self.assertEqual(set(ev.values), set(self.fields))
        self.assertTrue(self.calls[-1].startswith(INSTRUCTION))
        self.assertEqual(ev.values["coverage"].argmax(), 0)
        arr = pairs(ev.values, 1, np.random.default_rng(0))
        self.assertEqual(arr.shape, (2, len(self.fields)))
        for method in METHODS:
            results = rank(ev.values, method, self.model, 3)
            self.assertEqual(len(set(i for i, _ in results)), len(results))
        self.model["models"]["joint"]["weights"][0] = -1.
        with self.assertRaises(ValueError):
            rank(ev.values, "joint", self.model)

    def test_live_and_original_hold_distinct_films_with_no_wrong_encoder_attribution(self):
        from src.movie_translate import expanded_live
        from src.third_rank import OPTIONS, rank
        q = "A boy and a shark"
        for name in OPTIONS:
            self.model["selected"] = name
            hits, comparison, n = self.index.live(q, self.model)
            ids = [self.index.ids[i] for i, _ in rank(self.index.evidence(q).values, name, self.model, 3)]
            self.assertEqual([r["target_id"] for r in hits], ids)
            self.assertEqual(set(comparison), {"bm25", "dense"})
            self.assertTrue(hits)
            self.assertEqual(n, 1)
            translated = expanded_live(self.index, "Описание", self.model, SimpleNamespace(translate=lambda _: q))
            self.assertIn("original", translated[1])
            self.assertEqual(translated[3], q)
            self.assertEqual(len({h["target_id"] for h in translated[0]}), len(translated[0]))

    def test_query_is_split_but_lead_is_excluded_from_body(self):
        from src.third_rank import pool
        y = pool(np.array([8., 1., 9., 2., 4., 3.]), self.index.starts)
        np.testing.assert_equal(y, [1., 2., 3.])
        ev = self.index.evidence("shark "*190)
        self.assertEqual(ev.parts, 3)
        self.assertTrue(all(np.isfinite(v).all() for v in ev.values.values()))

    def test_equal_mixture_prunes_unused_encoder_and_fields_without_changing_results(self):
        from src.third_rank import HalfBGE
        from src.movie_rank import SectionCatalog
        from src.movie_translate import expanded_live
        fields = SectionCatalog(self.rows, self.matrix, [2, 2, 2], {}, enriched_only=True)
        self.assertEqual(set(fields.fields), {"enriched"})
        small = HalfBGE(fields, self.index.encoder)
        self.model["selected"] = "half_bge"
        output = lambda text, server: expanded_live(server, text, self.model, SimpleNamespace(
            translate=lambda t: "Shark" if t == "Акула" else ""), limit=3)
        for q in ["shark", "shark " * 199, "Акула", "unknownword"]:
            reference = output(q, self.index)
            self.calls.clear()
            self.assertEqual(output(q, small), reference)
            self.assertFalse(any(t.startswith("query: ") for t in self.calls))
        self.model["selected"] = "joint"
        with self.assertRaises(ValueError):
            small.live("shark", self.model)
        with self.assertRaises(ValueError):
            HalfBGE(self.index.base, self.index.encoder)

    def test_explanation_uses_the_two_frozen_signals_for_the_displayed_movie(self):
        from src.third_rank import fusion_details
        self.model["selected"] = "half_bge"
        ev = self.index.evidence("shark " * 199)
        hits, comparisons, parts = self.index.serve(ev, self.model, 3)
        self.assertTrue(hits)
        self.assertGreater(parts, 1)
        for hit in hits:
            check = hit["fusion"]
            i = self.index.groups[hit["target_id"]]
            self.assertEqual(check["bm25"]["value"], ev.values["enriched"][i])
            self.assertEqual(check["bge"]["value"], ev.values["bge_parts"][i])
            self.assertEqual(check["value"], hit["score"])
            self.assertEqual(check["value"], (check["bm25"]["value"] + check["bge"]["value"])/2)
            self.assertEqual(check["parts"], parts)
        self.assertTrue(all("fusion" not in hit for batch in comparisons.values() for hit in batch))
        tied = {"enriched": np.zeros(3), "bge_parts": np.array([1., 1., -2.])}
        info = fusion_details(tied, 1, .5, 1)
        self.assertIsNone(info["bm25"]["place"])
        self.assertEqual(info["bge"]["place"], 2)

    def test_serving_check_detects_stale_positions_and_scores(self):
        from scripts.check_defense import check_fusion
        signals = dict(movies=42207, parts=1, bm25=dict(value=1., place=1),
                       bge=dict(value=0., place=None), value=.5)
        reply = dict(ranking="half_bge", parts=1, hits=[dict(target_id="a", fusion=signals)],
                     comparison=dict(bm25=[dict(target_id="a")], dense=[]))
        check_fusion(reply)
        signals["value"] = .9
        with self.assertRaises(ValueError):
            check_fusion(reply)
        signals["value"] = .5
        reply["comparison"]["bm25"][0]["target_id"] = "b"
        with self.assertRaises(ValueError):
            check_fusion(reply)

    def test_can_load_the_single_field_from_an_existing_full_cache(self):
        from tempfile import TemporaryDirectory
        from pathlib import Path
        from scripts.movie_index import save_fields, load_fields
        from src.movie_rank import SectionCatalog
        with TemporaryDirectory() as work:
            path = Path(work) / "words.sqlite3"
            save_fields(path, "match", self.index.base, 2, 0)
            fields, prior = load_fields(path, self.index.ids, enriched_only=True)
            self.assertEqual(set(fields), {"enriched"})
            self.assertEqual(fields["enriched"]._postings, self.index.base.fields["enriched"]._postings)
            with self.assertRaises(ValueError):
                SectionCatalog(self.rows, self.matrix, [2, 2, 2], {}, cached=(fields, prior))

    def test_bge_pools_first_token_only(self):
        from src.bge import BGE
        enc = object.__new__(BGE)
        enc.tokenizer = SimpleNamespace(encode_batch=lambda ts: [
            SimpleNamespace(ids=[1, 2], attention_mask=[1, 1], type_ids=[0, 0]) for _ in ts])
        hidden = np.zeros((2, 2, 384), dtype=np.float32)
        hidden[:, 1, 2] = 1000
        hidden[:, 0, 0] = 8
        enc.model = SimpleNamespace(run=lambda keys, inputs: [hidden])
        x = enc.encode(["example", "next"])
        self.assertEqual(x.shape, (2, 384))
        np.testing.assert_array_equal(x[:, 0], np.ones(2))
        np.testing.assert_array_equal(x[:, 2], np.zeros(2))
