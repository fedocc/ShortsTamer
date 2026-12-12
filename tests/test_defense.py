"""No downloads and no trained artifacts are required for these checks."""
from contextlib import redirect_stderr
import io
import unittest
from unittest.mock import patch

from scripts.defense_data import scenes
from scripts.defense_topics import intent_key, paired_intents, split_topics
from scripts import reproduce

try:
    import numpy as np
except ImportError:
    np = None


class Collection(unittest.TestCase):
    def test_baseline_accepts_different_timing_but_rejects_reordered_hits(self):
        from scripts.audit_defense import check_baseline
        from scripts.defense_baseline import fingerprint
        ids = ["A", "B"]
        rows = [dict(query_id="q", rankings={"bm25": ids})]
        summary = dict(ndcg_at_10=.1, map_at_10=.1, mrr_at_10=.1, hit_at_1=.1, hit_at_3=.1, hit_at_10=.1)
        independent = dict(queries=1, top10_sha256=fingerprint({"q": ids}), results=summary)
        table = dict(results={"bm25": dict(summary, p50_ms=1.)})
        check_baseline(rows, table, independent, "rankings")
        ids.reverse()
        with self.assertRaises(ValueError):
            check_baseline(rows, table, independent, "rankings")

    def test_windows_cover_all_words_and_boundary_sequences(self):
        for length in (1, 21, 40, 41, 44, 60, 90, 101):
            words = [str(i) for i in range(length)]
            passages = list(scenes(" ".join(words)))
            self.assertEqual(list(range(length)), sorted(set(int(w) for _, p in passages for w in p.split())))
            for start in range(length):
                self.assertTrue(any(offset <= start and start + min(19, length - start) <= offset + len(p.split())
                                    for offset, p in passages))
            self.assertEqual(" ".join(words),
                             " ".join([" ".join(p.split()[:22]) for _, p in passages[:-1]] + [passages[-1][1]]))
        self.assertEqual(list(scenes(" ")), [])
        with self.assertRaises(ValueError):
            list(scenes("no gaps", size=2, step=3))

    def test_movie_and_text_leakage_across_splits(self):
        data = {"train": [("alpha", "a")], "dev": [("different", "a"), ("beta", "b")],
                "test": [(" ALPHA ", "c"), ("different again", "b"), ("gamma", "c"), ("delta", "d")]}
        topics, counts = split_topics({"a", "b", "c"}, reader=lambda split: [
            dict(query_id=f"{split}{i}", text=text, correct=target)
            for i, (text, target) in enumerate(data[split])])
        self.assertEqual([x["text"] for x in topics["test"]], ["gamma", "delta"])
        self.assertEqual(counts["dev"]["earlier_target"], 1)
        self.assertEqual(counts["test"]["duplicate_text"], 1)
        self.assertEqual(counts["test"]["outside"], 1)
        self.assertEqual(counts["test"]["covered_movies"], 1)

    def test_intents_are_not_stemmed_or_reordered(self):
        self.assertEqual(intent_key("ReD (2) FILM"), "red 2")
        self.assertNotEqual(intent_key("red 2"), intent_key("red 3"))
        self.assertNotEqual(intent_key("red movie two"), intent_key("red two movie"))

    def votes(self, judge="b", size=13):
        return [dict(query=q, id=str(i), label=str((i + side) % 3 == 0 and 1 or 0), user=user)
                for side, (q, user) in enumerate([("red 2", "a"), ("red 2 movie", judge)])
                for i in range(side, size + side)]

    def test_only_shared_judgments_are_used(self):
        row, = paired_intents(self.votes())
        self.assertEqual(len(row["grades"]), 12)
        self.assertNotIn("0", row["grades"])
        self.assertNotIn("13", row["grades"])
        self.assertNotIn("user", row)
        self.assertEqual(row["grades"]["2"], 1)

    def test_one_judge_sparse_or_duplicate_are_rejected(self):
        self.assertEqual(list(paired_intents(self.votes(judge="a"))), [])
        self.assertEqual(list(paired_intents(self.votes(size=10))), [])
        rows = self.votes()
        with self.assertRaises(ValueError):
            list(paired_intents(rows + rows[:1]))

    def test_no_implicit_mixing_of_studies(self):
        cases = [["--baseline", "--defense"], ["--baseline", "--fp32"], ["--baseline", "--serve"],
                 ["--msrd", "--pilot"], ["--defense", "--queries", "file"],
                 ["--review-dir", "."], ["--msrd", "--serve"], ["--defense", "--media"],
                 ["--defense", "--review-dir", "."]]
        for flags in cases:
            with self.subTest(flags=flags), patch("sys.argv", ["run", *flags]), redirect_stderr(io.StringIO()):
                with self.assertRaises(SystemExit) as caught:
                    reproduce.main()
                self.assertEqual(caught.exception.code, 2)

    def test_blind_pack_and_two_contributors(self):
        from scripts.review_pack import assess, merged, snapshot
        rankings = [dict(query_id="q"+str(i), rankings=dict(bm25=["a", "b"], dense=["b", "a"]))
                    for i in range(20)]
        rows = [dict(query_id=r["query_id"], document_id=doc, relevance=None, text="x", query="scene")
                for r in rankings for doc in ("a", "b")]
        info = snapshot(rows, rankings)
        contributions = [dict(signature=info["signature"],
                              ratings=[[r["query_id"], r["document_id"], int(r["document_id"] == "b")]
                                       for r in chunk]) for chunk in (rows[:20], rows[20:])]
        votes = merged(contributions, info["signature"], rankings)
        report = assess(votes, rankings, "dense")
        self.assertEqual(report["results"]["dense"]["ndcg_at_10"], 1.)
        self.assertEqual(report["pairs"], 40)
        for invalid in (contributions[:1], contributions * 2, [dict(contributions[0], signature="wrong")]):
            with self.assertRaises(ValueError):
                merged(invalid, info["signature"], rankings)
        with self.assertRaises(ValueError):
            snapshot(rows[:-1], rankings)
        with self.assertRaises(ValueError):
            snapshot([dict(rows[0], relevance=0)] + rows[1:], rankings)

    def test_snapshot_audit_detects_a_changed_rank(self):
        from scripts.audit_defense import check_table
        from contextlib import redirect_stdout
        report = dict(questions=1, results=dict(bm25={"ndcg_at_10":1., "map_at_10":1., "mrr_at_10":1.,
                                                       "hit_at_1":1, "hit_at_3":1, "hit_at_10":1}))
        rows = [dict(query_id="q", correct="a", ranks=dict(bm25=1), top10=dict(bm25=["a", "b"]))]
        with redirect_stdout(io.StringIO()):
            check_table(rows, report)
        rows[0]["top10"]["bm25"].reverse()
        with self.assertRaises(ValueError):
            check_table(rows, report)


@unittest.skipIf(np is None, "Install the evaluation environment")
class Ranking(unittest.TestCase):
    def test_numpy_postings_match_reference_with_repeated_and_unknown_terms(self):
        from src.bm25 import BM25
        from src.scene_rank import lexical_scores, top

        rng = np.random.default_rng(42)
        index = BM25()
        for i in range(120):
            index.add(" ".join(map(str, rng.integers(10, size=i % 17))) + " КОТ ёж", i // 2)
        for q in ["1 1 4 5 7", "unknown", "Ёж Еж кот", "кот кот кот", ""]:
            values = lexical_scores(index, q)
            ref = index.search(q, 20)
            np.testing.assert_array_equal(top(values, 20, positive=True), [k for k, _ in ref])
            for i, score in ref:
                self.assertAlmostEqual(values[i], score, places=12)

    def test_ties_and_zero_scores(self):
        from src.scene_rank import top
        self.assertEqual(list(top(np.array([2., 4., 2., 2.]), 2)), [1, 0])
        self.assertEqual(list(top(np.zeros(4), 10, positive=True)), [])

    def test_short_and_long_prompts(self):
        from src.scene_rank import query_parts
        self.assertEqual(query_parts("one scene"), ["one scene"])
        for n in (37, 71, 72, 131, 360, 480):
            q = " ".join(str(i) for i in range(n))
            parts = query_parts(q)
            self.assertEqual(parts[0].split()[0], "0")
            self.assertEqual(parts[-1].split()[-1], str(n - 1))
            self.assertLessEqual(len(parts), 10)
            if n <= 360:
                self.assertEqual(set(q.split()), set(" ".join(parts).split()))
        with self.assertRaises(ValueError):
            query_parts("  ")

    def test_linear_pair_fit_and_no_forced_positive(self):
        from src.scene_rank import fit_pairs, training_pairs, predict, candidate_orders
        values = np.column_stack((np.arange(125), np.arange(125), np.ones(125), np.zeros(125)))
        channels = (0, 1)
        self.assertIsNone(training_pairs(values, 1, channels))
        rows = training_pairs(values, 124, channels)
        self.assertEqual(rows.shape, (9, 2))
        model = fit_pairs([rows])
        self.assertTrue(all(v > 0 for v in model["weights"]))
        self.assertEqual(predict(values, candidate_orders(values), channels, model)[0][0], 124)
        with self.assertRaises(ValueError):
            fit_pairs([])

    def test_reference_rrf(self):
        from src.scene_rank import rrf
        actual = rrf([[1, 2, 3], [3, 5]], (0, 1))
        self.assertEqual(actual[0][0], 3)
        self.assertAlmostEqual(actual[0][1], 1 / 63 + 1 / 61)

    def test_dev_tie_break_and_missing_config(self):
        from scripts.defense_eval import select
        from src.scene_rank import HYBRIDS
        vals = {m: {"ndcg_at_10": .5} for m in HYBRIDS}
        self.assertEqual(select(vals), HYBRIDS[0])
        vals["ltr"]["ndcg_at_10"] += .001
        self.assertEqual(select(vals), "ltr")
        vals.pop("rrf")
        with self.assertRaises(ValueError):
            select(vals)

    def test_a_real_answer_outside_the_top10_is_a_miss(self):
        from scripts.defense_metrics import one_answer, score
        self.assertEqual(one_answer(list(range(12)), 10)["ap"], 0)
        self.assertEqual(one_answer([3, 2], 2)["rr"], .5)
        self.assertEqual(one_answer([3, 2], 2)["ap"], .5)
        with self.assertRaises(ValueError):
            score([1, 2], {1: 2})
        with self.assertRaises(ValueError):
            score([1, 1], {1: 2})

    def test_group_level_paired_test(self):
        from scripts.defense_metrics import paired
        scores = lambda seq: [{"ndcg_at_10": v} for v in seq]
        stats = paired(scores([0, 0, 1]), scores([1, 1, 0]), ["A", "A", "B"])
        self.assertEqual((stats["n"], stats["delta"], stats["p_value"]), (2, 0., 1.))
        with self.assertRaises(ValueError):
            paired(scores([0, 0]), scores([1]), ["a", "b"])

    def test_review_integrity_and_schema(self):
        from scripts.defense_eval import evaluate_judgments
        pool = [dict(query_id=i, query="q" + str(i), document_id=str(j), text="evidence",
                     corpus_release_id="abc", relevance=None) for i in range(20) for j in range(10)]
        orders = [dict(query_id=i, rankings=dict(bm25=list(map(str, range(10))),
                                                ltr=list(map(str, reversed(range(10)))))) for i in range(20)]
        done = [dict(row, relevance=2 if row["document_id"] == "9" else 0) for row in pool]
        report = evaluate_judgments(pool, orders, done[::-1], "ltr")
        self.assertEqual(report["results"]["ltr"]["ndcg_at_10"], 1.)
        for invalid in [done[:-1], done + [done[0]], [dict(done[0], text="changed")] + done[1:],
                        [dict(done[0], relevance=True)] + done[1:], pool, [dict(done[0], query="other")] + done[1:]]:
            with self.assertRaises(ValueError):
                evaluate_judgments(pool, orders, invalid, "ltr")

    def test_disagreement_and_connected_films(self):
        from scripts.defense_msrd import positive_groups, agreement
        rows = [dict(grades={"1": 2, "2": 1}), dict(grades={"2": 1, "3": 2}), dict(grades={"3": 1}),
                dict(grades={"4": 2, "1": 0})]
        groups = positive_groups(rows)
        self.assertEqual(len(set(groups)), 2)
        self.assertEqual(groups[0], groups[2])
        result = agreement([dict(grades={"a": 0, "b": 2}, primary={"a": 0, "b": 1}, secondary={"a": 0, "b": 1})])
        self.assertEqual(result["kappa"], 1.)

    def test_pq_lookup_equals_reconstructed_inner_products(self):
        from src.product_quantization import ProductQuantizer, projection
        rng = np.random.default_rng(123)
        matrix = rng.standard_normal((63, 12)).astype(np.float32)
        v = matrix[10]
        pq = ProductQuantizer(matrix, subspaces=3, centers=4, sample_size=40, retain=.85)
        recovered = np.stack([pq.books[k, pq.codes[:, k]] for k in range(3)], axis=1).reshape(len(matrix), -1)
        with np.errstate(all="ignore"):
            expected = (recovered @ pq.rotation.T + pq.mean) @ v
        np.testing.assert_allclose(pq.approximate_scores(v), expected, atol=1e-5)
        agreed = [i for i, _ in pq.search(v, 12, [22, 18, 19, 3, 7])]
        self.assertEqual(agreed, sorted([22, 18, 19, 3, 7], key=lambda j: (-expected[j], j)))
        self.assertEqual(pq.codes.dtype, np.uint8)
        self.assertEqual(pq.rotation.shape[1] % 3, 0)
        with self.assertRaises(ValueError):
            projection(matrix, block=7)
        with self.assertRaises(ValueError):
            projection(np.ones_like(matrix), block=3)

    def test_hubness_counts_movie_once_per_question(self):
        from scripts.defense_scale import hubness
        data = hubness([[0, 1], [1, 2], [3]], 4, groups=[0, 0, 1, 2])
        self.assertEqual((data["entities_seen"], data["maximum"], data["missing"]), (3, 2, 1))


if __name__ == "__main__":
    unittest.main()
