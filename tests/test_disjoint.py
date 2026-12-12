from unittest import TestCase, skipUnless
from unittest.mock import patch
from types import SimpleNamespace
import random

from scripts.disjoint import segments, examples, MIN, LIMIT
from src.bm25 import BM25

try:
    import numpy as np
except ImportError:
    np = None


class Segmentation(TestCase):
    def test_disjoint_reversible_spans_at_short_and_long_boundaries(self):
        randomizer = random.Random(20260605)
        for size in (0, 1, 4, 5, 6, 39, 40, 41, 79, 80, 81, 299):
            for chance in (0, .1, 1):
                tokens = [str(i)+("!" if randomizer.random() < chance else "") for i in range(size)]
                spans = list(segments("  \n".join(tokens)))
                restored = []
                for off, text in spans:
                    self.assertEqual(len(restored), off)
                    self.assertTrue(min(size, MIN) <= len(text.split()) <= LIMIT)
                    restored.extend(text.split())
                self.assertEqual(restored, tokens)

    def test_punctuation_and_tail_keep_original_target_and_order(self):
        plots = [("1", "", None, "skip"), ("2", "Two", 1999, "a b c d e. foo bar baz a b! x"),
                 ("3", "Three", None, "Just two"), ("4", "Four", 2005, "  ")]
        with patch("scripts.disjoint.films", return_value=plots):
            rows = list(examples(None))
        self.assertEqual([r["document_id"] for r in rows], ["disjoint:2:0", "disjoint:2:5", "disjoint:3:0"])
        self.assertEqual(rows[1]["retrieval_text"], "foo bar baz a b! x")
        self.assertEqual([r["target_id"] for r in rows], ["wiki:2", "wiki:2", "wiki:3"])


@skipUnless(np is not None, "NumPy CPU environment required")
class WindowComparison(TestCase):
    def search(self, keys=("a", "a", "b", "c")):
        sparse = BM25()
        for key, text in zip(keys, ("storm", "storm", "night", "night storm day"), strict=True):
            sparse.add(text, ("movie", key))
        return SimpleNamespace(lexical=sparse, hit=lambda pos, score: dict(position=pos, score=score,
                                                                         year=1010 if not pos else 2010))

    def test_independent_scalar_search_order_and_first_witness(self):
        from src.window_baseline import WindowBaseline
        engine = self.search()
        base = WindowBaseline(engine, ["a", "b", "c"])
        self.assertEqual(base.hits("unknownword"), [])
        for q in ["night", "night, storm", "storm", "day day"]:
            self.assertEqual([h["position"] for h in base.hits(q)],
                             [i for i, _ in engine.lexical.search(q, 3, distinct=True)])
        first, second = base.hits("storm")
        self.assertEqual(first["position"], 0)
        self.assertNotIn("year", first)
        self.assertEqual(second["year"], 2010)

    def test_noncontiguous_groups_and_wrong_metadata_order_rejected(self):
        from src.window_baseline import WindowBaseline
        with self.assertRaises(ValueError):
            WindowBaseline(self.search(), ["b", "a", "c"])
        with self.assertRaises(ValueError):
            WindowBaseline(self.search(("a", "b", "a", "c")), ["a", "b", "c"])
