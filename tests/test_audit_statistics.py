from copy import deepcopy
from pathlib import Path
from unittest import TestCase

from scripts.aligned import aligned
from scripts.audit_defense import read, read_rows
from scripts.audit_statistics import check_comparisons, check_pair, check_voters, same
from scripts.defense_metrics import paired


class OfflineAuditTests(TestCase):
    def test_alignment_is_strict_for_generators(self):
        self.assertEqual(list(aligned([None, 0], iter([True, False]))), [(None, True), (0, False)])
        for lengths in [(2, 1, 2), (0, 0, 1), (2, 3, 3)]:
            with self.assertRaises(ValueError):
                list(aligned(*(iter(range(n)) for n in lengths)))

    def test_pairing_clusters_and_bootstrap(self):
        base, final = [[{"ndcg_at_10": v} for v in group] for group in ((0., .5, 1., 0.), (1., .5, 0., 1.))]
        families = ["same", "same", "other", "third"]
        stats = paired(base, final, families)
        self.assertEqual(stats["n"], 3)
        check_pair(base, final, families, stats)
        check_pair(base, final, families, stats, bootstrap=True)
        for key in ("seed", "ties", "wins", "p_value", "n"):
            with self.assertRaises(ValueError):
                check_pair(base, final, families, dict(stats, **{key: stats[key]+1}))
        with self.assertRaises(ValueError):
            check_pair(base, final, families, dict(stats, ci95=[-.5, .2]), bootstrap=True)
        with self.assertRaises(ValueError):
            check_pair(base, final[:-1], families, stats)

    def test_ablations_cannot_change_independently_of_the_measurements(self):
        table = read(Path("experiments/defense/third-community.json"))
        table.pop("selected")
        check_comparisons({}, [], table)
        table["delta_vs_joint"]["no_dense"]["ndcg_at_10"] += .01
        with self.assertRaises(ValueError):
            check_comparisons({}, [], table)

    def test_single_vote_and_disagreement_are_audited(self):
        folder = Path("experiments/defense")
        raw = list(read_rows(folder / "msrd-votes.jsonl"))
        rows = list(read_rows(folder / "msrd-int8-ranks.jsonl"))
        results = read(folder / "msrd-int8.json")
        for key in ("agreement", "sensitivity"):
            altered = deepcopy(results)
            if key == "agreement":
                altered[key]["kappa"] += .01
            else:
                altered[key]["primary"]["bm25"]["ndcg_at_10"] -= .05
            with self.assertRaisesRegex(ValueError, key.capitalize()):
                check_voters(rows, raw, altered)

    def test_nonfinite_or_incomplete_trees_fail(self):
        for value in (float("inf"), float("nan"), [], False, {"x": .5}):
            with self.assertRaises(ValueError):
                same({"a": value}, {"a": .5}, "result")
