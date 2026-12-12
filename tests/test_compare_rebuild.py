from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

from scripts import compare_rebuild as compare


class RebuildTests(TestCase):
    def row(self, key="q", gold="truth", ids=("a", "b", "c", "d")):
        return key, gold, {"baseline": [], "ranker": list(ids)}

    def test_change_at_four_is_not_silently_reported_as_identical(self):
        actual = compare.check_orders("batch", [self.row()], [self.row(ids="abce")])
        self.assertEqual((actual["lists"], actual["changed"], actual["changed_top3"]), (2, 1, 0))
        self.assertEqual(actual["examples"], [
            dict(id="q", method="ranker", position=4, expected=["d"], observed=["e"])])
        short = compare.check_orders("batch", [self.row()], [self.row(ids="abc")])
        self.assertEqual(short["examples"][0]["observed"], [])

    def test_changed_cohort_gold_and_methods_are_rejected(self):
        row = self.row()
        for other in ([], [self.row("z")], [self.row(gold="wrong")], [("q", "truth", {"ranker": []})],
                      [row, row]):
            with self.subTest(other=other), self.assertRaises(ValueError):
                compare.check_orders("batch", [row], other)
        with self.assertRaises(ValueError):
            compare.check_orders("batch", [row, row], [row, row])

    def test_strict_checks_lower_ranks_and_vector_hashes_separately(self):
        def check(changes="abcd", strict=False, matrix=True, metrics=None):
            orders = compare.check_orders("a", [self.row()], [self.row(ids=changes)])
            result = dict(orders={"a": orders}, matrices_sha256_equal={"BGE": matrix},
                          selections={"v3": ["a", "a"]}, checkpoints_equal={"v3": True},
                          controls_equal={"pool": True}, metrics=1, changed_metrics=metrics or {})
            with redirect_stdout(StringIO()):
                return compare.report_summary(result, strict=strict)
        self.assertTrue(check(strict=True))
        self.assertTrue(check("abce"))
        self.assertFalse(check("abce", strict=True))
        self.assertFalse(check("abdc"))
        self.assertFalse(check("ab"))
        self.assertFalse(check(matrix=False, strict=True))
        self.assertFalse(check(metrics={"score": [0., 1.]}))

    def test_cli_rejects_missing_stages_and_the_reference_itself(self):
        with TemporaryDirectory() as tmp:
            directory = Path(tmp)
            (directory / "hashes.json").write_text("{}", encoding="utf-8")
            for path in (directory, compare.PUBLISHED):
                with self.subTest(path=path), redirect_stderr(StringIO()), self.assertRaises(SystemExit) as exc:
                    compare.main([str(path)])
                self.assertEqual(exc.exception.code, 2)
            (directory / "hashes.json").write_bytes((compare.PUBLISHED / "hashes.json").read_bytes())
            with redirect_stderr(StringIO()), self.assertRaises(SystemExit):
                compare.main([str(directory)])

    def test_real_schema_does_not_count_measurement_times_as_relevance(self):
        # Exercise parsing on the published files. This is a schema test, not a second run.
        result = compare.compare(compare.PUBLISHED, compare.PUBLISHED)
        self.assertTrue(all(result["matrices_sha256_equal"].values()))
        self.assertEqual(result["changed_metrics"], {})
        self.assertGreater(result["metrics"], 1000)
        self.assertEqual(result["orders"]["third-community"]["items"], 110)
        self.assertEqual(result["orders"]["third-community-first"]["items"], 155)
        self.assertEqual(result["orders"]["gallery"]["items"], 29)
        self.assertFalse(any("p50" in k or "p95" in k for k, _ in compare.quality(compare.PUBLISHED)))
        json.dumps(result, allow_nan=False)
