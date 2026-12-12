"""Offline checks for release isolation and the UI/experiment ranking contract."""
from contextlib import closing, redirect_stderr, redirect_stdout
import gzip
from hashlib import sha256
from io import StringIO
import json
import os
from pathlib import Path
import sqlite3
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from scripts import build_pilot, download_models, reproduce
from scripts.corpus_release import file_digest
from src import cli
from src.benchmark import benchmark
from src.search import Search
from src.semantic import DenseIndex

try:
    import numpy as np
    import sklearn
except ImportError:
    np = None


class ReproduceTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.pilot = self.root / "plots"
        self.pilot.mkdir()
        self.release = "plot-pilot-fixture"
        rows = [dict(document_id=f"doc-{i}", target_id=f"film-{i}", target_scope="movie",
                     record_type="plot_chunk", retrieval_text=f"ticket {i}", release_id=self.release)
                for i in range(37)]
        raw = "".join(json.dumps(row) + "\n" for row in rows).encode()
        plots = self.pilot / "plots.jsonl.gz"
        plots.write_bytes(gzip.compress(raw))
        self.manifest = dict(release_id=self.release, status="validated", documents=len(rows),
                             independent_test=False, scope="target-selected plot pilot",
                             files=[dict(path=plots.name, rows=len(rows), record_type="plot_chunk",
                                         sha256=file_digest(plots))])
        (self.pilot / "manifest.json").write_text(json.dumps(self.manifest), encoding="utf-8")
        self.lock = dict(self.manifest, plots_jsonl_sha256=sha256(raw).hexdigest())
        self.queries = self.root / "queries.jsonl"
        self.query = dict(query_id="q", text="ticket 18", expected_behavior="retrieve",
                          target_scope="movie", acceptable_target_ids=["film-18"])

    def arguments(self, *args):
        return cli.arguments().parse_args(["--corpus", str(self.pilot), "--cache-dir",
                                           str(self.root / "cache"), "benchmark", *args])

    def test_reference_requires_pinned_files_even_when_a_pilot_exists(self):
        reference = self.root / "reference.json"
        reference.write_text(json.dumps(self.manifest), encoding="utf-8")
        with patch.object(reproduce, "REFERENCE", reference), patch.object(reproduce, "PILOT", self.pilot):
            self.assertEqual(reproduce.verify_reference(self.pilot), self.pilot)
            args = self.arguments()
            args.corpus = self.root / "missing"
            with self.assertRaisesRegex(ValueError, "manifest.json"):
                reproduce.prepare(args)
            (self.pilot / "plots.jsonl.gz").write_bytes(b"damaged")
            with self.assertRaisesRegex(ValueError, "checksum"):
                reproduce.verify_reference(self.pilot)

    def test_pilot_cannot_be_combined_with_manual_inputs(self):
        for extra in ([], ["--judgments", "pool.jsonl"]):
            argv = ["reproduce", "--pilot", "--queries", "manual.jsonl", *extra]
            with self.subTest(extra=extra), patch.object(sys, "argv", argv), redirect_stderr(StringIO()), \
                    patch.object(reproduce, "prepare") as prepare, patch.object(reproduce, "execute"):
                with self.assertRaises(SystemExit) as exc:
                    reproduce.main()
                self.assertEqual(exc.exception.code, 2)
                prepare.assert_not_called()

    def test_pinned_pilot_reaches_both_benchmark_commands_without_network(self):
        output = self.root / "reports"
        argv = ["reproduce", "--pilot", "--fp32", "--fresh", "--output-dir", str(output)]
        with patch.object(sys, "argv", argv), patch.dict(os.environ), redirect_stdout(StringIO()), \
                patch.object(reproduce, "PILOT", self.pilot), patch.dict(build_pilot.SNAPSHOT, self.lock), \
                patch.object(download_models, "obtain"), patch.object(reproduce.subprocess, "run") as run:
            reproduce.main()
        self.assertEqual(run.call_count, 2)
        for call, tag in zip(run.call_args_list, ("int8", "fp32")):
            cmd = call.args[0]
            self.assertEqual(cmd[:3], [sys.executable, "-m", "src.cli"])
            args = cli.arguments().parse_args(cmd[3:])
            self.assertEqual(args.command, "benchmark")
            self.assertTrue(args.pilot)
            self.assertEqual(args.partition, "validation_proxy")
            self.assertEqual(args.corpus, self.pilot)
            self.assertEqual(args.output, output / f"pilot-{tag}.json")
            self.assertEqual(args.encoder, "models/encoder" if tag == "int8" else "models/encoder-fp32")
            self.assertFalse(args.cache_dir.exists())

    def test_cli_rejects_mixed_pilot_inputs_and_wrong_release(self):
        for extra in (["--queries", str(self.queries)], ["--partition", "test_proxy"]):
            with self.subTest(extra=extra), self.assertRaises(ValueError):
                cli.benchmark_queries(self.arguments("--pilot", *extra))
        manifest = dict(self.manifest, release_id="different-release")
        (self.pilot / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
        with self.assertRaises(ValueError):
            cli.benchmark_queries(self.arguments("--pilot"))

    def test_explicitly_ineligible_queries_cannot_be_graded_as_manual(self):
        for flags in ({"usage": "technical_only"}, {"usage": "synthetic_proxy"}, {"split": "smoke_only"},
                      {"eligible_for_final_real_world_test": False}):
            self.queries.write_text(json.dumps(dict(self.query, **flags)), encoding="utf-8")
            with self.subTest(flags=flags), self.assertRaises(ValueError):
                cli.human_queries(self.queries)
        self.queries.write_text(json.dumps(self.query), encoding="utf-8")
        self.assertEqual(cli.human_queries(self.queries), [self.query])

    def test_explicit_custom_queries_and_grades_keep_pilot_provenance(self):
        self.queries.write_text(json.dumps(self.query), encoding="utf-8")
        _, quality = cli.benchmark_queries(self.arguments("--queries", str(self.queries)))
        self.assertEqual(quality, "user_supplied_pilot")

        def run(*cmd):
            args = cli.arguments().parse_args(["--corpus", str(self.pilot), "--cache-dir",
                                               str(self.root / "cache"), *cmd])
            with redirect_stdout(StringIO()) as output, closing(sqlite3.connect(":memory:")) as db:
                cli.run(args, db)
            return output.getvalue()

        pool = [json.loads(row) for row in run("pool", str(self.queries)).splitlines()]
        self.assertEqual(len(pool), 10)
        path = self.root / "judgments.jsonl"
        for row in pool:
            row["relevance"] = 2 if row["document_id"] == "doc-18" else 0
        path.write_text("".join(json.dumps(r) + "\n" for r in pool), encoding="utf-8")
        report = json.loads(run("graded", str(self.queries), str(path)))
        self.assertEqual(report["catalogue"], "pilot")
        self.assertEqual(report["quality"], "manual_pool")
        self.assertEqual(report["results"]["bm25"]["ndcg_at_10"], 1.)

    def test_cli_runs_bm25_and_reports_only_synthetic_validation(self):
        query = dict(self.query, partition="validation_proxy", usage="synthetic_proxy",
                     corpus_release_id="original-catalog", eligible_for_final_real_world_test=False)
        rows = [query, dict(query, query_id="held-out", partition="test_proxy"),
                dict(query, query_id="technical", usage="technical_only")]
        self.queries.write_text("".join(json.dumps(q) + "\n" for q in rows), encoding="utf-8")
        output = self.root / "report.json"
        with patch.object(cli, "PROXY", self.queries), redirect_stdout(StringIO()), \
                closing(sqlite3.connect(":memory:")) as db:
            cli.run(self.arguments("--pilot", "--output", str(output)), db)
        report = json.loads(output.read_text(encoding="utf-8"))
        self.assertEqual(report["quality"], "target_selected_plot_pilot")
        self.assertEqual(report["query_release_ids"], ["original-catalog"])
        self.assertEqual(report["evaluated_release_id"], self.release)
        self.assertEqual(report["query_file_sha256"], file_digest(self.queries))
        self.assertEqual([q["query_id"] for q in report["per_query"]], ["q"])
        self.assertEqual(report["results"]["bm25"]["hit_at_1"], 1.)

    @unittest.skipIf(np is None, "requires numpy and scikit-learn")
    def test_three_ui_results_use_the_same_twenty_candidates_as_benchmark(self):
        # BM25 ties resolve to 0..19. The vector ranking starts at 17..36.
        # Only a shortlist of 20 recovers all three overlapping works.
        class Encoder:
            def encode(self, texts, **kwargs):
                offsets = [0 if t == "ticket" else (int(t.split()[1]) - 17) % 37 for t in texts]
                angle = np.array(offsets) / 37
                return np.column_stack((np.cos(angle), np.sin(angle)))

        with closing(sqlite3.connect(":memory:")) as db:
            search = Search(self.pilot, db)
            dense = DenseIndex(search.texts(), search.lexical.size, self.root / "vectors", "fixture",
                               model=Encoder())
            actual = search.compare("ticket", 3, dense, 512)["hybrid"]
            query = dict(self.query, text="ticket")
            report = benchmark(search, dense, None, [query], clusters=2)
        self.assertEqual(report["protocol"]["shortlist"], 20)
        self.assertEqual(report["per_query"][0]["ranks"]["hybrid"], 2)
        expected = report["worst_queries"][0]["top_target_ids"]
        self.assertEqual(expected, ["film-17", "film-18", "film-19"])
        self.assertEqual([h["target_id"] for h in actual], expected)
