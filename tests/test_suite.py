"""No network or model files needed to test orchestration, overlap and byte calculations."""
from contextlib import redirect_stdout, redirect_stderr
from io import StringIO
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from scripts import complete, reproduce
from scripts.audit_defense import check_scale
from scripts.save_defense import pack_scale


class SuiteTests(unittest.TestCase):
    def run_suite(self, out, cold):
        commands, roots = [], set()

        def run(cmd, check):
            self.assertTrue(check)
            commands.append(cmd[4])
            path = Path(cmd[cmd.index("--output-dir") + 1])
            self.assertEqual(path.parent, out)
            path.mkdir()
            self.assertEqual("--fp32" in cmd, cmd[4] == "--defense")
            self.assertEqual("--compare-articles" in cmd, cmd[4] == "--videos")
            self.assertEqual("--fresh" in cmd, cold)
            self.assertEqual("--shared-build" in cmd, cold)
            if cold:
                root = Path(cmd[cmd.index("--shared-build") + 1])
                self.assertTrue(root.is_dir())
                roots.add(root)

        with patch("scripts.complete.subprocess.run", side_effect=run), \
                patch("scripts.complete.package") as package, patch("scripts.complete.audit") as audit, \
                redirect_stdout(StringIO()):
            complete.execute(SimpleNamespace(output_dir=out, fresh=cold))
        self.assertEqual(commands, ["--baseline", "--defense", "--study", "--third", "--videos", "--gallery", "--disjoint"])
        self.assertEqual(len(roots), int(cold))
        self.assertFalse(any(p.exists() for p in roots))
        package.assert_called_once_with(out / "defense", out / "evidence", baseline=out / "bm25" / "baseline.json",
                                        study=out / "movies", third=out / "third", videos=out / "video", gallery=out / "gallery",
                                        disjoint=out / "disjoint")
        audit.assert_called_once_with(out / "evidence")
        self.assertEqual(json.loads((out / "completed.json").read_text())["fresh"], cold)

    def test_ephemeral_cache_shared_once(self):
        with TemporaryDirectory() as tmp:
            self.run_suite(Path(tmp), True)

    def test_warm_and_immutable(self):
        with TemporaryDirectory() as tmp:
            self.run_suite(Path(tmp), False)
            with self.assertRaisesRegex(ValueError, "empty"):
                self.run_suite(Path(tmp), False)

    def test_fail_closed(self):
        with TemporaryDirectory() as tmp, redirect_stdout(StringIO()), \
                patch("scripts.complete.subprocess.run", side_effect=subprocess.CalledProcessError(1, ["child"])), \
                patch("scripts.complete.package") as package:
            with self.assertRaises(subprocess.CalledProcessError):
                complete.execute(SimpleNamespace(output_dir=Path(tmp), fresh=True))
            self.assertFalse((Path(tmp) / "completed.json").exists())
            package.assert_not_called()

    def test_incompatible_arguments(self):
        for flag in ("--media", "--serve", "--study", "--third", "--fp32", "--pilot", "--gallery", "--disjoint", "--compare-articles", "--rerank"):
            with self.subTest(flag), patch.object(sys, "argv", ["reproduce", "--complete", flag]), \
                    redirect_stderr(StringIO()), self.assertRaises(SystemExit) as failure:
                reproduce.main()
            self.assertEqual(failure.exception.code, 2)


class IndexEvidenceTests(unittest.TestCase):
    def setUp(self):
        n = self.n = 1000
        self.qids = ["tot23-dev-1", "tot23-dev-2"]
        base = 384 * n * 4
        coarse = (256 * 384 + 256) * 4 + (257 + n) * 8
        pq = (384 + 384 * 192 + 256 * 192) * 4 + n * 32
        sizes = dict(exact=base, int8=388*n, pq=pq, ivfpq_16=coarse+pq, ivfpq_16_rescore=base+coarse+pq)
        sizes.update({f"ivf_{probe}": base + coarse for probe in (1, 4, 16, 64)})
        self.report = dict(vector_count=n, width=384, ivf_clusters=256, seed=20260605, questions=2,
                           geometry=dict(dimensions=192, min_dimensions=170, subspaces=32, variance=.96,
                                         centroids_per_subspace=256), results={})
        self.rows = [dict(query_id=k, runs={}) for k in self.qids]
        for name, size in sizes.items():
            scanned = 40 if name.startswith("ivf") else n
            self.report["results"][name] = dict(vector_index_bytes=size, mean_scanned=scanned,
                                                recall_at_10=.95 if name == "pq" else 1, p50_ms=1, p95_ms=2)
            for i, row in enumerate(self.rows):
                offset = i if name == "pq" else 0
                row["runs"][name] = [list(range(offset, offset+10)), scanned, (i+1)*1_000_000]

    def verify(self):
        with redirect_stdout(StringIO()):
            check_scale(self.report, self.rows, self.qids, self.n)

    def test_recomputes_bytes_latency_recall_and_work(self):
        self.verify()
        for name in ("p95_ms", "p50_ms", "mean_scanned", "vector_index_bytes", "recall_at_10"):
            with self.subTest(name):
                result = self.report["results"]["pq"]
                old = result[name]
                result[name] = 0
                with self.assertRaises(ValueError):
                    self.verify()
                result[name] = old

    def test_trial_membership_and_offsets(self):
        self.rows[0]["query_id"] = "tot23-test-2"
        with self.assertRaises(ValueError):
            self.verify()
        self.rows[0]["query_id"] = self.qids[0]
        self.rows[0]["runs"]["exact"][0][-1] = 3
        with self.assertRaises(ValueError):
            self.verify()

    def test_compact_pack_does_not_change_raw_ranks(self):
        with TemporaryDirectory() as tmp:
            file = Path(tmp) / "source.json"
            file.write_text(json.dumps({**self.report, "trials": self.rows}))
            pack_scale(file, Path(tmp), "movie-")
            rows = (Path(tmp) / "movie-scale-queries.jsonl").read_text().splitlines()
            self.assertEqual([json.loads(r) for r in rows], self.rows)
            self.assertNotIn("trials", json.loads((Path(tmp) / "movie-scale.json").read_bytes()))
