"""Invented fixtures for timestamps and input validation, never ranking measurements."""
import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from scripts.clip_queries import prepare, main, _read
from src.benchmark import _validate
from src.cli import human_queries


def segment(start, end, text):
    return {"start_ms": start, "end_ms": end, "text": text}


def clip(identifier="c1", **changes):
    return {"clip_id": identifier, "family_id": "f1", "ref": "private-" + identifier,
            "partition": "test", "target_scope": "movie", "acceptable_target_ids": ["unit-only"],
            "duration_ms": 30_000, "segments": [segment(0, 2000, "Ровно две"),
                                                segment(1800, 5200, "Длинная фраза"),
                                                segment(2100, 4200, "Второй голос"),
                                                segment(29999, 30000, "Конец")], **changes}


class ClipTests(unittest.TestCase):
    def test_completed_utterances_only_with_overlapping_speakers(self):
        rows, full, stats = prepare([clip()])
        self.assertEqual([r["duration_seconds"] for r in rows], [2, 5, 10, 15, 30])
        self.assertEqual(rows[0]["text"], "Ровно две")
        self.assertEqual(rows[1]["text"], "Ровно две Второй голос")
        self.assertEqual(rows[2]["text"], "Ровно две Длинная фраза Второй голос")
        self.assertEqual(rows[3]["text"], rows[2]["text"])
        self.assertEqual(stats["by_duration"]["15"]["unchanged_from_previous"], 1)
        self.assertEqual(full, [{"query_id": "c1", "text": rows[2]["text"] + " Конец"}])
        self.assertNotIn("private-c1", json.dumps([rows, full, stats]))
        self.assertTrue(all(r["target_scope"] == "movie" and r["expected_behavior"] == "retrieve" for r in rows))
        _validate(rows)

    def test_short_and_silent_are_distinct(self):
        short = clip("short", duration_ms=7800, segments=[segment(0, 2001, "Три"), segment(5000, 7000, "Конец")])
        silent = clip("silent", segments=[])
        tiny = clip("tiny", duration_ms=1000, segments=[segment(0, 500, "Да")])
        rows, full, stats = prepare([short, silent, tiny])
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["duration_seconds"], 5)
        self.assertEqual(rows[0]["text"], "Три")
        self.assertEqual([r["text"] for r in full], ["Три Конец", "Да"])
        self.assertEqual(stats["silent_clips"], 1)
        self.assertEqual(stats["by_duration"]["2"]["no_completed_speech"], 2)
        self.assertEqual(stats["by_duration"]["2"]["too_short"], 1)
        self.assertEqual(stats["by_duration"]["5"]["coverage"], .5)
        self.assertEqual(stats["by_duration"]["30"]["too_short"], 2)
        self.assertEqual(stats["by_duration"]["30"]["coverage"], 0)
        self.assertIsNone(prepare([tiny])[2]["by_duration"]["2"]["coverage"])

    def test_paired_only_changes_prefix_selection_not_full_file(self):
        late = clip("late", segments=[segment(2001, 2002, "Да")])
        rows, full, stats = prepare([late, clip()], paired_only=True)
        self.assertEqual(len(full), 2)
        self.assertEqual(len(rows), 5)
        self.assertEqual(stats["paired_clips"], 1)
        self.assertTrue(all(r["clip_id"] == "c1" for r in rows))
        self.assertEqual(stats["by_duration"]["30"]["with_text"], 2)
        self.assertEqual(stats["by_duration"]["30"]["emitted"], 1)

    def test_labels_and_sources_are_distinct(self):
        rows = [clip()]
        for n, behavior in enumerate(["abstain_out_of_catalog", "abstain_insufficient_evidence"]):
            rows.append(dict(clip(str(n), target_scope=None, acceptable_target_ids=[], expected_behavior=behavior)))
        del rows[0]["ref"]
        rows[0]["source_url"] = "https://example.invalid/fixture"
        prefixes, full, report = prepare(rows)
        _validate(prefixes)
        self.assertEqual(len(prefixes), 15)
        self.assertTrue(all("target_scope" not in p for p in prefixes[5:]))
        self.assertNotIn("example.invalid", json.dumps([prefixes, full, report]))
        self.assertEqual(report["by_duration"]["10"]["positive"], 1)
        self.assertEqual(report["behaviors"]["retrieve"], 1)

    def test_reject_cross_split_leakage_and_duplicates(self):
        for other in [clip(), clip("other", partition="dev"), clip("other", ref="private-c1"),
                      clip("other", family_id="different"), clip("other", target_scope="episode")]:
            with self.subTest(other=other["clip_id"]), self.assertRaises(ValueError):
                prepare([clip(), other])
        dev = clip("dev", partition="dev", family_id="f2", acceptable_target_ids=["another"])
        self.assertEqual(prepare([clip(), dev], "dev")[2]["clips"], 1)
        self.assertRaises(ValueError, prepare, [dev])

    def test_reject_invalid_anchors_and_provenance(self):
        for bad in [dict(partition="test_proxy"), dict(usage="technical_only"), dict(usage="synthetic_proxy"),
                    dict(split="smoke_only"), dict(ref=" "), dict(duration_ms=True), dict(target_scope="season"),
                    dict(expected_behavior="abstain_out_of_catalog"), dict(acceptable_target_ids=[]),
                    dict(acceptable_target_ids=["a", "a"]), dict(family_id=""), dict(clip_id=7),
                    dict(segments=[segment(5, 10, "x"), segment(1, 2, "y")]),
                    dict(segments=[segment(0, 1, "x"), segment(0, 1, "x")]),
                    dict(segments=[segment(0, 0, "x")]), dict(segments=[segment(-1, 5, "x")]),
                    dict(segments=[segment(0, 30001, "x")]), dict(segments=[segment(0, 12, "")]),
                    dict(segments=[segment(0, 2.5, "x")])]:
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                prepare([clip(**bad)])

    def test_private_cli_append_and_export(self):
        with tempfile.TemporaryDirectory() as name, contextlib.redirect_stdout(io.StringIO()):
            path = Path(name)
            source, out, full = (path / n for n in ("clips.jsonl", "prefixes.jsonl", "full.jsonl"))
            answers = ["C1", "F1", "2020", "local-1", "retrieve", "episode", "item", "0 1500 Пилот", ""]
            with patch("sys.argv", ["clips", str(source), "--add"]), patch("builtins.input", side_effect=answers):
                main()
            self.assertEqual(_read(source)[0]["target_scope"], "episode")
            with patch("sys.argv", ["clips", str(source), "--queries", str(out), "--full-queries", str(full)]):
                main()
                _validate(_read(out))
                self.assertEqual(human_queries(full), [{"query_id": "C1", "text": "Пилот"}])
                self.assertTrue((path / "prefixes.coverage.json").is_file())
                with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                    main()
                self.assertEqual(_read(out)[0]["query_id"], "C1@2s")
