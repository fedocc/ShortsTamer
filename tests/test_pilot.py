"""Public pilot regressions, without network, model weights, or cached datasets."""
from contextlib import redirect_stdout
import gzip
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch
from urllib.parse import parse_qs, urlsplit

from scripts import build_pilot as pilot
from scripts import pilot_sources as sources
from scripts.corpus_release import file_digest, read_rows


class PilotSourcesTests(unittest.TestCase):
    def test_pins_match_catalog_and_evidence(self):
        lock = sources.source_lock()
        selected = sources.catalog()
        ids = {x["source_document_id"] for x in lock["wikipedia"]}
        evidence = {r["document_id"] for r in read_rows(sources.EVAL / "evidence-2026-11-24.jsonl")
                    if r.get("source_type") == "plot"}
        self.assertEqual(ids, {doc for doc in evidence if doc.startswith("wikipedia-")})
        self.assertIn(lock["replacement"]["replaces_source_document_id"], evidence)
        media = [doc.split(":")[4] for doc in ids] + [e["media"] for e in lock["tvmaze"]]
        media.append(lock["replacement"]["replaces_source_document_id"].split(":")[2])
        self.assertEqual(len(media), 41)
        self.assertEqual(set(media), set(selected))
        self.assertEqual(len(selected), 40)
        self.assertFalse(lock["independent_test"])

    def test_brother_uses_oldid_and_checks_identity_and_text(self):
        spec = dict(sources.source_lock()["replacement"], text_sha256=sources.digest("Sample plot."))
        article = {"revid": 1388912823, "pageid": 2502339,
                   "text": "<h2>Plot</h2><p>Sample plot.</p><h2>Cast</h2><p>Cast</p>"}
        client = Mock()
        client.get.return_value = {"status": 200, "data": {"parse": article}}
        meta = {"tt0118767": {"target_id": "tt0118767"}}
        row = sources.wiki_row(client, spec, meta)
        client.get.assert_called_once()
        params = parse_qs(urlsplit(client.get.call_args.args[0]).query)
        self.assertEqual(params["oldid"], ["1388912823"])
        self.assertNotIn("pageid", params)
        self.assertEqual(row["retrieval_text"], "Sample plot.")
        self.assertFalse(row["exact_original_text"])
        article["text"] = "<h2>Plot</h2><p>Changed.</p>"
        with self.assertRaisesRegex(ValueError, "changed"):
            sources.wiki_row(client, spec, meta)
        article["pageid"] += 1
        with self.assertRaisesRegex(ValueError, "mismatch"):
            sources.wiki_row(client, spec, meta)

    def test_tvmaze_uses_episode_id_and_full_text_hash(self):
        spec = dict(sources.source_lock()["tvmaze"][-1], text_sha256=sources.digest("Summary"))
        client = Mock()
        client.get.return_value = {"status": 200, "data": {"id": 40655, "season": 1, "number": 10,
                                   "name": "The One with the Monkey", "summary": "<p>Summary</p>"}}
        meta = sources.catalog()
        self.assertEqual(sources.tv_row(client, spec, meta)["retrieval_text"], "Summary")
        client.get.assert_called_once_with("https://api.tvmaze.com/episodes/40655")
        spec["text_sha256"] = spec["text_sha256"][:12] + "0" * 52
        with self.assertRaisesRegex(ValueError, "summary changed"):
            sources.tv_row(client, spec, meta)

    def test_failed_collection_preserves_previous_input(self):
        with TemporaryDirectory() as tmp, redirect_stdout(StringIO()):
            path = Path(tmp) / "linked.jsonl"
            path.write_bytes(b"previous")
            with self.assertRaisesRegex(ValueError, "incomplete"):
                sources.save(path.parent, [], [{"error": "HTTP 503"}], sources.catalog(), "")
            self.assertEqual(path.read_bytes(), b"previous")
            self.assertTrue((path.parent / "source-status.json").exists())


class PilotBuildTests(unittest.TestCase):
    def test_rebuild_is_deterministic_and_changed_inputs_or_files_are_rejected(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            linked = root / "linked.jsonl"
            items = [dict(meta, document_id=media, language="en", retrieval_text="short sample")
                     for media, meta in sources.catalog().items()]
            linked.write_bytes(b"".join((json.dumps(item) + "\n").encode() for item in items))
            with patch.dict(pilot.SNAPSHOT, linked_sha256=file_digest(linked)):
                first = pilot.build(root / "a", 0, root)
                second = pilot.build(root / "b", 0, root)
                self.assertEqual(first, second)
                self.assertFalse(first["independent_test"])
                self.assertEqual(first["documents"], 40)
                self.assertEqual(pilot.build(root / "a", 0, root), first)
                out = root / "a" / "plots.jsonl.gz"
                out.write_bytes(b"damaged")
                with self.assertRaisesRegex(ValueError, "Corrupt"):
                    pilot.build(root / "a", 0, root)
                linked.write_bytes(linked.read_bytes() + b"\n")
                with self.assertRaisesRegex(ValueError, "differs"):
                    pilot.build(root / "c", 0, root)
                self.assertFalse((root / "c").exists())

    def test_snapshot_rejects_changed_content_with_internally_consistent_hash(self):
        with TemporaryDirectory() as tmp, patch.dict(pilot.SNAPSHOT, documents=1):
            file = Path(tmp) / "plots.jsonl.gz"
            file.write_bytes(gzip.compress(b"{}\n"))
            manifest = {"release_id": pilot.SNAPSHOT["release_id"], "documents": 1, "status": "validated",
                        "files": [{"path": file.name, "rows": 1, "sha256": file_digest(file)}]}
            with self.assertRaisesRegex(ValueError, "Public pilot differs"):
                pilot.verify_release(file.parent, manifest)

    def test_windows_cover_every_word_and_boundary(self):
        original = [str(n) for n in range(89)]
        chunks = list(pilot.windows(" ".join(original)))
        self.assertEqual([start for start, _ in chunks], [0, 38, 76])
        self.assertEqual({word for _, text in chunks for word in text.split()}, set(original))
        self.assertEqual(chunks[0][1].split()[-12:], chunks[1][1].split()[:12])
