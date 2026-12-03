"""Offline persistence tests with invented documents and a tiny deterministic encoder."""
from contextlib import closing
from hashlib import sha256
import json
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from src.cache import open_dense, open_search
from src.search import KINDS, Search

try:
    import numpy as np
except ImportError:
    np = None


class CorpusFixture(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.cache = self.root / "index"
        self.model = self.root / "model"
        self.model.mkdir()
        (self.model / "weights").write_bytes(b"v1")
        self.release()

    def release(self, reverse=False):
        manifest = {"status": "validated", "release_id": "unit-test", "files": []}
        for kind, texts in zip(KINDS, [
                ["Идём домой", "Домой на поезде", "Рейс на Луну", "Рейс вернулся"],
                ["Рассказ про поезд"]]):
            rows = [{"document_id": f"{kind}-{i}", "record_type": kind, "release_id": "unit-test",
                     "title": f"Название {i}", "target_scope": "movie",
                     "target_id": f"tt{min(i, 2):07d}", "retrieval_text": text}
                    for i, text in enumerate(texts)]
            if reverse:
                rows.reverse()
            encoded = b"".join((json.dumps(row) + "\n").encode() for row in rows)
            path = self.root / (kind + ".jsonl")
            path.write_bytes(encoded)
            manifest["files"].append({"record_type": kind, "path": path.name, "rows": len(rows),
                                      "sha256": sha256(encoded).hexdigest()})
        (self.root / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")

    def index(self, kinds=KINDS):
        database = sqlite3.connect(":memory:")
        self.addCleanup(database.close)
        return open_search(self.root, database, kinds, self.cache)


class LexicalTests(CorpusFixture):
    def test_reopened_index_matches_fresh_search_without_tokenizing(self):
        with closing(sqlite3.connect(":memory:")) as oracle, closing(sqlite3.connect("")) as cold:
            expected = Search(self.root, oracle)
            first = open_search(self.root, cold, KINDS, self.cache)
            self.assertFalse(first.cache_hit)
            self.assertEqual(list(first.texts()), list(expected.texts()))
            with patch("src.bm25.BM25.add", side_effect=AssertionError("unexpected rebuild")):
                second = self.index()
            self.assertTrue(second.cache_hit)
            self.assertEqual(first.cache_key, second.cache_key)
            self.assertEqual(list(second.texts()), list(expected.texts()))
            self.assertEqual(second.counts, expected.counts)
            self.assertEqual(second.titles, expected.titles)
            for query in ("домой", "рейс вернулся", "рассказ", "неизвестно"):
                self.assertEqual(expected.bm25(query, 5), second.bm25(query, 5))

    def test_layer_and_order_change_keys_even_for_same_release_id(self):
        first = self.index()
        dialogue = self.index(KINDS[:1])
        self.assertNotEqual(dialogue.cache_key, first.cache_key)
        self.assertEqual(dialogue.lexical.size, 4)
        self.release(reverse=True)
        changed = self.index()
        self.assertNotEqual(changed.cache_key, first.cache_key)
        self.assertEqual(next(changed.texts()), "Рейс вернулся")

    def test_rejects_mutated_source_even_if_snapshot_exists(self):
        self.index()
        (self.root / "subtitle_fragment.jsonl").write_bytes(b"tampered")
        with self.assertRaisesRegex(ValueError, "Changed release file"):
            self.index()

    def test_corrupt_database_is_rebuilt(self):
        first = self.index()
        first.database.close()
        first.cache_path.write_bytes(b"broken")
        self.assertFalse(self.index().cache_hit)
        self.assertTrue(self.index().cache_hit)


class FakeEncoder:
    def __init__(self):
        self.documents = []

    def encode(self, texts, **kwargs):
        self.documents.extend(texts)
        return np.array([[len(text), text.count("о")] for text in texts], dtype=np.float32)


@unittest.skipIf(np is None, "Install NumPy for vector cache checks")
class VectorTests(CorpusFixture):
    def setUp(self):
        super().setUp()
        self.fake = FakeEncoder()
        loader = patch("src.models.load_encoder", return_value=self.fake)
        self.loader = loader.start()
        self.addCleanup(loader.stop)

    def test_warm_load_skips_documents_but_encodes_queries(self):
        first = open_dense(self.index(), self.model, self.cache, batch_size=2)
        self.assertFalse(first.cache_hit)
        self.assertEqual(len(self.fake.documents), 5)
        self.assertEqual(first.shape, (5, 2))
        expected = first.search(first.embed("Поезд"), 3)
        self.fake.documents.clear()
        warm = open_dense(self.index(), self.model, self.cache, batch_size=2)
        self.assertTrue(warm.cache_hit)
        self.assertEqual(warm.array_path, first.array_path)
        self.assertEqual(warm.search(warm.embed("Поезд"), 3), expected)
        self.assertEqual(self.fake.documents, ["Поезд"])

    def test_rebuild_on_same_length_corruption_model_change_or_reorder(self):
        index = self.index()
        first = open_dense(index, self.model, self.cache)
        first.array_path.write_bytes(b"X" * first.array_path.stat().st_size)
        self.assertFalse(open_dense(index, self.model, self.cache).cache_hit)
        (self.model / "weights").write_bytes(b"v2")
        changed = open_dense(index, self.model, self.cache)
        self.assertFalse(changed.cache_hit)
        self.assertNotEqual(changed.cache_key, first.cache_key)
        self.release(reverse=True)
        reordered = open_dense(self.index(), self.model, self.cache)
        self.assertFalse(reordered.cache_hit)
        self.assertNotEqual(reordered.cache_key, changed.cache_key)

    def test_invalid_result_never_published(self):
        index = self.index()
        with patch.object(self.fake, "encode", return_value=np.full((5, 2), np.nan)):
            with self.assertRaisesRegex(ValueError, "invalid vectors"):
                open_dense(index, self.model, self.cache)
        self.assertFalse(list(self.cache.glob("dense-*")))
        self.assertFalse(open_dense(index, self.model, self.cache).cache_hit)

    def test_remote_revision_must_be_identifiable(self):
        index = self.index()
        with self.assertRaisesRegex(ValueError, "revision"):
            open_dense(index, "unresolved/model", self.cache)
        self.fake.cache_fingerprint = "revision-1"
        self.assertFalse(open_dense(index, "unresolved/model", self.cache).cache_hit)
        self.assertTrue(open_dense(index, "unresolved/model", self.cache).cache_hit)
        self.fake.cache_fingerprint = "revision-2"
        self.assertFalse(open_dense(index, "unresolved/model", self.cache).cache_hit)
