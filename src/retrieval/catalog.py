"""Shared numeric row order, including optional long-tail film and TV articles."""
from hashlib import sha256
import json
from pathlib import Path
import sqlite3
import zlib

import numpy as np

from ..movie_rank import MovieEvidence


class Supplement:
    def __init__(self, path, vectors):
        self.db = sqlite3.connect(Path(path).resolve().as_uri() + "?mode=ro", uri=True, check_same_thread=False)
        try:
            self.db.execute("PRAGMA query_only=ON")
            records = self.db.execute("SELECT target, size FROM article ORDER BY position")
            keys, sizes = zip(*records)
            self.ids = list(keys)
            self.lengths = np.asarray(sizes, dtype=np.uint32)
            if len(keys) != len(vectors):
                raise ValueError("Mismatched supplemental indexes")
            self.vectors = vectors
        except Exception:
            self.close()
            raise

    def close(self):
        self.db.close()

    def row(self, i):
        (raw,) = self.db.execute("SELECT content FROM article WHERE position=?", (int(i),)).fetchone()
        return json.loads(zlib.decompress(raw))

    def posting(self, word):
        entry = self.db.execute("SELECT posting FROM terms WHERE word=?", (word,)).fetchone()
        return entry[0] if entry else b""


class Catalog:
    """One position per work. Sparse and dense stages see precisely the same catalog."""

    def __init__(self, core, extra=None):
        self.core, self.extra = core, extra
        self.field = core.base.fields["enriched"]
        self.boundary = len(core.ids)
        self.ids = core.ids + (extra.ids if extra else [])
        self.groups = {key: i for i, key in enumerate(self.ids)}
        self.fingerprint = sha256("\n".join(self.ids).encode()).hexdigest()
        self.lengths = np.frombuffer(self.field._lengths, np.uint32)
        if extra:
            self.lengths = np.concatenate([self.lengths, extra.lengths])
        if len(self.groups) != len(self.ids) or len(self.lengths) != len(self.ids):
            raise ValueError("Inconsistent catalog identifiers")

    def close(self):
        if self.extra:
            self.extra.close()

    def postings(self, word):
        base = self.field._postings.get(word, b"")
        docs, counts = np.frombuffer(base, np.uint32).reshape(-1, 2).T
        if not self.extra:
            return docs, counts
        more, freq = np.frombuffer(self.extra.posting(word), np.uint32).reshape(-1, 2).T
        return np.concatenate([docs, more + self.boundary]), np.concatenate([counts, freq])

    def row(self, i):
        return self.core.base.rows[i] if i < self.boundary else self.extra.row(i - self.boundary)

    def hit(self, i, value, similarities):
        if i < self.boundary:
            evidence = MovieEvidence({}, similarities, 1, {})
            return self.core.base.resolve(evidence, [(i, value)], family="bge")[0]
        row = self.row(i)
        item = {key: row[key] for key in ("target_id", "title", "target_scope", "year") if key in row}
        return dict(item, record_type="plot_chunk", score=float(value), language="en",
                    origin="TREC 2023", document_id=row["target_id"] + "/summary",
                    source_url="https://en.wikipedia.org/?curid=" + row["target_id"][5:],
                    text=row["article_plot"] or row["lead"])


def open_catalog(core, wide=True):
    if not wide:
        return Catalog(core)
    from scripts.wide_catalog import prepare_wide_vectors
    from scripts.wide_words import prepare_words
    return Catalog(core, Supplement(prepare_words(), prepare_wide_vectors(core.encoder)))
