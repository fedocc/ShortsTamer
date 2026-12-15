"""Disk-backed sparse postings for the supplemental catalog. No labels or video metadata."""
from contextlib import closing
import json
from pathlib import Path
import sqlite3
import sys
from tempfile import TemporaryDirectory
import zlib

from src import bm25, movie_rank
from src.cache import _checked, _code, _key, _publish
from .corpus_release import read_rows
from .wide_catalog import WIDE, prepare_extra


def write_articles(db, rows):
    index = bm25.BM25(b=.45)
    db.executescript("""
        CREATE TABLE article (position INTEGER PRIMARY KEY, target TEXT NOT NULL UNIQUE,
                              size INTEGER NOT NULL, content BLOB NOT NULL);
        CREATE TABLE terms (word TEXT PRIMARY KEY, posting BLOB NOT NULL) WITHOUT ROWID;
    """)

    def articles():
        for row in rows:
            text = " ".join(row[k] for k in ("title", "lead", "article_plot", "cast"))
            i = index.add(movie_rank.terms(text), row["target_id"])
            data = json.dumps(row, ensure_ascii=False, separators=(",", ":")).encode()
            yield i, row["target_id"], index._lengths[i], zlib.compress(data, 1)
            if (i + 1) % 25000 == 0:
                print(f"Wide BM25: {i+1} articles", flush=True)

    db.executemany("INSERT INTO article VALUES (?,?,?,?)", articles())
    db.executemany("INSERT INTO terms VALUES (?,?)",
                   ((word, index._postings[word]) for word in sorted(index._postings)))
    return index.size


def prepare_words(folder=WIDE):
    info = prepare_extra(folder)
    key = _key(info["sha256"], sys.byteorder, _code(bm25, movie_rank, sys.modules[__name__]))
    dest = folder / "extra-words.sqlite3"
    if _checked(dest, key):
        return dest
    with TemporaryDirectory(dir=folder) as temp:
        path = Path(temp) / dest.name
        with closing(sqlite3.connect(path)) as db, db:
            count = write_articles(db, read_rows(folder / "extra.gz"))
        if count != info["rows"]:
            raise ValueError("Incomplete supplemental word index")
        _publish(path, dest, key, rows=count)
    return dest


if __name__ == "__main__":
    print(prepare_words())
