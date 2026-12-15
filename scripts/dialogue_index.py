"""Build the optional local dialogue index from a validated project release."""
import argparse
from collections import Counter
from contextlib import closing
import json
from pathlib import Path
import sqlite3
import sys
from tempfile import TemporaryDirectory
import zlib

from src.bm25 import BM25
from src.retrieval.dialogue import DEFAULT, DialogueIndex
from src.search import KINDS, evidence
from .corpus_release import file_digest, iter_documents, load_manifest


def windows(root, kinds=KINDS, seen=()):
    """Check inherited releases too. Additions must keep the original identity and times."""
    root = Path(root).resolve()
    if root in seen:
        raise ValueError("Cycle in corpus release ancestry")
    manifest = load_manifest(root)
    if parent := manifest.get("base_release"):
        base = (root / parent["directory"]).resolve()
        if (file_digest(base / "manifest.json") != parent["manifest_sha256"]
                or load_manifest(base)["release_id"] != parent["release_id"]):
            raise ValueError("Unexpected parent release")
        inherit = tuple(k for k in kinds if k not in parent.get("replace_record_types", ()))
        if inherit:
            yield from windows(base, inherit, (*seen, root))
    yield from iter_documents(root, kinds)


def with_movie_years(root):
    # Plot-only records can lack dates. A join by the release's stable ID
    # avoids guessing a remake year from the spelling of a title.
    years = {row["target_id"]: row["year"] for row in windows(root, ("entity",))
             if row.get("target_scope") == "movie" and type(row.get("year")) is int}
    for row in windows(root):
        if row.get("target_scope") == "movie" and not row.get("year") and row["target_id"] in years:
            row = dict(row, year=years[row["target_id"]])
        yield row


def populate(db, rows, release, digest):
    index, counts = BM25(), Counter()
    db.executescript("""
        CREATE TABLE documents(position INTEGER PRIMARY KEY, text BLOB, evidence BLOB);
        CREATE TABLE bm25_state(metadata TEXT, lengths BLOB, groups BLOB);
        CREATE TABLE bm25_postings(token TEXT PRIMARY KEY, posting BLOB);
        CREATE TABLE search_state(state TEXT);
        CREATE TABLE index_manifest(value TEXT);
    """)

    def packed():
        for row in rows:
            text = row["retrieval_text"]
            if not text.strip():
                continue
            position = index.add(text, (row["target_scope"], row["target_id"]))
            counts[row["record_type"]] += 1
            hit = evidence(row)
            hit.pop("source_path", None)
            meta = json.dumps(hit, ensure_ascii=False, separators=(",", ":"))
            yield position, zlib.compress(text.encode(), 1), zlib.compress(meta.encode(), 1)
            if (position + 1) % 100000 == 0:
                print(f"Dialogue: {position+1} windows", flush=True)

    db.executemany("INSERT INTO documents VALUES (?,?,?)", packed())
    metadata = dict(k1=index.k1, b=index.b, total_length=index._total_length, targets=list(index._group_ids),
                    byteorder=sys.byteorder, itemsize=index._lengths.itemsize)
    db.execute("INSERT INTO bm25_state VALUES (?,?,?)", (json.dumps(metadata), index._lengths, index._groups))
    db.executemany("INSERT INTO bm25_postings VALUES (?,?)", index._postings.items())
    state = dict(release_id=release, counts=counts, encoding="zlib-utf8")
    manifest = dict(schema_version=2, corpus_release_id=release, corpus_manifest_sha256=digest, layer="all")
    db.execute("INSERT INTO search_state VALUES (?)", (json.dumps(state),))
    db.execute("INSERT INTO index_manifest VALUES (?)", (json.dumps(manifest),))
    return counts


def prepare(corpus, path=DEFAULT):
    """Reuse only a matching local release. Never replace a different index on startup."""
    if not path.exists():
        return build(corpus, path)
    digest = file_digest(corpus / "manifest.json")
    with closing(DialogueIndex(path)) as current:
        if current.digest != digest or current.release != load_manifest(corpus)["release_id"]:
            raise ValueError("A different release is already installed. Use scripts.dialogue_index --out "
                             "with a new path and start the server with --dialogue-index.")
        return current.counts


def build(corpus, path=DEFAULT):
    release = load_manifest(corpus)["release_id"]
    digest = file_digest(corpus / "manifest.json")
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=path.parent) as temp:
        dest = Path(temp) / path.name
        with closing(sqlite3.connect(dest)) as db, db:
            counts = populate(db, with_movie_years(corpus), release, digest)
        with closing(DialogueIndex(dest)) as check:
            if check.counts != counts:
                raise ValueError("Dialogue verification failed")
        dest.replace(path)
    return dict(counts)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("corpus", type=Path)
    parser.add_argument("--out", type=Path, default=DEFAULT)
    args = parser.parse_args()
    print(build(args.corpus, args.out))
