"""Build the deployed feature set from article sections, descriptors and CMU credits."""
from array import array
from collections import defaultdict
from contextlib import closing
import io
import json
from pathlib import Path
import sqlite3
import sys
import tarfile
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np

from src import bm25, movie_rank
from src.cache import _checked, _code, _key, _publish
from src.movie_rank import ArticleIndex
from .defense_data import CMU, pinned
from .movie_catalog import ENRICHED, articles, e5_encoder, prepare_articles
from .movie_control import original, prepare_control
from .movie_vectors import WIDTH, passages, prepare_vectors


def metadata(allowed):
    fields, cast = defaultdict(list), set()
    with tarfile.open(pinned(CMU), "r:gz") as archive:
        def rows(filename):
            member = archive.getmember("MovieSummaries/" + filename)
            if not member.isreg() or member.size > 64_000_000:
                raise ValueError("Unexpected credit table")
            with io.TextIOWrapper(archive.extractfile(member), encoding="utf-8") as file:
                for line in file:
                    row = line.rstrip("\n").split("\t")
                    doc = "wiki:" + row[0]
                    if doc in allowed:
                        yield doc, row

        for doc, row in rows("movie.metadata.tsv"):
            for cell in row[6:9]:
                fields[doc].extend(json.loads(cell).values())
        for doc, row in rows("character.metadata.tsv"):
            if row[3] or row[8]:
                fields[doc].extend((row[3], row[8]))
                cast.add(doc)
    return {k: " ".join(dict.fromkeys(v)) for k, v in fields.items()}, len(cast)


def save_fields(path, key, index, actors, build_seconds):
    with TemporaryDirectory(dir=path.parent) as tmp:
        temp = Path(tmp) / path.name
        with closing(sqlite3.connect(temp)) as db, db:
            db.execute("CREATE TABLE fields(name TEXT, k1 REAL, b REAL, lengths BLOB)")
            db.execute("CREATE TABLE postings(name TEXT, word TEXT, entries BLOB)")
            db.execute("CREATE TABLE prior(values_blob BLOB)")
            db.execute("INSERT INTO prior VALUES (?)", (index.detail.astype('<f8').tobytes(),))
            for name, field in index.fields.items():
                db.execute("INSERT INTO fields VALUES (?,?,?,?)", (name, field.k1, field.b, field._lengths))
                db.executemany("INSERT INTO postings VALUES (?,?,?)",
                               ((name, w, p) for w, p in field._postings.items()))
        _publish(temp, path, key, movies_with_credits=actors, build_seconds=build_seconds)


def load_fields(path, ids, *, enriched_only=False):
    fields = {}
    with closing(sqlite3.connect(path)) as db:
        db.execute("PRAGMA query_only=ON")
        (raw,) = db.execute("SELECT values_blob FROM prior").fetchone()
        where = " WHERE name = 'enriched'" if enriched_only else ""
        for name, k1, b, lengths in db.execute("SELECT name,k1,b,lengths FROM fields" + where):
            field = bm25.BM25(k1, b)
            field._lengths = array("I", lengths)
            field._total_length = sum(field._lengths)
            field._groups = array("I", range(len(ids)))
            field._group_ids = {d: i for i, d in enumerate(ids)}
            fields[name] = field
        for name, word, entries in db.execute("SELECT name,word,entries FROM postings" + where):
            fields[name]._postings[word] = array("I", entries)
    return fields, np.frombuffer(raw, dtype="<f8")


def field_path(folder, articles_info, *, enriched_only=False):
    key = _key(articles_info["sha256"], sys.byteorder, array("I").itemsize, sys.version_info[:2],
               _code(bm25, movie_rank, sys.modules[__name__]), "enriched" if enriched_only else "full")
    return folder / ("fields-" + key + ".sqlite3"), key


def open_selected(folder=ENRICHED):
    """Reuse a full experiment's word index, or build only the deployed field on a fresh machine."""
    from src.third_rank import HalfBGE
    from .bge_vectors import bge_encoder, prepare_vectors as bge_vectors

    info = prepare_articles(folder)
    encoder = bge_encoder()
    english = bge_vectors(encoder, folder)
    matrix = np.memmap(folder / "bge-index.f32", mode="r", dtype="<f4", shape=(english["rows"], WIDTH))
    rows = list(articles(folder))
    ids = [row["target_id"] for row in rows]
    counts = [len(tuple(passages(row))) for row in rows]
    for small in (True, False):
        path, key = field_path(folder, info, enriched_only=small)
        if _checked(path, key):
            cached = load_fields(path, ids, enriched_only=True)
            index = movie_rank.SectionCatalog(rows, matrix, counts, {}, cached=cached, enriched_only=True)
            break
    else:
        started = perf_counter()
        fields, actors = metadata(set(ids))
        index = movie_rank.SectionCatalog(rows, matrix, counts, fields, enriched_only=True)
        path, key = field_path(folder, info, enriched_only=True)
        save_fields(path, key, index, actors, perf_counter()-started)
    return HalfBGE(index, encoder)


def open_movies(folder=ENRICHED, *, control=False):
    begin = perf_counter()
    model = e5_encoder()
    articles_info = prepare_articles(folder)
    info = prepare_vectors(model, folder)
    matrix = np.memmap(folder / "e5-index.f32", mode="r", dtype="<f4", shape=(info["rows"], WIDTH))
    rows = list(articles(folder))
    ids = [row["target_id"] for row in rows]
    counts = [len(tuple(passages(row))) for row in rows]
    extra, baseline = {}, None
    if control:
        baseline = prepare_control(model, folder)
        extra["control"] = np.memmap(folder / "e5-control.f32", mode="r", dtype="<f4",
                                     shape=(baseline["rows"], WIDTH))
        extra["control_counts"] = [len(tuple(passages(original(row)))) for row in rows]
    path, key = field_path(folder, articles_info)
    marker = _checked(path, key)
    if marker:
        index = ArticleIndex(rows, model, matrix, counts, {}, cached=load_fields(path, ids), **extra)
    else:
        started = perf_counter()
        fields, actors = metadata(set(ids))
        index = ArticleIndex(rows, model, matrix, counts, fields, **extra)
        save_fields(path, key, index, actors, perf_counter()-started)
    resources = dict(articles=articles_info, e5=info, control=baseline, words=_checked(path, key),
                     word_bytes=path.stat().st_size, words_cache_hit=bool(marker), start_seconds=perf_counter()-begin)
    return index, resources


if __name__ == "__main__":
    print(json.dumps(open_movies()[1], indent=2))
