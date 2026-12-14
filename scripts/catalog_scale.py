"""Measure the same lexical stage and dev queries on nested CMU catalogs."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import platform
from time import perf_counter_ns

import numpy as np

from src.bm25 import BM25
from src.scene_rank import lexical_scores, top
from .defense_baseline import fingerprint
from .defense_data import CMU, SEED, SOURCES, films, pinned, scenes
from .defense_metrics import latency, one_answer, summary
from .defense_topics import split_topics


def stable_order(ids):
    """Select whole movies by ID, never using questions, answer keys or model scores."""
    return sorted(ids, key=lambda movie: sha256(f"{SEED}/{movie}".encode()).digest())


def make_index(catalog, selected):
    index = BM25()
    movies, starts = [], []
    for movie, plot in catalog.items():
        if movie in selected:
            movies.append(movie)
            starts.append(index.size)
            for _, passage in scenes(plot):
                index.add(passage, movie)
    return index, movies, np.asarray(starts, dtype=np.int64)


def packed_bytes(index):
    """Payload of the posting, length and movie arrays only. Excludes Python objects."""
    return sum(len(a) * a.itemsize for a in index._postings.values()) + sum(
        len(a) * a.itemsize for a in (index._lengths, index._groups))


def rank(index, movies, starts, query):
    scores = lexical_scores(index, query)
    best = np.maximum.reduceat(scores, starts)
    return [movies[i] for i in top(best, 10, positive=True)]


def benchmark(catalog, selected, questions, repeats):
    begin = perf_counter_ns()
    index, movies, starts = make_index(catalog, selected)
    build_ns = perf_counter_ns() - begin
    # Warm up on the same inputs once. No label enters the search path.
    expected = {q["query_id"]: rank(index, movies, starts, q["text"]) for q in questions}
    durations = []
    for _ in range(repeats):
        for q in questions:
            begin = perf_counter_ns()
            hits = rank(index, movies, starts, q["text"])
            durations.append(perf_counter_ns() - begin)
            if hits != expected[q["query_id"]]:
                raise ValueError("Non-deterministic ranking")
    values = [one_answer(expected[q["query_id"]], q["correct"]) for q in questions]
    return dict(movies=len(movies), documents=index.size, packed_bytes=packed_bytes(index),
                vocab=len(index._postings), build_seconds=build_ns / 1e9,
                covered=sum(q["correct"] in selected for q in questions),
                top10_sha256=fingerprint(expected), metrics=summary(values),
                timing=latency(durations), search_ns=durations)


def run():
    catalog = {"wiki:" + wiki: plot for wiki, title, _, plot in films(pinned(CMU))
               if title.strip() and plot.strip()}
    if len(catalog) != 42207:
        raise ValueError("Unexpected corpus")
    order = stable_order(catalog)
    splits, _ = split_topics(set(catalog), splits=("train", "dev"))
    queries = [q for q in splits["dev"] if q["covered"]]
    if len(queries) != 98 or len({q["query_id"] for q in queries}) != 98:
        raise ValueError("Unexpected query sample")
    rows = []
    for n in (5000, 20000, len(order)):
        row = benchmark(catalog, set(order[:n]), queries, 3)
        rows.append(row)
        print(n, row["documents"], row["timing"], row["packed_bytes"], flush=True)
    ref = json.loads(Path("experiments/defense/baseline.json").read_text())["dev"]
    if rows[-1]["top10_sha256"] != ref["top10_sha256"] or rows[-1]["metrics"] != ref["results"]:
        raise ValueError("Full catalog must reproduce the published scalar BM25 dev ranking")
    return dict(seed=SEED, source_sha256=SOURCES[CMU][1], queries=len(queries), repeats=3,
                split="TREC 2023 dev, covered by full catalog", python=platform.python_version(),
                numpy=np.__version__, platform=platform.system(), arch=platform.machine(), rows=rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose an unused output path")
    data = run()
    args.output.parent.mkdir(exist_ok=True, parents=True)
    with args.output.open("x", encoding="utf-8") as out:
        json.dump(data, out, indent=2, allow_nan=False)
        out.write("\n")
