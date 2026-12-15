"""Generate candidate matrices without making the query labels available to the retriever."""
import argparse
from contextlib import closing
from dataclasses import dataclass
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from src.retrieval.candidates import CandidateSearch, DEPTH, FEATURES
from src.retrieval.catalog import open_catalog
from src.scene_rank import top
from .defense_topics import split_topics
from .movie_index import open_selected
from .tot24 import tasks as development

BASELINES = ("bm25", "dense", "hybrid", "strict_hybrid", "story", "opening", "broad", "focus", "intro", "rrf")


@dataclass
class Group:
    query_id: str
    correct: str
    covered: bool
    ids: list
    features: np.ndarray
    ranks: dict
    ms: float = 0.


def topics(catalog, test=False):
    if test:
        from .tot25 import tasks
        return tasks(catalog.groups)[0]
    prior, _ = split_topics(catalog.groups)
    train = sum(prior.values(), [])
    dev = development(catalog.groups)[0]["real"]
    if {r["correct"] for r in dev}.intersection(r["correct"] for r in train):
        raise ValueError("Movie overlap between training and selection")
    return {"train": train, "dev": dev}


def rank(ids, correct):
    return ids.index(correct) + 1 if correct in ids else None


def collect(search, questions):
    rows = []
    catalog = search.catalog
    for q in questions:
        started = perf_counter()
        pool = search.retrieve(q["text"])
        elapsed = (perf_counter()-started)*1000
        # Gold is joined *after* obtaining all features and positions.
        ids = [catalog.ids[i] for i in pool.ids]
        if len(set(ids)) != len(ids):
            raise ValueError("Duplicate candidate ID")
        baseline = {k: [catalog.ids[i] for i in top(pool.values[k], DEPTH, positive=True)] for k in BASELINES}
        ranks = {k: rank(run, q["correct"]) for k, run in baseline.items()}
        ranks["proposal"] = rank(ids, q["correct"])
        rows.append(Group(q["query_id"], q["correct"], q["covered"], ids, pool.features, ranks, elapsed))
        if len(rows) % 50 == 0:
            print(f"Candidates: {len(rows)}/{len(questions)}", flush=True)
    return rows


def save(path, fingerprint, groups):
    meta = dict(features=list(FEATURES), catalog=fingerprint, depth=DEPTH,
                groups=[{k: v for k, v in vars(row).items() if k != "features"} for row in groups])
    with path.open("wb") as file:
        np.savez_compressed(file, meta=json.dumps(meta), matrix=np.vstack([q.features for q in groups]))


def load(path):
    with np.load(path, allow_pickle=False) as data:
        meta, matrix = json.loads(str(data["meta"])), data["matrix"]
    if meta["features"] != list(FEATURES) or meta["depth"] != DEPTH:
        raise ValueError("Stale training features")
    start, groups = 0, []
    for row in meta["groups"]:
        end = start + len(row["ids"])
        groups.append(Group(**row, features=matrix[start:end]))
        start = end
    if matrix.shape != (start, len(FEATURES)) or not np.isfinite(matrix).all():
        raise ValueError("Invalid training matrix")
    return meta["catalog"], groups


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--wide", action="store_true")
    parser.add_argument("--test", action="store_true", help="Only after freezing the model on 2024")
    args = parser.parse_args()
    args.output.mkdir(exist_ok=True, parents=True)
    with closing(open_catalog(open_selected(), wide=args.wide)) as catalog:
        search = CandidateSearch(catalog)
        print(f"Films and articles: {len(catalog.ids)}, {catalog.fingerprint}", flush=True)
        for group, questions in topics(catalog, args.test).items():
            print(group, len(questions), flush=True)
            result = collect(search, questions)
            save(args.output / (group + ".npz"), catalog.fingerprint, result)
            print("Covered", sum(r.covered for r in result), "retrieved",
                  sum(r.ranks["proposal"] is not None for r in result), flush=True)


if __name__ == "__main__":
    main()
