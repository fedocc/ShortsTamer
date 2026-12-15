"""Independent check of the two frozen rankers and the discarded two-catalog vote."""
import argparse
from contextlib import closing
from hashlib import sha256
import json
from pathlib import Path

from src.retrieval.candidates import CandidateSearch
from src.retrieval.catalog import Catalog, open_catalog
from src.retrieval.lambdamart import LambdaMART, order
from .movie_index import open_selected
from .retrieval_data import collect, load, rank, save
from .tot24 import tasks
from .train_retrieval import metrics


def synthetic(core, wide):
    """Fetch no 2025 questions. Never use these additional 2024 questions for fitting."""
    with closing(open_catalog(open_selected())) as full:
        for catalog, folder in [(Catalog(full.core), core), (full, wide)]:
            data = tasks(catalog.groups)[0]
            seen = {q["correct"] for q in data["real"]}
            cases = [q for q in data["synthetic"] if q["correct"] not in seen]
            groups = collect(CandidateSearch(catalog), cases)
            save(folder / "synthetic.npz", catalog.fingerprint, groups)


def ordered(folder, split):
    fingerprint, groups = load(folder / (split + ".npz"))
    model = LambdaMART(json.loads((folder / "model.json").read_bytes()), fingerprint)
    result = {}
    for q in groups:
        if q.query_id in result:
            raise ValueError("Duplicate query in diagnostic")
        indices = order(model.scores(q.features), q.features)
        result[q.query_id] = (q, [q.ids[i] for i in indices])
    return result


def compare(core, wide, split):
    small, large = ordered(core, split), ordered(wide, split)
    if small.keys() != large.keys():
        raise ValueError("Different query IDs")
    rows = []
    for key, (question, new) in large.items():
        previous, old = small[key]
        target = question.correct
        if previous.correct != target:
            raise ValueError("Mismatched targets")
        votes = {}
        for ids, weight in [(new, .55), (old, .45)]:
            for i, doc in enumerate(ids, 1):
                votes[doc] = votes.get(doc, 0.) + weight/i
        merged = sorted(votes, key=votes.get, reverse=True)
        rows.append(dict(query_id=key, correct=target, core_hybrid=previous.ranks["hybrid"],
                         wide_hybrid=question.ranks["hybrid"], core=rank(old, target),
                         wide=rank(new, target), merged=rank(merged, target)))
    return rows


def check(core, wide, out):
    out.mkdir(exist_ok=True, parents=True)
    data = {}
    ids = set()
    for split in ("train", "dev", "synthetic", "community", "elicited"):
        a, b = [load(path / (split + ".npz"))[1] for path in (core, wide)]
        keys = [(q.query_id, q.correct) for q in a]
        if keys != [(q.query_id, q.correct) for q in b] or len(set(k for k, _ in keys)) != len(a):
            raise ValueError("Query identity mismatch")
        if ids.intersection(q.correct for q in a):
            raise ValueError("Repeat target across splits")
        ids.update(q.correct for q in a)
        if split == "train":
            data["train"] = [dict(query_id=k, correct=v) for k, v in keys]
        if split in ("dev", "synthetic"):
            rows = compare(core, wide, split)
            report = {key: metrics([r[key] for r in rows])
                      for key in ("core_hybrid", "wide_hybrid", "core", "wide", "merged")}
            data[split] = dict(core_covered=sum(q.covered for q in a), wide_covered=sum(q.covered for q in b),
                               metrics=report, ranks=rows)
            for key, m in report.items():
                print(split, key, m["hit1"], m["hit10"], round(m["ndcg10"], 4))
    data["models"] = {name: sha256((folder / "model.json").read_bytes()).hexdigest()
                      for name, folder in [("core", core), ("wide", wide)]}
    (out / "catalog-check.json").write_text(json.dumps(data, separators=(",", ":"))+"\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("core", type=Path)
    parser.add_argument("wide", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--collect", action="store_true", help="Build both caches for TREC 2024 synthetic")
    args = parser.parse_args()
    if args.collect:
        synthetic(args.core, args.wide)
    check(args.core, args.wide, args.out)
