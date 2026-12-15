"""Replay a frozen V4 ranker on candidate matrices. No fitting or model selection."""
import argparse
from hashlib import sha256
import json
from math import log2
from pathlib import Path
from time import perf_counter

import numpy as np

from src.retrieval.cascade import assess
from src.retrieval.lambdamart import LambdaMART, order
from .defense_metrics import paired
from .retrieval_data import load, rank
from .train_retrieval import metrics

ARCHIVE = Path("experiments/defense")
SETS = ("dev", "community", "elicited")


def original(group):
    file = ARCHIVE / f"third-{group}-ranks.jsonl"
    rows = [json.loads(line) for line in file.read_text(encoding="utf-8").splitlines()]
    result = {q["query_id"]: (q["correct"], q["ranks"]["half_bge"]) for q in rows}
    if not result or len(result) != len(rows):
        raise ValueError("Missing or repeated V3 topic")
    return result


def compare(rows, before, after):
    def gain(key):
        return [{"ndcg_at_10": 1 / log2(r+1) if r and r <= 10 else 0.}
                for row in rows for r in [row[key]]]

    return paired(gain(before), gain(after), [row["correct"] for row in rows])


def benchmark(row, model, prior):
    started = perf_counter()
    scores = model.scores(row.features)
    indices = order(scores, row.features)
    elapsed = (perf_counter()-started)*1000
    info = assess(scores[indices], row.features[indices])
    result = [row.ids[i] for i in indices]
    archived = prior.get(row.query_id)
    if archived and (archived[0] != row.correct or not row.covered):
        raise ValueError("Query identity or coverage drift")
    reranked = rank(result, row.correct)
    if (reranked is None) != (row.ranks["proposal"] is None):
        raise ValueError("The reranker cannot add or lose a candidate")
    # Only IDs, positions and the decision survive. Exclude source texts and timings.
    positions = dict(query_id=row.query_id, correct=row.correct, in_v3=bool(archived), covered=row.covered,
                     v3=archived[1] if archived else None, **row.ranks, v4=reranked, weak=info["needs_more"])
    return positions, elapsed


def summarize(rows):
    if not rows:
        return {"n": 0}
    methods = ["v3", "bm25", "dense", "hybrid", "strict_hybrid", "story", "opening", "broad",
               "focus", "intro", "rrf", "proposal", "v4"]
    # Archived runs stop at 10. A missing rank is never extrapolated past that cutoff.
    report = {name: metrics([r[name] for r in rows]) for name in methods}
    for cutoff in (50, 100, 160, 256):
        report["v3"].pop(f"hit{cutoff}")
    report["retry"] = {key: metrics([r["v4"] for r in rows if r["weak"] == weak])
                       for key, weak in (("weak", True), ("other", False))}
    report["n"] = len(rows)
    report["new_top10"] = sum((r["hybrid"] or 999) > 10 >= (r["v4"] or 999) for r in rows)
    report["lost_top10"] = sum((r["v4"] or 999) > 10 >= (r["hybrid"] or 999) for r in rows)
    return report


def statistics(rows):
    groups = {"all": rows, "common": [r for r in rows if r["in_v3"]],
              "additional": [r for r in rows if not r["in_v3"] and r["covered"]]}
    report = {key: summarize(values) for key, values in groups.items()}
    report["paired"] = {key: compare(rows, key, "v4") for key in ("v3", "hybrid")}
    return report


def times(values):
    return {f"p{p}_ms": round(float(np.percentile(values, p)), 3) for p in (50, 95)}


def evaluate(folder, model_file, groups, out):
    out.mkdir(exist_ok=True, parents=True)
    spec = model_file.read_bytes()
    report = {"model_sha256": sha256(spec).hexdigest()}
    seen = set()
    for group in groups:
        digest, questions = load(folder / (group + ".npz"))
        prior = original(group)
        model = LambdaMART(json.loads(spec), digest)
        if len(set(q.query_id for q in questions)) != len(questions) or seen.intersection(q.correct for q in questions):
            raise ValueError("Duplicate query or movie leakage across evaluated sets")
        seen.update(q.correct for q in questions)
        outputs = [benchmark(q, model, prior) for q in questions]
        rows, elapsed = map(list, zip(*outputs, strict=True))
        if sum(row["in_v3"] for row in rows) != len(prior):
            raise ValueError("The evaluation dropped archived questions")
        record = out / (group + "-ranks.jsonl")
        record.write_bytes("".join(json.dumps(r, separators=(",", ":"))+"\n" for r in rows).encode())
        table = statistics(rows)
        table["ranks_sha256"] = sha256(record.read_bytes()).hexdigest()
        table["candidates"] = times([q.ms for q in questions])
        table["trees"] = times(elapsed)
        report[group] = table
        print(group, "v3, hybrid, proposal, v4 (Hit@1, Hit@10, nDCG@10)", flush=True)
        for subset in ("all", "common", "additional"):
            rs = table[subset]
            if rs["n"]:
                print(subset, rs["n"], *[(rs[key]["hit1"], rs[key]["hit10"], round(rs[key]["ndcg10"], 4))
                                          for key in ("v3", "hybrid", "proposal", "v4")])
    (out / "metrics.json").write_text(json.dumps(report, indent=2)+"\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--model", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--dev-only", action="store_true")
    args = parser.parse_args()
    evaluate(args.folder, args.model or args.folder / "model.json", SETS[:1] if args.dev_only else SETS,
             args.out or args.folder)
