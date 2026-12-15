"""Replay the shipped dialogue code and compare two candidate pools of the same maximum size."""
import argparse
from contextlib import closing
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter

from src.retrieval.dialogue import DEFAULT, DialogueIndex
from src.retrieval.lambdamart import SAVED
from src.retrieval.spoken import LIMIT, SpokenRanker
from .defense_metrics import percentile


def locate(items, target):
    return next((i for i, hit in enumerate(items, 1) if hit["target_id"] == target), None)


def check(index, source, folder=SAVED):
    model = SpokenRanker.load(index, folder)
    report = json.loads((folder / "spoken-test.json").read_bytes())
    if not model or report["input_sha256"] != sha256(source.read_bytes()).hexdigest():
        raise ValueError("This audit requires the frozen test source and its matching index")
    raw = [json.loads(line) for line in source.read_bytes().splitlines()]
    result = {}
    for part in ("short", "more"):
        reference = [r for r in report["ranks"] if r["part"] == part]
        same, old, new, times = 0, [], [], []
        for example, expected in zip(raw, reference, strict=True):
            query, target = example[part], example["target"]
            before = locate(index.search(query, 2*LIMIT), target)
            start = perf_counter()
            hits = model.search(index, query, 2*LIMIT)
            times.append((perf_counter()-start)*1000)
            after = locate(hits, target)
            if (before if before and before <= LIMIT else None) != expected["base"]:
                raise ValueError("Lexical ranking does not match the candidate cache")
            if after != expected["full"] or bool(hits and hits[0]["dialogue"]["verified"]) != expected["confirmed"]:
                raise ValueError("Serving and offline results disagree")
            same += int(before is not None and after is not None)
            old.append(before)
            new.append(after)
        result[part] = dict(n=len(raw), limit=2*LIMIT, lexical=sum(bool(r) for r in old),
                            expanded=sum(bool(r) for r in new), found_by_both=same,
                            p50_ms=round(percentile(times, 50), 2), p95_ms=round(percentile(times, 95), 2))
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("--index", type=Path, default=DEFAULT)
    parser.add_argument("--folder", type=Path, default=SAVED)
    args = parser.parse_args()
    with closing(DialogueIndex(args.index)) as db:
        print(json.dumps(check(db, args.source, args.folder), indent=2))
