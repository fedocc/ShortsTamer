"""Replay paired subtitle fragments. Store counts only, never raw scenes, text or video IDs."""
import argparse
from collections import Counter
from contextlib import closing
import json
from pathlib import Path
from random import Random
from time import perf_counter

from src.bm25 import _tokens
from src.retrieval.dialogue import DEFAULT, DialogueIndex
from .defense_data import SEED
from .defense_metrics import percentile


def generate(index, per_scope, exclude=()):
    """Use different works for every positive. Mix halves of two works as a rejection control."""
    random = Random(SEED)
    by, seen, windows = Counter(), set(), []
    for pos in random.sample(range(index.n), min(index.n, per_scope*100)):
        row = index._row(pos)
        key, scope = row["target_id"], row["target_scope"]
        if (row["record_type"] != "subtitle_fragment" or scope not in ("episode", "movie")
                or row.get("language") != "ru" or key in exclude or key in seen or by[scope] == per_scope):
            continue
        tokens = list(_tokens(row["text"]))
        if len(tokens) < 16:
            continue
        left = random.randrange(len(tokens) - 15)
        words = tokens[left:left+16]
        by[scope] += 1
        seen.add(key)
        # Controlled ASR-like deletions. The first five tokens are a prefix of the longer observation.
        retained = [t for i, t in enumerate(words) if i not in (2, 8, 12)]
        windows.append(words)
        yield dict(target=key, scope=scope, short=" ".join(retained[:5]), more=" ".join(retained))
        if len(seen) == per_scope*2:
            break
    if len(seen) != per_scope*2:
        raise ValueError("Too few distinct works in the local index")
    for a, b in zip(windows[::2], windows[1::2], strict=True):
        yield dict(target=None, scope="montage", more=" ".join(a[:6] + b[-6:]))


def replay(index, cases, ranker=None):
    groups, switches = {}, Counter()
    for example in cases:
        target = example["target"]
        scope = example["scope"]
        if not (isinstance(scope, str) and (target is None or isinstance(target, str))):
            raise ValueError("Invalid reference")
        previous = None
        for part in ("short", "more"):
            if part not in example:
                continue
            start = perf_counter()
            hits = ranker.search(index, example[part]) if ranker else index.search(example[part])
            elapsed = (perf_counter()-start)*1000
            rank = next((i+1 for i, row in enumerate(hits)
                         if target and target in (row["target_id"], row.get("series_imdb_id"))), None)
            proof = bool(hits and hits[0]["dialogue"]["verified"])
            group = groups.setdefault(f"{scope}-{part}", {"totals": Counter(), "elapsed": []})
            group["elapsed"].append(elapsed)
            if target:
                group["totals"].update(dict(hit1=int(rank == 1), hit10=int(rank is not None),
                                           wrong_confirmation=int(proof and rank != 1)))
                if previous is not None:
                    switches["improved" if rank == 1 and not previous else
                             "lost" if rank != 1 and previous else "unchanged"] += 1
                previous = rank == 1
            group["totals"].update(n=1, confirmed=int(proof))
    return dict(release=index.release, seed=SEED, transitions=dict(switches),
                groups={k: dict(v["totals"], **{f"p{p}_ms": round(percentile(v["elapsed"], p), 1)
                                                 for p in (50, 95)}) for k, v in groups.items()})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--index", type=Path, default=DEFAULT)
    parser.add_argument("--spoken", action="store_true", help="Use the frozen spoken dialogue ranker")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--per-scope", type=int, help="Positive synthetic queries per scope (film and episode)")
    group.add_argument("--cases", type=Path, help="Local JSONL with target, scope, short, more")
    parser.add_argument("--exclude-first", type=int, default=0,
                        help="Omit the works seen in an earlier synthetic run of N samples per scope")
    args = parser.parse_args()
    if args.exclude_first < 0 or (args.cases and args.exclude_first):
        parser.error("--exclude-first can only be used with a synthetic run")
    with closing(DialogueIndex(args.index)) as index:
        if args.cases:
            cases = [json.loads(line) for line in args.cases.read_text(encoding="utf-8").splitlines()]
        elif args.per_scope > 0:
            excluded = {item["target"] for item in generate(index, args.exclude_first) if item["target"]}
            cases = generate(index, args.per_scope, exclude=excluded)
        else:
            parser.error("--per-scope must be positive")
        ranker = None
        if args.spoken:
            from src.retrieval.spoken import SpokenRanker
            ranker = SpokenRanker.load(index)
            if not ranker:
                raise ValueError("The spoken model requires a matching dialogue release")
        print(json.dumps(dict(replay(index, cases, ranker), excluded_per_scope=args.exclude_first,
                              spoken=args.spoken), indent=2))


if __name__ == "__main__":
    main()
