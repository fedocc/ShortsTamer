"""Train an optional Russian dialogue ranker, or evaluate its frozen checkpoint on other variants."""
import argparse
from contextlib import closing
from hashlib import sha256
import json
from math import log2
from pathlib import Path
from time import perf_counter

import numpy as np

from src.bm25 import _tokens
from src.retrieval.dialogue import DEFAULT, DialogueIndex
from src.retrieval.spoken import FEATURES, LIMIT, SpokenRanker, candidates, features
from .alternate_dialogue import split
from .defense_data import SEED
from .defense_metrics import paired
from .train_retrieval import metrics, tree


def collect(folder, name, index):
    """Match the serving path, and attach source IDs only after scoring the unlabelled text."""
    data = (folder / f"{name}.jsonl").read_bytes()
    rows, matrices = [], []
    covered = set(index.targets)
    for i, line in enumerate(data.splitlines()):
        example = json.loads(line)
        if split(example["group"]) != name or (example["scope"], example["target"]) not in covered:
            raise ValueError("Wrong partition or unavailable source in the alternate track set")
        for part in ("short", "more"):
            started = perf_counter()
            text = example[part]
            hits, matrix = candidates(index, text, expand=name != "train")
            direct = matrix is None and bool(hits)
            if matrix is None:
                query = tuple(_tokens(text))[-32:]
                matrix = features(query, index._terms(query), hits)
            elapsed = (perf_counter()-started)*1000
            matrices.append(matrix)
            keys = [h["target_id"] for h in hits]
            if len(set(keys)) != len(keys):
                raise ValueError("Duplicate candidate in dialogue pool")
            base = sum(not hit["dialogue"].get("expanded") for hit in hits)
            answer = keys.index(example["target"]) if example["target"] in keys else None
            rows.append(dict(part=part, scope=example["scope"], group=example["group"],
                             direct=direct, target=answer, base=base, n=len(keys), ms=elapsed))
        if (i+1) % 200 == 0:
            print(name, i+1, "pairs", flush=True)
    metadata = dict(features=list(FEATURES), digest=index.digest, input=sha256(data).hexdigest(),
                    release=index.release, split=name, rows=rows)
    np.savez_compressed(folder / f"spoken-{name}.npz", metadata=json.dumps(metadata), matrix=np.vstack(matrices))


def read(folder, name):
    with np.load(folder / f"spoken-{name}.npz", allow_pickle=False) as archive:
        meta, matrix = json.loads(str(archive["metadata"])), archive["matrix"]
    rows = meta.pop("rows")
    if (meta["features"] != list(FEATURES) or meta["split"] != name or
            meta["input"] != sha256((folder / f"{name}.jsonl").read_bytes()).hexdigest() or
            matrix.shape != (sum(r["n"] for r in rows), len(FEATURES)) or not np.isfinite(matrix).all()):
        raise ValueError("Stale dialogue features")
    start = 0
    for row in rows:
        stop = start + row["n"]
        row["features"] = matrix[start:stop]
        start = stop
    return meta, rows


def train(metadata, rows):
    import lightgbm as lgb

    if metadata["split"] != "train" or any(split(r["group"]) != "train" for r in rows):
        raise ValueError("Only training source groups are allowed")
    # Use all of the at most 47 hard negatives. Never insert an absent answer.
    examples = [r for r in rows if r["target"] is not None and r["n"] > 1]
    sizes = [r["n"] for r in examples]
    if not examples or max(sizes) > LIMIT:
        raise ValueError("Expected lexical candidate groups")
    matrix = np.vstack([r["features"] for r in examples])
    y = np.concatenate([(np.arange(r["n"]) == r["target"]).astype(np.int32) for r in examples])
    dataset = lgb.Dataset(matrix, label=y, group=sizes, feature_name=list(FEATURES))
    params = dict(objective="lambdarank", metric="ndcg", eval_at=[10], lambdarank_truncation_level=13,
                  label_gain=[0, 1], learning_rate=.055, num_leaves=7, max_depth=3, min_data_in_leaf=25,
                  lambda_l2=2., min_gain_to_split=.01, feature_fraction=.85,
                  seed=SEED, deterministic=True, force_col_wise=True, num_threads=2, verbosity=-1)
    model = lgb.train(params, dataset, num_boost_round=120)
    spec = dict(schema=1, catalog_sha256=metadata["digest"], objective="lambdarank", features=list(FEATURES),
                seed=SEED, release=metadata["release"], groups=len(sizes), negatives=len(y)-len(sizes),
                lightgbm=lgb.__version__, policy="lexical-48", training=metadata["input"],
                trees=[tree(item["tree_structure"]) for item in model.dump_model()["tree_info"]])
    portable = SpokenRanker(spec, metadata["digest"])
    np.testing.assert_allclose(portable.predict(matrix), model.predict(matrix, raw_score=True, num_threads=2),
                               rtol=1e-11, atol=1e-11)
    return spec


def ranking(rows, model):
    predictions = model.predict(np.vstack([r["features"] for r in rows]))
    positions, start = [], 0
    for row in rows:
        stop = start + row["n"]
        scores = predictions[start:stop]
        start = stop
        answer = row["target"]

        def position(limit):
            if answer is None or answer >= limit:
                return None
            if row["direct"]:
                return answer+1
            return np.argsort(-scores[:limit], kind="stable").tolist().index(answer)+1

        base = answer+1 if answer is not None and answer < row["base"] else None
        positions.append(dict(scope=row["scope"], part=row["part"], base=base, trees=position(row["base"]),
                              full=position(row["n"]), confirmed=row["direct"] and row["part"] == "more"))
    return positions


def totals(rows):
    result = {}
    for key in ("base", "trees", "full"):
        ranks = [r[key] for r in rows]
        numbers = metrics(ranks)
        result[key] = {k: numbers[k] for k in ("n", "hit1", "hit3", "hit10", "mrr10", "ndcg10")}
        result[key]["retrieved"] = sum(r is not None for r in ranks)
    result["confirmed"] = sum(r["confirmed"] for r in rows)
    result["wrong_confirmation"] = sum(r["confirmed"] and r["full"] != 1 for r in rows)
    return result


def selection(folder):
    meta, training = read(folder, "train")
    check, dev = read(folder, "dev")
    if (meta["digest"] != check["digest"] or
            {r["group"] for r in training}.intersection(r["group"] for r in dev)):
        raise ValueError("Shared show or mismatched index")
    spec = train(meta, training)
    runs = {}
    for n in (24, 48, 96, 120):
        ranker = SpokenRanker(dict(spec, trees=spec["trees"][:n]), meta["digest"])
        runs[n] = totals(ranking(dev, ranker))["full"]
    selected = max(runs, key=lambda n: (runs[n]["ndcg10"], runs[n]["hit1"], -n))
    chosen = dict(spec, trees=spec["trees"][:selected])
    report = dict(train_observations=len(training), dev_observations=len(dev), selected=selected, results=runs)
    (folder / "spoken-selection.json").write_text(json.dumps(report, indent=2)+"\n", encoding="utf-8")
    (folder / "spoken.json").write_text(json.dumps(chosen, separators=(",", ":"))+"\n", encoding="utf-8")
    print("Selected", selected, "trees from", runs)
    print("Training groups", spec["groups"], "hard negatives", spec["negatives"])


def evaluate(folder, name, model_path):
    meta, rows = read(folder, name)
    raw = model_path.read_bytes()
    model = SpokenRanker(json.loads(raw), meta["digest"])
    positions = ranking(rows, model)
    ids = {key: i for i, key in enumerate(sorted({r["group"] for r in rows}))}
    for r, v in zip(rows, positions, strict=True):
        v["group"] = ids[r["group"]]
    report = dict(seed=SEED, split=name, release=meta["release"], input_sha256=meta["input"],
                  model_sha256=sha256(raw).hexdigest(), independent_groups=len(ids))
    for part in ("short", "more"):
        group = [r for r in positions if r["part"] == part]
        result = totals(group)
        for scope in ("movie", "episode"):
            result[scope] = totals([r for r in group if r["scope"] == scope])

        def gain(k):
            return [{"ndcg_at_10": 1./log2(1+r[k]) if r[k] and r[k] <= 10 else 0.} for r in group]

        result["paired_by_show"] = paired(gain("base"), gain("full"), [r["group"] for r in group])
        report[part] = result
        print(name, part, *(f"{k} {result[k]['hit1']}/{result[k]['hit10']}/{result[k]['retrieved']}"
                            for k in ("base", "trees", "full")), "confirmations", result["confirmed"],
              "wrong", result["wrong_confirmation"])
    report["ranks"] = positions
    (folder / f"spoken-{name}.json").write_text(json.dumps(report, separators=(",", ":"))+"\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--collect", action="store_true", help="Extract features from local queries")
    parser.add_argument("--index", type=Path, default=DEFAULT)
    parser.add_argument("--test", type=Path, metavar="MODEL", help="Only evaluate this frozen model on test")
    args = parser.parse_args()
    if args.collect:
        with closing(DialogueIndex(args.index)) as index:
            for split_name in (("test",) if args.test else ("train", "dev")):
                collect(args.folder, split_name, index)
    if args.test:
        evaluate(args.folder, "test", args.test)
    else:
        selection(args.folder)
        evaluate(args.folder, "dev", args.folder / "spoken.json")
