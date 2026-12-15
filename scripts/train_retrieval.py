"""Train only on TREC 2023. Choose the tree mixture on 2024. Never load the 2025 questions here."""
import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np

from src.retrieval.candidates import FEATURES
from src.retrieval.lambdamart import LambdaMART, combine, order
from .defense_data import SEED
from .retrieval_data import load, rank

ROUNDS = 48
MIXES = (.25, .5, .75, 1.)
POLICIES = ("random", "hard", "mixed", "weighted", "all")


def select_negatives(row, rng, policy):
    """Use only the candidates actually retrieved. Preserve their order for LambdaRank."""
    if row.correct not in row.ids:
        return None
    positive = row.ids.index(row.correct)
    rest = np.delete(np.arange(len(row.ids)), positive)
    if not len(rest):
        return None
    if policy == "random":
        negatives = rng.choice(rest, min(48, len(rest)), replace=False)
    elif policy == "hard":
        negatives = rest[:48]
    elif policy == "mixed":
        hard, tail = rest[:24], rest[24:]
        others = rng.choice(tail, min(24, len(tail)), replace=False)
        negatives = np.concatenate((hard, others))
    elif policy == "weighted":
        # A discontinuous top-K cutoff lets the model recognise a training
        # positive by its low retrieval score. Give the tail a nonzero chance.
        weights = 1. / np.sqrt(1. + np.arange(len(rest)))
        negatives = rng.choice(rest, min(48, len(rest)), replace=False, p=weights/weights.sum())
    elif policy == "all":
        negatives = rest
    else:
        raise ValueError("Unknown sampling policy")
    ix = np.sort(np.append(negatives, positive))
    return row.features[ix], (ix == positive).astype(np.int32)


def tree(node):
    if "leaf_value" in node:
        return node["leaf_value"]
    if node["decision_type"] != "<=" or node["missing_type"] not in ("None", "NaN"):
        raise ValueError("The portable scorer supports finite numerical splits only")
    return [node["split_feature"], node["threshold"], tree(node["left_child"]), tree(node["right_child"])]


def train(groups, fingerprint, policy, *, rounds=ROUNDS):
    import lightgbm as lgb

    rng = np.random.default_rng(SEED)
    examples = [result for row in groups if (result := select_negatives(row, rng, policy)) is not None]
    if not examples:
        raise ValueError("The retriever did not recall any training positives")
    matrix = np.vstack([x for x, _ in examples])
    y = np.concatenate([labels for _, labels in examples])
    sizes = [len(labels) for _, labels in examples]
    training = lgb.Dataset(matrix, label=y, group=sizes, feature_name=list(FEATURES))
    params = dict(objective="lambdarank", metric="ndcg", eval_at=[10], lambdarank_truncation_level=13,
                  label_gain=[0, 1], learning_rate=.055, num_leaves=7, max_depth=3, min_data_in_leaf=18,
                  lambda_l2=2., min_gain_to_split=.01, feature_fraction=.85,
                  seed=SEED, deterministic=True, force_col_wise=True, num_threads=2, verbosity=-1)
    model = lgb.train(params, training, num_boost_round=rounds)
    spec = dict(schema=1, catalog_sha256=fingerprint, objective="lambdarank", features=list(FEATURES),
                seed=SEED, training="TREC 2023", selection="TREC 2024 real", policy=policy,
                groups=len(sizes), negatives=int(len(matrix)-len(sizes)), lightgbm=lgb.__version__,
                trees=[tree(item["tree_structure"]) for item in model.dump_model()["tree_info"]], mix=1.)
    portable = LambdaMART(spec, fingerprint)
    # Numerical parity for every training pair, not just the first document.
    np.testing.assert_allclose(portable.predict(matrix), model.predict(matrix, raw_score=True, num_threads=2),
                               rtol=1e-11, atol=1e-11)
    return spec


def metrics(ranks):
    if not ranks:
        return {"n": 0}
    ranks = np.array([r or 1000000 for r in ranks])
    return dict(n=len(ranks), **{f"hit{k}": int((ranks<=k).sum()) for k in (1, 3, 10, 50, 100, 160, 256)},
                mrr10=float(np.mean(np.where(ranks<=10, 1./ranks, 0.))),
                ndcg10=float(np.mean(np.where(ranks<=10, 1./np.log2(1+ranks), 0.))))


def rerank(row, predictions, mix):
    scores = combine(row.features, predictions, mix)
    indices = order(scores, row.features)
    return [row.ids[i] for i in indices], scores[indices]


def select(train_rows, dev_rows, fingerprint):
    prior = {row.correct for row in train_rows}
    if (prior.intersection(row.correct for row in dev_rows)
            or not all(q.query_id.startswith("tot23-") for q in train_rows)
            or not all(q.query_id.startswith("tot24-") for q in dev_rows)):
        raise ValueError("Training and validation IDs must be disjoint across the designated years")
    dev = [r for r in dev_rows if r.covered]
    report = {key: metrics([r.ranks[key] for r in dev]) for key in dev[0].ranks}
    models = {}
    for policy in POLICIES:
        trained = train(train_rows, fingerprint, policy)
        for rounds in (24, ROUNDS):
            spec = dict(trained, trees=trained["trees"][:rounds])
            model = LambdaMART(spec, fingerprint)
            raw = [model.predict(q.features) for q in dev]
            for mix in MIXES:
                name = f"{policy}-{rounds}-{mix:g}"
                ranks = [rank(rerank(row, pred, mix)[0], row.correct)
                         for row, pred in zip(dev, raw, strict=True)]
                report[name] = metrics(ranks)
                models[name] = dict(spec, mix=mix)
    winner = max(models, key=lambda k: (report[k]["ndcg10"], report[k]["hit1"], report[k]["hit10"]))
    model = models[winner]
    splits = Counter(FEATURES[tree[0]] for tree in model["trees"] if isinstance(tree, list))
    return model, dict(selected=winner, metrics=report, root_splits=splits, train_total=len(train_rows),
                       train_covered=sum(r.covered for r in train_rows), train_retrieved=model["groups"],
                       negatives=model["negatives"], validation_total=len(dev_rows))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    args = parser.parse_args()
    fingerprint, train_rows = load(args.folder / "train.npz")
    other, dev_rows = load(args.folder / "dev.npz")
    if fingerprint != other:
        raise ValueError("Different catalogs")
    spec, report = select(train_rows, dev_rows, fingerprint)
    (args.folder / "model.json").write_text(json.dumps(spec, separators=(",", ":")) + "\n", encoding="utf-8")
    (args.folder / "selection.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    for name, result in report["metrics"].items():
        print(f"{name:16s} {result['hit1']:3d} {result['hit10']:3d} {result['hit256']:3d} {result['ndcg10']:.5f}")
    print("Selected", report["selected"], report["train_retrieved"], report["negatives"])


if __name__ == "__main__":
    main()
