"""Small, auditable statistics shared by both movie evaluations."""
from collections import defaultdict
from math import ceil
from statistics import mean

from src.evaluation import _paired_test, graded_metrics
from .aligned import aligned
from .defense_data import SEED

METRICS = {"ndcg_at_10": "ndcg_at_10", "map_at_10": "ap", "mrr_at_10": "rr",
           "hit_at_1": "hit_at_1", "hit_at_3": "hit_at_3", "hit_at_10": "hit_at_10"}


def score(ids, grades):
    if len(set(ids)) != len(ids):
        raise ValueError("Duplicate movie or passage in a ranking")
    result = graded_metrics(ids[:10], grades)
    return {**result, **{f"hit_at_{k}": int(any(grades[doc] for doc in ids[:k])) for k in (1, 3, 10)}}


def one_answer(ids, correct):
    """Known-item task only. The official qrel identifies a unique answer."""
    return score(ids, {**dict.fromkeys(ids, 0), correct: 2})


def summary(rows):
    if not rows:
        raise ValueError("Expected scored questions")
    return {out: mean(row[key] for row in rows) for out, key in METRICS.items()}


def percentile(values, p):
    return sorted(values)[ceil(len(values) * p / 100) - 1]


def latency(nanoseconds):
    return {f"p{p}_ms": percentile(nanoseconds, p) / 1e6 for p in (50, 95)}


def paired(before, after, groups, metric="ndcg_at_10"):
    import numpy as np
    by_id = defaultdict(list)
    for a, b, identity in aligned(before, after, groups):
        by_id[identity].append(b[metric] - a[metric])
    if not by_id:
        raise ValueError("No matching observations for a paired comparison")
    deltas = [mean(values) for values in by_id.values()]
    stats = _paired_test(deltas)
    rng = np.random.default_rng(SEED)
    values = np.asarray(deltas)
    distribution = np.concatenate([rng.choice(values, (500, len(deltas)), replace=True).mean(axis=1)
                                   for _ in range(20)])
    return dict(stats, metric=metric, seed=SEED, bootstrap_draws=len(distribution),
                ci95=np.quantile(distribution, (.025, .975)).tolist(),
                wins=sum(d > 0 for d in deltas), ties=sum(d == 0 for d in deltas),
                losses=sum(d < 0 for d in deltas))


def deltas(table, selected, methods):
    return {name: {metric: table[name][metric] - table[selected][metric] for metric in METRICS}
            for name in methods if name != selected}


def human_scores(rows, labels):
    scores = defaultdict(list)
    for item in rows:
        judgments = labels[item["query_id"]]
        for name, ids in item["rankings"].items():
            scores[name].append(score(ids, judgments))
    return {name: summary(values) for name, values in scores.items()}, scores
