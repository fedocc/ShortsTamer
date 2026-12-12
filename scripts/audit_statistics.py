"""Recompute paired tests and annotator sensitivity from the public IDs and votes only."""
from collections import defaultdict
from math import isclose, isfinite
from statistics import mean

from .aligned import aligned
from .defense_data import SEED
from .defense_metrics import METRICS, human_scores, paired
from .defense_msrd import agreement, positive_groups
from src.evaluation import _paired_test


def same(got, expected, label):
    """Integer counts, identifiers and field sets are exact. Float summation can differ by platform."""
    if isinstance(expected, dict):
        if not isinstance(got, dict) or got.keys() != expected.keys():
            raise ValueError(f"{label} fields differ")
        for key, value in expected.items():
            same(got[key], value, f"{label}.{key}")
    elif isinstance(expected, list):
        if not isinstance(got, list) or len(got) != len(expected):
            raise ValueError(f"{label} size differs")
        for a, b in aligned(got, expected):
            same(a, b, label)
    elif isinstance(expected, float):
        if type(got) not in (int, float) or not isfinite(got) or not isclose(got, expected, rel_tol=1e-10, abs_tol=1e-12):
            raise ValueError(f"{label} differs: {got} vs {expected}")
    elif type(got) is not type(expected) or got != expected:
        raise ValueError(f"{label} differs: {got} vs {expected}")


def check_pair(before, after, groups, stats, bootstrap=False):
    if bootstrap:
        same(stats, paired(before, after, groups), "Paired test including bootstrap")
        return
    differences = defaultdict(list)
    for pre, post, family in aligned(before, after, groups):
        differences[family].append(post["ndcg_at_10"] - pre["ndcg_at_10"])
    values = [mean(v) for v in differences.values()]
    if not values:
        raise ValueError("No paired observations")
    expected = _paired_test(values)
    expected.update(metric="ndcg_at_10", seed=SEED, bootstrap_draws=10000,
                    wins=sum(v > 0 for v in values), losses=sum(v < 0 for v in values), ties=values.count(0.))
    same({k: v for k, v in stats.items() if k != "ci95"}, expected, "Paired sign-flip")
    interval = stats["ci95"]
    if len(interval) != 2 or not (min(values)-1e-12 <= interval[0] <= interval[1] <= max(values)+1e-12):
        raise ValueError("Invalid bootstrap interval")


def check_comparisons(by_method, families, report, *, bootstrap=False):
    final = report.get("selected") or report.get("final")
    tests = [("paired_int8_vs_fp32", "fp32", "int8"), ("paired_final_vs_plot_bm25", "plot_bm25", final),
             ("paired_ltr_vs_bm25", "bm25", "ltr")]
    if final:
        stats = report["paired_final_vs_bm25"]
        check_pair(by_method["bm25"], by_method[final], families, stats, bootstrap)
        print(f"{final} vs BM25  delta={stats['delta']:+.5f}  p={stats['p_value']:.7f}")
        for method, result in report.get("other_tests", {}).items():
            check_pair(by_method[method], by_method[final], families, result, bootstrap)
    for name, a, b in tests:
        if name in report:
            check_pair(by_method[a], by_method[b], families, report[name], bootstrap)
    references = {"delta_vs_full": "movie_ltr", "delta_vs_joint": "joint", "ablations_delta_vs_final": "final"}
    references.update({"ablations_against_"+key: key for key in ("ltr", "rrf", "four_rrf", "cross")})
    data = report["results"]
    for field, base in references.items():
        for key, deltas in report.get(field, {}).items():
            same(deltas, {k: data[key][k] - data[base][k] for k in METRICS}, field+" "+key)


def check_voters(rows, raw, stats, *, bootstrap=False):
    """The two independent binary labels can be aggregated in several defensible ways."""
    sources = {q["query_id"]: q["votes"] for q in raw}
    if len(sources) != len(rows) or set(sources) != {r["query_id"] for r in rows}:
        raise ValueError("Judged questions differ from ranked queries")
    questions = []
    alternatives = {name: {} for name in ("primary", "secondary", "unanimous", "pool_only")}
    labels = {}
    for row in rows:
        key = row["query_id"]
        voters = sources[key]
        grades = {doc: sum(pair) for doc, pair in voters.items()}
        labels[key] = grades
        item = dict(query_id=key, grades=grades)
        for i, field in enumerate(("primary", "secondary")):
            item[field] = alternatives[field][key] = {doc: pair[i] for doc, pair in voters.items()}
        questions.append(item)
        alternatives["unanimous"][key] = {doc: int(value == 2) for doc, value in grades.items()}
        pool = set().union(*row["rankings"].values())
        alternatives["pool_only"][key] = {doc: grades[doc] for doc in pool}
    same(stats["agreement"], agreement(questions), "Agreement")
    same(stats["distinct_movies"], len(set().union(*labels.values())), "Distinct movies")
    same(stats["unanimous_positives_missing"], sum(max(g.values()) < 2 for g in labels.values()), "Unanimity")
    same(stats["sensitivity"], {name: human_scores(rows, judgments)[0]
                                for name, judgments in alternatives.items()}, "Sensitivity")
    _, scores = human_scores(rows, labels)
    check_pair(scores["bm25"], scores["final"], positive_groups(questions),
               stats["paired_positive_clusters"], bootstrap)
    worst = sorted(range(len(rows)), key=lambda i: (scores["final"][i]["ndcg_at_10"], rows[i]["query_id"]))[:5]
    for i, mistake in aligned(worst, stats["errors"]):
        q = questions[i]
        highest = max(q["grades"].values())
        expected = dict(query_id=q["query_id"], ndcg_at_10=scores["final"][i]["ndcg_at_10"],
                        first=rows[i]["rankings"]["final"][0], top_grade=highest,
                        best_ids=sorted(k for k, v in q["grades"].items() if v == highest))
        same(dict(mistake, best_ids=sorted(mistake["best_ids"])), expected, "MSRD error case")
    print(f"Agreement: {stats['agreement']['same_vote']:.4f}, kappa={stats['agreement']['kappa']:.4f}, "
          f"positive clusters={stats['paired_positive_clusters']['n']}")
