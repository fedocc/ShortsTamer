"""Independent human evidence. Fixed-pool reranking, not unrestricted search."""
from collections import Counter, defaultdict
import json
from pathlib import Path
from time import perf_counter_ns

from .defense_metrics import deltas, human_scores, latency, paired
from .defense_topics import msrd_inputs


def positive_groups(questions):
    """Cluster queries linked by a positive film before statistical resampling."""
    roots = {}

    def root(doc):
        while doc in roots:
            doc = roots[doc]
        return doc

    representatives = []
    for q in questions:
        docs = [doc for doc, grade in q["grades"].items() if grade > 0]
        if not docs:
            representatives.append("missing-" + q["query_id"])
            continue
        head = root(docs[0])
        representatives.append(head)
        for doc in docs[1:]:
            other = root(doc)
            if other != head:
                roots[other] = head
    return [root(r) for r in representatives]


def agreement(questions):
    counts = Counter((q["primary"][doc], q["secondary"][doc]) for q in questions for doc in q["grades"])
    total = sum(counts.values())
    observed = (counts[0, 0] + counts[1, 1]) / total
    a = (counts[1, 0] + counts[1, 1]) / total
    b = (counts[0, 1] + counts[1, 1]) / total
    expected = a * b + (1 - a) * (1 - b)
    return dict(same_vote=observed, kappa=(observed - expected) / (1 - expected) if expected < 1 else None,
                cross_tab={f"{x}{y}": counts[x, y] for x in (0, 1) for y in (0, 1)})


def run(encoder, cross):
    import numpy as np
    from src.bm25 import BM25
    from src.semantic import fuse

    input_rows, movies = msrd_inputs()
    keys = sorted(movies)
    lookup = {key: i for i, key in enumerate(keys)}
    texts = [movies[key] for key in keys]
    start = perf_counter_ns()
    index = BM25()
    for doc, text in zip(keys, texts, strict=True):
        index.add(text, doc)
    matrix = encoder.encode(texts)
    build_ms = (perf_counter_ns() - start) / 1e6

    results, elapsed, pooled = [], defaultdict(list), {}
    labels = {q["query_id"]: q["grades"] for q in input_rows}
    for item in input_rows:
        qid, query, grades = item["query_id"], item["text"], item["grades"]
        ids = sorted(grades)
        positions = [lookup[doc] for doc in ids]
        # All documents are known to the system. The same candidate mask applies to every method.
        start = perf_counter_ns()
        scores = dict(index.search(query, index.size))
        lexical = sorted(((doc, scores.get(lookup[doc], 0.)) for doc in ids), key=lambda x: (-x[1], x[0]))
        lex_time = perf_counter_ns() - start
        start = perf_counter_ns()
        query_vector = encoder.encode([query])[0]
        with np.errstate(all="ignore"):
            similarities = matrix[positions] @ query_vector
        semantic = sorted(zip(ids, similarities, strict=True), key=lambda x: (-x[1], x[0]))
        dense_time = perf_counter_ns() - start
        start = perf_counter_ns()
        fusion = fuse(lexical, semantic, len(ids))
        fuse_time = perf_counter_ns() - start
        runs = dict(bm25=lexical, dense=semantic, hybrid=fusion)
        costs = dict(bm25=lex_time, dense=dense_time, hybrid=lex_time + dense_time + fuse_time)
        # Re-score the ten original pairs in a fixed order independent of the two rankers.
        for method, base in (("final", "hybrid"), ("dense_reranked", "dense")):
            start = perf_counter_ns()
            selected = sorted(doc for doc, _ in runs[base][:10])
            ce_scores = cross.predict([(query, movies[doc]) for doc in selected])
            runs[method] = sorted(zip(selected, ce_scores, strict=True), key=lambda x: (-x[1], x[0]))
            costs[method] = costs[base] + perf_counter_ns() - start

        ordered = {name: [doc for doc, _ in run[:10]] for name, run in runs.items()}
        pool = {doc for ranking in ordered.values() for doc in ranking}
        if len(pool) < 10 or not pool <= grades.keys():
            raise ValueError("Unjudged candidate")
        pooled[qid] = {doc: grades[doc] for doc in sorted(pool)}
        results.append({"query_id": qid, "rankings": ordered})
        for name, time in costs.items():
            elapsed[name].append(time)

    table, scores = human_scores(results, labels)
    ids = list(labels)
    for name in table:
        table[name].update(latency(elapsed[name]))
    sensitivity = {}
    for key in ("primary", "secondary", "unanimous", "pool_only"):
        if key == "pool_only":
            alt = pooled
        elif key == "unanimous":
            alt = {qid: {doc: int(value == 2) for doc, value in g.items()} for qid, g in labels.items()}
        else:
            alt = {q["query_id"]: q[key] for q in input_rows}
        sensitivity[key] = human_scores(results, alt)[0]

    mistakes = []
    for i in sorted(range(len(ids)), key=lambda k: (scores["final"][k]["ndcg_at_10"], ids[k]))[:5]:
        q = input_rows[i]
        mistakes.append(dict(query_id=q["query_id"], ndcg_at_10=scores["final"][i]["ndcg_at_10"],
                             first=results[i]["rankings"]["final"][0],
                             top_grade=max(q["grades"].values()),
                             best_ids=[doc for doc, v in q["grades"].items() if v == max(q["grades"].values())]))
    report = dict(task="MSRD fixed candidate reranking", judgments="sum of two binary judgments on normalized variants",
                  final="final", queries=len(ids), distinct_movies=len(keys), build_ms=build_ms,
                  grades=dict(Counter(g for grades in labels.values() for g in grades.values())),
                  fully_judged=sum(len(q) for q in labels.values()), union_top10_pairs=sum(len(g) for g in pooled.values()),
                  unanimous_positives_missing=sum(max(g.values()) < 2 for g in labels.values()),
                  agreement=agreement(input_rows), results=table, sensitivity=sensitivity,
                  ablations_delta_vs_final=deltas(table, "final", ["hybrid", "dense_reranked"]),
                  paired_final_vs_bm25=paired(scores["bm25"], scores["final"], ids),
                  paired_positive_clusters=paired(scores["bm25"], scores["final"], positive_groups(input_rows)),
                  errors=mistakes)
    return report, results, input_rows


if __name__ == "__main__":
    from src.models import load_encoder, load_reranker
    out = Path("experiments/runs/msrd")
    out.mkdir(parents=True, exist_ok=True)
    stats, predictions, raw = run(load_encoder("models/encoder"), load_reranker("models/reranker"))
    for name, result in (("report", stats), ("rankings", predictions), ("questions", raw)):
        (out / f"{name}.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps(stats["results"], indent=2))
