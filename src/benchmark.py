"""Instrumented text retrieval. Target ranking, explicit decisions and ANN recall are distinct.

The seven variants share measured stages within each query. A variant's latency
sums its required stages for that query *before* taking empirical percentiles.
These timings cover text-to-ranked-evidence only, not a browser or ASR round trip.
"""
from collections import Counter, defaultdict
from math import ceil, isfinite, sqrt
from pathlib import Path
from statistics import mean
from tempfile import TemporaryDirectory
from time import perf_counter_ns

from .evaluation import _paired_test
from .ivf import IVFIndex
from .search import rerank
from .semantic import fuse

NEGATIVES = {"abstain_out_of_catalog": "absent", "abstain_insufficient_evidence": "underspecified"}
DEPTH = 512
CUTOFF = 10


def _ms(values):
    ordered = sorted(values)
    return {f"p{p}_ms": ordered[ceil(len(values) * p / 100) - 1] / 1e6 for p in (50, 95)}


def _quality(ranks):
    n = len(ranks)
    return {"queries": n, **{f"hit_at_{k}": sum(0 < r <= k for r in ranks) / n if n else None
                             for k in (1, 3, 5)},
            "mrr_at_10": mean(1 / r if r else 0. for r in ranks) if n else None}


def _validate(queries):
    seen = set()
    for q in queries:
        if q.get("usage") == "technical_only" or q.get("split") == "smoke_only":
            raise ValueError("Technical checks must be excluded from a quality benchmark")
        if (not isinstance(q.get("query_id"), (str, int)) or not str(q["query_id"]).strip()
                or q["query_id"] in seen or not isinstance(q.get("text"), str) or not q["text"].strip()):
            raise ValueError("Each benchmark query needs a unique nonempty ID and text")
        seen.add(q["query_id"])
        if q.get("expected_behavior") == "retrieve":
            gold = q.get("acceptable_target_ids")
            if not isinstance(gold, list) or not gold or not all(isinstance(t, str) and t for t in gold):
                raise ValueError(f"Missing target IDs for {q['query_id']}")
        elif q.get("expected_behavior") not in NEGATIVES:
            raise ValueError(f"Unknown expected behavior for {q['query_id']}")
        seconds = q.get("duration_seconds")
        if seconds is not None and (type(seconds) not in (int, float) or not isfinite(seconds) or seconds <= 0):
            raise ValueError("duration_seconds must be finite and positive")
    if len({q.get("partition") for q in queries}) > 1:
        raise ValueError("Run each partition separately")
    if not seen:
        raise ValueError("Empty benchmark")


class _Compressed:
    """Symmetric int8 document vectors with a float32 scale per row. Query stays float32."""

    def __init__(self, dense, directory):
        self.np = np = dense.np
        n, d = dense.shape
        self.block = max(1, min(8192, 2_097_152 // d))
        raw = np.memmap(dense.array_path, dtype=np.float32, mode="r", shape=dense.shape)
        self.codes = np.memmap(directory / "codes.i8", dtype=np.int8, mode="w+", shape=dense.shape)
        self.scales = np.memmap(directory / "scales.f32", dtype=np.float32, mode="w+", shape=(n,))
        squared_error = 0.
        for start in range(0, n, self.block):
            section = slice(start, start + self.block)
            chunk = raw[section]
            scale = np.max(np.abs(chunk), axis=1) / 127
            scale[scale == 0] = 1.
            self.scales[section] = scale
            self.codes[section] = np.rint(chunk / scale[:, None]).clip(-127, 127)
            error = self.codes[section] * scale[:, None] - chunk
            squared_error += float(np.sum(error * error, dtype=np.float64))
        self.codes.flush()
        self.scales.flush()
        self.rmse = sqrt(squared_error / (n * d))
        self.index_bytes = self.codes.nbytes + self.scales.nbytes

    def search(self, vector, limit):
        np = self.np
        n = len(self.scales)
        scores = np.empty(n, dtype=np.float32)
        for start in range(0, n, self.block):
            section = slice(start, start + self.block)
            with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
                scores[section] = (self.codes[section].astype(np.float32) @ vector) * self.scales[section]
        if not np.isfinite(scores).all():
            raise ValueError("Non-finite INT8 score")
        cutoff = n - min(limit, n)
        threshold = np.partition(scores, cutoff)[cutoff]
        higher = np.flatnonzero(scores > threshold)
        tied = np.flatnonzero(scores == threshold)[:min(limit, n) - len(higher)]
        positions = np.concatenate((higher, tied))
        order = np.lexsort((positions, -scores[positions]))
        return [(int(i), float(scores[i])) for i in positions[order]]


def _hybrid(search, lexical, semantic, shortlist):
    # Same target grouping, tie order, and choice of evidence as Search.compare.
    positions = {**semantic, **lexical}

    def ranked(groups):
        return [(key, score) for key, (_, score) in groups.items()]
    fused = fuse(ranked(lexical), ranked(semantic), shortlist)
    return [search.hit(positions[key][0], score) for key, score in fused]


def _query(search, dense, reranker, text, ivf, probes, compressed):
    stages, elapsed, hits, ann = {}, {}, {}, {}

    def timed(name, fn, *args, **kwargs):
        start = perf_counter_ns()
        value = fn(*args, **kwargs)
        stages[name] = perf_counter_ns() - start
        return value

    shortlist = 20 if dense is not None else CUTOFF

    def lexical_groups():
        return search.group_hits(search.lexical.search(text, shortlist, distinct=True), shortlist)

    def hydrate(groups):
        return [search.hit(*pair) for pair in groups.values()]

    lexical = timed("lexical", lexical_groups)
    hits["bm25"] = timed("lexical_rows", hydrate, lexical)
    elapsed["bm25"] = stages["lexical"] + stages["lexical_rows"]
    if dense is not None:
        vector = timed("embed", dense.embed, text)
        exact = timed("exact", dense.search, vector, DEPTH)
        semantic = timed("group", search.group_hits, exact, shortlist)
        hits["dense"] = timed("dense_rows", hydrate, semantic)
        dense_cost = stages["embed"] + stages["exact"] + stages["group"]
        elapsed["dense"] = dense_cost + stages["dense_rows"]
        hits["hybrid"] = timed("rrf", _hybrid, search, lexical, semantic, shortlist)
        elapsed["hybrid"] = stages["lexical"] + dense_cost + stages["rrf"]
        if reranker is not None:
            for name, base in (("final", "hybrid"), ("dense_reranked", "dense")):
                hits[name] = timed(name, rerank, text, hits[base], reranker)
                elapsed[name] = elapsed[base] + stages[name]

        reference = {i for i, _ in exact[:CUTOFF]}

        def recall(rows):
            return len(reference.intersection(i for i, _ in rows[:CUTOFF])) / len(reference)

        def approximate(name, candidates):
            groups = timed(name + "_group", search.group_hits, candidates, shortlist)
            hits["hybrid_" + name] = timed(name + "_rrf", _hybrid, search, lexical, groups, shortlist)
            elapsed["hybrid_" + name] = sum(stages[s] for s in (
                "lexical", "embed", name, name + "_group", name + "_rrf"))

        selected = min(4, probes[-1])
        for count in probes:
            name = "ivf" if count == selected else f"ivf_{count}"
            candidates, scanned = timed(name, ivf.search, vector, DEPTH, count)
            ann[count] = (recall(candidates), scanned, stages[name])
            if count == selected:
                approximate("ivf", candidates)
        candidates = timed("int8", compressed.search, vector, DEPTH)
        ann["int8"] = (recall(candidates), dense.shape[0], stages["int8"])
        approximate("int8", candidates)

    return {k: v[:CUTOFF] for k, v in hits.items()}, elapsed, stages, ann


def _evaluate(queries, rows, results, primary, catalog):
    from .server import text_match

    ranks = {k: [] for k in results}
    decisions = {k: defaultdict(Counter) for k in results}
    duration = defaultdict(lambda: defaultdict(list))
    errors, families, per_query = [], defaultdict(list), []
    for q, methods in zip(queries, rows, strict=True):
        positive = q["expected_behavior"] == "retrieve"
        category = "positive" if positive else NEGATIVES[q["expected_behavior"]]
        gold = set(q.get("acceptable_target_ids") or [])
        scope = q.get("target_scope")
        summary = {"query_id": q["query_id"], "category": category, "ranks": {}, "confirmed": {}}
        if positive:
            summary["target_in_index"] = (any(
                target in gold and (not scope or target_scope == scope)
                for target_scope, target in catalog) if catalog is not None else None)
        for name, hits in methods.items():
            decision = text_match(q["text"], hits[:3])
            valid = [h["target_id"] in gold and (not scope or h["target_scope"] == scope) for h in hits]
            confirmed = hits[0]["target_id"] if decision else None
            summary["confirmed"][name] = confirmed
            count = decisions[name][category]
            count.update(queries=1, with_candidates=int(bool(hits)), confirmed=int(decision is not None))
            if positive:
                count["confirmed_correct"] += int(bool(decision and valid[0]))
                rank = next((pos for pos, ok in enumerate(valid, 1) if ok), 0)
                ranks[name].append(rank)
                summary["ranks"][name] = rank or None
                if q.get("duration_seconds") is not None:
                    duration[format(q["duration_seconds"], "g")][name].append(rank)
        per_query.append(summary)
        if positive:
            families[q.get("family_id") or q.get("clip_id") or q["query_id"]].append(len(ranks[primary]) - 1)
            final_rank = ranks[primary][-1]
            if final_rank != 1:
                found = methods[primary][:3]
                errors.append({"query_id": q["query_id"], "gold": sorted(gold),
                               "target_in_index": summary["target_in_index"], "target_scope": scope,
                               "rank": final_rank or None, "bm25_rank": ranks["bm25"][-1] or None,
                               "top_target_ids": [h["target_id"] for h in found],
                               "top_documents": [{k: h.get(k) for k in (
                                   "document_id", "target_id", "target_scope", "record_type", "title")}
                                                 for h in found]})

    negative, positive_decisions = {}, {}
    for name in ranks:
        results[name].update(_quality(ranks[name]))
        negative[name] = {}
        for category in NEGATIVES.values():
            counts = decisions[name][category]
            n = counts["queries"]
            negative[name][category] = {
                "queries": n, "with_candidates": counts["with_candidates"],
                "false_confirmations": counts["confirmed"],
                "abstention_rate": (n - counts["confirmed"]) / n if n else None}
        positive_decisions[name] = dict(decisions[name]["positive"])

    deltas, paired, family_test = {}, None, None
    if ranks[primary] and primary != "bm25":
        def rr(rank):
            return 1 / rank if rank else 0.
        diffs = [rr(a) - rr(b) for a, b in zip(ranks[primary], ranks["bm25"])]
        paired = _paired_test(diffs)
        family_test = _paired_test([mean(diffs[i] for i in ids) for ids in families.values()])
        if primary == "final":
            for label, base in (("without_reranker", "hybrid"), ("without_lexical", "dense_reranked")):
                deltas[label] = {m: results[primary][m] - results[base][m]
                                 for m in ("hit_at_1", "hit_at_3", "hit_at_5", "mrr_at_10")}
    return {"paired_final_vs_bm25": paired, "paired_family_macro_vs_bm25": family_test,
            "positive_queries_without_indexed_target": (sum(row.get("target_in_index") is False
                                                          for row in per_query) if catalog is not None else None),
            "ablations_delta_vs_final": deltas, "positive_decisions": positive_decisions, "negative": negative,
            "worst_queries": sorted(errors, key=lambda x: -(x["rank"] or CUTOFF + 1))[:5],
            "by_duration": {d: {k: _quality(v) for k, v in variants.items()} for d, variants in duration.items()},
            "per_query": per_query}


def benchmark(search, dense, reranker, queries, *, clusters=64, seed=20260605, repeats=1):
    """Run on one fixed partition. Pass None for both models for lexical-only checks."""
    queries = list(queries)
    _validate(queries)
    if type(repeats) is not int or repeats < 1 or type(clusters) is not int or clusters < 1:
        raise ValueError("clusters and repeats must be positive integers")
    if dense is None and reranker is not None:
        raise ValueError("Reranking requires an encoder")
    primary = "final" if reranker is not None else "hybrid" if dense is not None else "bm25"
    ivf, compressed, probes = None, None, []
    rows = []
    timings, totals, ann = defaultdict(list), defaultdict(list), defaultdict(list)
    with TemporaryDirectory(prefix="shortstamer-int8-") as directory:
        if dense is not None:
            n, width = map(int, dense.shape)
            if n != search.lexical.size:
                raise ValueError("Dense and lexical index sizes differ")
            clusters = min(clusters, n, 10_000)
            probes = sorted({min(clusters, p) for p in (1, 4, 16, clusters)})
            start = perf_counter_ns()
            ivf = IVFIndex(dense, clusters, seed)
            ivf_seconds = (perf_counter_ns() - start) / 1e9
            start = perf_counter_ns()
            compressed = _Compressed(dense, Path(directory))
            compressed_seconds = (perf_counter_ns() - start) / 1e9
            int8_bytes, rmse = compressed.index_bytes, compressed.rmse
        try:
            for repeat in range(repeats):
                for q in queries:
                    hits, elapsed, stages, scans = _query(search, dense, reranker, q["text"], ivf, probes, compressed)
                    if repeat == 0:
                        rows.append(hits)
                    for k, v in elapsed.items():
                        totals[k].append(v)
                    for k, v in stages.items():
                        timings[k].append(v)
                    for k, v in scans.items():
                        ann[k].append(v)
        finally:
            del compressed  # Release the two file-backed arrays before cleanup on Windows.
    results = {k: _ms(v) for k, v in totals.items()}
    positive = sum(q["expected_behavior"] == "retrieve" for q in queries)
    report = {
        "queries": len(queries), "positive_queries": positive, "negative_queries": len(queries) - positive,
        "evaluated_release_id": search.release_id,
        "query_release_ids": sorted({q["corpus_release_id"] for q in queries if q.get("corpus_release_id")}),
        "query_usage": dict(Counter(q.get("usage") or "unspecified" for q in queries)),
        "results": results, "timings": {k: _ms(v) for k, v in timings.items()},
        "protocol": {"primary": primary, "metric": "target_mrr_at_10", "depth": DEPTH,
                     "repeats": repeats, "seed": seed, "paired_test_seed": 20260605,
                     "partition": queries[0].get("partition"), "shortlist": 20 if dense is not None else 10,
                     "latency": "Nearest-rank percentiles. Sum measured shared stages per query. All queries and repeats, including first. No ASR, UI, decision or index build.",
                     "stages_ms": {name: formula for name, formula in {
                         "bm25": "lexical + lexical_rows",
                         "dense": "embed + exact + group + dense_rows",
                         "hybrid": "lexical + embed + exact + group + rrf",
                         "final": "hybrid + final reranking stage",
                         "dense_reranked": "dense + dense_reranked stage",
                         "hybrid_ivf": "lexical + embed + ivf + ivf_group + ivf_rrf",
                         "hybrid_int8": "lexical + embed + int8 + int8_group + int8_rrf"
                     }.items() if name in totals},
                     "quality": "First pass, positives only. First matching target and supplied scope within 10. Paired sign flip on reciprocal ranks and separately on family means.",
                     "decision": "server.text_match on up to three text hits. Only a confirmed first result counts. No visual evidence.",
                     "ann": "Recall@10 vs exact fragment IDs before grouping. Timings include up to 512 candidates but exclude embedding. Compressed and IVF hybrids use RRF without reranking."},
        **_evaluate(queries, rows, results, primary, getattr(search.lexical, "_group_ids", None))}
    if dense is not None:
        def scan_summary(key):
            values = ann[key]
            return {"recall_at_10": mean(v[0] for v in values),
                    "vector_comparisons_mean": mean(v[1] for v in values),
                    **_ms([v[2] for v in values])}
        report["ivf"] = {"clusters": clusters, "hybrid_probes": min(4, clusters),
                         "ivf_build_seconds": ivf_seconds, "ivf_index_bytes": int(ivf.index_bytes),
                         "exact_bytes": n * width * 4, "exact_comparisons_per_query": n,
                         "centroid_comparisons_per_query": clusters,
                         **{"exact_" + k: v for k, v in _ms(timings["exact"]).items()},
                         "summary": [{"probes": p, **scan_summary(p)} for p in probes]}
        report["int8"] = {"index_bytes": int(int8_bytes), "build_seconds": compressed_seconds,
                          "representation": "int8 documents + float32 row scales. Float32 query vector. Same encoder as exact search.",
                          "coordinate_rmse": rmse, **scan_summary("int8")}
    return report
