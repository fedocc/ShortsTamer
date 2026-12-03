import argparse
import json
import os
import platform
import sqlite3
import sys
from collections import defaultdict
from contextlib import closing
from functools import lru_cache
from pathlib import Path
from random import Random
from statistics import mean, median
from importlib.metadata import PackageNotFoundError, version
from time import perf_counter

from scripts.corpus_release import file_digest, load_manifest, read_rows
from scripts.evaluation_dataset import iter_queries

from .evaluation import compare_graded, graded_metrics, proxy_metrics
from .search import KINDS
from .cache import open_search, open_dense
from .models import load_reranker


ROOT = Path(__file__).resolve().parents[1]
CORPUS = ROOT / "artifacts/shortstamer-corpus-v1-2026-11-24"
PROXY = ROOT / "data/evaluation/queries-proxy-2026-11-24.jsonl"
SEED = 20260605


def arguments():
    parser = argparse.ArgumentParser(description="ShortsTamer text retrieval")
    parser.add_argument("--corpus", type=Path, default=CORPUS, help="directory of the validated corpus release")
    parser.add_argument("--layer", choices=("all", "dialogue", "plot"), default="all")
    parser.add_argument("--encoder", help="optional sentence encoder name or local path")
    parser.add_argument("--reranker", help="optional cross-encoder name or local path")
    parser.add_argument("--cache-dir", type=Path, default=ROOT / "artifacts/index-cache")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--batch-size", type=int, default=128)
    commands = parser.add_subparsers(dest="command", required=True)
    search = commands.add_parser("search", help="search once, or enter one text query per line")
    search.add_argument("text", nargs="?")
    search.add_argument("--top", type=int, default=3)
    proxy = commands.add_parser("proxy", help="evaluate on the existing synthetic proxy")
    proxy.add_argument("--queries", type=Path, default=PROXY)
    proxy.add_argument("--partition", choices=("validation_proxy", "test_proxy"), default="validation_proxy")
    ivf = commands.add_parser("ivf", help="measure the IVF index against exact dense search")
    ivf.add_argument("queries", type=Path, help="JSONL with query_id and text")
    ivf.add_argument("--clusters", type=int, default=64)
    for name in ("pool", "graded"):
        command = commands.add_parser(name, help="prepare or score an independently graded top-10 pool")
        command.add_argument("queries", type=Path, help="JSONL with query_id and text")
        if name == "graded":
            command.add_argument("judgments", type=Path, help="JSONL pool with each relevance set to 0, 1 or 2")
    bench = commands.add_parser("benchmark", help="compare methods by target IDs, latency and resource use")
    bench.add_argument("--queries", type=Path, help="custom JSONL with expected_behavior and acceptable_target_ids")
    bench.add_argument("--partition", choices=("validation_proxy", "test_proxy"), default="validation_proxy")
    bench.add_argument("--pilot", action="store_true", help="run validation-only diagnostics on the plot pilot")
    bench.add_argument("--clusters", type=int, default=64)
    bench.add_argument("--repeats", type=int, default=1)
    bench.add_argument("--output", type=Path)
    commands.add_parser("index", help="build, validate or reopen the persistent indexes")
    return parser


def print_json(value):
    print(json.dumps(value, ensure_ascii=False))


def proxy_queries(path, partition, release):
    if path.is_dir():
        rows = list(iter_queries(path, partition, "proxy_evaluation", include_labels=True))
    else:
        rows = [row for row in read_rows(path)
                if row["partition"] == partition and row["usage"] != "technical_only"]
    if not rows or any(row["corpus_release_id"] != release for row in rows):
        raise ValueError("proxy data must match the selected corpus release")
    return rows


def human_queries(path):
    queries = list(read_rows(path))
    ids = {row["query_id"] for row in queries}
    if not queries or len(ids) != len(queries) or any(not row["text"].strip() for row in queries):
        raise ValueError("human evaluation needs unique query IDs and nonempty text")
    if any(row.get("usage") in ("synthetic_proxy", "technical_only") or row.get("split") == "smoke_only"
           or row.get("eligible_for_final_real_world_test") is False for row in queries):
        raise ValueError("synthetic and technical queries cannot be graded as independent queries")
    return queries


def evaluate_pool(queries, rows, rank, methods, final_method):
    grades = defaultdict(dict)
    for row in rows:
        query_id, doc_id = row["query_id"], row["document_id"]
        if doc_id in grades[query_id]:
            raise ValueError(f"duplicate judgment in {query_id}: {doc_id}")
        if row.get("pool_is_exhaustive") is False:
            raise ValueError("positive-only proxy judgments are not a complete pool")
        grades[query_id][doc_id] = row["relevance"]
    if grades.keys() - {query["query_id"] for query in queries}:
        raise ValueError("judgments contain an unknown evaluation query")

    scores = defaultdict(list)
    errors = []
    for query in queries:
        runs = rank(query["text"], 10)
        query_id = query["query_id"]
        pool = {hit["document_id"] for hits in runs.values() for hit in hits}
        if grades[query_id].keys() != pool:
            raise ValueError(f"judgments do not match the ranked pool for {query_id}")
        for method in methods:
            documents = [hit["document_id"] for hit in runs[method]]
            score = graded_metrics(documents, grades[query_id]) if pool else {"ndcg_at_10": 0, "ap": 0, "rr": 0}
            scores[method].append(score)
        errors.append({"query_id": query_id, "text": query["text"],
                       "ndcg_at_10": scores[final_method][-1]["ndcg_at_10"],
                       "returned": [hit["document_id"] for hit in runs[final_method][:3]],
                       "relevant": [doc_id for doc_id, grade in grades[query_id].items() if grade > 0]})
    table = {method: {name: mean(row[key] for row in results)
                      for name, key in (("ndcg_at_10", "ndcg_at_10"), ("map_at_10", "ap"), ("mrr_at_10", "rr"))}
             for method, results in scores.items()}
    return {"results": table, **(compare_graded(scores, final_method) if final_method != "bm25" else {}),
            "worst_queries": sorted(errors, key=lambda row: row["ndcg_at_10"])[:5]}


def measure_ivf(dense, queries, clusters):
    from .ivf import IVFIndex

    start = perf_counter()
    index = IVFIndex(dense, clusters, SEED)
    build_seconds = perf_counter() - start
    probes = sorted({min(clusters, count) for count in (1, 4, 16, clusters)})
    measurements = defaultdict(list)
    for query in queries:
        vector = dense.embed(query["text"])
        reference = {position for position, _ in dense.search(vector, 10)}
        for count in probes:
            hits, scanned = index.search(vector, 10, count)
            recall = len(reference.intersection(position for position, _ in hits)) / len(reference)
            measurements[count].append((recall, scanned))
    return {"clusters": clusters, "ivf_build_seconds": build_seconds, "ivf_index_bytes": index.index_bytes,
            "centroid_comparisons_per_query": clusters, "exact_comparisons_per_query": dense.shape[0],
            "summary": [{"probes": count, "recall_at_10": mean(pair[0] for pair in values),
                         "vector_comparisons_mean": mean(pair[1] for pair in values)}
                        for count, values in measurements.items()]}


def benchmark_queries(args):
    manifest = load_manifest(args.corpus)
    release = manifest["release_id"]
    if args.pilot:
        if (not release.startswith("plot-pilot-") or args.partition != "validation_proxy"
                or args.queries is not None):
            raise ValueError("--pilot only uses validation_proxy on a plot-only pilot")
        # Never pass the held-out partition to a different catalogue.
        return [r for r in read_rows(PROXY) if r["partition"] == "validation_proxy"
                and r["usage"] == "synthetic_proxy"], "target_selected_plot_pilot"
    if args.queries:
        rows = list(read_rows(args.queries))
        if any(r.get("usage") == "synthetic_proxy" or r.get("eligible_for_final_real_world_test") is False
               or r.get("corpus_release_id", release) != release for r in rows):
            raise ValueError("Use the designated proxy route or provide queries matching this release")
        return rows, "user_supplied_pilot" if release.startswith("plot-pilot-") else "user_supplied"
    return proxy_queries(PROXY, args.partition, release), "synthetic_proxy"


def memory_usage():
    try:
        import resource
        rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        return rss if sys.platform == "darwin" else rss * 1024
    except ImportError:
        return None


def weights(name):
    if not name or not Path(name).is_dir():
        return None
    return sum(f.stat().st_size for f in Path(name).rglob("*")
               if f.suffix in {".onnx", ".safetensors", ".bin"})


def run(args, database):
    if not (args.corpus / "manifest.json").is_file():
        raise ValueError(f"No manifest in {args.corpus}. See README for the full release or run python -m scripts.reproduce --pilot.")
    if args.batch_size < 1:
        raise ValueError("--batch-size must be positive")
    if (args.reranker or args.command == "ivf") and not args.encoder:
        raise ValueError("a sentence encoder is required for reranking or IVF")
    if args.command == "search":
        if args.top < 1:
            raise ValueError("--top must be positive")
    elif args.command == "benchmark":
        queries, quality = benchmark_queries(args)
    elif args.command == "index":
        pass
    elif args.command == "proxy":
        queries = proxy_queries(args.queries, args.partition, load_manifest(args.corpus)["release_id"])
    else:
        queries = human_queries(args.queries)
        release = load_manifest(args.corpus)["release_id"]
        if any(q.get("corpus_release_id", release) != release for q in queries):
            raise ValueError("Queries must match the selected release")
        if args.command == "graded":
            judgments = list(read_rows(args.judgments))
        if args.command == "ivf" and args.clusters < 1:
            raise ValueError("--clusters must be positive")

    start = perf_counter()
    kinds = {"all": KINDS, "dialogue": KINDS[:1], "plot": KINDS[1:]}[args.layer]
    search = open_search(args.corpus, database, kinds, args.cache_dir)
    lexical_seconds = perf_counter() - start
    methods = ("bm25",)
    dense = None
    reranker = None
    if args.encoder:
        dense = open_dense(search, args.encoder, args.cache_dir, args.device, args.batch_size)
        methods = ("bm25", "dense", "hybrid")
    if args.reranker:
        reranker = load_reranker(args.reranker, device=args.device)
        methods += ("dense_reranked", "final")
    index_seconds = perf_counter() - start
    timings = []

    @lru_cache(maxsize=256)
    def rank(query, limit):
        start = perf_counter()
        hits = search.compare(query, limit, dense, 512, reranker) if dense is not None else {"bm25": search.bm25(query, limit)}
        timings.append(perf_counter() - start)
        return hits

    if args.command == "search":
        lines = [args.text] if args.text is not None else sys.stdin
        for text in lines:
            if text.strip():
                print_json(rank(text.strip(), args.top)[methods[-1]])
        return

    if args.command == "benchmark":
        from .benchmark import benchmark
        result = benchmark(search, dense, reranker, queries, clusters=args.clusters, repeats=args.repeats)
        result["quality"] = quality
        source = args.queries or PROXY
        result["query_file_sha256"] = file_digest(source)
        result["versions"] = {"python": platform.python_version()}
        for package in ("numpy", "onnxruntime", "tokenizers", "scikit-learn", "sentence-transformers"):
            try:
                result["versions"][package] = version(package)
            except PackageNotFoundError:
                continue
        result["protocol"]["encoder_threads"] = os.environ.get("SHORTSTAMER_THREADS","4") if args.encoder and (Path(args.encoder)/"model.onnx").is_file() else None
        result["protocol"]["batch_size"] = args.batch_size
        result["protocol"]["device"] = args.device
        result["protocol"]["manifest_sha256"] = file_digest(args.corpus / "manifest.json")
        result["protocol"]["models"] = {
            key: file_digest(Path(name)/"model.onnx") for key, name in
            (("encoder",args.encoder),("reranker",args.reranker)) if name and (Path(name)/"model.onnx").is_file()}
        if args.pilot:
            result["pilot"] = load_manifest(args.corpus)
    elif args.command == "index":
        result = {"methods": list(methods)}
    elif args.command == "ivf":
        result = {"queries": len(queries), **measure_ivf(dense, queries, min(args.clusters, search.lexical.size))}
    elif args.command == "proxy":
        scores = {method: proxy_metrics(queries, lambda text, limit: rank(text, limit)[method], 5)
                  for method in methods}
        result = {"partition": args.partition, "quality": "synthetic_proxy", "results": scores}
    else:
        if args.command == "pool":
            rng = Random(SEED)
            for query in queries:
                runs = rank(query["text"], 10)
                candidates = {hit["document_id"]: hit for hits in runs.values() for hit in hits}
                ids = sorted(candidates)
                rng.shuffle(ids)
                for doc_id in ids:
                    hit = {key: value for key, value in candidates[doc_id].items() if key != "score"}
                    print_json({"query_id": query["query_id"], "query": query["text"],
                                **hit, "relevance": None})
            return
        result = {"quality": "manual_pool", "queries": len(queries),
                  "catalogue": "pilot" if search.release_id.startswith("plot-pilot-") else "project",
                  **evaluate_pool(queries, judgments, rank, methods, methods[-1])}

    report = {**result, "corpus_release_id": search.release_id, "documents": dict(search.counts),
                "layer": args.layer, "encoder": args.encoder, "reranker": args.reranker,
                "candidate_depth": 512 if dense is not None else None,
                "vector_bytes": dense.array_path.stat().st_size if dense is not None else 0,
                "encoder_bytes": weights(args.encoder), "reranker_bytes": weights(args.reranker),
                "lexical_index_bytes": search.cache_path.stat().st_size, "lexical_seconds": lexical_seconds,
                "cache": {"lexical": search.cache_hit, "dense": dense.cache_hit if dense else None},
                "peak_process_bytes": memory_usage(),
                "system": platform.platform(), "cpu": platform.processor(), "index_seconds": index_seconds,
                "median_combined_query_ms": median(timings) * 1000 if timings else None}
    if getattr(args, "output", None):
        args.output.parent.mkdir(exist_ok=True, parents=True)
        args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False)+"\n", encoding="utf-8")
        print_json({"saved":str(args.output), "quality":quality, "results":report["results"]})
    else:
        print_json(report)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8", line_buffering=True)
    parser = arguments()
    parsed = parser.parse_args()
    try:
        with closing(sqlite3.connect(":memory:")) as database:
            run(parsed, database)
    except (OSError, ValueError, ImportError) as error:
        parser.error(str(error))
