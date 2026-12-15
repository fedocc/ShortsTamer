"""Rebuild the defense experiments from verified public snapshots."""
from collections import defaultdict
from contextlib import closing
from datetime import datetime
import json
from importlib.metadata import version
import os
from pathlib import Path
import platform
import sqlite3
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import perf_counter, perf_counter_ns

from .corpus_release import file_digest, read_rows
from .defense_data import CORPUS, RELEASE, SEED, SOURCES, STRIDE, build
from .defense_eval import (evaluate_judgments, json_lines, main_experiment, representatives, write_json)
from .defense_metrics import latency, one_answer, summary
from .defense_msrd import run as score_human
from .download_models import MODELS, download
from src.cache import open_dense, open_search
from src.cli import memory_usage
from src.models import load_encoder, load_reranker
from src.scene_rank import MovieIndex
from src.search import KINDS

CACHE = Path("artifacts/defense-cache")
TRANSFER = Path("data/evaluation/tot23-transfer.json")
SAVED = Path("experiments/defense")


def provenance(fp32=False):
    return dict(python=platform.python_version(), system=platform.platform(), cpu=platform.processor(),
                seed=SEED, onnx_threads=int(os.environ.get("SHORTSTAMER_THREADS", "4")),
                packages={name: version(name) for name in ("numpy", "onnxruntime", "tokenizers", "scikit-learn")},
                sources={name: dict(url=url, sha256=digest) for name, (url, digest) in SOURCES.items()},
                weights={name: dict(url=url, sha256=sha, bytes=(Path("models") / name).stat().st_size)
                         for name, url, sha in MODELS if fp32 or not name.startswith("encoder-fp32/")},
                transfer_sha256=file_digest(TRANSFER))


def external(out, cross, fp32):
    runs = {}
    for precision, model in [("int8", "encoder"), ("fp32", "encoder-fp32")][:1 + int(fp32)]:
        print(f"MSRD · {precision}", flush=True)
        stats, predictions, raw = score_human(load_encoder(f"models/{model}"), cross)
        write_json(out / f"msrd-{precision}.json", stats)
        write_json(out / f"msrd-{precision}-rankings.json", predictions)
        if precision == "int8":
            write_json(out / "msrd-questions.json", raw)
        runs[precision] = stats
    return runs


def transfer(index, topics, models, selected, cross):
    data = json.loads(TRANSFER.read_text(encoding="utf-8"))
    byid = {r["query_id"]: r for r in topics}
    selected_ids = representatives(topics)
    if ["tot23-test-" + row[0] for row in data["items"]] != selected_ids:
        raise ValueError("The fixed transfer diagnostic does not match the test subset")
    by_language, rows = {}, []
    for i, lang in enumerate(("en", "ru"), 1):
        scores = defaultdict(list)
        for row in data["items"]:
            qid = "tot23-test-" + row[0]
            target = byid[qid]["correct"]
            results, _ = index.rank(row[i], models, reranker=cross if selected == "cross" else None)
            record = {}
            for name in dict.fromkeys(["bm25", "dense", "multi_dense", "rrf", selected]):
                ids = [r["target_id"] for r in results[name]]
                scores[name].append(one_answer(ids, target))
                record[name] = ids.index(target) + 1 if target in ids else None
            rows.append(dict(query_id=qid, language=lang, ranks=record))
        by_language[lang] = {name: summary(values) for name, values in scores.items()}
    return dict(scope=data["scope"], queries=len(selected_ids), results=by_language, per_query=rows)


def serving_measurement(index, questions, models, selected, cross, rankings):
    """Time the real call made by the live page without the extra comparison branches."""
    byid = {r["query_id"]: r for r in rankings}
    times, first_run = [], None
    for topic in questions:
        if not topic["covered"]:
            continue
        start = perf_counter_ns()
        results, _ = index.rank(topic["text"], models, reranker=cross if selected == "cross" else None,
                                only=selected, limit=3)
        ns = perf_counter_ns() - start
        if [r["target_id"] for r in results[selected]] != byid[topic["query_id"]]["top10"][selected][:3]:
            raise ValueError("Live ranking differs from the measured top three")
        if first_run is None:
            first_run = ns / 1e6
        times.append(ns)
    return dict(questions=len(times), first_call_ms=first_run, **latency(times),
                scope="warm index, selected text ranker incl. evidence fetch, UI and ASR excluded",
                exact_top3_matches=len(times))


def graded_snapshot(judgments, folder):
    rankings = json.loads((folder / "pool-rankings.json").read_text(encoding="utf-8"))
    model = json.loads((folder / "model.json").read_text(encoding="utf-8"))
    pool = list(read_rows(folder / "pool.jsonl"))
    if model["release_id"] != RELEASE or any(row["corpus_release_id"] != RELEASE for row in pool):
        raise ValueError("Review pool was produced on another corpus")
    report = evaluate_judgments(pool, rankings, list(read_rows(judgments)), model["selected"])
    report.update(judgment_sha256=file_digest(judgments), pool_sha256=file_digest(folder / "pool.jsonl"),
                  label_source="user-supplied export, authorship not authenticated")
    return report


def run_full(out, cache, corpus, manifest, cross, *, encoder="models/encoder"):
    from .defense_scale import test_scale

    with closing(sqlite3.connect(":memory:")) as db:
        print("Building or verifying the two search indexes. First run can take over an hour.", flush=True)
        start = perf_counter()
        search = open_search(corpus, db, KINDS, cache)
        sparse_time = perf_counter() - start
        start = perf_counter()
        dense = open_dense(search, encoder, cache)
        dense_time = perf_counter() - start
        start = perf_counter()
        index = MovieIndex(search, dense, STRIDE)
        resources = dict(encoder=encoder, lexical_seconds=sparse_time, dense_seconds=dense_time,
                         plot_index_seconds=perf_counter() - start, lexical_cached=search.cache_hit,
                         dense_cached=dense.cache_hit, lexical_bytes=search.cache_path.stat().st_size,
                         vector_bytes=dense.array_path.stat().st_size,
                         vector_sha256=file_digest(dense.array_path), release_id=search.release_id)
        write_json(out / "corpus.json", manifest)
        write_json(out / "resources.json", resources)
        report, topics = main_experiment(index, cross, out)
        from .review_pack import create
        create(out, out / "review.html")
        json_lines(out / "pool-order.jsonl", json.loads((out / "pool-rankings.json").read_text(encoding="utf-8")))
        print("Comparing the selected text path with its served top three", flush=True)
        checkpoint = report["model"]
        models, selected = checkpoint["models"], checkpoint["selected"]
        test_rankings = json.loads((out / "test-rankings.json").read_text(encoding="utf-8"))
        times = serving_measurement(index, topics["test"], models, selected, cross, test_rankings)
        write_json(out / "latency.json", times)
        diagnostic = transfer(index, topics["test"], models, selected, cross)
        write_json(out / "transfer.json", diagnostic)
        print("Vector geometry, IVF, SQ8, PCA and product quantization on dev", flush=True)
        write_json(out / "scale.json", test_scale(index, topics["dev"]))
        resources.update(peak_process_bytes=memory_usage())
        write_json(out / "resources.json", resources)
        return report["test"]


def compare_precision(base, second, cache, corpus):
    """Direct precision ablation. Freeze INT8 train weights and dev selection in both calls."""
    import numpy as np
    from .defense_topics import split_topics
    from .defense_metrics import paired

    frozen = json.loads((base / "model.json").read_text(encoding="utf-8"))
    selected = frozen["selected"]
    cross = load_reranker("models/reranker") if selected == "cross" else None
    int8_ranks = json.loads((base / "test-rankings.json").read_text(encoding="utf-8"))
    scores, timings, correct = defaultdict(list), [], []
    with closing(sqlite3.connect(":memory:")) as db:
        search = open_search(corpus, db, KINDS, cache)
        low = open_dense(search, "models/encoder", cache)
        high = open_dense(search, "models/encoder-fp32", cache)
        index = MovieIndex(search, high, STRIDE)
        topics, _ = split_topics(index.groups)
        x = np.memmap(low.array_path, dtype=np.float32, mode="r", shape=low.shape)
        if low.shape != high.shape:
            raise ValueError("Encoder dimensions differ")
        similarities = np.concatenate([np.einsum("nd,nd->n", x[i:i+4096], index.vectors[i:i+4096])
                                       for i in range(0, len(x), 4096)])
        rows = []
        test = [q for q in topics["test"] if q["covered"]]
        for q, stored in zip(test, int8_ranks, strict=True):
            if q["query_id"] != stored["query_id"] or q["correct"] != stored["correct"]:
                raise ValueError("Mismatched paired topic")
            correct.append(q["correct"])
            start = perf_counter_ns()
            results, _ = index.rank(q["text"], frozen["models"], reranker=cross, only=selected)
            timings.append(perf_counter_ns() - start)
            ids = [r["target_id"] for r in results[selected]]
            original = stored["top10"][selected]
            scores["fp32"].append(one_answer(ids, q["correct"]))
            scores["int8"].append(one_answer(original, q["correct"]))
            rows.append(dict(query_id=q["query_id"], fp32=ids))
    write_json(second / "fixed-ranks.json", rows)
    stats = dict(fixed_selection=selected, training_weights="int8 train",
                 paired_int8_vs_fp32=paired(scores["fp32"], scores["int8"], correct),
                 results={p: summary(v) for p, v in scores.items()},
                 fp32_top10_time=latency(timings),
                 similarity=dict(questions=len(test), vectors=len(x), mean_cosine=float(np.mean(similarities)),
                                 p05_cosine=float(np.quantile(similarities, .05))))
    write_json(second / "fixed-precision.json", stats)
    return stats


def report_table(report):
    header = ["| Method | nDCG@10 | MAP@10 | MRR@10 | Hit@1 |", "|---|---:|---:|---:|---:|"]
    for name, stats in report["results"].items():
        values = [stats[key] for key in ("ndcg_at_10", "map_at_10", "mrr_at_10", "hit_at_1")]
        header.append(f"| {name} | " + " | ".join(f"{v:.4f}" for v in values) + " |")
    return "\n".join(header)


def execute(args):
    if args.review_dir:
        report = graded_snapshot(args.judgments, args.review_dir)
        print(json.dumps(report, indent=2, allow_nan=False))
        return
    if args.serve:
        corpus = build()
        third = getattr(args, "third", False)
        enhanced = third or getattr(args, "study", False)
        path = SAVED / ("third-model.json" if third else "movie-model.json" if enhanced else "model.json")
        checkpoint = json.loads(path.read_text(encoding="utf-8"))
        if corpus["release_id"] != checkpoint["release_id"]:
            raise ValueError("Serving checkpoint does not match CMU")
        from .download_models import obtain
        cmd = [sys.executable, "-m", "src.server", "--corpus", str(CORPUS), "--cache-dir", str(CACHE),
               "--port", str(args.port)]
        if enhanced:
            cmd += ["--movie-model", str(path)]
        else:
            for name, url, digest in MODELS:
                if name.startswith("encoder/") or (checkpoint["selected"] == "cross" and name.startswith("reranker/")):
                    obtain(Path("models") / name, url, digest)
            cmd += ["--encoder", "models/encoder", "--scene-model", str(path)]
            if checkpoint["selected"] == "cross":
                cmd += ["--reranker", "models/reranker"]
        if args.media:
            from src.movie_media import prepare
            prepare()
            cmd += ["--movie-pictures", "models/clip", "--whisper", "models/whisper"]
        if getattr(args, "cascade", False):
            from .build_quick import build as build_extension
            build_extension(Path("dist/ShortsTamer"))
            if getattr(args, "episodes", False):
                from .episode_index import prepare as prepare_episodes
                prepare_episodes()
            if getattr(args, "dialogue_corpus", None):
                from .dialogue_index import prepare as prepare_dialogue
                prepare_dialogue(args.dialogue_corpus)
            cmd.append("--cascade")
            if args.core_only:
                cmd.append("--core-only")
            if args.dialogue_index:
                cmd += ["--dialogue-index", str(args.dialogue_index)]
        if getattr(args, "demo", False):
            cmd.append("--require-demo")
        subprocess.run(cmd, check=True)
        return
    out = args.output_dir or Path("experiments/runs") / datetime.now().strftime("defense-%Y%m%d-%H%M%S-%f")
    if out.exists() and any(out.iterdir()):
        raise ValueError("Use a new empty run directory")
    out.mkdir(exist_ok=True, parents=True)
    download(args.fp32)
    info = provenance(args.fp32)
    write_json(out / "system.json", info)
    cross = load_reranker("models/reranker")
    tables = ["# ShortsTamer"]
    if args.defense:
        with TemporaryDirectory(prefix="shortstamer-cmu-") as temp:
            temp = getattr(args, "shared_build", None) or temp
            path = Path(temp) / "cmu" if args.fresh else CORPUS
            cache = Path(temp) / "cache" if args.fresh else CACHE
            manifest = build(path)
            stats = run_full(out, cache, path, manifest, cross)
            if args.fp32:
                second = out / "fp32"
                second.mkdir()
                reference = run_full(second, cache, path, manifest, cross, encoder="models/encoder-fp32")
                fixed = compare_precision(out, second, cache, path)
        tables += [f"## TREC ToT · {stats['questions']} in-catalog test topics · {stats['selected']}",
                   report_table(stats)]
        if args.fp32:
            tables += [f"## TREC ToT · FP32 refit · {reference['selected']}", report_table(reference),
                       "## Same learned weights and method, varying only MiniLM precision", report_table(fixed)]
        if args.judgments:
            manual = graded_snapshot(args.judgments, out)
            write_json(out / "manual.json", manual)
            tables += ["## User judgments", report_table(manual)]
    msrd = external(out, cross, args.fp32)
    for name, result in msrd.items():
        tables += [f"## MSRD · {name} · fixed candidate lists", report_table(result)]
    write_json(out / "system.json", {**info, "peak_process_bytes": memory_usage()})
    text = "\n\n".join(tables) + "\n"
    (out / "results.md").write_text(text, encoding="utf-8")
    print(text, f"\nSaved under {out}", flush=True)
