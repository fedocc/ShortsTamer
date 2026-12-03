"""Second study: select using the now-explored 2023 test, then evaluate held-out movies from 2024."""
from collections import defaultdict
from contextlib import closing
from datetime import datetime
import hashlib
import json
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory
from time import perf_counter, perf_counter_ns

import numpy as np

from src.cli import memory_usage
from src.movie_rank import CANDIDATES, SINGLE, VARIANTS, differences, fit_monotone, ordering
from src.server import Backend
from .corpus_release import file_digest
from .defense import CACHE, SAVED, TRANSFER, report_table
from .defense_data import CORPUS, RELEASE, SEED, build
from .defense_eval import write_json
from .defense_metrics import deltas, latency, one_answer, paired, summary
from .defense_topics import split_topics
from .download_models import MODELS, obtain
from .movie_catalog import ENRICHED
from .movie_index import open_movies
from .save_defense import jsonl, read

METHODS = tuple(dict.fromkeys((*SINGLE, *VARIANTS, *CANDIDATES)))
COMPARE = ("bm25", "plot_bm25", "ltr", "enriched")
MODEL = "movie-model.json"


def fit(index, questions):
    samples = defaultdict(list)
    rngs = {name: np.random.default_rng(SEED) for name in VARIANTS}
    for topic in questions:
        if not topic["covered"]:
            continue
        ev = index.evidence(topic["text"], control=True)
        for name, keys in VARIANTS.items():
            samples[name].append(differences(ev.values, index.groups[topic["correct"]], keys, rng=rngs[name]))
    return {name: dict(features=list(VARIANTS[name]), **fit_monotone(groups)) for name, groups in samples.items()}


def ranks(index, text, models, reference=None):
    ev = index.evidence(text, control=True)
    ids = {m: [index.ids[i] for i, _ in ordering(ev.values, m, models)] for m in METHODS}
    if reference is not None:
        runs, _ = reference.scene_index.rank(text, reference.scene_models)
        ids.update({name: [r["target_id"] for r in runs[name]] for name in COMPARE[:3]})
    return ids


def score(index, questions, models, out, stem, *, selected=None, reference=None):
    scores = defaultdict(list)
    rows, families, diagnostic = [], [], []
    for q in questions:
        if not q["covered"]:
            continue
        desired = q["correct"]
        results = ranks(index, q["text"], models, reference)
        for name, ids in results.items():
            scores[name].append(one_answer(ids, desired))
        positions = {m: ids.index(desired) + 1 if desired in ids else None for m, ids in results.items()}
        rows.append(dict(query_id=q["query_id"], correct=desired, top10=results, ranks=positions))
        families.append(desired)
        if selected:
            diagnostic.append(dict(query_id=q["query_id"], ndcg=scores[selected][-1]["ndcg_at_10"],
                                   correct=desired, found=results[selected][0] if results[selected] else None,
                                   rank=positions[selected], bm25_rank=positions["bm25"]))
    table = {k: summary(v) for k, v in scores.items()}
    jsonl(out / f"{stem}-ranks.jsonl", rows)
    stats = dict(questions=len(rows), distinct_targets=len(set(families)), all_questions=len(questions),
                 hit1_all={k: v["hit_at_1"] * len(rows) / len(questions) for k, v in table.items()},
                 missing=[dict(query_id=q["query_id"], correct=q["correct"]) for q in questions if not q["covered"]],
                 results=table)
    if selected:
        stats.update(selected=selected, paired_final_vs_bm25=paired(scores["bm25"], scores[selected], families),
                     other_tests={m: paired(scores[m], scores[selected], families) for m in COMPARE[1:]},
                     delta_vs_full=deltas(table, "movie_ltr", VARIANTS),
                     errors=sorted(diagnostic, key=lambda x: (x["ndcg"], x["query_id"]))[:5])
    return stats, rows


def transfer(index, model, prior):
    from src.movie_translate import RussianQuery, expanded_live, FILES
    controls = read(TRANSFER)
    ground = {q["query_id"]: q["correct"] for q in prior if q["covered"]}
    translator = RussianQuery()
    scores = {"ru": [], "en": [], "ru_opus": []}
    times, translated = [], 0
    examples = []
    for n, lang in enumerate(("en", "ru"), 1):
        for row in controls["items"]:
            qid = "tot23-test-" + row[0]
            hits, _, _ = index.live(row[n], model, limit=10)
            ids = [r["target_id"] for r in hits]
            scores[lang].append(one_answer(ids, ground[qid]))
            examples.append(dict(query_id=qid, language=lang, correct=ground[qid], ids=ids))
            if lang == "ru":
                start = perf_counter_ns()
                hits, _, _, translation = expanded_live(index, row[n], model, translator, limit=10)
                times.append(perf_counter_ns()-start)
                translated += int(bool(translation))
                ids = [r["target_id"] for r in hits]
                scores["ru_opus"].append(one_answer(ids, ground[qid]))
                examples.append(dict(query_id=qid, language="ru_opus", correct=ground[qid], ids=ids))
    return dict(scope=controls["scope"], queries=len(controls["items"]), per_query=examples,
                translated=translated, translation_files=FILES, expanded_delay=latency(times),
                results={name: summary(values) for name, values in scores.items()})


def time_live(index, checkpoint, questions, rows):
    times, first = [], None
    for q, stored in zip((q for q in questions if q["covered"]), rows, strict=True):
        if stored["query_id"] != q["query_id"]:
            raise ValueError("Wrong question in serving replay")
        t0 = perf_counter_ns()
        hits, _, _ = index.live(q["text"], checkpoint, limit=3)
        ns = perf_counter_ns() - t0
        if [r["target_id"] for r in hits] != stored["top10"][checkpoint["selected"]][:3]:
            raise ValueError("Inconsistent top three in deployed model")
        times.append(ns)
        if first is None:
            first = ns / 1e6
    return dict(warm=True, exact_top3_matches=len(times), first_ms=first, **latency(times),
                scope="text only with side-by-side comparisons, no network, UI or media decoding")


def train(index, out):
    topics, split = split_topics(index.groups)
    print("Learning nonnegative pairwise weights on TREC 2023 train + dev", flush=True)
    start = perf_counter()
    models = fit(index, topics["train"] + topics["dev"])
    training_seconds = perf_counter() - start
    dev, _ = score(index, topics["test"], models, out, "movie-dev")
    selected = max(CANDIDATES, key=lambda k: dev["results"][k]["ndcg_at_10"])
    checkpoint = dict(release_id=RELEASE, selected=selected, models=models, candidates=list(CANDIDATES),
                      seed=SEED, fit=["tot23-train", "tot23-dev"], selection="tot23-test",
                      movie_order_sha256=hashlib.sha256("\n".join(index.ids).encode()).hexdigest())
    write_json(out / MODEL, checkpoint)
    write_json(out / "movie-dev.json", dict(**dev, split=split, training_seconds=training_seconds))
    print(report_table(dev), "\nFrozen selection:", selected, file_digest(out / MODEL), flush=True)
    write_json(out / "movie-transfer.json", transfer(index, checkpoint, topics["test"]))
    from .defense_scale import test_scale
    print("Index diagnostics on E5 and development questions only", flush=True)
    write_json(out / "movie-scale.json", test_scale(index, topics["dev"], sections=True))


def evaluate(index, out, corpus, cache):
    from .tot24 import tasks, DATA
    from .defense_data import trec

    checkpoint = read(out / MODEL)
    groups, info = tasks(index.groups)
    info.update(prior=sorted({q["correct"] for part in ("train", "dev", "test") for q in trec(part)}),
                model_sha256=file_digest(out / MODEL), reference_sha256=file_digest(SAVED / "model.json"),
                sources={name: dict(url=url, sha256=sha) for name, (url, sha) in DATA.items()})
    write_json(out / "movie-cohort.json", info)
    with closing(sqlite3.connect(":memory:")) as db:
        reference = Backend(corpus, db, cache, encoder=Path("models/encoder"))
        reference.enable_scene_search(read(SAVED / "model.json"))
        if reference.ranking != "ltr" or reference.scene_index.ids != index.ids:
            raise ValueError("The baseline must use the same catalog and V1 checkpoint")
        for group, topics in groups.items():
            print("TREC 2024", group, flush=True)
            result, rows = score(index, topics, checkpoint["models"], out, f"movie-{group}",
                                 selected=checkpoint["selected"], reference=reference)
            result["latency"] = time_live(index, checkpoint, topics, rows)
            write_json(out / f"movie-{group}.json", result)
            print(report_table(result), result["paired_final_vs_bm25"], result["latency"], flush=True)


def execute(args):
    if args.serve:
        from .defense import execute as serve
        return serve(args)
    out = args.output_dir or Path("experiments/runs") / datetime.now().strftime("movies-%Y%m%d-%H%M%S-%f")
    if out.exists() and any(out.iterdir()):
        raise ValueError("Use an empty output directory")
    out.mkdir(exist_ok=True, parents=True)
    for name, url, sha in MODELS:
        if name.startswith("encoder/"):
            obtain(Path("models") / name, url, sha)
    with TemporaryDirectory(prefix="shortstamer-v2-") as tmp:
        folder, corpus, cache = ENRICHED, CORPUS, CACHE
        if args.fresh:
            tmp = getattr(args, "shared_build", None) or tmp
            folder, corpus, cache = (Path(tmp) / s for s in ("articles", "cmu", "cache"))
        build(corpus)
        index, resources = open_movies(folder, control=True)
        train(index, out)
        resources.update(training_peak_bytes=memory_usage())
        evaluate(index, out, corpus, cache)
        write_json(out / "movie-resources.json", dict(resources, peak_process_bytes=memory_usage()))
    print("Saved under", out, flush=True)
