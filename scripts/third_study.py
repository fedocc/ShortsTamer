"""Last round. Select on 2024 real text, freeze weights and abstention, then open 2025."""
from collections import defaultdict
from contextlib import closing
from datetime import datetime
import hashlib
from pathlib import Path
from types import SimpleNamespace
import sqlite3
from tempfile import TemporaryDirectory
from time import perf_counter, perf_counter_ns

import numpy as np

from src.cli import memory_usage
from src.movie_rank import fit_monotone
from src.server import Backend
from src.third_rank import ALL, METHODS, OPTIONS, VARIANTS, ThirdIndex, pairs, rank
from .bge_vectors import WIDTH, bge_encoder, prepare_vectors
from .corpus_release import file_digest
from .defense import CACHE, SAVED, report_table
from .defense_data import CORPUS, RELEASE, SEED, build
from .defense_eval import write_json
from .defense_metrics import deltas, one_answer, paired, summary
from .defense_topics import split_topics
from .download_models import MODELS, obtain
from .movie_catalog import ENRICHED
from .movie_index import open_movies
from .movie_links import prepare_links
from .save_defense import jsonl, read
from .scene_study import time_live, transfer
from .third_metrics import by_exposure, decision, selective, threshold_on_dev
from .tot24 import tasks as development

MODEL = "third-model.json"
BENCHMARKS = ("bm25", "plot_bm25", "ltr", "enriched", "movie_ltr")


def open_third(folder=ENRICHED):
    began = perf_counter()
    base, resources = open_movies(folder)
    encoder = bge_encoder()
    english = prepare_vectors(encoder, folder)
    links, mentions = prepare_links(folder)
    matrix = np.memmap(folder / "bge-index.f32", mode="r", dtype="<f4", shape=(english["rows"], WIDTH))
    index = ThirdIndex(base, encoder, matrix, mentions)
    return index, dict(base=resources, links=links, bge=english, startup_seconds=perf_counter()-began)


def fit(index, questions):
    rows = []
    rng = np.random.default_rng(SEED)
    for topic in questions:
        if not topic["covered"]:
            continue
        ev = index.evidence(topic["text"])
        rows.append(pairs(ev.values, index.groups[topic["correct"]], rng))
        if len(rows) % 50 == 0:
            print("Fitted topics collected:", len(rows), flush=True)
    models = {}
    for name, keys in VARIANTS.items():
        subset = [ALL.index(k) for k in keys]
        fitted = fit_monotone([row[:, subset] for row in rows])
        models[name] = dict(features=list(keys), **fitted)
    return models


def evaluate(index, questions, model, out, group, reference=None):
    rows, choices, scores = [], [], defaultdict(list)
    for q in questions:
        ev = index.evidence(q["text"])
        orders, report = {}, {}
        for method in (METHODS if q["covered"] else OPTIONS):
            result = rank(ev.values, method, model)
            ids = [index.ids[pos] for pos, _ in result]
            orders[method] = ids
            if method in OPTIONS:
                report[method] = dict(margin=decision(result), first=ids[0] if ids else None)
        target = q["correct"]
        choices.append(dict(query_id=q["query_id"], correct=target, covered=q["covered"], decisions=report))
        if not q["covered"]:
            continue
        if reference is not None:
            runs, _ = reference.scene_index.rank(q["text"], reference.scene_models)
            for name in BENCHMARKS[:3]:
                orders[name] = [h["target_id"] for h in runs[name]]
        places = {}
        for method, ids in orders.items():
            scores[method].append(one_answer(ids, target))
            places[method] = ids.index(target) + 1 if target in ids else None
        rows.append(dict(query_id=q["query_id"], correct=target, ranks=places, top10=orders,
                         inlinks=index.counts[index.groups[target]]))
    results = {method: summary(values) for method, values in scores.items()}
    path = out / ("third-" + group)
    jsonl(path.with_name(path.name+"-ranks.jsonl"), rows)
    jsonl(path.with_name(path.name+"-decisions.jsonl"), choices)
    stats = dict(questions=len(rows), all_questions=len(choices),
                 missing=[dict(query_id=r["query_id"], correct=r["correct"]) for r in choices if not r["covered"]],
                 results=results, hit1_all={k: v["hit_at_1"]*len(rows)/len(choices) for k, v in results.items()})
    if reference is None:
        return stats, choices
    chosen, threshold = model["selected"], model["threshold"]
    ids = [row["correct"] for row in rows]
    if len(set(ids)) != len(ids):
        raise ValueError("Repeated film in final evaluation")
    diag = [dict(query_id=row["query_id"], correct=row["correct"],
                 found=(row["top10"][chosen] or [None])[0], rank=row["ranks"][chosen],
                 ndcg=score["ndcg_at_10"], bm25_rank=row["ranks"]["bm25"])
            for row, score in zip(rows, scores[chosen], strict=True)]
    stats.update(selected=chosen, paired_final_vs_bm25=paired(scores["bm25"], scores[chosen], ids),
                 other_tests={k: paired(scores[k], scores[chosen], ids) for k in BENCHMARKS[1:]},
                 selective=selective(choices, chosen, threshold), delta_vs_joint=deltas(results, "joint", VARIANTS),
                 exposure=by_exposure(rows, dict.fromkeys((chosen, "joint", "no_links", "enriched"))),
                 latency=time_live(index, model, questions, rows),
                 errors=sorted(diag, key=lambda x: (x["ndcg"], x["query_id"]))[:5])
    write_json(path.with_suffix(".json"), stats)
    print(report_table(stats), stats["paired_final_vs_bm25"], stats["selective"], stats["latency"], flush=True)


def dimension_study(index, topics):
    from src.bge import INSTRUCTION
    from .defense_scale import test_scale

    class Adapter:
        def encode(self, texts, **_):
            return index.encoder.encode(texts)

    collection = SimpleNamespace(model=Adapter(), vectors=index.vectors, ids=index.ids, starts=index.starts)
    return test_scale(collection, topics, sections=True, section_prefix=INSTRUCTION, section_model="BGE")


def train(index, out):
    topics, split = split_topics(index.groups)
    prior = read(SAVED / "movie-model.json")
    movie_order = hashlib.sha256("\n".join(index.ids).encode()).hexdigest()
    if prior["selected"] != "movie_ltr" or prior["movie_order_sha256"] != movie_order:
        raise ValueError("Use V2 on the same movies for the fallback")
    print("Pairwise training on the three 2023 splits only", flush=True)
    start = perf_counter()
    models = fit(index, topics["train"]+topics["dev"]+topics["test"])
    training_seconds = perf_counter()-start
    model = dict(release_id=RELEASE, version=3, models=models, candidates=list(OPTIONS), seed=SEED,
                 v2={"movie_ltr": prior["models"]["movie_ltr"]},
                 fit=["tot23-train", "tot23-dev", "tot23-test"], selection="tot24-real",
                 v2_sha256=file_digest(SAVED / "movie-model.json"), movie_order_sha256=movie_order)
    dev = development(index.groups)[0]["real"]
    stats, observations = evaluate(index, dev, model, out, "dev")
    winner = max(OPTIONS, key=lambda k: stats["results"][k]["ndcg_at_10"])
    model.update(selected=winner, threshold=threshold_on_dev(observations, winner))
    write_json(out / MODEL, model)
    write_json(out / "third-dev.json", dict(**stats, split=split, training_seconds=training_seconds,
                                            selective=selective(observations, winner, model["threshold"])))
    print(report_table(stats), "\nFrozen selection:", winner, model["threshold"], file_digest(out / MODEL), flush=True)
    write_json(out / "third-transfer.json", transfer(index, model, topics["test"]))
    print("BGE index measurements on 2023 development questions", flush=True)
    write_json(out / "third-scale.json", dimension_study(index, topics["dev"]))


def test(index, out, corpus, cache):
    from .tot25 import DATA, tasks
    model = read(out / MODEL)
    batches, meta = tasks(index.groups)
    meta.update(model_sha256=file_digest(out / MODEL), reference_sha256=file_digest(SAVED / "model.json"),
                sources={name: dict(url=url, sha256=sha) for name, (url, sha) in DATA.items()})
    write_json(out / "third-cohort.json", meta)
    with closing(sqlite3.connect(":memory:")) as db:
        reference = Backend(corpus, db, cache, encoder=Path("models/encoder"))
        reference.enable_scene_search(read(SAVED / "model.json"))
        if reference.ranking != "ltr" or reference.scene_index.ids != index.ids:
            raise ValueError("Catalog or model mismatch")
        for group, questions in batches.items():
            print("Held out:", group, flush=True)
            evaluate(index, questions, model, out, group, reference)


def execute(args):
    if args.serve:
        from .defense import execute as serve
        return serve(args)
    out = args.output_dir or Path("experiments/runs") / datetime.now().strftime("third-%Y%m%d-%H%M%S-%f")
    if out.exists() and any(out.iterdir()):
        raise ValueError("Use an empty output directory")
    out.mkdir(exist_ok=True, parents=True)
    for name, url, sha in MODELS:
        if name.startswith("encoder/"):
            obtain(Path("models") / name, url, sha)
    with TemporaryDirectory(prefix="shortstamer-v3-") as tmp:
        folder, corpus, cache = ENRICHED, CORPUS, CACHE
        if args.fresh:
            tmp = getattr(args, "shared_build", None) or tmp
            folder, corpus, cache = (Path(tmp) / s for s in ("articles", "cmu", "cache"))
        build(corpus)
        index, resources = open_third(folder)
        train(index, out)
        resources.update(training_peak_bytes=memory_usage())
        test(index, out, corpus, cache)
        write_json(out / "third-resources.json", dict(resources, peak_process_bytes=memory_usage()))
    print("Saved under", out, flush=True)
