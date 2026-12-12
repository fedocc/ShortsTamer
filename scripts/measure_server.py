"""Measure a fresh Backend process with existing caches, no HTTP listener and no query log."""
import argparse
from contextlib import closing
import json
from pathlib import Path
import sqlite3
from time import perf_counter, perf_counter_ns

from .corpus_release import file_digest
from .defense_data import CORPUS
from .save_defense import read
from .trailer_metrics import times
from src.cli import memory_usage
from src.server import Backend


def run(checkpoint, media, *, all_features=False):
    from .defense import CACHE, TRANSFER
    config = read(checkpoint)
    if all_features and (config.get("version") != 3 or config["selected"] != "half_bge"):
        raise ValueError("The reduced/full comparison uses the frozen BM25 / BGE checkpoint")
    start = perf_counter()
    with closing(sqlite3.connect("", check_same_thread=False)) as db:
        backend = Backend(CORPUS, db, CACHE, whisper=Path("models/whisper") if media else None)
        backend.enable_articles(config, all_features=all_features)
        if media:
            backend.enable_movie_pictures(Path("models/clip"), CACHE)
        health = backend.health()
        if backend.ranking != config["selected"] or health["documents"] != 581809:
            raise ValueError("Mismatched server")
        report = dict(ready_seconds=perf_counter()-start, ready_peak_bytes=memory_usage(),
                      method=backend.ranking, media=media, checkpoint_sha256=file_digest(checkpoint),
                      transfer_sha256=file_digest(TRANSFER), deployment=health.get("article_version"),
                      reference_movies=health.get("reference_movies", 0), tests={},
                      scope="fresh backend, existing indexes, no HTTP. User-facing paths include comparisons.")
        for language, index in (("en", 1), ("ru", 2)):
            durations, translated = [], 0
            for record in read(TRANSFER)["items"]:
                before = perf_counter_ns()
                result = backend.scene_results(record[index])
                durations.append(perf_counter_ns()-before)
                translated += int(bool(result["translation"]))
                if not {"windows", "bm25", "dense"}.issubset(result["comparison"]) or len(result["hits"]) > 3:
                    raise ValueError("Incomplete comparison run")
            report["tests"][language] = dict(ns=durations, first_ms=durations[0]/1e6,
                                               translated=translated, **times(durations))
        if media:
            from .trailer_media import SOURCES, paths, sample_frames
            durations, verified = [], 0
            for record in read(SOURCES):
                frames, _ = sample_frames(paths(record)[0], record["start_ms"]/1000)
                before = perf_counter_ns()
                result = backend.movie_results("", frames, offsets=list(range(12)))
                durations.append(perf_counter_ns()-before)
                verified += int(result["local_visual"]["verified"])
            report["tests"]["visual"] = dict(ns=durations, verified=verified,
                                                first_ms=durations[0]/1e6, **times(durations))
        report["peak_bytes"] = memory_usage()
        return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=Path("experiments/defense/third-model.json"))
    parser.add_argument("--media", action="store_true")
    parser.add_argument("--all-features", action="store_true", help="Load all experimental fields on V3")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    data = run(args.model, args.media, all_features=args.all_features)
    with args.output.open("x", encoding="utf-8") as file:
        file.write(json.dumps(data, indent=2)+"\n")
    for test in data["tests"].values():
        del test["ns"]
    print(json.dumps(data, indent=2))
