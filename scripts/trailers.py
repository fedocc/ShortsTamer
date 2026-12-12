"""Fixed 12-second trailer benchmark. Save only ranks, identifiers, timings and coverage."""
from contextlib import closing
from datetime import datetime
from importlib.metadata import version
from io import BytesIO
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory
from time import perf_counter, perf_counter_ns

from .corpus_release import file_digest
from .defense import CACHE, SAVED
from .defense_data import CORPUS, RELEASE, build, trec
from .defense_eval import write_json
from .download_models import MODELS, obtain as weights
from .save_defense import jsonl, read
from .trailer_media import RATE, SECONDS, SOURCES, SHA256, obtain, window
from .trailer_metrics import summarize
from src.cli import memory_usage
from src.movie_media import blend, corroborated, prepare
from src.server import Backend


def timed(fn, *args):
    start = perf_counter_ns()
    result = fn(*args)
    return result, perf_counter_ns()-start


def text_hits(backend, text):
    if not text.strip():
        return []
    ranks, _ = backend.scene_index.rank(text, backend.scene_models, only=backend.ranking, limit=10)
    return [h["target_id"] for h in ranks[backend.ranking]]


def warmup(backend):
    from PIL import Image
    import numpy as np
    # Exercise encoder, ranker, decoder, VAD and CLIP without seeing any benchmark input.
    text_hits(backend, "A person enters the room")
    stream = BytesIO()
    Image.new("RGB", (240, 240), (96, 96, 96)).save(stream, "JPEG")
    model = backend.movie_pictures
    model.match(model.encode([stream.getvalue()]))
    signal = np.sin(np.arange(RATE*2)*.07).astype(np.float32)*.1
    for use_vad in (False, True):
        segments, _ = backend.whisper.transcribe(signal, beam_size=3, vad_filter=use_vad, language="en",
                                                condition_on_previous_text=False)
        list(segments)


def article_hits(index, checkpoint, text):
    if not text.strip():
        return []
    hits, _, _ = index.live(text, checkpoint, limit=10)
    return [h["target_id"] for h in hits]


def finish_ranking(sample, ranking, t):
    for fn, method, key in ((blend, "rrf", "fusion"), (corroborated, "consensus", "agreement")):
        ranking[method], t[key] = timed(fn, ranking["speech"], ranking["frames"])
        t[method] = t["speech"] + t["frames"] + t[key]
    return dict(sample, predictions=ranking, time_ns=t)


def run_clip(backend, row, articles=()):
    ranking, t = {}, {}
    (caption, audio, images, info), t["decode"] = timed(window, row)
    ranking["captions"], t["captions"] = timed(text_hits, backend, caption)
    transcript, t["transcribe"] = timed(backend.transcribe, audio)
    words = transcript["text"]
    ranking["speech"], t["speech_search"] = timed(text_hits, backend, words)
    t["speech"] = t["transcribe"] + t["speech_search"]
    model = backend.movie_pictures
    ranking["frames"], t["frames"] = timed(lambda: model.match(model.encode(images)))
    sample = dict(file_id=row["file_id"], target_id=row["target_id"], covered=row["covered"],
                  start_ms=row["start_ms"], caption_words=len(caption.split()), speech_words=len(words.split()),
                  language=transcript.get("language"), **info)
    base = finish_ranking(sample, ranking, t)
    for index, model, records in articles:
        # Treat timing as if the model ran alone. Decode, ASR and CLIP are actually shared.
        trial = dict(frames=ranking["frames"])
        times = {key: t[key] for key in ("decode", "transcribe", "frames")}
        trial["captions"], times["captions"] = timed(article_hits, index, model, caption)
        trial["speech"], times["speech_search"] = timed(article_hits, index, model, words)
        times["speech"] = times["transcribe"] + times["speech_search"]
        records.append(finish_ranking(sample, trial, times))
    return base


def evaluate(out, cache, corpus, manifest, *, article_path=None):
    checkpoint = read(SAVED / "model.json")
    if checkpoint["selected"] != "ltr" or checkpoint["release_id"] != RELEASE:
        raise ValueError("Requires the V1 model frozen on TREC 2023 development")
    config = dict(model_sha256=file_digest(SAVED / "model.json"), corpus=RELEASE,
                  manifest_sha256=file_digest(SOURCES), movie_hashes_sha256=file_digest(SHA256),
                  packages={k: version(k) for k in ("av", "faster-whisper", "ctranslate2", "onnxruntime", "Pillow")},
                  seconds=SECONDS, fps=1, rate=RATE, beam=3, captions="English, SRT with overlapping intervals",
                  visual="CLIP ViT-B/32, average of 12 normalized frames, two prompts per film", rrf_constant=60)
    with closing(sqlite3.connect(":memory:")) as db:
        start = perf_counter()
        backend = Backend(corpus, db, cache, encoder=Path("models/encoder"), whisper=Path("models/whisper"))
        backend.enable_scene_search(checkpoint)
        config.update(text_and_asr_open_s=perf_counter()-start, dense_cached=backend.dense.cache_hit,
                      lexical_cached=backend.search.cache_hit)
        start = perf_counter()
        backend.enable_movie_pictures(Path("models/clip"), cache)
        config.update(vision_open_s=perf_counter()-start, vision=backend.movie_pictures.info)
        prior = {r["correct"] for part in ("train", "dev", "test") for r in trec(part)}
        for row in manifest:
            if row["target_id"] in prior or (row["target_id"] in backend.scene_index.groups) != row["covered"]:
                raise ValueError("Unexpected overlap or coverage")
        print("Warming up text, Whisper and CLIP", flush=True)
        warmup(backend)
        rows = []
        trials = []
        if article_path is not None:
            from .third_study import open_third
            index, _ = open_third(article_path)
            if backend.scene_index.ids != index.ids:
                raise ValueError("V1 and article rankers need identical catalogs")
            for ranker, prefix in ((index.base, "movie"), (index, "third")):
                model = read(SAVED / (prefix + "-model.json"))
                article_hits(ranker, model, "A person enters the room")
                trials.append((ranker, model, []))
        for i, row in enumerate(manifest, 1):
            print(f"Clip {i}/{len(manifest)}", row["file_id"], flush=True)
            rows.append(run_clip(backend, row, trials))
    config["peak_process_bytes"] = memory_usage()
    for version_id, (_, model, records) in enumerate(trials, 2):
        prefix = "movie" if version_id == 2 else "third"
        shared = {k: v for k, v in config.items() if k not in ("text_and_asr_open_s", "dense_cached", "lexical_cached")}
        shared.update(model_sha256=file_digest(SAVED / (prefix + "-model.json")),
                      generation=version_id, method=model["selected"], shared_inputs="video-ranks.jsonl")
        stats = summarize(records)
        jsonl(out / f"video-v{version_id}-ranks.jsonl", records)
        write_json(out / f"video-v{version_id}.json", dict(**stats, config=shared))
        print("Article model", version_id, "correct @1/@3",
              {k: (v["correct1"], v["correct3"]) for k, v in stats["results"].items()}, flush=True)
    stats = summarize(rows)
    jsonl(out / "video-ranks.jsonl", rows)
    write_json(out / "video.json", dict(**stats, config=config))
    for k, v in stats["results"].items():
        print(k, "top1 / top3:", v["correct1"], v["correct3"], "accepted:", v["accepted"],
              "false:", v["false_accepts"], "latency:", v["latency"], flush=True)


def execute(args):
    out = args.output_dir or Path("experiments/runs") / datetime.now().strftime("video-%Y%m%d-%H%M%S-%f")
    if out.exists() and any(out.iterdir()):
        raise ValueError("Choose an empty output directory")
    out.mkdir(exist_ok=True, parents=True)
    manifest = read(SOURCES)
    if len(manifest) != 29 or len({r["target_id"] for r in manifest}) != len(manifest):
        raise ValueError("Unexpected video population")
    obtain(manifest)
    prepare()
    for name, url, sha in MODELS:
        if name.startswith("encoder/"):
            weights(Path("models") / name, url, sha)
    with TemporaryDirectory(prefix="shortstamer-clips-") as tmp:
        tmp = getattr(args, "shared_build", None) or tmp
        corpus = Path(tmp) / "cmu" if args.fresh else CORPUS
        cache = Path(tmp) / "cache" if args.fresh else CACHE
        build(corpus)
        articles = None
        if getattr(args, "compare_articles", False):
            from .movie_catalog import ENRICHED
            articles = Path(tmp) / "articles" if args.fresh else ENRICHED
        evaluate(out, cache, corpus, manifest, article_path=articles)
    print("Saved under", out, flush=True)
