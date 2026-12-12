"""Repeat the fixed trailer windows in two different conditions. Never conflate copies and unseen shots."""
from datetime import datetime
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from src.cli import memory_usage
from src.local_clip import ImageEncoder, norm
from src.movie_media import build_vectors, catalog, prepare
from src.scene_rank import top
from src.trailer_gallery import MARGIN, MIN_SIM, MIN_HITS, SLOP
from .corpus_release import file_digest
from .defense import CACHE
from .defense_eval import write_json
from .gallery_index import CLIP, STORE, build, portrait
from .gallery_metrics import metrics
from .save_defense import jsonl, read
from .trailer_media import SOURCES, paths, sample_frames, obtain, SECONDS
from .trailers import timed


def compare(gallery, limited, title_vectors, encoder, row):
    images, _ = sample_frames(paths(row)[0], row["start_ms"]/1000)
    cropped = [portrait(buf, 55) for buf in images]
    offsets = np.arange(len(images))
    def encode(frames):
        return np.asarray([encoder.encode(buf, padded=True) for buf in frames])

    raw, a = timed(encode, images)
    vertical, b = timed(encode, cropped)
    def titles():
        with np.errstate(all="ignore"):
            scores = title_vectors @ norm(raw.mean(axis=0))
        return [gallery.ids[i] for i in top(scores, 10)]

    baseline, t0 = timed(titles)
    other, t1 = timed(limited.search, raw, offsets)
    independent, t2 = timed(limited.search, vertical, offsets)
    full, t3 = timed(lambda: gallery.search(vertical, offsets, full_only=True))
    dual, t4 = timed(gallery.search, vertical, offsets)
    verified, t5 = timed(lambda: dual.verified)
    # This is the only inference call where ground truth is consulted, solely to remove it.
    without = gallery.search(vertical, offsets, exclude=row["target_id"])
    return dict(file_id=row["file_id"], target_id=row["target_id"], covered=row["covered"],
                frame_count=len(images), leave_out=without.verified,
                verification=dict(winner=dual.order[0], cosine=dual.score, margin=dual.margin, support=dual.support),
                negative=dict(winner=without.order[0], cosine=without.score, margin=without.margin,
                              support=without.support),
                orders=dict(titles26=baseline, other_times=other.order, other_vertical=independent.order,
                            same_full=full.order, same_dual=dual.order, verified=verified),
                time_ns=dict(titles26=a+t0, other_times=a+t1, other_vertical=b+t2,
                             same_full=b+t3, same_dual=b+t4, verified=b+t4+t5))


def execute(args):
    out = args.output_dir or Path("experiments/runs") / datetime.now().strftime("gallery-%Y%m%d-%H%M%S-%f")
    if out.exists() and any(out.iterdir()):
        raise ValueError("Expected a new run directory")
    out.mkdir(exist_ok=True, parents=True)
    records = read(SOURCES)
    obtain(records)
    prepare()
    bounds = {r["target_id"]: (r["start_ms"]/1000, r["start_ms"]/1000 + SECONDS) for r in records}
    with TemporaryDirectory(prefix="shortstamer-gallery-") as tmp:
        tmp = getattr(args, "shared_build", None) or tmp
        gallery, info = build(Path(tmp) / "gallery" if args.fresh else STORE)
        limited = gallery.exclude_windows(bounds)
        titles = catalog()
        lookup = {name: i for i, (name, _, _) in enumerate(titles)}
        vectors, _ = build_vectors(CLIP, titles, Path(tmp) / "cache" if args.fresh else CACHE)
        title_vectors = vectors[[lookup[name] for name in gallery.ids]]
        encoder = ImageEncoder(CLIP)
        rows = []
        for i, r in enumerate(records, 1):
            print(f"Query {i} of {len(records)}", flush=True)
            rows.append(compare(gallery, limited, title_vectors, encoder, r))
        summary = metrics(rows)
        report = dict(**summary, gallery=info, manifest_sha256=file_digest(SOURCES),
                      independent_references=len(limited.times), peak_process_bytes=memory_usage(),
                      thresholds=dict(margin=MARGIN, min_similarity=MIN_SIM, min_hits=MIN_HITS, tolerance=SLOP))
        from .gallery_controls import evaluate
        report["controls"] = evaluate(gallery, encoder, report["thresholds"])
        report["peak_process_bytes"] = memory_usage()
        for condition, numbers in report["controls"]["results"].items():
            print(condition, "false final / any prefix / total outside:",
                  numbers["false_final"], numbers["false_any"], numbers["outside"], flush=True)
        jsonl(out / "gallery-ranks.jsonl", rows)
        write_json(out / "gallery.json", report)
    if not args.fresh:
        from .movie_art import local_stills
        print("Local gallery previews:", local_stills(records))
    for k, s in summary["results"].items():
        print(k, s["correct1"], s["correct3"], s["accepted"], s["false_accepts"], s["latency"])
    print("Leave-one-out false accepts:", summary["leave_out_false_accepts"])
    print("Saved under", out, flush=True)
