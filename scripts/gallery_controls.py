"""Independent film controls for false confirmations. Only inference imports numerical modules."""
from math import isfinite
from pathlib import Path
from tempfile import TemporaryDirectory
import time

from .aligned import aligned
from .corpus_release import file_digest
from .save_defense import read
from .trailer_media import DIRECTORY, SOURCES, SECONDS, fetch, paths, sample_frames, verify_movie

MANIFEST = Path("data/evaluation/gallery-controls.json")
HASHES = MANIFEST.with_name("gallery-controls-sha256.json")
CROPS = ("vertical", "full")


def population():
    original = read(SOURCES)
    allowed = {r["target_id"] for r in original if r["covered"]}
    excluded = {r["file_id"] for r in original}
    controls = read(MANIFEST)
    digests = read(HASHES)
    ids = {r["file_id"] for r in controls}
    work_ids = [r["gallery_id"] for r in controls if r["gallery_id"] is not None]
    if (len(ids) != len(controls) or len(ids) != 33 or ids & excluded or {str(i) for i in ids} != set(digests)
            or len(work_ids) != 3 or len(set(work_ids)) != 2 or not (set(work_ids) <= allowed)):
        raise ValueError("Unexpected additional trailer population")
    for record in controls:
        if (record["license_label"] != "Public domain" or record["duration_ms"] < 30000 or
                abs(2*record["start_ms"] + SECONDS * 1000 - record["duration_ms"]) > 1):
            raise ValueError("Invalid license or noncentral window")
    return controls, allowed, digests


def obtain_controls(rows, hashes, root=DIRECTORY / "controls"):
    root.mkdir(exist_ok=True, parents=True)
    found = []
    for row in rows:
        video, _ = paths(dict(row, caption_revision=0), root)
        digest = hashes[str(row["file_id"])]
        if video.is_file():
            verify_movie(video, row, digest)
        else:
            print("Fetching control", row["file_id"], flush=True)
            with TemporaryDirectory(dir=root) as tmp:
                candidate = Path(tmp) / video.name
                fetch(row["url"], candidate, row["bytes"])
                verify_movie(candidate, row, digest)
                candidate.replace(video)
            time.sleep(50)
        found.append(video)
    return found


def confirmation(sequence, gallery_ids, thresholds):
    if len(sequence) != SECONDS:
        raise ValueError("Need one prediction for every prefix")
    choices = []
    for i, (leader, score, margin, support) in enumerate(sequence, start=1):
        if (leader not in gallery_ids or not isfinite(score) or abs(score) > 1.001 or not 0 <= margin <= 2.001
                or type(support) is not int or not 0 <= support <= i):
            raise ValueError("Invalid prefix observation")
        ok = margin >= thresholds["margin"] and support >= thresholds["min_hits"]
        choices.append(leader if ok else None)
    return choices


def summarize(rows, sources, allowed, thresholds):
    if thresholds != dict(margin=.05, min_similarity=.80, min_hits=3, tolerance=1.25):
        raise ValueError("Predeclared thresholds changed")
    result = {}
    for crop in CROPS:
        negative, repeat = [], []
        for example, truth in aligned(rows, sources):
            if (example["file_id"] != truth["file_id"] or len(example["delays_ms"]) != SECONDS
                    or any(not 0 <= v < 500 for v in example["delays_ms"])):
                raise ValueError("Wrong video sequence or sample times")
            sequence = example[crop]
            choices = confirmation(sequence, allowed, thresholds)
            work = truth["gallery_id"]
            if work is None:
                negative.append(choices)
            else:
                repeat.append(dict(file_id=truth["file_id"], target=work, leader=sequence[-1][0],
                                   accepted=choices[-1], first_confirmation=next((k for k in choices if k), None)))
        if not negative or not repeat:
            raise ValueError("Both conditions must be present")
        result[crop] = dict(outside=len(negative), false_final=sum(r[-1] is not None for r in negative),
                            false_any=sum(any(r) for r in negative), alternate=len(repeat),
                            correct_leader=sum(r["leader"] == r["target"] for r in repeat),
                            correct_final=sum(r["accepted"] == r["target"] for r in repeat),
                            wrong_final=sum(r["accepted"] not in (None, r["target"]) for r in repeat),
                            early_mistake=sum(r["first_confirmation"] not in (None, r["target"]) for r in repeat),
                            details=repeat)
    return result


def verify(report, thresholds):
    sources, allowed, _ = population()
    if (report["manifest_sha256"] != file_digest(MANIFEST) or report["hashes_sha256"] != file_digest(HASHES)
            or report["results"] != summarize(report["rows"], sources, allowed, thresholds)):
        raise ValueError("Control results differ from the saved evidence")


def evaluate(gallery, encoder, thresholds):
    from .gallery_index import portrait
    sources, allowed, hashes = population()
    if set(gallery.ids) != allowed:
        raise ValueError("Changed reference films")
    rows = []
    for i, (row, file) in enumerate(aligned(sources, obtain_controls(sources, hashes)), start=1):
        images, times = sample_frames(file, row["start_ms"]/1000)
        record = dict(file_id=row["file_id"], delays_ms=times)
        for crop in CROPS:
            vectors = [encoder.encode(portrait(buf, 55) if crop == "vertical" else buf, padded=True)
                       for buf in images]
            decisions = []
            for n in range(1, SECONDS+1):
                match = gallery.search(vectors[:n], list(range(n)))
                decisions.append([match.order[0], match.score, match.margin, int(match.support)])
            record[crop] = decisions
        rows.append(record)
        print(f"Additional trailer {i}/{len(sources)}", flush=True)
    return dict(manifest_sha256=file_digest(MANIFEST), hashes_sha256=file_digest(HASHES),
                schema=["leader", "mean_best_cosine", "top_two_margin", "distinct_temporal_matches"],
                results=summarize(rows, sources, allowed, thresholds), rows=rows)


if __name__ == "__main__":
    sources, _, hashes = population()
    print("Verified", len(obtain_controls(sources, hashes)), "additional video files")
