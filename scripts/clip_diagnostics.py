"""Stress the frozen trailer verifier on the declared 59 clips. No data leaves this process."""
import argparse
from base64 import b64decode
from hashlib import sha256
from io import BytesIO
import json
from math import isfinite
from pathlib import Path
from statistics import median

from .aligned import aligned
from .corpus_release import file_digest
from .extension_evidence import expectations
from .gallery_controls import population, obtain_controls, MANIFEST, HASHES
from .save_defense import read
from .trailer_media import SOURCES, SHA256, SECONDS, obtain, paths, sample_frames

PUBLISHED = Path("experiments/clip-diagnostics.json")
BASE = Path("experiments/defense")
VISUAL = ("jpeg", "mirror", "zoom", "bar")
METHODS = ("original", "drop", "speed", *VISUAL)
NEGATIVES = ("still", "montage")
THRESHOLDS = dict(margin=.05, min_similarity=.80, min_hits=3, tolerance=1.25)


def config():
    sources = (SOURCES, SHA256, MANIFEST, HASHES, Path("scripts/extension_inputs.py"),
               Path("scripts/trailer_media.py"), Path("src/trailer_gallery.py"))
    return dict(thresholds=THRESHOLDS, reference_movies=26, seconds=SECONDS,
                sha256={p.as_posix(): file_digest(p) for p in sources},
                observation=["winner", "average", "margin", "support", "distinct_inputs"],
                scope="first prefix accepted by the image verifier; no speech, browser, or absolute timestamps")


def edited(data, key):
    """In-memory perturbations of the same model input, without exporting any media."""
    from PIL import Image
    with Image.open(BytesIO(data), formats=["JPEG"]) as image:
        w, h = image.size
        if key == "mirror":
            image = image.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
        elif key == "zoom":
            x, y = round(w * .1), round(h * .1)
            image = image.crop((x, y, w-x, h-y)).resize((w, h), Image.Resampling.LANCZOS)
        elif key == "bar":
            image.paste((0, 0, 0), (0, round(h*.70), w, round(h*.88)))
        elif key != "jpeg":
            raise ValueError(key)
        buf = BytesIO()
        image.save(buf, "JPEG", quality=81)
        return buf.getvalue()


def features(frames, encoder):
    """Retain numeric features and short-lived image digests solely to drop exact repeats."""
    cache = {}
    result = []
    for frame in frames:
        key = sha256(frame).digest()
        if key not in cache:
            cache[key] = encoder.encode(frame, padded=True)
        result.append((key, cache[key]))
    return result


def detect(gallery, sequence, step=1):
    """Deduplicate with original offsets, matching server.decode_timed_frames."""
    evidence, unique = [], {}
    for i, (key, vector) in enumerate(sequence):
        unique.setdefault(key, (vector, i * step))
        embeddings, offsets = zip(*unique.values())
        match = gallery.search(embeddings, offsets)
        evidence.append([match.order[0], float(match.score), float(match.margin),
                         int(match.support), len(unique)])
        if match.verified:
            break
    return evidence


def composite(groups, start):
    if len(groups) < 6 or not 0 <= start < len(groups) or any(len(group) != SECONDS for group in groups):
        raise ValueError("Need at least six 12-frame groups")
    return [groups[(start + i//2) % len(groups)][i] for i in range(SECONDS)]


def first(case, series, allowed):
    """Recover the first accepted ID, the one-based frame number and time since frame one."""
    expected = SECONDS // 2 if case in ("drop", "speed") else SECONDS
    if not 1 <= len(series) <= expected:
        raise ValueError("Missing or excessive prefix decisions")
    previous = 0
    for i, (leader, score, margin, support, kept) in enumerate(series, 1):
        if (leader not in allowed or not isfinite(score) or abs(score) > 1.001 or not 0 <= margin <= 2.001
                or type(kept) is not int or not max(1, previous) <= kept <= previous + 1
                or type(support) is not int or not 0 <= support <= kept or (case == "still" and kept != 1)):
            raise ValueError("Invalid first-confirmation evidence")
        previous = kept
        if margin >= THRESHOLDS["margin"] and support >= THRESHOLDS["min_hits"]:
            if i != len(series):
                raise ValueError("Verifier should stop on acceptance")
            return leader, i, (i - 1) * (2 if case == "drop" else 1)
    if len(series) != expected:
        raise ValueError("Incomplete rejection")
    return None, None, None


def aggregate(rows):
    truth = [(number, wanted) for number, family, wanted in expectations() if family != "alternate"]
    allowed = {wanted for _, wanted in truth if wanted}
    if len(truth) != 59 or len(allowed) != 26 or len({n for n, _ in truth}) != 59:
        raise ValueError("Wrong video cohort")
    buckets = {case: [] for case in (*METHODS, *NEGATIVES)}
    reference = {r["file_id"]: r for r in read(BASE / "extension-replay.json")["rows"]}
    matches = 0
    for row, (number, target) in aligned(rows, truth):
        expected = set(METHODS + NEGATIVES if target else METHODS)
        if row["file_id"] != number or row["target"] != target or set(row["cases"]) != expected:
            raise ValueError("Unexpected video, target or transformation")
        for case in expected:
            accepted, frame, time = first(case, row["cases"][case], allowed)
            if case == "original":
                replay = reference[number]
                matches += (accepted, frame) == (replay["pinned"], replay["first_frame"])
            buckets[case].append((target if case in METHODS else None, accepted, frame, time))
    result = {}
    for case, items in buckets.items():
        right = [row for row in items if row[0] and row[1] == row[0]]
        known = [r for r in items if r[0]]
        outside = [r for r in items if not r[0]]
        result[case] = dict(known=len(known), correct=len(right),
                            incorrect=sum(bool(t) and t != x for x,t,_,_ in known),
                            abstained=sum(t is None for x,t,_,_ in known),
                            negative=len(outside), false=sum(bool(t) for x,t,_,_ in outside),
                            median_frame=median(r[2] for r in right) if right else None,
                            seconds_from_first=median(r[3] for r in right) if right else None)
    return dict(extension_id_and_frame_agree=matches, results=result)


def run():
    from src.local_clip import ImageEncoder
    from src.trailer_gallery import MIN_SIM, MIN_HITS, MARGIN, SLOP
    from .extension_inputs import clip_frame
    from .gallery_index import CLIP, build
    if (MIN_SIM, MIN_HITS, MARGIN, SLOP) != (.8, 3, .05, 1.25):
        raise ValueError("Experimental thresholds are frozen")
    main = read(SOURCES)
    obtain(main)
    controls, _, digests = population()
    extra = [row for row in controls if not row["gallery_id"]]
    inputs = [(r, paths(r)[0], r["target_id"] if r["covered"] else None) for r in main]
    inputs.extend((r, p, None) for r, p in aligned(extra, obtain_controls(extra, digests)))
    gallery, index = build()
    encoder = ImageEncoder(CLIP)
    records, groups, anchors = [], [], []
    for row, path, target in inputs:
        frames, _ = sample_frames(path, row["start_ms"]/1000)
        images = [b64decode(clip_frame(jpg), validate=True) for jpg in frames]
        vector = features(images, encoder)
        cases = dict(original=detect(gallery, vector), drop=detect(gallery, vector[::2], 2),
                     speed=detect(gallery, vector[::2]))
        for key in VISUAL:
            cases[key] = detect(gallery, features((edited(j, key) for j in images), encoder))
        if target:
            cases["still"] = detect(gallery, [vector[0]] * SECONDS)
            groups.append(vector)
            anchors.append(cases)
        records.append(dict(file_id=row["file_id"], target=target, cases=cases))
        print(len(records), "of", len(inputs), flush=True)
    for i, cases in enumerate(anchors):
        cases["montage"] = detect(gallery, composite(groups, i))
    return dict(config=config(), gallery_sha256=index["sha256"], rows=records, summary=aggregate(records))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    opt = parser.add_mutually_exclusive_group()
    opt.add_argument("--output", type=Path, help="Run the stress test, writing new numeric evidence")
    opt.add_argument("--check", type=Path, default=PUBLISHED, help="Audit saved observations without media or models")
    args = parser.parse_args()
    if args.output:
        if args.output.exists() or args.output.suffix != ".json":
            parser.error("Choose an unused .json file")
        data = run()
        with args.output.open("x", encoding="utf-8") as file:
            json.dump(data, file, separators=(",", ":"), allow_nan=False)
            file.write("\n")
    else:
        data = read(args.check)
        if (data["config"] != config() or data["gallery_sha256"] != read(BASE / "gallery.json")["gallery"]["sha256"]
                or data["summary"] != aggregate(data["rows"])):
            raise ValueError("Stress-test results or gallery do not match")
    print(json.dumps(data["summary"], indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
