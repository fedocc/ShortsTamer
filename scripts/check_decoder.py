"""Verify that repeated reads of the 22 VP8 files yield byte-identical inference inputs."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import re
from unittest.mock import patch

from . import trailer_media
from .aligned import aligned
from .gallery_controls import population, obtain_controls
from .save_defense import read

PUBLISHED = Path("experiments/decode-vp8.json")
REPEATS = 3


def summarize(rows):
    expected = {r["file_id"]: r for r in read(trailer_media.SOURCES) + population()[0]
                if r["url"].endswith(".webm")}
    ids = {r["file_id"] for r in rows}
    if not ids.issubset(expected) or len(ids) != len(rows) or len(rows) != 22:
        raise ValueError("Unexpected VP8 population")
    totals = {"comparisons": 0, "unequal": 0, "affected": 0}
    for r in rows:
        n, diff = r["frames"], r["differences"]
        meta = expected[r["file_id"]]
        if (type(n) is not int or n < 12 or len(diff) != REPEATS or
                not re.fullmatch(r"[a-f0-9]{16}", r["first_sha256_prefix"]) or
                (abs((n - 12) + .25 - meta["duration_ms"]/1000) > 1.5 if meta.get("covered") else n != 12) or
                any(type(v) is not int or not 0 <= v <= n for v in diff)):
            raise ValueError("Invalid decode observations")
        totals["comparisons"] += REPEATS*n
        totals["unequal"] += sum(diff)
        totals["affected"] += int(any(diff))
    if totals["comparisons"] != 2544:
        raise ValueError("Different clip or gallery length")
    return totals


def measure(*, automatic=False):
    from .gallery_index import reference_frames
    original = trailer_media.open_file

    def opener(path, start, seek):
        container = original(path, start, seek)
        if automatic:
            # Restore the previous default for this diagnostic process only.
            for stream in container.streams.video:
                if stream.codec_context.name == "vp8":
                    stream.codec_context.thread_count = 0
        return container

    def fingerprint(path, row):
        frames = trailer_media.sample_frames(path, row["start_ms"]/1000)[0]
        ids = [sha256(f).hexdigest() for f in frames]
        if row.get("covered"):
            ids.extend(sha256(jpeg).hexdigest() for _, jpeg in reference_frames(row))
        return ids

    main = read(trailer_media.SOURCES)
    trailer_media.obtain(main)
    extra, _, hashes = population()
    paths = [trailer_media.paths(row)[0] for row in main] + obtain_controls(extra, hashes)
    result = []
    with patch.object(trailer_media, "open_file", opener):
        for row, path in aligned(main + extra, paths):
            with opener(path, 0, False) as container:
                if container.streams.video[0].codec_context.name != "vp8":
                    continue
            reference = fingerprint(path, row)
            changed = []
            for _ in range(REPEATS):
                trial = fingerprint(path, row)
                changed.append(sum(a != b for a, b in aligned(reference, trial)))
            result.append(dict(file_id=row["file_id"], frames=len(reference), differences=changed,
                               first_sha256_prefix=sha256("".join(reference).encode()).hexdigest()[:16]))
            print(row["file_id"], len(reference), changed, flush=True)
    return dict(rows=result, summary=summarize(result))


def audit(data):
    for mode in ("one", "auto"):
        if summarize(data[mode]["rows"]) != data[mode]["summary"]:
            raise ValueError("Inconsistent VP8 metrics")
    actual, previous = (data[key]["rows"] for key in ("one", "auto"))
    if [(r["file_id"], r["frames"]) for r in actual] != [(r["file_id"], r["frames"]) for r in previous]:
        raise ValueError("Different videos or window sizes")
    if data["one"]["summary"]["unequal"]:
        raise ValueError("Different VP8 frames with the pinned decoder")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--output", type=Path, help="Run the full diagnostic and write a new JSON file")
    group.add_argument("--check", type=Path, default=PUBLISHED, help="Audit saved observations without media or models")
    args = parser.parse_args()
    if args.output:
        if args.output.exists() or args.output.suffix != ".json":
            parser.error("Choose an unused .json file")
        data = {"one": measure(), "auto": measure(automatic=True)}
        with args.output.open("x", encoding="utf-8") as out:
            json.dump(data, out, indent=2)
            out.write("\n")
    else:
        data = read(args.check)
    audit(data)
    for mode in ("one", "auto"):
        print(mode, data[mode]["summary"])


if __name__ == "__main__":
    main()
