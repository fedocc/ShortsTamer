"""Package a local HTTP replay separately from research rankings and live YouTube results."""
import argparse
from collections import Counter
import json
from math import ceil, isfinite
from pathlib import Path
from statistics import median

from .aligned import aligned
from .corpus_release import file_digest, read_rows
from .gallery_controls import population
from .save_defense import read
from .trailer_media import SOURCES

FILES = [Path(p) for p in ("scripts/extension_replay.cjs", "scripts/extension_inputs.py",
                           "extension-yandex/manifest.json", "extension-yandex/content.js",
                           "extension-yandex/background.js", "tests/shorts-tab.cjs")]


def expectations():
    for row in read(SOURCES):
        yield (row["file_id"], "same" if row["covered"] else "original_outside",
               row["target_id"] if row["covered"] else None)
    for row in population()[0]:
        yield row["file_id"], "alternate" if row["gallery_id"] else "new_outside", row["gallery_id"]


def summarize(rows):
    if len(rows) != 62:
        raise ValueError("Run all 62 videos")
    allowed = {r["target_id"] for r in read(SOURCES) if r["covered"]}
    for record, (movie, family, wanted) in aligned(rows, expectations()):
        if (record["file_id"], record["family"], record["expected"]) != (movie, family, wanted):
            raise ValueError("Different clip sequence")
        durations, winner, frame = record["search_ms"], record["pinned"], record["first_frame"]
        if (len(durations) != (frame or 12) or any(t <= 0 or not isfinite(t) for t in durations)
                or record["image"] is not bool(winner) or (winner is None) != (frame is None)
                or (winner is not None and (winner not in allowed or type(frame) is not int or not 3 <= frame <= 12))):
            raise ValueError("Inconsistent decision, picture or request count")
    result = {}
    for family in ("same", "original_outside", "new_outside", "alternate"):
        items = [r for r in rows if r["family"] == family]
        frames = [r["first_frame"] for r in items if r["pinned"]]
        ms = sorted(t for r in items for t in r["search_ms"])
        result[family] = dict(n=len(items), accepted=len(frames),
                              correct=sum(bool(r["pinned"]) and r["pinned"] == r["expected"] for r in items),
                              false=sum(bool(r["pinned"]) and r["pinned"] != r["expected"] for r in items),
                              photos=sum(r["image"] for r in items), search_calls=len(ms), p50_call_ms=median(ms),
                              p95_call_ms=ms[ceil(.95*len(ms))-1],
                              median_first_frame=median(frames) if frames else None,
                              first_frame_counts=dict(sorted(Counter(str(f) for f in frames).items())))
    return result


def pack(source, destination):
    rows = list(read_rows(source))
    stats = summarize(rows)
    doc = dict(scope="Simulated vertical tab and clock, local JPEGs, real content script, worker and localhost HTTP. "
                     "Every response completes before the next simulated second. No interaction with YouTube.",
               sha256={str(p.as_posix()): file_digest(p) for p in FILES}, results=stats, rows=rows)
    with destination.open("x", encoding="utf-8") as file:
        file.write(json.dumps(doc, indent=2)+"\n")
    return stats


def verify(doc):
    if doc["sha256"] != {str(p.as_posix()): file_digest(p) for p in FILES}:
        raise ValueError("Changed extension or replay")
    if doc["results"] != summarize(doc["rows"]):
        raise ValueError("Inconsistent early confirmations")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    opt = parser.parse_args()
    print(json.dumps(pack(opt.input, opt.output), indent=2))
