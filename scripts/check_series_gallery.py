"""Compare single-frame series recognition on the fixed TVmaze test split.

Run after scripts.series_gallery --with-test. No network or user video.
All clips from the same programme share a label. This does not evaluate
episode identification or the extension's multi-frame voting policy.
"""
import json
import sqlite3
from contextlib import closing
from io import BytesIO

from scripts.check_frame_matches import jpeg
from scripts.corpus_release import read_rows
from scripts.series_gallery import HOLDOUT, ROOT, records, read_verified
from src.cache import open_search
from src.local_clip import LocalClip, PUBLIC_REFERENCES
from src.search import KINDS


def evaluate(clip, items):
    import numpy as np
    from PIL import Image, ImageOps
    known = [(i, "series:" + row["series_imdb_id"])
             for i, g in enumerate(clip.ref_groups)
             if (row := clip.search.hit(clip.first[g], 0)).get("series_imdb_id")]
    indices, labels = zip(*known)
    if set(labels) != set(clip.gallery.keys):
        raise ValueError("Gallery and original previews must cover the same programmes")
    stats = {kind: dict(queries=0, baseline_correct=0, nearest_three_correct=0, prototype_correct=0,
                        correct=0, wrong=0, abstained=0) for kind in ("landscape", "vertical_crop")}
    if clip.series_titles is not None:
        for row in stats.values():
            row["series_check"] = dict(correct=0, wrong=0, abstained=0, clear_correct=0, clear_wrong=0)
    for truth, entry in items:
        raw = read_verified(HOLDOUT, entry)
        with Image.open(BytesIO(raw), formats=["JPEG"]) as image:
            vertical = ImageOps.fit(image, (round(image.height * 9 / 16), image.height))
            for name, view in [("landscape", image), ("vertical_crop", vertical)]:
                row = stats[name]
                row["queries"] += 1
                v = clip.encode(jpeg(view), query=True)
                if v is None:
                    row["abstained"] += 1
                    if "series_check" in row:
                        row["series_check"]["abstained"] += 1
                    continue
                if "series_check" in row:
                    check = clip.series_titles.vote(v)
                    if check:
                        status = "correct" if check["key"] == truth else "wrong"
                        row["series_check"][status] += 1
                        row["series_check"]["clear_" + status] += int(check["clear"])
                    else:
                        row["series_check"]["abstained"] += 1
                with np.errstate(all="ignore"):
                    baseline = labels[int(np.argmax(clip.refs[list(indices)] @ v))]
                row["baseline_correct"] += int(baseline == truth)
                scores = clip.gallery.scores(v)
                if scores is not None:
                    row["nearest_three_correct"] += int(clip.gallery.keys[int(scores[0].argmax())] == truth)
                    row["prototype_correct"] += int(clip.gallery.keys[int(scores[1].argmax())] == truth)
                chosen = clip.gallery.vote(v)
                outcome = "abstained" if chosen is None else "correct" if chosen == truth else "wrong"
                row[outcome] += 1
    return {"source": "https://www.tvmaze.com/api", "scope": "series",
            "base_images": len(known), "gallery_images": clip.gallery.count, "views": stats}


def run():
    test = list(records("test"))
    train = list(records("gallery"))
    base = list(read_rows(PUBLIC_REFERENCES))
    for field in ("sha256", "source_url"):
        unique = {item[field] for item in base}
        for _, entry in train + test:
            if entry[field] in unique:
                raise ValueError(f"Duplicate catalogue sample by {field}")
            unique.add(entry[field])
    ids = {r["tvmaze_id"] for r in base if "tvmaze_id" in r}
    if any(entry["tvmaze_episode_id"] in ids for _, entry in train + test):
        raise ValueError("Episode also present in original catalogue")
    cache = ROOT / "artifacts/index-cache"
    with closing(sqlite3.connect(":memory:")) as db:
        search = open_search(ROOT / "artifacts/plot-pilot", db, KINDS, cache)
        clip = LocalClip(search, ROOT / "models/clip", cache, PUBLIC_REFERENCES)
        if clip.gallery is None or clip.gallery.count != len(train):
            raise ValueError("Prepare verified series images first")
        return evaluate(clip, test)


if __name__ == "__main__":
    print(json.dumps(run(), indent=2))
