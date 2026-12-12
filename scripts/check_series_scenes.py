"""Reproduce the *single-image* comparison on a locked subset of TVmaze.

Run scripts.series_scenes --with-test once. The test and outside splits
are separate from development. No user video, API key or network required.
"""
import argparse
from hashlib import sha256
from io import BytesIO
import json
import platform
from time import perf_counter

from scripts import series_scenes as source
from scripts.check_frame_matches import jpeg
from scripts.corpus_release import read_rows
from src.local_clip import PUBLIC_REFERENCES
from src.series_posters import SeriesPosters
from src.series_scenes import SeriesScenes

EXCLUSIONS = source.ROOT / "data/manifests/pilot-preview-exclusions.json"
EXCLUSIONS_SHA = "2ecea53b38a7647eb86e9057efa6c8544234a4300c182925608e6021391c849e"


def excluded_previews():
    """Keep the original exclusions even when the optional local preview set changes."""
    data = EXCLUSIONS.read_bytes().replace(b"\r\n", b"\n")
    if sha256(data).hexdigest() != EXCLUSIONS_SHA:
        raise ValueError("Unexpected pilot preview exclusions")
    yield from json.loads(data)["rows"]
    if PUBLIC_REFERENCES.exists() or PUBLIC_REFERENCES.is_symlink():
        yield from read_rows(PUBLIC_REFERENCES)


def verify_split(rows):
    """Include the original project's images when checking for leakage."""
    prior = list(excluded_previews())
    episodes = {row["tvmaze_id"] for row in prior if "tvmaze_id" in row}
    urls = {row["source_url"] for row in prior}
    hashes = {row["sha256"] for row in prior}
    for _, row in rows:
        if (row["tvmaze_episode_id"] in episodes or row["source_url"] in urls
                or row["sha256"] in hashes):
            raise ValueError("Overlapping catalogue examples")
        episodes.add(row["tvmaze_episode_id"])
        urls.add(row["source_url"])
        hashes.add(row["sha256"])


def views(data):
    from PIL import Image, ImageOps
    with Image.open(BytesIO(data), formats=["JPEG"]) as image:
        vertical = ImageOps.fit(image, (round(image.height * 9 / 16), image.height))
        return (("landscape", jpeg(image)), ("vertical_crop", jpeg(vertical)))


def evaluate(scenes, small, subset, *, support=False):
    import numpy as np
    counts = {kind: dict(queries=0, small_prototype=0, large_prototype=0, large_nearest_three=0,
                         correct=0, wrong=0, abstained=0, clear_correct=0, clear_wrong=0,
                         visual_correct=0, visual_wrong=0)
              for kind in ("landscape", "vertical_crop")}
    if support:
        for stat in counts.values():
            stat.update(title_support_correct=0, title_support_wrong=0,
                        title_support_without_vote_correct=0, title_support_without_vote_wrong=0)
    timings = []
    for truth, entry in subset:
        raw = source.prior.read_verified(source.folder(entry), entry)
        for kind, data in views(raw):
            stat = counts[kind]
            stat["queries"] += 1
            start = perf_counter()
            base = small.encode(data, query=True)
            if base is None:
                stat["abstained"] += 1
                continue
            large = scenes.encoder.encode(data, padded=True)
            if support:
                result, key = scenes.assess(large, base)
                if key:
                    outcome = "correct" if key == truth else "wrong"
                    stat["title_support_" + outcome] += 1
                    if not result or result["key"] != key:
                        stat["title_support_without_vote_" + outcome] += 1
            else:
                result = scenes.vote(large, base)
            timings.append((perf_counter() - start) * 1000)
            scores = scenes.scores(large, base)
            if scores is not None:
                for name, vector in zip(("large_prototype", "large_nearest_three", "small_prototype"), scores):
                    stat[name] += int(scenes.keys[int(vector.argmax())] == truth)
            if result is None:
                stat["abstained"] += 1
                continue
            outcome = "correct" if result["key"] == truth else "wrong"
            stat[outcome] += 1
            stat["clear_" + outcome] += int(result["clear"])
            stat["visual_" + outcome] += int(result["visual"])
    timing = dict(samples=len(timings))
    if timings:
        timing.update({name: round(float(np.percentile(timings, value)), 2)
                       for name, value in (("p50_ms", 50), ("p95_ms", 95))})
    return dict(views=counts, encoding_and_vote=timing)


def run(split, *, expanded=False):
    rows = source.catalogue()
    verify_split(rows)
    posters = SeriesPosters.optional()
    versions = [("", rows)]
    extra = {}
    if expanded:
        from scripts import series_expansion as supplement
        from src.series_expansion import load
        from src.series_titles import SeriesTitles
        covers, added = supplement.catalogue()
        titles, posters, scenes = load(SeriesTitles.optional(), posters)
        if (scenes is None or scenes.count != len(source.references(rows + added))
                or not all(posters.hint("series:" + p.target) for p in covers)):
            raise ValueError("Prepare original and supplemental indices before evaluation")
        versions.append(("additional_", added))
        extra = dict(supplement=supplement.MANIFEST_SHA, titles=len(titles.keys), posters=len(posters.keys))
    else:
        scenes = SeriesScenes.optional(posters)
    if scenes is None:
        raise ValueError("Prepare verified series posters, model and scene vectors first")
    small = source.art.image_model()
    report = {}
    for name in (("test", "outside") if split == "heldout" else (split,)):
        for prefix, section in versions:
            if prefix and name == "outside":
                continue
            subset = [(key, row) for key, row in section if row["split"] == name]
            if not subset or any((key in scenes.keys) == (name == "outside") for key, _ in subset):
                raise ValueError("Invalid catalogue split")
            scores = evaluate(scenes, small, subset, support=expanded)
            report[prefix + name] = dict(shows=len({key for key, _ in subset}), **scores)
    return dict(source="https://www.tvmaze.com/api", scope="series", architecture=platform.machine(),
                gallery=len(scenes.keys), references=scenes.count, manifest=source.MANIFEST_SHA,
                **extra, results=report)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--split", choices=("dev", "test", "outside", "heldout"), default="heldout")
    cli.add_argument("--expanded", action="store_true", help="Require the complete optional supplement")
    print(json.dumps(run(**vars(cli.parse_args())), indent=2))
