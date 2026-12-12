"""Paired, offline single-frame evaluation of letterboxed portrait video.

Use the existing public gallery manifests and fixed splits. Never train or
tune using --split test. No query image is written to disk.
"""
import argparse
from hashlib import sha256
from io import BytesIO
import json
import platform
from time import perf_counter

from scripts import film_art, series_expansion, series_scenes
from scripts.check_film_art import load_model, subsets
from scripts.check_frame_matches import jpeg
from scripts.check_series_scenes import verify_split
from src.series_expansion import load
from src.series_posters import SeriesPosters
from src.series_titles import SeriesTitles
from src.video_view import picture_band


def portrait_views(raw, digest):
    """Make one centred edit and one full-height control from the same source."""
    from PIL import Image, ImageDraw, ImageFilter, ImageOps

    seed = sha256(("layout-v1/" + digest).encode("ascii")).digest()
    with Image.open(BytesIO(raw), formats=["JPEG", "WEBP"]) as image:
        image = ImageOps.exif_transpose(image).convert("RGB")
        full = ImageOps.fit(image, (288, 512), method=Image.Resampling.BICUBIC)
        blur = bool(seed[0] % 2)
        edit = full.filter(ImageFilter.GaussianBlur(12)) if blur else Image.new("RGB", full.size)
        picture = ImageOps.fit(image, (288, 162), method=Image.Resampling.BICUBIC)
        start = 175 + (seed[1] % 33 - 16)
        edit.paste(picture, (0, start))
        # No title or class cue anywhere on the edit.
        draw = ImageDraw.Draw(edit)
        for y, line in ((73, "Part 1"), (382, "What happened next?")):
            draw.text((144, y), line, font_size=16, fill="white", stroke_width=2,
                      stroke_fill="black", anchor="mm")
    return ("blur" if blur else "black"), (start, start + picture.height), jpeg(edit), jpeg(full)


def datasets(split):
    movies = load_model(wiki=True)
    groups = subsets(movies, film_art.catalogue(), split)
    rows = series_scenes.catalogue()
    covers, added = series_expansion.catalogue()
    rows.extend(added)
    verify_split(rows)
    _, posters, shows = load(SeriesTitles.optional(), SeriesPosters.optional())
    if (not shows or shows.count != len(series_scenes.references(rows)) or
            not all(posters.hint("series:" + p.target) for p in covers)):
        raise ValueError("Prepare both series galleries, including evaluation images")
    client = film_art.Client(film_art.FOLDER)

    def frames():
        for name, items in groups.items():
            for row in items:
                yield ("movie" if name == split else "movie_outside", "movie:" + row.target,
                       row.digest, film_art.obtain(client, row, True))
        for key, row in rows:
            if row["split"] != split and not (split == "test" and row["split"] == "outside"):
                continue
            member = row["split"] == split
            if member != (key in shows.keys):
                raise ValueError("Unexpected show membership")
            yield ("show" if member else "show_outside", key, row["sha256"],
                   series_scenes.prior.read_verified(series_scenes.folder(row), row))

    return movies, shows, frames()


def vote(group, movies, shows, big, small):
    if group.startswith("movie"):
        # Never use the backdrop being queried or any other backdrop here.
        original, pair = movies.compare(big, small, posters_only=True)
        return original or (pair if pair and pair["clear"] else None)
    return shows.vote(big, small)


def counters():
    return dict(correct=0, wrong=0, abstained=0)


def result(item, truth):
    return "abstained" if not item else "correct" if item["key"] == truth else "wrong"


def detected(raw):
    from PIL import Image
    with Image.open(BytesIO(raw), formats=["JPEG"]) as image:
        return picture_band(image)


def run(split, geometry=False):
    import numpy as np
    movies, shows, frames = datasets(split)
    small = None if geometry else film_art.image_model()
    report, times = {}, []
    for group, truth, digest, raw in frames:
        style, ideal, edit, full = portrait_views(raw, digest)
        row = report.setdefault(group, dict(n=0, native_cropped=0, black=0, blur=0, found=0,
                                             precise=0, before=counters(), after=counters(),
                                             rescued=0, lost=0, introduced_error=0, removed_error=0))
        row["n"] += 1
        row[style] += 1
        row["native_cropped"] += int(detected(full) is not None)
        start = perf_counter()
        band = detected(edit)
        times.append(1000 * (perf_counter() - start))
        if band:
            row["found"] += 1
            row["precise"] += int(max(abs(a - b) for a, b in zip(band, ideal)) <= 3)
        if geometry:
            continue
        base = small.encode(edit, query=True)
        outcomes = []
        for name, active in (("before", False), ("after", True)):
            item = None
            if base is not None:
                large = shows.encoder.encode_video(edit)[0] if active else shows.encoder.encode(edit, padded=True)
                item = vote(group, movies, shows, large, base)
            outcomes.append(result(item, truth))
            row[name][outcomes[-1]] += 1
        a, b = outcomes
        row["rescued"] += int(a != "correct" and b == "correct")
        row["lost"] += int(a == "correct" and b != "correct")
        row["introduced_error"] += int(a != "wrong" and b == "wrong")
        row["removed_error"] += int(a == "wrong" and b != "wrong")
    return dict(scope="single edited frame, no temporal rules, no movie backdrops in search",
                geometry_only=geometry, split=split, platform=platform.machine(),
                manifests=[film_art.MANIFEST_SHA, series_scenes.MANIFEST_SHA, series_expansion.MANIFEST_SHA],
                posters=len(movies.cover_ids), series=len(shows.keys),
                detection_ms_p50_p95=[round(float(t), 3) for t in np.percentile(times, [50, 95])],
                groups=report)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--split", choices=("dev", "test"), default="dev")
    cli.add_argument("--geometry", action="store_true", help="Only check the positions of the boundaries")
    print(json.dumps(run(**vars(cli.parse_args())), indent=2))
