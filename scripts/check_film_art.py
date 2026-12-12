"""Reproduce the cross-view benchmark using local movie artwork only.

Query with a backdrop. Search posters and names, excluding the entire
backdrop matrix from scoring. The test measures one vote, not a video.
"""
import argparse
from hashlib import sha256
from io import BytesIO
import json
import platform
from time import perf_counter
from types import SimpleNamespace

from scripts import film_art as source
from scripts.check_frame_matches import jpeg
from scripts.corpus_release import read_rows
from src.film_art import FilmArt, PAIR_LEVELS, PAIR_WEIGHTS
from src.frame_titles import _key
from src.local_clip import PUBLIC_REFERENCES
from src.series_scenes import direction


def outside_test(target):
    return int(sha256(("film-split-11/" + target).encode()).hexdigest(), 16) % 3 == 0


def subsets(model, rows, split):
    """Keep control films outside both poster sources, including Wiki aliases."""
    known = {_key(label) for label in model.originals.values()}
    aliases = source.selection()
    outside = [p for p in rows if p.split == "outside"
               and outside_test(p.target) == (split == "test")
               and _key(aliases[p.target][0]) not in known]
    included = [p for p in rows if p.split == split and p.kind == "background"]
    posters = {p.digest for p in rows if p.kind == "poster"} | set(model.wiki.values())
    if split == "test" and PUBLIC_REFERENCES.is_file():
        posters.update(r["sha256"] for r in read_rows(PUBLIC_REFERENCES))
    if (not included or not outside or any(p.digest in posters for p in included + outside)
            or any(p.target not in model.cover_ids for p in included)
            or any(p.target in model.cover_ids for p in outside)):
        raise ValueError("Missing or overlapping catalogue examples")
    return {split: included, "outside": outside}


def views(raw):
    from PIL import Image, ImageOps
    with Image.open(BytesIO(raw), formats=["JPEG", "WEBP"]) as im:
        image = ImageOps.exif_transpose(im).convert("RGB")
        vertical = ImageOps.fit(image, (round(image.height * 9 / 16), image.height))
        return (("landscape", jpeg(image)), ("vertical_crop", jpeg(vertical)))


def pair_counts():
    return {name: dict(correct=0, wrong=0, abstained=0)
            for name in ("any", "strong", "clear", "original_else_clear")}


def record_pair(counts, target, original, candidate):
    """Single-frame diagnostics. Preserve the baseline on disagreement."""
    strong = candidate if candidate and candidate["strong"] else None
    clear = strong if strong and strong["clear"] else None
    for label, item in (("any", candidate), ("strong", strong), ("clear", clear),
                        ("original_else_clear", original or clear)):
        outcome = "abstained" if not item else "correct" if item["key"] == "movie:" + target else "wrong"
        counts[label][outcome] += 1


def evaluate(model, small, large, subset, *, pair=False):
    import numpy as np
    client = source.Client(source.FOLDER)
    stats = {kind: dict(queries=0, poster_large=0, poster_small=0, name_large=0,
                        correct=0, wrong=0, abstained=0, clear_correct=0, clear_wrong=0)
             for kind in ("landscape", "vertical_crop")}
    timings = []
    if pair:
        for stat in stats.values():
            stat["pair"] = pair_counts()
    for row in subset:
        for kind, raw in views(source.obtain(client, row, True)):
            stat = stats[kind]
            stat["queries"] += 1
            start = perf_counter()
            base = small.encode(raw, query=True)
            if base is None:
                stat["abstained"] += 1
                if pair:
                    record_pair(stat["pair"], row.target, None, None)
                continue
            big = large.encode(raw, padded=True)
            if pair:
                result, candidate = model.compare(big, base, posters_only=True)
            else:
                result = model.vote(big, base, posters_only=True)
            timings.append(1000 * (perf_counter() - start))
            if pair:
                record_pair(stat["pair"], row.target, result, candidate)
            with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
                for label, x, (mean, mat) in zip(("poster_large", "poster_small"), (big, base), model.blocks[0]):
                    q = direction(x, mean)
                    if q is not None:
                        stat[label] += int(model.cover_ids[int((mat @ q).argmax())] == row.target)
                stat["name_large"] += int(model.title_ids[int((model.titles[:, :768] @ big).argmax())] == row.target)
            if not result:
                stat["abstained"] += 1
                continue
            outcome = "correct" if result["key"] == "movie:" + row.target else "wrong"
            stat[outcome] += 1
            stat["clear_" + outcome] += int(result["clear"])
    timing = dict(samples=len(timings))
    if timings:
        timing.update({name: round(float(np.percentile(timings, value)), 2)
                       for name, value in (("p50_ms", 50), ("p95_ms", 95))})
    return dict(views=stats, encoding_and_vote=timing)


def load_model(wiki):
    extra = source.local_wiki() if wiki else []
    art = SimpleNamespace(titles={r.target: r.title for r in extra},
                          posters={r.target: (None, r.digest) for r in extra})
    model = FilmArt.optional(art)
    if not model or len(model.wiki) != len(extra):
        raise ValueError("Prepare the film-art index with matching --wiki and --with-outside")
    return model


def run(split, wiki, *, pair=False):
    model = load_model(wiki)
    groups = subsets(model, source.catalogue(), split)
    small, large = source.image_model(), source.visual_encoder()
    results = {name: evaluate(model, small, large, rows, pair=pair) for name, rows in groups.items()}
    report = dict(source="Cinemeta / MetaHub", scope="backdrop to poster and name only",
                architecture=platform.machine(), manifest=source.MANIFEST_SHA,
                index=source.checked_file(source.FOLDER / "v1.sha256", 64).decode("ascii"),
                posters=len(model.cover_ids), wiki=len(model.wiki), titles=len(model.title_ids),
                backdrops_in_search=0, results=results)
    if pair:
        report["pair_settings"] = dict(weights=PAIR_WEIGHTS, levels=PAIR_LEVELS,
                                       eligible=len(model.dated), unit="one frame, no temporal rules")
    return report


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--split", choices=("dev", "test"), default="test")
    cli.add_argument("--wiki", action="store_true", help="Use an index built with --wiki")
    cli.add_argument("--pair", action="store_true", help="Also measure the joint poster / title ranking")
    print(json.dumps(run(**vars(cli.parse_args())), indent=2))
