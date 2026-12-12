"""Probe the running local CLIP pilot from the project root. Prints one JSON report.

python -m scripts.check_frame_matches --references 6 --posters 6 --seed 20260605
No downloads, text hints, ASR, remote vision, saved frames or independent Shorts.
"""
import argparse
from base64 import b64encode
from hashlib import sha256
from http.client import HTTPConnection, HTTPException
from io import BytesIO
import json
import platform

from scripts.build_pilot import SNAPSHOT, verify_release
from scripts.catalog_art import OUTPUT, PILOT, previous
from scripts.corpus_release import load_manifest, read_rows
from scripts.visual_sources import IMDB
from src.local_clip import PUBLIC_REFERENCES, reference_bytes


def request(port, route, payload=None):
    # A direct loopback connection cannot follow redirects or use a system proxy.
    connection = HTTPConnection("127.0.0.1", port, timeout=15)
    try:
        if payload is None:
            connection.request("GET", route)
        else:
            connection.request("POST", route, json.dumps(payload),
                               {"Content-Type": "application/json", "X-ShortsTamer": "1"})
        response = connection.getresponse()
        if response.status != 200:
            raise ValueError(f"Local {route} returned HTTP {response.status}")
        if route.startswith("/preview/"):
            return response.read(12_000_001)
        return json.loads(response.read(128 * 1024))
    finally:
        connection.close()


def sample(rows, count, seed):
    # Stable across manifest reorderings and Python versions.
    return sorted(rows, key=lambda key: sha256(f"{seed}:{key}".encode()).digest())[:count]


def jpeg(image):
    """Approximate the extension's 512 px, quality 0.81 single-frame capture."""
    from PIL import Image, ImageOps

    if image.width * image.height > 16_000_000:
        raise ValueError("Oversized source image")
    frame = ImageOps.exif_transpose(image).convert("RGB")
    frame.thumbnail((512, 512), Image.Resampling.LANCZOS)
    frame.info.clear()
    buf = BytesIO()
    frame.save(buf, "JPEG", quality=81)
    if buf.tell() > 180 * 1024:
        raise ValueError("JPEG exceeds the extension's capture limit")
    return buf.getvalue()


def artwork(rows, count, args, *, reference):
    from PIL import Image

    for target in sample(rows, count, args.seed):
        row = rows[target]
        if reference:
            # /preview serves only the public illustrations indexed by this server.
            if not IMDB.fullmatch(target):
                raise ValueError("Invalid reference ID")
            raw = request(args.port, f"/preview/{target}.jpg")
            if sha256(raw).hexdigest() != row["sha256"]:
                raise ValueError(f"Server image differs from the reference JPEG for {target}")
        else:
            # previous() has checked origin, title, relative path, JPEG and digest.
            raw = reference_bytes(OUTPUT / row["path"], row["sha256"])
        with Image.open(BytesIO(raw), formats=["JPEG"]) as image:
            yield target, jpeg(image)


def probes():
    from PIL import Image

    flat = [(name, jpeg(Image.new("RGB", (288, 512), (v, v, v))))
            for name, v in (("black", 0), ("gray", 128), ("white", 255))]
    bars = Image.new("RGB", (288, 512))
    board = Image.new("RGB", bars.size, "white")
    for i, color in enumerate(("white", "yellow", "cyan", "green", "magenta", "red", "blue", "black")):
        bars.paste(color, (36 * i, 0, 36 * (i + 1), 512))
    for y in range(16):
        for x in range(y % 2, 9, 2):
            board.paste("black", (32 * x, 32 * y, 32 * (x + 1), 32 * (y + 1)))
    return {"low_information": flat, "synthetic_nonfilm": [("color_bars", jpeg(bars)), ("checker", jpeg(board))]}


def summarize(cases, catalog, search, limit, *, negative=False):
    """Score only the first candidate. A same-series miss stays an exact miss."""
    digest = sha256()
    rows = []
    n = candidates = matches = references = duplicates = copies = exact = episodes = series = 0
    for key, frame in cases:
        digest.update(key.encode() + b"\0" + sha256(frame).digest())
        response = search({"localFrames": [b64encode(frame).decode("ascii")], "localConsent": True})
        if response.get("local_visual", {}).get("frames") != 1:
            raise ValueError("Expected local single-frame results")
        n += 1
        top = response["hits"][0] if response["hits"] else None
        actual = top["target_id"] if top else None
        expected = {} if negative else catalog[key]
        parent = expected.get("series_imdb_id")
        correct = bool(top and not negative and actual == key and top["target_scope"] == expected["target_scope"])
        same_series = bool(parent and top and catalog[actual].get("series_imdb_id") == parent)
        candidates += int(bool(top))
        matches += int(response.get("match") is not None)
        references += int(bool(top and top.get("reference")))
        duplicates += int(bool(top and top.get("near_duplicate")))
        copies += int(bool(top and top.get("poster_copy")))
        exact += int(correct)
        episodes += int(bool(parent))
        series += int(same_series)
        if limit and (bool(top) if negative else not correct):
            row = {"query": key, "expected": expected.get("title", "")[:80] or None, "top1": actual}
            if top:
                work = catalog[actual]
                row.update(title=(work.get("series_title") or work["title"])[:80],
                           reference=bool(top.get("reference")), near_duplicate=bool(top.get("near_duplicate")))
            if parent:
                row["same_series"] = same_series
            rows.append(row)
            # Keep wrong near-duplicates and reference hits visible even in a short report.
            rows.sort(key=lambda r: (r.get("near_duplicate", False), r.get("reference", False)), reverse=True)
            del rows[limit:]
    result = dict(queries=n, sample_sha256=digest.hexdigest(), with_candidates=candidates, top1_poster_copy=copies,
                  explicit_matches=matches, top1_reference=references, top1_near_duplicate=duplicates)
    if negative:
        result.update(empty_results=n - candidates, unexpected_candidates=rows)
    else:
        result.update(correct_top1=exact, hit_at_1=round(exact / n, 4) if n else None,
                      episodes=episodes, correct_series_top1=series,
                      series_hit_at_1=round(series / episodes, 4) if episodes else None,
                      misses=n - exact, examples_of_misses=rows)
    return result


def run(args):
    health = request(args.port, "/health")
    manifest = load_manifest(PILOT)
    if (not health.get("local_clip") or health.get("release_id") != SNAPSHOT["release_id"]
            or manifest["release_id"] != health["release_id"]):
        raise ValueError("Expected the published local CLIP pilot on 127.0.0.1")
    verify_release(PILOT, manifest)
    catalog = {r["target_id"]: r for r in read_rows(PILOT / "plots.jsonl.gz")}
    refs = {r["target_id"]: r for r in read_rows(PUBLIC_REFERENCES)}
    if len(refs) != health["reference_count"] or not refs.keys() <= catalog.keys():
        raise ValueError("Reference manifest does not match the running pilot")
    movies = {k: v["title"] for k, v in catalog.items() if k.startswith("ruwiki-train:")}
    posters = previous(OUTPUT, movies) if args.posters else {}
    seen = {row["sha256"] for row in refs.values()}
    posters = {k: v for k, v in posters.items() if v["sha256"] not in seen}
    groups = {"same_image_smoke": artwork(refs, args.references, args, reference=True),
              "poster_copy_smoke": artwork(posters, args.posters, args, reference=False)}
    controls = {} if args.skip_probes else probes()

    def search(payload):
        return request(args.port, "/search", payload)

    results = {group: summarize(cases, catalog, search, args.max_failures, negative=group in controls)
               for group, cases in (groups | controls).items()}
    if request(args.port, "/health").get("instance") != health.get("instance"):
        raise ValueError("Server changed during the run")
    return dict(release_id=health["release_id"], seed=args.seed, references_available=len(refs),
                model="local_clip", machine=platform.machine(), max_edge_px=512, jpeg_quality=81,
                poster_copy_count=health.get("poster_copy_count", 0),
                posters_available=len(posters) if args.posters else None, unseen_scene_count=0,
                scope="Re-encoded known CLIP images, known poster copies and synthetic controls. "
                      "Candidates are suggestions. No independent scene or Shorts accuracy estimate.",
                groups=results)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=7340)
    parser.add_argument("--seed", type=int, default=20260605)
    parser.add_argument("--references", type=int, default=6, help="Maximum indexed JPEGs to replay")
    parser.add_argument("--posters", type=int, default=6, help="Maximum local Wikipedia posters to probe")
    parser.add_argument("--skip-probes", action="store_true", help="Omit the five synthetic controls")
    parser.add_argument("--max-failures", type=int, default=3, help="Examples per group (0 to 10)")
    args = parser.parse_args()
    if (not 1 <= args.port <= 65535 or not 0 <= args.max_failures <= 10
            or min(args.references, args.posters) < 0 or (args.skip_probes and not (args.references or args.posters))):
        parser.error("Invalid port, sample size or failure limit")
    try:
        print(json.dumps(run(args), ensure_ascii=False))
    except (OSError, HTTPException, ValueError, KeyError) as error:
        parser.exit(1, json.dumps({"error": str(error)[:200]}) + "\n")


if __name__ == "__main__":
    main()
