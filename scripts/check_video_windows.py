"""Replay held-out catalogue images through the local server and real content script.

Run from the root with a running pilot, the complete offline series test set,
and Node.js. This is a sequence of unrelated images of a show, not a Short.
Only split=outside has more than three unique test images per show. The
title/poster catalogue can know a show even when the scenes gallery cannot.
"""
import argparse
from base64 import b64encode
from collections import defaultdict
from io import BytesIO
import json
import subprocess

from scripts import series_expansion, series_scenes
from scripts.check_frame_matches import request, SNAPSHOT
from scripts.check_series_scenes import verify_split
from scripts.check_video_view import portrait_views


def groups(rows):
    verify_split(rows)
    sequences = defaultdict(list)
    indexed = {key for key, row in rows if row["split"] == "ref"}
    for key, row in rows:
        if row["split"] == "outside":
            if key in indexed:
                raise ValueError("A control show has indexed scenes")
            sequences[key].append(row)
    for key, images in sorted(sequences.items()):
        if not 1 <= len(images) <= 6 or len({row["sha256"] for row in images}) != len(images):
            raise ValueError("Unexpected test group")
        yield key.removeprefix("series:"), sorted(images, key=lambda row: row["sha256"])


def replay_input(raw, port):
    from PIL import Image
    with Image.open(BytesIO(raw), formats=["JPEG"]) as image:
        if image.size != (288, 512):
            raise ValueError("Expected fixed portrait view")
        pixels = image.convert("RGBA").tobytes()
    payload = dict(source="video", text="", localConsent=True,
                   localFrames=[b64encode(raw).decode("ascii")])
    reply = request(port, "/search", payload)
    if reply.get("local_visual", {}).get("frames") != 1:
        raise ValueError("Expected local video result")
    return dict(rgba=b64encode(pixels).decode("ascii"), hits=reply["hits"])


def outcomes(target, reply):
    auto, early = reply["automatic"], reply["early"]
    if (auto and auto["guess"]) or (auto and not early):
        raise ValueError("Inconsistent choice")
    result = {}
    for kind, card in (("automatic", auto), ("first_available", early)):
        if card is None:
            result[kind] = "abstained"
        elif card["id"] == target:
            result[kind] = "correct"
        else:
            result[kind] = "wrong_or_unlinked"
    return result


def run(port, node):
    health = request(port, "/health")
    if (health.get("release_id") != SNAPSHOT["release_id"] or not health.get("local_clip")
            or health.get("series_scene_shows") != 295 or not health.get("instance")):
        raise ValueError("Expected the local pilot and both series galleries")
    rows = series_scenes.catalogue() + series_expansion.catalogue()[1]
    count = n = 0
    views = {}
    for label in ("native_vertical", "letterboxed"):
        counts = {k: dict(correct=0, wrong_or_unlinked=0, abstained=0)
                  for k in ("automatic", "first_available")}
        count = n = 0
        with subprocess.Popen([node, "scripts/replay_window.cjs"], text=True, encoding="utf-8",
                              stdin=subprocess.PIPE, stdout=subprocess.PIPE) as runner:
            try:
                for key, sequence in groups(rows):
                    count += 1
                    frames = []
                    for row in sequence:
                        raw = series_scenes.prior.read_verified(series_scenes.folder(row), row)
                        _, _, edited, full = portrait_views(raw, row["sha256"])
                        frames.append(replay_input(edited if label == "letterboxed" else full, port))
                    n += len(frames)
                    runner.stdin.write(json.dumps(frames, separators=(",", ":")) + "\n")
                    runner.stdin.flush()
                    result = json.loads(runner.stdout.readline())
                    for name, outcome in outcomes(key, result).items():
                        counts[name][outcome] += 1
            finally:
                runner.stdin.close()
            if runner.wait(timeout=10):
                raise ValueError("Replay failed")
        views[label] = counts
    if not n or request(port, "/health").get("instance") != health["instance"]:
        raise ValueError("Missing groups or backend changed")
    return dict(scope="outside the scene gallery only, one sequence per show, first button vs no clicks",
                server_version=health["server_version"], shows=count, frames_per_view=n, views=views)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--port", type=int, default=7340)
    cli.add_argument("--node", default="node")
    print(json.dumps(run(**vars(cli.parse_args())), indent=2))
