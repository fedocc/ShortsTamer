"""Replay the three examples and held-out rankings for either article model through local HTTP."""
import argparse
from base64 import b64encode
from http.client import HTTPConnection
from io import BytesIO
import json
from math import isfinite
from pathlib import Path
from statistics import median
from time import perf_counter_ns

from .corpus_release import read_rows
from .save_defense import read

BASE = Path("experiments/defense")


def check(ok, message):
    if not ok:
        raise ValueError(message)


def check_fusion(reply):
    """Recompute the displayed scores and relate channel positions to their own top three."""
    if reply.get("ranking") != "half_bge":
        return
    prev = float("inf")
    for candidate in reply["hits"]:
        evidence = candidate.get("fusion", {})
        check(evidence.get("movies") == 42207 and evidence.get("parts") == reply["parts"],
              "Missing V3 evidence or unexpected catalog")
        for key, name in (("bm25", "bm25"), ("bge", "dense")):
            signal = evidence[key]
            value, place = signal["value"], signal["place"]
            check(isfinite(value) and value <= 1, "Invalid normalized score")
            check((place is None and value == 0) or (type(place) is int and 1 <= place <= evidence["movies"]),
                  "Bad ranking position")
            if value > 0 and place <= 3:
                check(reply["comparison"][name][place-1]["target_id"] == candidate["target_id"],
                      "Channel position and displayed comparison disagree")
        score = (evidence["bm25"]["value"] + evidence["bge"]["value"]) / 2
        check(0 < score <= prev and score == evidence["value"], "Bad arithmetic or order in the explanation")
        prev = score


def request(port, path, body=None, *, content_type="application/json", binary=False):
    data = json.dumps(body).encode() if isinstance(body, dict) else body
    socket = HTTPConnection("127.0.0.1", port, timeout=90)
    try:
        socket.request("GET" if data is None else "POST", path, data,
                       headers={"X-ShortsTamer": "1", "Content-Type": content_type})
        response = socket.getresponse()
        raw = response.read(4 * 1024 * 1024 + 1)
        check(response.status == 200 and len(raw) <= 4 * 1024 * 1024, f"{path} returned {response.status}")
        return raw if binary else json.loads(raw)
    finally:
        socket.close()


def run_examples(port, info):
    results = []
    for query in info["samples"]:
        reply = request(port, "/search", {"text": query})
        hits = reply["hits"]
        check(0 < len(hits) <= 3 and len(set(h["target_id"] for h in hits)) == len(hits), "Bad results")
        check({"bm25", "dense", "windows"} <= reply["comparison"].keys(), "Missing comparison paths")
        check_fusion(reply)
        for hit in hits:
            if hit.get("thumbnail"):
                data = request(port, "/thumb/" + hit["target_id"] + ".jpg", binary=True)
                check(data.startswith(b"\xff\xd8"), "Invalid local photo")
        print(query, reply.get("translation", ""), [h["title"] for h in hits], flush=True)
        results.append(dict(top3=[h["target_id"] for h in hits], photos=sum(bool(h.get("thumbnail")) for h in hits),
                            milliseconds=reply["search_ms"]))
    return results


def clips(port, info):
    import av
    from .trailer_media import jpeg
    results = []
    check(info["reference_movies"] == 26 and info["video_examples"] == ["a", "b"], "Prepare --gallery first")
    for slot in info["video_examples"]:
        data = request(port, f"/example-{slot}.webm", binary=True)
        frames, times = [], []
        with av.open(BytesIO(data), mode="r", format="webm") as source:
            for frame in source.decode(video=0):
                if frame.time is not None and frame.time >= len(times) + .5:
                    frames.append(b64encode(jpeg(frame)).decode())
                    times.append(1000*len(times)+500)
                if len(times) == 12:
                    break
        check(len(frames) == 12, "Invalid local clip")
        speech = request(port, "/transcribe", data, content_type="audio/webm")
        payload = dict(source="video", localConsent=True, localFrames=frames, frameTimesMs=times,
                       text=speech["text"])
        result = request(port, "/search", payload)
        visual = result["local_visual"]
        ids = [row["target_id"] for row in result["hits"]]
        check(visual["frames"] == 12 and len(ids) == len(set(ids)), "Incomplete media replay")
        check(visual["verified"] == (slot == "a"), "Unexpected temporal confirmation")
        if visual["verified"]:
            check(ids == ["wiki:57585"] and visual["support"] >= 3, "Wrong known recording")
        print(slot, ids, visual, flush=True)
        results.append(dict(example=slot, speech_characters=len(speech["text"]), results=ids, visual=visual))
    return results


def replay(port, directory, method, third=False):
    from .movie_catalog import articles
    if third:
        from .tot25 import tasks
        prefix, keys = "third-", ("community", "elicited")
    else:
        from .tot24 import tasks
        prefix, keys = "movie-", ("real",)
    groups = tasks({r["target_id"] for r in articles()})[0]
    questions = [q for k in keys for q in groups[k]]
    ranks = [r for k in keys for r in read_rows(directory / (prefix+k+"-ranks.jsonl"))]
    observations = []
    for question, frozen in zip((q for q in questions if q["covered"]), ranks, strict=True):
        check((question["query_id"], question["correct"]) == (frozen["query_id"], frozen["correct"]),
              "Held-out set changed")
        start = perf_counter_ns()
        actual = request(port, "/search", dict(text=question["text"]))
        elapsed = perf_counter_ns()-start
        check_fusion(actual)
        order = [h["target_id"] for h in actual["hits"]]
        check(order == frozen["top10"][method][:3], f"Different served top three for {question['query_id']}")
        check(not actual["translation"], "The English benchmark must bypass translation")
        baseline = [h["target_id"] for h in actual["comparison"]["windows"]]
        check(baseline == frozen["top10"]["bm25"][:3], "The original BM25 does not match the benchmark")
        observations.append(dict(query_id=question["query_id"], ids=order, bm25=baseline, time_ns=elapsed))
    check(len(observations) == (139 if third else 90), "Incomplete HTTP benchmark")
    print("Identical HTTP rankings:", len(observations),
          "median response (ms):", round(median(r["time_ns"] for r in observations)/1e6, 2), flush=True)
    return observations


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=7344)
    parser.add_argument("--media", action="store_true", help="Test both optional gallery excerpts")
    parser.add_argument("--all", action="store_true", help="Also replay the entire real research split")
    parser.add_argument("--directory", type=Path, default=BASE)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    info = request(args.port, "/health")
    third = info.get("article_version") == 3
    saved = read(args.directory / ("third-model.json" if third else "movie-model.json"))
    check(info.get("ranking") == saved["selected"] and info["release_id"] == saved["release_id"]
          and info.get("movie_count") == 42207 and info["documents"] == 581809
          and info.get("article_sections") == 156046, "Start the corresponding article server")
    selected = {k: info[k] for k in ("release_id", "documents", "movie_count", "article_sections",
                                      "ranking", "reference_movies", "thumbnail_count", "audio")}
    print(selected, flush=True)
    summary = dict(health=selected, examples=run_examples(args.port, info))
    if args.media:
        summary["clips"] = clips(args.port, info)
    if args.all:
        summary["real"] = replay(args.port, args.directory, saved["selected"], third)
    if args.output:
        with args.output.open("x", encoding="utf-8") as file:
            file.write(json.dumps(summary, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
