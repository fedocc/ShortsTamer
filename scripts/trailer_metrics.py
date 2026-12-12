"""Score fixed video predictions, including rejections and absent films. Standard library only."""
from math import ceil

METHODS = ("captions", "speech", "frames", "rrf", "consensus")


def times(data):
    if not data or any(type(n) is not int or n < 0 for n in data):
        raise ValueError("Invalid timings")
    samples = sorted(data)
    return {f"p{p}_ms": samples[ceil(len(samples)*p/100)-1] / 1e6 for p in (50, 95)}


def summarize(rows):
    if not rows or len({r["file_id"] for r in rows}) != len(rows):
        raise ValueError("Invalid clip population")
    for row in rows:
        if set(row["predictions"]) != set(METHODS):
            raise ValueError("Missing video method")
        for ids in row["predictions"].values():
            if len(ids) > 10 or len(ids) != len(set(ids)) or (not row["covered"] and row["target_id"] in ids):
                raise ValueError("Invalid candidate list")
    yes = [r for r in rows if r["covered"]]
    no = [r for r in rows if not r["covered"]]
    if not yes or not no:
        raise ValueError("Need both known and unknown films")
    result = {}
    for method in METHODS:
        def predicted(r):
            return r["predictions"][method]
        hits = {k: sum(r["target_id"] in predicted(r)[:k] for r in yes) for k in (1, 3)}
        accepted = sum(bool(predicted(r)) for r in rows)
        result[method] = dict(correct1=hits[1], correct3=hits[3],
                              hit1=hits[1]/len(yes), hit3=hits[3]/len(yes),
                              hit1_all=hits[1]/len(rows), hit3_all=hits[3]/len(rows),
                              accepted=accepted, abstained=len(rows)-accepted,
                              false_accepts=sum(bool(predicted(r)) for r in no),
                              precision1_accepted=hits[1]/accepted if accepted else None,
                              latency=times([r["time_ns"][method] for r in rows]))
    extra = {name: times([r["time_ns"][name] for r in rows])
             for name in ("decode", "transcribe", "speech_search", "fusion", "agreement")}
    return dict(clips=len(rows), known=len(yes), absent=len(no), results=result, stages=extra)
