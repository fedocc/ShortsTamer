"""Pure Python summaries for the held-out open-set and exposure checks."""
from math import fsum, isfinite, log2

GRID = (0., .025, .05, .075, .1, .15, .2, .3, .4)


def decision(results):
    if len(results) < 2:
        return None
    diff = results[0][1] - results[1][1]
    if not isfinite(diff) or diff < 0:
        raise ValueError("Invalid winning margin")
    return diff


def selective(rows, method, threshold):
    accepted = correct = false = missing = 0
    for row in rows:
        info = row["decisions"][method]
        possible = bool(row["covered"])
        missing += int(not possible)
        if threshold is None or info["margin"] is None or info["margin"] < threshold:
            continue
        if not info["first"]:
            raise ValueError("Missing predicted ID")
        accepted += 1
        correct += int(possible and info["first"] == row["correct"])
        false += int(not possible)
    return dict(threshold=threshold, n=len(rows), outside=missing, accepted=accepted,
                correct=correct, false_on_missing=false, precision=correct/accepted if accepted else None,
                fraction=accepted/len(rows), false_rate_missing=false/missing if missing else None)


def threshold_on_dev(rows, method):
    for threshold in GRID:
        point = selective(rows, method, threshold)
        if point["accepted"] >= 5 and point["precision"] >= .8:
            return threshold
    return None


def by_exposure(rows, methods):
    output = {}
    for key, known in (("no_inlinks", False), ("linked", True)):
        subset = [r for r in rows if (r["inlinks"] > 0) == known]
        measures = {}
        if subset:
            for name in methods:
                places = [r["ranks"][name] for r in subset]
                measures[name] = dict(hit1=places.count(1), hit10=sum(bool(h) for h in places),
                                      ndcg_at_10=fsum(1/log2(h+1) for h in places if h)/len(places))
        output[key] = dict(n=len(subset), results=measures)
    return output
