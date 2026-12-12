"""Gallery-level metrics, including a leave-one-film-out rejection test (no array libraries)."""
from .trailer_metrics import times

METHODS = ("titles26", "other_times", "other_vertical", "same_full", "same_dual", "verified")


def metrics(rows):
    if not rows or len(set(r["file_id"] for r in rows)) != len(rows):
        raise ValueError("Invalid reference gallery cohort")
    known = [r for r in rows if r["covered"]]
    unknown = [r for r in rows if not r["covered"]]
    allowed = {r["target_id"] for r in known}
    if not allowed or not unknown:
        raise ValueError("Gallery requires unknown works")
    for row in rows:
        scores = row["orders"]
        if set(scores) != set(METHODS):
            raise ValueError("Different clip baselines")
        for method, ids in scores.items():
            n = len(ids)
            if (n > (1 if method == "verified" else 10) or n != len(set(ids)) or not allowed.issuperset(ids)):
                raise ValueError("Invalid gallery ranking")
        if row["leave_out"] and (row["leave_out"][0] not in allowed or row["target_id"] in row["leave_out"]):
            raise ValueError("Excluded gallery film present")
        if len(row["leave_out"]) > 1:
            raise ValueError("Expected at most one accepted match")
    results = {}
    for method in METHODS:
        def predicted(r):
            return r["orders"][method]
        hits = {k: sum(r["target_id"] in predicted(r)[:k] for r in known) for k in (1, 3)}
        kept = sum(bool(predicted(r)) for r in rows)
        results[method] = dict(correct1=hits[1], correct3=hits[3],
                               hit1=hits[1]/len(known), hit3=hits[3]/len(known),
                               hit1_all=hits[1]/len(rows), hit3_all=hits[3]/len(rows),
                               accepted=kept, false_accepts=sum(bool(predicted(r)) for r in unknown),
                               precision1_accepted=hits[1]/kept if kept else None,
                               latency=times([r["time_ns"][method] for r in rows]))
    return dict(results=results, clips=len(rows), known=len(known), absent=len(unknown),
                leave_out_false_accepts=sum(bool(r["leave_out"]) for r in rows),
                distinct_frames=sum(r["frame_count"] for r in rows))
