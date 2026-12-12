"""Compare two audited full suites by query, keeping clocks and machine-specific costs separate."""
import argparse
from contextlib import redirect_stdout
from io import StringIO
import json
from math import isclose
from pathlib import Path

from .aligned import aligned
from .audit_defense import audit, read, require
from .corpus_release import file_digest, read_rows

PUBLISHED = Path(__file__).resolve().parents[1] / "experiments/defense"
MODELS = ("model", "fp32-model", "movie-model", "third-model")
SCALE = ("scale", "fp32-scale", "movie-scale", "third-scale")
VIDEO = ("video", "video-v2", "video-v3", "gallery")
TEXT = ("dev", "test", "fp32-dev", "fp32-test", "disjoint",
        "movie-dev", "movie-real", "movie-synthetic", "third-dev", "third-community", "third-elicited")
JUDGED = ("msrd-int8", "msrd-fp32")
METRICS = ("ndcg_at_10", "map_at_10", "mrr_at_10", "hit_at_1", "hit_at_3", "hit_at_10",
           "hit1_all", "correct1", "correct3", "accepted", "abstained", "false_accepts",
           "recall_at_10", "mean_scanned", "vector_index_bytes")


def groups(directory):
    """Use only IDs, gold labels and orders. Never include queries, video frames or notes in the diff."""
    def rows(name):
        return read_rows(directory / (name + ".jsonl"))

    def extract(records, key, field):
        for row in records:
            yield row[key], (row.get("correct"), row.get("target_id"), row.get("covered")), row[field]

    for name in TEXT:
        yield name, extract(rows(name + "-ranks"), "query_id", "top10")
    for name in (*JUDGED, "pool"):
        suffix = "-order" if name == "pool" else "-ranks"
        yield name, extract(rows(name + suffix), "query_id", "rankings")
    yield "fp32-fixed", ((r["query_id"], None, {"fp32": r["fp32"]}) for r in rows("fp32-fixed-ranks"))
    for name in VIDEO:
        yield name, extract(rows(name + "-ranks"), "file_id", "orders" if name == "gallery" else "predictions")
    for name in SCALE:
        yield name, ((r["query_id"], None, {k: v[0] for k, v in r["runs"].items()})
                     for r in rows(name + "-queries"))
    for name in ("third-dev", "third-community", "third-elicited"):
        yield name + "-first", ((r["query_id"], (r["correct"], r["covered"]),
                                {k: [v["first"]] for k, v in r["decisions"].items()})
                               for r in rows(name + "-decisions"))
    for name in ("movie-transfer", "third-transfer"):
        yield name, ((r["query_id"] + "/" + r["language"], r["correct"], {"ids": r["ids"]})
                     for r in read(directory / (name + ".json"))["per_query"])


def check_orders(label, baseline, rebuilt):
    """One comparison per (ID, method), including empty lists. Order and lengths matter."""
    seen, changes = set(), []
    count = at_one = at_three = different = 0
    for (q, gold, a), (other, target, b) in aligned(baseline, rebuilt):
        require(q == other and gold == target and q not in seen, f"{label}: different or duplicate ID or label at {q}")
        seen.add(q)
        require(a and a.keys() == b.keys(), f"{label}: different set of methods at {q}")
        for method in sorted(a):
            first, second = a[method], b[method]
            require(isinstance(first, list) and isinstance(second, list), f"{label}: expected ordered IDs")
            count += 1
            if first == second:
                continue
            different += 1
            at_one += first[:1] != second[:1]
            at_three += first[:3] != second[:3]
            if len(changes) < 5:
                first_diff = next((i for i, (x, y) in enumerate(zip(first, second)) if x != y),
                                  min(len(first), len(second)))
                changes.append(dict(id=q, method=method, position=first_diff + 1,
                                    expected=first[first_diff:first_diff+1], observed=second[first_diff:first_diff+1]))
    require(count, f"No orders in {label}")
    return dict(items=len(seen), lists=count, changed=different, changed_top1=at_one,
                changed_top3=at_three, examples=changes)


def quality(directory):
    for name in (*TEXT, *JUDGED, "fp32-fixed-precision", *SCALE, *VIDEO):
        if name in ("dev", "test", "fp32-dev", "fp32-test"):
            prefix, _, split = name.rpartition("-")
            report = read(directory / (("fp32-" if prefix else "") + "trec.json"))[split]
        else:
            report = read(directory / (name + ".json"))
        for method, result in report["results"].items():
            for metric in METRICS:
                if metric in result:
                    yield ".".join([name, method, metric]), result[metric]


def vectors(directory):
    def get(name):
        return read(directory / (name + ".json"))
    movie = get("movie-resources")
    return {"MiniLM INT8": get("resources")["vector_sha256"],
            "MiniLM FP32": get("fp32-resources")["vector_sha256"],
            "MiniLM disjoint": get("disjoint")["vector_sha256"],
            "E5": movie["e5"]["sha256"], "E5 CMU": movie["control"]["sha256"],
            "BGE": get("third-resources")["bge"]["sha256"], "CLIP gallery": get("gallery")["gallery"]["sha256"]}


def compare(expected, observed):
    """Both directories must first pass audit(). Compare only outputs the seven stages recompute."""
    def pair(file):
        return read(expected / file), read(observed / file)

    for name in ("corpus.json", "disjoint.json", "movie-cohort.json", "third-cohort.json"):
        a, b = pair(name)
        if name == "disjoint.json":
            a, b = a["corpus"], b["corpus"]
        if "content_sha256" in a:
            # Compression headers may differ even when unpacked records are identical.
            require(a["content_sha256"] == b["content_sha256"], f"Different corpus in {name}")
        else:
            for k in ("sources", "counts", "topics"):
                require(a[k] == b[k], f"Different {k} in {name}")
    require(list(read_rows(expected / "msrd-votes.jsonl")) == list(read_rows(observed / "msrd-votes.jsonl")),
            "Different MSRD judgments")
    selections, parameters = {}, {}
    for model in MODELS:
        a, b = pair(model + ".json")
        selections[model] = [a["selected"], b["selected"]]
        parameters[model] = file_digest(expected / (model + ".json")) == file_digest(observed / (model + ".json"))
    comparisons = {}
    for (name, a), (label, b) in aligned(groups(expected), groups(observed)):
        require(name == label, "Different study order")
        comparisons[name] = check_orders(name, a, b)
    published, fresh = dict(quality(expected)), dict(quality(observed))
    require(published.keys() == fresh.keys(), "Different quality metrics")
    changed = {k: [v, fresh[k]] for k, v in sorted(published.items()) if
               (v != fresh[k] and (None in (v, fresh[k]) or
                                   not isclose(v, fresh[k], rel_tol=1e-10, abs_tol=1e-12)))}
    locked, created = vectors(expected), vectors(observed)
    checks = {"pool_signature": pair("pool-signature.json"), "gallery_controls":
              tuple(r["controls"]["results"] for r in pair("gallery.json"))}
    for name in ("transfer", "fp32-transfer"):
        checks[name] = tuple(r["per_query"] for r in pair(name + ".json"))
    return dict(published_manifest=file_digest(expected / "hashes.json"),
                rebuilt_manifest=file_digest(observed / "hashes.json"),
                selections=selections, checkpoints_equal=parameters,
                matrices_sha256_equal={key: digest == created[key] for key, digest in locked.items()},
                controls_equal={key: a == b for key, (a, b) in checks.items()},
                metrics=len(published), changed_metrics=changed, orders=comparisons)


def report_summary(result, *, strict=False):
    """Always signal a change in the chosen method, scores or displayed top threes."""
    total = sum(v["lists"] for v in result["orders"].values())
    changed = sum(v["changed"] for v in result["orders"].values())
    visible = sum(v["changed_top3"] for v in result["orders"].values())
    print(f"Ordered lists: {total - changed}/{total} identical. Top three changed in {visible}.")
    for name, row in result["orders"].items():
        if row["changed"]:
            print(name, row["changed"], "changed, first difference:", row["examples"][0])
    different = result["changed_metrics"]
    print(f"Quality and index measurements: {result['metrics'] - len(different)}/{result['metrics']} agree.")
    for key in list(different)[:5]:
        print("Changed measurement:", key, different[key])
    flags = {}
    for key in ("checkpoints_equal", "matrices_sha256_equal", "controls_equal"):
        flags[key] = all(result[key].values())
        print(key, "OK" if flags[key] else [k for k, same in result[key].items() if not same])
    choices = all(a == b for a, b in result["selections"].values())
    print("Selected methods (published, rebuilt):", result["selections"])
    return bool(choices and not different and not visible and flags["controls_equal"]
                and (not strict or (not changed and all(flags.values()))))


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path, help="A --complete output folder or its evidence/ subfolder")
    p.add_argument("--strict", action="store_true", help="Also require identical lower ranks, model files and matrices")
    p.add_argument("--output", type=Path, help="Save a new compact JSON report outside the audited evidence")
    args = p.parse_args(argv)
    path = args.run / "evidence" if (args.run / "evidence").is_dir() else args.run
    if not (path / "hashes.json").is_file() or path.samefile(PUBLISHED):
        p.error("Expected a separate complete run with evidence/hashes.json")
    missing = {f"{name}.json" for name in (*MODELS, *VIDEO, *SCALE, "disjoint", "baseline")}
    missing.difference_update(read(path / "hashes.json"))
    if missing:
        p.error("Incomplete seven-stage report. Missing " + ", ".join(sorted(missing)))
    if file_digest(path / "hashes.json") == file_digest(PUBLISHED / "hashes.json"):
        p.error("The manifest is an exact copy of the published snapshot. Use a new --complete run.")
    if args.output and any(folder.resolve() in args.output.resolve().parents for folder in (path, PUBLISHED)):
        p.error("Keep the comparison outside both evidence folders")
    for folder in (PUBLISHED, path):
        with redirect_stdout(StringIO()):
            audit(folder)
    result = compare(PUBLISHED, path)
    success = report_summary(result, strict=args.strict)
    if args.output:
        with args.output.open("x", encoding="utf-8") as out:
            json.dump(result, out, indent=2, ensure_ascii=False, allow_nan=False)
            out.write("\n")
    return 0 if success else 1


if __name__ == "__main__":
    raise SystemExit(main())
