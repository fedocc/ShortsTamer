"""Recompute V4 ranking counts and audit the saved split identities, with only the standard library."""
import argparse
from hashlib import sha256
import json
from math import fsum, isclose, log2
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / "experiments"
SETS = {"dev": 137, "community": 155, "elicited": 44}
BASELINES = ("bm25", "dense", "hybrid", "strict_hybrid", "story", "opening", "broad",
             "focus", "intro", "rrf", "proposal")
METHODS = ("v3", *BASELINES, "v4")
CUTOFFS = (1, 3, 10, 50, 100, 160, 256)


def check(condition, message):
    if not condition:
        raise ValueError(message)


def records(path):
    return [json.loads(row) for row in path.read_bytes().splitlines()]


def verify_metrics(saved, rows, key, *, max_rank=256, cutoff=256):
    ranks = [r[key] for r in rows]
    check(saved["n"] == len(rows), f"{key}: wrong denominator")
    if not rows:
        return
    check(all(r is None or type(r) is int and 1 <= r <= max_rank for r in ranks), f"{key}: invalid rank")
    for k in CUTOFFS:
        if k <= cutoff:
            check(saved[f"hit{k}"] == sum(r is not None and r <= k for r in ranks), f"{key}: hit@{k}")
    kept = [r for r in ranks if r is not None and r <= 10]
    for metric, gain in (("ndcg10", lambda r: 1/log2(r+1)), ("mrr10", lambda r: 1/r)):
        expected = fsum(gain(r) for r in kept) / len(ranks)
        check(isclose(saved[metric], expected, rel_tol=0, abs_tol=1e-12), f"{key}: {metric}")


def verify_group(rows, group, report, *, core):
    old = records(ROOT / "defense" / f"third-{group}-ranks.jsonl")
    prior = {r["query_id"]: (r["correct"], r["ranks"]["half_bge"]) for r in old}
    check(len(prior) == len(old) == sum(r["in_v3"] for r in rows), "Archive coverage")
    for row in rows:
        original = prior.get(row["query_id"])
        check(bool(original) == row["in_v3"], "V3 identity")
        check((original == (row["correct"], row["v3"]) and row["covered"]) if original
              else row["v3"] is None, "V3 rank")
        if core:
            check(row["in_v3"] == row["covered"], "Core coverage")
            hybrid10 = row["hybrid"] if (row["hybrid"] or 999) <= 10 else None
            check(row["v3"] == hybrid10, "Replayed hybrid differs from the V3 archive")
        check(row["covered"] or all(row[key] is None for key in METHODS), "Uncovered hit")
        check((row["proposal"] is None) == (row["v4"] is None), "Candidate added or dropped by reranker")
        check(type(row["weak"]) is bool, "Invalid retry decision")
    sets = {"all": rows, "common": [r for r in rows if r["in_v3"]],
            "additional": [r for r in rows if r["covered"] and not r["in_v3"]]}
    for name, items in sets.items():
        saved = report[name]
        check(saved["n"] == len(items), f"{group}: {name} denominator")
        if not items:
            continue
        for key in METHODS:
            k = 10 if key == "v3" else 256
            verify_metrics(saved[key], items, key, max_rank=k, cutoff=k)
        for label in ("weak", "other"):
            verify_metrics(saved["retry"][label], [r for r in items if r["weak"] == (label == "weak")], "v4")
        for a, b, field in (("v4", "hybrid", "new_top10"), ("hybrid", "v4", "lost_top10")):
            check(saved[field] == sum((r[a] or 999) <= 10 < (r[b] or 999) for r in items), field)


def verify_selection(folder, model, dev):
    selection = json.loads((folder / "selection.json").read_bytes())
    name = f"{model['policy']}-{len(model['trees'])}-{model['mix']:g}"
    check(model["objective"] == "lambdarank" and model["seed"] == 20260605, "Training configuration")
    check(selection["train_retrieved"] == model["groups"] and
          selection["negatives"] == model["negatives"] == model["groups"]*48, "Training counts")
    check(selection["validation_total"] == len(dev) and selection["train_total"] == 437, "Split totals")
    grid = selection["metrics"]
    choices = [key for key in grid if key not in BASELINES]
    winner = max(choices, key=lambda k: (grid[k]["ndcg10"], grid[k]["hit1"], grid[k]["hit10"]))
    check(len(choices) == 40 and winner == selection["selected"] == name, "Development selection")
    covered = [r for r in dev if r["covered"]]
    verify_metrics(grid[name], covered, "v4")
    for key in BASELINES:
        verify_metrics(grid[key], covered, key)


def verify_spoken(folder):
    raw = (folder / "spoken.json").read_bytes()
    model = json.loads(raw)
    selection = json.loads((folder / "spoken-selection.json").read_bytes())
    grid = selection["results"]
    best = max(grid, key=lambda n: (grid[n]["ndcg10"], grid[n]["hit1"], -int(n)))
    check(int(best) == len(model["trees"]) == selection["selected"], "Spoken model selection")
    check(model["seed"] == 20260605 and model["objective"] == "lambdarank"
          and 0 < model["groups"] <= selection["train_observations"]
          and model["groups"] <= model["negatives"] <= 47*model["groups"], "Spoken training counts")
    sources = {model["training"]}
    budget = json.loads((folder / "spoken-budget.json").read_bytes())
    for name, count in (("dev", 430), ("test", 260)):
        data = json.loads((folder / f"spoken-{name}.json").read_bytes())
        check(data["model_sha256"] == sha256(raw).hexdigest() and data["release"] == model["release"],
              "Spoken model hash or release")
        check(data["split"] == name and data["input_sha256"] not in sources, "Spoken source")
        sources.add(data["input_sha256"])
        rows = data["ranks"]
        check(len(rows) == count*2 and len({r["group"] for r in rows}) == data["independent_groups"],
              "Missing dialogue observations")
        check(all((r["base"] is None) == (r["trees"] is None)
                  and (r["base"] is None or r["full"] is not None) for r in rows), "Candidate coverage")
        if name == "dev":
            verify_metrics(grid[best], rows, "full", max_rank=96, cutoff=10)
        for part in ("short", "more"):
            group = [r for r in rows if r["part"] == part]
            check(len(group) == count, "Spoken query length")
            summary = data[part]
            for scope in (None, "movie", "episode"):
                members = [r for r in group if not scope or r["scope"] == scope]
                values = summary[scope] if scope else summary
                for field in ("base", "trees", "full"):
                    verify_metrics(values[field], members, field, max_rank=96 if field == "full" else 48, cutoff=10)
                    check(values[field]["retrieved"] == sum(r[field] is not None for r in members), "Recall")
                proof = [r for r in members if r["confirmed"]]
                check(values["confirmed"] == len(proof) and
                      values["wrong_confirmation"] == sum(r["full"] != 1 for r in proof), "Dialogue verification")
            if name == "test":
                check(budget[part]["n"] == count and budget[part]["limit"] == 96
                      and budget[part]["expanded"] == summary["full"]["retrieved"], "Equal budget comparison")
                print(f"spoken {part:6} n={count:3}  Hit@1 / Hit@10 / nDCG@10  " +
                      "  ".join(f"{key} {summary[key]['hit1']}/{summary[key]['hit10']}/{summary[key]['ndcg10']:.4f}"
                                for key in ("base", "trees", "full")))


def verify_panel(folder):
    overlap = json.loads((folder / "dialogue-overlap.json").read_bytes())
    model = json.loads((folder / "spoken.json").read_bytes())
    check(overlap["catalog_sha256"] == model["catalog_sha256"], "Source overlap release")
    seen = set()
    for pair in overlap["pairs"]:
        a, b = pair["ids"]
        identity = tuple(sorted((a, b)))
        shared = pair["shared"]
        n = min(pair["sizes"])
        check(a != b and identity not in seen and 200 <= shared <= n and shared >= n*.12,
              "Invalid source review pair")
        seen.add(identity)
    check(len(seen) <= overlap["compared"], "Overlap count")

    dev = json.loads((folder / "spoken-dev.json").read_bytes())
    calibration = json.loads((folder / "episode-dev.json").read_bytes())
    check(calibration["input_sha256"] == dev["input_sha256"] and calibration["n"] == 430,
          "Episode development split")
    choices = [r for r in calibration["grid"] if r["shown"] >= 30 and r["correct"] >= .975*r["shown"]]
    check(calibration["selected"] == max(choices, key=lambda r: (r["shown"], r["correct"], r["margin"], r["score"])),
          "Episode threshold choice")

    for path in sorted(folder.glob("panel*.json")) + sorted(folder.glob("captions-*.json")):
        data = json.loads(path.read_bytes())
        groups = data["groups"]
        for r in groups.values():
            check(0 <= r["short"] <= r["n"] and 0 <= r["more"] <= r["top3"] <= r["n"], path.name)
            check(r["more"]-r["short"] == r["improved"]-r["lost"], "Inconsistent UI transitions")
            check(0 <= r["wrongConfirmation"] <= r["confirmed"] <= r["n"], "Invalid confirmations")
            check(0 <= r["extra"] <= r["refine"] <= r["n"], "Invalid retry count")
            if info := r.get("episodes"):
                check(0 <= info["correct"] <= info["shown"] <= r["n"] and
                      info.get("tentative", 0) <= info["shown"], "Episode exposure")
        if path.name in ("panel-test.json", "panel-check.json", "panel-later.json"):
            total = sum(g["n"] for g in groups.values())
            initial = sum(g["short"] for g in groups.values())
            final = sum(g["more"] for g in groups.values())
            ep = groups["episode"]["episodes"]
            check(total == (260 if path.stem == "panel-test" else 130), "Panel denominator")
            shown = ep["shown"] + groups["movie"].get("unexpectedEpisode", 0)
            print(f"{path.stem}: titles {initial} -> {final}/{total}, "
                  f"episodes {ep['correct']} correct of {shown} shown")

    for stage in ("local", "public", "single"):
        result = json.loads((folder / f"captions-{stage}.json").read_bytes())
        check((result["windows"] == 0) == (stage == "public"), "Caption control")
        check(bool(result.get("focusDisabled")) == (stage == "single"), "Focus control")
        check({k: r["n"] for k, r in result["groups"].items()} ==
              {"seen": 15, "unseen": 18, "ambiguous": 8}, "Caption groups")


def audit(folder=ROOT / "retrieval"):
    diagnostic = json.loads((folder / "catalog-check.json").read_bytes())
    splits = {"train": diagnostic["train"], "synthetic": diagnostic["synthetic"]["ranks"]}
    check(len(splits["train"]) == 437 and len(splits["synthetic"]) == 149, "Diagnostic sizes")
    for name in ("core", "wide"):
        path = folder / name
        raw = (folder / f"{name}.json").read_bytes()
        model = json.loads(raw)
        report = json.loads((path / "metrics.json").read_bytes())
        check(sha256(raw).hexdigest() == report["model_sha256"] == diagnostic["models"][name], "Model hash")
        for group, n in SETS.items():
            ranks = path / f"{group}-ranks.jsonl"
            check(sha256(ranks.read_bytes()).hexdigest() == report[group]["ranks_sha256"], f"{group}: hash")
            rows = records(ranks)
            check(len(rows) == n, f"{group}: size")
            verify_group(rows, group, report[group], core=name == "core")
            previous = splits.setdefault(group, rows)
            check([(r["query_id"], r["correct"]) for r in rows] ==
                  [(r["query_id"], r["correct"]) for r in previous], "Different queries")
            if group == "dev":
                verify_selection(path, model, rows)
                check([(r["query_id"], r["correct"], r["v4"], r["hybrid"]) for r in rows] ==
                      [(r["query_id"], r["correct"], r[name], r[name+"_hybrid"])
                       for r in diagnostic[group]["ranks"]], "Diagnostic mismatch")
            m = report[group]["all"]
            print(f"{name:4} {group:9} n={n:3}  Hit@1 / Hit@10 / nDCG@10  " +
                  "  ".join(f"{key} {m[key]['hit1']}/{m[key]['hit10']}/{m[key]['ndcg10']:.4f}"
                            for key in ("v3", "hybrid", "v4")))

    ids, targets = set(), set()
    for name, rows in splits.items():
        current = {r["query_id"] for r in rows}
        answers = {r["correct"] for r in rows}
        check(len(current) == len(rows) and ids.isdisjoint(current), f"{name}: repeated query")
        check(targets.isdisjoint(answers), f"{name}: repeated film across splits")
        ids.update(current)
        targets.update(answers)
    for name in ("synthetic", "dev"):
        for key, metrics in diagnostic[name]["metrics"].items():
            verify_metrics(metrics, diagnostic[name]["ranks"], key, max_rank=512)
    verify_spoken(folder)
    verify_panel(folder)
    print("OK: V4 models, selection, archived ranks, split identities, panel totals and aggregate metrics.")


def main(argv=None):
    argparse.ArgumentParser(description=__doc__).parse_args(argv)
    audit()


if __name__ == "__main__":
    main()
