"""Independent offline checks of the V3 split, feature selection, rankings and refusal policy."""
from collections import Counter
from math import isfinite
from pathlib import Path
from statistics import mean

from .aligned import aligned
from .audit_defense import check_table, close, read, reference_path, require
from .corpus_release import file_digest, read_rows
from .third_metrics import by_exposure, selective, threshold_on_dev
from .tot25 import DATA, DEMO, PREVIEW, TRAILERS

OPTIONS = ["movie_ltr", "joint", "compact", "content", "half_bge"]


def identities(records):
    return [(r["query_id"], r["correct"]) for r in records]


def check_decisions(rows, choices, stats, selected, threshold):
    require(len(choices) == stats["all_questions"] and len({r["query_id"] for r in choices}) == len(choices),
            "Wrong scope for abstention")
    present = [r for r in choices if r["covered"]]
    require(identities(present) == identities(rows) and
            identities(r for r in choices if not r["covered"]) == identities(stats["missing"]),
            "Wrong covered or absent films")
    for record in choices:
        require(set(record["decisions"]) == set(OPTIONS), "Changed list of V3 candidates")
        for choice in record["decisions"].values():
            gap = choice["margin"]
            require(gap is None or (isfinite(gap) and gap >= 0 and choice["first"]), "Invalid margin")
    for row, obs in aligned(rows, present):
        for name in OPTIONS:
            require(obs["decisions"][name]["first"] == (row["top10"][name] or [None])[0], "Leader changed")
    for name, result in stats["results"].items():
        close(result["hit_at_1"]*len(rows)/len(choices), stats["hit1_all"][name], name)
    require(selective(choices, selected, threshold) == stats["selective"], "Wrong selective error rates")


def verify_errors(rows, stats, chosen):
    failures = sorted(rows, key=lambda r: (1/(r["ranks"][chosen] or float("inf")), r["query_id"]))[:5]
    require(identities(failures) == identities(stats["errors"]), "Wrong worst five")
    for r, entry in aligned(failures, stats["errors"]):
        require((r["top10"][chosen] or [None])[0] == entry["found"] and r["ranks"][chosen] == entry["rank"],
                "Different error example")


def audit_third(path, corpus, *, bootstrap=False):
    cfg = read(path / "third-model.json")
    meta = read(path / "third-cohort.json")
    v2 = path / "reference-movie-model.json"
    if v2.exists():
        require(file_digest(v2) == file_digest(Path("experiments/defense/movie-model.json")), "Changed V2")
    else:
        v2 = path / "movie-model.json"
    require(cfg["release_id"] == corpus["release_id"] and cfg["version"] == 3 and
            cfg["selection"] == "tot24-real" and cfg["fit"] == ["tot23-train", "tot23-dev", "tot23-test"] and
            cfg["candidates"] == OPTIONS and cfg["seed"] == 20260605, "Wrong V3 protocol")
    require(cfg["v2_sha256"] == file_digest(v2) and
            cfg["v2"]["movie_ltr"] == read(v2)["models"]["movie_ltr"] and
            cfg["movie_order_sha256"] == read(v2)["movie_order_sha256"], "Wrong V2 comparison")
    require(meta["reference_sha256"] == file_digest(reference_path(path)) and
            meta["model_sha256"] == file_digest(path / "third-model.json"), "Changed V1 or V3 weights")
    require(len({m["pairs"] for m in cfg["models"].values()}) == 1, "Negative pairs differ")
    for name, row in cfg["models"].items():
        require(row["questions"] == 308 and len(row["features"]) == len(row["weights"]) and
                all(isfinite(v) and v >= 0 for v in row["weights"]) and sum(row["weights"]) > 0,
                f"Invalid V3 coefficients for {name}")
    dev = read(path / "third-dev.json")
    rows = list(read_rows(path / "third-dev-ranks.jsonl"))
    earlier = list(read_rows(path / "movie-real-ranks.jsonl"))
    require(identities(rows) == identities(earlier) and len(rows) == 90, "Wrong 2024 development queries")
    require(identities(dev["missing"]) == identities(read(path / "movie-real.json")["missing"]), "Wrong negatives")
    if v2.name == "movie-model.json":
        for row, old in aligned(rows, earlier):
            for name in ("movie_ltr", "enriched", "sections"):
                require(row["top10"][name] == old["top10"][name], "V2 ranks not reproduced on V3 development")
    check_table(rows, dev, label="TREC 2024 real reused for development")
    winner = max(OPTIONS, key=lambda k: dev["results"][k]["ndcg_at_10"])
    choices = list(read_rows(path / "third-dev-decisions.jsonl"))
    threshold = threshold_on_dev(choices, winner)
    require(winner == cfg["selected"] and threshold == cfg["threshold"], "Selection is not development-only")
    check_decisions(rows, choices, dev, winner, threshold)
    require(meta["sources"] == {k: dict(url=url, sha256=sha) for k, (url, sha) in DATA.items()}
            and set(meta["preview"]) == PREVIEW and meta["topics"] == 622, "Source or preview changed")
    reserved = {r["target_id"] for r in read(TRAILERS)} | DEMO
    require(reserved == set(meta["reserved"]), "Missing demonstration or trailer IDs")
    old_ids = set(meta["earlier"])
    require({r["correct"] for r in choices} <= old_ids and set(read(path / "movie-cohort.json")["prior"]) <= old_ids,
            "Incomplete exclusion of older targets")
    excluded = reserved | old_ids | set(meta["preview_docs"])
    ledger = meta["ledger"]
    require(len(ledger) == len({r["query_id"] for r in ledger}) == 222, "Changed 2025 ledger")
    texts = set()
    for group, original, covered, missing in (("community", 172, 110, 45), ("elicited", 50, 29, 15)):
        group_rows = [r for r in ledger if r["group"] == group]
        counts = Counter(r["status"] for r in group_rows)
        counts.update(original=len(group_rows), independent=counts["covered"] + counts["missing"])
        require(counts == meta["counts"][group] and counts["original"] == original and counts["covered"] == covered
                and counts["missing"] == missing, "Wrong V3 topic counts")
        retained = [r for r in group_rows if r["status"] in ("covered", "missing")]
        for row in retained:
            require(row["correct"] not in excluded and row["normalized_sha256"] not in texts and
                    row["query_id"].removeprefix("tot25-") not in PREVIEW, "Overlapping or previewed test case")
            excluded.add(row["correct"])
            texts.add(row["normalized_sha256"])
        data = read(path / f"third-{group}.json")
        rows = list(read_rows(path / f"third-{group}-ranks.jsonl"))
        choices = list(read_rows(path / f"third-{group}-decisions.jsonl"))
        require(identities(choices) == identities(retained) and
                identities(rows) == identities(r for r in retained if r["status"] == "covered"), "Wrong 2025 cohort")
        require(data["selected"] == winner and data["latency"]["exact_top3_matches"] == len(rows),
                "Different selection or incomplete replay")
        check_table(rows, data, label=f"TREC 2025 {group}", bootstrap=bootstrap)
        check_decisions(rows, choices, data, winner, threshold)
        verify_errors(rows, data, winner)
    info = read(path / "third-transfer.json")
    for language, results in info["results"].items():
        values = [r for r in info["per_query"] if r["language"] == language]
        require(len(values) == info["queries"] == 20, "Incomplete paraphrase check")
        for k in (1, 3, 10):
            close(mean(r["correct"] in r["ids"][:k] for r in values), results[f"hit_at_{k}"], language)
