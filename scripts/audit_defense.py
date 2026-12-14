"""Recompute all headline ranking metrics from IDs and labels with the standard library."""
import argparse
from collections import Counter, defaultdict
import json
from math import ceil, isclose
from pathlib import Path
from statistics import mean

from .aligned import aligned
from .corpus_release import file_digest, read_rows
from .audit_statistics import check_comparisons, check_voters
from src.evaluation import graded_metrics


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def close(got, expected, what):
    require(isclose(got, expected, rel_tol=1e-10, abs_tol=1e-12), f"{what}: {got} vs {expected}")


def check_table(rows, report, *, votes=None, label="TREC", bootstrap=False):
    by_method = defaultdict(list)
    families = []
    observed_pairs = 0
    qids = set()
    for row in rows:
        qid = row["query_id"]
        require(qid not in qids, f"Repeated topic {qid}")
        qids.add(qid)
        orders = row["rankings" if votes is not None else "top10"]
        require(orders.keys() == report["results"].keys(), f"Different methods in {qid}")
        candidates = set().union(*orders.values())
        observed_pairs += len(candidates)
        if votes is None:
            labels = {**dict.fromkeys(candidates, 0), row["correct"]: 2}
            families.append(row["correct"])
        else:
            labels = votes[qid]
            require(candidates <= labels.keys(), f"Unjudged candidate in {qid}")
            families.append(qid)
        for method, ids in orders.items():
            require(len(ids) <= 10 and len(set(ids)) == len(ids), f"Invalid ranking {qid} {method}")
            if votes is not None:
                require(len(ids) == 10, f"Incomplete candidate list {qid}")
            else:
                rank = ids.index(row["correct"]) + 1 if row["correct"] in ids else None
                require(row["ranks"][method] == rank, f"Rank mismatch {qid} {method}")
            values = graded_metrics(ids, labels)
            for k in (1, 3, 10):
                values[f"hit_at_{k}"] = int(any(labels[d] for d in ids[:k]))
            by_method[method].append(values)
    require(qids and len(qids) == report.get("questions", report.get("queries")), "Question count mismatch")
    if votes is not None:
        require(votes.keys() == qids, "Unknown or missing MSRD query")
        require(observed_pairs == report["union_top10_pairs"], "Top-10 union size differs")
    print(f"\n{label}  n={len(qids)}")
    print(f"{'Method':21s}   nDCG@10    MAP@10    MRR@10     Hit@1")
    for method, values in by_method.items():
        stats = report["results"][method]
        for metric in ("ndcg_at_10", "map_at_10", "mrr_at_10", "hit_at_1", "hit_at_3", "hit_at_10"):
            key = {"map_at_10": "ap", "mrr_at_10": "rr"}.get(metric, metric)
            close(mean(row[key] for row in values), stats[metric], f"{method} {metric}")
        print(f"{method:21s}" + "".join(f"{stats[k]:10.4f}" for k in
                                          ("ndcg_at_10", "map_at_10", "mrr_at_10", "hit_at_1")))
    check_comparisons(by_method, families, report, bootstrap=bootstrap)
    return qids


def check_baseline(rows, table, independent, key):
    from .defense_baseline import fingerprint
    orders = {row["query_id"]: row[key]["bm25"] for row in rows}
    require(len(orders) == independent["queries"], "Stand-alone BM25 count differs")
    require(fingerprint(orders) == independent["top10_sha256"], "Independent BM25 ranking differs")
    for metric in ("ndcg_at_10", "map_at_10", "mrr_at_10", "hit_at_1", "hit_at_3", "hit_at_10"):
        close(table["results"]["bm25"][metric], independent["results"][metric], f"Stand-alone BM25 {metric}")


def check_catalog_sizes(data, reference):
    """Check all saved timing samples without NumPy, models or source downloads."""
    require(data["seed"] == 20260605 and data["queries"] == reference["queries"] == 98
            and data["repeats"] == 3, "Changed catalog design")
    rows = data["rows"]
    require([r["movies"] for r in rows] == [5000, 20000, 42207], "Changed catalog sizes")
    previous = (0, 0, 0)
    for row in rows:
        counts = row["documents"], row["packed_bytes"], row["covered"]
        require(counts[0] > previous[0] and counts[1] > previous[1] and previous[2] <= counts[2] <= 98,
                "Invalid nested catalog counts")
        previous = counts
        times = sorted(row["search_ns"])
        require(len(times) == data["repeats"] * data["queries"] and all(t > 0 for t in times),
                "Missing catalog timings")
        for p in (50, 95):
            require(row["timing"][f"p{p}_ms"] == times[ceil(p * len(times) / 100) - 1] / 1e6,
                    "Invalid catalog percentile")
    full = rows[-1]
    require(full["documents"] == 581809 and full["covered"] == data["queries"]
            and full["top10_sha256"] == reference["top10_sha256"] and full["metrics"] == reference["results"],
            "Full catalog disagrees with scalar baseline")


def check_scale(report, trials, dev_ids, expected_count):
    """Rebuild the work, byte and recall table from the raw top-ten offsets."""
    n, d, k = report["vector_count"], report["width"], report["ivf_clusters"]
    require(n == expected_count and d == 384 and k == 256, "Wrong vector profile")
    require(report["seed"] == 20260605, "Wrong index training seed")
    require([row["query_id"] for row in trials] == dev_ids and len(trials) == report["questions"]
            and all(key.startswith("tot23-dev-") for key in dev_ids), "Index tests need the same development set")
    g = report["geometry"]
    width, blocks, centers = g["dimensions"], g["subspaces"], g["centroids_per_subspace"]
    require(blocks == 32 and centers == 256 and width % blocks == 0 and
            g["min_dimensions"] <= width <= d and .95 <= g["variance"] <= 1, "Invalid PCA profile")
    exact = n * d * 4
    ivf = 4 * k * (d + 1) + 8 * (n + k + 1)
    pq = n * blocks + 4 * (d + width * (d + centers))
    expected = dict(exact=exact, int8=n * (d + 4), pq=pq, ivfpq_16=ivf + pq,
                    ivfpq_16_rescore=exact + ivf + pq)
    expected.update({f"ivf_{probe}": exact + ivf for probe in (1, 4, 16, 64)})
    require(expected.keys() == report["results"].keys(), "Different scale methods")
    for row in trials:
        runs = row["runs"]
        require(runs.keys() == expected.keys(), "Missing scale observation")
        for key, (positions, work, time) in runs.items():
            require(len(positions) == len(set(positions)) == min(10, work) and
                    all(type(i) is int and 0 <= i < n for i in positions), "Invalid vector offsets")
            require(type(time) is int and time > 0 and type(work) is int and 0 < work <= n, "Invalid timing")
            if not key.startswith("ivf"):
                require(work == n, "Full scan must cover every row")
        require(runs["ivfpq_16"][1] == runs["ivfpq_16_rescore"][1] == runs["ivf_16"][1],
                "Different inverted lists")
    for method, size in expected.items():
        stats = report["results"][method]
        require(size == stats["vector_index_bytes"], f"Index byte count changed for {method}")
        values = [r["runs"][method] for r in trials]
        recalls = [len(set(v[0]) & set(r["runs"]["exact"][0])) / 10 for v, r in zip(values, trials)]
        close(stats["recall_at_10"], mean(recalls), method + " recall")
        close(stats["mean_scanned"], mean(v[1] for v in values), method + " cost")
        timings = sorted(v[2] for v in values)
        for p in (50, 95):
            close(stats[f"p{p}_ms"], timings[ceil(len(values)*p/100)-1]/1e6, method + " latency")
    print(f"Scale · {n:,} vectors · {len(trials)} queries · work, memory, timing and recall verified")


def reference_path(path):
    original = path / "reference-model.json"
    if not original.exists():
        return path / "model.json"
    require(file_digest(original) == file_digest(Path("experiments/defense/model.json")), "Changed frozen V1")
    return original


def audit_movies(path, corpus, test, *, bootstrap=False):
    from .tot24 import DEMO, TRAILERS
    config = read(path / "movie-model.json")
    cohort = read(path / "movie-cohort.json")
    dev = read(path / "movie-dev.json")
    require(config["release_id"] == corpus["release_id"], "Wrong V2 release")
    require(cohort["model_sha256"] == file_digest(path / "movie-model.json"), "Changed V2 weights")
    require(cohort["reference_sha256"] == file_digest(reference_path(path)), "Changed reference model")
    require(config["fit"] == ["tot23-train", "tot23-dev"] and config["selection"] == "tot23-test",
            "V2 development set must be the previously explored test set")
    development = list(read_rows(path / "movie-dev-ranks.jsonl"))
    require([(r["query_id"], r["correct"]) for r in development] ==
            [(r["query_id"], r["correct"]) for r in test], "V2 tuning data differ")
    check_table(development, dev, label="TREC 2023 reused for development")
    candidates = ["movie_ltr", "no_prior", "balanced", "rank_fusion"]
    require(config["candidates"] == candidates, "Candidate list changed")
    selected = max(candidates, key=lambda m: dev["results"][m]["ndcg_at_10"])
    require(config["selected"] == selected, "V2 selection differs from the predeclared rule")
    for model in config["models"].values():
        require(min(model["weights"]) >= 0 and sum(model["weights"]) > 0
                and len(model["features"]) == len(model["weights"]), "Invalid monotone coefficients")
    controls = {r["target_id"] for r in read(TRAILERS)} | DEMO
    prior = set(cohort["prior"])
    require({r["correct"] for r in test} <= prior, "Missing prior topics")
    require(cohort["origins"] == dict(Movie=150, Person=150, Landmark=150, real=150), "Origin counts changed")
    seen, groups = set(), []
    for group in ("real", "synthetic"):
        report = read(path / f"movie-{group}.json")
        rows = list(read_rows(path / f"movie-{group}-ranks.jsonl"))
        count = cohort["counts"][group]
        require(len(rows) == count["covered"] and len(report["missing"]) == count["missing"]
                and len(rows) + len(report["missing"]) == report["all_questions"] == count["independent"],
                "V2 coverage changed")
        all_rows = rows + report["missing"]
        keys = {r["query_id"] for r in all_rows}
        require(len(keys) == len(all_rows) and not seen & keys, "Duplicate 2024 questions")
        seen.update(keys)
        require(not {r["correct"] for r in all_rows} & (prior | controls), "Movie included in earlier evaluation")
        groups.append({r["correct"] for r in rows})
        require(len(groups[-1]) == report["distinct_targets"], "Target count mismatch")
        require(report["selected"] == selected, "Test-specific model selection")
        check_table(rows, report, label=f"TREC 2024 {group}", bootstrap=bootstrap)
        for method, result in report["results"].items():
            close(result["hit_at_1"] * len(rows) / len(all_rows), report["hit1_all"][method], "Coverage")
        require(report["latency"]["exact_top3_matches"] == len(rows), "Incomplete serving replay")
    require(len(groups[0] & groups[1]) == cohort["common_covered_ids"] == 0, "Control cohorts overlap")
    info = read(path / "movie-transfer.json")
    for language, results in info["results"].items():
        values = [r for r in info["per_query"] if r["language"] == language]
        require(len(values) == info["queries"] == 20, "Incomplete paraphrase check")
        for k in (1, 3, 10):
            close(mean(r["correct"] in r["ids"][:k] for r in values), results[f"hit_at_{k}"], language)


def audit_video(path, *, gallery=False, generation=1):
    from .trailer_media import SOURCES, SHA256
    from .trailer_metrics import summarize
    from .gallery_metrics import metrics
    key = "gallery" if gallery else ("video" if generation == 1 else f"video-v{generation}")
    records = read(SOURCES)
    report = read(path / (key+".json"))
    rows = list(read_rows(path / (key+"-ranks.jsonl")))
    config = report if gallery else report["config"]
    require(config["manifest_sha256"] == file_digest(SOURCES) and len(records) == 29, "Changed video manifest")
    if not gallery:
        require(config["movie_hashes_sha256"] == file_digest(SHA256), "Changed video source hashes")
        model = reference_path(path)
        if generation in (2, 3):
            prefix = "movie" if generation == 2 else "third"
            name = prefix + "-model.json"
            model = path / ("reference-" + name)
            if model.exists():
                require(file_digest(model) == file_digest(Path("experiments/defense") / name),
                        "Changed frozen video ranker")
            else:
                model = path / name
            require(config["method"] == read(model)["selected"] and config["generation"] == generation,
                    "Wrong video transfer checkpoint")
            original = list(read_rows(path / "video-ranks.jsonl"))
            for base, obs in aligned(original, rows):
                shared = {k for k in base if k not in ("time_ns", "predictions")}
                require(all(base[k] == obs[k] for k in shared), "Changed video inputs")
                require(all(base["time_ns"][k] == obs["time_ns"][k] for k in ("decode", "transcribe", "frames"))
                        and base["predictions"]["frames"] == obs["predictions"]["frames"],
                        "CLIP, decoding or speech was not shared")
        require(config["model_sha256"] == file_digest(model), "Changed video text model")
    for row, source in aligned(rows, records):
        require(all(row[k] == source[k] for k in ("file_id", "target_id", "covered")), "Different trailer")
        if gallery:
            require(row["frame_count"] == 12, "Invalid frame count")
            bounds = report["thresholds"]
            for name in ("verification", "negative"):
                entry = row[name]
                accepted = entry["margin"] >= bounds["margin"] and entry["support"] >= bounds["min_hits"]
                ids = row["orders"]["verified"] if name == "verification" else row["leave_out"]
                require(ids == ([entry["winner"]] if accepted else []), "Decision differs from thresholds")
            require(row["orders"]["same_dual"][0] == row["verification"]["winner"], "Gallery leader changed")
        else:
            require(source["start_ms"] == row["start_ms"] and len(row["frame_delays_ms"]) == 12
                    and all(0 <= v < 500 for v in row["frame_delays_ms"])
                    and row["audio_samples"] == 12 * 16000, "Incomplete media input")
            t = row["time_ns"]
            require(t["speech"] == t["speech_search"] + t["transcribe"] and
                    t["rrf"] == t["speech"] + t["frames"] + t["fusion"] and
                    t["consensus"] == t["speech"] + t["frames"] + t["agreement"], "Bad stage arithmetic")
            scores = defaultdict(float)
            ranks = row["predictions"]
            for name in ("speech", "frames"):
                for pos, work in enumerate(ranks[name], 1):
                    scores[work] += 1 / (60 + pos)
            require(sorted(scores, key=lambda w: (-scores[w], w))[:10] == ranks["rrf"], "RRF differs")
            agreed = ranks["speech"][:1] if ranks["speech"][:1] == ranks["frames"][:1] else []
            require(agreed == ranks["consensus"], "Consensus differs")
    computed = metrics(rows) if gallery else summarize(rows)
    require(all(report[k] == v for k, v in computed.items()), "Video table differs from per-query evidence")
    if gallery and "controls" in report:
        from .gallery_controls import verify
        verify(report["controls"], report["thresholds"])
        for name, result in report["controls"]["results"].items():
            print(f"New {name} controls · false confirmations {result['false_final']}/{result['outside']}, "
                  f"any prefix {result['false_any']}, other encodes {result['correct_final']}/{result['alternate']}")
    print(f"\n{key} · {len(rows)} clips · {report['absent']} outside catalog")
    for method, stats in computed["results"].items():
        print(f"{method:20s} top1 {stats['correct1']:2d}  top3 {stats['correct3']:2d}  "
              f"accepted {stats['accepted']:2d}  false accepts {stats['false_accepts']}")


def audit(path, *, msrd_only=False, bootstrap=False):
    hashes = read(path / "hashes.json")
    actual = {p.name for p in path.iterdir() if p.suffix in (".json", ".jsonl") and p.name != "hashes.json"}
    require(set(hashes) == actual, "Unlisted or missing evidence files")
    for name, digest in hashes.items():
        require(Path(name).name == name and file_digest(path / name) == digest, f"Changed file {name}")
    base = read(path / "baseline.json") if "baseline.json" in hashes else None
    votes = {}
    raw = list(read_rows(path / "msrd-votes.jsonl"))
    for q in raw:
        require(q["query_id"] not in votes and len(q["votes"]) >= 10, "Invalid MSRD group")
        for pair in q["votes"].values():
            require(len(pair) == 2 and all(type(x) is int and x in (0, 1) for x in pair), "Invalid votes")
        votes[q["query_id"]] = {movie: sum(pair) for movie, pair in q["votes"].items()}
    require(len(votes) >= 20, "Too few MSRD intents")
    for tag in ("int8", "fp32"):
        stats = path / f"msrd-{tag}.json"
        if tag == "fp32" and not stats.exists():
            continue
        report = read(stats)
        grade_counts = Counter(str(grade) for pool in votes.values() for grade in pool.values())
        require(grade_counts == report["grades"], "Vote counts changed")
        require(sum(grade_counts.values()) == report["fully_judged"], "Unmatched MSRD total")
        rows = list(read_rows(path / f"msrd-{tag}-ranks.jsonl"))
        check_table(rows, report, votes=votes, label=f"MSRD · {tag}", bootstrap=bootstrap)
        check_voters(rows, raw, report, bootstrap=bootstrap)
        if base:
            check_baseline(rows, report, base["msrd"], "rankings")
    if not msrd_only:
        report = read(path / "trec.json")
        corpus = read(path / "corpus.json")
        require(corpus["distinct_casefolded_texts"] >= 500_000, "Insufficient scene count")
        dev, test = [list(read_rows(path / f"{part}-ranks.jsonl")) for part in ("dev", "test")]
        require(not {r["correct"] for r in dev} & {r["correct"] for r in test}, "Overlapping movies")
        check_table(dev, report["dev"], label="TREC dev")
        if "disjoint.json" in hashes:
            from .disjoint import audit as check_disjoint
            check_disjoint(path, dev)
        qids = check_table(test, report["test"], label="TREC test", bootstrap=bootstrap)
        for prefix in ("", "fp32-", "movie-", "third-"):
            table = path / (prefix + "scale.json")
            if table.exists() and "trial_schema" in read(table):
                trials = list(read_rows(path / (prefix + "scale-queries.jsonl")))
                count = (read(path / "third-resources.json")["bge"]["rows"] if prefix == "third-" else
                         read(path / "movie-resources.json")["e5"]["rows"]
                         if prefix == "movie-" else corpus["documents"])
                check_scale(read(table), trials, [r["query_id"] for r in dev], count)
        if base:
            require(base["release_id"] == corpus["release_id"], "Wrong BM25 release")
            check_baseline(dev, report["dev"], base["dev"], "top10")
            check_baseline(test, report["test"], base["test"], "top10")
            print("Standalone BM25 and benchmark agree at every position on MSRD, development and test.")
        best = max(("rrf", "four_rrf", "ltr", "cross"), key=lambda k: report["dev"]["results"][k]["ndcg_at_10"])
        require(best == report["test"]["selected"] == read(path / "model.json")["selected"], "Wrong dev model")
        require(read(path / "model.json") == report["model"], "Different live and benchmark weights")
        require(len(qids) == report["split"]["test"]["covered"], "Coverage count changed")
        for method, stats in report["test"]["results"].items():
            close(stats["hit_at_1"] * len(qids) / report["test"]["all_questions"],
                  report["test"]["hit1_all"][method], "Coverage-adjusted Hit@1")
        pool = list(read_rows(path / "pool-order.jsonl"))
        require(len({r["query_id"] for r in pool}) == len(pool) >= 20, "Incomplete pool")
        require(all(r["query_id"] in qids for r in pool), "Unknown pool topic")
        pairs = sum(len(set().union(*q["rankings"].values())) for q in pool)
        require(pairs == report["test"]["pool"]["pairs"], "Pool count changed")
        if "passage-ai.json" in hashes:
            from .review_pack import ai_review
            ai = json.loads(json.dumps(ai_review(path)))
            require(ai == read(path / "passage-ai.json"), "AI passage review does not match the submitted file")
            print(f"Passage AI review, separate from human labels · {ai['questions']} questions, "
                  f"{ai['pairs']} pairs, delta={ai['paired_final_vs_bm25']['delta']:+.4f}, "
                  f"p={ai['paired_final_vs_bm25']['p_value']:.4f}")
        if (path / "fp32-trec.json").exists():
            other = read(path / "fp32-trec.json")
            for name in ("dev", "test"):
                orders = list(read_rows(path / f"fp32-{name}-ranks.jsonl"))
                reference = dev if name == "dev" else test
                require([(r["query_id"], r["correct"]) for r in reference] ==
                        [(r["query_id"], r["correct"]) for r in orders], "Precision splits differ")
                check_table(orders, other[name], label=f"FP32 TREC {name}", bootstrap=bootstrap)
                if base:
                    check_baseline(orders, other[name], base[name], "top10")
            chosen = max(("rrf", "four_rrf", "ltr", "cross"), key=lambda k: other["dev"]["results"][k]["ndcg_at_10"])
            require(chosen == other["test"]["selected"] == read(path / "fp32-model.json")["selected"],
                    "Wrong FP32 dev model")
            fixed = read(path / "fp32-fixed-precision.json")
            require(fixed["fixed_selection"] == best, "Different selection for precision ablation")
            comparison = []
            for fresh, low in aligned(read_rows(path / "fp32-fixed-ranks.jsonl"), test):
                require(fresh["query_id"] == low["query_id"], "Mismatch in precision ablation")
                ids = {"int8": low["top10"][best], "fp32": fresh["fp32"]}
                target = low["correct"]
                ranks = {k: v.index(target)+1 if target in v else None for k, v in ids.items()}
                comparison.append(dict(query_id=fresh["query_id"], correct=target, ranks=ranks, top10=ids))
            check_table(comparison, {**fixed, "questions": len(test)}, label="Fixed ranker", bootstrap=bootstrap)
        if "movie-model.json" in hashes:
            audit_movies(path, corpus, test, bootstrap=bootstrap)
        if "third-model.json" in hashes:
            from .audit_third import audit_third
            audit_third(path, corpus, bootstrap=bootstrap)
        if "video.json" in hashes:
            audit_video(path)
            if "video-v2.json" in hashes or "video-v3.json" in hashes:
                for generation in (2, 3):
                    audit_video(path, generation=generation)
        if "gallery.json" in hashes:
            audit_video(path, gallery=True)
        if "extension-replay.json" in hashes:
            from .audit_server import audit_server
            audit_server(path)
        if path.resolve() == Path("experiments/defense").resolve():
            check_catalog_sizes(read(Path("experiments/catalog-scale.json")), read(path / "baseline.json")["dev"])
            print("Catalog scaling · three sizes, latency percentiles and full ranking verified")
            from .audit_diagnostics import audit as check_diagnostics
            extra = check_diagnostics()
            print(f"Additional checks · {extra['compression']['questions']} film rankings, "
                  f"{extra['montage']['extension_id_and_frame_agree']} matching clip decisions, "
                  f"{extra['decoder']['one']['unequal']} unequal VP8 inputs on one thread.")
    if bootstrap:
        print("Recomputed 95% bootstrap intervals for paired ranking tests.")
    print("\nOK · snapshot hashes, ranking metrics and primary paired tests. No models or network used.")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, default=Path("experiments/defense"))
    parser.add_argument("--msrd-only", action="store_true")
    parser.add_argument("--bootstrap", action="store_true", help="Also resample intervals, requires NumPy")
    args = parser.parse_args(argv)
    if args.bootstrap:
        try:
            import numpy  # noqa: F401
        except ImportError:
            parser.error("Use the project's virtual environment with NumPy for --bootstrap, or omit this option.")
    audit(args.directory, msrd_only=args.msrd_only, bootstrap=args.bootstrap)


if __name__ == "__main__":
    main()
