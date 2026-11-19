"""Choose a seeded, year-balanced supplement of runtime-screened feature films."""

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path

import audit_opensubtitles as opus
from build_subtitle_corpus import inspect_variant


# Explicit editorial anchors, followed by a seeded sample rather than a popularity ranking.
ANCHORS = [
    "tt0054215", "tt0054331", "tt0054698", "tt0056111", "tt0056172",
    "tt0057012", "tt0059550", "tt0059578", "tt0060196", "tt0061418",
    "tt0062622", "tt0062759", "tt0066565", "tt0066921", "tt0068646",
    "tt0069293", "tt0070233", "tt0071562", "tt0073486", "tt0073195",
    "tt0075314", "tt0076759", "tt0077416", "tt0079944", "tt0078748",
]


def ranked_pool(titles, available_ids, base_ids, seed, pool_per_year, anchors=ANCHORS):
    pools = {}
    anchor_set = set(anchors)
    for year in range(1960, 1980):
        eligible = [identifier for identifier in available_ids - base_ids
                    if identifier in titles and titles[identifier]["title_type"] == "movie"
                    and titles[identifier].get("year") == year
                    and (titles[identifier].get("runtime_minutes") or 0) > 0]
        eligible.sort(key=lambda identifier: (
            identifier not in anchor_set,
            hashlib.sha256(f"{seed}:{year}:{identifier}".encode()).hexdigest(), identifier,
        ))
        pools[year] = eligible[:pool_per_year]
    return pools


def prepare(args):
    if args.output.exists() or (args.audit_output / "summary.json").exists():
        raise ValueError("Choose new manifest and audit output paths")
    args.audit_output.mkdir(parents=True, exist_ok=True)
    archive, inventory = opus.load_inventory(args.cache)
    references = json.loads(args.references.read_text())
    titles = references["titles"]
    base = json.loads(args.base.read_text())
    base_ids = set(base["imdb_ids"])
    by_id = defaultdict(list)
    for entry in inventory:
        by_id[opus.media_metadata(entry)["imdb_id"]].append(entry)
    pools = ranked_pool(titles, set(by_id), base_ids, args.seed, args.pool_per_year)
    pool_ids = {identifier for pool in pools.values() for identifier in pool}
    ordered = sorted(pool_ids, key=lambda identifier: min(entry["offset"] for entry in by_id[identifier]))
    passed = {}
    assessment_count = 0
    with (ThreadPoolExecutor(max_workers=args.workers) as workers,
          (args.audit_output / "variant-assessments.jsonl").open("w", encoding="utf-8") as log):
        for start in range(0, len(ordered), 50):
            batch = ordered[start:start + 50]
            entries = [entry for identifier in batch for entry in by_id[identifier]]
            opus.warm_batch(entries, archive, args.cache, workers)
            for identifier in batch:
                reference = titles[identifier]
                assessments = list(workers.map(
                    lambda entry: inspect_variant(entry, archive, args.cache, reference),
                    sorted(by_id[identifier], key=lambda entry: entry["name"]),
                ))
                for item in assessments:
                    log.write(json.dumps({"imdb_id": identifier, **item}, ensure_ascii=False) + "\n")
                assessment_count += len(assessments)
                eligible = [item for item in assessments if not item["reasons"]]
                if eligible:
                    passed[identifier] = max(eligible, key=lambda item: (item["word_count"], item["timed_sentences"], item["path"]))
            print(f"Supplement screening: {min(start + 50, len(ordered))}/{len(ordered)} films; {len(passed)} passed", flush=True)
    added = []
    for year, pool in pools.items():
        eligible = [identifier for identifier in pool if identifier in passed]
        if len(eligible) < args.per_year:
            raise ValueError(f"Insufficient screened films for {year}; expand the candidate pool")
        added.extend(eligible[:args.per_year])
    supplement = [{**titles[identifier], "source_path": passed[identifier]["path"],
                   "source_text_sha256": passed[identifier]["source_text_sha256"],
                   "editorial_anchor": identifier in ANCHORS} for identifier in added]
    curation = args.output.parent / "ru-episode-curation-2026-11-19.json"
    if not curation.exists():
        raise ValueError("Reviewed episode curation manifest is missing")
    result = {
        "description": f"Original candidates plus {args.per_year} screened feature films per release year, 1960-1979.",
        "base_candidates_sha256": hashlib.sha256(args.base.read_bytes()).hexdigest(),
        "curation_manifest": curation.name,
        "supplement": {"seed": args.seed, "per_year": args.per_year, "pool_per_year": args.pool_per_year,
                       "eligible_types": ["movie"], "year_range": [1960, 1979],
                       "editorial_anchor_ids": ANCHORS,
                       "pool_ids_by_year": {str(year): ids for year, ids in pools.items()},
                       "added": supplement},
        "imdb_ids": sorted(base_ids | set(added)),
    }
    summary = {"archive": archive, "reference_sources": references["sources"],
               "seed": args.seed, "screened_films": len(ordered), "screened_variants": assessment_count,
               "passing_films": len(passed), "added_films": len(added),
               "added_per_year": dict(sorted(Counter(titles[identifier]["year"] for identifier in added).items())),
               "added_editorial_anchors": sum(identifier in ANCHORS for identifier in added),
               "not_selected_anchor_ids": [identifier for identifier in ANCHORS if identifier not in added]}
    temporary = args.output.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(args.output)
    (args.audit_output / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, default=Path("data/manifests/ru-full-corpus-candidates-2026-11-19.json"))
    parser.add_argument("--references", type=Path, default=Path("data/raw/imdb/2026-11-19/selected-titles.json"))
    parser.add_argument("--cache", type=Path, default=Path("data/raw/opensubtitles-v2024-ru-audit"))
    parser.add_argument("--output", type=Path, default=Path("data/manifests/ru-diverse-corpus-candidates-2026-11-19.json"))
    parser.add_argument("--audit-output", type=Path, default=Path("artifacts/opensubtitles-ru-supplement-screening"))
    parser.add_argument("--seed", type=int, default=20261119)
    parser.add_argument("--per-year", type=int, default=10)
    parser.add_argument("--pool-per-year", type=int, default=20)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    if not 1 <= args.per_year <= args.pool_per_year or args.workers < 1:
        parser.error("Use 1 <= per-year <= pool-per-year and a positive worker count")
    prepare(args)
