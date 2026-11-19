"""Inspect a frozen corpus without implementing or measuring retrieval."""

import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
import gzip
import hashlib
from itertools import groupby
import json
from pathlib import Path
import random
import re
import sqlite3

from build_subtitle_corpus import normalize


SERVICE = re.compile(
    r"https?://|www\.|\b(?:субтитры|субтитров|субтитрами|субтитрование|"
    r"тайминг|opensubtitles|subscene|addic7ed|синхронизация|переводчик|редактор)\b",
    re.IGNORECASE,
)


def rows(path, digest=None):
    with gzip.open(path, "rb") as handle:
        for line in handle:
            if digest is not None:
                digest.update(line)
            yield json.loads(line)


def sources(path, digest=None):
    for media_id, group in groupby(rows(path, digest), key=lambda row: row["media_id"]):
        yield media_id, list(group)


def text_hash(text):
    return hashlib.sha256(text.encode()).digest()


def stats(values):
    values = sorted(values)
    if not values:
        return {"count": 0}
    return {
        "count": len(values), "min": values[0], "max": values[-1],
        **{f"p{percent}": values[round((len(values) - 1) * percent / 100)] for percent in (50, 95, 99)},
    }


def decade(year):
    return str(year // 10 * 10) if isinstance(year, int) else "unknown"


def audit(corpus, output, inventory=None, references=None, seed=20261119):
    if (output / "summary.json").exists():
        raise ValueError("Choose a new output directory for a new audit")
    output.mkdir(parents=True, exist_ok=True)
    database = output / "sentence-counts.sqlite"
    if database.exists():
        raise ValueError("An unfinished audit database exists; choose a new output directory")
    selected = [json.loads(line) for line in (corpus / "selection.jsonl").read_text().splitlines()]
    metadata = {row["imdb_id"]: row for row in selected}
    expected = json.loads((corpus / "validation.json").read_text())
    connection = sqlite3.connect(database)
    connection.execute("PRAGMA journal_mode=OFF")
    connection.execute("PRAGMA synchronous=OFF")
    connection.execute("PRAGMA cache_size=-65536")
    connection.execute("""CREATE TABLE phrase (
        hash BLOB PRIMARY KEY, words INTEGER, occurrences INTEGER,
        first_media TEXT, first_group TEXT, cross_media INTEGER, cross_group INTEGER
    ) WITHOUT ROWID""")
    insert = """INSERT INTO phrase VALUES (?, ?, 1, ?, ?, 0, 0)
        ON CONFLICT(hash) DO UPDATE SET
        occurrences = occurrences + 1,
        cross_media = cross_media OR first_media != excluded.first_media,
        cross_group = cross_group OR first_group != excluded.first_group"""
    sentence_digest = hashlib.sha256()
    sentence_counts = Counter()
    timing = Counter()
    review = []
    per_source = []
    full_hashes = defaultdict(list)
    disjoint_hashes = set()
    disjoint_count = 0
    samples = {3: [], 5: []}
    seen = set()
    for media_id, items in sources(corpus / "sentences.jsonl.gz", sentence_digest):
        if media_id in seen:
            raise ValueError("Source sentences are not grouped by media")
        seen.add(media_id)
        group_id = items[0].get("series_imdb_id") or media_id
        normalized = [normalize(item["text"]) for item in items]
        full_hashes[text_hash("\n".join(normalized))].append(media_id)
        for start in range(0, len(normalized), 4):
            text = " ".join(part for part in normalized[start:start + 4] if part)
            disjoint_count += 1
            disjoint_hashes.add(text_hash(text))
        connection.executemany(insert, (
            (text_hash(text), len(text.split()), media_id, group_id)
            for text in normalized if text
        ))
        source_counts = Counter()
        previous = None
        for item, text in zip(items, normalized):
            sentence_counts["total"] += 1
            if not text:
                sentence_counts["no_alphanumeric_words"] += 1
            if SERVICE.search(item["text"]):
                source_counts["service_marker_sentences"] += 1
                if len(review) < 200 and source_counts["service_marker_sentences"] <= 3:
                    review.append({"media_id": media_id, "ordinal": item["ordinal"], "text": item["text"]})
            letters = [char for char in text if char.isalpha()]
            if letters and sum("а" <= char <= "я" or char == "ё" for char in letters) / len(letters) < 0.5:
                source_counts["minority_cyrillic_sentences"] += 1
            if item["start_ms"] is None or item["end_ms"] is None:
                timing["untimed_sentences"] += 1
                previous = None
                continue
            if item["end_ms"] < item["start_ms"]:
                timing["negative_sentence_duration"] += 1
            if previous is not None:
                if item["start_ms"] < previous["start_ms"]:
                    source_counts["backward_start_transitions"] += 1
                gap = item["start_ms"] - previous["end_ms"]
                for seconds in (30, 60, 300):
                    if gap > seconds * 1000:
                        source_counts[f"gaps_over_{seconds}s"] += 1
            previous = item
        sentence_counts.update(source_counts)
        per_source.append({"media_id": media_id, **source_counts})
        for size in samples:
            if len(items) >= size:
                rng = random.Random(f"{seed}:{media_id}:{size}")
                start = rng.randrange(len(items) - size + 1)
                text = " ".join(part for part in normalized[start:start + size] if part)
                samples[size].append({"media_id": media_id, "group_id": group_id,
                                      "sentence_start": start, "hash": text_hash(text)})
        if len(seen) % 500 == 0:
            connection.commit()
            print(f"Sentence audit: {len(seen)} sources", flush=True)
    connection.commit()
    if seen != set(metadata) or sentence_digest.hexdigest() != expected["sentences_uncompressed_sha256"]:
        connection.close()
        raise ValueError("Corpus sentences do not match the validated snapshot")
    single = {
        "unique_normalized_texts": connection.execute("SELECT COUNT(*) FROM phrase").fetchone()[0],
        "ambiguous_across_media": connection.execute("SELECT COUNT(*) FROM phrase WHERE cross_media").fetchone()[0],
        "ambiguous_across_series_or_films": connection.execute("SELECT COUNT(*) FROM phrase WHERE cross_group").fetchone()[0],
        "occurrences_with_cross_media_match": connection.execute(
            "SELECT COALESCE(SUM(occurrences),0) FROM phrase WHERE cross_media"
        ).fetchone()[0],
        "word_length_groups": [],
    }
    for label, lower, upper in (("1", 1, 1), ("2-4", 2, 4), ("5-8", 5, 8), ("9-15", 9, 15), ("16+", 16, 1000000)):
        count, ambiguous, occurrences, affected = connection.execute(
            """SELECT COUNT(*), COALESCE(SUM(cross_media),0), COALESCE(SUM(occurrences),0),
            COALESCE(SUM(occurrences * cross_media),0) FROM phrase WHERE words BETWEEN ? AND ?""",
            (lower, upper),
        ).fetchone()
        single["word_length_groups"].append({"words": label, "unique_texts": count,
            "ambiguous_unique_texts": ambiguous, "occurrences": occurrences, "ambiguous_occurrences": affected})
    connection.close()
    match_counts = {size: {sample["hash"]: [0, set(), set()] for sample in subset}
                    for size, subset in samples.items()}
    for index, (media_id, items) in enumerate(sources(corpus / "sentences.jsonl.gz"), 1):
        normalized = [normalize(item["text"]) for item in items]
        group_id = items[0].get("series_imdb_id") or media_id
        for size, lookup in match_counts.items():
            for start in range(len(items) - size + 1):
                key = text_hash(" ".join(part for part in normalized[start:start + size] if part))
                if key in lookup:
                    entry = lookup[key]
                    entry[0] += 1
                    entry[1].add(media_id)
                    entry[2].add(group_id)
        if index % 1000 == 0:
            print(f"Multi-sentence ambiguity audit: {index} sources", flush=True)
    sample_results = {}
    for size, subset in samples.items():
        result = Counter(queries=len(subset))
        for sample in subset:
            occurrences, media, groups = match_counts[size][sample["hash"]]
            if sample["media_id"] not in media:
                raise ValueError("Sampled query is missing from its source")
            result["ambiguous_across_media"] += len(media) > 1
            result["ambiguous_across_series_or_films"] += len(groups) > 1
        sample_results[str(size)] = dict(result)
    fragment_digest = hashlib.sha256()
    fragments = Counter()
    fragment_hashes = {}
    lengths, durations = [], []
    for item in rows(corpus / "fragments.jsonl.gz", fragment_digest):
        fragments["total"] += 1
        words = len(normalize(item["text"]).split())
        lengths.append(words)
        fragments["under_5_words"] += words < 5
        fragments["over_200_words"] += words > 200
        fragments["service_marker"] += bool(SERVICE.search(item["text"]))
        fragments["has_untimed_sentences"] += item["has_untimed_sentences"]
        if item["start_ms"] is not None and item["end_ms"] is not None:
            duration = item["end_ms"] - item["start_ms"]
            durations.append(duration)
            for seconds in (60, 120, 300):
                fragments[f"over_{seconds}s"] += duration > seconds * 1000
        group_id = item.get("series_imdb_id") or item["media_id"]
        key = item["normalized_sha256"]
        if key in fragment_hashes:
            state = fragment_hashes[key]
            state[2] += 1
            state[3] |= state[0] != item["media_id"]
            state[4] |= state[1] != group_id
        else:
            fragment_hashes[key] = [item["media_id"], group_id, 1, False, False]
    if fragment_digest.hexdigest() != expected["fragments_uncompressed_sha256"]:
        raise ValueError("Corpus fragments do not match the validated snapshot")
    fragments.update(
        unique_texts=len(fragment_hashes),
        ambiguous_unique_texts=sum(state[3] for state in fragment_hashes.values()),
        ambiguous_occurrences=sum(state[2] for state in fragment_hashes.values() if state[3]),
        ambiguous_across_series_or_films=sum(state[4] for state in fragment_hashes.values()),
    )
    title_types, selected_decades = Counter(), Counter()
    series = {}
    for item in selected:
        title_types[item["title_type"]] += item["fragment_count"]
        selected_decades[decade(item.get("year"))] += 1
        group_id = item.get("series_imdb_id") or item["imdb_id"]
        if item["title_type"] == "tvEpisode":
            record = series.setdefault(group_id, {"series_imdb_id": group_id, "title": item.get("series_title"),
                                                   "episodes": 0, "fragments": 0})
            record["episodes"] += 1
            record["fragments"] += item["fragment_count"]
    top_series = sorted(series.values(), key=lambda row: (-row["fragments"], row["series_imdb_id"]))[:10]
    comparison = None
    if inventory is not None and references is not None:
        entries = json.loads(inventory.read_text())["entries"]
        titles = json.loads(references.read_text())["titles"]
        ids = {"tt" + entry["name"].split("/")[-2].split("_")[0].zfill(7) for entry in entries}
        available = [titles[key] for key in ids if key in titles and titles[key]["title_type"] in
                     {"movie", "tvMovie", "tvEpisode", "short", "tvShort"}]
        comparison = {"resolved_available_media": len(available),
            "available_decades": dict(sorted(Counter(decade(row.get("year")) for row in available).items())),
            "selected_decades": dict(sorted(selected_decades.items())),
            "available_types": dict(Counter(row["title_type"] for row in available))}
    result = {
        "created_at": datetime.now(timezone.utc).isoformat(), "seed": seed,
        "input_sentences_sha256": sentence_digest.hexdigest(),
        "input_fragments_sha256": fragment_digest.hexdigest(), "sources": len(selected),
        "input_selection_sha256": hashlib.sha256((corpus / "selection.jsonl").read_bytes()).hexdigest(),
        "single_sentences": {**sentence_counts, **timing, **single},
        "multi_sentence_sample": {"method": "one seeded uniformly positioned span per eligible media, for each length",
                                   "results": sample_results},
        "fragments": {**fragments, "words": stats(lengths), "duration_ms": stats(durations)},
        "disjoint_four_sentence_windows": {"occurrences": disjoint_count,
            "unique_normalized_texts": len(disjoint_hashes), "size": 4, "stride": 4,
            "tail_kept": True, "alternative_count_only_corpus_unchanged": True},
        "full_normalized_source_duplicates": [ids for ids in full_hashes.values() if len(ids) > 1],
        "fragment_title_types": dict(title_types), "series_count": len(series), "top_series": top_series,
        "top_10_series_fragment_share": sum(row["fragments"] for row in top_series) / fragments["total"],
        "population_comparison": comparison,
        "limitations": ["Exact normalized text ambiguity is not retrieval accuracy.",
            "Service markers are a heuristic that requires manual review.",
            "Multi-sentence queries come from indexed subtitles, not independent audio.",
            "Available population includes only resolved allowed IMDb types, without runtime screening."],
    }
    (output / "review-examples.jsonl").write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in review))
    (output / "source-quality.jsonl").write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in per_source))
    temp = output / "summary.json.tmp"
    temp.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    temp.replace(output / "summary.json")
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", type=Path, default=Path("artifacts/opensubtitles-ru-diverse-v2"))
    parser.add_argument("--output", type=Path, default=Path("artifacts/opensubtitles-ru-diverse-quality-v2"))
    parser.add_argument("--inventory", type=Path, default=Path("data/raw/opensubtitles-v2024-ru-audit/inventory.json"))
    parser.add_argument("--references", type=Path, default=Path("data/raw/imdb/2026-11-19/selected-titles.json"))
    parser.add_argument("--seed", type=int, default=20261119)
    args = parser.parse_args()
    audit(args.corpus, args.output, args.inventory, args.references, args.seed)
