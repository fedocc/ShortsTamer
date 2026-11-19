"""Select runtime-screened Russian subtitles and preserve their complete text."""

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
import gzip
import hashlib
import io
import json
from pathlib import Path
import re
import time
import unicodedata
import urllib.error
import xml.etree.ElementTree as ET
from zoneinfo import ZoneInfo

import audit_opensubtitles as opus


POLICY = {
    "allowed_title_types": ["movie", "tvMovie", "tvEpisode", "short", "tvShort"],
    "minimum_end_runtime_ratio": 0.90,
    "maximum_end_runtime_ratio": 1.15,
    "maximum_start_ms": 180000,
    "maximum_start_runtime_ratio": 0.08,
    "minimum_timed_sentence_ratio": 0.95,
    "minimum_cyrillic_letter_ratio": 0.60,
    "minimum_words_per_runtime_minute": 12,
    "minimum_occupied_runtime_bins": 13,
    "runtime_bins": 20,
}


def normalize(text):
    folded = unicodedata.normalize("NFKC", text).casefold().replace("ё", "е")
    return " ".join(re.findall(r"[^\W_]+", folded))


def parse_time(value):
    match = re.fullmatch(r"\s*(\d{1,3}):(\d{1,2}):(\d{1,2})(?:[,.](\d{1,3}))?\s*", value)
    if match is None:
        return None
    hours, minutes, seconds = map(int, match.group(1, 2, 3))
    if minutes >= 60 or seconds >= 60:
        return None
    fraction = (match.group(4) or "0").ljust(3, "0")
    return ((hours * 60 + minutes) * 60 + seconds) * 1000 + int(fraction)


def parse_document(payload):
    root = ET.fromstring(payload)
    sentences = []
    spans = []
    pending = set()
    incomplete = set()
    shared = set()
    current_start = None
    for element in root.findall("s"):
        text = " ".join(" ".join(element.itertext()).split())
        ordinal = len(sentences) if text else None
        if ordinal is not None:
            sentences.append({"ordinal": ordinal, "source_sentence_id": element.get("id"), "text": text})
            spans.append([])
        if ordinal is not None and any(character.isalnum() for character in element.text or ""):
            pending.add(ordinal)
        for child in element:
            if child.tag == "time":
                marker = child.get("id", "")
                point = parse_time(child.get("value", ""))
                if marker.endswith("S"):
                    incomplete.update(pending)
                    pending.clear()
                    current_start = point
                elif marker.endswith("E"):
                    if current_start is not None and point is not None and current_start < point:
                        for owner in pending:
                            spans[owner].append((current_start, point))
                        if len(pending) > 1:
                            shared.update(pending)
                    else:
                        incomplete.update(pending)
                    pending.clear()
                    current_start = None
            elif ordinal is not None and any(character.isalnum() for character in "".join(child.itertext())):
                pending.add(ordinal)
            if ordinal is not None and any(character.isalnum() for character in child.tail or ""):
                pending.add(ordinal)
    incomplete.update(pending)
    for sentence, intervals in zip(sentences, spans):
        ordinal = sentence["ordinal"]
        if intervals:
            status = "shared" if ordinal in shared else "explicit"
            if ordinal in incomplete:
                status = "partial"
            sentence.update(
                start_ms=min(interval[0] for interval in intervals),
                end_ms=max(interval[1] for interval in intervals), timing_status=status,
            )
        else:
            sentence.update(start_ms=None, end_ms=None, timing_status="missing")
    return root.findtext("meta/subtitle/language"), sentences


def assess_variant(entry, language, sentences, reference):
    runtime = reference.get("runtime_minutes")
    result = {"path": entry["name"], "sentence_count": len(sentences), "reasons": []}
    if language != "Russian":
        result["reasons"].append("language_metadata_not_russian")
    if runtime is None or runtime <= 0:
        result["reasons"].append("reference_runtime_missing")
        return result
    if not sentences:
        result["reasons"].append("empty_document")
        return result
    text = " ".join(sentence["text"] for sentence in sentences)
    letters = [character for character in text.casefold() if character.isalpha()]
    cyrillic = sum("а" <= character <= "я" or character == "ё" for character in letters)
    ratio = cyrillic / len(letters) if letters else 0
    word_count = len(normalize(text).split())
    timed = [sentence for sentence in sentences if sentence["timing_status"] in {"explicit", "shared"}]
    result.update(
        word_count=word_count, cyrillic_letter_ratio=round(ratio, 5),
        timed_sentences=len(timed), untimed_sentences=len(sentences) - len(timed),
        source_text_sha256=hashlib.sha256("\n".join(sentence["text"] for sentence in sentences).encode()).hexdigest(),
    )
    if ratio < POLICY["minimum_cyrillic_letter_ratio"]:
        result["reasons"].append("insufficient_russian_text")
    if word_count < runtime * POLICY["minimum_words_per_runtime_minute"]:
        result["reasons"].append("sparse_text_for_runtime")
    if len(timed) / len(sentences) < POLICY["minimum_timed_sentence_ratio"]:
        result["reasons"].append("too_many_untimed_sentences")
    if not timed:
        result["reasons"].append("no_valid_timestamps")
        return result
    first = min(sentence["start_ms"] for sentence in timed)
    last = max(sentence["end_ms"] for sentence in timed)
    runtime_ms = runtime * 60000
    occupied = set()
    for sentence in timed:
        midpoint = (sentence["start_ms"] + sentence["end_ms"]) / 2
        position = int(midpoint / runtime_ms * POLICY["runtime_bins"])
        if 0 <= position < POLICY["runtime_bins"]:
            occupied.add(position)
    result.update(
        first_ms=first, last_ms=last, runtime_minutes=runtime,
        end_runtime_ratio=round(last / runtime_ms, 5), occupied_runtime_bins=len(occupied),
    )
    maximum_start = min(POLICY["maximum_start_ms"], runtime_ms * POLICY["maximum_start_runtime_ratio"])
    if first > maximum_start:
        result["reasons"].append("late_start")
    if last < runtime_ms * POLICY["minimum_end_runtime_ratio"]:
        result["reasons"].append("early_end")
    if last > runtime_ms * POLICY["maximum_end_runtime_ratio"]:
        result["reasons"].append("runtime_version_mismatch")
    if len(occupied) < POLICY["minimum_occupied_runtime_bins"]:
        result["reasons"].append("sparse_temporal_distribution")
    return result


def make_windows(sentences, window_size=8, stride=4):
    if not 1 <= stride <= window_size:
        raise ValueError("Window stride must be positive and no larger than window size")
    for start in range(0, len(sentences), stride):
        end = min(start + window_size, len(sentences))
        window = sentences[start:end]
        timed = [sentence for sentence in window if sentence["start_ms"] is not None]
        text = " ".join(sentence["text"] for sentence in window)
        yield {
            "sentence_start": start, "sentence_end": end,
            "start_ms": min(sentence["start_ms"] for sentence in timed) if timed else None,
            "end_ms": max(sentence["end_ms"] for sentence in timed) if timed else None,
            "has_untimed_sentences": any(sentence["timing_status"] in {"missing", "partial"} for sentence in window),
            "text": text,
            "normalized_sha256": hashlib.sha256(normalize(text).encode()).hexdigest(),
        }
        if end == len(sentences):
            break


def inspect_variant(entry, metadata, cache, reference):
    try:
        language, sentences = parse_document(opus.read_member(entry, metadata, cache))
        return assess_variant(entry, language, sentences, reference)
    except (ValueError, KeyError, ET.ParseError, urllib.error.URLError, OSError) as error:
        return {"path": entry["name"], "reasons": ["unreadable_document"], "error": str(error)}


def gzip_text(path):
    return io.TextIOWrapper(gzip.GzipFile(filename=str(path), mode="wb", mtime=0), encoding="utf-8", newline="\n")


def choose_variant(identifier, passed, entries, overrides):
    override = overrides.get(identifier)
    if override is None:
        best = max(passed, key=lambda item: (item["word_count"], item["timed_sentences"], item["path"]))
    else:
        matches = [item for item in passed if item["path"] == override["source_path"]]
        if len(matches) != 1:
            raise ValueError(f"Reviewed variant is unavailable or failed screening for {identifier}")
        best = matches[0]
        if best["source_text_sha256"] != override["source_text_sha256"]:
            raise ValueError(f"Reviewed text checksum changed for {identifier}")
    entry = next(item for item in entries if item["name"] == best["path"])
    if override is not None and entry["crc32"] != override["source_crc32"]:
        raise ValueError(f"Reviewed source checksum changed for {identifier}")
    return best, entry


def build(args):
    args.output.mkdir(parents=True, exist_ok=True)
    if (args.output / "summary.json").exists():
        raise ValueError("Output directory already has a completed corpus; choose another directory")
    metadata, inventory = opus.load_inventory(args.cache)
    references = json.loads(args.references.read_text(encoding="utf-8"))
    titles = references["titles"]
    candidate_manifest = json.loads(args.selection.read_text(encoding="utf-8"))
    candidate_ids = candidate_manifest["imdb_ids"]
    if len(candidate_ids) != len(set(candidate_ids)):
        raise ValueError("Repeated candidate media IDs")
    curation_path = getattr(args, "curation", None)
    if curation_path is None and candidate_manifest.get("curation_manifest"):
        curation_path = args.selection.parent / candidate_manifest["curation_manifest"]
    curation = json.loads(curation_path.read_text(encoding="utf-8")) if curation_path else {}
    overrides = {item["imdb_id"]: item for item in curation.get("overrides", [])}
    if len(overrides) != len(curation.get("overrides", [])) or not set(overrides) <= set(candidate_ids):
        raise ValueError("Duplicate or out-of-scope reviewed media IDs")
    excluded = {item["source_path"] for item in curation.get("excluded_variants", [])}
    if curation_path:
        (args.output / "curation.json").write_bytes(curation_path.read_bytes())
    by_id = defaultdict(list)
    for entry in inventory:
        identifier = "tt" + opus.media_key(entry).split("_")[0].zfill(7)
        by_id[identifier].append(entry)
    candidates = []
    rejected = []
    for identifier in candidate_ids:
        reference = titles.get(identifier)
        reason = None
        if reference is None:
            reason = "reference_title_missing"
        elif reference["title_type"] not in POLICY["allowed_title_types"]:
            reason = "unsupported_title_type"
        elif not reference.get("runtime_minutes"):
            reason = "reference_runtime_missing"
        elif reference["title_type"] == "tvEpisode" and not reference.get("series_imdb_id"):
            reason = "reference_series_missing"
        elif identifier not in by_id:
            reason = "subtitles_missing"
        if reason:
            if identifier in overrides:
                raise ValueError(f"Reviewed media failed reference checks: {identifier}, {reason}")
            rejected.append({"imdb_id": identifier, "reason": reason})
        else:
            candidates.append(identifier)
    candidates.sort(key=lambda identifier: min(entry["offset"] for entry in by_id[identifier]))
    fragment_count = 0
    sentence_count = 0
    unique_texts = set()
    selected = []
    variant_rejections = Counter()
    started = time.monotonic()
    print(f"Candidate works: {len(candidate_ids)}, with usable references: {len(candidates)}", flush=True)
    with (
        gzip_text(args.output / "fragments.jsonl.gz") as fragments_output,
        gzip_text(args.output / "sentences.jsonl.gz") as sentences_output,
        (args.output / "variant-assessments.jsonl").open("w", encoding="utf-8") as assessments_output,
        (args.output / "selection.jsonl").open("w", encoding="utf-8") as selection_output,
        ThreadPoolExecutor(max_workers=args.workers) as pool,
    ):
        for batch_start in range(0, len(candidates), 100):
            batch = candidates[batch_start:batch_start + 100]
            variants = [entry for identifier in batch for entry in by_id[identifier]]
            opus.warm_batch(variants, metadata, args.cache, pool)
            for identifier in batch:
                reference = titles[identifier]
                entries = sorted(by_id[identifier], key=lambda entry: entry["name"])
                assessments = list(pool.map(
                    lambda entry: inspect_variant(entry, metadata, args.cache, reference), entries
                ))
                passed = []
                for assessment in assessments:
                    if assessment["path"] in excluded:
                        assessment["reasons"].append("reviewed_mislabeled_variant")
                    assessments_output.write(json.dumps({"imdb_id": identifier, **assessment}, ensure_ascii=False) + "\n")
                    variant_rejections.update(assessment["reasons"])
                    if not assessment["reasons"]:
                        passed.append(assessment)
                if not passed:
                    if identifier in overrides:
                        raise ValueError(f"No usable reviewed variant for {identifier}")
                    rejected.append({"imdb_id": identifier, "reason": "no_runtime_screened_variant"})
                    continue
                best, entry = choose_variant(identifier, passed, entries, overrides)
                language, sentences = parse_document(opus.read_member(entry, metadata, args.cache))
                series = titles.get(reference.get("series_imdb_id"), {})
                selection = {
                    **reference, "series_title": series.get("title"), "language": "ru",
                    "source": "OPUS/OpenSubtitles/v2024/raw/ru",
                    "source_path": entry["name"], "subtitle_variant_id": Path(entry["name"]).stem,
                    "source_crc32": entry["crc32"], "source_bytes": entry["size"],
                    "assessment": best, "variant_count": len(entries),
                    "passed_variant_count": len(passed),
                    "selection_status": "runtime_screened",
                    "selection_method": "reviewed_override" if identifier in overrides else "maximum_words_after_screening",
                }
                common = {
                    "media_id": identifier, "language": "ru", "title": reference["title"],
                    "title_type": reference["title_type"], "year": reference["year"],
                    "series_imdb_id": reference.get("series_imdb_id"),
                    "series_title": series.get("title"),
                    "season": reference.get("season"), "episode": reference.get("episode"),
                    "subtitle_variant_id": selection["subtitle_variant_id"],
                    "source_path": entry["name"],
                }
                for sentence in sentences:
                    sentences_output.write(json.dumps({**common, **sentence}, ensure_ascii=False) + "\n")
                work_fragments = 0
                for window in make_windows(sentences, args.window_size, args.stride):
                    record = {
                        **common, **window,
                        "document_id": f"{identifier}:{selection['subtitle_variant_id']}:{window['sentence_start']}:{window['sentence_end']}",
                    }
                    fragments_output.write(json.dumps(record, ensure_ascii=False) + "\n")
                    unique_texts.add(window["normalized_sha256"])
                    work_fragments += 1
                selection.update(fragment_count=work_fragments)
                selection_output.write(json.dumps(selection, ensure_ascii=False) + "\n")
                selected.append(selection)
                fragment_count += work_fragments
                sentence_count += len(sentences)
            print(f"Processed {min(batch_start + 100, len(candidates))}/{len(candidates)} works; selected {len(selected)}, windows {fragment_count}, unique texts {len(unique_texts)}", flush=True)
    (args.output / "rejected.jsonl").write_text("".join(json.dumps(item, ensure_ascii=False) + "\n" for item in rejected), encoding="utf-8")
    summary = {
        "created_at": datetime.now(ZoneInfo("Europe/Moscow")).isoformat(),
        "archive": metadata, "reference_sources": references["sources"],
        "candidate_selection_sha256": hashlib.sha256(args.selection.read_bytes()).hexdigest(),
        "curation_manifest_sha256": hashlib.sha256(curation_path.read_bytes()).hexdigest() if curation_path else None,
        "reviewed_media_ids": sorted(overrides),
        "policy": POLICY, "candidate_works": len(candidate_ids),
        "accepted_works": len(selected), "rejected_works": len(rejected),
        "accepted_title_types": dict(Counter(item["title_type"] for item in selected)),
        "rejection_reasons": dict(Counter(item["reason"] for item in rejected)),
        "variant_rejection_reasons": dict(variant_rejections),
        "source_sentences": sentence_count, "fragments": fragment_count,
        "unique_fragment_texts": len(unique_texts),
        "window": {"sentences": args.window_size, "stride": args.stride},
        "minimum_unique_texts": 500000, "target_reached": len(unique_texts) >= 500000,
        "elapsed_seconds": round(time.monotonic() - started, 2),
        "fragments_gzip_bytes": (args.output / "fragments.jsonl.gz").stat().st_size,
        "limitations": [
            "Runtime screening estimates subtitle completeness and cannot prove agreement with all spoken dialogue.",
            "All nonempty text in each selected XML is retained, including short, non-Russian and untimed sentences.",
            "Repeated texts retain their separate media occurrences; distinct text count is reported separately.",
            "Selected translation or cut may differ from the user's clip.",
        ],
    }
    temporary = args.output / "summary.json.tmp"
    temporary.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(args.output / "summary.json")
    print(json.dumps({key: summary[key] for key in ["accepted_works", "source_sentences", "fragments", "unique_fragment_texts", "target_reached"]}), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=Path("data/raw/opensubtitles-v2024-ru-audit"))
    parser.add_argument("--references", type=Path, default=Path("data/raw/imdb/2026-11-19/selected-titles.json"))
    parser.add_argument("--selection", type=Path, default=Path("data/manifests/ru-diverse-corpus-candidates-2026-11-19.json"))
    parser.add_argument("--curation", type=Path, help="Override the curation manifest referenced by the candidate manifest")
    parser.add_argument("--output", type=Path, default=Path("artifacts/opensubtitles-ru-diverse-v2"))
    parser.add_argument("--window-size", type=int, default=8)
    parser.add_argument("--stride", type=int, default=4)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    if not 1 <= args.stride <= args.window_size or args.workers < 1:
        parser.error("Use 1 <= stride <= window size and a positive worker count")
    build(args)


if __name__ == "__main__":
    main()
