"""Create a lossless annotated snapshot of the selected v2 subtitle corpus."""

import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
from itertools import groupby, zip_longest
import json
from pathlib import Path
import zlib

from build_subtitle_corpus import gzip_text, normalize
from subtitle_cleanup import POLICY, annotate_text, parse_timeline, timing
from validate_subtitle_corpus import records


def build(args):
    if args.output.exists():
        raise ValueError("Choose a new output directory; snapshots are immutable")
    base_summary = json.loads((args.base / "summary.json").read_text())
    base_validation = json.loads((args.base / "validation.json").read_text())
    selected = {row["imdb_id"]: row for row in map(json.loads, (args.base / "selection.jsonl").read_text().splitlines())}
    args.output.mkdir(parents=True)
    sentence_input_hash, fragment_input_hash = hashlib.sha256(), hashlib.sha256()
    sentence_groups = groupby(records(args.base / "sentences.jsonl.gz", sentence_input_hash), key=lambda row: row["media_id"])
    fragment_groups = groupby(records(args.base / "fragments.jsonl.gz", fragment_input_hash), key=lambda row: row["media_id"])
    counts, statuses, roles = Counter(), Counter(), Counter()
    unique_dialogue = set()
    unique_repairs = set()
    with (gzip_text(args.output / "sentences.jsonl.gz") as sentences_out,
          gzip_text(args.output / "fragments.jsonl.gz") as fragments_out,
          (args.output / "review.jsonl").open("w", encoding="utf-8") as review_out):
        for left, right in zip_longest(sentence_groups, fragment_groups):
            if left is None or right is None or left[0] != right[0]:
                raise ValueError("Base source groups differ")
            media_id = left[0]
            selection = selected[media_id]
            payload = (args.cache / (hashlib.sha256(selection["source_path"].encode()).hexdigest() + ".xml")).read_bytes()
            if len(payload) != selection["source_bytes"] or zlib.crc32(payload) != selection["source_crc32"]:
                raise ValueError(f"Source integrity check failed for {media_id}")
            old_sentences = list(left[1])
            annotations = parse_timeline(payload)
            if [row["text"] for row in old_sentences] != [row["text"] for row in annotations]:
                raise ValueError(f"Source text or order changed for {media_id}")
            annotate_text(annotations)
            enriched = []
            for old, extra in zip(old_sentences, annotations):
                spans = extra["time_spans"]
                item = {**old, **extra,
                        "source_timing": {key: old[key] for key in ("start_ms", "end_ms", "timing_status")},
                        **timing([extra])}
                # Retain the established status vocabulary for raw-text validation.
                item["timing_status"] = "partial" if extra["timing_incomplete"] and spans else "missing" if not spans else "explicit"
                sentences_out.write(json.dumps(item, ensure_ascii=False) + "\n")
                enriched.append(item)
                counts["sentences"] += 1
                roles[item["content_role"]] += 1
                counts["sentences_with_formatting_removed"] += any(span["kind"] == "formatting" for span in item["removed_spans"])
                counts["previously_missing_now_supported"] += old["start_ms"] is None and bool(spans) and not extra["timing_incomplete"]
                counts["still_missing_or_partial"] += extra["timing_incomplete"]
                for repair in extra["time_repairs"]:
                    unique_repairs.add((media_id, repair["marker_index"]))
                if item["review_reasons"] or item["time_status"] in {"review_long_cue", "missing", "partial", "multiple_ranges"}:
                    review_out.write(json.dumps({"media_id": media_id, "ordinal": item["ordinal"],
                        "text": item["text"], "review_reasons": item["review_reasons"],
                        "time_status": item["time_status"]}, ensure_ascii=False) + "\n")
            for old in right[1]:
                window = enriched[old["sentence_start"]:old["sentence_end"]]
                clean_text = " ".join(row["dialogue_text"] for row in window if row["dialogue_text"])
                item = {**old, "source_start_ms": old["start_ms"], "source_end_ms": old["end_ms"],
                        "dialogue_text": clean_text, **timing(window),
                        "has_untimed_sentences": any(row["timing_incomplete"] for row in window),
                        "has_service_sentences": any(row["content_role"] == "subtitle_credit" for row in window),
                        "has_review_sentences": any(row["review_reasons"] for row in window),
                        "dialogue_normalized_sha256": hashlib.sha256(normalize(clean_text).encode()).hexdigest()}
                fragments_out.write(json.dumps(item, ensure_ascii=False) + "\n")
                statuses[item["time_status"]] += 1
                counts["fragments"] += 1
                counts["fragments_with_service_sentences"] += item["has_service_sentences"]
                if normalize(clean_text):
                    unique_dialogue.add(item["dialogue_normalized_sha256"])
            counts["sources"] += 1
            if counts["sources"] % 500 == 0:
                print(f"Annotated {counts['sources']} sources", flush=True)
    if sentence_input_hash.hexdigest() != base_validation["sentences_uncompressed_sha256"] or fragment_input_hash.hexdigest() != base_validation["fragments_uncompressed_sha256"]:
        raise ValueError("Base streams differ from validated v2")
    if counts["sentences"] != base_summary["source_sentences"] or counts["fragments"] != base_summary["fragments"] or counts["sources"] != len(selected):
        raise ValueError("Base coverage changed")
    for name in ("selection.jsonl", "curation.json", "rejected.jsonl"):
        (args.output / name).write_bytes((args.base / name).read_bytes())
    summary = {**base_summary, "created_at": datetime.now(timezone.utc).isoformat(),
        "version": 3, "cleanup_policy": POLICY, "cleanup_counts": dict(counts),
        "content_roles": dict(roles), "fragment_time_statuses": dict(statuses),
        "unique_nonempty_dialogue_texts": len(unique_dialogue), "repaired_clock_markers": len(unique_repairs),
        "base_sentences_sha256": sentence_input_hash.hexdigest(), "base_fragments_sha256": fragment_input_hash.hexdigest(),
        "fragments_gzip_bytes": (args.output / "fragments.jsonl.gz").stat().st_size,
        "limitations": base_summary["limitations"] + [
            "Source text is unchanged; dialogue_text is a reversible annotated view.",
            "Ambiguous credit candidates remain in dialogue_text for review.",
            "Unsupported or disjoint times are never replaced by guessed single intervals."]}
    summary["base_build_elapsed_seconds"] = summary.pop("elapsed_seconds", None)
    temporary = args.output / "summary.json.tmp"
    temporary.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n")
    temporary.replace(args.output / "summary.json")
    print(json.dumps({key: summary[key] for key in ("cleanup_counts", "content_roles", "fragment_time_statuses", "unique_nonempty_dialogue_texts", "repaired_clock_markers")}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, default=Path("artifacts/opensubtitles-ru-diverse-v2"))
    parser.add_argument("--output", type=Path, default=Path("artifacts/opensubtitles-ru-annotated-v3"))
    parser.add_argument("--cache", type=Path, default=Path("data/raw/opensubtitles-v2024-ru-audit"))
    build(parser.parse_args())
