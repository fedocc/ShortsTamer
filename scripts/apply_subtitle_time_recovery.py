"""Apply supported timing annotations while retaining all v3 text and XML times."""

import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
from itertools import groupby, zip_longest
import json
from pathlib import Path

from build_subtitle_corpus import gzip_text
from subtitle_cleanup import timing
from validate_subtitle_corpus import records


def effective_spans(repair):
    result = []
    for start_marker, end_marker, start, end in repair["donor_time_spans"]:
        result.append({"start_ms": start + repair["offset_ms"], "end_ms": end + repair["offset_ms"],
                       "donor_start_marker": start_marker, "donor_end_marker": end_marker})
    if repair["match_kind"] == "same_cue_timing_different_translation":
        if repair["known_source_boundary"] == "start":
            result[0]["start_ms"] = repair["start_ms"]
        else:
            result[-1]["end_ms"] = repair["end_ms"]
    return result


def apply(args):
    if args.output.exists():
        raise ValueError("Choose a new snapshot directory")
    evidence_summary = json.loads((args.evidence / "summary.json").read_text())
    repairs_payload = (args.evidence / "repairs.jsonl").read_bytes()
    if hashlib.sha256(repairs_payload).hexdigest() != evidence_summary["repairs_sha256"]:
        raise ValueError("Recovery evidence checksum changed")
    repairs = {}
    for repair in map(json.loads, repairs_payload.splitlines()):
        key = (repair["media_id"], repair["ordinal"])
        if key in repairs:
            raise ValueError("Duplicate repairs")
        repairs[key] = repair
    source_hash, fragment_hash = hashlib.sha256(), hashlib.sha256()
    groups = [groupby(records(args.base / name, digest), key=lambda row: row["media_id"])
              for name, digest in (("sentences.jsonl.gz", source_hash), ("fragments.jsonl.gz", fragment_hash))]
    counts, statuses = Counter(), Counter()
    args.output.mkdir(parents=True)
    visited = set()
    with gzip_text(args.output / "sentences.jsonl.gz") as sentences_out, gzip_text(args.output / "fragments.jsonl.gz") as fragments_out:
        for left, right in zip_longest(*groups):
            if left is None or right is None or left[0] != right[0]:
                raise ValueError("Base source groups differ")
            media = left[0]
            rows = list(left[1])
            for old in rows:
                key = (media, old["ordinal"])
                if key in repairs:
                    repair = repairs[key]
                    visited.add(key)
                    old["prior_effective_timing"] = {field: old[field] for field in ("start_ms", "end_ms", "time_ranges", "time_status")}
                    old["timing_recovery"] = repair
                    old["effective_time_spans"] = effective_spans(repair)
                    old["effective_timing_incomplete"] = False
                    old.update(timing([old]))
                    counts[f"repaired_{repair['kind']}"] += 1
                counts["effective_missing_rows"] += old.get("effective_timing_incomplete", old["timing_incomplete"])
                counts["sentences"] += 1
                sentences_out.write(json.dumps(old, ensure_ascii=False) + "\n")
            for old in right[1]:
                window = rows[old["sentence_start"]:old["sentence_end"]]
                changed = any("timing_recovery" in row for row in window)
                if changed:
                    old["prior_effective_timing"] = {field: old[field] for field in ("start_ms", "end_ms", "time_ranges", "time_status")}
                    old.update(timing(window))
                    old["has_untimed_sentences"] = any(row.get("effective_timing_incomplete", row["timing_incomplete"]) for row in window)
                    old["has_alternative_timing"] = True
                    counts["fragments_with_alternative_timing"] += 1
                statuses[old["time_status"]] += 1
                counts["fragments"] += 1
                fragments_out.write(json.dumps(old, ensure_ascii=False) + "\n")
            counts["sources"] += 1
            if counts["sources"] % 1000 == 0:
                print(f"Applied time recovery: {counts['sources']} sources", flush=True)
    base_validation = json.loads((args.base / "validation.json").read_text())
    if visited != set(repairs) or source_hash.hexdigest() != base_validation["sentences_uncompressed_sha256"] or fragment_hash.hexdigest() != base_validation["fragments_uncompressed_sha256"]:
        raise ValueError("Base streams changed or a repair was not applied")
    for name in ("selection.jsonl", "curation.json", "rejected.jsonl"):
        (args.output / name).write_bytes((args.base / name).read_bytes())
    (args.output / "recovery-evidence.jsonl").write_bytes(repairs_payload)
    summary = json.loads((args.base / "summary.json").read_text())
    summary.update(created_at=datetime.now(timezone.utc).isoformat(), version=4,
                   time_recovery_counts=dict(counts), fragment_time_statuses=dict(statuses),
                   recovery_evidence=evidence_summary,
                   recovery_base_sentences_sha256=source_hash.hexdigest(), recovery_base_fragments_sha256=fragment_hash.hexdigest(),
                   fragments_gzip_bytes=(args.output / "fragments.jsonl.gz").stat().st_size)
    (args.output / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps({"counts": dict(counts), "time_statuses": dict(statuses)}, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, default=Path("artifacts/opensubtitles-ru-annotated-v3"))
    parser.add_argument("--evidence", type=Path, default=Path("artifacts/subtitle-time-recovery-evidence-v4-final"))
    parser.add_argument("--output", type=Path, default=Path("artifacts/opensubtitles-ru-recovered-v4"))
    apply(parser.parse_args())
