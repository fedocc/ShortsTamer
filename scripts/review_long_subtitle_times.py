"""Explain all flagged long-caption windows using the inspected donor files."""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

from subtitle_alignment import interval, lexical, parsed_rows


def review(lexical_root, evidence):
    archives = {row["id"]: row for row in json.loads((lexical_root / "summary.json").read_text())["archives"]}
    targets = {row["media_id"]: row for row in map(json.loads, (lexical_root / "targets.jsonl").read_text().splitlines())}
    repairs = {(row["media_id"], row["ordinal"]): row for row in map(json.loads, (evidence / "repairs.jsonl").read_text().splitlines())}
    assessments = [json.loads(line) for line in (lexical_root / "donor-assessments.jsonl").read_text().splitlines()]
    cases, windows = [], []
    for media, target in targets.items():
        if not target["long_ordinals"]:
            continue
        source = target["sentences"]
        payload = (Path(archives["v2024"]["cache_dir"]) / (hashlib.sha256(source[0]["source_path"].encode()).hexdigest() + ".xml")).read_bytes()
        own_sha = hashlib.sha256(payload).hexdigest()
        donors = [row for row in assessments if row["media_id"] == media]
        parsed = {}
        for donor in donors:
            if donor.get("source_xml_sha256") != own_sha:
                path = Path(archives[donor["archive_id"]]["cache_dir"]) / (hashlib.sha256(donor["source_path"].encode()).hexdigest() + ".xml")
                parsed[donor["donor_id"]] = parsed_rows(path.read_bytes())
        for index in target["long_ordinals"]:
            text = lexical(source[index])
            short = long = 0
            for rows in parsed.values():
                matches = [row for row in rows if lexical(row) == text]
                short += any(interval(row) is not None for row in matches)
                long += any(any(span["end_ms"] - span["start_ms"] > 120000 for span in row["time_spans"]) for row in matches)
            diagnosis = "restored" if (media, index) in repairs else "long_text_and_duration_repeat" if long else "short_caption_exists_but_not_verified" if short else "no_distinct_source_variant" if not parsed else "no_supported_corresponding_caption"
            cases.append({"media_id": media, "ordinal": index, "normalized_text_sha256": hashlib.sha256(text.encode()).hexdigest(),
                "original_time_spans": source[index]["time_spans"], "candidate_files": len(donors),
                "byte_identical_files": len(donors) - len(parsed), "short_text_matches": short,
                "long_text_matches": long, "diagnosis": diagnosis})
        for start in range(0, len(source), 4):
            end = min(start + 8, len(source))
            bad = [index for index in target["long_ordinals"] if start <= index < end]
            if bad:
                windows.append({"media_id": media, "sentence_start": start, "sentence_end": end,
                    "long_sentence_ordinals": bad, "long_issue_resolved": all((media, index) in repairs for index in bad)})
            if end == len(source):
                break
    result = {"long_source_rows": len(cases), "original_flagged_windows": len(windows),
        "resolved_windows": sum(row["long_issue_resolved"] for row in windows),
        "diagnoses": dict(Counter(row["diagnosis"] for row in cases)), "source_cases": cases, "windows": windows}
    (evidence / "long-window-review.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lexical", type=Path, default=Path("artifacts/subtitle-time-recovery-lexical-v4"))
    parser.add_argument("--evidence", type=Path, default=Path("artifacts/subtitle-time-recovery-evidence-v4-final"))
    args = parser.parse_args()
    result = review(args.lexical, args.evidence)
    print(json.dumps({key: value for key, value in result.items() if key not in {"source_cases", "windows"}}, indent=2))
