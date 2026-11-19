"""Independently validate the generated JSONL against the audit summary."""

import argparse
from array import array
from collections import Counter
import gzip
import hashlib
import json
from pathlib import Path
import re
import unicodedata


def validate(root):
    summary = json.loads((root / "summary.json").read_text())
    fingerprints = set()
    source_counts = Counter()
    last_offsets = {}
    media = set()
    durations = array("I")
    word_counts = array("I")
    digest = hashlib.sha256()
    total_bytes = 0
    rows = 0
    with gzip.open(root / "fragments.jsonl.gz", "rb") as stream:
        for line in stream:
            rows += 1
            digest.update(line)
            total_bytes += len(line)
            record = json.loads(line)
            normalized = " ".join(re.findall(
                r"[^\W_]+", unicodedata.normalize("NFKC", record["text"]).casefold().replace("ё", "е")
            ))
            fingerprint = hashlib.sha256(normalized.encode()).hexdigest()
            if fingerprint != record["normalized_sha256"] or fingerprint in fingerprints:
                raise ValueError(f"Invalid or repeated text fingerprint at row {rows}")
            fingerprints.add(fingerprint)
            duration = record["end_ms"] - record["start_ms"]
            if record["language"] != "ru" or not 1000 <= duration <= 60000:
                raise ValueError(f"Invalid language or duration at row {rows}")
            source = record["document_id"].rsplit(":", 1)[0]
            offset = record["sentence_offset"]
            if offset % 4 or offset < last_offsets.get(source, -4) + 4:
                raise ValueError(f"Repeated or overlapping sentence window at row {rows}")
            last_offsets[source] = offset
            parts = record["media_key"].split("_")
            if record["imdb_id"] != "tt" + parts[0].zfill(7):
                raise ValueError(f"Invalid media identifier at row {rows}")
            if len(parts) == 4:
                if (
                    record["series_imdb_id"] != "tt" + parts[1].zfill(7)
                    or record["season"] != int(parts[2])
                    or record["episode"] != int(parts[3])
                ):
                    raise ValueError(f"Invalid episode identifiers at row {rows}")
            source_counts[source] += 1
            media.add(record["media_key"])
            durations.append(duration)
            word_counts.append(len(record["text"].split()))
    if rows != summary["unique_fragments"]:
        raise ValueError("Row count does not match the summary")
    if any(source_counts[item["path"]] != item["unique_fragments"] for item in summary["files"]):
        raise ValueError("Per-source counts do not match the summary")
    ordered_durations = sorted(durations)
    ordered_words = sorted(word_counts)
    if not rows:
        raise ValueError("The audit produced no fragments")
    result = {
        "rows": rows,
        "distinct_normalized_hashes": len(fingerprints),
        "media_keys_with_kept_fragments": len(media),
        "source_files_with_kept_fragments": len(source_counts),
        "uncompressed_jsonl_sha256": digest.hexdigest(),
        "uncompressed_jsonl_bytes": total_bytes,
        "median_duration_ms": ordered_durations[rows // 2],
        "p95_duration_ms": ordered_durations[int(rows * 0.95)],
        "median_words": ordered_words[rows // 2],
    }
    (root / "validation.json").write_text(json.dumps(result, ensure_ascii=False, indent=2))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, nargs="?", default=Path("artifacts/opensubtitles-ru-audit"))
    args = parser.parse_args()
    print(json.dumps(validate(args.root), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
