"""Verify that selected source XML text survives parsing and windowing in full."""

import argparse
from array import array
from collections import Counter
import gzip
import hashlib
from itertools import groupby, zip_longest
import json
from pathlib import Path
import xml.etree.ElementTree as ET
import zlib

from build_subtitle_corpus import normalize


def records(path, digest):
    with gzip.open(path, "rb") as stream:
        for line in stream:
            digest.update(line)
            yield json.loads(line)


def source_texts(selection, cache):
    path = cache / (hashlib.sha256(selection["source_path"].encode()).hexdigest() + ".xml")
    payload = path.read_bytes()
    if len(payload) != selection["source_bytes"] or zlib.crc32(payload) != selection["source_crc32"]:
        raise ValueError(f"Invalid cached source for {selection['imdb_id']}")
    root = ET.fromstring(payload)
    texts = []
    for element in root.findall("s"):
        text = " ".join(" ".join(element.itertext()).split())
        if text:
            texts.append(text)
    checksum = hashlib.sha256("\n".join(texts).encode()).hexdigest()
    if checksum != selection["assessment"]["source_text_sha256"]:
        raise ValueError(f"Source text checksum mismatch for {selection['imdb_id']}")
    return texts


def validate(root, cache):
    summary = json.loads((root / "summary.json").read_text(encoding="utf-8"))
    selected = {}
    with (root / "selection.jsonl").open(encoding="utf-8") as manifest:
        for line in manifest:
            item = json.loads(line)
            identifier = item["imdb_id"]
            if identifier in selected:
                raise ValueError(f"Repeated selected media ID {identifier}")
            selected[identifier] = item
    reviewed_count = 0
    excluded_count = 0
    if summary.get("curation_manifest_sha256"):
        payload = (root / "curation.json").read_bytes()
        if hashlib.sha256(payload).hexdigest() != summary["curation_manifest_sha256"]:
            raise ValueError("Curation manifest checksum changed")
        curation = json.loads(payload)
        if sorted(item["imdb_id"] for item in curation["overrides"]) != summary["reviewed_media_ids"]:
            raise ValueError("Reviewed ID list changed")
        for override in curation["overrides"]:
            choice = selected[override["imdb_id"]]
            for field in ("source_path", "source_crc32"):
                if choice[field] != override[field]:
                    raise ValueError(f"Reviewed source changed for {choice['imdb_id']}")
            if choice["assessment"]["source_text_sha256"] != override["source_text_sha256"]:
                raise ValueError(f"Reviewed source text changed for {choice['imdb_id']}")
            reviewed_count += 1
        excluded = {item["source_path"] for item in curation["excluded_variants"]}
        if any(item["source_path"] in excluded for item in selected.values()):
            raise ValueError("A reviewed mislabeled variant was selected")
        excluded_count = len(excluded)
    sentence_digest = hashlib.sha256()
    fragment_digest = hashlib.sha256()
    sentence_groups = groupby(records(root / "sentences.jsonl.gz", sentence_digest), key=lambda item: item["media_id"])
    fragment_groups = groupby(records(root / "fragments.jsonl.gz", fragment_digest), key=lambda item: item["media_id"])
    visited = set()
    unique_texts = set()
    totals = Counter()
    durations = array("I")
    timing_status = Counter()
    window_size = summary["window"]["sentences"]
    stride = summary["window"]["stride"]
    sequence_size = window_size - stride + 1
    for sentence_group, fragment_group in zip_longest(sentence_groups, fragment_groups):
        if sentence_group is None or fragment_group is None or sentence_group[0] != fragment_group[0]:
            raise ValueError("Sentence and fragment media groups do not match")
        identifier, sentence_stream = sentence_group
        if identifier in visited or identifier not in selected:
            raise ValueError(f"Unexpected or repeated media group {identifier}")
        visited.add(identifier)
        selection = selected[identifier]
        texts = source_texts(selection, cache)
        sentences = list(sentence_stream)
        if len(sentences) != len(texts):
            raise ValueError(f"A source sentence was lost for {identifier}")
        for ordinal, (sentence, text) in enumerate(zip(sentences, texts)):
            if sentence["ordinal"] != ordinal or sentence["text"] != text:
                raise ValueError(f"Source text changed for {identifier}, sentence {ordinal}")
            timing_status[sentence["timing_status"]] += 1
        covered = bytearray(len(texts))
        sequence_coverage = bytearray(max(0, len(texts) - sequence_size + 1))
        next_start = 0
        work_fragments = 0
        finished = False
        for fragment in fragment_group[1]:
            start = fragment["sentence_start"]
            end = fragment["sentence_end"]
            if finished or start != next_start or end != min(start + window_size, len(texts)):
                raise ValueError(f"Invalid window sequence for {identifier}")
            if fragment["source_path"] != selection["source_path"] or fragment["subtitle_variant_id"] != selection["subtitle_variant_id"]:
                raise ValueError(f"Source association changed for {identifier}")
            if fragment["title_type"] != selection["title_type"] or fragment["series_imdb_id"] != selection.get("series_imdb_id"):
                raise ValueError(f"Media metadata changed for {identifier}")
            for field in ("season", "episode"):
                if fragment[field] != selection.get(field):
                    raise ValueError(f"Episode metadata changed for {identifier}")
            expected_text = " ".join(texts[start:end])
            checksum = hashlib.sha256(normalize(expected_text).encode()).hexdigest()
            if fragment["text"] != expected_text or fragment["normalized_sha256"] != checksum:
                raise ValueError(f"Window text changed for {identifier}")
            unique_texts.add(bytes.fromhex(checksum))
            for index in range(start, end):
                covered[index] += 1
            for index in range(start, end - sequence_size + 1):
                sequence_coverage[index] = 1
            if fragment["start_ms"] is not None:
                duration = fragment["end_ms"] - fragment["start_ms"]
                if duration <= 0:
                    raise ValueError(f"Invalid fragment timing for {identifier}")
                durations.append(duration)
            totals["fragments_with_untimed_sentences"] += fragment["has_untimed_sentences"]
            totals["fragments"] += 1
            work_fragments += 1
            finished = end == len(texts)
            next_start += stride
        if not finished or work_fragments != selection["fragment_count"]:
            raise ValueError(f"Incomplete fragment sequence for {identifier}")
        if not all(covered) or not all(sequence_coverage):
            raise ValueError(f"Uncovered source text or boundary sequence for {identifier}")
        if max(covered) > (window_size + stride - 1) // stride:
            raise ValueError(f"Unexpected repeated windows for {identifier}")
        totals["source_sentences"] += len(texts)
        totals["covered_sentences"] += sum(value > 0 for value in covered)
        totals["short_sequences"] += len(sequence_coverage)
        totals["covered_short_sequences"] += sum(sequence_coverage)
    if visited != set(selected):
        raise ValueError("Not all selected works appear in the corpus")
    if totals["fragments"] != summary["fragments"] or totals["source_sentences"] != summary["source_sentences"]:
        raise ValueError("Corpus counts do not match the summary")
    if len(unique_texts) != summary["unique_fragment_texts"]:
        raise ValueError("Unique text count does not match the summary")
    ordered_durations = sorted(durations)
    result = {
        **dict(totals), "validated_works": len(visited),
        "unique_fragment_texts": len(unique_texts),
        "reviewed_media_validated": reviewed_count,
        "excluded_reviewed_variants_absent": excluded_count,
        "source_text_coverage": totals["covered_sentences"] / totals["source_sentences"],
        "short_sequence_size": sequence_size,
        "short_sequence_coverage": totals["covered_short_sequences"] / totals["short_sequences"],
        "source_sentence_timing_status": dict(timing_status),
        "median_fragment_duration_ms": ordered_durations[len(ordered_durations) // 2],
        "p95_fragment_duration_ms": ordered_durations[int(len(ordered_durations) * 0.95)],
        "fragments_uncompressed_sha256": fragment_digest.hexdigest(),
        "sentences_uncompressed_sha256": sentence_digest.hexdigest(),
    }
    temporary = root / "validation.json.tmp"
    temporary.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(root / "validation.json")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, nargs="?", default=Path("artifacts/opensubtitles-ru-diverse-v2"))
    parser.add_argument("--cache", type=Path, default=Path("data/raw/opensubtitles-v2024-ru-audit"))
    args = parser.parse_args()
    print(json.dumps(validate(args.root, args.cache), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
