"""Validate text preservation, reversible annotations and XML-supported clocks."""

import argparse
from collections import Counter
import hashlib
from itertools import groupby, zip_longest
import json
from pathlib import Path
import random
import re
import xml.etree.ElementTree as ET
import zlib

from build_subtitle_corpus import normalize
from validate_subtitle_corpus import records


def read_clock(value):
    match = re.fullmatch(r"(\d{1,3}):(\d{1,2}):(\d{1,2})(?:[,.](\d{1,3}))?", re.sub(r"\s", "", value))
    if not match:
        return None
    h, m, s = map(int, match.group(1, 2, 3))
    if m >= 60 or s >= 60:
        return None
    return ((h * 60 + m) * 60 + s) * 1000 + int((match.group(4) or "0").ljust(3, "0"))


def expected_timeline(payload):
    """Join text events to adjacent valid start/end markers, without parser state."""
    events, markers, texts = [], [], []
    for element in ET.fromstring(payload).findall("s"):
        text = " ".join(" ".join(element.itertext()).split())
        owner = len(texts) if text else None
        if owner is not None:
            texts.append(text)
        if owner is not None and (element.text or "").strip():
            events.append(owner)
        for child in element:
            if child.tag == "time":
                markers.append({"event": len(events), "id": child.get("id", ""), "raw": child.get("value", "")})
                events.append(None)
            elif owner is not None and "".join(child.itertext()).strip():
                events.append(owner)
            if owner is not None and (child.tail or "").strip():
                events.append(owner)
    spans = [[] for _ in texts]
    covered = set()
    for index in range(len(markers) - 1):
        left, right = markers[index:index + 2]
        start, end = read_clock(left["raw"]), read_clock(right["raw"])
        if not left["id"].endswith("S") or not right["id"].endswith("E") or start is None or end is None or start >= end:
            continue
        positions = range(left["event"] + 1, right["event"])
        owners = {events[position] for position in positions if events[position] is not None}
        covered.update(position for position in positions if events[position] is not None)
        for owner in owners:
            spans[owner].append({"start_ms": start, "end_ms": end, "start_marker": index, "end_marker": index + 1})
    incomplete = {owner for position, owner in enumerate(events) if owner is not None and position not in covered}
    return texts, spans, incomplete, markers


def expected_text(row):
    cursor = 0
    pieces = []
    for span in row["removed_spans"]:
        start, end = span["start"], span["end"]
        if not cursor <= start < end <= len(row["text"]):
            raise ValueError("Invalid or overlapping removal spans")
        if span["kind"] == "subtitle_credit":
            if start != 0 or end != len(row["text"]) or row["content_role"] != "subtitle_credit":
                raise ValueError("A partial sentence was hidden as a credit")
        elif span["kind"] == "formatting":
            if not re.fullmatch(r"\{\\[^{}]*\}|</?(?:i|b|u|font)(?:\s+[^<>]*)?>", row["text"][start:end], re.I):
                raise ValueError("Removed content is not supported formatting")
        else:
            raise ValueError("Unknown removal type")
        pieces.append(row["text"][cursor:start])
        cursor = end
    pieces.append(row["text"][cursor:])
    return " ".join("".join(pieces).split())


def validate_ranges(row, sentences, policy):
    content = [sentence for sentence in sentences if sentence["dialogue_text"]]
    spans = [span for sentence in content for span in sentence["time_spans"]]
    merged = []
    for start, end in sorted(set((span["start_ms"], span["end_ms"]) for span in spans)):
        if merged and start - merged[-1][1] <= policy["merge_gap_ms"]:
            merged[-1][1] = max(end, merged[-1][1])
        else:
            merged.append([start, end])
    if row["time_ranges"] != merged:
        raise ValueError("Time ranges are not supported by selected content")
    long_cue = any(span["end_ms"] - span["start_ms"] > policy["review_cue_over_ms"] for span in spans)
    partial = any(sentence["timing_incomplete"] for sentence in content)
    trusted = bool(content) and not long_cue and not partial and len(merged) == 1
    if (row["time_status"] == "contiguous") != trusted:
        raise ValueError("A single interval was falsely accepted or suppressed")
    if trusted:
        if [row["start_ms"], row["end_ms"]] != merged[0]:
            raise ValueError("Unsupported time bounding box")
    elif row["start_ms"] is not None or row["end_ms"] is not None:
        raise ValueError("An uncertain or disjoint interval received exact endpoints")


def validate(base, root, cache):
    summary = json.loads((root / "summary.json").read_text())
    selected = {row["imdb_id"]: row for row in map(json.loads, (root / "selection.jsonl").read_text().splitlines())}
    if (base / "selection.jsonl").read_bytes() != (root / "selection.jsonl").read_bytes():
        raise ValueError("Selected sources changed during cleanup")
    counts, statuses, roles = Counter(), Counter(), Counter()
    backwards = Counter()
    backward_examples = []
    credit_sample = []
    sampler = random.Random(20261119)
    hashes = [hashlib.sha256() for _ in range(4)]
    groups = [groupby(records(path, digest), key=lambda row: row["media_id"]) for path, digest in zip(
        [base / "sentences.jsonl.gz", root / "sentences.jsonl.gz", base / "fragments.jsonl.gz", root / "fragments.jsonl.gz"], hashes)]
    unique_dialogue = set()
    repaired_markers = set()
    for batch in zip_longest(*groups):
        if any(group is None for group in batch) or len({group[0] for group in batch}) != 1:
            raise ValueError("Source groups were removed, added or reordered")
        media_id = batch[0][0]
        source = selected[media_id]
        payload = (cache / (hashlib.sha256(source["source_path"].encode()).hexdigest() + ".xml")).read_bytes()
        if len(payload) != source["source_bytes"] or zlib.crc32(payload) != source["source_crc32"]:
            raise ValueError("Source integrity failure")
        texts, expected_spans, incomplete, markers = expected_timeline(payload)
        old_rows, new_rows = list(batch[0][1]), list(batch[1][1])
        if len(new_rows) != len(texts) or len(old_rows) != len(texts):
            raise ValueError("Source sentence coverage changed")
        for ordinal, (old, new, text) in enumerate(zip(old_rows, new_rows, texts)):
            for key, value in old.items():
                if key not in {"start_ms", "end_ms", "timing_status"} and new[key] != value:
                    raise ValueError(f"Source field changed: {media_id}, {ordinal}, {key}")
            if new["text"] != text or new["ordinal"] != ordinal or new["time_spans"] != expected_spans[ordinal]:
                raise ValueError("Text or XML timing evidence changed")
            if new["timing_incomplete"] != (ordinal in incomplete or not expected_spans[ordinal]):
                raise ValueError("Missing time evidence was hidden")
            if new["dialogue_text"] != expected_text(new):
                raise ValueError("Cleaned content differs from reversible annotations")
            if new["source_timing"] != {key: old[key] for key in ("start_ms", "end_ms", "timing_status")}:
                raise ValueError("Original timestamps were lost")
            if "possible_credit_retained" in new["review_reasons"] and new["content_role"] != "content":
                raise ValueError("An uncertain credit was removed")
            for fix in new["time_repairs"]:
                raw = markers[fix["marker_index"]]["raw"]
                if raw != fix["raw"] or re.sub(r"\s+", "", raw) != fix["normalized"] or read_clock(raw) is None:
                    raise ValueError("Unsupported numeric timestamp repair")
                repaired_markers.add((media_id, fix["marker_index"]))
            validate_ranges(new, [new], summary["cleanup_policy"])
            counts["sentences"] += 1
            roles[new["content_role"]] += 1
            if new["content_role"] == "subtitle_credit":
                candidate = {"media_id": media_id, "ordinal": ordinal, "text": new["text"]}
                if len(credit_sample) < 50:
                    credit_sample.append(candidate)
                else:
                    position = sampler.randrange(roles["subtitle_credit"])
                    if position < 50:
                        credit_sample[position] = candidate
            counts["retained_review_sentences"] += bool(new["review_reasons"])
            if ordinal and old["start_ms"] is not None and old_rows[ordinal - 1]["start_ms"] is not None:
                previous = old_rows[ordinal - 1]
                if old["start_ms"] < previous["start_ms"]:
                    if "subtitle_credit" in {new["content_role"], new_rows[ordinal - 1]["content_role"]}:
                        category = "subtitle_credit_associated"
                    elif old["end_ms"] >= previous["start_ms"]:
                        category = "overlapping_source_cues"
                    else:
                        category = "out_of_order_source_blocks_retained"
                    backwards[category] += 1
                    backward_examples.append({"media_id": media_id, "previous_ordinal": ordinal - 1,
                        "ordinal": ordinal, "previous_start_ms": previous["start_ms"],
                        "start_ms": old["start_ms"], "category": category})
        for old, new in zip_longest(batch[2][1], batch[3][1]):
            if old is None or new is None:
                raise ValueError("Fragment count changed")
            for key, value in old.items():
                if key not in {"start_ms", "end_ms", "has_untimed_sentences"} and new[key] != value:
                    raise ValueError(f"Base fragment changed: {media_id}, {key}")
            window = new_rows[new["sentence_start"]:new["sentence_end"]]
            if new["dialogue_text"] != " ".join(row["dialogue_text"] for row in window if row["dialogue_text"]):
                raise ValueError("Fragment content was lost or invented")
            if new["source_start_ms"] != old["start_ms"] or new["source_end_ms"] != old["end_ms"]:
                raise ValueError("Original fragment interval was lost")
            checksum = hashlib.sha256(normalize(new["dialogue_text"]).encode()).hexdigest()
            if new["dialogue_normalized_sha256"] != checksum:
                raise ValueError("Dialogue checksum differs")
            if normalize(new["dialogue_text"]):
                unique_dialogue.add(checksum)
            validate_ranges(new, window, summary["cleanup_policy"])
            statuses[new["time_status"]] += 1
            counts["fragments"] += 1
        counts["sources"] += 1
        if counts["sources"] % 1000 == 0:
            print(f"Verified cleanup: {counts['sources']} sources", flush=True)
    for path, digest, sentence_digest in ((base, hashes[0], hashes[2]), (root, hashes[1], hashes[3])):
        expected = json.loads((path / "validation.json").read_text())
        if digest.hexdigest() != expected["sentences_uncompressed_sha256"] or sentence_digest.hexdigest() != expected["fragments_uncompressed_sha256"]:
            raise ValueError("Streams differ from their validated snapshots")
    if roles != Counter(summary["content_roles"]) or statuses != Counter(summary["fragment_time_statuses"]) or len(unique_dialogue) != summary["unique_nonempty_dialogue_texts"]:
        raise ValueError("Cleanup statistics differ from the saved run")
    result = {**counts, "all_source_text_preserved": True, "selected_sources_unchanged": True,
              "xml_clock_evidence_verified": True, "reversible_removals_verified": True,
              "unique_nonempty_dialogue_texts": len(unique_dialogue), "repaired_clock_markers": len(repaired_markers),
              "content_roles": dict(roles), "fragment_time_statuses": dict(statuses),
              "baseline_backward_events": dict(backwards),
              "sentences_sha256": hashes[1].hexdigest(), "fragments_sha256": hashes[3].hexdigest()}
    temporary = root / "cleanup-validation.json.tmp"
    (root / "time-order-review.jsonl").write_text("".join(json.dumps(row) + "\n" for row in backward_examples))
    (root / "credit-review-sample.jsonl").write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in credit_sample))
    temporary.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    temporary.replace(root / "cleanup-validation.json")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, default=Path("artifacts/opensubtitles-ru-diverse-v2"))
    parser.add_argument("--root", type=Path, default=Path("artifacts/opensubtitles-ru-annotated-v3"))
    parser.add_argument("--cache", type=Path, default=Path("data/raw/opensubtitles-v2024-ru-audit"))
    args = parser.parse_args()
    print(json.dumps(validate(args.base, args.root, args.cache), ensure_ascii=False, indent=2))
