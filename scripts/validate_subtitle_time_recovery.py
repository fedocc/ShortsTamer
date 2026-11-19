"""Replay donor evidence and verify that only supported time fields changed."""

import argparse
from collections import Counter
import hashlib
from itertools import groupby, zip_longest
import json
from pathlib import Path
import zlib

from apply_subtitle_time_recovery import effective_spans
from recover_subtitle_cue_times import masked_profile
from subtitle_alignment import POLICY as TEXT_POLICY, alignment, interval, parsed_rows, propose, source_boundaries
from subtitle_cue_alignment import POLICY as CUE_POLICY, cue_units, propose_unit
from validate_subtitle_cleanup import expected_timeline, read_clock, validate_ranges
from validate_subtitle_corpus import records


def checked_payload(cache, path, size, crc, sha=None):
    payload = (cache / (hashlib.sha256(path.encode()).hexdigest() + ".xml")).read_bytes()
    if len(payload) != size or zlib.crc32(payload) != crc or (sha and hashlib.sha256(payload).hexdigest() != sha):
        raise ValueError("Source or donor integrity failure")
    return payload


def verify_donor(record, source, source_payload, archives):
    payload = checked_payload(Path(archives[record["archive_id"]]["cache_dir"]), record["source_path"],
                              record["source_bytes"], record["source_crc32"], record["source_xml_sha256"])
    donor = parsed_rows(payload)
    _, supported, _, markers = expected_timeline(payload)
    if [row["time_spans"] for row in donor] != supported:
        raise ValueError("Donor parser differs from independent XML clock evidence")
    if record.get("temporal_masked_control_units") is not None:
        su, eligible = cue_units(source_payload)
        du, _ = cue_units(payload)
        held_out = record["temporal_masked_control_units"]
        profile, masked = masked_profile(source, donor, su, du, held_out)
        if profile is None:
            raise ValueError("Dense timing support is missing")
        errors = []
        for index in held_out:
            candidate = propose_unit(masked[index], profile, masked, du)
            if candidate:
                errors.append(max(abs(candidate["start_ms"] - su[index]["start_ms"]), abs(candidate["end_ms"] - su[index]["end_ms"])))
        if len(errors) < 3 or max(errors) > CUE_POLICY["control_endpoint_tolerance_ms"]:
            raise ValueError("Blind cue boundary controls failed")
        if any(row["source_unit"] in held_out for row in profile["signatures"]):
            raise ValueError("A hidden control endpoint was used as clock support")
        return {"kind": "cue", "profile": profile, "units": su, "donor_units": du,
                "eligible": eligible, "masked_units": masked, "markers": markers,
                "control_errors": errors, "donor": donor}
    held_out = record["masked_control_ordinals"]
    masked = list(source)
    for index in held_out:
        masked[index] = {**source[index], "time_spans": [], "timing_incomplete": True}
    profile = alignment(masked, donor)
    if not profile["accepted"]:
        raise ValueError("Donor identity or monotonicity test failed")
    errors = []
    for index in held_out:
        candidate = propose(masked, donor, profile, index)
        if candidate:
            expected = interval(source[index])
            errors.append(max(abs(candidate["start_ms"] - expected[0]), abs(candidate["end_ms"] - expected[1])))
    if len(errors) < 3 or max(errors) > TEXT_POLICY["control_endpoint_tolerance_ms"]:
        raise ValueError("Blind text alignment controls failed")
    if any(row["source_ordinal"] in held_out for row in profile["anchors"]):
        raise ValueError("A hidden control timestamp was used as a text anchor")
    return {"kind": "text", "profile": profile, "masked": masked, "donor": donor,
            "bounds": source_boundaries(source_payload), "markers": markers, "control_errors": errors}


def verify_repair(repair, proof, source):
    index = repair["ordinal"]
    if proof["kind"] == "cue":
        unit = proof["units"][repair["source_unit_index"]]
        if index not in unit["owners"] or index not in proof["eligible"]:
            raise ValueError("The recovered cue does not cover the complete source sentence")
        if hashlib.sha256(unit["text"].encode()).hexdigest() != repair["source_unit_text_sha256"]:
            raise ValueError("Source cue text changed")
        mode = repair["source_unit_recovery_mode"]
        query = {**unit, "kind": mode}
        query["end_ms" if mode == "missing_end" else "start_ms"] = None
        candidate = propose_unit(query, proof["profile"], proof["masked_units"], proof["donor_units"])
    else:
        candidate = propose(proof["masked"], proof["donor"], proof["profile"], index,
                            proof["bounds"][index], repair["kind"] == "long_cue")
    if candidate is None:
        raise ValueError("Recovery cannot be reproduced from source and donor")
    for key in ("start_ms", "end_ms", "offset_ms", "donor_time_spans", "match_kind"):
        # JSON arrays and tuples have the same evidence representation.
        if json.dumps(candidate[key], sort_keys=True) != json.dumps(repair[key], sort_keys=True):
            raise ValueError(f"Unsupported recovery value: {key}")
    for start_marker, end_marker, start, end in repair["donor_time_spans"]:
        left, right = proof["markers"][start_marker], proof["markers"][end_marker]
        if read_clock(left["raw"]) != start or read_clock(right["raw"]) != end or not left["id"].endswith("S") or not right["id"].endswith("E"):
            raise ValueError("Donated endpoint is not observed in donor XML")


def validate(args):
    root, base = args.root, args.base
    summary = json.loads((root / "summary.json").read_text())
    archives = {row["id"]: row for row in summary["recovery_evidence"]["archives"]}
    selected = {row["imdb_id"]: row for row in map(json.loads, (root / "selection.jsonl").read_text().splitlines())}
    if (root / "selection.jsonl").read_bytes() != (base / "selection.jsonl").read_bytes():
        raise ValueError("Selected films or subtitle sources changed")
    evidence_payload = (root / "recovery-evidence.jsonl").read_bytes()
    if hashlib.sha256(evidence_payload).hexdigest() != summary["recovery_evidence"]["repairs_sha256"]:
        raise ValueError("Recovery evidence changed")
    repairs = {(row["media_id"], row["ordinal"]): row for row in map(json.loads, evidence_payload.splitlines())}
    hashes = [hashlib.sha256() for _ in range(4)]
    groups = [groupby(records(path, digest), key=lambda row: row["media_id"]) for path, digest in zip(
        [base / "sentences.jsonl.gz", root / "sentences.jsonl.gz", base / "fragments.jsonl.gz", root / "fragments.jsonl.gz"], hashes)]
    counts, statuses = Counter(), Counter()
    visited = set()
    control_errors = []
    for batch in zip_longest(*groups):
        if any(group is None for group in batch) or len({group[0] for group in batch}) != 1:
            raise ValueError("Source groups changed")
        media = batch[0][0]
        old_rows, new_rows = list(batch[0][1]), list(batch[1][1])
        if len(old_rows) != len(new_rows):
            raise ValueError("Source sentence count changed")
        proofs = {}
        for old, new in zip(old_rows, new_rows):
            key = (media, old["ordinal"])
            allowed = {"start_ms", "end_ms", "time_ranges", "time_status"} if key in repairs else set()
            if any(new[field] != value for field, value in old.items() if field not in allowed):
                raise ValueError("Raw or working subtitle text or source evidence changed")
            if key in repairs:
                repair = repairs[key]
                record = repair["donor_source"]
                proof_key = (record["donor_id"], repair["match_kind"] == "same_cue_timing_different_translation")
                if proof_key not in proofs:
                    own = selected[media]
                    payload = checked_payload(args.cache, own["source_path"], own["source_bytes"], own["source_crc32"])
                    proofs[proof_key] = verify_donor(record, old_rows, payload, archives)
                    control_errors.extend(proofs[proof_key]["control_errors"])
                    counts["donor_profiles_replayed"] += 1
                verify_repair(repair, proofs[proof_key], old_rows)
                if new["timing_recovery"] != repair or new["effective_time_spans"] != effective_spans(repair) or new["effective_timing_incomplete"]:
                    raise ValueError("A timing patch differs from its checked evidence")
                visited.add(key)
                counts[f"recovered_{repair['kind']}"] += 1
            elif "effective_time_spans" in new or "timing_recovery" in new:
                raise ValueError("An unrecorded timing change was applied")
            projected = {**new, "time_spans": new.get("effective_time_spans", new["time_spans"]),
                         "timing_incomplete": new.get("effective_timing_incomplete", new["timing_incomplete"])}
            validate_ranges(new, [projected], summary["cleanup_policy"])
            counts["effective_missing_rows"] += projected["timing_incomplete"]
            counts["sentences"] += 1
        projected_rows = [{**row, "time_spans": row.get("effective_time_spans", row["time_spans"]),
                           "timing_incomplete": row.get("effective_timing_incomplete", row["timing_incomplete"])} for row in new_rows]
        for old, new in zip_longest(batch[2][1], batch[3][1]):
            if old is None or new is None:
                raise ValueError("Fragment count changed")
            if any(new[field] != value for field, value in old.items() if field not in {"start_ms", "end_ms", "time_ranges", "time_status", "has_untimed_sentences"}):
                raise ValueError("Original or cleaned fragment text changed")
            window = projected_rows[new["sentence_start"]:new["sentence_end"]]
            validate_ranges(new, window, summary["cleanup_policy"])
            if new["has_untimed_sentences"] != any(row["timing_incomplete"] for row in window):
                raise ValueError("Unresolved time was hidden")
            statuses[new["time_status"]] += 1
            counts["fragments"] += 1
        counts["sources"] += 1
        if counts["sources"] % 1000 == 0:
            print(f"Verified recovered snapshot: {counts['sources']} sources", flush=True)
    for path, sh, fh in ((base, hashes[0], hashes[2]), (root, hashes[1], hashes[3])):
        expected = json.loads((path / "validation.json").read_text())
        if sh.hexdigest() != expected["sentences_uncompressed_sha256"] or fh.hexdigest() != expected["fragments_uncompressed_sha256"]:
            raise ValueError("Validated stream checksum changed")
    if visited != set(repairs) or statuses != Counter(summary["fragment_time_statuses"]):
        raise ValueError("Not all evidence or summary counts were verified")
    result = {**counts, "fragment_time_statuses": dict(statuses), "all_source_and_working_text_preserved": True,
              "all_original_xml_times_preserved": True, "all_recovery_evidence_replayed": True,
              "source_selection_unchanged": True, "replayed_control_predictions": len(control_errors),
              "maximum_replayed_control_error_ms": max(control_errors, default=0),
              "sentences_sha256": hashes[1].hexdigest(), "fragments_sha256": hashes[3].hexdigest()}
    (root / "recovery-validation.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, default=Path("artifacts/opensubtitles-ru-annotated-v3"))
    parser.add_argument("--root", type=Path, default=Path("artifacts/opensubtitles-ru-recovered-v4"))
    parser.add_argument("--cache", type=Path, default=Path("data/raw/opensubtitles-v2024-ru-audit"))
    print(json.dumps(validate(parser.parse_args()), ensure_ascii=False, indent=2))
