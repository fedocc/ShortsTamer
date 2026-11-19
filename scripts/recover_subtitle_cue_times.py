"""Add clock-backed cue correspondences without changing either translation."""

import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import random

from subtitle_alignment import POLICY as TEXT_POLICY, consensus, parsed_rows
from subtitle_cue_alignment import POLICY, complete, cue_units, propose_unit, timeline_profile


def masked_profile(source, donor, source_units, donor_units, controls):
    masked_rows = list(source)
    masked_units = list(source_units)
    for index in controls:
        unit = source_units[index]
        masked_units[index] = {**unit, "kind": "missing_end", "end_ms": None}
        for owner in unit["owners"]:
            masked_rows[owner] = {**source[owner], "time_spans": [], "timing_incomplete": True}
    return timeline_profile(masked_rows, donor, masked_units, donor_units), masked_units


def prepare(args):
    if args.output.exists():
        raise ValueError("Choose a new final evidence directory")
    args.output.mkdir(parents=True)
    lexical_summary = json.loads((args.lexical / "summary.json").read_text())
    archives = {row["id"]: row for row in lexical_summary["archives"]}
    targets = {row["media_id"]: row for row in map(json.loads, (args.lexical / "targets.jsonl").read_text().splitlines())}
    lexical = [json.loads(line) for line in (args.lexical / "repairs.jsonl").read_text().splitlines()]
    donors = [json.loads(line) for line in (args.lexical / "donor-assessments.jsonl").read_text().splitlines()]
    by_media = defaultdict(list)
    for row in donors:
        by_media[row["media_id"]].append(row)
    candidates = defaultdict(list)
    for row in lexical:
        candidates[(row["media_id"], row["ordinal"])].append(row)
    controls_out, donor_out = [], []
    counts = Counter()
    for number, (media, target) in enumerate(targets.items(), 1):
        source = target["sentences"]
        source_path = source[0]["source_path"]
        payload = (Path(archives["v2024"]["cache_dir"]) / (hashlib.sha256(source_path.encode()).hexdigest() + ".xml")).read_bytes()
        units, eligible = cue_units(payload)
        actual = set(target["missing_ordinals"]) | set(target["long_ordinals"])
        for donor_record in by_media[media]:
            if donor_record["reason"] in {"byte_identical_to_selected_source", "unreadable_donor"}:
                continue
            record = dict(donor_record)
            other_payload = (Path(archives[record["archive_id"]]["cache_dir"]) / (hashlib.sha256(record["source_path"].encode()).hexdigest() + ".xml")).read_bytes()
            donor = parsed_rows(other_payload)
            other_units, _ = cue_units(other_payload)
            possible = [unit["unit_index"] for unit in units if complete(unit) and unit["next_start_ms"] is not None
                        and all(owner in eligible and owner not in actual for owner in unit["owners"])]
            rng = random.Random(f"{TEXT_POLICY['seed']}:{media}:{record['donor_id']}:cue")
            held_out = rng.sample(possible, min(12, len(possible)))
            profile, masked = masked_profile(source, donor, units, other_units, held_out)
            if profile is None:
                record.update(accepted_temporal=False, temporal_reason="insufficient_dense_timing_support")
                donor_out.append(record)
                continue
            successes, failures = 0, 0
            for index in held_out:
                proposal = propose_unit(masked[index], profile, masked, other_units)
                if proposal is None:
                    continue
                expected = units[index]
                error = max(abs(proposal["start_ms"] - expected["start_ms"]), abs(proposal["end_ms"] - expected["end_ms"]))
                controls_out.append({"media_id": media, "donor_id": record["donor_id"], "unit_index": index,
                    "masked_boundary": "end", "expected_start_ms": expected["start_ms"], "expected_end_ms": expected["end_ms"],
                    "proposed_start_ms": proposal["start_ms"], "proposed_end_ms": proposal["end_ms"], "maximum_endpoint_error_ms": error})
                successes += error <= POLICY["control_endpoint_tolerance_ms"]
                failures += error > POLICY["control_endpoint_tolerance_ms"]
            record.update(temporal_masked_control_units=held_out, temporal_successful_controls=successes,
                          temporal_failed_controls=failures, complete_cue_matches=len(profile["signatures"]),
                          complete_cue_coverage=profile["complete_cue_coverage"], temporal_offset_ms=profile["offset_ms"])
            if successes < 3 or failures:
                record.update(accepted_temporal=False, temporal_reason="blind_boundary_control_failed")
                donor_out.append(record)
                continue
            record.update(accepted_temporal=True, temporal_reason="dense_timing_and_blind_controls_passed")
            donor_out.append(record)
            counts["accepted_temporal_donors"] += 1
            for unit in units:
                owners = [owner for owner in unit["owners"] if owner in actual and owner in eligible]
                if not owners:
                    continue
                queries = [unit]
                if unit["kind"] == "complete" and unit["end_ms"] - unit["start_ms"] > 120000:
                    queries = [{**unit, "kind": "missing_end", "end_ms": None},
                               {**unit, "kind": "missing_start", "start_ms": None}]
                for query in queries:
                    proposal = propose_unit(query, profile, masked, other_units)
                    if proposal is None:
                        continue
                    for owner in owners:
                        candidates[(media, owner)].append({**proposal, "media_id": media, "ordinal": owner,
                            "kind": "long_cue" if owner in target["long_ordinals"] else "missing",
                            "source_unit_recovery_mode": query["kind"], "donor_id": record["donor_id"],
                            "identity_anchor_count": profile["text_anchor_count"], "donor_source": record,
                            "source_unit_text_sha256": hashlib.sha256(unit["text"].encode()).hexdigest()})
        if number % 25 == 0:
            print(f"Checked cue clocks: {number}/{len(targets)} media", flush=True)
    repairs, unresolved = [], []
    for media, target in targets.items():
        kinds = {index: "missing" for index in target["missing_ordinals"]}
        kinds.update({index: "long_cue" for index in target["long_ordinals"]})
        for index, kind in kinds.items():
            proposals = candidates[(media, index)]
            best = consensus(proposals)
            if best is None:
                unresolved.append({"media_id": media, "ordinal": index, "kind": kind,
                    "reason": "conflicting_supported_candidates" if proposals else "no_supported_alternative_interval"})
                counts[f"unresolved_{kind}"] += 1
            else:
                repairs.append({**best, "kind": kind})
                counts[f"recovered_{kind}"] += 1
                counts[best["match_kind"]] += 1
    for name, rows in (("repairs.jsonl", repairs), ("unresolved.jsonl", unresolved),
                       ("cue-controls.jsonl", controls_out), ("cue-donor-assessments.jsonl", donor_out)):
        (args.output / name).write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows))
    summary = {"lexical_evidence_path": str(args.lexical), "lexical_policy": lexical_summary["policy"],
        "cue_policy": POLICY, "archives": lexical_summary["archives"], "counts": dict(counts),
        "base_sentences_sha256": lexical_summary["base_sentences_sha256"],
        "lexical_controls": lexical_summary["control_predictions"], "cue_control_predictions": len(controls_out),
        "repairs_sha256": hashlib.sha256((args.output / "repairs.jsonl").read_bytes()).hexdigest(),
        "repair_count": len(repairs)}
    (args.output / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lexical", type=Path, default=Path("artifacts/subtitle-time-recovery-lexical-v4"))
    parser.add_argument("--output", type=Path, default=Path("artifacts/subtitle-time-recovery-evidence-v4-final"))
    prepare(parser.parse_args())
