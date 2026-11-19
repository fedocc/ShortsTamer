"""Find evidence-backed timing proposals using other Russian subtitle variants."""

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import hashlib
from itertools import groupby
import json
from pathlib import Path
import random

import audit_opensubtitles as opus
from subtitle_alignment import POLICY, alignment, consensus, interval, parsed_rows, propose, source_boundaries
from validate_subtitle_corpus import records


ARCHIVES = {
    "v2024": ("https://object.pouta.csc.fi/OPUS-OpenSubtitles/v2024/raw/ru.zip", "data/raw/opensubtitles-v2024-ru-audit"),
    "v2018": ("https://object.pouta.csc.fi/OPUS-OpenSubtitles/v2018/raw/ru.zip", "data/raw/opensubtitles-v2018-ru-recovery"),
    "v2016": ("https://object.pouta.csc.fi/OPUS-OpenSubtitles/v2016/raw/ru.zip", "data/raw/opensubtitles-v2016-ru-recovery"),
}


def collect_targets(base, output):
    checksum = hashlib.sha256()
    targets = []
    for media, group in groupby(records(base / "sentences.jsonl.gz", checksum), key=lambda row: row["media_id"]):
        rows = list(group)
        missing = [row["ordinal"] for row in rows if row["timing_incomplete"]]
        long = [row["ordinal"] for row in rows if row["dialogue_text"] and any(s["end_ms"] - s["start_ms"] > 120000 for s in row["time_spans"])]
        if missing or long:
            targets.append({"media_id": media, "missing_ordinals": missing, "long_ordinals": long, "sentences": rows})
    expected = json.loads((base / "validation.json").read_text())["sentences_uncompressed_sha256"]
    if checksum.hexdigest() != expected:
        raise ValueError("Base sentence stream changed")
    (output / "targets.jsonl").write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in targets))
    return targets


def prepare(args):
    if args.output.exists():
        raise ValueError("Choose a new evidence directory")
    args.output.mkdir(parents=True)
    selected = {row["imdb_id"]: row for row in map(json.loads, (args.base / "selection.jsonl").read_text().splitlines())}
    targets = collect_targets(args.base, args.output)
    target_ids = {row["media_id"] for row in targets}
    excluded = {row["source_path"] for row in json.loads((args.base / "curation.json").read_text())["excluded_variants"]}
    archives = []
    donors_by_media = defaultdict(list)
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for version in args.archives:
            url, cache_path = ARCHIVES[version]
            cache = Path(cache_path)
            metadata, entries = opus.load_inventory(cache, url)
            matching = []
            for entry in entries:
                media = opus.media_metadata(entry)["imdb_id"]
                if media in target_ids and not (version == "v2024" and entry["name"] in excluded):
                    if version != "v2024" or entry["name"] != selected[media]["source_path"]:
                        matching.append(entry)
                        donors_by_media[media].append((version, entry, metadata, cache))
            print(f"{version}: {len(matching)} donor files for {len(target_ids)} affected media", flush=True)
            opus.warm_batch(matching, metadata, cache, pool)
            archives.append({"id": version, **metadata, "cache_dir": cache_path, "candidate_donor_files": len(matching)})
    counts = Counter()
    repairs = []
    controls = []
    unresolved = []
    assessments = []
    for source_number, target in enumerate(targets, 1):
        media = target["media_id"]
        source = target["sentences"]
        selected_row = selected[media]
        source_payload = (Path(ARCHIVES["v2024"][1]) / (hashlib.sha256(selected_row["source_path"].encode()).hexdigest() + ".xml")).read_bytes()
        bounds = source_boundaries(source_payload)
        kinds = {i: "missing" for i in target["missing_ordinals"]}
        for i in target["long_ordinals"]:
            kinds[i] = "long_cue"
        proposals = defaultdict(list)
        rejected = Counter()
        for version, entry, metadata, cache in donors_by_media[media]:
            donor_id = f"{version}:{entry['name']}"
            record = {"media_id": media, "donor_id": donor_id, "archive_id": version,
                      "source_path": entry["name"], "source_crc32": entry["crc32"], "source_bytes": entry["size"]}
            try:
                payload = opus.read_member(entry, metadata, cache)
                donor = parsed_rows(payload)
            except Exception as error:
                record.update(accepted=False, reason="unreadable_donor", error=type(error).__name__)
                assessments.append(record)
                rejected[record["reason"]] += 1
                continue
            record["source_xml_sha256"] = hashlib.sha256(payload).hexdigest()
            if payload == source_payload:
                record.update(accepted=False, reason="byte_identical_to_selected_source")
                assessments.append(record)
                rejected[record["reason"]] += 1
                continue
            initial = alignment(source, donor)
            if not initial["accepted"]:
                record.update(accepted=False, reason="insufficient_identity_or_order", identity_anchors=len(initial["anchors"]), identity_coverage=initial["identity_coverage"])
                assessments.append(record)
                rejected[record["reason"]] += 1
                continue
            possible_controls = [anchor["source_ordinal"] for anchor in initial["anchors"]
                                 if anchor["source_ordinal"] not in kinds and len(source[anchor["source_ordinal"]]["time_spans"]) == 1]
            sample_size = min(POLICY["maximum_control_queries"], max(0, len(initial["anchors"]) - POLICY["minimum_identity_anchors"]), len(possible_controls))
            rng = random.Random(f"{POLICY['seed']}:{media}:{donor_id}")
            held_out = rng.sample(possible_controls, sample_size)
            masked = list(source)
            for index in held_out:
                masked[index] = {**source[index], "time_spans": [], "timing_incomplete": True}
            profile = alignment(masked, donor)
            successful = 0
            failures = 0
            for index in held_out:
                proposal = propose(masked, donor, profile, index)
                if proposal is None:
                    continue
                expected = interval(source[index])
                error = max(abs(proposal["start_ms"] - expected[0]), abs(proposal["end_ms"] - expected[1]))
                controls.append({"media_id": media, "donor_id": donor_id, "ordinal": index,
                    "expected_start_ms": expected[0], "expected_end_ms": expected[1],
                    "proposed_start_ms": proposal["start_ms"], "proposed_end_ms": proposal["end_ms"],
                    "maximum_endpoint_error_ms": error})
                if error <= POLICY["control_endpoint_tolerance_ms"]:
                    successful += 1
                else:
                    failures += 1
            record.update(identity_anchors=len(profile["anchors"]), identity_coverage=profile["identity_coverage"],
                          masked_control_ordinals=held_out, successful_controls=successful, failed_controls=failures)
            if successful < POLICY["minimum_successful_controls"] or failures:
                record.update(accepted=False, reason="blind_control_check_failed")
                assessments.append(record)
                rejected[record["reason"]] += 1
                continue
            record.update(accepted=True, reason="identity_and_blind_controls_passed")
            assessments.append(record)
            counts["accepted_donors"] += 1
            for index, kind in kinds.items():
                proposal = propose(masked, donor, profile, index, bounds[index], kind == "long_cue")
                if proposal is not None:
                    proposals[index].append({**proposal, "donor_id": donor_id,
                        "identity_anchor_count": len(profile["anchors"]), "donor_source": record})
        for index, kind in kinds.items():
            best = consensus(proposals[index])
            if best is None:
                reason = "no_other_russian_variant" if not donors_by_media[media] else "conflicting_donor_predictions" if proposals[index] else "no_supported_text_and_clock_alignment"
                unresolved.append({"media_id": media, "ordinal": index, "kind": kind, "reason": reason,
                                   "candidate_donors": len(donors_by_media[media]), "donor_rejections": dict(rejected)})
                counts[f"unresolved_{kind}"] += 1
            else:
                repairs.append({"media_id": media, "ordinal": index, "kind": kind, **best})
                counts[f"recovered_{kind}"] += 1
        if source_number % 20 == 0:
            print(f"Aligned {source_number}/{len(targets)} media; repairs {len(repairs)}", flush=True)
    for name, rows in (("repairs.jsonl", repairs), ("controls.jsonl", controls), ("unresolved.jsonl", unresolved), ("donor-assessments.jsonl", assessments)):
        (args.output / name).write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows))
    summary = {"created_at": datetime.now(timezone.utc).isoformat(), "policy": POLICY, "archives": archives,
               "target_sources": len(targets), "target_missing_rows": sum(len(row["missing_ordinals"]) for row in targets),
               "target_long_rows": sum(len(row["long_ordinals"]) for row in targets), "counts": dict(counts),
               "repair_count": len(repairs), "control_predictions": len(controls),
               "donor_files_checked": len(assessments),
               "base_sentences_sha256": json.loads((args.base / "validation.json").read_text())["sentences_uncompressed_sha256"],
               "repairs_sha256": hashlib.sha256((args.output / "repairs.jsonl").read_bytes()).hexdigest()}
    (args.output / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, default=Path("artifacts/opensubtitles-ru-annotated-v3"))
    parser.add_argument("--output", type=Path, default=Path("artifacts/subtitle-time-recovery-lexical-v4"))
    parser.add_argument("--archives", nargs="+", choices=sorted(ARCHIVES), default=["v2024", "v2018", "v2016"])
    parser.add_argument("--workers", type=int, default=8)
    prepare(parser.parse_args())
