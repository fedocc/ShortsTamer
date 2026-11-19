"""Recover one missing cue boundary from a densely matching subtitle timeline."""

from bisect import bisect_left
from statistics import median
import xml.etree.ElementTree as ET

from build_subtitle_corpus import normalize
from subtitle_alignment import alignment
from subtitle_cleanup import clock


POLICY = {"minimum_text_anchors": 6, "minimum_complete_cue_matches": 100,
          "minimum_complete_cue_coverage": 0.25, "timing_tolerance_ms": 250,
          "maximum_word_ratio": 2.0, "context_radius_cues": 20,
          "minimum_local_before": 2, "minimum_local_after": 2,
          "control_endpoint_tolerance_ms": 500}


def cue_units(payload):
    events, markers, texts = [], [], []
    for element in ET.fromstring(payload).findall("s"):
        text = " ".join(" ".join(element.itertext()).split())
        owner = len(texts) if text else None
        if owner is not None:
            texts.append(text)
        if owner is not None and (element.text or "").strip():
            events.append((owner, element.text))
        for child in element:
            if child.tag == "time":
                value, _ = clock(child.get("value", ""))
                markers.append({"event": len(events), "id": child.get("id", ""), "point": value})
                events.append(None)
            elif owner is not None and "".join(child.itertext()).strip():
                events.append((owner, "".join(child.itertext())))
            if owner is not None and (child.tail or "").strip():
                events.append((owner, child.tail))
    units = []
    ownership = [[] for _ in texts]
    covered = set()
    for index, (left, right) in enumerate(zip(markers, markers[1:])):
        positions = [p for p in range(left["event"] + 1, right["event"]) if events[p] is not None]
        if not positions:
            continue
        owners = sorted({events[p][0] for p in positions})
        text = " ".join(" ".join(events[p][1] for p in positions).split())
        kind = "complete" if left["id"].endswith("S") and right["id"].endswith("E") and left["point"] is not None and right["point"] is not None and left["point"] < right["point"] else "missing_end" if left["id"].endswith("S") and right["id"].endswith("S") else "missing_start" if left["id"].endswith("E") and right["id"].endswith("E") else "unsupported"
        unit = {"unit_index": len(units), "start_marker": index, "end_marker": index + 1,
                "start_ms": left["point"] if kind in {"complete", "missing_end"} else None,
                "end_ms": right["point"] if kind in {"complete", "missing_start"} else None,
                "next_start_ms": right["point"] if kind == "missing_end" else None,
                "previous_end_ms": left["point"] if kind == "missing_start" else None,
                "kind": kind, "owners": owners, "text": text}
        if kind == "complete":
            following = markers[index + 2] if index + 2 < len(markers) else {}
            previous = markers[index - 1] if index else {}
            unit["next_start_ms"] = following.get("point") if following.get("id", "").endswith("S") else None
            unit["previous_end_ms"] = previous.get("point") if previous.get("id", "").endswith("E") else None
        units.append(unit)
        for owner in owners:
            ownership[owner].append(unit["unit_index"])
        covered.update(positions)
    unplaced = {event[0] for index, event in enumerate(events) if event is not None and index not in covered}
    eligible_owner = {owner for owner, values in enumerate(ownership) if len(values) == 1 and owner not in unplaced}
    return units, eligible_owner


def complete(unit):
    return unit["kind"] == "complete" and 0 < unit["end_ms"] - unit["start_ms"] <= 120000


def timeline_profile(source_rows, donor_rows, source_units, donor_units):
    text_profile = alignment(source_rows, donor_rows)
    anchors = text_profile["anchors"]
    if len(anchors) < POLICY["minimum_text_anchors"]:
        return None
    offset = round(median(row["delta_start_ms"] for row in anchors))
    donor = sorted([unit for unit in donor_units if complete(unit)], key=lambda unit: unit["start_ms"])
    starts = [unit["start_ms"] + offset for unit in donor]
    signatures = []
    distinct = set()
    source_complete = [unit for unit in source_units if complete(unit)]
    for unit in source_complete:
        signature = (unit["start_ms"], unit["end_ms"])
        if signature in distinct:
            continue
        distinct.add(signature)
        position = bisect_left(starts, unit["start_ms"] - POLICY["timing_tolerance_ms"])
        candidates = []
        for other in donor[position:position + 8]:
            if other["start_ms"] + offset > unit["start_ms"] + POLICY["timing_tolerance_ms"]:
                break
            if abs(other["end_ms"] + offset - unit["end_ms"]) <= POLICY["timing_tolerance_ms"]:
                candidates.append(other)
        if len(candidates) == 1:
            signatures.append({"source_unit": unit["unit_index"], "donor_unit": candidates[0]["unit_index"]})
    coverage = len(signatures) / max(1, len(distinct))
    if len(signatures) < POLICY["minimum_complete_cue_matches"] or coverage < POLICY["minimum_complete_cue_coverage"]:
        return None
    return {"offset_ms": offset, "signatures": signatures, "complete_cue_coverage": coverage,
            "text_anchor_count": len(anchors), "donor_units": donor}


def propose_unit(unit, profile, source_units, donor_units):
    if profile is None or unit["kind"] not in {"missing_start", "missing_end"}:
        return None
    before = [row for row in profile["signatures"] if unit["unit_index"] - 20 <= row["source_unit"] < unit["unit_index"]][-3:]
    after = [row for row in profile["signatures"] if unit["unit_index"] < row["source_unit"] <= unit["unit_index"] + 20][:3]
    if len(before) < 2 or len(after) < 2:
        return None
    offset = profile["offset_ms"]
    tolerance = POLICY["timing_tolerance_ms"]
    possibilities = []
    for other in profile["donor_units"]:
        if not before[-1]["donor_unit"] < other["unit_index"] < after[0]["donor_unit"]:
            continue
        if unit["kind"] == "missing_end":
            if unit["next_start_ms"] is None or other["next_start_ms"] is None:
                continue
            if abs(other["start_ms"] + offset - unit["start_ms"]) > tolerance or abs(other["next_start_ms"] + offset - unit["next_start_ms"]) > tolerance:
                continue
            start, end = unit["start_ms"], other["end_ms"] + offset
        else:
            if unit["previous_end_ms"] is None or other["previous_end_ms"] is None:
                continue
            if abs(other["end_ms"] + offset - unit["end_ms"]) > tolerance or abs(other["previous_end_ms"] + offset - unit["previous_end_ms"]) > tolerance:
                continue
            start, end = other["start_ms"] + offset, unit["end_ms"]
        words, other_words = len(normalize(unit["text"]).split()), len(normalize(other["text"]).split())
        if min(words, other_words) == 0 or not 0.5 <= words / other_words <= 2.0 or start < 0 or start >= end:
            continue
        possibilities.append({"source_unit_index": unit["unit_index"], "donor_unit_index": other["unit_index"],
            "offset_ms": offset, "start_ms": start, "end_ms": end,
            "known_source_boundary": "start" if unit["kind"] == "missing_end" else "end",
            "signature_context": before + after, "complete_cue_matches": len(profile["signatures"]),
            "complete_cue_coverage": profile["complete_cue_coverage"], "text_anchor_count": profile["text_anchor_count"],
            "donor_time_spans": [[other["start_marker"], other["end_marker"], other["start_ms"], other["end_ms"]]],
            "match_kind": "same_cue_timing_different_translation", "anchor_residual_ms": tolerance})
    return possibilities[0] if len(possibilities) == 1 else None
