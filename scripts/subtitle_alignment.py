"""Conservative alignment of subtitle variants, separate from product retrieval."""

from bisect import bisect_left
from collections import Counter, defaultdict
import hashlib
from statistics import median
import xml.etree.ElementTree as ET

from build_subtitle_corpus import normalize
from subtitle_cleanup import annotate_text, clock, parse_timeline


POLICY = {"version": 1, "minimum_identity_anchors": 20, "minimum_identity_coverage": 0.10,
          "minimum_monotonic_ratio": 0.80, "minimum_anchor_words": 4,
          "minimum_anchor_characters": 20, "context_radius_sentences": 30,
          "maximum_offset_spread_ms": 1500, "maximum_anchor_residual_ms": 1000,
          "maximum_source_boundary_error_ms": 1200, "maximum_donor_duration_ms": 120000,
          "maximum_candidate_disagreement_ms": 1200, "maximum_donor_run": 3,
          "control_endpoint_tolerance_ms": 1500, "minimum_successful_controls": 3,
          "maximum_control_queries": 8, "seed": 20261119}


def parsed_rows(payload):
    result = annotate_text(parse_timeline(payload))
    for ordinal, row in enumerate(result):
        row["ordinal"] = ordinal
    return result


def interval(row):
    spans = row["time_spans"]
    if row["timing_incomplete"] or not spans or any(s["end_ms"] - s["start_ms"] > 120000 for s in spans):
        return None
    ordered = sorted(set((s["start_ms"], s["end_ms"]) for s in spans))
    end = ordered[0][1]
    for start, point in ordered[1:]:
        if start > end + 15000:
            return None
        end = max(end, point)
    return ordered[0][0], end


def source_boundaries(payload):
    result = []
    for element in ET.fromstring(payload).findall("s"):
        if not "".join(element.itertext()).strip():
            continue
        bounds = {}
        children = list(element)
        if children:
            first, last = children[0], children[-1]
            if not (element.text or "").strip() and first.tag == "time" and first.get("id", "").endswith("S"):
                point, _ = clock(first.get("value", ""))
                if point is not None:
                    bounds["start_ms"] = point
            if last.tag == "time" and last.get("id", "").endswith("E") and not (last.tail or "").strip():
                point, _ = clock(last.get("value", ""))
                if point is not None:
                    bounds["end_ms"] = point
        result.append(bounds)
    return result


def lexical(row):
    return normalize(row["text"])


def monotonic_anchors(anchors):
    tails, tails_at, previous = [], [], []
    for index, anchor in enumerate(anchors):
        value = anchor["donor_ordinal"]
        position = bisect_left(tails, value)
        previous.append(tails_at[position - 1] if position else -1)
        if position == len(tails):
            tails.append(value)
            tails_at.append(index)
        else:
            tails[position], tails_at[position] = value, index
    result = []
    cursor = tails_at[-1] if tails_at else -1
    while cursor >= 0:
        result.append(anchors[cursor])
        cursor = previous[cursor]
    return result[::-1]


def alignment(source, donor):
    source_texts, donor_texts = [lexical(row) for row in source], [lexical(row) for row in donor]
    sc, dc = Counter(source_texts), Counter(donor_texts)
    donor_positions = {text: index for index, text in enumerate(donor_texts) if dc[text] == 1}
    eligible = []
    anchors = []
    for index, (text, row) in enumerate(zip(source_texts, source)):
        own = interval(row)
        if not own or row["content_role"] != "content" or len(text.split()) < POLICY["minimum_anchor_words"] or len(text) < POLICY["minimum_anchor_characters"]:
            continue
        eligible.append(index)
        if sc[text] != 1 or text not in donor_positions:
            continue
        other_index = donor_positions[text]
        other = interval(donor[other_index])
        if other is None or donor[other_index]["content_role"] != "content":
            continue
        ds, de = own[0] - other[0], own[1] - other[1]
        if abs(ds - de) > POLICY["maximum_offset_spread_ms"]:
            continue
        anchors.append({"source_ordinal": index, "donor_ordinal": other_index,
                        "delta_start_ms": ds, "delta_end_ms": de})
    ordered = monotonic_anchors(anchors)
    coverage = len(ordered) / max(1, len(eligible))
    accepted = len(ordered) >= POLICY["minimum_identity_anchors"] and coverage >= POLICY["minimum_identity_coverage"] and len(ordered) / max(1, len(anchors)) >= POLICY["minimum_monotonic_ratio"]
    index = defaultdict(list)
    for start in range(len(donor)):
        for end in range(start + 1, min(start + POLICY["maximum_donor_run"], len(donor)) + 1):
            text = " ".join(part for part in donor_texts[start:end] if part)
            if text:
                index[text].append((start, end))
    return {"accepted": accepted, "anchors": ordered, "eligible_source_sentences": len(eligible),
            "identity_coverage": coverage, "raw_anchor_count": len(anchors),
            "source_texts": source_texts, "donor_texts": donor_texts, "donor_index": index}


def local_context(profile, start, end, donor_start, donor_end, total):
    anchors = profile["anchors"]
    radius = POLICY["context_radius_sentences"]
    before = [a for a in anchors if start - radius <= a["source_ordinal"] < start][-3:]
    after = [a for a in anchors if end <= a["source_ordinal"] < end + radius][:3]
    if len(before) >= 2 and len(after) >= 2:
        chosen = before + after
        mode = "bracketed"
    elif start < 5 and len(after) >= 3:
        chosen, mode = after, "source_beginning"
    elif end > total - 5 and len(before) >= 3:
        chosen, mode = before, "source_end"
    else:
        return None
    if before and before[-1]["donor_ordinal"] >= donor_start:
        return None
    if after and after[0]["donor_ordinal"] < donor_end:
        return None
    deltas = [anchor[key] for anchor in chosen for key in ("delta_start_ms", "delta_end_ms")]
    offset = round(median(deltas))
    error = max(abs(delta - offset) for delta in deltas)
    if max(deltas) - min(deltas) > POLICY["maximum_offset_spread_ms"] or error > POLICY["maximum_anchor_residual_ms"]:
        return None
    return {"anchors": chosen, "offset_ms": offset, "anchor_residual_ms": error, "context_mode": mode}


def boundary_compatible(start, end, bounds, long_target=False):
    errors = []
    if "start_ms" in bounds:
        errors.append(abs(start - bounds["start_ms"]))
    if "end_ms" in bounds:
        errors.append(abs(end - bounds["end_ms"]))
    if not errors:
        return True
    broken_pair = bounds.get("start_ms", -1) >= bounds.get("end_ms", 10**15)
    error = min(errors) if long_target or broken_pair else max(errors)
    return error <= POLICY["maximum_source_boundary_error_ms"]


def propose(source, donor, profile, ordinal, bounds=None, long_target=False):
    if not profile["accepted"] or not lexical(source[ordinal]):
        return None
    proposals = []
    for start in range(max(0, ordinal - 2), ordinal + 1):
        for end in range(ordinal + 1, min(start + 3, len(source)) + 1):
            text = " ".join(part for part in profile["source_texts"][start:end] if part)
            for donor_start, donor_end in profile["donor_index"].get(text, []):
                context = local_context(profile, start, end, donor_start, donor_end, len(source))
                if context is None:
                    continue
                rows = donor[donor_start:donor_end]
                observed = [span for row in rows for span in row["time_spans"]]
                if any(interval(row) is None for row in rows):
                    continue
                distinct = sorted(set((s["start_ms"], s["end_ms"]) for s in observed))
                if end - start > 1 and len(distinct) != 1:
                    continue
                first, last = min(s[0] for s in distinct), max(s[1] for s in distinct)
                mapped_start, mapped_end = first + context["offset_ms"], last + context["offset_ms"]
                if mapped_start < 0 or sum(end - start for start, end in distinct) > POLICY["maximum_donor_duration_ms"]:
                    continue
                if not boundary_compatible(mapped_start, mapped_end, bounds or {}, long_target):
                    continue
                proposals.append({**context, "source_sentence_start": start, "source_sentence_end": end,
                    "donor_sentence_start": donor_start, "donor_sentence_end": donor_end,
                    "normalized_text_sha256": hashlib.sha256(text.encode()).hexdigest(),
                    "donor_time_spans": sorted({(s["start_marker"], s["end_marker"], s["start_ms"], s["end_ms"]) for s in observed}),
                    "start_ms": mapped_start, "end_ms": mapped_end,
                    "match_kind": "exact_sentence" if end - start == 1 and donor_end - donor_start == 1 else "exact_text_with_shared_cue"})
    if not proposals:
        return None
    spread = max(max(p[key] for p in proposals) - min(p[key] for p in proposals) for key in ("start_ms", "end_ms"))
    if spread > POLICY["maximum_candidate_disagreement_ms"]:
        return None
    return min(proposals, key=lambda p: (p["match_kind"] != "exact_sentence", p["anchor_residual_ms"],
                                        p["source_sentence_end"] - p["source_sentence_start"],
                                        p["donor_sentence_end"] - p["donor_sentence_start"], p["donor_sentence_start"]))


def consensus(proposals):
    if not proposals:
        return None
    if any(max(p[key] for p in proposals) - min(p[key] for p in proposals) > POLICY["maximum_candidate_disagreement_ms"] for key in ("start_ms", "end_ms")):
        return None
    best = min(proposals, key=lambda p: (p["match_kind"] != "exact_sentence", p["anchor_residual_ms"],
                                      -p["identity_anchor_count"], p["donor_id"]))
    return {**best, "agreeing_donor_ids": sorted({p["donor_id"] for p in proposals})}
