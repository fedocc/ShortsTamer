"""Lossless subtitle annotations: retain source text and expose supported time ranges."""

import re
import xml.etree.ElementTree as ET

from build_subtitle_corpus import parse_time


POLICY = {"merge_gap_ms": 15000, "review_cue_over_ms": 120000,
          "credit_edge_sentences": 25, "version": 1}
FORMATTING = re.compile(r"\{\\[^{}]*\}|</?(?:i|b|u|font)(?:\s+[^<>]*)?>", re.I)
POSSIBLE_CREDIT = re.compile(
    r"субтитр|перевод|редактор|редакци|синхронизац|тайминг|координатор|"
    r"https?://|www\.|opensubtitles|notabenoid|lostfilm|addic7ed|subscene", re.I,
)
CREDIT_LABEL = re.compile(
    r"^(?:русские\s+)?(?:субтитры|перевод(?:чики|чик|или)?|"
    r"перевод\s+и\s+(?:субтитры|редакция)|перевод\s+субтитров|"
    r"синхронизация|тайминг|координатор|корректор|редактор)\s*[:—-]\s*", re.I,
)
EXPLICIT_CREDIT = re.compile(
    r"^(?:русские\s+)?субтитры\s+(?:подготовлены|созданы|предоставлены|от|компании)\b|"
    r"^(?:перевод\s+и\s+)?(?:редакция\s+)?субтитров?\s*[:—-]|"
    r"^(?:русские\s+субтитры|переводчики|перевод\s+субтитров)\s+"
    r"[A-Za-z][A-Za-z0-9_.@,\s&-]*$", re.I,
)
KNOWN_SUBTITLE_SITE = re.compile(r"^(?:https?://)?(?:www\.)?(?:opensubtitles|notabenoid|addic7ed|subscene)\.[\w./-]+\s*$", re.I)
EMBEDDED_SRT = re.compile(r"\d{1,2}:\d{2}:\d{2}[,.]\d{3}\s*(?:-->|\.\.\.)\s*\d{1,2}:\d{2}:\d{2}[,.]\d{3}")


def clock(value):
    """Repair whitespace within numeric fields only; never infer a missing endpoint."""
    point = parse_time(value)
    if point is not None:
        return point, None
    compact = re.sub(r"\s+", "", value)
    point = parse_time(compact)
    if point is not None and compact != value:
        return point, {"raw": value, "normalized": compact, "reason": "numeric_whitespace"}
    return None, None


def parse_timeline(payload):
    root = ET.fromstring(payload)
    result = []
    owners = set()
    incomplete = set()
    active = None
    marker_index = -1
    for element in root.findall("s"):
        text = " ".join(" ".join(element.itertext()).split())
        ordinal = len(result) if text else None
        if ordinal is not None:
            result.append({"text": text, "time_spans": [], "time_repairs": []})
        if ordinal is not None and (element.text or "").strip():
            owners.add(ordinal)
        for child in element:
            if child.tag == "time":
                marker_index += 1
                point, repair = clock(child.get("value", ""))
                marker = child.get("id", "")
                if marker.endswith("S"):
                    incomplete.update(owners)
                    owners.clear()
                    active = (marker_index, point, repair)
                elif marker.endswith("E"):
                    if active is not None and active[1] is not None and point is not None and active[1] < point:
                        span = {"start_ms": active[1], "end_ms": point,
                                "start_marker": active[0], "end_marker": marker_index}
                        for owner in owners:
                            result[owner]["time_spans"].append(span)
                            for fix, index in ((active[2], active[0]), (repair, marker_index)):
                                if fix:
                                    result[owner]["time_repairs"].append({**fix, "marker_index": index})
                    else:
                        incomplete.update(owners)
                    owners.clear()
                    active = None
            elif ordinal is not None and "".join(child.itertext()).strip():
                owners.add(ordinal)
            if ordinal is not None and (child.tail or "").strip():
                owners.add(ordinal)
    incomplete.update(owners)
    for ordinal, row in enumerate(result):
        row["timing_incomplete"] = ordinal in incomplete or not row["time_spans"]
    return result


def without_spans(text, spans):
    pieces = []
    previous = 0
    for span in sorted(spans, key=lambda item: item["start"]):
        pieces.append(text[previous:span["start"]])
        previous = span["end"]
    pieces.append(text[previous:])
    return " ".join("".join(pieces).split())


def nickname_list(text):
    if not text or text.endswith(".") or any(character in text for character in '!?«»"'):
        return False
    # Names following an explicit credit heading; ordinary Russian sentences stay intact.
    latin = sum(character.isascii() and character.isalpha() for character in text)
    cyrillic = sum("а" <= character.casefold() <= "я" for character in text)
    name_shape = len(text.split()) == 1 or bool(re.search(r"[,;@_\d]", text))
    return name_shape and latin > 0 and latin >= cyrillic and len(text.split()) <= 80


def annotate_text(items):
    credit_cues = set()
    for index, item in enumerate(items):
        raw = item["text"]
        removed = [{"start": match.start(), "end": match.end(), "kind": "formatting"}
                   for match in FORMATTING.finditer(raw)]
        cleaned = without_spans(raw, removed)
        edge = index < POLICY["credit_edge_sentences"] or index >= len(items) - POLICY["credit_edge_sentences"]
        label = CREDIT_LABEL.match(cleaned)
        payload = cleaned[label.end():] if label else None
        explicit = bool(EXPLICIT_CREDIT.search(cleaned) or KNOWN_SUBTITLE_SITE.fullmatch(cleaned))
        generic_translation = bool(label and re.fullmatch(r"перевод\s*[:—-]\s*", label.group(), re.I))
        labeled = bool(label and edge and (not payload or (nickname_list(payload) and
                       (not generic_translation or re.search(r"[,;@_\d]", payload)))))
        same_credit_cue = bool(item["time_spans"] and all(
            (span["start_marker"], span["end_marker"]) in credit_cues for span in item["time_spans"]))
        continuation = same_credit_cue and nickname_list(cleaned)
        multiple_cues = len({(span["start_marker"], span["end_marker"]) for span in item["time_spans"]}) > 1
        confirmed = (explicit or labeled or continuation) and not multiple_cues and not EMBEDDED_SRT.search(raw)
        if confirmed:
            removed = [{"start": 0, "end": len(raw), "kind": "subtitle_credit"}]
            credit_cues.update((span["start_marker"], span["end_marker"]) for span in item["time_spans"])
        reviews = []
        if POSSIBLE_CREDIT.search(cleaned) and not confirmed:
            reviews.append("possible_credit_retained")
        if EMBEDDED_SRT.search(raw):
            reviews.append("embedded_srt_retained")
        if re.search(r"\\(?:pos|fad|frz|kf|cH)|\d+\)\}", cleaned):
            reviews.append("damaged_formatting_retained")
        item.update(dialogue_text="" if confirmed else cleaned,
                    content_role="subtitle_credit" if confirmed else "content",
                    removed_spans=removed, review_reasons=reviews)
    return items


def ranges(spans):
    result = []
    for start, end in sorted(set((span["start_ms"], span["end_ms"]) for span in spans)):
        if result and start <= result[-1][1] + POLICY["merge_gap_ms"]:
            result[-1][1] = max(result[-1][1], end)
        else:
            result.append([start, end])
    return result


def timing(items):
    content = [item for item in items if item["dialogue_text"]]
    spans = [span for item in content for span in item.get("effective_time_spans", item["time_spans"])]
    available = ranges(spans)
    if not content:
        status = "service_only"
    elif any(span["end_ms"] - span["start_ms"] > POLICY["review_cue_over_ms"] for span in spans):
        status = "review_long_cue"
    elif any(item.get("effective_timing_incomplete", item["timing_incomplete"]) for item in content):
        status = "partial" if available else "missing"
    elif len(available) > 1:
        status = "multiple_ranges"
    else:
        status = "contiguous"
    return {"time_ranges": available, "time_status": status,
            "start_ms": available[0][0] if status == "contiguous" else None,
            "end_ms": available[0][1] if status == "contiguous" else None}
