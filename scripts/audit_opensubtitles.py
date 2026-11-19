"""Inspect the Russian OPUS archive and count distinct timed text fragments.

Uses Python's standard library. Downloads the ZIP directory and selected members
through HTTP Range requests, keeping subtitle text outside version control.
"""

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
import gzip
import hashlib
import io
import json
from pathlib import Path
import random
import re
import struct
import time
import unicodedata
import urllib.error
import urllib.request
import xml.etree.ElementTree as ET
import zipfile
import zlib
from zoneinfo import ZoneInfo


ARCHIVE_URL = "https://object.pouta.csc.fi/OPUS-OpenSubtitles/v2024/raw/ru.zip"
SEED = 20260605
POPULAR_TITLES = {
    "tt0111161": "Побег из Шоушенка",
    "tt0137523": "Бойцовский клуб",
    "tt0133093": "Матрица",
    "tt1375666": "Начало",
    "tt0816692": "Интерстеллар",
    "tt0120338": "Титаник",
    "tt0110912": "Криминальное чтиво",
    "tt0241527": "Гарри Поттер и философский камень",
    "tt4154796": "Мстители. Финал",
    "tt1160419": "Дюна (2021)",
    "tt0903747": "Во все тяжкие",
    "tt0944947": "Игра престолов",
    "tt0108778": "Друзья",
    "tt0898266": "Теория большого взрыва",
    "tt0386676": "Офис (США)",
    "tt4574334": "Очень странные дела",
    "tt3032476": "Лучше звоните Солу",
    "tt1475582": "Шерлок",
    "tt2861424": "Рик и Морти",
    "tt13443470": "Уэнсдей",
    "tt0118767": "Брат",
    "tt0238883": "Брат 2",
    "tt15239678": "Дюна. Часть вторая (2024)",
    "tt15398776": "Оппенгеймер (2023)",
    "tt1517268": "Барби (2023)",
    "tt12637874": "Фоллаут (2024)",
    "tt3581920": "Одни из нас (2023)",
    "tt10919420": "Игра в кальмара",
    "tt11280740": "Разделение",
    "tt11198330": "Дом Дракона",
    "tt28607951": "Анора (2024)",
    "tt12299608": "Микки 17 (2025)",
}


def get_bytes(url, start, size, archive_size, etag):
    end = min(start + size, archive_size) - 1
    if start < 0 or end < start or size > 64 * 1024 * 1024:
        raise ValueError("Invalid or oversized archive range")
    request = urllib.request.Request(
        url,
        headers={"Range": f"bytes={start}-{end}", "If-Match": etag},
    )
    for attempt in range(3):
        try:
            with urllib.request.urlopen(request, timeout=60) as response:
                expected = f"bytes {start}-{end}/{archive_size}"
                if response.status != 206 or response.headers.get("Content-Range") != expected:
                    raise ValueError("Server did not return the requested byte range")
                result = response.read(end - start + 2)
            if len(result) != end - start + 1:
                raise ValueError("Truncated archive range")
            return result
        except (urllib.error.URLError, TimeoutError, OSError):
            if attempt == 2:
                raise
            time.sleep(attempt + 1)


class RangeReader(io.RawIOBase):
    def __init__(self, metadata):
        self.metadata = metadata
        self.position = 0

    def seekable(self):
        return True

    def tell(self):
        return self.position

    def seek(self, offset, whence=0):
        origins = {0: 0, 1: self.position, 2: self.metadata["size"]}
        self.position = origins[whence] + offset
        return self.position

    def read(self, size=-1):
        available = self.metadata["size"] - self.position
        size = min(size, available) if size >= 0 else available
        if size <= 0:
            return b""
        result = get_bytes(
            self.metadata["url"], self.position, size,
            self.metadata["size"], self.metadata["etag"],
        )
        self.position += len(result)
        return result


def load_inventory(cache, url=ARCHIVE_URL):
    cache.mkdir(parents=True, exist_ok=True)
    with urllib.request.urlopen(
        urllib.request.Request(url, method="HEAD"), timeout=45
    ) as response:
        metadata = {
            "url": response.url,
            "size": int(response.headers["Content-Length"]),
            "etag": response.headers["ETag"],
        }
    inventory_path = cache / "inventory.json"
    if inventory_path.exists():
        existing = json.loads(inventory_path.read_text())
        if existing["archive"] == metadata:
            return metadata, existing["entries"]
    with zipfile.ZipFile(RangeReader(metadata)) as archive:
        entries = [
            {
                "name": item.filename,
                "offset": item.header_offset,
                "compressed_size": item.compress_size,
                "size": item.file_size,
                "crc32": item.CRC,
                "compression": item.compress_type,
            }
            for item in archive.infolist()
            if item.filename.endswith(".xml")
        ]
    inventory_path.write_text(json.dumps({"archive": metadata, "entries": entries}))
    return metadata, entries


def media_key(entry):
    return entry["name"].split("/")[-2]


def media_metadata(entry):
    parts = media_key(entry).split("_")
    result = {"imdb_id": "tt" + parts[0].zfill(7)}
    if len(parts) == 4:
        result.update(
            series_imdb_id="tt" + parts[1].zfill(7),
            season=int(parts[2]), episode=int(parts[3]),
        )
    return result


def decode_member(raw, entry):
    if raw[:4] != b"PK\x03\x04":
        raise ValueError("Invalid local ZIP header")
    name_size, extra_size = struct.unpack_from("<HH", raw, 26)
    data_start = 30 + name_size + extra_size
    compressed = raw[data_start:data_start + entry["compressed_size"]]
    if entry["compression"] == zipfile.ZIP_DEFLATED:
        payload = zlib.decompress(compressed, -15)
    elif entry["compression"] == zipfile.ZIP_STORED:
        payload = compressed
    else:
        raise ValueError("Unsupported ZIP compression")
    if len(payload) != entry["size"] or zlib.crc32(payload) != entry["crc32"]:
        raise ValueError("Subtitle checksum mismatch")
    return payload


def cache_path(entry, cache):
    return cache / (hashlib.sha256(entry["name"].encode()).hexdigest() + ".xml")


def save_member(payload, entry, cache):
    cached = cache_path(entry, cache)
    temporary = cached.with_suffix(".tmp")
    temporary.write_bytes(payload)
    temporary.replace(cached)


def read_member(entry, metadata, cache):
    cached = cache_path(entry, cache)
    if cached.exists():
        payload = cached.read_bytes()
        if len(payload) == entry["size"] and zlib.crc32(payload) == entry["crc32"]:
            return payload
    raw = get_bytes(
        metadata["url"], entry["offset"], entry["compressed_size"] + 4096,
        metadata["size"], metadata["etag"],
    )
    payload = decode_member(raw, entry)
    save_member(payload, entry, cache)
    return payload


def warm_batch(entries, metadata, cache, pool):
    pending = sorted(
        (entry for entry in entries if not cache_path(entry, cache).exists()),
        key=lambda entry: entry["offset"],
    )
    groups = []
    for entry in pending:
        end = entry["offset"] + entry["compressed_size"] + 4096
        if groups and end - groups[-1][0]["offset"] <= 32 * 1024 * 1024:
            last = groups[-1][-1]
            gap = entry["offset"] - last["offset"] - last["compressed_size"]
            if gap <= 512 * 1024:
                groups[-1].append(entry)
                continue
        groups.append([entry])

    def download_group(group):
        start = group[0]["offset"]
        last = group[-1]
        size = last["offset"] + last["compressed_size"] + 4096 - start
        raw = get_bytes(metadata["url"], start, size, metadata["size"], metadata["etag"])
        for entry in group:
            payload = decode_member(raw[entry["offset"] - start:], entry)
            save_member(payload, entry, cache)

    for result in pool.map(download_group, groups):
        pass


def milliseconds(value):
    hours, minutes, seconds, fraction = re.split(r"[:,.]", value)
    return ((int(hours) * 60 + int(minutes)) * 60 + int(seconds)) * 1000 + int(fraction.ljust(3, "0")[:3])


def parse_sentences(payload):
    root = ET.fromstring(payload)
    sentences = []
    for sentence in root.findall("s"):
        times = sentence.findall("time")
        if len(times) < 2:
            continue
        text = " ".join(" ".join(sentence.itertext()).split())
        start = milliseconds(times[0].attrib["value"])
        end = milliseconds(times[-1].attrib["value"])
        if text and 0 <= start < end:
            sentences.append({"start_ms": start, "end_ms": end, "text": text})
    return root.findtext("meta/subtitle/language"), sentences


def make_fragments(sentences):
    # Four consecutive XML sentences per window, with no overlap between windows.
    for offset in range(0, len(sentences) - 3, 4):
        window = sentences[offset:offset + 4]
        if any(
            second["start_ms"] < first["start_ms"]
            or second["start_ms"] - first["end_ms"] > 15000
            for first, second in zip(window, window[1:])
        ):
            continue
        duration = window[-1]["end_ms"] - window[0]["start_ms"]
        text = " ".join(sentence["text"] for sentence in window)
        normalized = " ".join(re.findall(
            r"[^\W_]+", unicodedata.normalize("NFKC", text).casefold().replace("ё", "е")
        ))
        letters = [character for character in normalized if character.isalpha()]
        cyrillic = sum("а" <= character <= "я" for character in letters)
        if not 1000 <= duration <= 60000 or len(normalized.split()) < 8:
            continue
        if len(normalized) < 40 or not letters or cyrillic / len(letters) < 0.65:
            continue
        if "http" in text.lower() or "www." in text.lower():
            continue
        yield {
            "sentence_offset": offset,
            "start_ms": window[0]["start_ms"],
            "end_ms": window[-1]["end_ms"],
            "text": text,
            "normalized_sha256": hashlib.sha256(normalized.encode()).hexdigest(),
        }


def inspect_member(entry, metadata, cache):
    try:
        language, sentences = parse_sentences(read_member(entry, metadata, cache))
        if language != "Russian":
            raise ValueError(f"Unexpected metadata language {language}")
        return entry, list(make_fragments(sentences)), len(sentences), None
    except (ValueError, KeyError, ET.ParseError, urllib.error.URLError, OSError) as error:
        return entry, [], 0, str(error)


def audit(args):
    args.cache.mkdir(parents=True, exist_ok=True)
    args.output.mkdir(parents=True, exist_ok=True)
    metadata, entries = load_inventory(args.cache)
    by_media = defaultdict(list)
    for entry in entries:
        by_media[media_key(entry)].append(entry)
    coverage = []
    selected = {}
    for imdb_id, title in POPULAR_TITLES.items():
        identifier = str(int(imdb_id[2:]))
        matches = [entry for entry in entries if identifier in media_key(entry).split("_")[:2]]
        example = None
        if matches:
            key = media_key(matches[0])
            example = max(by_media[key], key=lambda entry: (entry["size"], entry["name"]))
            selected[key] = example
        coverage.append({
            "imdb_id": imdb_id, "title": title,
            "subtitle_files": len(matches),
            "media_keys": len({media_key(entry) for entry in matches}),
            "example_path": example["name"] if example else None,
        })
    representatives = sorted(
        (min(variants, key=lambda entry: entry["name"]) for variants in by_media.values()),
        key=lambda entry: entry["offset"],
    )
    blocks = [representatives[start:start + 100] for start in range(0, len(representatives), 100)]
    random.Random(SEED).shuffle(blocks)
    batches = [list(selected.values())[:args.max_media]]
    for block in blocks:
        remaining = args.max_media - len(selected)
        if remaining <= 0:
            break
        batch = [entry for entry in block if media_key(entry) not in selected][:remaining]
        batches.append(batch)
        for entry in batch:
            selected[media_key(entry)] = entry
    seen = set()
    inspected = []
    failures = []
    duplicates = 0
    counts = Counter()
    started = time.monotonic()
    destination = args.output / "fragments.jsonl.gz"
    print(f"Inventory: {len(entries)} subtitles, {len(by_media)} media keys", flush=True)
    with gzip.open(destination, "wt", encoding="utf-8") as output:
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            for batch in batches:
                warm_batch(batch, metadata, args.cache, pool)
                results = pool.map(lambda entry: inspect_member(entry, metadata, args.cache), batch)
                for entry, fragments, sentence_count, error in results:
                    if error:
                        failures.append({"path": entry["name"], "error": error})
                        continue
                    kept = 0
                    for fragment in fragments:
                        fingerprint = fragment["normalized_sha256"]
                        if fingerprint in seen:
                            duplicates += 1
                            continue
                        seen.add(fingerprint)
                        record = {
                            "document_id": entry["name"] + ":" + str(fragment["sentence_offset"]),
                            "media_key": media_key(entry),
                            "language": "ru",
                            **media_metadata(entry), **fragment,
                        }
                        output.write(json.dumps(record, ensure_ascii=False) + "\n")
                        kept += 1
                    inspected.append({
                        "path": entry["name"], "crc32": entry["crc32"],
                        "size": entry["size"], "timed_sentences": sentence_count,
                        "candidate_fragments": len(fragments), "unique_fragments": kept,
                    })
                    counts["episode_files" if "_" in media_key(entry) else "standalone_files"] += 1
                print(f"Checked {len(inspected)} files, {len(seen)} unique fragments, {len(failures)} failures", flush=True)
                if len(seen) >= args.target_fragments:
                    break
    summary = {
        "checked_at": datetime.now(ZoneInfo("Europe/Moscow")).isoformat(),
        "archive": metadata,
        "inventory_subtitle_files": len(entries), "inventory_media_keys": len(by_media),
        "inventory_episode_keys": sum("_" in key for key in by_media),
        "seed": SEED,
        "selection": "Manually selected target-title examples, then seeded shuffled archive blocks of 100 unique media keys.",
        "window": {"sentences": 4, "stride": 4, "min_words": 8, "min_chars": 40,
                   "min_duration_ms": 1000, "max_duration_ms": 60000,
                   "max_gap_ms": 15000, "min_cyrillic_letter_ratio": 0.65},
        "target_fragments": args.target_fragments, "max_media": args.max_media,
        "inspected_files": len(inspected), "inspected_file_types": dict(counts),
        "unique_fragments": len(seen), "duplicate_fragments_removed": duplicates,
        "target_reached": len(seen) >= args.target_fragments,
        "elapsed_seconds": round(time.monotonic() - started, 2),
        "output_gzip_bytes": destination.stat().st_size,
        "coverage": coverage, "files": inspected, "failures": failures,
        "limitations": [
            "Largest variant for target-title examples; lexicographically first variant for other media keys. Full variant quality ranking remains open.",
            "Target titles are manually selected examples; this is not a popularity-weighted coverage survey.",
            "Corpus presence does not establish translation equivalence or complete series coverage.",
            "Fragments pass automatic checks; manual content quality and usage rights still need review.",
            "Stopping at the target produces a feasibility sample, not the final representative corpus.",
        ],
    }
    (args.output / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2))
    print(json.dumps({key: summary[key] for key in ["inspected_files", "unique_fragments", "duplicate_fragments_removed", "target_reached", "elapsed_seconds", "output_gzip_bytes"]}), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=Path("data/raw/opensubtitles-v2024-ru-audit"))
    parser.add_argument("--output", type=Path, default=Path("artifacts/opensubtitles-ru-audit"))
    parser.add_argument("--target-fragments", type=int, default=500000)
    parser.add_argument("--max-media", type=int, default=6000)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    if min(args.target_fragments, args.max_media, args.workers) < 1:
        parser.error("All numeric limits must be positive")
    audit(args)


if __name__ == "__main__":
    main()
