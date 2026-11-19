"""Cache public IMDb metadata needed to assess subtitle runtimes and episode IDs."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
import gzip
import hashlib
import json
from pathlib import Path
import urllib.request
from zoneinfo import ZoneInfo

import audit_opensubtitles as opus


FILES = ("title.basics.tsv.gz", "title.episode.tsv.gz")


def download(name, directory):
    url = "https://datasets.imdbws.com/" + name
    path = directory / name
    info_path = directory / (name + ".json")
    if path.exists() and info_path.exists():
        info = json.loads(info_path.read_text(encoding="utf-8"))
        if path.stat().st_size == info["bytes"]:
            with path.open("rb") as source:
                checksum = hashlib.file_digest(source, "sha256").hexdigest()
            if checksum == info["sha256"]:
                return info
    temporary = path.with_suffix(path.suffix + ".part")
    digest = hashlib.sha256()
    received = 0
    with urllib.request.urlopen(url, timeout=90) as response, temporary.open("wb") as output:
        expected = int(response.headers["Content-Length"])
        info = {
            "url": url, "etag": response.headers.get("ETag"),
            "last_modified": response.headers.get("Last-Modified"),
            "retrieved_at": datetime.now(ZoneInfo("Europe/Moscow")).isoformat(),
        }
        while chunk := response.read(1024 * 1024):
            output.write(chunk)
            digest.update(chunk)
            received += len(chunk)
    if received != expected:
        raise ValueError(f"Incomplete IMDb download for {name}")
    temporary.replace(path)
    info.update(bytes=received, sha256=digest.hexdigest())
    info_path.write_text(json.dumps(info, indent=2), encoding="utf-8")
    print(f"Cached {name}: {received} bytes", flush=True)
    return info


def matching_rows(path, identifiers):
    with gzip.open(path, "rt", encoding="utf-8") as stream:
        header = stream.readline().rstrip("\n").split("\t")
        for line in stream:
            identifier = line.partition("\t")[0]
            if identifier in identifiers:
                values = line.rstrip("\n").split("\t")
                if len(values) != len(header):
                    raise ValueError(f"Malformed IMDb row for {identifier}")
                yield dict(zip(header, values))


def optional_integer(value):
    return None if value == "\\N" else int(value)


def prepare(inventory_path, directory):
    directory.mkdir(parents=True, exist_ok=True)
    if not inventory_path.exists():
        inventory_path.parent.mkdir(parents=True, exist_ok=True)
        archive, entries = opus.load_inventory(inventory_path.parent)
        inventory = {"archive": archive, "entries": entries}
    else:
        inventory = json.loads(inventory_path.read_text(encoding="utf-8"))
    identifiers = set()
    for entry in inventory["entries"]:
        parts = entry["name"].split("/")[-2].split("_")
        identifiers.add("tt" + parts[0].zfill(7))
        if len(parts) == 4:
            identifiers.add("tt" + parts[1].zfill(7))
    with ThreadPoolExecutor(max_workers=2) as pool:
        sources = list(pool.map(lambda name: download(name, directory), FILES))
    titles = {}
    for row in matching_rows(directory / FILES[0], identifiers):
        titles[row["tconst"]] = {
            "imdb_id": row["tconst"], "title_type": row["titleType"],
            "title": row["primaryTitle"], "original_title": row["originalTitle"],
            "year": optional_integer(row["startYear"]),
            "runtime_minutes": optional_integer(row["runtimeMinutes"]),
            "is_adult": row["isAdult"],
        }
    for row in matching_rows(directory / FILES[1], identifiers):
        title = titles.get(row["tconst"])
        if title is not None:
            title.update(
                series_imdb_id=row["parentTconst"],
                season=optional_integer(row["seasonNumber"]),
                episode=optional_integer(row["episodeNumber"]),
            )
    result = {
        "sources": sources,
        "requested_identifiers": len(identifiers),
        "resolved_identifiers": len(titles),
        "titles": titles,
    }
    path = directory / "selected-titles.json"
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(result, ensure_ascii=False), encoding="utf-8")
    temporary.replace(path)
    print(f"Resolved {len(titles)} of {len(identifiers)} IMDb identifiers", flush=True)
    return path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inventory", type=Path, default=Path("data/raw/opensubtitles-v2024-ru-audit/inventory.json"))
    parser.add_argument("--output", type=Path, default=Path("data/raw/imdb/2026-11-19"))
    args = parser.parse_args()
    prepare(args.inventory, args.output)


if __name__ == "__main__":
    main()
