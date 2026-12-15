"""Optional TVmaze branch. Build once from a local snapshot or the public show API."""
import argparse
from collections import Counter
import gzip
from html import unescape
import json
from pathlib import Path
import re
from tempfile import TemporaryDirectory
from time import sleep
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from src.cache import _key, _publish
from .bge_vectors import FILES, bge_encoder
from .corpus_release import file_digest, read_rows
from .wide_catalog import BLOCK, encode_block

SHOWS = Path("experiments/retrieval/shows.json")
FOLDER = Path("artifacts/episodes")


def download(show):
    url = f"https://api.tvmaze.com/shows/{int(show)}/episodes?specials=1"
    for attempt in range(4):
        sleep(.6)
        try:
            request = Request(url, headers={"User-Agent": "ShortsTamer/0.11 (academic episode search)"})
            with urlopen(request, timeout=30) as reply:
                return json.loads(reply.read(16_000_000))
        except HTTPError as exc:
            if (exc.code != 429 and exc.code < 500) or attempt == 3:
                raise
            sleep(10 * (attempt+1))
        except (URLError, TimeoutError):
            if attempt == 3:
                raise
            sleep(2 ** attempt)


def episodes(show, rows):
    code, imdb, name = show
    counts = Counter((item["season"], item["number"]) for item in rows)
    for item in rows:
        number, season = item["number"], item["season"]
        url, key = item.get("url", ""), item["id"]
        reference = item.get("_links", {}).get("show", {}).get("href")
        text = " ".join(unescape(re.sub(r"<[^>]*>", " ", item.get("summary") or "")).split())
        if (reference != f"https://api.tvmaze.com/shows/{code}" or type(key) is not int
                or not url.startswith(f"https://www.tvmaze.com/episodes/{key}/")
                or type(number) is not int or number < 1 or type(season) is not int or season < 1
                or counts[season, number] != 1 or item.get("type") != "regular" or len(text.split()) < 8):
            continue
        yield dict(series_title=name, series_imdb_id=imdb, title=item["name"], season=season, episode=number,
                   target_id=f"tvmaze:{key}", target_scope="episode", text=text[:2400], source_url=url,
                   record_type="plot_chunk", origin="TVmaze", language="en")


def show_pages(snapshot, shows, folder=FOLDER):
    if not snapshot:
        cache = folder / "source"
        cache.mkdir(exist_ok=True, parents=True)
        for show in shows:
            dest = cache / f"{int(show[0])}.json"
            if dest.exists():
                raw = json.loads(dest.read_bytes())
            else:
                raw = download(show[0])
                if not isinstance(raw, list) or not any(episodes(show, raw)):
                    raise ValueError(f"No valid episodes for {show[2]}")
                with TemporaryDirectory(dir=cache) as temp:
                    saved = Path(temp) / dest.name
                    saved.write_bytes(json.dumps(raw, ensure_ascii=False).encode())
                    saved.replace(dest)
            yield from episodes(show, raw)
        return
    selected = {s[1]: s for s in shows}
    for record in read_rows(snapshot):
        show = selected.get(record["series_imdb_id"])
        if show and record["episodes"]["status"] == 200 and record["lookup"]["data"]["id"] == show[0]:
            yield from episodes(show, record["episodes"]["data"])


def key_for(path):
    return _key("episode-1", file_digest(path), FILES, file_digest("src/bge.py"))


def prepare(folder=FOLDER):
    if not (folder / "episodes.gz").exists():
        print("Preparing TVmaze episodes. Subsequent launches use the local copy.", flush=True)
        build(None, folder)


def build(snapshot, folder=FOLDER):
    shows = json.loads(SHOWS.read_bytes())["shows"]
    rows = sorted(show_pages(snapshot, shows, folder), key=lambda r: r["target_id"])
    if not rows or len(set(r["target_id"] for r in rows)) != len(rows):
        raise ValueError("Empty or duplicated TVmaze data")
    print("TVmaze", len(rows), "episodes from", len({r["series_imdb_id"] for r in rows}), "shows", flush=True)
    encoder = bge_encoder()
    folder.mkdir(exist_ok=True, parents=True)
    with TemporaryDirectory(dir=folder) as temp:
        path = Path(temp) / "episodes.gz"
        vectors = Path(temp) / "episodes.f32"
        with gzip.GzipFile(str(path), "wb", mtime=0) as writer, vectors.open("wb") as file:
            for start in range(0, len(rows), BLOCK):
                batch = rows[start:start+BLOCK]
                for row in batch:
                    writer.write((json.dumps(row, ensure_ascii=False) + "\n").encode())
                # The series name alone is not evidence for the episode number.
                encode_block(encoder, [row["title"] + ". " + row["text"] for row in batch]).tofile(file)
                print("Episodes indexed", start+len(batch), flush=True)
        path.replace(folder / path.name)
        _publish(vectors, folder / vectors.name, key_for(folder / path.name), rows=len(rows))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--snapshot", type=Path, help="Local tvmaze-series.jsonl from the project")
    build(parser.parse_args().snapshot)
