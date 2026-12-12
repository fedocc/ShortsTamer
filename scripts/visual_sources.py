"""Optional local-only preview index for the 24 November plot pilot.

Fetches public *catalogue* artwork, never frames from a user's Shorts. Movie
backdrops may be publicity art. A preview is not a full scene library. Neither
the images nor permission to redistribute them are part of the repository.
"""
import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from hashlib import sha256
import json
from pathlib import Path
import re
import time
from urllib.parse import urlsplit
from urllib.request import build_opener, HTTPRedirectHandler, Request

from .build_plot_corpus import normalized_title
from .pilot_sources import catalog

DEFAULT = Path("artifacts/visual-input")
TVMAZE = "https://api.tvmaze.com"
CINEMETA = "https://v3-cinemeta.strem.io/meta/movie"
HOSTS = {"api.tvmaze.com", "static.tvmaze.com", "v3-cinemeta.strem.io",
         "images.metahub.space", "image.tmdb.org", "images2.metahub.space"}
IMDB = re.compile(r"tt[0-9]{7,12}")


def check_url(url):
    info = urlsplit(url)
    if info.scheme != "https" or info.netloc not in HOSTS or info.fragment:
        raise ValueError(f"Unknown preview source {info.hostname}")
    return url


class Redirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return super().redirect_request(req, fp, code, msg, headers, check_url(newurl))


def write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_bytes(data)
    tmp.replace(path)


class Client:
    def __init__(self, path):
        self.cache = path / "metadata"

    def read(self, url, limit=4_000_000):
        req = Request(check_url(url), headers={
            "User-Agent": "ShortsTamerResearch/0.1 (educational local preview index; github.com/fedocc/ShortsTamer)"})
        with build_opener(Redirect()).open(req, timeout=60) as response:
            data = response.read(limit + 1)
        if not data or len(data) > limit:
            raise ValueError("Invalid response length")
        return data

    def metadata(self, url):
        path = self.cache / (sha256(url.encode()).hexdigest() + ".json")
        if path.is_file():
            return json.loads(path.read_bytes())
        raw = self.read(url, 8_000_000)
        value = json.loads(raw)
        write(path, raw)
        time.sleep(1.3)
        return value


def episode_metadata(row, show, episodes):
    if (show.get("externals", {}).get("imdb") != row["series_imdb_id"]
            or type(show.get("id")) is not int):
        raise ValueError("Parent series ID mismatch")
    exact = [e for e in episodes if (e.get("season"), e.get("number")) == (row["season"], row["episode"])
             and normalized_title(row["title"]) == normalized_title(e.get("name"))]
    if len(exact) != 1 or type(exact[0].get("id")) is not int:
        raise ValueError("No unique episode with matching title and numbering")
    ep = exact[0]
    image = (ep.get("image") or {}).get("medium")
    if not image or urlsplit(image).hostname != "static.tvmaze.com":
        raise ValueError("No TVmaze preview")
    return {"source_url": check_url(image), "kind": "episode_still",
            "metadata_url": f"{TVMAZE}/episodes/{ep['id']}", "tvmaze_id": ep["id"],
            "tvmaze_show_id": show["id"], "source": "TVmaze", "series_imdb_id": row["series_imdb_id"]}


def movie_metadata(row, info):
    target = row["target_id"]
    meta = info["meta"]
    if meta.get("type") != "movie" or (meta.get("imdb_id") or meta.get("id")) != target:
        raise ValueError("Cinemeta movie ID mismatch")
    if meta.get("id", target) != target:
        raise ValueError("Conflicting Cinemeta identity")
    url = check_url(meta.get("background") or "")
    original = url
    if url.startswith("https://image.tmdb.org/t/p/original/"):
        url = url.replace("/t/p/original/", "/t/p/w500/")
    elif url.startswith("https://images.metahub.space/background/medium/"):
        if f"/{target}/" not in url:
            raise ValueError("Backdrop ID mismatch")
    return {"source_url": url, "original_url": original, "kind": "movie_backdrop",
            "source": "Cinemeta", "metadata_url": f"{CINEMETA}/{target}.json"}


def image_suffix(blob):
    if blob.startswith(b"\xff\xd8\xff") and blob.endswith(b"\xff\xd9"):
        return "jpg"
    if blob.startswith(b"\x89PNG\r\n\x1a\n"):
        return "png"
    if blob.startswith(b"RIFF") and blob[8:12] == b"WEBP":
        return "webp"
    raise ValueError("Expected image bytes")


def fetch_image(client, out, item, meta):
    target = item["target_id"]
    data = client.read(meta["source_url"])
    digest = sha256(data).hexdigest()
    filename = f"images/{target}-{digest[:16]}.{image_suffix(data)}"
    write(out / filename, data)
    return dict(meta, target_id=target, path=filename, sha256=digest)


def load_previous(out, items):
    path = out / "references.jsonl"
    refs = {}
    if path.is_file():
        for r in map(json.loads, path.read_text(encoding="utf-8").splitlines()):
            target = r["target_id"]
            file = (out / r["path"]).resolve()
            if target not in items or not file.is_relative_to(out.resolve()):
                raise ValueError("Unrecognised reference in existing file")
            if file.is_file() and sha256(file.read_bytes()).hexdigest() == r["sha256"]:
                refs[target] = r
    return refs


def build(out, workers=3, scope="all"):
    items = {r["target_id"]: r for r in catalog().values()
             if r["target_scope"] in {"movie", "episode"} and IMDB.fullmatch(r["target_id"])}
    refs = load_previous(out, items)
    client = Client(out)
    groups = defaultdict(list)
    for target, row in items.items():
        if target in refs or scope not in {"all", row["target_scope"]}:
            continue
        groups[row.get("series_imdb_id") or target].append(row)

    def collect(group, rows):
        result = []
        show = None
        if rows[0]["target_scope"] == "episode":
            show = client.metadata(f"{TVMAZE}/lookup/shows?imdb={group}")
            if show.get("externals", {}).get("imdb") != group or type(show.get("id")) is not int:
                raise ValueError("Invalid TVmaze parent series")
            episodes = client.metadata(f"{TVMAZE}/shows/{show['id']}/episodes")
        for row in rows:
            target = row["target_id"]
            try:
                meta = (episode_metadata(row, show, episodes) if show is not None
                        else movie_metadata(row, client.metadata(f"{CINEMETA}/{target}.json")))
                result.append((target, fetch_image(client, out, row, meta)))
            except (OSError, ValueError, KeyError) as error:
                result.append((target, str(error)))
        return result

    def save():
        write(out / "references.jsonl",
              "".join(json.dumps(refs[k], sort_keys=True) + "\n" for k in sorted(refs)).encode())

    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(collect, key, groups[key]): groups[key]
                   for key in sorted(groups, key=lambda k: groups[k][0]["target_scope"])}
        for future in as_completed(futures):
            try:
                values = future.result()
            except (OSError, ValueError, KeyError) as error:
                values = [(r["target_id"], str(error)) for r in futures[future]]
            for target, record in values:
                if isinstance(record, str):
                    print("SKIP", target, record, flush=True)
                else:
                    refs[target] = record
                    print("OK", target, record["kind"], flush=True)
            save()
    save()
    print("Available local previews", len(refs), "of", len(items))
    return refs


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT)
    parser.add_argument("--scope", choices=("all", "episode", "movie"), default="all")
    parser.add_argument("--workers", type=int, choices=range(1, 5), default=3)
    args = parser.parse_args()
    if not build(args.output, args.workers, args.scope):
        parser.error("No verified previews found")
