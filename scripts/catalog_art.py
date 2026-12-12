"""Prepare local film artwork with python -m scripts.catalog_art.

Only exact titles from the locked public pilot are sent to Russian Wikipedia.
Run separately from search. Images are local previews and may be non-free.
Keep the cache and the artwork outside Git, including when sharing a build.
"""
import argparse
from collections import Counter
from email.utils import parsedate_to_datetime
import gzip
from hashlib import sha256
from http.client import HTTPException, HTTPSConnection
from io import BytesIO
import json
from pathlib import Path
import re
import time
from urllib.parse import quote, unquote, urlencode, urlsplit

from .build_pilot import SNAPSHOT, verify_release
from .corpus_release import read_rows
from .visual_sources import write


PILOT = Path("artifacts/plot-pilot")
OUTPUT = Path("artifacts/catalog-art")
WIKI = "https://ru.wikipedia.org"
MEDIA = {"thumb.wikimedia.org", "upload.wikimedia.org"}
AGENT = "ShortsTamerResearch/0.1 (https://github.com/fedocc/ShortsTamer; offline film thumbnails)"
MAX_BYTES = 600_000
BATCH = 40


def movies():
    manifest = json.loads((PILOT / "manifest.json").read_text(encoding="utf-8"))
    if manifest["release_id"] != SNAPSHOT["release_id"]:
        raise ValueError("Only the published pilot may be used for catalogue lookups")
    verify_release(PILOT, manifest)
    items = {r["target_id"]: r["title"] for r in read_rows(PILOT / "plots.jsonl.gz")
             if re.fullmatch(r"ruwiki-train:[0-9]+", r["target_id"])
             and r["target_scope"] == "movie" and r["word_offset"] == 0}
    if len(set(items.values())) != len(items) or len(items) != SNAPSHOT["background"]["count"]:
        raise ValueError("Expected distinct movie titles from the complete pilot")
    return items


def query_url(titles):
    params = dict(action="query", format="json", formatversion=2, maxlag=5,
                  prop="pageimages|pageprops|templates|revisions", piprop="thumbnail|name",
                  pilicense="any", pithumbsize=250, pilimit=50, tllimit=500,
                  tltemplates="Шаблон:Фильм", rvprop="content", rvslots="main",
                  rvsection=0, titles="|".join(titles))
    return WIKI + "/w/api.php?" + urlencode(params)


def media_url(url):
    if not isinstance(url, str):
        return False
    parts = urlsplit(url)
    return (parts.scheme == "https" and parts.netloc in MEDIA and not parts.fragment
            and parts.path.startswith(("/wikipedia/ru/", "/wikipedia/commons/"))
            and unquote(parts.path).lower().endswith((".jpg", ".jpeg")))


def film_body(page):
    props = page.get("pageprops", {})
    if (page.get("ns") != 0 or not page.get("pageid") or "disambiguation" in props
            or any(key in page for key in ("redirect", "missing", "invalid"))
            or not any(t["title"] == "Шаблон:Фильм" for t in page.get("templates", []))):
        return None
    revisions = page.get("revisions", [])
    if not revisions:
        return None
    lead = revisions[0]["slots"]["main"].get("content", "")
    lead = re.sub(r"<!--.*?-->", "", lead, flags=re.S)
    film = re.search(r"{{\s*Фильм\s*\|", lead, re.I)
    if not film:
        return None
    return re.split(r"^\s*}}", lead[film.end() - 1:], maxsplit=1, flags=re.M)[0]


def thumbnail(page):
    """Match PageImages to the film infobox. Ignore redirects and unrelated lead art."""
    body = film_body(page)
    if not body:
        return None
    images = re.findall(r"^\s*\|[ \t]*Изображение[ \t]*=[ \t]*([^|}\n]*)", body, re.I | re.M)
    name = page.get("pageimage")
    url = page.get("thumbnail", {}).get("source", "")
    if not name or len(images) != 1 or not media_url(url):
        return None
    image = re.sub(r"^(?:Файл|File):\s*", "", images[0].strip(), flags=re.I)
    # MediaWiki capitalizes the first letter of filenames, preserving the rest.
    image = re.sub(r"[ _]+", "_", image)
    if (image[:1].upper() + image[1:] != name or "/" in name
            or not unquote(urlsplit(url).path).endswith((f"/{name}", f"/{name}/250px-{name}"))):
        return None
    return url


def retry_delay(value):
    if value and value.isdigit():
        return max(5, int(value))
    if value:
        try:
            return max(5, parsedate_to_datetime(value).timestamp() - time.time())
        except (ValueError, TypeError, OverflowError):
            pass
    return 60


class Client:
    """One outstanding request, persistent connections, no redirects or cookies."""

    def __init__(self):
        self.connections = {}
        self.next_request = 0

    def close(self):
        for connection in self.connections.values():
            connection.close()

    def get(self, url):
        parts = urlsplit(url)
        api = url.startswith(WIKI + "/w/api.php?")
        if not api and not media_url(url):
            raise ValueError("Unknown image URL")
        limit = 2_000_000 if api else MAX_BYTES
        headers = {"User-Agent": AGENT, "Accept": "application/json" if api else "image/jpeg"}
        if api:
            headers["Accept-Encoding"] = "gzip"
        if parts.netloc not in self.connections:
            self.connections[parts.netloc] = HTTPSConnection(parts.netloc, timeout=20)
        connection = self.connections[parts.netloc]
        for attempt in range(3):
            time.sleep(max(0, self.next_request - time.monotonic()))
            start = time.monotonic()
            self.next_request = start + (1 if api else 0.3)
            try:
                connection.request("GET", parts.path + ("?" + parts.query if parts.query else ""), headers=headers)
                with connection.getresponse() as response:
                    data = response.read(limit + 1)
                    if len(data) > limit:
                        connection.close()
                        raise ValueError("Response too large")
                    if response.status in (429, 503):
                        delay = retry_delay(response.getheader("Retry-After"))
                        print(f"HTTP {response.status}, waiting {delay:.0f}s", flush=True)
                        self.next_request = time.monotonic() + delay
                        continue
                    if response.status == 403:
                        raise SystemExit("Wikimedia denied this request. Stopping.")
                    if response.status != 200 or response.headers.get_content_type() != headers["Accept"]:
                        raise ValueError(f"Unexpected response {response.status} {response.getheader('Content-Type')}")
                    if api and response.getheader("Content-Encoding") == "gzip":
                        with gzip.GzipFile(fileobj=BytesIO(data)) as decoded:
                            data = decoded.read(limit + 1)
                        if len(data) > limit:
                            raise ValueError("Wikipedia response too large")
                    if api and time.monotonic() - start > 1:
                        self.next_request = time.monotonic() + 5
                    return data
            except (OSError, HTTPException):
                connection.close()
                if attempt == 2:
                    raise
                self.next_request = time.monotonic() + 2 ** attempt
        raise SystemExit("Rate limited. Resume the local build later.")


def metadata(client, out, titles):
    url = query_url(titles)
    path = out / "metadata" / (sha256(url.encode()).hexdigest() + ".json")
    if path.is_file():
        return json.loads(path.read_bytes())
    for _ in range(3):
        data = client.get(url)
        reply = json.loads(data)
        if reply.get("error", {}).get("code") == "maxlag":
            time.sleep(10)
            continue
        if not reply.get("batchcomplete") or "continue" in reply:
            raise ValueError(f"Incomplete Wikipedia response: {reply.get('error')}")
        pages = reply["query"]["pages"]
        write(path, json.dumps(pages, ensure_ascii=False).encode())
        return pages
    raise SystemExit("Wikipedia replicas are lagging. Resume later.")


def candidates(client, out, items):
    titles = list(items.values())
    for start in range(0, len(titles), BATCH):
        batch = titles[start:start + BATCH]
        pages = metadata(client, out, batch)
        counts = Counter(page["title"] for page in pages)
        by_title = {p["title"]: p for p in pages}
        for title in batch:
            yield title, thumbnail(by_title[title]) if counts[title] == 1 else None


def validate_jpeg(data):
    from PIL import Image

    if len(data) > MAX_BYTES or not data.startswith(b"\xff\xd8\xff") or not data.endswith(b"\xff\xd9"):
        raise ValueError("Invalid JPEG length or trailer")
    try:
        with Image.open(BytesIO(data), formats=["JPEG"]) as image:
            if image.format != "JPEG" or not 50 <= image.width <= 1000 or not 50 <= image.height <= 2000:
                raise ValueError("Invalid thumbnail dimensions")
            image.load()
    except Image.DecompressionBombError as error:
        raise ValueError("Image too large") from error


def artwork_path(target, digest):
    return f"images/{target.split(':')[1]}-{digest[:16]}.jpg"


def page_url(title):
    return WIKI + "/wiki/" + quote(title.replace(" ", "_"))


def previous(out, items):
    path = out / "posters.jsonl"
    refs = {}
    if path.is_file():
        for row in read_rows(path):
            target = row["target_id"]
            digest = row["sha256"]
            if (target not in items or row["title"] != items[target] or row["source"] != "ruwiki"
                    or row.get("page_url") != page_url(items[target]) or not media_url(row.get("source_url"))
                    or not re.fullmatch("[0-9a-f]{64}", digest)
                    or row["path"] != artwork_path(target, digest)):
                continue
            image = out / row["path"]
            if image.resolve() == image.absolute() and image.is_file() and image.stat().st_size <= MAX_BYTES:
                data = image.read_bytes()
                if sha256(data).hexdigest() == digest:
                    try:
                        validate_jpeg(data)
                    except (OSError, ValueError):
                        continue
                    refs[target] = row
    return refs


def publish(out, refs):
    payload = "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in refs.values())
    write(out / "posters.jsonl", payload.encode())


def cached_aliases(out, items, refs, *, years=None):
    """Read only exact cached article batches for this pilot. Never query the network."""
    out = out.resolve()
    labels = {}
    titles = list(items.values())
    keys = {name: key for key, name in items.items()}
    for offset in range(0, len(titles), BATCH):
        batch = titles[offset:offset + BATCH]
        path = out / "metadata" / (sha256(query_url(batch).encode()).hexdigest() + ".json")
        if (not path.is_file() or path.resolve() != path.absolute()
                or path.stat().st_size > 2_000_000):
            raise ValueError("Incomplete article cache. Existing original titles were left unchanged.")
        pages = json.loads(path.read_bytes())
        counts = Counter(page["title"] for page in pages)
        for page in pages:
            title = page["title"]
            if title not in batch or counts[title] != 1:
                continue
            key = keys[title]
            row = refs.get(key)
            if not row or row.get("title") != title or thumbnail(page) != row["source_url"]:
                continue
            body = film_body(page) or ""
            values = re.findall(r"^[ \t]*\|[ \t]*ОригНаз[ \t]*=[ \t]*(.*)$", body, re.M | re.I)
            if len(values) != 1:
                continue
            name = re.fullmatch(r"{{\s*lang-en\s*\|([^{}\[\]|<>]{1,120})}}", values[0].strip(), re.I)
            if name and name[1].strip():
                labels[key] = name[1].strip()
                if years is not None:
                    dates = re.findall(r"^[ \t]*\|[ \t]*Год[ \t]*=[ \t]*(.*)$", body, re.M | re.I)
                    if len(dates) == 1 and re.fullmatch(r"(?:18|19|20)[0-9]{2}", dates[0].strip()):
                        years[key] = int(dates[0])
    return labels


def publish_aliases(out, items, refs):
    if not refs:
        raise ValueError("No verified previews. Existing original titles were left unchanged.")
    years = {}
    aliases = cached_aliases(out, items, refs, years=years)
    rows = (dict(target_id=key, title=items[key], original=value, year=years.get(key), sha256=refs[key]["sha256"])
            for key, value in aliases.items())
    write(out / "aliases.jsonl", "".join(json.dumps(r, ensure_ascii=False)+"\n" for r in rows).encode())
    print(f"{len(aliases)} original titles from cached articles")


def build(out=OUTPUT):
    items = movies()
    ids = {title: target for target, title in items.items()}
    refs = previous(out, items)
    client = Client()
    errors = 0
    try:
        for index, (title, url) in enumerate(candidates(client, out, items), 1):
            target = ids[title]
            if target in refs and refs[target]["source_url"] == url:
                continue
            refs.pop(target, None)
            if not url:
                continue
            try:
                data = client.get(url)
                validate_jpeg(data)
            except (OSError, ValueError, HTTPException) as exc:
                print(target, exc, flush=True)
                errors += 1
                continue
            digest = sha256(data).hexdigest()
            filename = artwork_path(target, digest)
            write(out / filename, data)
            refs[target] = dict(target_id=target, title=title, source="ruwiki", source_url=url,
                                page_url=page_url(title), sha256=digest, path=filename)
            if len(refs) <= 5 or index % 10 == 0:
                publish(out, refs)
                print(f"{len(refs)} previews, {errors} errors", flush=True)
    finally:
        client.close()
        publish(out, refs)
    print(f"{len(refs)}/{len(items)} movies have verified previews, {errors} download errors")
    return refs


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--aliases-only", action="store_true", help="Use cached article data only, no network")
    args = parser.parse_args()
    catalog = movies()
    records = previous(args.output, catalog) if args.aliases_only else build(args.output)
    publish_aliases(args.output, catalog, records)
