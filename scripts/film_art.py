"""Prepare local movie posters, backdrops and English title features.

The fixed selection has only non-adult movies. Artwork is never part of
the distribution. Use --wiki to include already verified pilot posters.
Use --offline to ensure preparation makes no network requests.
"""
import argparse
from hashlib import sha256
from io import BytesIO
import json
import re
import time
from types import SimpleNamespace
from typing import NamedTuple
from urllib.error import HTTPError

from . import catalog_art as wiki
from .download_models import SCENE_TEXT, SCENE_VISION, TITLE_MODELS
from .series_posters import checked_file, image_model
from .series_scenes import MODELS, visual_encoder
from .series_titles import DIGEST, ROOT, SOURCE
from .visual_sources import Client, IMDB, image_suffix, write

MANIFEST = ROOT / "data/manifests/film-art-v1.json"
MANIFEST_SHA = "4a812fb2b4d7a747d9a5b99eb6157099e5cfe9f75d21ee96332a4c75b880f2b2"
FOLDER = ROOT / "artifacts/film-art"
BASE_URL = "https://images.metahub.space/"
PROMPTS = ("a scene from {}", "a frame from the movie {}{}", "a movie still of a character from {}")


class Picture(NamedTuple):
    target: str
    kind: str
    digest: str
    extension: str
    split: str

    @property
    def limit(self):
        return 600_000 if self.kind == "poster" else 2_000_000

    @property
    def url(self):
        prefix = "poster/small" if self.kind == "poster" else "background/medium"
        return f"{BASE_URL}{prefix}/{self.target}/img"

    def path(self, folder):
        return folder / "images" / f"{self.target}-{self.digest[:16]}.{self.extension}"


def selection():
    raw = SOURCE.read_bytes().replace(b"\r\n", b"\n")
    if sha256(raw).hexdigest() != DIGEST:
        raise ValueError("Unexpected public film selection")
    titles = {}
    for row in map(json.loads, raw.splitlines()):
        if row.get("title_type") != "movie" or row.get("is_adult") != "0":
            continue
        key, title, year = row["imdb_id"], row["title"], row.get("year")
        if IMDB.fullmatch(key) and title and type(year) is int and 1900 <= year <= 2026:
            if key in titles:
                raise ValueError("Duplicate movie")
            titles[key] = (title, year)
    return dict(sorted(titles.items()))


def validate(rows, names):
    targets, digests, pictures = set(), set(), []
    for key, year, part, poster, background in rows:
        if (key in targets or key not in names or not IMDB.fullmatch(key)
                or type(year) is not int or names[key][1] != year
                or part not in ("dev", "test", "poster", "outside")
                or (poster is None) != (part == "outside")
                or (background is None) != (part == "poster")):
            raise ValueError("Invalid movie ownership, year or split")
        targets.add(key)
        for kind, token in (("poster", poster), ("background", background)):
            if token is None:
                continue
            if not isinstance(token, str) or not re.fullmatch(r"[a-f0-9]{64}\.(jpg|webp)", token):
                raise ValueError("Invalid movie artwork")
            digest, extension = token.split(".")
            if digest in digests:
                raise ValueError("Reused movie artwork")
            digests.add(digest)
            pictures.append(Picture(key, kind, digest, extension, part))
    return pictures


def catalogue():
    raw = MANIFEST.read_bytes().replace(b"\r\n", b"\n")
    if sha256(raw).hexdigest() != MANIFEST_SHA:
        raise ValueError("Unexpected film-art manifest")
    return validate(json.loads(raw)["rows"], selection())


def verify(data, picture):
    from PIL import Image, UnidentifiedImageError
    if (len(data) > picture.limit or sha256(data).hexdigest() != picture.digest
            or image_suffix(data) != picture.extension):
        raise ValueError("Unexpected film image or checksum")
    try:
        with Image.open(BytesIO(data), formats=["JPEG" if picture.extension == "jpg" else "WEBP"]) as im:
            if (getattr(im, "is_animated", False) or not 90 <= im.width <= 2048
                    or not 110 <= im.height <= 1200):
                raise ValueError("Invalid film image dimensions")
            ratio = im.width / im.height
            if not (.45 < ratio < .90 if picture.kind == "poster" else 1.27 < ratio < 2.38):
                raise ValueError("Invalid film image aspect ratio")
            im.load()
    except (Image.DecompressionBombError, UnidentifiedImageError) as error:
        raise ValueError("Invalid film image") from error
    return data


def obtain(client, picture, offline, folder=FOLDER):
    path = picture.path(folder)
    if path.resolve() != path or offline or path.exists() or path.is_symlink():
        return verify(checked_file(path, picture.limit), picture)
    for attempt in range(3):
        time.sleep(.9 if not attempt else 25 * attempt)
        try:
            raw = verify(client.read(picture.url, picture.limit), picture)
            write(path, raw)
            return raw
        except HTTPError as error:
            if error.code not in (429, 503) or attempt == 2:
                raise


class Alias(NamedTuple):
    target: str
    title: str
    original: str
    year: int | None
    digest: str


def aliases(art):
    from src.frame_titles import _aliases
    labels, years = _aliases(art)
    return [Alias(key, art.titles[key], label, years.get(key), art.posters[key][1])
            for key, label in sorted(labels.items()) if label.strip()]


def local_wiki():
    """CLI only. Never fetch, modify, or assume a fixed number of Wiki images."""
    from src.cover_art import POSTERS
    titles = wiki.movies()
    refs = wiki.previous(POSTERS.parent, titles)
    posters = {key: (POSTERS.parent / row["path"], row["sha256"]) for key, row in refs.items()}
    extra = aliases(SimpleNamespace(titles=titles, posters=posters))
    if not extra:
        raise ValueError("Prepare local Wikipedia covers and aliases with scripts.catalog_art")
    return extra


def layout(rows, extra):
    names = selection()
    names.update((r.target, (r.original, r.year)) for r in extra)
    covers = [p for p in rows if p.kind == "poster"]
    scenes = [p for p in rows if p.kind == "background" and p.split != "outside"]
    return names, covers, scenes


def titles(names):
    import numpy as np
    from src.local_clip import _title_encoder
    prompts = [[pattern.format(label, f" ({year})" if year else "") for label, year in names.values()]
               for pattern in PROMPTS]
    blocks = []
    for root, files, dim in ((MODELS, SCENE_TEXT, 768), (ROOT / "models/clip", TITLE_MODELS, 512)):
        encode = _title_encoder(root, files=files, dimension=dim)
        if not encode:
            raise ValueError("Expected both CLIP text models")
        blocks.append(np.stack([encode(lines) for lines in prompts]))
    return np.concatenate(blocks, axis=-1)


def checksum(raw, extra):
    config = ["film-art-v1", MANIFEST_SHA, DIGEST, SCENE_TEXT, SCENE_VISION,
              TITLE_MODELS, PROMPTS, "padded-refs/large-pad-small-center", extra]
    digest = sha256(json.dumps(config).encode())
    digest.update(raw)
    return digest.hexdigest().encode("ascii")


def prepare(*, offline=False, wiki_covers=False, with_outside=False):
    import numpy as np
    from src.cover_art import POSTERS
    if (FOLDER / "images").resolve() != FOLDER / "images":
        raise ValueError("Unexpected film cache path")
    rows = catalogue()
    extra = local_wiki() if wiki_covers else []
    names, covers, scenes = layout(rows, extra)
    client = Client(FOLDER)
    if with_outside:
        for row in rows:
            if row.split == "outside":
                obtain(client, row, offline)
    labels = titles(names)
    large, small = visual_encoder(), image_model()

    def images():
        for row in covers:
            yield obtain(client, row, offline)
        for row in extra:
            path = POSTERS.parent / wiki.artwork_path(row.target, row.digest)
            raw = checked_file(path, wiki.MAX_BYTES)
            if sha256(raw).hexdigest() != row.digest:
                raise ValueError("Changed cached film poster")
            yield raw
        for row in scenes:
            yield obtain(client, row, offline)

    features = []
    for i, raw in enumerate(images(), 1):
        features.append(np.concatenate([large.encode(raw, padded=True), small.encode(raw, padded=True)]))
        if i % 100 == 0:
            print(f"{i} public images verified", flush=True)
    data = np.stack(features).astype("<f4", copy=False).tobytes() + labels.astype("<f4", copy=False).tobytes()
    write(FOLDER / "v1.f32", data)
    write(FOLDER / "v1.sha256", checksum(data, extra))
    print(f"{len(covers)} posters, {len(scenes)} backdrops, {len(extra)} pilot posters, {len(names)} names")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--offline", action="store_true", help="Require a complete local collection")
    cli.add_argument("--wiki", dest="wiki_covers", action="store_true", help="Use verified local Wikipedia posters")
    cli.add_argument("--with-outside", action="store_true", help="Also obtain evaluation-only images")
    prepare(**vars(cli.parse_args()))
