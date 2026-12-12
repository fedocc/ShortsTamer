"""Verify the frozen TVmaze show-poster list and index it offline.

Run python -m scripts.series_posters once. Use --offline to require an
already populated artwork directory. Runtime search never calls the API.
"""
import argparse
from hashlib import sha256
import json
import re
import time
from typing import NamedTuple
from urllib.error import HTTPError

from .catalog_art import validate_jpeg
from .corpus_release import file_digest
from .series_titles import ROOT, selection
from .visual_sources import Client, write

FOLDER = ROOT / "artifacts/series-art"
MANIFEST = ROOT / "data/manifests/series-posters-v1.json"
MANIFEST_SHA = "055626d4df0ab1d149c33d80bceed3e3824d42a2faba207c6fa71d3d6de61e5a"
BASE_URL = "https://static.tvmaze.com/uploads/images/medium_portrait/"
MAX_BYTES = 600_000


class Poster(NamedTuple):
    target: str
    title: str
    url: str
    digest: str
    show_id: int | None = None

    def path(self, folder):
        return folder / "images" / f"{self.target}-{self.digest[:16]}.jpg"


def posters():
    raw = MANIFEST.read_bytes().replace(b"\r\n", b"\n")
    if sha256(raw).hexdigest() != MANIFEST_SHA:
        raise ValueError("Invalid show poster manifest")
    names = selection()
    targets, shows, digests = set(), set(), set()
    rows = []
    for key, show, suffix, digest in json.loads(raw)["rows"]:
        if (key not in names or key in targets or type(show) is not int or show <= 0 or show in shows
                or not re.fullmatch(r"[0-9]{1,6}/[0-9]{1,10}\.jpg", suffix)
                or not re.fullmatch("[0-9a-f]{64}", digest) or digest in digests):
            raise ValueError("Expected distinct, verified catalogue artwork")
        targets.add(key)
        shows.add(show)
        digests.add(digest)
        rows.append(Poster(key, names[key], BASE_URL + suffix, digest, show))
    return rows


def checked_file(path, limit):
    if path.resolve() != path or not path.is_file() or path.stat().st_size > limit:
        raise ValueError("Invalid catalogue file")
    return path.read_bytes()


def verify(data, poster):
    if sha256(data).hexdigest() != poster.digest:
        raise ValueError(f"Changed poster for {poster.target}")
    validate_jpeg(data)
    return data


def obtain(client, poster, offline):
    path = poster.path(FOLDER)
    if offline or path.exists() or path.is_symlink():
        return verify(checked_file(path, MAX_BYTES), poster)
    for attempt in range(3):
        time.sleep(.65 if not attempt else 15 * attempt)
        try:
            data = verify(client.read(poster.url, MAX_BYTES), poster)
            write(path, data)
            return data
        except HTTPError as error:
            if error.code not in (429, 503) or attempt == 2:
                raise


def image_model():
    from src.local_clip import ImageEncoder
    models = json.loads((ROOT / "scripts/media_models.json").read_text())
    locked = {name: digest for name, _, digest in models}
    folder = ROOT / "models/clip"
    for name in ("vision.onnx", "preprocess.json"):
        if file_digest(folder / name) != locked["clip/" + name]:
            raise ValueError("Expected the pinned CLIP image model")
    return ImageEncoder(folder)


def checksum(raw):
    key = sha256(f"series-posters-v1/padded/{MANIFEST_SHA}".encode())
    key.update(raw)
    return key.hexdigest().encode("ascii")


def prepare(offline=False):
    import numpy as np
    if (FOLDER / "images").resolve() != FOLDER / "images":
        raise ValueError("Unexpected show poster cache")
    rows = posters()
    model = image_model()
    client = Client(FOLDER)
    vectors = []
    for i, row in enumerate(rows, 1):
        vectors.append(model.encode(obtain(client, row, offline), padded=True))
        if i % 50 == 0:
            print(f"{i}/{len(rows)} posters verified", flush=True)
    data = np.stack(vectors).astype("<f4", copy=False).tobytes()
    write(FOLDER / "v1.f32", data)
    write(FOLDER / "v1.sha256", checksum(data))
    print(f"{len(rows)} series posters prepared, source https://www.tvmaze.com/api")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--offline", action="store_true", help="Use verified local files only")
    prepare(cli.parse_args().offline)
