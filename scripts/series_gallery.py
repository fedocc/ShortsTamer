"""Cache a fixed sample of TVmaze catalogue images for show-level matching.

Run separately with python -m scripts.series_gallery. The source metadata is
attributed in the manifest and docs/MEDIA.md. Do not redistribute artwork.
"""
import argparse
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import re
import time
from urllib.error import HTTPError

from .visual_sources import Client, IMDB, write

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "data/manifests/series-gallery-v1.json"
MANIFEST_SHA = "54569ea963c120ddf62a5033dd19548d58283384a04cf29f758b1f0d76c5139b"
GALLERY = ROOT / "artifacts/series-gallery"
HOLDOUT = ROOT / "artifacts/series-gallery-test"
IMAGE_URL = re.compile(r"https://static\.tvmaze\.com/uploads/images/medium_landscape/[0-9]{1,6}/[0-9]{1,10}\.jpg")
MAX_BYTES = 400_000


def records(part="gallery"):
    if part not in ("gallery", "test"):
        raise ValueError("Invalid catalogue split")
    raw = MANIFEST.read_bytes().replace(b"\r\n", b"\n")
    if sha256(raw).hexdigest() != MANIFEST_SHA:
        raise ValueError("Changed series catalogue manifest")
    for show in json.loads(raw)["shows"]:
        key = show["series_imdb_id"]
        if not IMDB.fullmatch(key):
            raise ValueError("Invalid series identity")
        for item in show[part]:
            if not IMAGE_URL.fullmatch(item["source_url"]) or not re.fullmatch("[0-9a-f]{64}", item["sha256"]):
                raise ValueError("Invalid public catalogue image")
            yield "series:" + key, item


def filename(folder, row):
    return folder / (row["sha256"] + ".jpg")


def verify(data, row):
    from PIL import Image
    if len(data) > MAX_BYTES or sha256(data).hexdigest() != row["sha256"]:
        raise ValueError("Changed TVmaze image")
    with Image.open(BytesIO(data), formats=["JPEG"]) as image:
        if not 64 <= image.height <= image.width <= 1024:
            raise ValueError("Unexpected catalogue image size")
        image.verify()
    return data


def read_verified(folder, row):
    path = filename(folder, row)
    if path.resolve() != path or not path.is_file() or path.stat().st_size > MAX_BYTES:
        raise ValueError("Missing or invalid gallery image")
    return verify(path.read_bytes(), row)


def obtain(client, folder, row, *, offline=False):
    """Keep downloads confined to the explicit, offline-index preparation step."""
    if not re.fullmatch("[0-9a-f]{64}", row["sha256"]):
        raise ValueError("Invalid catalogue digest")
    path = filename(folder, row)
    if path.resolve() != path or not IMAGE_URL.fullmatch(row["source_url"]):
        raise ValueError("Unexpected catalogue location")
    if offline or path.exists() or path.is_symlink():
        return read_verified(folder, row)
    for attempt in range(3):
        time.sleep(.85 if not attempt else 20 * attempt)
        try:
            data = verify(client.read(row["source_url"], MAX_BYTES), row)
            write(path, data)
            return data
        except HTTPError as error:
            if error.code not in (429, 500, 502, 503, 504) or attempt == 2:
                raise


def prepare(part):
    folder = GALLERY if part == "gallery" else HOLDOUT
    if folder.resolve() != folder:
        raise ValueError("Unexpected catalogue directory")
    client = Client(folder)
    count = 0
    for _, row in records(part):
        obtain(client, folder, row)
        count += 1
        if count % 20 == 0:
            print(f"{part}: {count} verified images", flush=True)
    print(f"{part}: {count} ready, source https://www.tvmaze.com/api")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--with-test", action="store_true", help="Also prepare the separate evaluation sample")
    args = cli.parse_args()
    prepare("gallery")
    if args.with_test:
        prepare("test")
