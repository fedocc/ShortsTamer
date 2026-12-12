"""Build a local show-level index. No viewer data or episode predictions.

The original nine shows remain competitors. Only 'ref' rows may enter the
index. The optional evaluation images are fetched and verified separately.
"""
import argparse
from collections import Counter
from hashlib import sha256
import json
import re

from . import series_gallery as prior
from . import series_posters as art
from .corpus_release import file_digest
from .download_models import SCENE_TEXT, SCENE_VISION
from .series_titles import ROOT, DIGEST, PROMPTS, selection
from .visual_sources import Client, write

BASE_URL = "https://static.tvmaze.com/uploads/images/medium_landscape/"
MANIFEST = ROOT / "data/manifests/series-scenes-v1.json"
MANIFEST_SHA = "e70e710483ea814e12d0fab6ae62fddd59895a08254aa664aafcc1a0be83c5a5"
FOLDER = ROOT / "artifacts/series-scenes"
MODELS = ROOT / "models/clip-large"
SPLITS = ("ref", "dev", "test", "outside")


def validate(rows, catalogue, legacy):
    episodes, urls, hashes, prior_ids = set(), set(), set(), set()
    members = {part: Counter() for part in SPLITS}
    for key, row in legacy:
        prior_ids.add(key)
        episodes.add(row["tvmaze_episode_id"])
        urls.add(row["source_url"])
        hashes.add(row["sha256"])
    result = []
    for imdb, show, episode, suffix, part, digest in rows:
        key, url = "series:" + imdb, BASE_URL + suffix
        if (part not in members or key in prior_ids or type(show) is not int or show <= 0
                or catalogue.get(imdb) != show or type(episode) is not int or episode <= 0
                or not prior.IMAGE_URL.fullmatch(url) or not re.fullmatch("[0-9a-f]{64}", digest)
                or episode in episodes or url in urls or digest in hashes):
            raise ValueError("Expected distinct episodes, shows and public TVmaze images")
        episodes.add(episode)
        urls.add(url)
        hashes.add(digest)
        members[part][key] += 1
        result.append((key, dict(tvmaze_episode_id=episode, source_url=url, sha256=digest, split=part)))
    keys = set(members["ref"])
    if (not keys or min(members["ref"].values()) < 3 or keys.intersection(members["outside"])
            or any(set(members[part]) != keys for part in ("dev", "test"))):
        raise ValueError("Invalid reference or evaluation split")
    return result


def catalogue():
    raw = MANIFEST.read_bytes().replace(b"\r\n", b"\n")
    if sha256(raw).hexdigest() != MANIFEST_SHA:
        raise ValueError("Unexpected series scenes manifest")
    covers = art.MANIFEST.read_bytes().replace(b"\r\n", b"\n")
    if sha256(covers).hexdigest() != art.MANIFEST_SHA:
        raise ValueError("Unexpected series poster manifest")
    shows = {row[0]: row[1] for row in json.loads(covers)["rows"]}
    original = list(prior.records())
    added = validate(json.loads(raw)["rows"], shows, original + list(prior.records("test")))
    return [(key, dict(row, split="ref", original=True)) for key, row in original] + added


def folder(row):
    return prior.GALLERY if row.get("original") else FOLDER / "images"


def references(rows):
    return [(key, row) for key, row in rows if row["split"] == "ref"]


def collect(rows, offline):
    client = Client(FOLDER)
    for i, (key, row) in enumerate(rows, 1):
        data = prior.obtain(client, folder(row), row, offline=offline)
        if i % 100 == 0:
            print(f"{i}/{len(rows)} catalogue images verified", flush=True)
        yield key, data


def visual_encoder(root=MODELS):
    from src.local_clip import ImageEncoder
    for name, _, digest in SCENE_VISION:
        path = root / name
        if path.resolve() != path or not path.is_file() or file_digest(path) != digest:
            raise ValueError("Prepare CLIP ViT-L/14 with python -m scripts.download_models --scene-encoder")
    return ImageEncoder(root, dimension=768)


def title_vectors(titles=None):
    import numpy as np
    from src.local_clip import _title_encoder
    encode = _title_encoder(MODELS, files=SCENE_TEXT, dimension=768)
    if encode is None:
        raise ValueError("Expected verified CLIP ViT-L/14 text model")
    if titles is None:
        titles = selection()
    # Keep batches for one prompt independent of the order of other prompts.
    return np.stack([encode([prefix + title for title in titles.values()]) for prefix in PROMPTS])


def checksum(raw):
    # Bind the row order, both encoders and preprocessing to the same index.
    settings = ("series-scenes-v1", MANIFEST_SHA, prior.MANIFEST_SHA, DIGEST, PROMPTS,
                SCENE_VISION, SCENE_TEXT, "large-padded", "clip-vit-b-32-center")
    digest = sha256(json.dumps(settings).encode())
    digest.update(raw)
    return digest.hexdigest().encode("ascii")


def prepare(*, offline=False, with_test=False):
    import numpy as np
    if (FOLDER / "images").resolve() != FOLDER / "images":
        raise ValueError("Unexpected episode image directory")
    all_rows = catalogue()
    ref = references(all_rows)
    titles = title_vectors()
    small, large = art.image_model(), visual_encoder()
    vectors = []
    for _, data in collect(ref, offline):
        vectors.append(np.concatenate([large.encode(data, padded=True), small.encode(data)]))
    data = np.stack(vectors).astype("<f4", copy=False).tobytes() + titles.astype("<f4", copy=False).tobytes()
    write(FOLDER / "v1.f32", data)
    write(FOLDER / "v1.sha256", checksum(data))
    print(f"{len(ref)} references for {len(set(key for key, _ in ref))} series, source https://www.tvmaze.com/api")
    if with_test:
        evaluation = [(k, r) for k, r in all_rows if r["split"] != "ref"]
        count = sum(1 for _ in collect(evaluation, offline))
        print(f"{count} evaluation images, excluded from the index")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--offline", action="store_true", help="Use verified local files only")
    cli.add_argument("--with-test", action="store_true", help="Also prepare the separate evaluation images")
    prepare(**vars(cli.parse_args()))
