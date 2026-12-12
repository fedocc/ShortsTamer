"""Build a supplement to all three local TVmaze indices.

Run after scripts.series_titles, scripts.series_posters and scripts.series_scenes.
Only reference images are encoded. The original arrays and the independent
evaluation partitions are unchanged. No player or viewer data is needed.
"""
import argparse
from hashlib import sha256
import json
import re
import unicodedata

from . import series_scenes as base
from . import series_posters as art
from . import series_titles as names
from .download_models import TITLE_MODELS
from .visual_sources import Client, IMDB, write

MANIFEST = names.ROOT / "data/manifests/series-scenes-v2.json"
MANIFEST_SHA = "79294fbba26e0e807313e38ebbbe84a73bbb4ba8a1b54e0cc28da2562a3e02e7"


def extra_covers(rows, existing, titles):
    """Reject duplicate owners and ambiguous filenames before any download."""
    identifiers = set(titles)
    shows = {r[1] for r in existing}
    files = {r[2] for r in existing}
    digests = {r[3] for r in existing}
    covers = []
    for key, show, title, suffix, digest in rows:
        if (not IMDB.fullmatch(key) or key in identifiers or type(show) is not int or show <= 0
                or show in shows or not isinstance(title, str) or not 2 <= len(title) <= 120
                or title.strip() != title or any(c in "<>" or unicodedata.category(c).startswith("C")
                                               for c in title)
                or not re.fullmatch(r"[0-9]{1,6}/[0-9]{1,10}\.jpg", suffix) or suffix in files
                or not re.fullmatch("[0-9a-f]{64}", digest) or digest in digests):
            raise ValueError("Invalid additional series identity or poster")
        identifiers.add(key)
        shows.add(show)
        files.add(suffix)
        digests.add(digest)
        covers.append(art.Poster(key, title, art.BASE_URL + suffix, digest, show))
    return covers


def catalogue():
    from .check_series_scenes import verify_split
    raw = MANIFEST.read_bytes().replace(b"\r\n", b"\n")
    if sha256(raw).hexdigest() != MANIFEST_SHA:
        raise ValueError("Unexpected series supplement manifest")
    manifest = json.loads(raw)
    if manifest["version"] != 2 or manifest["base_manifest_sha256"] != base.MANIFEST_SHA:
        raise ValueError("Series supplement requires its original base")
    locked = art.MANIFEST.read_bytes().replace(b"\r\n", b"\n")
    if sha256(locked).hexdigest() != art.MANIFEST_SHA:
        raise ValueError("Unexpected poster map")
    existing = json.loads(locked)["rows"]
    covers = extra_covers(manifest["posters"], existing, names.selection())
    owners = {r[0]: r[1] for r in existing + manifest["posters"]}
    previous = base.catalogue() + list(base.prior.records("test"))
    rows = base.validate(manifest["rows"], owners, previous)
    indexed = {k for k, _ in base.references(rows)}
    if (not covers or any("series:" + r.target not in indexed for r in covers)
            or any(row["split"] == "outside" for _, row in rows)):
        raise ValueError("Missing or unexpected series in supplement")
    photos = {r[3] for r in existing} | {r.digest for r in covers}
    if any(row["sha256"] in photos for _, row in previous + rows):
        raise ValueError("Scene and poster overlap")
    verify_split(previous + rows)
    return covers, rows


def checksum(data):
    # Keep the byte layout bound to both versions and the same encoders.
    config = ["series-supplement-v2", MANIFEST_SHA, base.checksum(b"").decode(),
              art.MANIFEST_SHA, TITLE_MODELS, "large-padded/small-center/poster-padded"]
    h = sha256(json.dumps(config).encode())
    h.update(data)
    return h.hexdigest().encode("ascii")


def shapes(references, covers):
    return ((references, 1280), (len(names.PROMPTS), covers, 768),
            (2, len(names.PROMPTS), covers, 512), (covers, 512))


def unpack(data, references, covers):
    """Check finite, L2-normalized segments before attaching any of them."""
    import numpy as np
    sizes = shapes(references, covers)
    if len(data) != 4 * sum(int(np.prod(shape)) for shape in sizes):
        raise ValueError("Unexpected series supplement size")
    values = np.frombuffer(data, dtype="<f4")
    arrays = []
    start = 0
    for shape in sizes:
        end = start + int(np.prod(shape))
        arrays.append(values[start:end].reshape(shape))
        start = end
    for block in (arrays[0][:, :768], arrays[0][:, 768:], *arrays[1:]):
        if (not np.isfinite(block).all()
                or not np.allclose(np.linalg.norm(block, axis=-1), 1., atol=1e-4)):
            raise ValueError("Invalid series supplement vector")
    return tuple(arrays)


def prepare(*, offline=False, with_test=False):
    import numpy as np
    for root in (base.FOLDER, art.FOLDER):
        if (root / "images").resolve() != root / "images":
            raise ValueError("Unexpected series catalogue directory")
    for path in (base.FOLDER / "v1.f32", art.FOLDER / "v1.f32", names.INDEX):
        if path.resolve() != path or not path.is_file():
            raise ValueError("Prepare original title, poster and scene indices first")
    covers, rows = catalogue()
    targets = {p.target: p.title for p in covers}
    titles = base.title_vectors(targets)
    prompts = names.encode(targets)
    model, small = base.visual_encoder(), art.image_model()
    client = Client(art.FOLDER)
    pictures = np.stack([small.encode(art.obtain(client, p, offline), padded=True) for p in covers])
    ref = base.references(rows)
    scenes = np.stack([np.concatenate([model.encode(image, padded=True), small.encode(image)])
                       for _, image in base.collect(ref, offline)])
    data = b"".join(x.astype("<f4", copy=False).tobytes() for x in (scenes, titles, prompts, pictures))
    unpack(data, len(ref), len(covers))
    write(base.FOLDER / "v2.f32", data)
    write(base.FOLDER / "v2.sha256", checksum(data))
    print(f"Added {len(ref)} references for {len(set(k for k, _ in ref))} series, "
          f"{len(covers)} new titles and posters, source https://www.tvmaze.com/api")
    if with_test:
        samples = [(k, r) for k, r in rows if r["split"] != "ref"]
        count = sum(1 for _ in base.collect(samples, offline))
        print(f"{count} evaluation images, excluded from the index")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--offline", action="store_true", help="Require a complete verified local cache")
    cli.add_argument("--with-test", action="store_true", help="Verify development and test files too")
    prepare(**vars(cli.parse_args()))
