"""Local image retrieval for the CMU film collection. No reference stills or queries needed."""
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np

from scripts.corpus_release import file_digest
from scripts.download_models import TITLE_MODELS
from .local_clip import ImageEncoder, norm, title_pairs
from .scene_rank import top


def media_files():
    sources = json.loads((Path(__file__).resolve().parents[1] / "scripts/media_models.json").read_text(
        encoding="utf-8"))
    models = [r for r in sources if r[0].startswith("whisper/") or
              r[0] in ("clip/vision.onnx", "clip/preprocess.json")]
    models += [["clip/" + f, url, sha] for f, url, sha in TITLE_MODELS]
    return models


def prepare():
    from scripts.download_models import obtain

    for key, url, digest in media_files():
        obtain(Path("models") / key, url, digest)


def catalog():
    """Mirrors the release filter and order, retaining the release identifier of each movie."""
    from scripts.defense_data import CMU, films, pinned

    return [("wiki:" + wiki, title, year if year and 1880 <= year <= 2013 else None)
            for wiki, title, year, plot in films(pinned(CMU)) if title.strip() and plot.strip()]


def key_for(records):
    # The prompts and the image/text normalization are part of the cache key.
    modules = [Path(__file__), Path(__file__).with_name("local_clip.py")]
    data = [records, [sha for _, _, sha in TITLE_MODELS], [file_digest(m) for m in modules]]
    return sha256(json.dumps(data, ensure_ascii=False).encode("utf-8")).hexdigest()


def build_vectors(root, records, cache):
    """Persist only normalized numeric rows in catalog order. No deserialized Python objects."""
    key = key_for(records)
    cache.mkdir(parents=True, exist_ok=True)
    data = cache / f"clip-movies-{key}.f32"
    info = data.with_suffix(".json")
    shape = (len(records), 512)
    if not records or len({r[0] for r in records}) != len(records):
        raise ValueError("Expected distinct movie IDs")
    if info.exists() and data.exists():
        meta = json.loads(info.read_text(encoding="utf-8"))
        if (meta["key"] != key or meta["sha256"] != file_digest(data)
                or data.stat().st_size != len(records) * 512 * 4):
            raise ValueError("Invalid movie title index")
        cached = True
    else:
        started = perf_counter()
        keys, titles, years = zip(*records)
        pairs = title_pairs(root, titles, keys, years)
        if pairs is None or pairs.shape != (2, *shape):
            raise ValueError("Missing or incorrect CLIP text model")
        values = norm(pairs.mean(axis=0)).astype("<f4")
        with TemporaryDirectory(dir=cache) as tmp:
            tmpfile = Path(tmp) / data.name
            values.tofile(tmpfile)
            meta = dict(key=key, sha256=file_digest(tmpfile), movies=len(records), width=512, prompts=2,
                        build_seconds=perf_counter() - started, index_bytes=tmpfile.stat().st_size)
            marker = tmpfile.with_suffix(".json")
            marker.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
            tmpfile.replace(data)
            marker.replace(info)
        cached = False
    return np.memmap(data, dtype="<f4", mode="r", shape=shape), {**meta, "cached": cached}


def blend(text, visual, limit=10):
    """Equal-weight reciprocal rank fusion over up to ten works per channel."""
    scores = {}
    for branch in (text[:10], visual[:10]):
        if len(set(branch)) != len(branch):
            raise ValueError("Repeated film ID in a ranked list")
        for pos, work in enumerate(branch, 1):
            scores[work] = scores.get(work, 0.) + 1 / (60 + pos)
    return sorted(scores, key=lambda work: (-scores[work], work))[:limit]


def corroborated(text, visual):
    """Conservative optional display policy. Never identify an unseen work with certainty."""
    return [text[0]] if text and visual and text[0] == visual[0] else []


class MoviePictures:
    def __init__(self, ordered_ids, root=Path("models/clip"), cache=Path("artifacts/defense-cache")):
        self.records = catalog()
        ids = [row[0] for row in self.records]
        if ids != list(ordered_ids):
            raise ValueError("The image catalogue and the scene index disagree")
        self.vectors, self.info = build_vectors(root, self.records, cache)
        self.encoder = ImageEncoder(root)
        self.names = {key: (name, year) for key, name, year in self.records}

    def encode(self, frames):
        return [self.encoder.encode(buf, padded=True) for buf in frames]

    def match(self, features, limit=10):
        if not len(features):
            return []
        query = norm(np.mean(features, axis=0))
        with np.errstate(all="ignore"):
            scores = self.vectors @ query
        if not np.all(np.isfinite(scores)):
            raise ValueError("Invalid visual similarity")
        return [self.records[pos][0] for pos in top(scores, limit)]

    def describe(self, work):
        title, year = self.names[work]
        return dict(target_id=work, title=title, year=year, target_scope="movie", via=["clip"],
                    text="", source_url="https://en.wikipedia.org/?curid=" + work.removeprefix("wiki:"))


if __name__ == "__main__":
    prepare()
    _, details = build_vectors(Path("models/clip"), catalog(), Path("artifacts/defense-cache"))
    print(json.dumps(details, indent=2))
