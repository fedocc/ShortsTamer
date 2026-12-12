"""Prepare local CLIP vectors of show names from the locked public selection.

Run with python -m scripts.series_titles after preparing the two text models.
Only catalogue text enters this cache. The server never builds it on demand.
"""
import argparse
from hashlib import sha256
import json
from pathlib import Path

from .corpus_release import file_digest
from .visual_sources import IMDB, write

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "data/manifests/ru-diverse-corpus-selection-2026-11-19.jsonl"
DIGEST = "59c4dc80ffc5e5534bd28c4da70b9e834310353635ffe992c87c75b23152247b"
INDEX = ROOT / "artifacts/series-titles/v1.f32"
PROMPTS = ("a scene from ", "a frame from the TV series ")


def selection():
    raw = SOURCE.read_bytes().replace(b"\r\n", b"\n")
    if sha256(raw).hexdigest() != DIGEST:
        raise ValueError("Expected the locked public selection from 19 November")
    groups = {}
    for row in map(json.loads, raw.splitlines()):
        key, title = row.get("series_imdb_id"), row.get("series_title")
        if (row.get("is_adult") == "0" and row.get("title_type") == "tvEpisode"
                and title and key and IMDB.fullmatch(key)):
            groups.setdefault(key, set()).add(title)
    return {key: next(iter(names)) for key, names in sorted(groups.items()) if len(names) == 1}


def checksum(titles, data):
    settings = json.dumps([DIGEST, PROMPTS, list(titles.items())], ensure_ascii=False).encode()
    key = sha256(settings)
    key.update(data)
    return key.hexdigest().encode("ascii")


def encode(titles):
    import numpy as np
    from src.local_clip import _title_encoder, text_embeddings
    root = ROOT / "models/clip"
    encoder = _title_encoder(root)
    if encoder is None:
        raise ValueError("Prepare CLIP titles with python -m scripts.download_models --clip-titles")
    models = json.loads((ROOT / "scripts/media_models.json").read_text())
    locked = {name: digest for name, _, digest in models}
    for name in ("text.onnx", "tokenizer.json", "projection.safetensors"):
        if file_digest(root / name) != locked["clip/" + name]:
            raise ValueError("Expected pinned multilingual text model")
    texts = [prefix + title for prefix in PROMPTS for title in titles.values()]
    values = np.stack((encoder(texts), np.concatenate(list(text_embeddings(texts, root, len(texts))))))
    if values.shape != (2, 2 * len(titles), 512) or not np.isfinite(values).all():
        raise ValueError("Invalid catalogue vectors")
    return values.reshape(2, len(PROMPTS), len(titles), 512)


def prepare():
    titles = selection()
    raw = encode(titles).astype("<f4", copy=False).tobytes()
    if INDEX.parent.resolve() != INDEX.parent:
        raise ValueError("Unexpected index directory")
    write(INDEX, raw)
    write(INDEX.with_suffix(".sha256"), checksum(titles, raw))
    print(f"Prepared {len(titles)} show names, two encoders, two prompts each")


if __name__ == "__main__":
    argparse.ArgumentParser(description=__doc__).parse_args()
    prepare()
