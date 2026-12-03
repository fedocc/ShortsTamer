"""Build a label-free BGE view in the exact order of the E5 windows."""
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np

from src.bge import BGE, INSTRUCTION
from .corpus_release import file_digest
from .download_models import obtain
from .movie_catalog import ENRICHED, articles, prepare_articles
from .movie_vectors import WIDTH, descriptions as e5_descriptions

BASE = "https://huggingface.co/Xenova/bge-small-en-v1.5/resolve/ea104dacec62c0de699686887e3f920caeb4f3e3/"
FILES = (("tokenizer.json", "tokenizer.json", "d241a60d5e8f04cc1b2b3e9ef7a4921b27bf526d9f6050ab90f9267a1f9e5c66"),
         ("model.onnx", "onnx/model_quantized.onnx", "6c9c6101a956d62dfb5e7190c538226c0c5bb9cb27b651234b6df063ee7dbfe4"))
MODEL = Path("models/movie-bge")


def bge_encoder(path=MODEL):
    for name, remote, sha in FILES:
        obtain(path / name, BASE+remote, sha)
    return BGE(path)


def descriptions(row):
    return [s.removeprefix("passage: ") for s in e5_descriptions(row)]


def vector_key(manifest):
    key = [file_digest(Path(__file__)), file_digest(Path("src/bge.py")),
           file_digest(Path("scripts/movie_vectors.py")), manifest["key"], manifest["sha256"],
           [sha for _, _, sha in FILES], WIDTH]
    return hashlib.sha256(json.dumps(key).encode()).hexdigest()


def prepare_vectors(model, folder=ENRICHED):
    manifest = prepare_articles(folder)
    key = vector_key(manifest)
    info = folder / "bge-index.json"
    dest = folder / "bge-index.f32"
    if info.exists() and dest.exists():
        data = json.loads(info.read_text("utf-8"))
        if (data["key"] != key or file_digest(dest) != data["sha256"]
                or dest.stat().st_size != data["rows"] * WIDTH * 4):
            raise ValueError("BGE cache does not match article and model provenance")
        return data
    start = perf_counter()
    # Do not let thread scheduling or query order change the ONNX quantization batches.
    batch = []
    total = 0
    with TemporaryDirectory(dir=folder) as tmp:
        vectors = Path(tmp) / dest.name
        with vectors.open("wb") as file:
            def write(strings):
                block = model.encode(strings)
                if (block.shape != (len(strings), WIDTH) or
                        not np.allclose(np.linalg.norm(block, axis=1), 1., atol=1e-4)):
                    raise ValueError("Incorrect BGE output")
                block.astype("<f4", copy=False).tofile(file)

            for i, row in enumerate(articles(folder), start=1):
                batch.extend(descriptions(row))
                while len(batch) >= 32:
                    write(batch[:32])
                    del batch[:32]
                    total += 32
                if i % 2000 == 0:
                    print(f"BGE: {i} films, {total} vectors, {perf_counter() - start:.1f} s", flush=True)
            if batch:
                write(batch)
                total += len(batch)
        if i != manifest["cmu_films"] or vectors.stat().st_size != total * WIDTH * 4:
            raise ValueError("Incomplete BGE index")
        data = dict(key=key, sha256=file_digest(vectors), rows=total, width=WIDTH, movies=i,
                    model="BAAI/bge-small-en-v1.5", doc_prefix="", query_prefix=INSTRUCTION,
                    token_limit=256, build_seconds=perf_counter()-start, bytes=vectors.stat().st_size)
        meta = Path(tmp) / info.name
        meta.write_text(json.dumps(data, indent=2)+"\n", encoding="utf-8")
        vectors.replace(dest)
        meta.replace(info)
    return data


if __name__ == "__main__":
    print(json.dumps(prepare_vectors(bge_encoder()), indent=2))
