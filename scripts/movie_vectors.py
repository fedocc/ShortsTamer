"""Build unsupervised E5 article vectors for a second iteration without reading any queries."""
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np

from .corpus_release import file_digest
from .movie_catalog import E5, ENRICHED, articles, e5_encoder, prepare_articles

WIDTH = 384


def passages(row, length=124, cap=4):
    """Cover both ends even for the longest plots. Keep one lead, at most four narrative windows."""
    plot = (row.get("article_plot") or row["original"]).split()
    if not plot or length < 1 or cap < 2:
        raise ValueError("Invalid narrative window")
    lead = (row.get("lead") or row["original"]).split()[:length]
    yield " ".join(lead)
    n = min(cap, (len(plot)+length-1)//length)
    for i in range(n):
        pos = round(i * max(0, len(plot) - length) / max(1, n - 1))
        yield " ".join(plot[pos:pos+length])


def descriptions(row):
    title = row["title"]
    if row["year"] and 1880 <= row["year"] <= 2013:
        title += " (" + str(row["year"]) + ")"
    return ["passage: " + title + ". " + p for p in passages(row)]


def vector_key(manifest):
    key = [file_digest(Path(__file__)), manifest["key"], manifest["sha256"],
           [sha for _, _, sha in E5], WIDTH]
    return hashlib.sha256(json.dumps(key).encode()).hexdigest()


def prepare_vectors(model, folder=ENRICHED):
    manifest = prepare_articles(folder)
    key = vector_key(manifest)
    info = folder / "e5-index.json"
    dest = folder / "e5-index.f32"
    if info.exists() and dest.exists():
        data = json.loads(info.read_text("utf-8"))
        if (data["key"] != key or file_digest(dest) != data["sha256"]
                or dest.stat().st_size != data["rows"] * WIDTH * 4):
            raise ValueError("E5 cache does not match article and model provenance")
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
                    raise ValueError("Incorrect E5 output")
                block.astype("<f4", copy=False).tofile(file)

            for i, row in enumerate(articles(folder), start=1):
                batch.extend(descriptions(row))
                while len(batch) >= 32:
                    write(batch[:32])
                    del batch[:32]
                    total += 32
                if i % 2000 == 0:
                    print(f"E5: {i} films, {total} vectors, {perf_counter() - start:.1f} s", flush=True)
            if batch:
                write(batch)
                total += len(batch)
        if i != manifest["cmu_films"] or vectors.stat().st_size != total * WIDTH * 4:
            raise ValueError("Incomplete E5 index")
        data = dict(key=key, sha256=file_digest(vectors), rows=total, width=WIDTH, movies=i,
                    model="intfloat/multilingual-e5-small", doc_prefix="passage: ", query_prefix="query: ",
                    token_limit=256, build_seconds=perf_counter()-start, bytes=vectors.stat().st_size)
        meta = Path(tmp) / info.name
        meta.write_text(json.dumps(data, indent=2)+"\n", encoding="utf-8")
        vectors.replace(dest)
        meta.replace(info)
    return data


if __name__ == "__main__":
    print(json.dumps(prepare_vectors(e5_encoder()), indent=2))
