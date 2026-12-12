"""E5 on CMU alone. Match the article index's prefix, windowing, model, batch size and order."""
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np

from .corpus_release import file_digest
from .defense_data import CMU, RELEASE, films, pinned
from .movie_catalog import E5, ENRICHED, e5_encoder
from .movie_vectors import WIDTH, descriptions


def original(row):
    return {k: row[k] for k in ("title", "year", "original")}


def prepare_control(model, folder=ENRICHED):
    key = sha256(json.dumps([RELEASE, E5, file_digest(Path(__file__)),
                             file_digest(Path(__file__).with_name("movie_vectors.py"))]).encode()).hexdigest()
    info = folder / "e5-control.json"
    dest = folder / "e5-control.f32"
    if info.exists() and dest.exists():
        data = json.loads(info.read_text("utf-8"))
        if (data["key"] != key or file_digest(dest) != data["sha256"]
                or dest.stat().st_size != data["rows"] * WIDTH * 4):
            raise ValueError("Control cache does not match the CMU release and model")
        return data
    folder.mkdir(exist_ok=True, parents=True)
    start = perf_counter()
    batch = []
    movies = rows = 0
    with TemporaryDirectory(dir=folder) as tmp:
        vectors = Path(tmp) / dest.name
        with vectors.open("wb") as file:
            def write(strings):
                block = model.encode(strings)
                if (block.shape != (len(strings), WIDTH) or
                        not np.allclose(np.linalg.norm(block, axis=1), 1., atol=1e-4)):
                    raise ValueError("Invalid E5 output")
                block.astype("<f4", copy=False).tofile(file)

            for _, title, year, plot in films(pinned(CMU)):
                if not title.strip() or not plot.strip():
                    continue
                batch.extend(descriptions(dict(title=title, year=year, original=plot)))
                movies += 1
                while len(batch) >= 32:
                    write(batch[:32])
                    del batch[:32]
                    rows += 32
                if movies % 2000 == 0:
                    print(f"CMU only: {movies} films, {rows} vectors, {perf_counter()-start:.1f} s", flush=True)
            if batch:
                write(batch)
                rows += len(batch)
        if movies != 42207 or vectors.stat().st_size != rows * WIDTH * 4:
            raise ValueError("Incomplete CMU control")
        data = dict(key=key, sha256=file_digest(vectors), rows=rows, width=WIDTH, movies=movies,
                    model="intfloat/multilingual-e5-small", doc_prefix="passage: ", query_prefix="query: ",
                    token_limit=256, build_seconds=perf_counter()-start, bytes=vectors.stat().st_size)
        meta = Path(tmp) / info.name
        meta.write_text(json.dumps(data, indent=2)+"\n", encoding="utf-8")
        vectors.replace(dest)
        meta.replace(info)
    return data


if __name__ == "__main__":
    print(json.dumps(prepare_control(e5_encoder()), indent=2))
