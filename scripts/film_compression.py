"""Replay the frozen V3 fusion after compressing only its BGE matrix. Never read test questions."""
import argparse
import json
from pathlib import Path
import re
from statistics import mean, median
from tempfile import TemporaryDirectory
from time import perf_counter_ns

from .aligned import aligned
from .corpus_release import file_digest, read_rows
from .defense_data import SEED
from .defense_metrics import latency, one_answer, summary
from .save_defense import read

BASE = Path("experiments/defense")
PUBLISHED = Path("experiments/compression-v3.json")
METHODS = ("exact", "sq8", "pca", "pq", "pq100")
REPEATS = 3
CANDIDATES = 100


def config():
    ranks = BASE / "third-dev-ranks.jsonl"
    resources = read(BASE / "third-resources.json")["bge"]
    scale = read(BASE / "third-scale.json")
    geo = scale["geometry"]
    n, d = resources["rows"], resources["width"]
    m, k = geo["subspaces"], geo["centroids_per_subspace"]
    projected = geo["dimensions"]
    transform = 4 * (d + d * projected)
    pq = transform + n * m + 4 * k * projected
    memory = dict(exact=n*d*4, sq8=n*(d+4), pca=transform+n*projected*4,
                  pq=pq, pq100=pq+n*d*4)
    if memory["pq"] != scale["results"]["pq"]["vector_index_bytes"]:
        raise ValueError("Inconsistent PQ layout")
    return dict(seed=SEED, evaluation="tot24-real-dev", source_sha256=file_digest(ranks),
                matrix_sha256=resources["sha256"], n=n, d=d, components=projected,
                per_method_bytes=memory, shortlist=CANDIDATES, repeats=REPEATS,
                timed="section scores, pooling, normalization, fusion, ranking; excludes encoding and BM25")


def validate_ids(ids, size):
    if (len(ids) != size or len(set(ids)) != size
            or not all(isinstance(item, str) and re.fullmatch("wiki:[1-9][0-9]*", item) for item in ids)):
        raise ValueError("Bad film list")


def aggregate(rows):
    source = list(read_rows(BASE / "third-dev-ranks.jsonl"))
    if len(source) != 90 or len({r["query_id"] for r in source}) != 90:
        raise ValueError("Wrong validation cohort")
    for row, ref in aligned(rows, source):
        if (row["query_id"] != ref["query_id"] or row["correct"] != ref["correct"]
                or row["order"]["exact"] != ref["top10"]["half_bge"]):
            raise ValueError("Exact film ranking differs from V3 development")
        if (set(row["order"]) != set(METHODS) or set(row["ns"]) != set(METHODS)
                or not 1 <= row["parts"] <= 5):
            raise ValueError("Missing or unexpected variant")
        validate_ids(row["candidates"], CANDIDATES)
        for key in METHODS:
            validate_ids(row["order"][key], 10)
            durations = row["ns"][key]
            if len(durations) != REPEATS or any(type(t) is not int or t <= 0 for t in durations):
                raise ValueError("Need three measured timings per method and question")
        if (row["order"]["pq"] != row["candidates"][:10]
                or set(row["order"]["pq100"]).difference(row["candidates"])):
            raise ValueError("A film outside the PQ shortlist was reranked")
    result = {}
    for key in METHODS:
        scores = [one_answer(r["order"][key], r["correct"]) for r in rows]
        same_first = sum(r["order"][key][0] == r["order"]["exact"][0] for r in rows)
        shared = [len(set(r["order"][key]).intersection(r["order"]["exact"]))/10 for r in rows]
        result[key] = dict(**summary(scores), same_first=same_first, mean_overlap=mean(shared),
                           **latency([median(r["ns"][key]) for r in rows]))
    return dict(questions=len(rows), retained_targets=sum(r["correct"] in r["candidates"] for r in rows),
                results=result)


def embeddings(index, query):
    """Match the serving batch including the unsplit vector used to select displayed excerpts."""
    import numpy as np
    from src.bge import INSTRUCTION
    from src.scene_rank import query_parts
    parts = query_parts(query, width=86, cap=5)
    vectors = index.encoder.encode([INSTRUCTION + query])
    if len(parts) > 1:
        vectors = np.vstack((vectors, index.encoder.encode([INSTRUCTION + s for s in parts])))
    return vectors, len(parts)


def combine(values, starts):
    import numpy as np
    from src.third_rank import pool
    if not np.isfinite(values).all():
        raise ValueError("Nonfinite section similarities")
    best = pool(values, starts)
    return best[:, 0] if values.shape[1] == 1 else best[:, 1:].mean(axis=1)


def selected_scores(vectors, query, starts, chosen):
    """Take exact maxima for specified films. Exclude each introductory row."""
    import numpy as np
    ends = np.append(starts[1:], len(vectors))
    lengths = ends[chosen] - starts[chosen] - 1
    if not len(chosen) or min(lengths) < 1:
        raise ValueError("Missing body sections")
    bases = np.cumsum(lengths) - lengths
    positions = np.arange(lengths.sum()) + np.repeat(starts[chosen] + 1 - bases, lengths)
    with np.errstate(all="ignore"):
        raw = vectors[positions] @ query.T
    if not np.isfinite(raw).all():
        raise ValueError("Invalid refined vectors")
    best = np.maximum.reduceat(raw, bases, axis=0)
    return best[:, 0] if raw.shape[1] == 1 else best[:, 1:].mean(axis=1)


class Compression:
    def __init__(self, index, directory):
        import numpy as np
        from src.benchmark import _Compressed
        from src.product_quantization import ProductQuantizer
        from src.semantic import DenseIndex
        v = index.vectors
        if v.offset or v.dtype != np.float32 or not v.flags.c_contiguous:
            raise ValueError("Expected the pinned section matrix")
        self.starts, self.matrix = index.starts, v
        self.sq = _Compressed(DenseIndex.restore(index.encoder, Path(v.filename), v.shape), directory)
        self.pq = ProductQuantizer(v, seed=SEED, subspaces=32, centers=256)
        self.pca = np.empty((len(v), self.pq.rotation.shape[1]), dtype=np.float32)
        for i in range(0, len(v), 4096):
            segment = self.pca[i:i+4096]
            segment[:] = self.pq.project(v[i:i+4096]).reshape(segment.shape)
        projected_bytes = self.pca.nbytes + self.pq.mean.nbytes + self.pq.rotation.nbytes
        self.memory = dict(exact=v.nbytes, sq8=self.sq.index_bytes, pca=projected_bytes,
                           pq=self.pq.index_bytes, pq100=self.pq.index_bytes+v.nbytes)

    def products(self, name, query):
        import numpy as np
        with np.errstate(all="ignore"):
            if name == "exact":
                return self.matrix @ query.T
            if name == "pca":
                return self.pca @ (query @ self.pq.rotation).T + (query @ self.pq.mean)
            if name == "sq8":
                sq = self.sq
                out = np.empty((len(self.matrix), len(query)), dtype=np.float32)
                for i in range(0, len(out), sq.block):
                    block = slice(i, i + sq.block)
                    out[block] = (sq.codes[block].astype(np.float32) @ query.T) * sq.scales[block, None]
                return out
            if name in ("pq", "pq100"):
                return np.column_stack([self.pq.approximate_scores(vec) for vec in query])
        raise ValueError(name)

    def rank(self, name, query, words):
        import numpy as np
        from src.movie_rank import normalize
        from src.scene_rank import top
        dense = combine(self.products(name, query), self.starts)
        scores = (words + normalize(dense)) * .5
        if name != "pq100":
            return top(scores, 10, positive=True), None
        candidates = top(scores, CANDIDATES, positive=True)
        chosen = np.sort(candidates)
        dense[chosen] = selected_scores(self.matrix, query, self.starts, chosen)
        new_scores = (words + normalize(dense)) * .5
        return chosen[top(new_scores[chosen], 10, positive=True)], candidates


def run():
    from src.movie_rank import normalize, terms
    from src.scene_rank import lexical_scores
    from .movie_index import open_selected
    from .tot24 import tasks
    settings = config()
    index = open_selected()
    if file_digest(index.vectors.filename) != settings["matrix_sha256"]:
        raise ValueError("BGE index mismatch. Use the published snapshot's matrix before comparing.")
    questions = [r for r in tasks(index.groups)[0]["real"] if r["covered"]]
    result = []
    with TemporaryDirectory(prefix="shortstamer-sq8-") as tmp:
        comp = Compression(index, Path(tmp))
        if comp.memory != settings["per_method_bytes"]:
            raise ValueError("Unexpected compression layout")
        for i, row in enumerate(questions):
            query, parts = embeddings(index, row["text"])
            scores = normalize(lexical_scores(index.base.fields["enriched"], terms(row["text"], query=True)))
            if i == 0:
                for key in METHODS:
                    comp.rank(key, query, scores)
            times, orders, candidates = {key: [] for key in METHODS}, {}, []
            for repeat in range(REPEATS):
                offset = (i + repeat) % len(METHODS)
                for key in METHODS[offset:] + METHODS[:offset]:
                    start = perf_counter_ns()
                    ids, kept = comp.rank(key, query, scores)
                    times[key].append(perf_counter_ns()-start)
                    movies = [index.ids[j] for j in ids]
                    if orders.setdefault(key, movies) != movies:
                        raise ValueError("Ranking differs between repeats")
                    if kept is not None:
                        picked = [index.ids[j] for j in kept]
                        if candidates and candidates != picked:
                            raise ValueError("Shortlist differs between repeats")
                        candidates = picked
            result.append(dict(query_id=row["query_id"], correct=row["correct"], parts=parts,
                               order=orders, ns=times, candidates=candidates))
            if (i + 1) % 10 == 0:
                print(i+1, "questions", flush=True)
    return dict(config=settings, summary=aggregate(result), rows=result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--output", type=Path, help="Run the experiment and write a new JSON file")
    group.add_argument("--check", type=Path, default=PUBLISHED, help="Recompute the summary from the saved ID lists")
    args = parser.parse_args()
    if args.output:
        if args.output.exists() or args.output.suffix != ".json":
            parser.error("Choose an unused .json file")
        data = run()
        with args.output.open("x", encoding="utf-8") as out:
            json.dump(data, out, separators=(",", ":"), allow_nan=False)
            out.write("\n")
    else:
        data = read(args.check)
        if data["config"] != config() or aggregate(data["rows"]) != data["summary"]:
            raise ValueError("Compression results do not match")
    print(json.dumps(data["summary"], indent=2))


if __name__ == "__main__":
    main()
