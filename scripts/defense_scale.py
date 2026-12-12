"""Measured work, memory and recall on the same vectors. Use development topics only."""
from collections import Counter, defaultdict
from statistics import mean
from tempfile import TemporaryDirectory
from pathlib import Path
from time import perf_counter, perf_counter_ns

import numpy as np

from src.benchmark import _Compressed
from src.ivf import IVFIndex
from src.product_quantization import ProductQuantizer, ivf_candidates
from src.scene_rank import top
from .defense_data import SEED
from .defense_metrics import latency


def hubness(runs, size, groups=None):
    counts = Counter()
    for ranking in runs:
        counts.update({int(groups[i]) if groups is not None else int(i) for i in ranking})
    if not counts:
        raise ValueError("No neighbors")
    values = np.asarray(list(counts.values()), dtype=np.float64)
    mu = values.sum() / size
    remaining = size - len(values)
    var = (((values - mu) ** 2).sum() + remaining * mu ** 2) / size
    third = (((values - mu) ** 3).sum() - remaining * mu ** 3) / size
    return dict(entities_seen=len(counts), missing=size - len(values), maximum=max(counts.values()),
                skewness=float(third / max(var ** 1.5, 1e-12)), top5=counts.most_common(5))


def centered_search(vectors, query, center, norms):
    with np.errstate(all="ignore"):
        q = query - center
        q = q / max(np.linalg.norm(q), 1e-9)
        scores = (vectors @ q - center @ q) / norms
    if not np.all(np.isfinite(scores)):
        raise ValueError("Non-finite centered cosine")
    return top(scores, 10)


def test_scale(index, topics, *, clusters=256, subspaces=32, centers=256, sections=False,
               section_prefix="query: ", section_model="E5"):
    if any(not q["query_id"].startswith("tot23-dev-") for q in topics):
        raise ValueError("Use development queries only for index diagnostics")
    vectors = index.vectors
    count, width = vectors.shape
    exact_bytes = int(vectors.nbytes)
    if sections:
        from src.semantic import DenseIndex
        if vectors.offset or not vectors.flags.c_contiguous or vectors.dtype != np.dtype("float32"):
            raise ValueError("Expected an unmodified section matrix")
        dense = DenseIndex.restore(index.model, Path(vectors.filename), vectors.shape)
        groups = np.repeat(np.arange(len(index.ids)), np.diff(np.append(index.starts, count)))
    else:
        dense = index.dense
        groups = np.frombuffer(index.search.lexical._groups, dtype=np.uint32)
    if len(groups) != count:
        raise ValueError("Missing movie assignments")
    started = perf_counter()
    ivf = IVFIndex(dense, clusters, SEED)
    ivf_seconds = perf_counter() - started
    started = perf_counter()
    pq = ProductQuantizer(vectors, seed=SEED, subspaces=subspaces, centers=centers)
    pq_seconds = perf_counter() - started
    norms = np.empty(count, dtype=np.float32)
    for start in range(0, count, 8192):
        section = slice(start, start + 8192)
        norms[section] = np.maximum(np.linalg.norm(vectors[section] - pq.mean, axis=1), 1e-9)
    probes = sorted({min(c, clusters) for c in (1, 4, 16, 64)})
    stats, seconds = defaultdict(list), {}
    exact_lists, centered_lists, trials = [], [], []
    target_hits = Counter()
    with TemporaryDirectory() as tmp:
        started = perf_counter()
        i8 = _Compressed(dense, Path(tmp))
        seconds["int8"] = perf_counter() - started
        sizes = dict(exact=exact_bytes, int8=i8.index_bytes, pq=pq.index_bytes)
        for q in topics:
            if not q["covered"]:
                continue
            vector = dense.embed((section_prefix if sections else "") + q["text"])
            time = perf_counter_ns()
            gold = [j for j, _ in dense.search(vector, 10)]
            elapsed = perf_counter_ns() - time
            stats["exact"].append((1., count, elapsed))
            trial = {"exact": [gold, count, elapsed]}
            trials.append(dict(query_id=q["query_id"], runs=trial))
            exact_lists.append(gold)
            centered = centered_search(vectors, vector, pq.mean, norms)
            centered_lists.append(centered)
            for name, run in (("original", gold), ("centered", centered)):
                target_hits[name] += any(index.ids[groups[i]] == q["correct"] for i in run)
            reference = set(gold)

            def measure(name, hits, work, start_ns):
                elapsed = perf_counter_ns() - start_ns
                ids = [int(i) for i, _ in hits]
                trial[name] = [ids, int(work), elapsed]
                recall = len(reference.intersection(ids)) / len(gold)
                stats[name].append((recall, work, elapsed))

            for n in probes:
                start_ns = perf_counter_ns()
                hits, scanned = ivf.search(vector, 10, n)
                measure(f"ivf_{n}", hits, scanned, start_ns)
                sizes[f"ivf_{n}"] = ivf.index_bytes
            start_ns = perf_counter_ns()
            measure("int8", i8.search(vector, 10), count, start_ns)
            start_ns = perf_counter_ns()
            measure("pq", pq.search(vector, 10), count, start_ns)
            n = min(16, clusters)
            start_ns = perf_counter_ns()
            candidates = ivf_candidates(ivf, vector, n)
            approx = pq.search(vector, 100, candidates)
            before_check = perf_counter_ns()
            measure(f"ivfpq_{n}", approx[:10], len(candidates), start_ns)
            sizes[f"ivfpq_{n}"] = pq.index_bytes + ivf.index_bytes - exact_bytes
            start_ns += perf_counter_ns() - before_check
            shortlist = np.array([i for i, _ in approx], dtype=np.int64)
            with np.errstate(all="ignore"):
                scores = vectors[shortlist] @ vector
            refined = [(int(shortlist[i]), float(scores[i])) for i in np.lexsort((shortlist, -scores))[:10]]
            name = f"ivfpq_{n}_rescore"
            measure(name, refined, len(candidates), start_ns)
            sizes[name] = sizes[f"ivfpq_{n}"] + exact_bytes

        rows = {}
        for label, measurements in stats.items():
            rows[label] = dict(recall_at_10=mean(v[0] for v in measurements),
                               mean_scanned=mean(v[1] for v in measurements),
                               vector_index_bytes=int(sizes[label]), **latency([r[2] for r in measurements]),
                               coarse_comparisons=clusters if label.startswith("ivf") else 0,
                               exact_rescore_cap=100 if label.endswith("rescore") else 0)
    seconds.update(ivf=ivf_seconds, pq=pq_seconds)
    return dict(seed=SEED, questions=len(exact_lists), vector_count=count, width=width,
                scope=f"{section_model} single query vs all sections" if sections else "MiniLM single query vs all passages",
                trial_schema=["top10_vector_offsets", "vectors_scanned", "nanoseconds"], trials=trials,
                ivf_clusters=clusters, build_seconds=seconds, timings_exclude="encoding the query and disk preparation",
                index_bytes_exclude="lexical postings, model weights, process overhead and temporary buffers",
                int8_rmse=i8.rmse, geometry=pq.info, results=rows,
                frequency={name: dict(passage=hubness(runs, count), film=hubness(runs, len(index.ids), groups),
                                      known_movie_in_ten_passages=target_hits[name])
                           for name, runs in (("original", exact_lists), ("centered", centered_lists))})
