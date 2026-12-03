"""Multi-evidence movie search. No access to question IDs or relevance labels at inference."""
from dataclasses import dataclass
from math import log1p
from time import perf_counter_ns

import numpy as np

from .bm25 import BM25, _tokens

CHANNELS = ("bm25", "plot_bm25", "dense", "multi_dense")
FEATURE_SETS = {"ltr": (0, 1, 2, 3), "without_lexical": (2, 3), "without_neural": (0, 1),
                "without_plot": (0, 2, 3), "without_multi": (0, 1, 2)}
HYBRIDS = ("rrf", "four_rrf", "ltr", "cross")
DEPTH = 100
CE_DEPTH = 20


def lexical_scores(index, query):
    """Same formula and tie policy as BM25.search. Vectorize only the posting-list loop."""
    out = np.zeros(index.size, dtype=np.float64)
    if not index._total_length:
        return out
    lengths = np.frombuffer(index._lengths, dtype=np.uint32)
    scale = index.k1 * index.b * index.size / index._total_length
    base = index.k1 * (1 - index.b)
    for word in dict.fromkeys(_tokens(query)):
        entries = index._postings.get(word)
        if not entries:
            continue
        posting = np.frombuffer(entries, dtype=np.uint32).reshape(-1, 2)
        docs, tf = posting.T
        weight = (index.k1 + 1) * log1p((index.size - len(docs) + .5) / (len(docs) + .5))
        out[docs] += weight * tf / (tf + (base + scale * lengths[docs]))
    return out


def top(scores, n, *, positive=False):
    """Partial sort, break ties by corpus order including at the boundary."""
    n = min(n, len(scores))
    if n < 1:
        return np.empty(0, dtype=np.int64)
    pivot = np.partition(scores, len(scores) - n)[len(scores) - n]
    higher = np.flatnonzero(scores > pivot)
    indices = np.r_[higher, np.flatnonzero(scores == pivot)[:n - len(higher)]]
    if positive:
        indices = indices[scores[indices] > 0]
    return indices[np.lexsort((indices, -scores[indices]))]


def query_parts(query, width=36, cap=10):
    words = query.split()
    if not words:
        raise ValueError("Empty search text")
    if len(words) <= width:
        return [query]
    count = min(cap, (len(words) + width - 1) // width)
    # Cover both ends of overlong input. For ordinary questions all words survive.
    starts = np.linspace(0, len(words) - width, count).round().astype(int)
    return [" ".join(words[start:start + width]) for start in starts]


@dataclass
class Evidence:
    values: np.ndarray
    positions: np.ndarray
    times: dict
    parts: int


def feature_table(values, channels):
    """One feature per retrieval signal, scaled across the whole corpus for that query."""
    selected = values[:, channels].astype(np.float64, copy=True)
    selected -= selected.mean(axis=0)
    selected /= np.maximum(selected.max(axis=0), 1e-9)
    return selected


def candidate_orders(values):
    return [top(values[:, j], DEPTH, positive=(j < 2)) for j in range(values.shape[1])]


def candidates(orders, channels):
    return np.unique(np.concatenate([orders[j] for j in channels]))


def rrf(orders, channels, n=CE_DEPTH):
    votes = {}
    for j in channels:
        for i, doc in enumerate(orders[j], 1):
            votes[doc] = votes.get(doc, 0.) + 1. / (60 + i)
    return sorted(votes.items(), key=lambda pair: (-pair[1], pair[0]))[:n]


def training_pairs(values, target, channels, *, negatives=10):
    """No label injection. Learn only if the positive is already a retrieved candidate."""
    orders = candidate_orders(values)
    ids = candidates(orders, channels)
    if target not in ids:
        return None
    difficult = np.unique(np.concatenate([orders[j][:negatives] for j in channels]))
    difficult = difficult[difficult != target]
    if not len(difficult):
        return None
    features = feature_table(values, channels)
    return features[target] - features[difficult]


def fit_pairs(groups, *, penalty=.02, steps=400):
    """Full-batch logistic pair loss with equal total weight per question."""
    if not groups:
        raise ValueError("No training questions retrieve their annotated movie")
    diffs = np.vstack(groups)
    weight = np.concatenate([np.full(len(rows), 1 / (len(groups) * len(rows))) for rows in groups])
    coef = np.zeros(diffs.shape[1])
    for _ in range(steps):
        with np.errstate(all="ignore"):
            margin = np.clip(diffs @ coef, -40, 40)
            grad = penalty * coef - diffs.T @ (weight / (1 + np.exp(margin)))
        if not np.all(np.isfinite(grad)):
            raise ValueError("Non-finite training gradient")
        coef -= .5 * grad
    return dict(weights=coef.tolist(), train_questions=len(groups), pairs=len(diffs),
                penalty=penalty, iterations=steps)


def predict(values, orders, channels, model, n=CE_DEPTH):
    ids = candidates(orders, channels)
    if not len(ids):
        return []
    with np.errstate(all="ignore"):
        scores = feature_table(values, channels)[ids] @ np.asarray(model["weights"])
    if not np.isfinite(scores).all():
        raise ValueError("Non-finite model score")
    return [(int(ids[i]), float(scores[i])) for i in top(scores, n)]


class MovieIndex:
    """Group contiguous plot windows by movie. Keep only the best evidence in the UI."""

    def __init__(self, search, dense, stride):
        self.search, self.dense = search, dense
        groups = np.frombuffer(search.lexical._groups, dtype=np.uint32)
        self.starts = np.r_[0, np.flatnonzero(groups[1:] != groups[:-1]) + 1]
        self.ends = np.r_[self.starts[1:], len(groups)]
        if (len(groups) != dense.shape[0] or not np.array_equal(groups[self.starts], np.arange(len(self.starts)))
                or len(self.starts) != len(search.lexical._group_ids)):
            raise ValueError("Movie groups must be contiguous and in corpus order")
        self.ids = [target for scope, target in search.lexical._group_ids]
        if len(set(self.ids)) != len(self.ids):
            raise ValueError("Movie IDs must be unique")
        self.groups = {doc: i for i, doc in enumerate(self.ids)}
        self.vectors = np.memmap(dense.array_path, dtype=np.float32, mode="r", shape=dense.shape)
        self.plots = BM25()
        # De-overlap the windows before computing film-level lexical scores.
        parts = []
        for pos, text in enumerate(search.texts()):
            g = int(groups[pos])
            if pos + 1 < self.ends[g]:
                parts.append(" ".join(text.split()[:stride]))
            else:
                self.plots.add(" ".join([*parts, text]), self.ids[g])
                parts.clear()
        if self.plots.size != len(self.ids):
            raise ValueError("Incomplete plot reconstruction")

    def evidence(self, query):
        phases = {}
        start = perf_counter_ns()
        sparse = lexical_scores(self.search.lexical, query)
        bm25 = np.maximum.reduceat(sparse, self.starts)
        phases["bm25"] = perf_counter_ns() - start
        start = perf_counter_ns()
        plot = lexical_scores(self.plots, query)
        phases["plot_bm25"] = perf_counter_ns() - start
        start = perf_counter_ns()
        vector = self.dense.embed(query)
        with np.errstate(all="ignore"):
            similarity = self.vectors @ vector
        dense = np.maximum.reduceat(similarity, self.starts)
        phases["dense"] = perf_counter_ns() - start
        start = perf_counter_ns()
        parts = query_parts(query)
        if len(parts) == 1:
            multi = dense
        else:
            encoded = self.dense._encode(parts, query=True)
            with np.errstate(all="ignore"):
                sims = self.vectors @ encoded.T
            multi = np.maximum.reduceat(sims, self.starts, axis=0).mean(axis=1)
        phases["multi_extra"] = perf_counter_ns() - start
        values = np.column_stack((bm25, plot, dense, multi))
        if not np.isfinite(values).all():
            raise ValueError("Invalid similarity")
        return Evidence(values, (sparse, similarity), phases, len(parts))

    def resolve(self, ev, ranking, *, mode="both", limit=10):
        lexical, dense = ev.positions
        hits = []
        for g, score in ranking[:limit]:
            sl = slice(self.starts[g], self.ends[g])
            sparse, sim = lexical[sl], dense[sl]
            if mode == "lexical":
                local = sparse
            elif mode == "neural" or sparse.max() <= 0:
                local = sim
            else:
                local = .5 * sparse / sparse.max() + .5 * sim
            position = int(self.starts[g] + local.argmax())
            hits.append(self.search.hit(position, float(score)))
        return hits

    def rank(self, query, models, *, reranker=None, only=None, limit=10):
        from .search import rerank

        ev = self.evidence(query)
        orders = candidate_orders(ev.values)
        output = {}
        for j, channel in enumerate(CHANNELS):
            if only is None or only == channel:
                output[channel] = self.resolve(ev, [(g, ev.values[g, j]) for g in orders[j]],
                                               mode="lexical" if j < 2 else "neural", limit=limit)
        if only in (None, "rrf", "cross"):
            output["rrf"] = self.resolve(ev, rrf(orders, (0, 2)), limit=max(limit, CE_DEPTH))
            if reranker is not None and only in (None, "cross"):
                output["cross"] = rerank(query, output["rrf"], reranker)[:limit]
            output["rrf"] = output["rrf"][:limit]
        if only in (None, "four_rrf"):
            output["four_rrf"] = self.resolve(ev, rrf(orders, (0, 1, 2, 3)), limit=limit)
        for name, channels in FEATURE_SETS.items():
            if only is not None and only != name:
                continue
            mode = "lexical" if name == "without_neural" else "neural" if name == "without_lexical" else "both"
            output[name] = self.resolve(ev, predict(ev.values, orders, channels, models[name]), mode=mode, limit=limit)
        if only is not None and only not in output:
            raise ValueError(f"Unknown or unavailable ranking method {only}")
        return {key: val for key, val in output.items() if only is None or key == only}, ev
