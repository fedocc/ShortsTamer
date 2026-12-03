"""Film-level ranking over words and E5 sections. Inference has no access to topic IDs or labels."""
from dataclasses import dataclass
from functools import lru_cache
import re
from time import perf_counter_ns
import unicodedata

import numpy as np

from .bm25 import BM25
from .scene_rank import lexical_scores, query_parts, rrf, top

STOP = frozenset("""
a about after again all also am an and any are as at be because been before being but by can could did
do does doing don down during each few for from further get had has have having he her here hers herself
him himself his how i if in into is it its itself just ll m me might more most my myself no nor not now
of off on once only or other our ours out over own re really s same seen she should so some such t than that
the their theirs them themselves then there these they this those through to too under until up ve very
was we were what when where which while who whom why will with would you your yours yourself
""".split())
META = frozenset("""
anybody anyone believe bit fairly film films forget forgot forgotten help idea know like looking maybe movie
movies name please pretty remember remembered saw scene scenes seem seems something sure thank thanks think
thought title trying vaguely want watched watching ago
""".split())
WORDS = re.compile(r"[^\W_]+")
LEX = ("archive", "plot", "metadata", "enriched")
DENSE = ("e5", "sections", "lead")
CONTROL = ("cmu_e5", "cmu_sections")
FEATURES = LEX + DENSE + ("detail",)
VARIANTS = {
    "movie_ltr": FEATURES,
    "no_prior": LEX + DENSE,
    "no_neural": LEX + ("detail",),
    "no_lexical": DENSE + ("detail",),
    "no_metadata": ("archive",) + CONTROL,
    "no_split": tuple(k for k in FEATURES if k != "sections"),
    "no_lead_cast": ("archive", "plot", "e5", "sections"),
}
CANDIDATES = ("movie_ltr", "no_prior", "balanced", "rank_fusion")
SINGLE = ("archive", "enriched", "e5", "sections", "cmu_e5")
BASE = ("enriched", "sections")


@lru_cache(maxsize=131072)
def stem(word):
    """Short English suffix normalizer applied symmetrically to documents and queries."""
    if len(word) < 4 or not word.isascii() or not word.isalpha():
        return word
    if len(word) > 4 and word.endswith("ies"):
        word = word[:-3] + "y"
    elif word.endswith(("sses", "shes", "ches", "xes")):
        word = word[:-2]
    elif word.endswith("s") and not word.endswith(("ss", "is", "us")):
        word = word[:-1]
    if len(word) > 5 and word.endswith("ing"):
        word = word[:-3]
    elif len(word) > 4 and word.endswith("ed"):
        word = word[:-2]
    if len(word) >= 4 and word[-1] == word[-2] and word[-1] in "bdgmnprst":
        word = word[:-1]
    if len(word) >= 4 and word.endswith("e"):
        word = word[:-1]
    return word


def terms(text, *, query=False):
    words = WORDS.findall(unicodedata.normalize("NFKC", text).casefold())
    return " ".join(stem(w) for w in words if w not in STOP and (not query or w not in META))


def normalize(values):
    """Scale each channel relative to the average and best film for this query."""
    x = np.asarray(values, dtype=np.float64)
    if x.ndim != 1 or not np.isfinite(x).all():
        raise ValueError("Invalid movie scores")
    diff = x - x.mean()
    return diff / max(diff.max(), 1e-8)


def evidence_scores(vectors, starts, encoded):
    """Take a maximum over plot sections per question part, then average the maxima."""
    with np.errstate(all="ignore"):
        sims = vectors @ encoded.T
    if not np.isfinite(sims).all():
        raise ValueError("Non-finite similarity")
    # Row zero of every film is a summary or a duplicate of its first section.
    body = sims.copy()
    body[starts] = -np.inf
    best = np.maximum.reduceat(body, starts, axis=0)
    multi = best[:, 1:].mean(axis=1) if best.shape[1] > 1 else best[:, 0]
    return best[:, 0], multi, sims[starts, 0], sims.mean(axis=1)


@dataclass
class MovieEvidence:
    values: dict
    similarities: np.ndarray
    parts: int
    times: dict


def differences(features, target, channels, *, rng, hard=10, random=24):
    """Train on one positive vs hard and uniform negatives. All films are scored, including in training."""
    matrix = np.column_stack([features[k] for k in channels])
    if not 0 <= target < len(matrix):
        raise ValueError("Invalid training label")
    ids = [top(features[k], hard, positive=True) for k in channels if k != "detail"]
    ids.append(rng.choice(len(matrix), min(random, len(matrix)), replace=False))
    positions = np.unique(np.concatenate(ids))
    positions = positions[positions != target]
    if not len(positions):
        raise ValueError("At least two movies needed")
    return matrix[target] - matrix[positions]


def fit_monotone(groups, *, penalty=.003, iterations=600):
    """Projected gradient descent. A stronger match in one field cannot lower the final score."""
    if not groups:
        raise ValueError("No training pairs")
    x = np.vstack(groups)
    prob = np.concatenate([np.full(len(row), 1 / (len(row) * len(groups))) for row in groups])
    coef = np.zeros(x.shape[1])
    for _ in range(iterations):
        with np.errstate(all="ignore"):
            grad = penalty * coef - x.T @ (prob / (1 + np.exp(np.clip(x @ coef, -40, 40))))
        if not np.isfinite(grad).all():
            raise ValueError("Invalid gradient")
        coef = np.maximum(coef - grad, 0.)
    if coef.sum() <= 0:
        raise ValueError("Training found no usable signal")
    return dict(weights=coef.tolist(), pairs=len(x), questions=len(groups), penalty=penalty,
                iterations=iterations, hard_per_channel=10, random_per_topic=24)


def ordering(values, method, models, limit=10):
    if method in SINGLE:
        keys, weights = (method,), [1.]
    elif method == "rank_fusion":
        orders = [top(values[k], 100, positive=True) for k in BASE]
        return rrf(orders, (0, 1), limit)
    elif method == "balanced":
        keys, weights = BASE, [.5, .5]
    elif method in VARIANTS:
        keys, weights = VARIANTS[method], models[method]["weights"]
        if list(keys) != models[method]["features"]:
            raise ValueError("Different training and inference fields")
    else:
        raise ValueError("Unknown movie method")
    if len(keys) != len(weights) or min(weights) < 0 or not np.isfinite(weights).all() or sum(weights) <= 0:
        raise ValueError("Invalid model")
    scores = sum(values[name] * (w / sum(weights)) for name, w in zip(keys, weights, strict=True))
    return [(int(i), float(scores[i])) for i in top(scores, limit, positive=True)]


class SectionCatalog:
    """Shared article order, word fields and excerpt lookup. No neural model is required here."""

    def __init__(self, rows, vectors, counts, metadata, *, cached=None, enriched_only=False):
        self.rows, self.vectors = rows, vectors
        names = ("enriched",) if enriched_only else LEX
        self.ids = [row["target_id"] for row in rows]
        self.groups = {doc: i for i, doc in enumerate(self.ids)}
        if not self.ids or len(self.groups) != len(self.ids):
            raise ValueError("Expected distinct movie IDs")
        self.starts = self._offsets(counts, vectors)
        if cached is not None:
            self.fields, self.detail = cached
            if (set(self.fields) != set(names) or len(self.detail) != len(rows)
                    or any(index.size != len(rows) for index in self.fields.values())):
                raise ValueError("Mismatched lexical cache")
            return
        self.fields = {key: BM25(b=.45) for key in names}
        sizes = []
        for row in rows:
            key = row["target_id"]
            plot = row.get("article_plot") or row["original"]
            archive = terms(row["original"])
            body = terms(plot) if plot != row["original"] else archive
            info = terms(" ".join((row["title"], row.get("lead", ""), row.get("cast", ""),
                                    metadata.get(key, ""))))
            parts = (archive, body, info, " ".join(dict.fromkeys((archive, body, info))))
            for name, value in zip(LEX, parts, strict=True):
                if name in self.fields:
                    self.fields[name].add(value, key)
            sizes.append(len(plot.split()) + len(info.split()))
        # Explicit popularity proxy. Removed in no_prior and no_metadata.
        self.detail = normalize(np.log1p(sizes))

    def _offsets(self, counts, array):
        if len(counts) != len(self.ids) or min(counts) < 2 or sum(counts) != len(array):
            raise ValueError("Bad section boundaries")
        return np.cumsum([0, *counts[:-1]], dtype=np.int64)

    def resolve(self, evidence, order, *, family="e5"):
        from scripts.movie_vectors import passages

        hits = []
        for i, score in order:
            row = self.rows[i]
            end = self.starts[i + 1] if i + 1 < len(self.starts) else len(self.vectors)
            s = evidence.similarities[self.starts[i]:end]
            j = int(np.argmax(s))
            article = bool(row.get("article_plot" if j else "lead"))
            key = row["target_id"]
            hit = dict(target_id=key, title=row["title"], target_scope="movie", record_type="plot_chunk",
                       document_id=f"{key}/{family}/{j}", score=float(score), language="en",
                       text=list(passages(row))[j], source_url="https://en.wikipedia.org/?curid="+key[5:],
                       origin="TREC 2023" if article else "CMU 2012")
            if row["year"] and 1880 <= row["year"] <= 2013:
                hit["year"] = row["year"]
            hits.append(hit)
        return hits


class ArticleIndex(SectionCatalog):
    def __init__(self, rows, model, vectors, counts, metadata, *, control=None, control_counts=None,
                 cached=None):
        super().__init__(rows, vectors, counts, metadata, cached=cached)
        self.model, self.control = model, control
        if control is not None:
            self.control_starts = self._offsets(control_counts, control)

    def evidence(self, query, *, control=False):
        start = perf_counter_ns()
        parts = query_parts(query, width=86, cap=5)
        tokenized = terms(query, query=True)
        values = {k: normalize(lexical_scores(index, tokenized)) for k, index in self.fields.items()}
        values["detail"] = self.detail
        times = {"lexical": perf_counter_ns() - start}
        start = perf_counter_ns()
        # Separate calls: the single-query INT8 reference must not depend on other parts in its batch.
        encoded = self.model.encode(["query: " + query])
        if len(parts) > 1:
            encoded = np.vstack((encoded, self.model.encode(["query: " + part for part in parts])))
        times["encode"] = perf_counter_ns() - start
        start = perf_counter_ns()
        single, multi, lead, sims = evidence_scores(self.vectors, self.starts, encoded)
        values.update(e5=normalize(single), sections=normalize(multi), lead=normalize(lead))
        times["sections"] = perf_counter_ns() - start
        if control:
            if self.control is None:
                raise ValueError("The CMU-only comparison needs a second index")
            old, split, _, _ = evidence_scores(self.control, self.control_starts, encoded)
            values.update(cmu_e5=normalize(old), cmu_sections=normalize(split))
        return MovieEvidence(values, sims, len(parts), times)

    def live(self, query, model, limit=3):
        ev = self.evidence(query)
        def run(method):
            return self.resolve(ev, ordering(ev.values, method, model["models"], limit))
        return run(model["selected"]), {"bm25": run("enriched"), "dense": run("sections")}, ev.parts
