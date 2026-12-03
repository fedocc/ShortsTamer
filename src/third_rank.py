"""V3. Shared document order, independent English and multilingual section encoders."""
from dataclasses import dataclass
from math import log1p
import numpy as np

from .bge import INSTRUCTION
from .movie_rank import DENSE, LEX, MovieEvidence, normalize, ordering, terms
from .scene_rank import lexical_scores, query_parts, top


WORDS = LEX + ("coverage",)
MULTI = DENSE + ("center_e5",)
ENGLISH = ("bge", "bge_parts", "bge_lead", "center_bge")
PRIORS = ("detail", "links")
ALL = WORDS + MULTI + ENGLISH + PRIORS
VARIANTS = {
    "joint": ALL,
    "compact": WORDS + ENGLISH + PRIORS,
    "content": WORDS + MULTI + ENGLISH,
    "no_dense": WORDS + PRIORS,
    "no_words": MULTI + ENGLISH + PRIORS,
    "no_bge": WORDS + MULTI + PRIORS,
    "no_center": tuple(k for k in ALL if k not in ("center_e5", "center_bge")),
    "no_links": tuple(k for k in ALL if k != "links"),
}
OPTIONS = ("movie_ltr", "joint", "compact", "content", "half_bge")
SINGLES = ("enriched", "coverage", "sections", "center_e5", *ENGLISH)
METHODS = tuple(dict.fromkeys((*SINGLES, *OPTIONS, *VARIANTS)))


def coverage(field, query):
    """Reward several distinct hits. Count each term once and cap the effect of rare names."""
    values = np.zeros(field.size, dtype=np.float64)
    for word in dict.fromkeys(terms(query, query=True).split()):
        postings = field._postings.get(word)
        if postings:
            ids = np.frombuffer(postings, dtype=np.uint32)[::2]
            values[ids] += min(5., log1p((field.size - len(ids) + .5)/(len(ids) + .5)))
    lengths = np.frombuffer(field._lengths, dtype=np.uint32)
    return normalize(values / (.8 + .2 * lengths / max(1, field._total_length/field.size)))


class Center:
    """Cosine after subtracting the document mean from both sides, up to a query-only factor.

    Only O(n) auxiliary memory. For each normalized input vector q, its dot product with
    the document centroid is the mean of the similarities. The common query norm drops
    out when normalizing across movies. This also applies to an average query vector.
    """
    def __init__(self, matrix):
        center = matrix.mean(axis=0, dtype=np.float64)
        self.projected = np.einsum("nd,d->n", matrix, center)
        self.squared = float(np.dot(center, center))
        self.length = np.sqrt(np.maximum(np.einsum("nd,nd->n", matrix, matrix, dtype=np.float64)
                                         - 2*self.projected + self.squared, 1e-12))

    def apply(self, similarities):
        if similarities.shape != self.length.shape or not np.isfinite(similarities).all():
            raise ValueError("Invalid similarity array")
        return (similarities - similarities.mean(dtype=np.float64) - self.projected + self.squared) / self.length


def pool(scores, starts):
    """One or more query columns, best non-intro section for each."""
    body = scores.copy()
    body[starts] = -np.inf
    return np.maximum.reduceat(body, starts, axis=0)


def pairs(values, correct, rng):
    """Same negative IDs for every ablation. Labels are absent from retrieval."""
    if not 0 <= correct < len(values["enriched"]):
        raise ValueError("Unknown training ID")
    hard = [top(values[k], 10, positive=True) for k in ALL if k not in PRIORS]
    n = len(values["enriched"])
    ids = np.unique(np.concatenate(hard + [rng.choice(n, min(n, 24), replace=False)]))
    others = ids[ids != correct]
    if not len(others):
        raise ValueError("No negatives")
    return np.column_stack([values[k][correct] - values[k][others] for k in ALL])


def rank(values, name, model, limit=10):
    if name == "movie_ltr":
        return ordering(values, name, model["v2"], limit)
    if name in SINGLES:
        scores = values[name]
    elif name == "half_bge":
        scores = (values["enriched"] + values["bge_parts"]) / 2
    elif name in VARIANTS:
        spec = model["models"][name]
        keys = VARIANTS[name]
        weights = np.array(spec["weights"], dtype=np.float64)
        if (list(keys) != spec["features"] or weights.shape != (len(keys),) or not np.isfinite(weights).all()
                or weights.min() < 0 or weights.sum() <= 0):
            raise ValueError("Bad V3 coefficient row")
        scores = sum(values[k] * w for k, w in zip(keys, weights/weights.sum(), strict=True))
    else:
        raise ValueError("Unknown V3 method")
    return [(int(i), float(scores[i])) for i in top(scores, limit, positive=True)]


def fusion_details(values, position, score, parts):
    """Only for displayed V3 candidates. Report the two actual signals, never a confidence."""
    def channel(x):
        value = x[position]
        # Use the same tie break as top(). The list here includes below-mean scores.
        ahead = np.count_nonzero(x > value) + np.count_nonzero(x[:position] == value)
        place = int(ahead) + 1 if np.any(x != value) else None
        return {"value": float(value), "place": place}

    return {"bm25": channel(values["enriched"]), "bge": channel(values["bge_parts"]),
            "value": float(score), "parts": int(parts), "movies": len(values["enriched"])}


@dataclass
class Evidence:
    values: dict
    e5: np.ndarray | None
    bge: np.ndarray
    parts: int


class SectionRanking:
    """The serving and experimental paths share the same token batches, aggregation and fusion."""

    def english_scores(self, query):
        parts = query_parts(query, width=86, cap=5)
        vectors = self.encoder.encode([INSTRUCTION + query])
        if len(parts) > 1:
            vectors = np.vstack((vectors, self.encoder.encode([INSTRUCTION + v for v in parts])))
        with np.errstate(all="ignore"):
            sims = self.vectors @ vectors.T
        best = pool(sims, self.starts)
        split = best[:, 1:].mean(axis=1) if len(parts) > 1 else best[:, 0]
        signal = sims.mean(axis=1)
        return len(parts), sims, best, split, signal

    def resolve(self, ev, name, model, limit):
        ordered = rank(ev.values, name, model, limit=limit)
        use_bge = name not in ("movie_ltr", "no_bge", "sections", "center_e5")
        similarities = ev.bge if use_bge else ev.e5
        hits = self.base.resolve(MovieEvidence(ev.values, similarities, ev.parts, {}), ordered,
                                 family="bge" if use_bge else "e5")
        if name == "half_bge" and limit <= 3:
            for hit, (i, score) in zip(hits, ordered, strict=True):
                hit["fusion"] = fusion_details(ev.values, i, score, ev.parts)
        return hits

    def serve(self, ev, model, limit=3):
        chosen = model["selected"]
        dense = "sections" if chosen == "movie_ltr" else "bge_parts"
        comparison = {"bm25": self.resolve(ev, "enriched", model, limit),
                      "dense": self.resolve(ev, dense, model, limit)}
        return self.resolve(ev, chosen, model, limit), comparison, ev.parts

    def live(self, query, model, limit=3):
        return self.serve(self.evidence(query), model, limit)

    def expanded(self, text, model, translator, limit=3):
        if model["selected"] == "movie_ltr":
            from .movie_translate import expanded_live
            return expanded_live(self.base, text, dict(selected="movie_ltr", models=model["v2"]),
                                 translator, limit=limit)
        translation = translator.translate(text) if translator else ""
        if not translation:
            return (*self.live(text, model, limit), "")
        # BGE and word signals only see English. E5 can use the original and the translation.
        raw, translated = self.evidence(text), self.evidence(translation)
        if model["selected"] != "half_bge":
            for k in MULTI:
                translated.values[k] = (translated.values[k] + raw.values[k]) * .5
        hits, comparisons, parts = self.serve(translated, model, limit)
        comparisons["original"] = self.resolve(raw, model["selected"], model, limit)
        return hits, comparisons, parts, translation


class ThirdIndex(SectionRanking):
    def __init__(self, base, encoder, english, links):
        if (english.shape != base.vectors.shape or len(links) != len(base.ids) or min(links) < 0
                or not np.isfinite(links).all()):
            raise ValueError("Wrong BGE shape or graph")
        self.base = base
        self.ids, self.groups = base.ids, base.groups
        self.encoder, self.vectors = encoder, english
        self.starts = base.starts
        self.centers = (Center(base.vectors), Center(english))
        self.counts = links
        self.prior = normalize(np.log1p(links))

    def evidence(self, query):
        previous = self.base.evidence(query)
        count, sims, best, split, signal = self.english_scores(query)
        debiased_e5 = self.centers[0].apply(previous.similarities)
        debiased_bge = self.centers[1].apply(signal)
        features = dict(previous.values, bge=normalize(best[:, 0]), bge_parts=normalize(split),
                        bge_lead=normalize(sims[self.starts, 0]),
                        center_e5=normalize(pool(debiased_e5, self.starts)),
                        center_bge=normalize(pool(debiased_bge, self.starts)), links=self.prior,
                        coverage=coverage(self.base.fields["enriched"], query))
        return Evidence(features, previous.similarities, signal, count)

class HalfBGE(SectionRanking):
    """Serve the frozen equal mixture without loading E5, link counts or unused lexical fields."""

    def __init__(self, catalog, encoder):
        if set(catalog.fields) != {"enriched"}:
            raise ValueError("The serving index needs exactly one enriched field")
        self.base, self.encoder = catalog, encoder
        self.ids, self.groups = catalog.ids, catalog.groups
        self.vectors, self.starts = catalog.vectors, catalog.starts

    def evidence(self, query):
        count, _, _, split, signal = self.english_scores(query)
        sparse = lexical_scores(self.base.fields["enriched"], terms(query, query=True))
        values = dict(enriched=normalize(sparse), bge_parts=normalize(split))
        return Evidence(values, None, signal, count)

    def serve(self, ev, model, limit=3):
        if model["selected"] != "half_bge":
            raise ValueError("This index only supports the frozen BM25 / BGE mixture")
        return super().serve(ev, model, limit)
