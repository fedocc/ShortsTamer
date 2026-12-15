"""First-stage retrieval and evidence for the candidate reranker. Never reads labels."""
from collections import Counter
from dataclasses import dataclass
from math import fsum, log1p
import re

import numpy as np

from ..bge import INSTRUCTION
from ..movie_rank import normalize, terms
from ..scene_rank import query_parts, top
from ..third_rank import Center, pool

DEPTH = 256
# Mix each specialist with a second signal before aggregating ranks. Lexical
# and neural top tens also have guaranteed slots even if they disagree.
ROUTES = {"hybrid": 1., "strict_hybrid": 1., "story": .65, "opening": .65, "broad": .65}
CHANNELS = (*ROUTES, "bm25", "dense")
FEATURES = ("hybrid", "bm25", "dense", "broad", "focus", "intro", "whole", "centered",
            "rare", "coverage", "idf_share", "rrf", "support", "bm25_rank", "dense_rank",
            "strict", "strict_hybrid", "story", "opening", "length", "core", "movie",
            "plot_overlap", "local_overlap", "pairs", "title", "date")
FILLER = re.compile(
    r"\b(?:i (?:can(?:no|'?)t |don't |do not |only )?(?:think|recall|remember|believe|know)|"
    r"i(?:'m| am) (?:looking for|trying to (?:remember|find))|"
    r"(?:this|the|that|a) (?:movie|film)|i (?:saw|watched) (?:it|this)|"
    r"does (?:anyone|somebody) know|thanks? (?:in advance|for your help)|"
    r"(?:please |could you )?help me(?: find)?|it (?:might|may|could) (?:have been|be))\b", re.I)


def focus_query(text):
    """Keep story details even in a sentence prefixed by 'I think'."""
    clean = FILLER.sub(" ", text.replace("’", "'"))
    parts = [s.strip(" ,.-") for s in re.split(r"(?<=[.!?])\s+|\n+", clean)]
    facts = [part for part in parts if len(terms(part, query=True).split()) >= 3]
    return " ".join(" ".join(facts).split()) or text


def sparse(catalog, tokens):
    field = catalog.field
    lengths = catalog.lengths
    n = len(lengths)
    scale = field.k1 * field.b * n / max(1, int(lengths.sum()))
    base = field.k1 * (1-field.b)
    bm25, strict, rare, coverage = np.zeros((4, n), dtype=np.float64)
    # Stronger length normalization reduces the advantage of huge cast/plot articles.
    ratio = lengths / max(1., lengths.mean())
    weights = {}
    for token, count in Counter(tokens).items():
        ids, tf = catalog.postings(token)
        if not len(ids):
            continue
        idf = log1p((n-len(ids)+.5)/(len(ids)+.5))
        weights[token] = min(idf, 6.)
        bm25[ids] += (field.k1+1) * idf * tf / (tf + (base + scale * lengths[ids]))
        strict[ids] += 2.6 * idf * tf / (tf + 1.6 * (.1 + .9 * ratio[ids]))
        # Multiple mentions of a detail are valuable. Repeated filler has very low IDF.
        rare[ids] += min(idf, 5.) * (1 + .25 * min(2, count-1)) * (1 + .15 * np.log1p(tf))
        coverage[ids] += weights[token]
    share = coverage / max(1., sum(weights.values()))
    return dict(bm25=normalize(bm25), strict=normalize(strict), rare=normalize(rare),
                coverage=normalize(coverage / (.8 + .2 * ratio)), idf_share=share), weights


def encode(core, text):
    """Preserve the V3 quantization batches so its comparison remains exact."""
    parts = query_parts(text, width=86, cap=5)
    encode_text = core.encoder.encode
    vectors = encode_text([INSTRUCTION + text])
    if len(parts) > 1:
        vectors = np.vstack((vectors, encode_text([INSTRUCTION + p for p in parts])))
    count = len(vectors)
    focused = focus_query(text)
    if focused != text or len(focused.split()) > 26:
        snippets = query_parts(focused, width=26, cap=6)
        vectors = np.vstack((vectors, encode_text([INSTRUCTION + p for p in snippets])))
    return vectors, count, len(parts)


def dense(catalog, center, text):
    core = catalog.core
    vectors, count, parts = encode(core, text)
    with np.errstate(all="ignore"):
        sims = core.vectors @ vectors.T
        extra = catalog.extra.vectors @ vectors.T if catalog.extra else None
    if not np.isfinite(sims).all() or (extra is not None and not np.isfinite(extra).all()):
        raise ValueError("Invalid BGE similarity")
    best = pool(sims, core.starts)
    avg = sims[:, :count].mean(axis=1)
    centered = pool(center.apply(avg), core.starts)
    lead = sims[core.starts, 0]
    if extra is not None:
        best = np.vstack((best, extra))
        lead = np.concatenate((lead, extra[:, 0]))
        # On the long tail there is one representation per article.
        centered = np.concatenate((normalize(centered), normalize(extra[:, :count].mean(axis=1))))
    split = best[:, 1:count].mean(axis=1) if parts > 1 else best[:, 0]
    focus = best[:, count:].mean(axis=1) if best.shape[1] > count else split
    return dict(whole=normalize(best[:, 0]), dense=normalize(split), intro=normalize(lead),
                focus=normalize(focus), centered=normalize(centered)), avg, parts


def propose(values, depth=DEPTH):
    """A fixed budget across channels. Preserve strong specialists after the consensus pass."""
    n = len(values["hybrid"])
    rrf, support, specialist = np.zeros((3, n), dtype=np.float64)
    orders = {}
    for name in CHANNELS:
        ids = top(values[name], depth, positive=True)
        orders[name] = ids
        if name in ROUTES:
            offset = np.arange(len(ids))
            rrf[ids] += ROUTES[name] / (60. + offset)
            specialist[ids] = np.maximum(specialist[ids], ROUTES[name] / (20. + offset))
        support[ids[:20]] += 1
        if name in ("bm25", "dense"):
            rank = np.zeros(n, dtype=np.float64)
            rank[ids] = 1 / np.log2(2. + np.arange(len(ids)))
            values[name+"_rank"] = rank
    values["rrf"] = rrf / max(1e-8, float(rrf.max()))
    values["support"] = support / len(CHANNELS)
    initial = rrf + 2. * specialist
    # Preserve the whole V3 top ten plus candidates found by a single channel.
    keep = set(map(int, orders["hybrid"][:10]))
    for order in orders.values():
        keep.update(map(int, order[:min(10, depth // len(CHANNELS))]))
    union = np.unique(np.concatenate(list(orders.values())))
    sorted_ids = union[np.lexsort((union, -initial[union]))]
    if len(sorted_ids) > depth:
        spare = max(0, depth-len(keep))
        for i in sorted_ids:
            if not spare:
                break
            if int(i) not in keep:
                keep.add(int(i))
                spare -= 1
        sorted_ids = np.asarray([i for i in sorted_ids if i in keep][:depth], dtype=np.int64)
    return sorted_ids


def proximity(row, tokens, weights, dates):
    """Recheck locality only for candidates. No full-catalog pairwise inference."""
    plot = row.get("article_plot") or row.get("original") or row.get("lead", "")
    words = terms(plot).split()
    title = set(terms(row["title"]).split())
    total = max(1., sum(weights.values()))
    local = max((fsum(weights.get(w, 0.) for w in set(words[k:k+42])) for k in range(0, len(words), 24)),
                default=0.)
    found = set(words)
    pairs = set(zip(tokens, tokens[1:]))
    return (int(row.get("target_scope", "movie") == "movie"),
            sum(v for k, v in weights.items() if k in found)/total, local/total,
            len(pairs.intersection(zip(words, words[1:])))/max(1, len(pairs)),
            len(title.intersection(weights))/max(1, len(title)),
            int(bool(dates) and row.get("year") in dates))


@dataclass
class Proposal:
    ids: np.ndarray
    features: np.ndarray
    values: dict
    similarities: np.ndarray
    parts: int


class CandidateSearch:
    def __init__(self, catalog):
        self.catalog = catalog
        self.center = Center(catalog.core.vectors)

    def retrieve(self, text, *, depth=DEPTH):
        tokens = terms(text, query=True).split()
        values, weights = sparse(self.catalog, tokens)
        neural, similarities, parts = dense(self.catalog, self.center, text)
        values.update(neural)
        values["hybrid"] = .5 * (values["bm25"] + values["dense"])
        values["broad"] = (.28*values["coverage"] + .2*values["rare"] + .23*values["focus"]
                           + .17*values["centered"] + .12*values["intro"])
        values["strict_hybrid"] = .5 * (values["strict"] + values["dense"])
        values["story"] = .5 * (values["bm25"] + values["focus"])
        values["opening"] = .5 * (values["bm25"] + values["intro"])
        values["length"] = np.log1p(self.catalog.lengths.astype(np.float64))
        values["core"] = np.arange(len(self.catalog.ids)) < self.catalog.boundary
        ids = propose(values, depth)
        features = np.empty((len(ids), len(FEATURES)), dtype=np.float64)
        for j, key in enumerate(FEATURES[:-6]):
            features[:, j] = values[key][ids]
        dates = {int(w) for w in tokens if re.fullmatch(r"(?:18|19|20)\d{2}", w)}
        for j, i in enumerate(ids):
            features[j, -6:] = proximity(self.catalog.row(i), tokens, weights, dates)
        if not np.isfinite(features).all():
            raise ValueError("Invalid candidate features")
        return Proposal(ids, features, values, similarities, parts)
