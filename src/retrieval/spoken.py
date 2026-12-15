"""Alternate word endings for spoken Russian and a separate ranker for dialogue passages."""
from collections import Counter
import json
from math import log1p

import numpy as np

from ..bm25 import _tokens
from ..scene_rank import top
from .dialogue import align
from .lambdamart import NumericTrees, SAVED

LIMIT = 48
FEATURES = ("score", "relative", "phrase", "nearby", "prefix_offset", "ordered", "mass", "fraction",
            "aligned", "compactness")


def prefix(word):
    # A cheap, deterministic approximation. A shared prefix is never proof of a quote.
    return word[:-min(3, len(word)-4)] if len(word) >= 5 else word


def families(index, query, weights):
    """Bound the number of alternate spellings and the posting budget for common prefixes."""
    groups = {}
    for word in query:
        original = groups.setdefault(prefix(word), set())
        if word in weights:
            original.add(word)
    selected, expanded = [], False
    for start, original in groups.items():
        words = set(original)
        if len(start) >= 4:
            rows = index.db.execute("SELECT token, length(posting) FROM bm25_postings "
                                    "WHERE token >= ? AND token < ? ORDER BY token LIMIT 160",
                                    (start, start+"\uffff"))
            related = [(n, word) for word, n in rows if word not in original and prefix(word) == start]
            # Each posting is a pair of 32-bit integers. Skip families covering more than 5% of windows.
            if related and sum(n for n, _ in related) // 8 <= index.n * .05:
                words.update(word for _, word in sorted(related, reverse=True)[:22])
                expanded = True
        if words:
            selected.append((original, sorted(words)))
    return selected if expanded else []


def expanded_windows(index, variants):
    """Score each family with a shared IDF. Keep the exact BM25 score as a separate feature."""
    soft = np.zeros(index.n, np.float32)
    exact = np.zeros_like(soft)
    works = np.zeros(len(index.targets), np.float32)
    for original, words in variants:
        postings = []
        for word in words:
            raw, = index.db.execute("SELECT posting FROM bm25_postings WHERE token=?", (word,)).fetchone()
            positions, tf = np.frombuffer(raw, index.dtype).reshape(-1, 2).T
            postings.append((word, positions, tf))
        count = sum(len(ids) for _, ids, _ in postings)
        weight = log1p(index.n/max(1, count))
        present = np.zeros(len(works), bool)
        for word, ids, tf in postings:
            z = (index.k1+1.)*tf/(tf+index.norm[ids])
            soft[ids] += weight*z*(1. if word in original else .75)
            if word in original:
                idf = log1p((index.n-len(ids)+.5)/(len(ids)+.5))
                exact[ids] += min(idf, 8.)*z
            present[index.groups[ids]] = True
        works[present] += log1p(len(works)/max(1, present.sum()))
    active = np.flatnonzero(soft)
    if len(active):
        for pos in active[top(soft[active]+.4*works[index.groups[active]], 240)]:
            if exact[pos]:
                group = int(index.groups[pos])
                yield int(pos), group, float(exact[pos]) + .75 * float(works[group])


def broaden(index, query, weights, hits):
    """Recall additional works without removing a single exact candidate."""
    if not weights or len(query) < 3:
        return hits
    variants = families(index, query, weights)
    if not variants:
        return hits
    bases = set(map(prefix, query))
    seen = {h["target_id"] for h in hits}
    counts, additions = Counter(), []
    for pos, group, value in expanded_windows(index, variants):
        if index.targets[group][1] in seen or counts[group] >= 2:
            continue
        counts[group] += 1
        row = index._row(pos)
        words = tuple(_tokens(row["text"]))
        terms, mass, pairs, run = align(query, words, weights)
        if not terms or len(bases.intersection(map(prefix, words))) < 2:
            continue
        row["score"] = value + .45*mass + 2*min(pairs, terms) + 2.5*max(0, run-2)
        row["dialogue"] = dict(terms=terms, idf=round(mass, 2), pairs=pairs, phrase=run, verified=False,
                               margin=0., conflict=False, expanded=True)
        additions.append(row)
        seen.add(row["target_id"])
        if len(additions) == LIMIT:
            break
    return hits + additions


def alignment(query, words, weights):
    """Maximum IDF of matching words in order, and the length and density of their span."""
    empty = (0., 0, 0)
    previous = [empty]*(len(words)+1)
    best = empty
    for term in query:
        current = [empty]
        for j, word in enumerate(words):
            value = max(previous[j+1], current[-1])
            if term == word:
                mass, count, first = previous[j]
                match = (mass+weights.get(term, 1.), count+1, first if count else j)
                value = max(value, match)
                best = max(best, (match[0], match[1], match[2]-j))
            current.append(value)
        previous = current
    mass, count, offset = best
    return mass, count, count/max(1, 1-offset)


def features(query, weights, hits):
    bases = tuple(map(prefix, query))
    importance = {prefix(t): v for t, v in weights.items()}
    total = max(1., sum(weights.values()))
    matrix = []
    for hit in hits:
        words = tuple(_tokens(hit["text"]))
        partial = tuple(map(prefix, words))
        exact, fuzzy = Counter(), Counter()
        for i, t in enumerate(bases):
            for j, w in enumerate(partial):
                if t == w:
                    fuzzy[j-i] += 1
                    if query[i] == words[j]:
                        exact[j-i] += weights.get(query[i], 1.)
        # Similar offsets indicate a phrase, even with one or two missing words.
        nearby = max((v+.7*(exact[k-1]+exact[k+1])+.35*(exact[k-2]+exact[k+2])
                      for k, v in exact.items()), default=0.)
        shifted = max((v+.65*(fuzzy[k-1]+fuzzy[k+1]) for k, v in fuzzy.items()), default=0.)
        mass, matched, density = alignment(bases, partial, importance)
        score = hit["score"]
        matrix.append([score, score/hits[0]["score"], hit["dialogue"]["phrase"], nearby, shifted,
                       matched/len(query), mass, mass/total, matched, density])
    return np.asarray(matrix, np.float64).reshape(-1, len(FEATURES))


def candidates(index, text, *, expand=True):
    query = tuple(_tokens(text))[-32:]
    hits = index.search(" ".join(query), LIMIT)
    if hits and hits[0]["dialogue"]["verified"]:
        return hits, None
    weights = index._terms(query)
    if expand:
        hits = broaden(index, query, weights, hits)
    return hits, features(query, weights, hits) if hits else None


# Thresholds for a tentative episode label only. Frozen on the development tracks.
EPISODE_SCORE, EPISODE_MARGIN = 2., .5


def episode_evidence(hits, word_count):
    """Compare raw dialogue tree scores within one request, never across catalogs."""
    if len(hits) < 2 or word_count < 10:
        return None
    lead, runner = hits[:2]
    clue = lead["dialogue"]
    if (lead.get("target_scope") != "episode" or lead.get("record_type") != "subtitle_fragment"
            or not lead.get("series_imdb_id") or not lead.get("episode") or not lead.get("season")
            or not clue.get("reranked") or not runner["dialogue"].get("reranked")
            or clue.get("source_ambiguous") or clue["conflict"] or clue["terms"] < 3):
        return None
    return lead["score"], lead["score"] - runner["score"]


def suggest_episode(hits, word_count):
    evidence = episode_evidence(hits, word_count)
    if evidence and evidence[0] >= EPISODE_SCORE and evidence[1] >= EPISODE_MARGIN:
        hits[0]["dialogue"]["possible_episode"] = True


class SpokenRanker(NumericTrees):
    def __init__(self, spec, digest):
        super().__init__(spec, digest, FEATURES)

    @classmethod
    def load(cls, index, folder=SAVED):
        spec = json.loads((folder / "spoken.json").read_bytes())
        return cls(spec, index.digest) if spec["catalog_sha256"] == index.digest else None

    def search(self, index, text, limit=10):
        hits, matrix = candidates(index, text)
        if matrix is None:
            if hits and len(tuple(_tokens(text))) < 7:
                # A short catchphrase can appear verbatim in several movies.
                hits[0]["dialogue"]["verified"] = False
            return hits[:limit]
        scores = self.predict(matrix)
        conflict = hits[0]["dialogue"]["conflict"]
        ranked = []
        for i in np.argsort(-scores, kind="stable")[:limit]:
            hit = hits[i]
            hit["dialogue"].update(reranked=True, conflict=conflict)
            hit["score"] = float(scores[i])
            ranked.append(hit)
        return ranked
