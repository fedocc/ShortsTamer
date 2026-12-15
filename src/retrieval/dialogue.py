"""Local dialogue retrieval. Window positions and times always come from the release."""

from collections import Counter
import json
from math import log1p
from pathlib import Path
import sqlite3
import zlib

import numpy as np

from ..bm25 import _tokens
from ..scene_rank import top

DEFAULT = Path("artifacts/dialogue/search.sqlite3")


def align(query, words, weights):
    """Measure contiguous support, ignoring repeated votes from overlapping subtitle windows."""
    bigrams = set(zip(words, words[1:]))
    pairs = len(set(zip(query, query[1:])).intersection(bigrams))
    common = set(query).intersection(words, weights)
    mass = sum(weights[t] for t in sorted(common))
    run = 0
    # Longest common contiguous phrase. Cap at 8 so one long repeated intro cannot dominate.
    for n in range(min(8, len(query), len(words)), 1, -1):
        phrases = {words[j:j+n] for j in range(len(words)-n+1)}
        if any(query[j:j+n] in phrases for j in range(len(query)-n+1)):
            run = n
            break
    return len(common), mass, pairs, run


def ordered_support(query, words):
    """Fraction of an exchange aligned in order, allowing dropped or inserted words."""
    # A subtitle window cannot explain an arbitrarily long recording. An aligned
    # exchange of 24 words is long enough even when the rolling buffer grows.
    previous = [0] * (len(words) + 1)
    for token in query:
        current = [0]
        for j, word in enumerate(words):
            current.append(previous[j]+1 if token == word else max(current[-1], previous[j+1]))
        previous = current
    return min(1., previous[-1] / max(1, min(len(query), 24)))


def contradictory(query, leaders):
    """Two long disjoint matches support a montage, not one confirmed title."""
    if len(query) < 8 or not leaders:
        return False

    def covered(hit):
        tokens = tuple(_tokens(hit["text"]))
        grams = {tokens[i:i+4] for i in range(len(tokens)-3)}
        return {position for i in range(len(query)-3) if query[i:i+4] in grams
                for position in range(i, i+4)}

    matched = covered(leaders[0])
    if not matched:
        return False
    return any(len(covered(hit)-matched) >= 4 for hit in leaders[1:]
               if hit["dialogue"]["phrase"] >= 4)


class DialogueIndex:
    """Read the project's stored BM25 postings on demand instead of expanding a 1.5 GB index."""

    def __init__(self, path=DEFAULT):
        self.db = sqlite3.connect(Path(path).resolve().as_uri() + "?mode=ro", uri=True, check_same_thread=False)
        try:
            self.db.execute("PRAGMA query_only=ON")
            manifest = json.loads(self.db.execute("SELECT value FROM index_manifest").fetchone()[0])
            self.release = manifest["corpus_release_id"]
            self.digest = manifest.get("corpus_manifest_sha256")
            if manifest["schema_version"] != 2 or manifest["layer"] != "all":
                raise ValueError("Expected the complete local subtitle index (schema 2)")
            state = json.loads(self.db.execute("SELECT state FROM search_state").fetchone()[0])
            self.counts = state["counts"]
            if (state["release_id"] != self.release or state["encoding"] != "zlib-utf8"
                    or not self.counts.get("subtitle_fragment")):
                raise ValueError("A local subtitle release is required")
            raw, lengths, groups = self.db.execute("SELECT metadata, lengths, groups FROM bm25_state").fetchone()
            info = json.loads(raw)
            self.dtype = {"little": "<u4", "big": ">u4"}[info["byteorder"]]
            self.groups = np.frombuffer(groups, self.dtype)
            sizes = np.frombuffer(lengths, self.dtype)
            self.n = len(sizes)
            targets = info["targets"]
            if (info["itemsize"] != 4 or len(self.groups) != self.n or self.n != sum(self.counts.values())
                    or self.n == 0 or self.groups.max() >= len(targets)
                    or sizes.sum() != info["total_length"] or not info["total_length"]):
                raise ValueError("Inconsistent local index dimensions")
            self.targets = tuple((scope, key) for scope, key in targets)
            self.k1 = info["k1"]
            self.norm = (self.k1 * (1 - info["b"] + info["b"] * sizes / sizes.mean())).astype(np.float32)
        except Exception:
            self.close()
            raise

    def close(self):
        self.db.close()

    def _row(self, i):
        text, metadata = self.db.execute("SELECT text, evidence FROM documents WHERE position=?", (i,)).fetchone()
        hit = json.loads(zlib.decompress(metadata))
        hit.pop("source_path", None)
        hit["text"] = zlib.decompress(text).decode("utf-8")
        if (hit["target_scope"], hit["target_id"]) != self.targets[self.groups[i]]:
            raise ValueError("Local subtitle evidence does not belong to this target")
        return hit

    def _terms(self, query):
        # Fetch document frequencies first. Do not materialize long postings for filler words.
        result = []
        for word in dict.fromkeys(query):
            row = self.db.execute("SELECT length(posting) FROM bm25_postings WHERE token=?", (word,)).fetchone()
            if row:
                df = row[0] // 8
                if df and df <= max(4, self.n * .15):
                    result.append((word, log1p((self.n - df + .5) / (df + .5))))
        return dict(sorted(result, key=lambda pair: -pair[1])[:32])

    def search(self, text, limit=10):
        query = tuple(_tokens(text))[-120:]
        weights = self._terms(query)
        if len(weights) < 2:
            return []
        scores = np.zeros(self.n, np.float32)
        works = np.zeros(len(self.targets), np.float32)
        for word, weight in weights.items():
            raw = self.db.execute("SELECT posting FROM bm25_postings WHERE token=?", (word,)).fetchone()[0]
            ids, tf = np.frombuffer(raw, self.dtype).reshape(-1, 2).T
            scores[ids] += min(weight, 8.) * (self.k1 + 1.) * tf / (tf + self.norm[ids])
            # The same word in 20 overlapping windows contributes once for its work.
            present = np.zeros(len(works), dtype=bool)
            present[self.groups[ids]] = True
            df = int(present.sum())
            works[present] += log1p((len(works) - df + .5) / (df + .5))
        # Also retrieve from a union of windows, while preserving strong local matches.
        active = np.flatnonzero(scores)
        pooled = scores[active] + .75 * works[self.groups[active]]
        shortlist = dict.fromkeys([*top(scores, 240, positive=True), *active[top(pooled, 120)]])
        # Two windows of one movie can straddle the quote. Neither is an independent runner-up.
        counts, best = Counter(), {}
        for pos in shortlist:
            group = int(self.groups[pos])
            counts[group] += 1
            if counts[group] > 3:
                continue
            row = self._row(int(pos))
            tokens = tuple(_tokens(row["text"]))
            n, mass, pairs, run = align(query, tokens, weights)
            if n < 2:
                continue
            value = float(scores[pos]) + .45 * mass + 2.0 * min(pairs, n) + 2.5 * max(0, run-2)
            value += .75 * float(works[group])
            if group not in best or value > best[group]["score"]:
                row["score"] = value
                row["dialogue"] = dict(terms=n, pairs=pairs, phrase=run, idf=round(mass, 2))
                best[group] = row
        hits = sorted(best.values(), key=lambda row: -row["score"])
        conflict = contradictory(query, hits)
        for i, hit in enumerate(hits[:limit]):
            clue = hit["dialogue"]
            runner = hits[1]["score"] if len(hits) > 1 else 0
            margin = 1 - runner / hit["score"] if i == 0 else 0.
            # A matching catchphrase surrounded by unrelated dialogue is insufficient.
            supported = clue["terms"] / len(weights)
            # A local substring alone should not verify a cut between two films.
            ordered = ordered_support(query, tuple(_tokens(hit["text"]))) if i == 0 else 0.
            sustained = ordered >= .65 or (len(query) > 16 and clue["terms"] >= 6 and clue["pairs"] >= 5)
            strong = clue["phrase"] >= 6 and clue["idf"] >= 25 and margin >= .4
            quote = (not conflict and (supported > .5 or strong) and sustained
                     and hit["record_type"] == "subtitle_fragment" and margin >= .17
                     and clue["idf"] >= 14 and clue["terms"] >= 3
                     and (clue["phrase"] >= 5 or (clue["terms"] >= 5 and clue["pairs"] >= 3)))
            clue.update(verified=quote, margin=round(margin, 4), conflict=conflict,
                        share=round(supported, 4), ordered=round(ordered, 4))
        return hits[:limit]
