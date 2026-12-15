"""Live V4 search. A retry is a new retrieval over the catalog, never a reorder of three cards."""
from dataclasses import dataclass
import json

from ..bm25 import _tokens
from ..movie_translate import needs_translation
from ..scene_rank import top
from .candidates import CandidateSearch, FEATURES
from .episodes import INTENT
from .lambdamart import SAVED, order
from .spoken import suggest_episode


@dataclass
class Result:
    hits: list
    diagnostics: dict
    comparison: dict
    translation: str = ""
    parts: int = 1


def context(text, dialogue, refine):
    """Separate the spoken scene from uploader boilerplate when more evidence arrives."""
    if not dialogue:
        return text[:2000], ""
    if not refine:
        return text, ""
    # Prefer the last exchange, with a second route for the earlier, broader context.
    words = dialogue.split()
    focus = " ".join(words[-24:]) if len(words) > 32 else dialogue
    if focus == text and len(words) >= 10:
        focus = " ".join(words[-max(7, len(words)*2//3):])
    return text, focus if focus != text else ""


def distinct(hits, limit):
    """One user-facing card per work or series, irrespective of how many windows matched."""
    used, names, output = set(), set(), []
    for hit in hits:
        key = hit.get("series_imdb_id") or hit["target_id"]
        # A local IMDb work and its Wikipedia article have different keys.
        # Keep remakes distinct, and never deduplicate an ambiguous year.
        name = (hit.get("title", "").casefold(), hit.get("year")) if hit.get("target_scope") == "movie" else None
        if key in used or (name and all(name) and name in names):
            continue
        used.add(key)
        if name:
            names.add(name)
        output.append(hit)
        if len(output) == limit:
            break
    return output


def include_local(result, evidence, *, spoken):
    """Match the channel to the input. A spoken line is rarely a plot synopsis."""
    lead = evidence[0]
    clue = lead["dialogue"]
    conflict = clue["conflict"]
    # Spoken text favors the subtitle window. For a manually typed synopsis
    # require a plot hit or a rare, well separated passage in the local corpus.
    phrase = clue["pairs"] > 0 and clue["idf"] >= 12
    local_plot = lead["record_type"] == "plot_chunk" and clue["terms"] >= 3 and clue["idf"] >= 20
    unique = clue["terms"] >= 4 and clue["idf"] >= 22 and clue["margin"] >= .15
    prefer = (spoken and (phrase or clue["terms"] >= 4)) or local_plot or unique
    # Do not let an uncertain local guess masquerade as an unambiguous English match.
    if prefer or (spoken and conflict):
        result.diagnostics.update(route="conflict" if conflict else "local_candidate", needs_more=True)
    if not (prefer or spoken or phrase or clue["terms"] >= 3):
        return
    local = distinct(evidence, 6)
    articles = result.hits
    a, b = (local, articles) if prefer else (articles, local)
    # Interleave, preserving the best three of both sources within ten slots.
    result.hits = distinct([item for pair in zip(a, b) for item in pair]+a+b, 10)


def assess(scores, features):
    if len(scores) < 2:
        return dict(needs_more=True, margin=0., spread=0., support=0)
    margin = float(scores[0] - scores[1])
    spread = float(scores[0] - scores[min(9, len(scores)-1)])
    support = float(features[0, FEATURES.index("idf_share")])
    # Scores are relative to the query. A small margin, a flat top ten or little
    # lexical support calls for more context. This is not a probability.
    weak = margin < .06 or spread < .12 or support < .22
    return dict(needs_more=weak, margin=round(margin, 5), spread=round(spread, 5), support=round(support, 4))


def overlapping_sources(digest, folder=SAVED):
    """IDs with substantial transcript overlap in this exact release, independent of queries."""
    if not digest:
        return frozenset()
    report = json.loads((folder / "dialogue-overlap.json").read_bytes())
    if report["catalog_sha256"] != digest:
        return frozenset()
    return frozenset(key for pair in report["pairs"] for key in pair["ids"])


class Cascade:
    review = frozenset()

    def __init__(self, catalog, model, translator, dialogue=None, episodes=None, spoken=None):
        self.catalog, self.model, self.translator = catalog, model, translator
        self.dialogue, self.episodes, self.spoken = dialogue, episodes, spoken
        self.searcher = CandidateSearch(catalog)
        if dialogue:
            self.review = overlapping_sources(dialogue.digest)

    def close(self):
        self.catalog.close()
        if self.dialogue:
            self.dialogue.close()

    def status(self):
        return dict(retrieval_version=4, catalog_count=len(self.catalog.ids),
                    dialogue_windows=self.dialogue.counts["subtitle_fragment"] if self.dialogue else 0,
                    episode_count=len(self.episodes.rows) if self.episodes else 0,
                    ambiguous_sources=len(self.review),
                    dialogue_ranker="LambdaMART" if self.spoken else "BM25" if self.dialogue else None,
                    extra_articles=len(self.catalog.ids)-self.catalog.boundary)

    def english(self, text):
        if not self.translator or not needs_translation(text[:1200]):
            return text, ""
        # Avoid silently sending long Russian captions to an English-only model.
        query = text[-1000:]
        for length in (None, 48, 24):
            part = query if length is None else " ".join(query.split()[-length:])
            if translated := self.translator.translate(part):
                return translated, translated
        return text, ""

    def articles(self, text, *, compare):
        query, translation = self.english(text)
        pool = self.searcher.retrieve(query)
        scores = self.model.scores(pool.features)
        indices = order(scores, pool.features)
        info = assess(scores[indices], pool.features[indices])
        info.update(candidates=len(pool.ids), passes=1, refined=False, route="articles")

        def hit(index, value):
            return self.catalog.hit(int(index), float(value), pool.similarities)

        hits = []
        for i in indices[:10]:
            row = hit(pool.ids[i], scores[i])
            row["initial_rank"] = int(i)+1
            hits.append(row)
        baselines = {}
        if compare:
            for name in ("bm25", "dense", "hybrid"):
                values = pool.values[name]
                baselines[name] = [hit(i, values[i]) for i in top(values, 3, positive=True)]
        return Result(hits, info, baselines, translation, pool.parts)

    def search(self, text, *, dialogue="", refine=False, compare=False, series_id=None):
        if self.spoken and dialogue and needs_translation(dialogue):
            evidence = self.spoken.search(self.dialogue, dialogue)
        else:
            evidence = self.dialogue.search(dialogue or text) if self.dialogue else []
        if evidence and evidence[0]["dialogue"]["verified"] and len(tuple(_tokens(dialogue or text))) < 7:
            evidence[0]["dialogue"]["verified"] = False
        # A phrase can match exactly even when two source IDs share a transcript.
        # Keep the candidate but withhold the title/episode confirmation in the UI.
        for hit in evidence:
            if hit["target_id"] in self.review and hit["record_type"] == "subtitle_fragment":
                hit["dialogue"].update(verified=False, source_ambiguous=True)
        if dialogue and self.spoken:
            suggest_episode(evidence, len(tuple(_tokens(dialogue))))
        quote = evidence and evidence[0]["dialogue"]["verified"]
        if quote and not compare:
            return Result(distinct(evidence, 10), dict(route="dialogue", needs_more=False, refined=refine,
                                        candidates=len(evidence), passes=1), {})

        main, focus = context(text, dialogue, refine)
        result = self.articles(main, compare=compare)
        # A fresh query already replaced the old candidate set, even if it is
        # decisive enough to skip the second (focused) pass.
        result.diagnostics["refined"] = bool(refine and dialogue)
        if focus and result.diagnostics["needs_more"]:
            other = self.articles(focus, compare=False)
            result = combine_contexts(result, other)

        article_hits = result.hits[:3]
        if evidence:
            if compare:
                result.comparison["dialogue"] = distinct(evidence, 3)
            if quote:
                result.hits = distinct([*evidence[:1], *result.hits], 10)
                result.diagnostics.update(route="dialogue", needs_more=False)
            elif needs_translation(dialogue or text[:1200]):
                include_local(result, evidence, spoken=bool(dialogue))

        if self.episodes and not quote:
            self._episodes(result, text, dialogue, series_id, compare)
        if compare and article_hits != result.hits[:3]:
            result.comparison = {"articles": article_hits, **result.comparison}
        return result

    def _episodes(self, result, text, dialogue, series_id, compare):
        show = series_id or self.episodes.series(text)
        if not (show or INTENT.search(text)):
            return
        query = self.english(dialogue)[0] if dialogue and dialogue != text else result.translation or text
        rows = self.episodes.search(query, series=show)
        if not rows:
            return
        if compare:
            result.comparison["episodes"] = distinct(rows, 3)
        info = rows[0]["episode_evidence"]
        result.hits = distinct(rows[:2] + result.hits, 10)
        result.diagnostics.update(route="episode", needs_more=not info["specific"])


def combine_contexts(first, second):
    """Prefer a decisive fresh match, then preserve alternatives from both queries."""
    a, b = first.diagnostics, second.diagnostics
    use_second = not b["needs_more"] or (b["support"] > a["support"] and b["margin"] > a["margin"])
    winner, other = (second, first) if use_second else (first, second)
    winner.hits = distinct(winner.hits[:1] + other.hits[:1] + winner.hits[1:] + other.hits[1:], 10)
    winner.comparison = first.comparison
    winner.diagnostics.update(passes=2, refined=True, candidates=a["candidates"]+b["candidates"])
    return winner
