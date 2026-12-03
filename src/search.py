import json
import re
from collections import Counter, defaultdict

from scripts.corpus_release import iter_documents, load_manifest

from .bm25 import BM25


KINDS = ("subtitle_fragment", "plot_chunk")
DETAILS = ("document_id", "target_id", "target_scope", "record_type", "title", "year",
           "series_title", "series_imdb_id", "season", "episode", "language",
           "source_url", "source_path", "subtitle_variant_id")


def evidence(row):
    hit = {key: row.get(key) for key in DETAILS if row.get(key) is not None}
    if hit["target_scope"] not in ("episode", "series"):
        hit.pop("season", None)
        hit.pop("episode", None)
    if hit["target_scope"] == "series":
        hit.pop("episode", None)
    if re.fullmatch(r"tt\d+", hit["target_id"]):
        hit["imdb_url"] = f"https://www.imdb.com/title/{hit['target_id']}/"
    if (row["record_type"] == "subtitle_fragment" and row.get("time_status") == "contiguous"
            and not row.get("effective_timing_incomplete")):
        start, end = row.get("start_ms"), row.get("end_ms")
        if type(start) is int and type(end) is int and 0 <= start < end:
            hit["subtitle_interval_ms"] = [start, end]
    return hit


class Search:
    def __init__(self, corpus, database, kinds=KINDS):
        self.release_id = load_manifest(corpus)["release_id"]
        self.database = database
        self.lexical = BM25()
        self.counts = Counter()
        self.titles = defaultdict(dict)
        with database:
            database.execute("CREATE TABLE documents (position INTEGER PRIMARY KEY, text TEXT, evidence TEXT)")
            database.executemany("INSERT INTO documents VALUES (?, ?, ?)", self.documents(corpus, kinds))
        if not self.lexical.size:
            raise ValueError("corpus has no eligible text in the selected layer")

    def documents(self, corpus, kinds):
        from .visual import title_key

        for row in iter_documents(corpus, kinds=kinds):
            text = row["retrieval_text"]
            if not text.strip():
                continue
            target = row["target_scope"], row["target_id"]
            position = self.lexical.add(text, target)
            self.counts[row["record_type"]] += 1
            details = evidence(row)
            if details.get("title") and details.get("imdb_url"):
                for title in (details["title"], row.get("original_title"), row.get("title_ru")):
                    if isinstance(title, str) and title.strip():
                        self.titles[title_key(title)][row["target_id"]] = {
                            "title": title, "year": details.get("year"), "imdb_url": details["imdb_url"], "catalog": True
                        }
            yield position, text, json.dumps(details, ensure_ascii=False)

    def title_hits(self, titles):
        from .visual import title_key

        return [hit for item in titles for hit in self.titles.get(title_key(item["title"]), {}).values()
                if item["year"] is None or item["year"] == hit["year"]]

    def texts(self):
        return (text for (text,) in self.database.execute("SELECT text FROM documents ORDER BY position"))

    def hit(self, position, score):
        text, metadata = self.database.execute(
            "SELECT text, evidence FROM documents WHERE position = ?", (position,)
        ).fetchone()
        return {**json.loads(metadata), "text": text, "score": score}

    def bm25(self, query, limit):
        return [self.hit(position, score) for position, score in self.lexical.search(query, limit, distinct=True)]

    def group_hits(self, ranked, limit):
        hits = {}
        for position, score in ranked:
            hits.setdefault(self.lexical.group(position), (position, score))
            if len(hits) == limit:
                break
        return hits

    def compare(self, query, limit, dense, depth, reranker=None):
        from .semantic import fuse

        # Keep the fusion input fixed when the UI truncates the result to three.
        shortlist = max(limit, 20)
        lexical = self.group_hits(self.lexical.search(query, shortlist, distinct=True), shortlist)
        semantic = self.group_hits(dense.search(dense.embed(query), max(shortlist, depth)), shortlist)
        positions = dict(semantic)
        positions.update(lexical)
        lexical_ranks = [(group, score) for group, (_, score) in lexical.items()]
        dense_ranks = [(group, score) for group, (_, score) in semantic.items()]
        fused = [(positions[group][0], score) for group, score in fuse(lexical_ranks, dense_ranks, shortlist)]
        hits = {"bm25": [self.hit(*item) for item in lexical.values()],
                "dense": [self.hit(*item) for item in semantic.values()],
                "hybrid": [self.hit(*item) for item in fused]}
        if reranker is not None:
            hits["final"] = rerank(query, hits["hybrid"], reranker)
            hits["dense_reranked"] = rerank(query, hits["dense"], reranker)
        return {method: rows[:limit] for method, rows in hits.items()}


def rerank(query, hits, model):
    if not hits:
        return []
    scores = model.predict([(query, hit["text"]) for hit in hits], show_progress_bar=False)
    scored = [{**hit, "score": float(score)} for hit, score in zip(hits, scores, strict=True)]
    return sorted(scored, key=lambda hit: -hit["score"])
