"""Expose the exact original 40-word BM25 benchmark next to the enriched results."""
import numpy as np

from .scene_rank import lexical_scores, top


class WindowBaseline:
    def __init__(self, search, movie_ids):
        self.search = search
        groups = np.frombuffer(search.lexical._groups, dtype=np.uint32)
        self.starts = np.r_[0, np.flatnonzero(groups[1:] != groups[:-1])+1]
        self.ends = np.r_[self.starts[1:], len(groups)]
        keys = [key for scope, key in search.lexical._group_ids if scope == "movie"]
        if (not len(groups) or keys != list(movie_ids) or
                not np.array_equal(groups[self.starts], np.arange(len(keys)))):
            raise ValueError("The lexical windows and article catalog have different IDs or order")

    def hits(self, query, limit=3):
        evidence = lexical_scores(self.search.lexical, query)
        scores = np.maximum.reduceat(evidence, self.starts)
        rows = []
        for i in top(scores, limit, positive=True):
            sl = slice(self.starts[i], self.ends[i])
            position = int(self.starts[i] + np.argmax(evidence[sl]))
            data = self.search.hit(position, float(scores[i]))
            if data.get("year") and not 1880 <= data["year"] <= 2013:
                data.pop("year")
            rows.append(dict(data, origin="CMU 2012"))
        return rows
