"""A separate episode search. The show may be known while the episode remains uncertain."""
from pathlib import Path
import re

import numpy as np

from ..bge import INSTRUCTION
from ..bm25 import BM25
from ..cache import _checked
from ..movie_rank import normalize, terms
from ..scene_rank import lexical_scores, top

INTENT = re.compile(r"\b(?:серия|серии|серию|сериал\w*|сезон\w*|эпизод\w*|episode|season|sitcom|s\d+e\d+)\b", re.I)


def clean(text):
    return " ".join(re.findall(r"\w+", text.casefold().replace("ё", "е")))


class Episodes:
    def __init__(self, encoder, rows, vectors, aliases):
        self.encoder = encoder
        self.rows, self.vectors = rows, vectors
        if not rows or len(rows) != len(vectors):
            raise ValueError("Episodes and vectors must be aligned")
        self.lexical = BM25()
        self.names = {}
        self.parents = np.asarray([row["series_imdb_id"] for row in rows])
        self.shows = set(self.parents)
        for row in rows:
            name = row["series_title"]
            for alias in (name, *aliases.get(name, "").split("|")):
                phrase = clean(alias)
                # Single short or generic titles need explicit series context.
                if len(phrase) >= 4:
                    self.names[" " + phrase + " "] = row["series_imdb_id"]
            self.lexical.add(terms(row["title"] + " " + row["text"]), row["target_id"])

    @classmethod
    def open(cls, encoder, folder=Path("artifacts/episodes")):
        from scripts.corpus_release import read_rows
        from scripts.episode_index import key_for
        from scripts.quick_titles import ALIASES
        path, array = folder / "episodes.gz", folder / "episodes.f32"
        if not path.exists():
            return None
        info = _checked(array, key_for(path))
        if not info or array.stat().st_size != info["rows"] * encoder.width * 4:
            raise ValueError("Rebuild the episode vectors from their source")
        vectors = np.memmap(array, mode="r", dtype="<f4", shape=(info["rows"], encoder.width))
        return cls(encoder, list(read_rows(path)), vectors, ALIASES)

    def series(self, query):
        explicit = bool(INTENT.search(query))
        text = " " + clean(query) + " "
        ids = {key for name, key in self.names.items()
               if name in text and (explicit or len(name.split()) >= 2)}
        return next(iter(ids)) if len(ids) == 1 else None

    def search(self, english, series=None, limit=10):
        sparse = lexical_scores(self.lexical, terms(english, query=True))
        vector = self.encoder.encode([INSTRUCTION + english])[0]
        with np.errstate(all="ignore"):
            dense = self.vectors @ vector
        values = .48*normalize(sparse) + .52*normalize(dense)
        if series and series not in self.shows:
            return []
        if series:
            values[self.parents != series] = -np.inf
        positions = top(values, limit)
        hits = []
        for i in positions:
            if not np.isfinite(values[i]):
                continue
            row = self.rows[i]
            hits.append(dict(row, score=float(values[i]), episode_evidence={
                "bm25": round(float(sparse[i]), 3), "bge": round(float(dense[i]), 4), "specific": False}))
        if hits:
            first = hits[0]
            margin = first["score"] - hits[1]["score"] if len(hits) > 1 else 0
            info = first["episode_evidence"]
            info["margin"] = round(margin, 4)
            # Even a catalog with a unique episode number needs evidence for the scene.
            info["specific"] = bool(series and margin >= .13 and info["bm25"] >= 12 and first["score"] >= .68)
        return hits
