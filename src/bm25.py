from array import array
from collections import Counter, defaultdict
from heapq import nlargest
from math import isfinite, log1p
import re


_WORD = re.compile(r"[^\W_]+")


def _tokens(text):
    return (match[0].casefold().replace("ё", "е") for match in _WORD.finditer(text))


class BM25:
    def __init__(self, k1=1.2, b=0.75):
        if not isfinite(k1) or k1 < 0 or not 0 <= b <= 1:
            raise ValueError("BM25 requires k1 >= 0 and 0 <= b <= 1")
        self.k1 = k1
        self.b = b
        self._postings = defaultdict(lambda: array("I"))
        self._lengths = array("I")
        self._total_length = 0
        self._groups = array("I")
        self._group_ids = {}

    @property
    def size(self):
        return len(self._lengths)

    def group(self, position):
        return self._groups[position]

    def add(self, text, target):
        position = self.size
        counts = Counter(_tokens(text))
        length = sum(counts.values())
        group = self._group_ids.setdefault(target, len(self._group_ids))
        self._groups.append(group)
        self._lengths.append(length)
        self._total_length += length
        for token, count in counts.items():
            self._postings[token].extend((position, count))
        return position

    def search(self, query, limit, distinct=False):
        if limit <= 0 or not self._total_length:
            return []
        size = self.size
        length_scale = self.k1 * self.b * size / self._total_length
        base = self.k1 * (1 - self.b)
        scores = defaultdict(float)
        for token in dict.fromkeys(_tokens(query)):
            posting = self._postings.get(token)
            if posting is None:
                continue
            count = len(posting) // 2
            weight = (self.k1 + 1) * log1p((size - count + 0.5) / (count + 0.5))
            entries = iter(posting)
            for position, frequency in zip(entries, entries):
                norm = base + length_scale * self._lengths[position]
                scores[position] += weight * frequency / (frequency + norm)
        hits = scores.items()
        if distinct:
            best = {}
            for position, score in hits:
                group = self._groups[position]
                current = best.get(group)
                if current is None or score > current[1] or (score == current[1] and position < current[0]):
                    best[group] = (position, score)
            hits = best.values()
        return nlargest(limit, hits, key=lambda hit: (hit[1], -hit[0]))
