"""Nearest-frame voting and optional temporal verification. No absolute query positions."""
from dataclasses import dataclass

import numpy as np

MARGIN = .05
MIN_SIM = .80
MIN_HITS = 3
SLOP = 1.25


def separate_indices(times, start, end, count=12):
    """Same number of frames from each side of the predefined interval, even for long movies."""
    selected = []
    for side in (np.flatnonzero(times <= start - 5), np.flatnonzero(times >= end + 5)):
        if len(side) < count:
            raise ValueError("Too few independent reference frames")
        selected.extend(side[np.rint(np.linspace(0, len(side)-1, count)).astype(int)])
    return np.asarray(selected)


def supporting_frames(scores, times, offsets):
    """Maximum number of distinct reference timestamps consistent with one time translation."""
    if len(scores) != len(times) or len(times) != len(offsets) or not np.isfinite(offsets).all():
        raise ValueError("Each query frame needs one finite relative position")
    strong = np.asarray(scores) >= MIN_SIM
    positions = np.asarray(times)[strong]
    delta = positions - np.asarray(offsets)[strong]
    # The midpoint of a valid range need not itself be an observed offset.
    return max((len(np.unique(positions[(delta >= a) & (delta <= a+2*SLOP)])) for a in delta), default=0)


@dataclass
class Match:
    order: list
    score: float
    margin: float
    support: int

    @property
    def verified(self):
        return self.order[:1] if self.support >= MIN_HITS and self.margin >= MARGIN else []


class Gallery:
    def __init__(self, names, times, counts, vectors):
        self.ids = list(names)
        self.times = np.asarray(times)
        self.starts = np.cumsum([0, *counts[:-1]], dtype=np.int64)
        self.ends = np.cumsum(counts)
        self.vectors = vectors
        if (len(set(names)) != len(counts) or len(names) != len(counts) or len(counts) < 2 or min(counts) < 1
                or len(times) != sum(counts) or vectors.shape != (len(times), 2, 512)
                or not np.allclose(np.linalg.norm(vectors, axis=2), 1., atol=1e-4)
                or not np.isfinite(times).all()):
            raise ValueError("Invalid gallery shape, vectors or metadata")
        for a, b in zip(self.starts, self.ends, strict=True):
            if np.any(np.diff(self.times[a:b]) <= 0):
                raise ValueError("Reference timestamps are not increasing")

    def exclude_windows(self, bounds):
        positions = []
        for name, a, b in zip(self.ids, self.starts, self.ends, strict=True):
            positions.append(a + separate_indices(self.times[a:b], *bounds[name]))
        keep = np.concatenate(positions)
        return Gallery(self.ids, self.times[keep], [len(p) for p in positions], self.vectors[keep])

    def search(self, query, offsets, *, full_only=False, exclude=None):
        features = np.asarray(query, dtype=np.float32)
        if (not len(features) or features.shape != (len(offsets), 512)
                or not np.allclose(np.linalg.norm(features, axis=1), 1., atol=1e-4)):
            raise ValueError("Expected normalized CLIP query frames")
        with np.errstate(all="ignore"):
            if full_only:
                sim = np.ascontiguousarray(self.vectors[:, 0]) @ features.T
            else:
                similarity = self.vectors.reshape(-1, 512) @ features.T
                sim = similarity.reshape(len(self.times), 2, len(query)).max(axis=1)
        if not np.isfinite(sim).all():
            raise ValueError("Non-finite visual similarity")
        scores = np.maximum.reduceat(sim, self.starts, axis=0).mean(axis=1)
        order = [i for i in np.argsort(-scores, kind="stable") if self.ids[i] != exclude]
        best = order[0]
        margin = float(scores[best] - scores[order[1]]) if len(order) > 1 else 0.
        start, end = self.starts[best], self.ends[best]
        points = start + sim[start:end].argmax(axis=0)
        hits = supporting_frames(sim[points, np.arange(len(offsets))], self.times[points], offsets)
        return Match([self.ids[i] for i in order[:10]], float(scores[best]), margin, hits)
