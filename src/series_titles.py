"""Check for a competing series outside the small pilot reference gallery."""
from collections import Counter

from scripts.series_titles import INDEX, checksum, selection


def agreement(scores):
    """Two prompts must have a unique common winner in each of two encoders."""
    import numpy as np
    if scores.ndim != 3 or scores.shape[:2] != (2, 2) or scores.shape[2] < 2:
        return None
    if not np.isfinite(scores).all():
        return None
    index = int(scores[0, 0].argmax())
    best_two = np.partition(scores, -2, axis=2)[:, :, -2:]
    if (scores.argmax(axis=2) != index).any() or (best_two[:, :, 0] == best_two[:, :, 1]).any():
        return None
    # Compute each margin separately. The absolute scales are different.
    second, best = np.partition(scores.mean(axis=1), -2, axis=1)[:, -2:].T
    return index, bool((best - second).min() >= .02)


def paired_leader(scores):
    """A weaker check, used only with a matching poster to detect a conflict."""
    import numpy as np
    if scores.ndim != 3 or scores.shape[:2] != (2, 2) or scores.shape[2] < 2:
        return None
    if not np.isfinite(scores).all():
        return None
    means = scores.mean(axis=1)
    indices = means.argmax(axis=1)
    second, best = np.partition(means, -2, axis=1)[:, -2:].T
    if indices[0] != indices[1] or (best <= second).any():
        return None
    return int(indices[0])


class SeriesTitles:
    def __init__(self, titles, vectors):
        counts = Counter(name.casefold() for name in titles.values())
        self.keys = tuple("series:" + key if counts[name.casefold()] == 1 else None
                          for key, name in titles.items())
        self.vectors = vectors

    @classmethod
    def optional(cls, path=INDEX):
        import numpy as np
        try:
            if not path.is_file() or path.resolve() != path:
                return None
            titles = selection()
            meta = path.with_suffix(".sha256")
            if (not meta.is_file() or meta.resolve() != meta or meta.stat().st_size != 64
                    or path.stat().st_size != 2 * 2 * len(titles) * 512 * 4):
                return None
            data = path.read_bytes()
            if checksum(titles, data) != meta.read_bytes():
                return None
            vectors = np.frombuffer(data, dtype="<f4").reshape((2, 2, len(titles), 512))
            if not np.isfinite(vectors).all() or not np.allclose(np.linalg.norm(vectors, axis=-1), 1., atol=1e-4):
                return None
            return cls(titles, vectors)
        except (OSError, ValueError, RuntimeError):
            return None

    def vote(self, vector, *, include_partial=False):
        import numpy as np
        with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
            scores = self.vectors @ vector
        result = agreement(scores)
        if result is None:
            if include_partial:
                index = paired_leader(scores)
                if index is not None and self.keys[index]:
                    return {"key": self.keys[index], "partial": True}
            return None
        index, clear = result
        key = self.keys[index]
        return {"key": key, "clear": clear} if key else None
