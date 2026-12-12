"""Optional show-level evidence from a separate, local TVmaze preview gallery."""
from collections import defaultdict

from scripts.series_gallery import GALLERY, records, read_verified
from .local_clip import norm


def winner(nearest, centered):
    """Require agreement of raw nearest neighbours and a centred series mean."""
    import numpy as np
    if len(nearest) < 2 or not (np.isfinite(nearest).all() and np.isfinite(centered).all()):
        return None
    index = int(nearest.argmax())
    gap = nearest[index] - np.partition(nearest, -2)[-2]
    if (nearest[index] < .70 or gap < .02 or centered[index] < .30
            or centered.argmax() != index or np.count_nonzero(centered == centered[index]) != 1):
        return None
    return index


class SeriesGallery:
    def __init__(self, groups):
        import numpy as np
        self.keys = tuple(groups)
        self.images = [norm(rows) for rows in groups.values()]
        self.count = sum(map(len, self.images))
        means = np.stack([rows.mean(axis=0) for rows in self.images])
        self.center = means.mean(axis=0)
        self.prototypes = norm(means - self.center)

    @classmethod
    def optional(cls, clip, folder=GALLERY):
        # A partial gallery would change the nearest competitor and calibration.
        # Read only trusted local artwork. No model or image downloads at runtime.
        if not folder.is_dir():
            return None
        try:
            rows = list(records())
            keys = {key for key, _ in rows}
            if not keys.issubset(clip.title_keys):
                return None
            groups = defaultdict(list)
            for key, row in rows:
                groups[key].append(clip.encode(read_verified(folder, row)))
            return cls(groups)
        except (OSError, ValueError, RuntimeError, SyntaxError):
            return None

    def scores(self, vector):
        import numpy as np
        with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
            delta = vector - self.center
            length = np.linalg.norm(delta)
            if not np.isfinite(length) or length < 1e-8:
                return None
            centered = self.prototypes @ (delta / length)
            nearest = np.array([np.partition(rows @ vector, -3)[-3:].mean() for rows in self.images])
        return nearest, centered

    def vote(self, vector):
        """One series ID or abstention. Never attribute a query to an episode."""
        scores = self.scores(vector)
        if scores is None:
            return None
        index = winner(*scores)
        return self.keys[index] if index is not None else None
