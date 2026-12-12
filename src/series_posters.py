"""Optional pictured show hints backed by the pinned public catalogue."""
from hashlib import sha256
from scripts.series_posters import FOLDER, MAX_BYTES, checked_file, checksum, posters


class SeriesPosters:
    def __init__(self, rows, folder, vectors):
        self.images = {row.target: (row.path(folder), row.digest) for row in rows}
        self.names = {row.target: row.title for row in rows}
        self.shows = {row.target: row.show_id for row in rows
                      if type(row.show_id) is int and 0 < row.show_id < 1_000_000_000}
        self.keys = tuple(self.names)
        self.vectors = vectors

    @classmethod
    def optional(cls, folder=FOLDER):
        import numpy as np
        try:
            if not (folder / "v1.f32").is_file():
                return None
            rows = posters()
            size = len(rows) * 512 * 4
            data = checked_file(folder / "v1.f32", size)
            if len(data) != size or checksum(data) != checked_file(folder / "v1.sha256", 64):
                return None
            vectors = np.frombuffer(data, dtype="<f4").reshape(len(rows), 512)
            if not np.isfinite(vectors).all() or not np.allclose(np.linalg.norm(vectors, axis=1), 1., atol=1e-4):
                return None
            # A missing rival would artificially increase the winning margin.
            for row in rows:
                raw = checked_file(row.path(folder), MAX_BYTES)
                if sha256(raw).hexdigest() != row.digest:
                    return None
            return cls(rows, folder, vectors)
        except (OSError, ValueError, RuntimeError):
            return None

    def hint(self, key):
        target = key.removeprefix("series:")
        if target not in self.images or not key.startswith("series:"):
            return None
        hint = {"target_id": target, "series_imdb_id": target, "title": self.names[target]}
        if target in self.shows:
            hint["tvmaze_show_id"] = self.shows[target]
        return hint

    def supports(self, key, vector):
        """A matching poster can corroborate an independent title vote only."""
        import numpy as np
        if len(self.keys) < 2:
            return False
        with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
            sims = self.vectors @ vector
        if not np.isfinite(sims).all() or "series:" + self.keys[int(sims.argmax())] != key:
            return False
        second, first = np.partition(sims, -2)[-2:]
        return bool(first >= .60 and first - second >= .02)
