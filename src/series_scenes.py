"""Optional scene evidence from catalogue stills, scoped to a series only."""
from collections import Counter
import re

from scripts.series_posters import checked_file
from scripts import series_scenes as source
from .local_clip import norm


def direction(vector, center):
    import numpy as np
    delta = vector - center
    length = np.linalg.norm(delta)
    if not np.isfinite(length) or length < 1e-8:
        return None
    return delta / length


def leading(scores, index):
    import numpy as np
    return bool(scores.argmax() == index and np.count_nonzero(scores == scores[index]) == 1)


def evidence(prototype, nearest, small, names, title_positions):
    """Return one vote, or abstain when no independent comparison supports it.

    The label is taken from the image gallery. A title alone never wins.
    Ties are counted against the candidate, including at the rank-three cutoff.
    """
    import numpy as np
    if (len(prototype) < 2 or any(v.shape != prototype.shape for v in (nearest, small))
            or any(not np.isfinite(v).all() for v in (prototype, nearest, small, names))):
        return None
    scores = .65 * prototype + .35 * nearest
    index = int(scores.argmax())
    second, best = np.partition(scores, -2)[-2:]
    gap = best - second
    if best < .30 or gap < .02:
        return None
    agreed = leading(prototype, index) and leading(nearest, index)
    clear = bool(best >= .40 and gap >= .06 and agreed)
    name = title_positions[index]
    named = name is not None and np.count_nonzero(names >= names[name]) <= 3
    rank = np.count_nonzero(small >= small[index])
    if not (clear or named or rank <= 3):
        return None
    # A large visual separation in *both* encoders may be more helpful
    # than a name like "Home", whose text has many unrelated meanings.
    visual = bool(agreed and best >= .35 and gap >= .08 and rank == 1)
    return index, dict(clear=clear, named=bool(named), supported=bool(rank == 1), visual=visual)


def title_support(prototype, nearest, small, names, title_positions):
    """A title-led cross-check, never an independent image vote."""
    import numpy as np
    if (len(prototype) < 2 or len(names) < 2 or len(title_positions) != len(prototype)
            or any(v.shape != prototype.shape for v in (nearest, small))
            or any(not np.isfinite(v).all() for v in (prototype, nearest, small, names))):
        return None
    name = int(names.argmax())
    if not leading(names, name) or title_positions.count(name) != 1:
        return None
    i = title_positions.index(name)
    combined = .65 * prototype + .35 * nearest
    # An out-of-gallery show can still dominate the text ranking. Its name
    # must identify an indexed show within reach of the visual leaders.
    if (combined[i] < .25 or combined.max() - combined[i] > .08
            or np.count_nonzero(combined >= combined[i]) > 3
            or np.count_nonzero(prototype >= prototype[i]) > 3
            or (np.count_nonzero(nearest >= nearest[i]) > 3
                and np.count_nonzero(small >= small[i]) > 10)):
        return None
    return i


def context_leader(prototype, nearest):
    """A shared visual neighbour can contradict a pilot match, never cast a vote."""
    import numpy as np
    if (prototype.ndim != 1 or len(prototype) < 2 or nearest.shape != prototype.shape
            or not np.isfinite(prototype).all() or not np.isfinite(nearest).all()):
        return None
    lead = int(prototype.argmax())
    if not leading(prototype, lead) or not leading(nearest, lead):
        return None
    second, best = np.partition(.65 * prototype + .35 * nearest, -2)[-2:]
    return lead if best >= .25 and best - second >= .01 else None


def stills_for_display(keys, rows, groups, prototypes, references):
    """Two representative, different images per show. Never use evaluation rows."""
    import numpy as np
    if rows is None or any("sha256" not in row for _, row in rows):
        return {}
    if len(keys) != len(rows) or len(keys) != len(references) or len(groups) != len(prototypes):
        raise ValueError("Gallery metadata and vectors differ")
    for wanted, (key, row) in zip(keys, rows):
        if (key != wanted or not re.fullmatch("series:tt[0-9]{7,12}", key)
                or row.get("split") != "ref" or not re.fullmatch("[0-9a-f]{64}", row.get("sha256", ""))):
            raise ValueError("Expected a matching gallery reference")
    output = {}
    for group, center in zip(groups, prototypes):
        owner = keys[group[0]]
        if any(keys[i] != owner for i in group):
            raise ValueError("Unrelated show in gallery")
        # Pick the most representative shot, then balance relevance with
        # visual diversity among the other best matches. No query is needed.
        vectors = references[group]
        with np.errstate(all="ignore"):
            scores = vectors @ center
            shortlist = np.argsort(-scores, kind="stable")[:6]
            first = shortlist[0]
            others = shortlist[1:]
            second = others[np.argmax(scores[others] - .35 * (vectors[others] @ vectors[first]))]
        photos = []
        for i in (first, second):
            _, row = rows[group[i]]
            photos.append((source.prior.filename(source.folder(row), row), row["sha256"]))
        output[owner[7:]] = tuple(photos)
    return output


class SeriesScenes:
    def __init__(self, keys, large, small, titles, title_vectors, encoder, rows=None):
        import numpy as np
        self.encoder = encoder
        self.catalogue_titles = titles
        self.keys = tuple(sorted(set(keys)))
        self.count = len(keys)
        name_counts = Counter(title.casefold() for title in titles.values())
        position = {"series:" + key: i for i, (key, title) in enumerate(titles.items())
                    if name_counts[title.casefold()] == 1}
        self.title_positions = tuple(position.get(key) for key in self.keys)
        self.titles = title_vectors.mean(axis=0)
        labels = np.asarray(keys)
        groups = [np.flatnonzero(labels == label) for label in self.keys]
        if len(groups) < 2 or min(map(len, groups)) < 3:
            raise ValueError("Too few independent episode images")
        # A long-running programme must not dominate the centre of the index.
        def prototypes(matrix):
            means = np.stack([matrix[group].mean(axis=0) for group in groups])
            center = means.mean(axis=0)
            return center, norm(means - center)
        self.center, self.prototypes = prototypes(large)
        self.small_center, self.small_prototypes = prototypes(small)
        self.references = norm(large - self.center)
        self.stills = stills_for_display(keys, rows, groups, self.prototypes, self.references)
        # The extra row is a sentinel for missing neighbours in shorter series.
        self.positions = np.full((len(groups), max(map(len, groups))), self.count, dtype=np.int32)
        for i, group in enumerate(groups):
            self.positions[i, :len(group)] = group

    @staticmethod
    def base_index(posters, folder=source.FOLDER):
        """Return verified reference and title vectors before computing means."""
        import numpy as np
        if posters is None or not (folder / "v1.f32").is_file():
            return None
        try:
            rows = source.references(source.catalogue())
            keys = [key for key, _ in rows]
            if not all(posters.hint(key) for key in set(keys)):
                return None
            titles = source.selection()
            shape = (len(source.PROMPTS), len(titles), 768)
            split = len(keys) * (768 + 512)
            size = int(split + np.prod(shape)) * 4
            data = checked_file(folder / "v1.f32", size)
            if len(data) != size or source.checksum(data) != checked_file(folder / "v1.sha256", 64):
                return None
            values = np.frombuffer(data, dtype="<f4")
            images = values[:split].reshape(len(keys), 768 + 512)
            large, small = images[:, :768], images[:, 768:]
            names = values[split:].reshape(shape)
            for block in (large, small, names):
                if (not np.isfinite(block).all()
                        or not np.allclose(np.linalg.norm(block, axis=-1), 1., atol=1e-4)):
                    return None
            return keys, large, small, titles, names, source.visual_encoder(), rows
        except (OSError, RuntimeError, ValueError):
            return None

    @classmethod
    def optional(cls, posters, folder=source.FOLDER):
        # This is also the independently reproducible first gallery.
        data = cls.base_index(posters, folder)
        try:
            return cls(*data) if data is not None else None
        except (OSError, RuntimeError, ValueError):
            return None

    def scores(self, large, small):
        import numpy as np
        with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
            query = direction(large, self.center)
            base = direction(small, self.small_center)
            if query is None or base is None:
                return None
            distances = np.append(self.references @ query, np.float32(-2.0))
            nearest = np.partition(distances[self.positions], -3, axis=1)[:, -3:].mean(axis=1)
            return self.prototypes @ query, nearest, self.small_prototypes @ base, self.titles @ large

    def compare(self, large, small):
        """One score pass, with a vote and two weaker, independent checks."""
        scores = self.scores(large, small)
        if scores is None:
            return None, None, None
        support = title_support(*scores, self.title_positions)
        key = self.keys[support] if support is not None else None
        lead = context_leader(*scores[:2])
        context = self.keys[lead] if lead is not None else None
        result = evidence(*scores, self.title_positions)
        if result is None:
            return None, key, context
        index, flags = result
        return dict(key=self.keys[index], **flags), key, context

    def assess(self, large, small):
        return self.compare(large, small)[:2]

    def vote(self, large, small):
        return self.assess(large, small)[0]

    def check(self, data, small):
        return self.vote(self.encoder.encode(data, padded=True), small)
