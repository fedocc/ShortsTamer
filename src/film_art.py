"""Local movie evidence. A single frame supplies at most one vote."""
from collections import Counter
import re

from scripts import film_art as source
from scripts.series_posters import checked_file
from .frame_titles import _key
from .local_clip import norm
from .series_scenes import direction


def rank(values, index):
    """Count ties against the candidate. Missing artwork never confirms it."""
    import numpy as np
    if index is None or np.count_nonzero(values == values[index]) != 1:
        return float("inf")
    return int(np.count_nonzero(values >= values[index]))


def lead(values, index, minimum, margin):
    import numpy as np
    if index is None or values[index] < minimum or values.argmax() != index:
        return False
    return bool(values[index] - np.partition(values, -2)[-2] >= margin)


# Fixed on development images. Scores are in standard deviations, not probabilities.
PAIR_WEIGHTS = (.55, .10, .35)
PAIR_LEVELS = ((3.25, .04), (3.55, .25), (4.10, .60))


def numbered_families(titles, eligible):
    """Only a verified original and its explicitly numbered, later title."""
    roots = {title: key for key, (title, _) in titles.items() if key in eligible}
    pairs = {}
    for label, key in roots.items():
        number = re.fullmatch(r"(.{4,110}) (?:2|II)", label)
        if not number or not re.search(r"[^\W\d_]{2}", number[1]):
            continue
        base = roots.get(number[1])
        # A much later film with the same name can be unrelated. Exclude
        # distant titles and later numbers with a missing second entry.
        if base and 1 <= titles[key][1] - titles[base][1] <= 12:
            pairs[frozenset((base, key))] = base
    return pairs


def title_context(target, values, show_scores, title_ids, families):
    """Compare title ranks only for a poster-backed candidate.

    Both title lists use the same large CLIP encoder, with different
    prompts. A small positive difference cannot settle a movie/show tie.
    """
    import numpy as np
    if (len(title_ids) < 3 or values.shape != (len(title_ids),) or show_scores.ndim != 1
            or show_scores.size < 2 or not np.isfinite(values).all() or not np.isfinite(show_scores).all()):
        return {}
    top = np.argsort(-values, kind="stable")[:3]
    if values[top[1]] <= values[top[2]]:
        return {}
    first, second = (title_ids[i] for i in top[:2])
    if target not in (first, second):
        return {}
    base = families.get(frozenset((first, second)))
    rival = show_scores.max()
    if base and values[top[1]] >= .23 and values[top[1]] - rival >= .02:
        return dict(family="movie:" + base)
    if first != target or values[top[0]] <= values[top[1]] or values[top[0]] <= rival:
        return {}
    return dict(ahead=True, separated=bool(values[top[0]] - rival >= .04))


def poster_title_pair(covers, names, cover_ids, positions, eligible):
    """One optional check. Rank all posters and all names before filtering.

    The full text list is larger than the poster list. A missing poster
    must not move any title up the ranking. Never promote the runner-up
    after rejecting a winner with an ambiguous or unverified identity.
    """
    import numpy as np
    n = len(cover_ids)
    m = len(names[0])
    if (n < 2 or m < n or positions.shape != (n,) or positions.dtype.kind not in "iu"
            or positions.min() < 0 or positions.max() >= m
            or any(v.shape != (n,) or not np.isfinite(v).all() for v in covers)
            or any(v.shape != (m,) or not np.isfinite(v).all() for v in names)):
        return None
    total = np.zeros(n, dtype=np.float64)
    for i, (weight, vector) in enumerate(zip(PAIR_WEIGHTS, (*covers, names[0]))):
        std = float(vector.std(dtype=np.float64))
        if not np.isfinite(std) or std < 1e-6:
            return None
        z = (vector - vector.mean(dtype=np.float64)) / std
        total += weight * (z[positions] if i == 2 else z)
    first = int(total.argmax())
    target = cover_ids[first]
    if target not in eligible:
        return None
    title = int(positions[first])
    p, t = rank(covers[0], first), rank(names[0], title)
    if p > 10 or t > 3 or not lead(total, first, *PAIR_LEVELS[0]):
        return None
    close = p <= 3 and t <= 2
    return dict(key="movie:" + target,
                strong=close and lead(total, first, *PAIR_LEVELS[1]),
                clear=close and lead(total, first, *PAIR_LEVELS[2]),
                supported=rank(covers[1], first) <= 10 or rank(names[1], title) <= 10)


def evidence(covers, scenes, names, cover_ids, scene_ids, title_ids, unique):
    """Compare two image models, independent artwork, and title embeddings.

    Large-model poster and title leaders may nominate a movie. A backdrop
    alone cannot. Neither a tie nor an ambiguous original title gets a vote.
    """
    import numpy as np
    for pair, keys in ((covers, cover_ids), (scenes, scene_ids), (names, title_ids)):
        if (len(keys) == 1 or len(pair) != 2 or any(
                v.shape != (len(keys),) or not np.isfinite(v).all() for v in pair)):
            return None
    if not cover_ids or not title_ids:
        return None
    poster, small_poster = covers
    background, small_background = scenes
    title, small_title = names
    # Look up only the two actual leaders, not the best score after filtering.
    nominations = {cover_ids[int(poster.argmax())], title_ids[int(title.argmax())]}
    results = []
    for key in nominations:
        if key not in unique or key not in cover_ids or key not in title_ids:
            continue
        p, t = cover_ids.index(key), title_ids.index(key)
        b = scene_ids.index(key) if key in scene_ids else None
        poster_lead = lead(poster, p, .35, .03)
        visual = poster_lead and rank(small_poster, p) <= 5 and rank(background, b) <= 3
        paired = (lead(background, b, .28, .035) and lead(title, t, .26, .03)
                  and rank(small_title, t) <= 3 and rank(poster, p) <= 20)
        # A weakly related title such as another movie starring the same
        # actor must not turn a single portrait into independent agreement.
        named = (paired or (lead(poster, p, .29, .015) and rank(title, t) <= 5 and rank(small_title, t) <= 5)
                 or (lead(title, t, .235, .008) and rank(small_title, t) <= 10
                     and (poster_lead or (rank(poster, p) <= 10 and rank(background, b) <= 5))))
        if named or visual:
            supported = rank(small_title, t) <= 5 or rank(small_background, b) <= 3
            results.append(dict(key="movie:" + key, clear=poster_lead or paired, visual=visual,
                                named=named, supported=supported))
    return results[0] if len(results) == 1 else None


class FilmArt:
    def __init__(self, names, covers, scenes, extra, vectors, labels, folder):
        import numpy as np
        self.title_ids = tuple(names)
        self.cover_ids = tuple(r.target for r in [*covers, *extra])
        self.scene_ids = tuple(r.target for r in scenes)
        self.originals = {k: names[k][0] for k in self.cover_ids}
        self.names = {k: names[k] for k in self.cover_ids}
        self.names.update((r.target, (r.title, r.year)) for r in extra)
        self.images = {p.target: (p.path(folder), p.digest) for p in covers}
        self.backdrops = {p.target: (p.path(folder), p.digest) for p in scenes}
        self.wiki = {p.target: p.digest for p in extra}
        counts = Counter(_key(name) for name, _ in names.values())
        self.unique = {k for k, (name, _) in names.items()
                       if len(_key(name).replace(" ", "")) >= 3 and counts[_key(name)] == 1}
        positions = {key: i for i, key in enumerate(self.title_ids)}
        self.title_positions = np.array([positions[key] for key in self.cover_ids], dtype=np.int32)
        self.dated = {k for k in self.cover_ids if k in self.unique and type(self.names[k][1]) is int
                      and 1800 <= self.names[k][1] <= 2099}
        self.families = numbered_families(names, self.dated)
        self.titles = labels.mean(axis=0)

        def features(data):
            mean = data.mean(axis=0)
            return mean, norm(data - mean)

        self.blocks = []
        for data in (vectors[:len(self.cover_ids)], vectors[len(self.cover_ids):]):
            self.blocks.append((features(data[:, :768]), features(data[:, 768:])))

    @classmethod
    def optional(cls, art, folder=source.FOLDER):
        import numpy as np
        if not (folder / "v1.f32").is_file():
            return None
        try:
            rows = source.catalogue()
            raw = checked_file(folder / "v1.f32", 100_000_000)
            expected = checked_file(folder / "v1.sha256", 64)
            extra = []
            if source.checksum(raw, extra) != expected:
                extra = source.aliases(art)
                if source.checksum(raw, extra) != expected:
                    return None
            names, covers, scenes = source.layout(rows, extra)
            n = len(covers) + len(extra) + len(scenes)
            count = n + len(source.PROMPTS) * len(names)
            if len(raw) != count * 1280 * 4:
                return None
            data = np.frombuffer(raw, dtype="<f4").reshape(count, 1280)
            for block in (data[:, :768], data[:, 768:]):
                if (not np.isfinite(block).all()
                        or not np.allclose(np.linalg.norm(block, axis=1), 1., atol=1e-4)):
                    return None
            labels = data[n:].reshape(len(source.PROMPTS), len(names), 1280)
            return cls(names, covers, scenes, extra, data[:n], labels, folder)
        except (OSError, ValueError, TypeError, RuntimeError, KeyError, RecursionError):
            return None

    def hint(self, key, posters):
        if not isinstance(key, str) or not key.startswith("movie:"):
            return None
        target = key.removeprefix("movie:")
        if target not in self.names:
            return None
        if target in self.wiki and (target not in posters or self.wiki[target] != posters[target][1]):
            return None
        name, year = self.names[target]
        return dict(target_id=target, title=name, year=year)

    def compare(self, large, small, *, posters_only=False, series_titles=None):
        """In a cross-view evaluation no backdrop may score its own query."""
        import numpy as np
        pairs = []
        with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
            for block in self.blocks[:1 if posters_only else 2]:
                values = []
                for (mean, matrix), vector in zip(block, (large, small)):
                    query = direction(vector, mean)
                    if query is None:
                        return None, None
                    values.append(matrix @ query)
                pairs.append(values)
            if posters_only:
                pairs.append((np.empty(0), np.empty(0)))
            titles = self.titles[:, :768] @ large, self.titles[:, 768:] @ small
        original = evidence(*pairs, titles, self.cover_ids, () if posters_only else self.scene_ids,
                            self.title_ids, self.unique)
        pair = poster_title_pair(pairs[0], titles, self.cover_ids, self.title_positions, self.dated)
        if pair and series_titles is not None and not posters_only:
            with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
                context = title_context(pair["key"][6:], titles[0], series_titles @ large,
                                        self.title_ids, self.families)
            pair.update(context)
        return original, pair

    def vote(self, large, small, *, posters_only=False):
        return self.compare(large, small, posters_only=posters_only)[0]
