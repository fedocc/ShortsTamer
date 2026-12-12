"""Use the optional TVmaze supplement only as a complete, verified unit."""
from hashlib import sha256

from scripts import series_expansion as source
from scripts import series_posters as art
from scripts import series_scenes as base
from .series_posters import SeriesPosters
from .series_scenes import SeriesScenes
from .series_titles import SeriesTitles


def extend(titles, posters, index, folder, poster_folder):
    import numpy as np
    covers, rows = source.catalogue()
    additional = base.references(rows)
    extra_keys = [key for key, _ in additional]
    sizes = source.shapes(len(extra_keys), len(covers))
    data = art.checked_file(folder / "v2.f32", 4 * sum(int(np.prod(shape)) for shape in sizes))
    if source.checksum(data) != art.checked_file(folder / "v2.sha256", 64):
        raise ValueError("Invalid series supplement checksum")
    vectors, captions, prompts, pictures = source.unpack(data, len(extra_keys), len(covers))
    for row in covers:
        raw = art.checked_file(row.path(poster_folder), art.MAX_BYTES)
        if sha256(raw).hexdigest() != row.digest:
            raise ValueError("Missing or modified supplemental poster")
    keys, large, small, labels, names, encoder, originals = index
    original = art.posters()
    if (posters.keys != tuple(p.target for p in original)
            or any(posters.images[p.target] != (p.path(poster_folder), p.digest) for p in original)
            or titles.keys != SeriesTitles(labels, titles.vectors).keys):
        raise ValueError("The original programme lists do not match")
    labels = labels | {row.target: row.title for row in covers}
    expanded_titles = SeriesTitles(labels, np.concatenate([titles.vectors, prompts], axis=2))
    expanded_posters = SeriesPosters(original + covers, poster_folder, np.vstack([posters.vectors, pictures]))
    expanded_scenes = SeriesScenes(keys + extra_keys, np.vstack([large, vectors[:, :768]]),
                                   np.vstack([small, vectors[:, 768:]]), labels,
                                   np.concatenate([names, captions], axis=1), encoder,
                                   originals + additional if originals is not None else None)
    return expanded_titles, expanded_posters, expanded_scenes


def load(titles, posters, folder=base.FOLDER, poster_folder=art.FOLDER):
    """Keep title order, gallery centres and poster ownership in sync."""
    data = SeriesScenes.base_index(posters, folder)
    if data is None:
        return titles, posters, None
    try:
        if titles is not None and (folder / "v2.f32").is_file():
            return extend(titles, posters, data, folder, poster_folder)
    except (OSError, RuntimeError, ValueError, TypeError, KeyError, RecursionError):
        # A partial installation must not remove original references or
        # let an incomplete set of competing shows inflate the margins.
        pass
    try:
        return titles, posters, SeriesScenes(*data)
    except (OSError, RuntimeError, ValueError):
        return titles, posters, None
