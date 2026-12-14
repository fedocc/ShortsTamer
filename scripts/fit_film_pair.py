"""Reproduce the film ranking weights from verified local development artwork.

The four image/name channels are standardized separately for each query.
Fit one logistic regression on true matches and hard negatives. No test
images, viewer frames, network calls or saved model are needed.
"""
from collections import Counter
from hashlib import sha256
import json

from scripts import film_art, series_gallery, series_scenes
from scripts.defense_data import SEED
from scripts.check_film_art import load_model, subsets, views
from src.film_art import PAIR_WEIGHTS
from src.local_clip import norm

CHANNELS = ("poster_large", "poster_small", "name_large", "name_small")
MIN_NEGATIVE = 2.25
FOLDS = 4
REGULARIZATION = .15


def fold(key):
    """Keep both crops, all episodes and all negatives of one work together."""
    return int(sha256(("study15/" + key).encode()).hexdigest(), 16) % FOLDS


def development(model):
    client = film_art.Client(film_art.FOLDER)
    groups = subsets(model, film_art.catalogue(), "dev")
    for group, rows in groups.items():
        for row in rows:
            yield row.target, group, film_art.obtain(client, row, True)
    # Keep the original, versioned TV split, independent of gallery expansion.
    for key, row in series_scenes.catalogue():
        if row["split"] == "dev":
            yield key.removeprefix("series:"), "tv", series_gallery.read_verified(
                series_scenes.folder(row), row)


def queries(model):
    import numpy as np
    small, large = film_art.image_model(), film_art.visual_encoder()
    for key, group, image in development(model):
        if (key in model.cover_ids) != (group == "dev"):
            raise ValueError("Development target / control overlap")
        for kind, raw in views(image):
            yield key, group, kind, np.concatenate((large.encode(raw, padded=True), small.encode(raw)))


def features(model, vectors):
    """No backdrop can contribute, even to the mean of a channel."""
    import numpy as np
    large, small = vectors[:, :768], vectors[:, 768:]
    (ma, va), (mb, vb) = model.blocks[0]
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        scores = (norm(large - ma) @ va.T, norm(small - mb) @ vb.T,
                  large @ model.titles[:, :768].T, small @ model.titles[:, 768:].T)
    columns = []
    for i, values in enumerate(scores):
        std = values.std(axis=1, keepdims=True)
        if not np.isfinite(values).all() or (std < 1e-6).any():
            raise ValueError("Degenerate development features")
        z = (values - values.mean(axis=1, keepdims=True)) / std
        columns.append(z if i < 2 else z[:, model.title_positions])
    return np.stack(columns, axis=-1)


def fit(x, target):
    import numpy as np
    from sklearn.linear_model import LogisticRegression
    use = (x.max(axis=-1) > MIN_NEGATIVE) | target
    regression = LogisticRegression(solver="lbfgs", C=REGULARIZATION, max_iter=500, random_state=SEED)
    # Accelerate can set spurious IEEE flags in GEMM. Check finite outputs.
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        regression.fit(x[use], target[use])
    if not (np.isfinite(regression.coef_).all() and np.isfinite(regression.intercept_).all()):
        raise ValueError("Non-finite regression result")
    return regression.coef_[0], float(regression.intercept_[0]), int(use.sum())


def run():
    import numpy as np
    import sklearn
    model = load_model(wiki=True)
    keys, groups, kinds, vectors = map(np.asarray, zip(*queries(model)))
    x = features(model, vectors)
    targets = np.asarray(model.cover_ids)[None, :] == keys[:, None]
    # Out-of-fold top-1 retrieval is measured before any abstention checks.
    folds = np.asarray([fold(key) for key in keys])
    scores = np.empty(targets.shape, dtype=np.float64)
    for i in range(FOLDS):
        train = folds != i
        coef, intercept, _ = fit(x[train], targets[train])
        scores[~train] = np.einsum("ijk,k->ij", x[~train], coef) + intercept
    in_catalogue = groups == "dev"
    ranks = {}
    for channel, values in [*zip(CHANNELS, x.transpose(2, 0, 1)), ("joint", scores)]:
        correct = targets[np.arange(len(keys)), values.argmax(axis=1)]
        ranks[channel] = {view: int((in_catalogue & correct & (kinds == view)).sum())
                          for view in ("landscape", "vertical_crop")}
    coef, bias, rows = fit(x, targets)
    weights = (coef / coef.sum() * 20).round() / 20
    weights[weights == 0] = 0.
    return dict(scope="development only, two views per image, posters and names only",
                film_manifest=film_art.MANIFEST_SHA, tv_manifest=series_scenes.MANIFEST_SHA,
                index=film_art.checked_file(film_art.FOLDER / "v1.sha256", 64).decode("ascii"),
                posters=len(model.cover_ids), titles=len(model.title_ids),
                images=Counter(groups[kinds == "landscape"].tolist()), queries=len(keys),
                rows=rows, positives=int(targets.sum()), min_negative=MIN_NEGATIVE, C=REGULARIZATION,
                folds=FOLDS, sklearn=sklearn.__version__, channels=CHANNELS, top1_before_filters=ranks,
                coefficients=coef.round(6).tolist(), intercept=round(bias, 6),
                normalized_rounded=weights.tolist(),
                matches_frozen_weights=bool(np.allclose(weights, [*PAIR_WEIGHTS, 0.])))


if __name__ == "__main__":
    print(json.dumps(run(), indent=2))
