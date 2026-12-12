"""Find a landscape picture inside a portrait video without guessing from brightness."""


def picture_band(image):
    """Return a pair of row boundaries, or None to keep the entire image.

    A valid layout has two almost full-width cuts, quiet margins on both
    sides and a detailed centre. An isolated horizon, a dark night scene,
    text on a slate and a split-screen video should keep their full view.
    """
    import numpy as np
    from PIL import Image

    width, height = image.size
    if width < 96 or height < width * 1.12 or height > width * 2.5:
        return None
    scale = min(1., 640 / height)
    if scale < 1:
        image = image.resize((round(width * scale), 640), Image.Resampling.BILINEAR)
    w, h = image.size
    gray = np.asarray(image.convert("L"), dtype=np.int16)
    # Ignore compression along the extreme left and right columns.
    gray = gray[:, w // 32:w - w // 32]
    cuts = np.abs(np.diff(gray, axis=0))
    spread = (cuts >= 8).mean(axis=1)
    strength = cuts.clip(max=48).mean(axis=1)
    edges = np.flatnonzero((spread >= .50) & (strength >= 11)) + 1
    if not edges.size:
        return None
    # A subtitle can span half the screen but rarely reaches either side.
    side = cuts.shape[1] // 6
    boundary = cuts[edges - 1]
    reach = np.maximum((boundary[:, :side] >= 8).mean(axis=1), (boundary[:, -side:] >= 8).mean(axis=1))
    edges = edges[reach >= .20]
    margin = max(12, round(h * .06))
    low, high = round(.38 * w), round(1.05 * w)
    top = edges[(edges >= margin) & (edges <= (h - low) // 2 + h * .09)]
    bottom = edges[(edges <= h - margin) & (edges >= (h + low) // 2 - h * .09)]
    if not top.size or not bottom.size:
        return None
    # Do not let a title strip or contrasting subtitles select the crop.
    # A few rows of text are fine if the rest of each margin is smooth.
    texture = np.abs(np.diff(gray, axis=1)).clip(max=24).mean(axis=1)
    inside = float(np.median(texture[h // 2 - low // 4:h // 2 + low // 4]))
    if inside < 1.25:
        return None
    limit = min(2., inside * .30)

    def strongest(indices):
        return indices[np.argsort(-strength[indices - 1], kind="stable")[:5]]

    proposals = []
    for first in strongest(top):
        if np.median(texture[:first - 3]) > limit:
            continue
        for last in strongest(bottom):
            imbalance = abs(first + last - h) / h
            if not low <= last - first <= high or imbalance > .14:
                continue
            if np.median(texture[last + 3:]) > limit or np.median(texture[first:last]) < 1.25:
                continue
            score = min(strength[first - 1], strength[last - 1]) - 50 * imbalance
            proposals.append((score, int(first), int(last)))
    if not proposals:
        return None
    _, first, last = max(proposals)
    return round(first / scale), round(last / scale)
