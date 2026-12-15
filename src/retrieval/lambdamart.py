"""Portable inference for shallow numeric LambdaMART trees. LightGBM is training-only."""
import json
from math import isfinite
from pathlib import Path

import numpy as np

from .candidates import FEATURES

SAVED = Path(__file__).resolve().parents[2] / "experiments" / "retrieval"


def _number(value):
    return type(value) in (float, int) and isfinite(value)


def _validate(node, width, depth=0):
    if _number(node):
        return
    if not isinstance(node, list) or len(node) != 4 or depth >= 8:
        raise ValueError("Invalid tree shape")
    feature, threshold, left, right = node
    if type(feature) is not int or not 0 <= feature < width or not _number(threshold):
        raise ValueError("Invalid numeric split")
    _validate(left, width, depth+1)
    _validate(right, width, depth+1)


def _apply(node, matrix):
    if not isinstance(node, list):
        return node
    feature, threshold, left, right = node
    return np.where(matrix[:, feature] <= threshold, _apply(left, matrix), _apply(right, matrix))


class NumericTrees:
    def __init__(self, spec, fingerprint, names):
        if (spec.get("catalog_sha256") != fingerprint or spec.get("features") != list(names)
                or spec.get("objective") != "lambdarank" or spec.get("schema") != 1):
            raise ValueError("Ranker does not match the catalog or features")
        self.width = len(names)
        self.trees = spec["trees"]
        if not isinstance(self.trees, list) or not 1 <= len(self.trees) <= 256:
            raise ValueError("Invalid LambdaMART checkpoint")
        for tree in self.trees:
            _validate(tree, self.width)

    def predict(self, features):
        if features.ndim != 2 or features.shape[1] != self.width or not np.isfinite(features).all():
            raise ValueError("Invalid candidate features")
        out = np.zeros(len(features))
        for tree in self.trees:
            out += _apply(tree, features)
        return out


class LambdaMART(NumericTrees):
    def __init__(self, spec, fingerprint):
        super().__init__(spec, fingerprint, FEATURES)
        self.mix = spec["mix"]
        if not _number(self.mix) or not 0 < self.mix <= 1:
            raise ValueError("Invalid LambdaMART mixture")

    @classmethod
    def load(cls, catalog, folder=SAVED):
        filename = "wide.json" if catalog.extra else "core.json"
        return cls(json.loads((folder / filename).read_bytes()), catalog.fingerprint)

    def scores(self, matrix):
        # The bounded transform puts tree outputs on a comparable scale. It is not a probability.
        return combine(matrix, self.predict(matrix), self.mix)


def combine(matrix, predictions, mix):
    learned = .5 + .5 * np.tanh(predictions * .5)
    prior = matrix[:, FEATURES.index("hybrid")]
    return mix * learned + (1.-mix) * prior


def order(scores, features):
    return np.lexsort((np.arange(len(scores)), -features[:, FEATURES.index("hybrid")], -scores))
