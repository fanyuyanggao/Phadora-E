"""Regression forests: training with scikit-learn, storage and inference with NumPy only.

`CompactForest` keeps exactly what prediction needs (splits and leaf means in float64) and
walks all trees at once, so a saved model needs neither pickle nor scikit-learn.
"""
from __future__ import annotations

import hashlib

import numpy as np

ARRAYS = ("roots", "left", "right", "feature", "threshold", "leaf")


class CompactForest:
    """Node i goes to left[i] if x[feature[i]] <= threshold[i], else to right[i].
    A negative left[i] marks a leaf and holds -(row in `leaf`) - 1."""

    def __init__(self, roots, left, right, feature, threshold, leaf, center=0.0, scale=1.0):
        self.roots, self.left, self.right, self.feature = roots, left, right, feature
        self.threshold, self.leaf = threshold, leaf
        self.center, self.scale = np.asarray(center, dtype=float), np.asarray(scale, dtype=float)

    @classmethod
    def from_sklearn(cls, forest, center=0.0, scale=1.0) -> "CompactForest":
        parts = {k: [] for k in ARRAYS}
        nodes = leaves = 0
        for estimator in forest.estimators_:
            tree = estimator.tree_
            is_leaf = tree.children_left == -1
            left = tree.children_left.astype(np.int64) + nodes
            left[is_leaf] = -(np.arange(is_leaf.sum()) + leaves) - 1
            right = np.where(is_leaf, -1, tree.children_right.astype(np.int64) + nodes)
            parts["roots"].append([nodes])
            parts["left"].append(left)
            parts["right"].append(right)
            parts["feature"].append(tree.feature)
            parts["threshold"].append(tree.threshold)
            parts["leaf"].append(tree.value[is_leaf, :, 0])
            nodes += tree.node_count
            leaves += int(is_leaf.sum())
        types = dict(roots=np.int32, left=np.int32, right=np.int32, feature=np.int16, threshold=np.float64, leaf=np.float64)
        return cls(**{k: np.concatenate(v).astype(types[k]) for k, v in parts.items()}, center=center, scale=scale)

    def predict(self, x, chunk=256) -> np.ndarray:
        x = np.asarray(x, dtype=np.float32)   # scikit-learn compares float32 inputs with float64 thresholds
        out = np.zeros((len(x), self.leaf.shape[1]))
        for start in range(0, len(x), chunk):
            block = x[start:start + chunk]
            n, trees = len(block), len(self.roots)
            node = np.repeat(self.roots, n)                      # tree by tree
            row = np.tile(np.arange(n, dtype=np.int32), trees)
            active = np.flatnonzero(self.left[node] >= 0)
            while active.size:
                current = node[active]
                go_left = block[row[active], self.feature[current]] <= self.threshold[current]
                following = np.where(go_left, self.left[current], self.right[current])
                node[active] = following
                active = active[self.left[following] >= 0]
            values = self.leaf[-self.left[node] - 1].reshape(trees, n, -1)
            for tree in values:                                  # same summation order as scikit-learn
                out[start:start + chunk] += tree
        return out / len(self.roots) * self.scale + self.center

    def state(self) -> dict:
        return {**{k: getattr(self, k) for k in ARRAYS}, "center": self.center, "scale": self.scale}


def fit_forest(kind, x, y, weights, seed, trees=100, min_leaf=2, max_features=0.7, jobs=-1):
    """Random forest ('rf') or extra trees ('et') on standardised targets."""
    from sklearn.ensemble import ExtraTreesRegressor, RandomForestRegressor
    maker = RandomForestRegressor if kind == "rf" else ExtraTreesRegressor
    center, scale = y.mean(0), np.maximum(y.std(0), 1e-8)
    model = maker(n_estimators=trees, min_samples_leaf=min_leaf, random_state=seed, n_jobs=jobs,
                  max_features=max_features if kind == "rf" else 1.0)
    model.fit(x, (y - center) / scale, sample_weight=weights)
    return CompactForest.from_sklearn(model, center, scale)


def composition_folds(rows, seed, n=3):
    """Balanced folds in which all records of one composition stay together."""
    groups = {}
    for i, r in enumerate(rows):
        groups.setdefault(r.group, []).append(i)
    if len(groups) < n:
        raise ValueError(f"At least {n} different compositions are needed")
    counts, fold = [0] * n, {}
    for key in sorted(groups, key=lambda s: hashlib.sha256((str(seed) + s).encode()).hexdigest()):
        b = min(range(n), key=lambda j: (counts[j], j))
        fold[key] = b
        counts[b] += len(groups[key])
    where = np.array([fold[r.group] for r in rows])
    return [(np.flatnonzero(where != b), np.flatnonzero(where == b)) for b in range(n)]


class Cascade:
    """Deep Forest: each layer sees the input plus the previous layer's out-of-fold output."""

    def __init__(self, layers):
        self.layers = layers

    @classmethod
    def fit(cls, rows, x, y, weights, seed, depth, trees=100, min_leaf=2, max_features=0.7, jobs=-1, on_layer=None):
        folds = composition_folds(rows, seed)
        layers, extra = [], None
        for level in range(depth):
            inputs = x if extra is None else np.column_stack([x, extra])
            layer, outputs = [], []
            for j, kind in enumerate(("rf", "et")):
                base = seed + 10000 * level + 100 * j
                settings = dict(trees=trees, min_leaf=min_leaf, max_features=max_features, jobs=jobs)
                if level + 1 < depth:   # out-of-fold output is only needed by a following layer
                    held_out = np.zeros_like(y)
                    for f, (fit, held) in enumerate(folds):
                        held_out[held] = fit_forest(kind, inputs[fit], y[fit], weights[fit], base + f, **settings).predict(inputs[held])
                    outputs.append(held_out)
                layer.append(fit_forest(kind, inputs, y, weights, base + 77, **settings))
            layers.append(layer)
            extra = np.column_stack(outputs) if outputs else None
            if on_layer:
                on_layer(level + 1, depth)
        return cls(layers)

    def predict(self, x) -> np.ndarray:
        extra = None
        for layer in self.layers:
            parts = [forest.predict(x if extra is None else np.column_stack([x, extra])) for forest in layer]
            extra = np.column_stack(parts)
        return np.mean(parts, axis=0)
