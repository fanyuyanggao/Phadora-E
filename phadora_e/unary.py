"""Level L1: the composition average of pure-element elastic constants of the same phase."""
from __future__ import annotations

import collections

import numpy as np

from .chemistry import METHODS, rounded
from .descriptors import PathDescriptors


class UnaryExpert:
    """Pure-element values per element and method; a ridge model fills missing elements."""

    def __init__(self, by_method, by_element, ridge, paths=None):
        self.by_method = {tuple(k): np.asarray(v, float) for k, v in by_method}
        self.by_element = {k: np.asarray(v, float) for k, v in by_element.items()}
        self.ridge = {k: np.asarray(v, float) for k, v in ridge.items()}
        self.paths = paths or PathDescriptors()

    @classmethod
    def fit(cls, rows, alpha=10.0) -> "UnaryExpert":
        from sklearn.linear_model import Ridge
        from sklearn.preprocessing import StandardScaler
        paths = PathDescriptors()
        rows = [r for r in rows if r.order == 1]
        if not rows:
            raise ValueError("The training set has no pure elements for this phase")
        element = [next(iter(r.composition)) for r in rows]

        def average(index):
            count = collections.Counter(rows[i].source for i in index)
            w = np.array([1 / count[rows[i].source] for i in index])
            return w / w.sum() @ np.array([rows[i].y for i in index], float)

        by_method, by_element = collections.defaultdict(list), collections.defaultdict(list)
        for i, r in enumerate(rows):
            by_method[element[i], r.method].append(i)
            by_element[element[i]].append(i)
        branch = [(e, r.source, r.method) for e, r in zip(element, rows)]
        repeats = collections.Counter(branch)
        branches = collections.Counter(e for e, _, _ in repeats)
        x = np.stack([cls._vector(paths, e, r.method) for e, r in zip(element, rows)])
        scaler = StandardScaler().fit(x)
        ridge = Ridge(alpha=alpha).fit(scaler.transform(x), [r.y for r in rows],
                                       sample_weight=[1 / (branches[b[0]] * repeats[b]) for b in branch])
        return cls([(k, average(v)) for k, v in by_method.items()], {k: average(v) for k, v in by_element.items()},
                   dict(mean=scaler.mean_, scale=scaler.scale_, coef=ridge.coef_, intercept=ridge.intercept_), paths)

    @staticmethod
    def _vector(paths, element, method):
        return np.r_[paths.props[paths.index[element]], [method == m for m in METHODS]]

    def value(self, element, method):
        found = self.by_method.get((element, method), self.by_element.get(element))
        if found is not None:
            return found, True
        z = (self._vector(self.paths, element, method) - self.ridge["mean"]) / self.ridge["scale"]
        return self.ridge["coef"] @ z + self.ridge["intercept"], False

    def methods(self) -> list:
        return [(m, e) for e, m in self.by_method]

    def predict(self, rows):
        """Elastic constants and the fraction of the alloy without a pure-element reference."""
        out, missing = np.zeros((len(rows), 3)), np.zeros(len(rows))
        for i, row in enumerate(rows):
            comp = dict(rounded(row.composition, 8))
            total = sum(comp.values())
            for element, amount in comp.items():
                value, known = self.value(element, row.method)
                out[i] += amount / total * value
                missing[i] += 0.0 if known else amount / total
        return out, missing

    def state(self) -> dict:
        return dict(by_method=[[list(k), v.tolist()] for k, v in self.by_method.items()],
                    by_element={k: v.tolist() for k, v in self.by_element.items()},
                    ridge={k: v.tolist() for k, v in self.ridge.items()})

    @classmethod
    def from_state(cls, state) -> "UnaryExpert":
        return cls(state["by_method"], state["by_element"], state["ridge"])
