"""Composition descriptors.

`BaseFeatures` gives the 114 direct descriptors: 79 atomic fractions, the weighted mean,
spread and missing fraction of nine elemental properties, seven condition inputs and the
number of elements.  `PathDescriptors` describes adding one element to a parent alloy.
"""
from __future__ import annotations

import collections
import functools
import json
from pathlib import Path

import numpy as np

from .chemistry import METHODS, normalize, rounded

PROPERTIES = ("Z", "period", "Column", "r_A", "chi", "VEC", "NValence_Magpie", "Tm_K", "atomic_volume_A3")
PATH_PROPERTIES = ("r_A", "chi", "VEC", "Tm_K", "period", "Column", "Z")
MIN_TARGET_SCALE = (30.0, 20.0, 15.0)   # GPa, lower limits for C11, C12, C44
RESOURCE = Path(__file__).parent / "resources" / "element_properties.json"


@functools.lru_cache(maxsize=1)
def element_table() -> dict:
    return json.loads(RESOURCE.read_text(encoding="utf-8"))


def _property_matrix(names) -> np.ndarray:
    table = element_table()
    return np.array([[np.nan if row.get(k) is None else row[k] for k in names] for _, row in sorted(table.items())],
                    dtype=float)


class BaseFeatures:
    """Descriptors and target scaling fitted on one training set."""

    STATE = ("physical", "missing", "condition_center", "condition_scale", "target_center", "target_scale")

    def __init__(self, **state):
        self.elements = sorted(element_table())
        self.index = {e: i for i, e in enumerate(self.elements)}
        self.seen = set(state.pop("seen"))
        for name in self.STATE:
            setattr(self, name, np.asarray(state[name]))

    @classmethod
    def fit(cls, rows) -> "BaseFeatures":
        elements = sorted(element_table())
        seen = {e for r in rows for e in r.composition}
        unknown = seen - set(elements)
        if unknown:
            raise ValueError("No elemental properties for: " + ", ".join(sorted(unknown)))
        raw = _property_matrix(PROPERTIES)
        missing = ~np.isfinite(raw)
        used = [i for i, e in enumerate(elements) if e in seen]
        median = [np.median(c[np.isfinite(c)]) if np.isfinite(c).any() else 0.0 for c in raw[used].T]
        filled = np.where(missing, np.array(median), raw)
        spread = filled[used].std(0)
        scaled = (filled - filled[used].mean(0)) / np.where(spread > 1e-6, spread, 1.0)
        # Targets are scaled with one mean value per composition.
        groups = collections.defaultdict(list)
        for r in rows:
            groups[r.group].append(r.y)
        targets = np.array([np.mean(v, 0) for v in groups.values()])
        conditions = np.array([r.conditions[:2] for r in rows], dtype=float)
        return cls(seen=seen,
                   physical=np.concatenate([scaled, missing.astype(float)], axis=1).astype("float32"),
                   missing=missing,
                   condition_center=conditions.mean(0),
                   condition_scale=np.maximum(conditions.std(0), [1.0, 0.001]),
                   target_center=targets.mean(0).astype("float32"),
                   target_scale=np.maximum(targets.std(0), MIN_TARGET_SCALE).astype("float32"))

    def conditions(self, row) -> np.ndarray:
        t, p, t_missing, p_missing = row.conditions
        scaled = (np.array([t, p]) - self.condition_center) / self.condition_scale
        return np.r_[scaled, float(t_missing), float(p_missing), [row.method == m for m in METHODS]].astype("float32")

    def transform(self, rows) -> np.ndarray:
        n_props = len(PROPERTIES)
        out = np.zeros((len(rows), len(self.elements) + 3 * n_props + 8))
        for i, row in enumerate(rows):
            idx = [self.index[e] for e in row.composition]
            x = np.array(list(row.composition.values()))
            props = self.physical[idx, :n_props]
            mean = (x[:, None] * props).sum(0)
            spread = np.sqrt(np.maximum((x[:, None] * (props - mean) ** 2).sum(0), 0))
            missing = (x[:, None] * self.missing[idx]).sum(0)
            fractions = np.zeros(len(self.elements))
            fractions[idx] = x
            out[i] = np.r_[fractions, mean, spread, missing, self.conditions(row), len(idx)]
        return out

    def scale_targets(self, y):
        return (np.asarray(y, dtype=float) - self.target_center.astype(float)) / self.target_scale.astype(float)

    def unscale_targets(self, z):
        return np.asarray(z) * self.target_scale.astype(float) + self.target_center.astype(float)

    def state(self) -> dict:
        return {name: getattr(self, name) for name in self.STATE}


class PathDescriptors:
    """Describes the step 'parent alloy + one element -> child alloy'."""

    def __init__(self):
        self.elements = sorted(element_table())
        self.index = {e: i for i, e in enumerate(self.elements)}
        raw = _property_matrix(PATH_PROPERTIES)
        missing = ~np.isfinite(raw)
        filled = np.where(missing, np.nanmedian(raw, axis=0), raw)
        self.props = np.column_stack((filled, missing.astype(float))) if missing.any() else filled
        self.onehot = np.eye(len(self.elements))
        self._parents = {}

    def _parent(self, composition):
        key = rounded(normalize(composition), 7)
        if key not in self._parents:
            idx = [self.index[e] for e, _ in key]
            w = np.array([x for _, x in key], dtype=float)
            w /= w.sum()
            mean = w @ self.props[idx]
            spread = np.sqrt(w @ ((self.props[idx] - mean) ** 2))
            fractions = np.zeros(len(self.elements))
            fractions[idx] = w
            self._parents[key] = (fractions, mean, spread)
        return self._parents[key]

    def step(self, row, element, amount, parent) -> np.ndarray:
        i = self.index[element]
        fractions, mean, spread = self._parent(parent)
        t, p, t_missing, p_missing = row.conditions
        return np.concatenate([
            self.onehot[i], self.props[i], (amount,),
            [float(row.method == m) for m in ("CPA", "PAW", "OTHER")],
            (t, p, float(t_missing), float(p_missing)),
            fractions, mean, spread, self.props[i] - mean,
            [spread[0] / mean[0], 1.0 - float(fractions @ fractions)]])
