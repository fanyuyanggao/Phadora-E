"""Reliability gate: softmax weights over the levels L1..LK.

Each level gets an intercept plus a shared linear term in seven reliability features.  The
gate is fitted on nested out-of-fold predictions of the experts, so no expert is judged on an
alloy it was trained on.
"""
from __future__ import annotations

import collections
import itertools

import numpy as np

from .chemistry import rounded
from .elastic import apply_floor, contrast_factors, to_moduli

FEATURES = ("exact_subset_coverage", "system_coverage", "log_known_compositions", "nearest_composition_distance",
            "order_gap", "elastically_stable", "disagreement")


class Support:
    """How well the training alloys with exactly `level` elements cover a query."""

    def __init__(self, rows, level):
        self.level, self.exact, self.systems = level, set(), collections.defaultdict(set)
        for r in rows:
            if r.order == level:
                comp = rounded(r.composition, 8)
                self.exact.add((r.method, comp))
                self.systems[tuple(e for e, _ in comp)].add(comp)

    def features(self, rows) -> np.ndarray:
        out = np.zeros((len(rows), 5))
        for i, row in enumerate(rows):
            comp, k = dict(rounded(row.composition, 8)), self.level
            n = len(comp)
            if k > n:
                continue
            subsets = list(itertools.combinations(comp, k))
            mass = np.array([sum(comp[e] for e in s) for s in subsets])
            values = []
            for s, m in zip(subsets, mass):
                part = tuple((e, round(comp[e] / m, 8)) for e in s)
                known = self.systems.get(s, ())
                distance = min((sum(abs(a - b) for (_, a), (_, b) in zip(part, c)) for c in known), default=2.0)
                values.append([(row.method, part) in self.exact, bool(known), np.log1p(len(known)), distance, (n - k) / n])
            out[i] = mass / mass.sum() @ np.array(values, float)
        return out


def reliability_features(p, support, available) -> np.ndarray:
    """Append elastic stability and disagreement with the other levels to the support features."""
    q = to_moduli(p)
    z = np.zeros(p.shape[:2] + (7,))
    z[..., :5] = support
    for i, mask in enumerate(available):
        median = np.median(q[i][mask], axis=0)
        z[i, :, 5] = (q[i] > 0).all(1)
        z[i, :, 6] = np.abs(q[i] - median).sum(1) / (np.abs(median).sum() + 1)
    return z


def _mix(theta, p, z, available):
    k = p.shape[1]
    logits = np.broadcast_to(theta[:k], available.shape).copy()
    if len(theta) > k:
        logits += z @ theta[k:]
    logits[~available] = -1e30
    logits -= logits.max(1, keepdims=True)
    w = np.exp(logits)
    w /= w.sum(1, keepdims=True)
    return np.einsum("nk,nkc->nc", w, p), w


def _loss(theta, p, y, z, available, penalty):
    """Squared log error of (B, C', C44) with a barrier below 1 GPa; returns loss and gradient."""
    prediction, w = _mix(theta, p, z, available)
    raw, truth, n, k = to_moduli(prediction), to_moduli(y), len(y), p.shape[1]
    clipped = np.maximum(raw, 1.0)
    diff = np.log(clipped) - np.log(truth)
    scale = np.maximum(np.median(truth, axis=0), 1.0)
    below = np.minimum(raw - 1.0, 0.0)
    loss = np.mean((diff ** 2).sum(1)) + np.mean(((below / scale) ** 2).sum(1))
    gq = 2 * diff / clipped / n * (raw > 1) + 2 * below / scale ** 2 / n
    gp = np.column_stack((gq[:, 0] / 3 + gq[:, 1] / 2, 2 * gq[:, 0] / 3 - gq[:, 1] / 2, gq[:, 2]))
    gw = np.einsum("nc,nkc->nk", gp, p)
    gl = w * (gw - (w * gw).sum(1, keepdims=True))
    grad = np.zeros_like(theta)
    grad[:k] = gl.sum(0)
    if len(theta) > k:
        grad[k:] = np.einsum("nk,nkd->d", gl, z) + 2 * penalty * theta[k:]
        loss += penalty * (theta[k:] ** 2).sum()
    loss += 1e-4 * (theta[1:k] ** 2).sum()
    grad[1:k] += 2e-4 * theta[1:k]
    grad[0] = 0.0
    return float(loss), grad


def _minimise(p, y, z, available, penalty, steps=2500, rate=0.04):
    """Adam on all data; keeps the best iterate.  penalty=None fits the intercepts only."""
    theta = np.zeros(p.shape[1] + (0 if penalty is None else z.shape[2]))
    m, v, best = np.zeros_like(theta), np.zeros_like(theta), (np.inf, theta.copy())
    for t in range(1, steps + 1):
        loss, g = _loss(theta, p, y, z, available, penalty or 0.0)
        if loss < best[0]:
            best = (loss, theta.copy())
        m, v = 0.9 * m + 0.1 * g, 0.999 * v + 0.001 * g * g
        theta = theta - rate * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)
        theta[0] = 0.0
    return best[1]


class Gate:
    def __init__(self, theta, mean, std):
        self.theta, self.mean, self.std = (np.asarray(v, float) for v in (theta, mean, std))

    @classmethod
    def fit(cls, p, y, z, available, penalty) -> "Gate":
        mean, std = z[available].mean(0), z[available].std(0)
        std = np.where(std > 1e-8, std, 1.0)
        return cls(_minimise(p, y, (z - mean) / std, available, penalty), mean, std)

    def apply(self, p, z, available):
        """Mixed elastic constants and the weight of every level."""
        return _mix(self.theta, p, (z - self.mean) / self.std, available)

    def state(self) -> dict:
        return dict(theta=self.theta.tolist(), mean=self.mean.tolist(), std=self.std.tolist())


def c0_score(reference, prediction) -> float:
    """Mean error of C0 (half midpoint, a quarter for each end) plus the invalid fraction."""
    ok = np.isfinite(reference).all(1) & np.isfinite(prediction).all(1)
    if not ok.any():
        return 1e6
    error = np.abs(prediction[ok] - reference[ok]) @ np.array([0.5, 0.25, 0.25])
    return float(error.mean() + (~ok).mean())


def select_gate(p, y, z, available, systems, phase, penalties=(0.01, 0.1, 1.0), seed=20261127, folds=5, jobs=1,
                notify=None):
    """Choose the penalty by cross-validation over chemical systems with the one-standard-error rule.

    Returns the final gate, the cross-validated predictions and a summary.
    """
    names = sorted(set(systems))
    folds = min(folds, len(names))
    order = np.random.default_rng(seed).permutation(len(names))
    fold_of = {names[j]: i % folds for i, j in enumerate(order)}
    fold = np.array([fold_of[s] for s in systems])
    reference = contrast_factors(y, phase, jobs)
    trials = []
    for penalty in penalties:
        prediction = np.zeros_like(y)
        for f in range(folds):
            a, b = fold != f, fold == f
            if folds == 1:
                a = b
            prediction[b], _ = Gate.fit(p[a], y[a], z[a], available[a], penalty).apply(p[b], z[b], available[b])
        c0 = contrast_factors(apply_floor(prediction), phase, jobs)
        scores = [c0_score(reference[fold == f], c0[fold == f]) for f in range(folds)]
        trials.append(dict(penalty=penalty, score=c0_score(reference, c0), fold_scores=scores, prediction=prediction, c0=c0))
        if notify:
            notify(penalty)
    best = min(trials, key=lambda t: (t["score"], -t["penalty"]))
    band = float(np.std(best["fold_scores"], ddof=1) / np.sqrt(folds)) if folds > 1 else 0.0
    chosen = max((t for t in trials if t["score"] <= best["score"] + band), key=lambda t: t["penalty"])
    gate = Gate.fit(p, y, z, available, chosen["penalty"])
    summary = dict(penalty=chosen["penalty"], cv_score=chosen["score"], one_standard_error=band,
                   trials=[{k: t[k] for k in ("penalty", "score", "fold_scores")} for t in trials])
    return gate, dict(prediction=chosen["prediction"], c0=chosen["c0"], reference_c0=reference), summary
