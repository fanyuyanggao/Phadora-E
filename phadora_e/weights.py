"""Sample weights: balancing over sources and compositions, and credibility of unary records."""
from __future__ import annotations

import collections

import numpy as np

from .chemistry import rounded
from .elastic import to_moduli


def balanced_weights(rows) -> np.ndarray:
    """Within each alloy order: equal weight per source-and-method branch, then per composition."""
    out = np.zeros(len(rows))
    orders = sorted({r.order for r in rows})
    for n in orders:
        idx = [i for i, r in enumerate(rows) if r.order == n]
        keys = [(rows[i].source + "|" + rows[i].method, rounded(rows[i].composition, 8)) for i in idx]
        repeats = collections.Counter(keys)
        compositions = collections.Counter(branch for branch, _ in repeats)
        out[idx] = [1 / (len(compositions) * compositions[b] * repeats[b, c]) for b, c in keys]
    return out / out.sum() * len(rows)


def unary_credibility(rows):
    """Posterior probability that a pure-element record agrees with the alloys containing it.

    The alloys give a least-squares end point for every element.  The difference between a
    unary record and that end point is either 'consistent' (variance: residual, end-point
    error and extrapolation distance) or 'inconsistent' (extra variance: spread of the unary
    labels).  The tolerance t, the extrapolation factor k and the consistent share pi maximise
    the marginal likelihood of all unary records.  Elements without alloy data keep weight 1.
    """
    alloys = [r for r in rows if r.order > 1]
    unary = [r for r in rows if r.order == 1]
    credibility = {id(r): 1.0 for r in unary}
    elements = sorted({e for r in alloys for e in r.composition})
    if not alloys or not unary:
        return credibility, {}
    x = np.array([[r.composition.get(e, 0.0) for e in elements] for r in alloys])
    y = to_moduli([r.y for r in alloys])
    inverse = np.linalg.inv(x.T @ x + 1e-2 * np.eye(len(elements)))
    end_points = inverse @ x.T @ y
    variance = ((y - x @ end_points) ** 2).sum(0) / max(len(y) - len(elements), 1)
    residual = np.sqrt(variance)
    error = np.sqrt(np.outer(np.diag(inverse), variance))
    largest = x.max(0)
    labels = to_moduli([r.y for r in unary])
    spread = labels.std(0)
    tested = [(j, elements.index(e)) for j, r in enumerate(unary) for e in r.composition if e in elements]
    if not tested:
        return credibility, {}
    j, i = (np.array(v) for v in zip(*tested))
    difference, error, distance = labels[j] - end_points[i], error[i], 1 - largest[i]

    def log_densities(t, k):
        narrow = (t * residual) ** 2 + error ** 2 + (k * residual * distance[:, None]) ** 2
        wide = narrow + spread ** 2
        return [-0.5 * np.sum(difference ** 2 / v + np.log(2 * np.pi * v), 1) for v in (narrow, wide)]

    shares = np.linspace(0.3, 0.98, 18)[:, None]
    best = (-np.inf, None)
    for t in np.exp(np.linspace(np.log(0.3), np.log(10), 30)):
        for k in np.linspace(0, 30, 31):
            a, b = log_densities(t, k)
            total = np.logaddexp(a + np.log(shares), b + np.log(1 - shares)).sum(1)
            top = int(np.argmax(total))
            if total[top] > best[0]:
                best = (total[top], (t, k, float(shares[top, 0])))
    t, k, pi = best[1]
    a, b = log_densities(t, k)
    posterior = 1 / (1 + np.exp(np.clip(b + np.log(1 - pi) - a - np.log(pi), -50, 50)))
    credibility.update({id(unary[n]): float(p) for n, p in zip(j, posterior)})
    return credibility, dict(t=float(t), k=float(k), pi=pi, log_likelihood=float(best[0]))


def sample_weights(rows, credibility) -> np.ndarray:
    return balanced_weights(rows) * np.array([credibility.get(id(r), 1.0) for r in rows])
