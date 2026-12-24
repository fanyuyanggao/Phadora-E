"""Features derived from the encoder: 20 sub-alloy statistics and 8 parent/change statistics."""
from __future__ import annotations

import collections
import itertools

import numpy as np

from .descriptors import PathDescriptors
from .elastic import from_moduli, shear, to_moduli


def _sub_alloys(row, size):
    """All sub-alloys with `size` elements, weighted by the amount they cover."""
    comp = row.composition
    out = []
    for subset in itertools.combinations(comp, size):
        mass = sum(comp[e] for e in subset)
        out.append((row.with_composition({e: comp[e] / mass for e in subset}), mass))
    total = sum(m for _, m in out)
    return [(r, m / total) for r, m in out]


def lattice_features(encoder, rows):
    """Weighted statistics of the encoder's predictions for the elements, the sub-alloys with
    one element removed and those with two removed.  Returns (n, 20) features and the
    encoder's unary mixture in GPa."""
    cap, queries, plan = encoder.max_order, {}, []
    for row in rows:
        n = row.order
        parent, lower = max(1, min(n - 1, cap)), max(1, min(n - 2, cap - 1))
        blocks = {}
        for size in {1, parent, lower}:
            members = _sub_alloys(row, size)
            for sub, _ in members:
                queries.setdefault(sub.key, sub)
            blocks[size] = ([sub.key for sub, _ in members], np.array([w for _, w in members]))
        plan.append((parent, lower, blocks))
    position = {k: i for i, k in enumerate(queries)}
    moduli = to_moduli(encoder.predict(list(queries.values())))
    features, unary = np.zeros((len(rows), 20)), np.zeros((len(rows), 3))
    for i, (row, (parent, lower, blocks)) in enumerate(zip(rows, plan)):
        stats = {}
        for size, (keys, w) in blocks.items():
            values = moduli[[position[k] for k in keys]]
            mean = (values * w[:, None]).sum(0)
            stats[size] = mean, np.sqrt(np.maximum(((values - mean) ** 2 * w[:, None]).sum(0), 0))
        pure, (p_mean, p_std), (l_mean, l_std) = stats[1][0], stats[parent], stats[lower]
        mixing = 2 * (1 - sum(x * x for x in row.composition.values()))
        features[i] = np.r_[pure, p_mean, p_std, l_mean, l_std, p_mean - l_mean, mixing, parent / row.order]
        unary[i] = from_moduli(pure)
    return features, unary


# ---------------------------------------------------------------- parent and change features

def parent_labels(rows) -> dict:
    """Mean (C', C44) of the labelled alloys, keyed by composition and conditions."""
    groups = collections.defaultdict(list)
    for r in rows:
        groups[r.host_key].append(shear(r.y))
    return {k: np.mean(v, axis=0) for k, v in groups.items()}


def pack_pure_labels(rows) -> list:
    """Parent labels of the pure elements in a form that fits in config.json."""
    return [[method, t, p, comp[0][0], [float(v) for v in value]]
            for (_, method, t, p, comp), value in parent_labels(r for r in rows if r.order == 1).items()]


def unpack_pure_labels(phase, table) -> dict:
    return {(phase, method, t, p, ((element, 1.0),)): np.array(value) for method, t, p, element, value in table}


def change_training_pairs(rows):
    """Child/parent pairs from the same source at the same conditions, one element apart."""
    def branch(r):
        return (r.source.strip().lower(), r.magnetism.strip().lower()) + r.host_key[:4]

    groups = collections.defaultdict(list)
    for r in rows:
        if r.source.strip().lower() not in ("", "none", "unknown", "nan"):
            groups[branch(r), r.host_key[4]].append(r)
    labels = {k: np.mean([r.y for r in v], axis=0) for k, v in groups.items()}
    pairs = []
    for (source, comp), members in groups.items():
        child = members[0]
        if child.order < 2:
            continue
        for element, amount in child.composition.items():
            parent = child.without(element)
            key = (source, parent.host_key[4])
            if key in labels:
                pairs.append((child, parent, element, amount, labels[source, comp], labels[key]))
    return pairs


def fit_change_model(rows, seed, trees=192, jobs=-1, paths=None):
    """Extra-trees model of the change in (C', C44) when one element is added to a parent."""
    from sklearn.ensemble import ExtraTreesRegressor
    paths = paths or PathDescriptors()
    pairs = change_training_pairs(rows)
    if not pairs:
        return None
    x = np.stack([paths.step(c, e, z, p.composition) for c, p, e, z, _, _ in pairs])
    child, parent = (np.stack([shear(p[i]) for p in pairs]) for i in (4, 5))
    # Every composition counts once and every alloy order has the same total weight.
    formula = [c.host_key[4] for c, *_ in pairs]
    per_formula = collections.Counter(formula)
    per_order = collections.Counter(len(f) for f in per_formula)
    weight = [1 / (per_formula[f] * per_order[len(f)]) for f in formula]
    model = ExtraTreesRegressor(n_estimators=trees, min_samples_leaf=3, max_features=1.0, bootstrap=False,
                                random_state=seed, n_jobs=jobs)
    return model.fit(np.column_stack((x, parent)), child - parent, sample_weight=weight)


def change_features(rows, encoder, change_model, labels, paths) -> np.ndarray:
    """Mean and spread over all parents of (C', C44) and of the predicted change.

    A parent uses its training label when `labels` holds one, else the encoder's prediction.
    """
    parents, routes, owner = {}, [], [[] for _ in rows]
    for i, row in enumerate(rows):
        if row.order == 1:
            continue
        for element, amount in row.composition.items():
            parent = row.without(element)
            key = parent.host_key
            parents[key] = parent
            owner[i].append(len(routes))
            routes.append((row, element, amount, key))
    out = np.zeros((len(rows), 8))
    if not routes:
        return out
    values = {k: labels[k] for k in parents if k in labels}
    missing = [k for k in parents if k not in values]
    if missing:
        values.update(zip(missing, shear(encoder.predict([parents[k] for k in missing]))))
    stiffness = np.stack([values[key] for *_, key in routes])
    if change_model is None:
        change = np.zeros_like(stiffness)
    else:
        x = np.stack([paths.step(r, e, z, parents[key].composition) for r, e, z, key in routes])
        change = change_model.predict(np.column_stack((x, stiffness)))
    for i, idx in enumerate(owner):
        if not idx:
            continue
        w = np.array([(1 - routes[j][2]) / (rows[i].order - 1) for j in idx])
        parts = []
        for block in (stiffness[idx], change[idx]):
            mean = w @ block
            parts += [mean, np.sqrt(np.maximum(w @ ((block - mean) ** 2), 0))]
        out[i] = np.concatenate(parts)
    return out
