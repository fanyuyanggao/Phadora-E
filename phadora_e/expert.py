"""One expert: three encoders, three change models and a Deep Forest residual."""
from __future__ import annotations

import hashlib

import numpy as np

from .descriptors import BaseFeatures, PathDescriptors
from .encoder import Encoder
from .forests import Cascade, CompactForest
from .lattice import change_features, fit_change_model, lattice_features, parent_labels
from .weights import sample_weights, unary_credibility

FOLDS = 3
FOLD_SEED_STEP = 1049


def encoder_folds(rows, seed) -> np.ndarray:
    """Fold of every record; -1 for pure elements, which every encoder sees.  Folds are balanced
    within each alloy order and keep repeated compositions together."""
    strata = {}
    for r in rows:
        if r.order > 1:
            strata.setdefault(r.order, {}).setdefault(r.group, []).append(r)
    fold = {}
    for _, groups in sorted(strata.items()):
        count = [0] * FOLDS
        for key in sorted(groups, key=lambda k: hashlib.sha256((str(seed) + k).encode()).hexdigest()):
            b = min(range(FOLDS), key=lambda j: (count[j], j))
            fold[key] = b
            count[b] += len(groups[key])
    return np.array([-1 if r.order == 1 else fold[r.group] for r in rows])


class Expert:
    """Predicts C11, C12, C44 as unary mixture (from the encoders) plus a forest residual."""

    def __init__(self, base, center, encoders, change_models, cascade, paths=None):
        self.base, self.center = base, np.asarray(center, float)
        self.encoders, self.change_models, self.cascade = encoders, change_models, cascade
        self.paths = paths or PathDescriptors()

    # ------------------------------------------------------------------ training
    @classmethod
    def fit(cls, rows, seed, depth, settings, device="cpu", jobs=-1, notify=lambda text, fraction: None) -> "Expert":
        credibility, info = unary_credibility(rows)
        fold = encoder_folds(rows, seed)
        paths = PathDescriptors()
        lattice, unary, extra = np.zeros((len(rows), 20)), np.zeros((len(rows), 3)), np.zeros((len(rows), 8))
        pure = np.flatnonzero(fold == -1)
        encoders, change_models = [], []
        for b in range(FOLDS):
            fit = [r for r, f in zip(rows, fold) if f != b]
            held = np.flatnonzero(fold == b)
            if not len(held):
                raise ValueError("Too few different alloy compositions to build three folds")
            encoder = Encoder.fit(fit, sample_weights(fit, credibility), seed + FOLD_SEED_STEP * b, device=device,
                                  on_epoch=lambda e, n, loss, b=b: notify(f"encoder {b + 1}/{FOLDS}, epoch {e}/{n}", (b + 0.8 * e / n) / 4),
                                  **settings["encoder"])
            change = fit_change_model(fit, seed + FOLD_SEED_STEP * b, settings["change_trees"], jobs, paths)
            change = None if change is None else CompactForest.from_sklearn(change)
            # Held-out alloys get features from the encoder that never saw their composition.
            held_rows = [rows[i] for i in held]
            lattice[held], unary[held] = lattice_features(encoder, held_rows)
            extra[held] = change_features(held_rows, encoder, change, parent_labels(fit), paths)
            if len(pure):
                x, u = lattice_features(encoder, [rows[i] for i in pure])
                lattice[pure] += x / FOLDS
                unary[pure] += u / FOLDS
            encoders.append(encoder)
            change_models.append(change)
        base = BaseFeatures.fit(rows)
        y = np.array([r.y for r in rows], float) - unary
        center = y.mean(0)
        x = np.column_stack([base.transform(rows), lattice, extra])
        cascade = Cascade.fit(rows, x, (y - center) / base.target_scale.astype(float), sample_weights(rows, credibility),
                              seed, depth, jobs=jobs, on_layer=lambda i, n: notify(f"forest layer {i}/{n}", 0.75 + 0.25 * i / n),
                              **settings["forest"])
        expert = cls(base, center, encoders, change_models, cascade, paths)
        expert.credibility = info
        return expert

    # ------------------------------------------------------------------ prediction
    def predict(self, rows, reference=None, pure_labels=None) -> np.ndarray:
        """`pure_labels` holds (C', C44) of pure elements used as parents.  `reference` (optional,
        see TrainingReference) also supplies the labels of parents that are training alloys."""
        lattice, unary, extra = np.zeros((len(rows), 20)), np.zeros((len(rows), 3)), np.zeros((len(rows), 8))
        for b, (encoder, change) in enumerate(zip(self.encoders, self.change_models)):
            x, u = lattice_features(encoder, rows)
            e = change_features(rows, encoder, change, reference.labels[b] if reference else pure_labels or {}, self.paths)
            w = reference.encoder_weights(rows, b) if reference else np.full(len(rows), 1 / FOLDS)
            lattice += w[:, None] * x
            unary += w[:, None] * u
            extra += w[:, None] * e
        z = self.cascade.predict(np.column_stack([self.base.transform(rows), lattice, extra]))
        return z * self.base.target_scale.astype(float) + self.center + unary

    # ------------------------------------------------------------------ storage
    def state(self):
        arrays = {"center": self.center}
        arrays.update({"base." + k: v for k, v in self.base.state().items()})
        for b, (encoder, change) in enumerate(zip(self.encoders, self.change_models)):
            arrays.update({f"encoder{b}.{k}": v for k, v in encoder.state().items()})
            if change is not None:
                arrays.update({f"change{b}.{k}": v for k, v in change.state().items()})
        for i, layer in enumerate(self.cascade.layers):
            for j, forest in enumerate(layer):
                arrays.update({f"layer{i}.{j}.{k}": v for k, v in forest.state().items()})
        meta = dict(depth=len(self.cascade.layers), width=self.encoders[0].net.width, seen=sorted(self.base.seen),
                    encoders=[dict(seen=sorted(e.features.seen), max_order=e.max_order) for e in self.encoders])
        return arrays, meta

    @classmethod
    def from_state(cls, arrays, meta, device="cpu") -> "Expert":
        def block(prefix):
            return {k[len(prefix):]: v for k, v in arrays.items() if k.startswith(prefix)}
        encoders = [Encoder.from_state(block(f"encoder{b}."), m["seen"], meta["width"], m["max_order"], device)
                    for b, m in enumerate(meta["encoders"])]
        changes = [CompactForest(**block(f"change{b}.")) if f"change{b}.roots" in arrays else None
                   for b in range(len(encoders))]
        layers = [[CompactForest(**block(f"layer{i}.{j}.")) for j in range(2)] for i in range(meta["depth"])]
        return cls(BaseFeatures(seen=meta["seen"], **block("base.")), arrays["center"], encoders, changes, Cascade(layers))


class TrainingReference:
    """The training set behind one expert.  Optional at prediction time: known parent alloys then
    use their labels instead of the encoder, and a training alloy uses its held-out encoder."""

    def __init__(self, rows, seed):
        fold = encoder_folds(rows, seed)
        self.labels = [parent_labels([r for r, f in zip(rows, fold) if f != b]) for b in range(FOLDS)]
        self.fold = {r.key: int(f) for r, f in zip(rows, fold)}

    def encoder_weights(self, rows, b) -> np.ndarray:
        fold = np.array([self.fold.get(r.key, -1) for r in rows])
        return np.where(fold == -1, 1 / FOLDS, (fold == b).astype(float))
