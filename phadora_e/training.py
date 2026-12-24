"""Training a complete model.

1. Final experts: for each phase, level k = 2..K and seed, one expert on all alloys with at
   most k elements.
2. Calibration: the training alloys are split into three outer folds; experts trained without
   a fold predict it.  These out-of-fold predictions fit the reliability gates.
3. The gates for K = 2..K are cross-validated over chemical systems and saved with the model.

Output folder:
    model/    the trained model
    report/   cross-validated accuracy
    work/     finished jobs, used to resume an interrupted run
"""
from __future__ import annotations

import hashlib
import json
import os
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

from .chemistry import PHASES, composition_text
from .dataset import summary_text, training_set, write_csv
from .elastic import apply_floor, to_moduli
from .expert import FOLD_SEED_STEP, FOLDS, Expert, TrainingReference, encoder_folds
from .gate import Support, reliability_features, select_gate
from .lattice import pack_pure_labels
from .model import resolve_device, save_config, save_expert, write_json
from .unary import UnaryExpert


@dataclass
class TrainingConfig:
    """Defaults are the settings of the published model."""

    name: str = "Phadora-E"
    phases: tuple = PHASES
    max_level: int = 4
    seeds: tuple = (20261116, 20261117, 20261118)
    depth: dict = field(default_factory=lambda: {"BCC": [1, 1, 2], "FCC": [3, 2, 1]})   # forest layers per seed
    encoder: dict = field(default_factory=lambda: dict(width=32, epochs=60, batch_size=256, learning_rate=1e-3, weight_decay=1e-4))
    forest: dict = field(default_factory=lambda: dict(trees=100, min_leaf=2, max_features=0.7))
    change_trees: int = 192
    gate_penalties: tuple = (0.01, 0.1, 1.0)

    @classmethod
    def preset(cls, name) -> "TrainingConfig":
        """'full': published settings.  'quick': one seed.  'test': seconds, for checking an installation."""
        config = cls()
        if name == "quick":
            config.seeds = config.seeds[:1]
        elif name == "test":
            config.seeds = config.seeds[:1]
            config.encoder.update(width=8, epochs=3)
            config.forest.update(trees=8)
            config.change_trees, config.gate_penalties = 8, (1.0,)
        elif name != "full":
            raise ValueError(f"Unknown preset {name!r}")
        return config

    @classmethod
    def load(cls, path) -> "TrainingConfig":
        """Published settings, with the values of a JSON file on top."""
        config, values = cls(), json.loads(Path(path).read_text(encoding="utf-8-sig"))
        for key, value in values.items():
            if not hasattr(config, key):
                raise ValueError(f"Unknown setting {key!r}")
            current = getattr(config, key)
            setattr(config, key, {**current, **value} if isinstance(current, dict) else value)
        return config

    def expert_settings(self) -> dict:
        return dict(encoder=self.encoder, forest=self.forest, change_trees=self.change_trees)

    def depth_of(self, phase, seed) -> int:
        table = self.depth[phase]
        return int(table[list(self.seeds).index(seed) % len(table)])


class Stopped(RuntimeError):
    """The user asked to stop; finished jobs are kept."""


class Trainer:
    def __init__(self, data_path, output, config=None, device="auto", jobs=-1, report=None, should_stop=None):
        """report(fraction, message) receives progress; should_stop() is polled between steps."""
        self.config, self.output = config or TrainingConfig(), Path(output)
        self.device, self.jobs = resolve_device(device), jobs
        self.report, self.should_stop = report or (lambda fraction, message: None), should_stop or (lambda: False)
        self.rows, self.summary = training_set(data_path, self.config.max_level)
        self._check()
        signature = json.dumps([asdict(self.config), [(r.record_id, r.key, r.y, r.source, r.magnetism) for r in self.rows]])
        self.signature = hashlib.sha256(signature.encode()).hexdigest()
        self.done = 0.0
        self.total = 1.0

    def _check(self):
        present = [p for p in self.config.phases if p in self.summary["counts"]]
        if not present:
            raise ValueError("The training set has no BCC or FCC records")
        self.phases = present
        self.rows = [r for r in self.rows if r.phase in present]
        self.summary = dict(self.summary, records=len(self.rows), counts={p: self.summary["counts"][p] for p in present})
        for phase in present:
            counts = self.summary["counts"][phase]
            missing = [k for k in range(1, self.config.max_level + 1) if not counts.get(k)]
            if missing:
                raise ValueError(f"{phase}: no training records with {missing[0]} element(s); "
                                 f"lower the maximum number of elements or add data")
            groups = {}
            for r in self.rows:
                if r.phase == phase:
                    groups.setdefault(r.order, set()).add(r.group)
            small = [k for k in groups if k > 1 and len(groups[k]) < FOLDS]
            if small:
                raise ValueError(f"{phase}: at least {FOLDS} different {small[0]}-element compositions are needed")

    # ------------------------------------------------------------------ progress and resume
    def _step(self, share, label):
        """Progress callback of one job; `share` is its part of the total work."""
        start = self.done

        def notify(text="", fraction=1.0):
            if self.should_stop():
                raise Stopped("Training stopped; start it again to continue from the last finished job")
            self.done = start + share * fraction
            self.report(min(self.done / self.total, 1.0), label + (f": {text}" if text else ""))
        return notify

    def _open_work(self):
        work = self.output / "work"
        marker = work / "signature.json"
        if marker.is_file() and json.loads(marker.read_text())["signature"] != self.signature:
            raise ValueError(f"{self.output} holds an unfinished run with other data or settings; choose a new folder")
        write_json(marker, dict(signature=self.signature))
        return work

    # ------------------------------------------------------------------ the run
    def run(self) -> Path:
        started = time.time()
        work, model = self._open_work(), self.output / "model"
        config, levels = self.config, range(2, self.config.max_level + 1)
        by_phase = {p: [r for r in self.rows if r.phase == p] for p in self.phases}
        size = {(p, k): sum(r.order <= k for r in by_phase[p]) for p in self.phases for k in levels}
        nested = 1 - 1 / FOLDS
        self.total = sum(size.values()) * len(config.seeds) * (1 + FOLDS * nested) * 1.03
        self.report(0.0, f"{summary_text(self.summary)}\ndevice: {self.device}")
        phases, accuracy, predictions = {}, [], []
        for phase in self.phases:
            rows = by_phase[phase]
            experts = [self._final_expert(model, work, phase, k, seed, [r for r in rows if r.order <= k], size[phase, k])
                       for k in levels for seed in config.seeds]
            packets = self._calibration(work, phase, rows, size, nested)
            gates, table, detail = self._gates(phase, rows, packets)
            unary = UnaryExpert.fit(rows)
            phases[phase] = dict(experts=experts, unary=unary.state(), pure_parents=pack_pure_labels(rows), gates=gates,
                                 elements=sorted({e for r in rows for e in r.composition}))
            accuracy += table
            predictions += detail
            save_config(model, config.name, phases, config.seeds,
                        dict(records=len(self.rows), max_elements=config.max_level,
                             counts={p: {str(n): c for n, c in v.items()} for p, v in self.summary["counts"].items()},
                             settings=dict(depth=config.depth, **config.expert_settings()),
                             cross_validation=accuracy))
        write_csv(self.output / "report" / "cv_accuracy.csv", accuracy)
        write_csv(self.output / "report" / "cv_predictions.csv", predictions)
        self.report(1.0, f"finished in {(time.time() - started) / 60:.1f} min; model: {model}")
        return model

    def _final_expert(self, model, work, phase, level, seed, rows, share):
        name = f"{phase}_L{level}_s{seed}"
        notify, marker = self._step(share, f"expert {phase} L{level} seed {seed}"), work / "experts" / f"{name}.json"
        if marker.is_file() and (model / "experts" / f"{name}.npz").is_file():
            notify("already finished")
            return json.loads(marker.read_text(encoding="utf-8"))
        expert = Expert.fit(rows, seed, self.config.depth_of(phase, seed), self.config.expert_settings(), self.device, self.jobs, notify)
        entry = dict(level=level, seed=seed, **save_expert(model, name, expert))
        write_json(marker, entry)
        notify()
        return entry

    def _calibration(self, work, phase, rows, size, nested):
        """Out-of-fold predictions (n, K, 3) and coverage features (n, K, 5), averaged over seeds."""
        top, n = self.config.max_level, len(rows)
        p, z = np.zeros((n, top, 3)), np.zeros((n, top, 5))
        p[:, 0], _ = UnaryExpert.fit(rows).predict(rows)
        z[:, 0] = Support(rows, 1).features(rows)
        for seed in self.config.seeds:
            outer = encoder_folds(rows, seed)
            for level in range(2, top + 1):
                for fold in range(FOLDS):
                    train = [r for r, f in zip(rows, outer) if f != fold and r.order <= level]
                    held = [i for i, f in enumerate(outer) if f == fold and rows[i].order >= level]
                    path = work / "calibration" / f"{phase}_L{level}_s{seed}_f{fold}.npz"
                    notify = self._step(size[phase, level] * nested, f"calibration {phase} L{level} seed {seed} fold {fold + 1}/{FOLDS}")
                    if path.is_file():
                        with np.load(path) as saved:
                            prediction, support = saved["prediction"], saved["support"]
                        notify("already finished")
                    else:
                        inner = seed + FOLD_SEED_STEP * fold
                        expert = Expert.fit(train, inner, self.config.depth_of(phase, seed), self.config.expert_settings(),
                                            self.device, self.jobs, notify)
                        query = [rows[i] for i in held]
                        prediction = expert.predict(query, TrainingReference(train, inner))
                        support = Support(train, level).features(query)
                        path.parent.mkdir(parents=True, exist_ok=True)
                        temporary = path.with_name(path.stem + ".tmp.npz")
                        np.savez_compressed(temporary, prediction=prediction, support=support)
                        os.replace(temporary, path)
                        notify()
                    p[held, level - 1] += prediction / len(self.config.seeds)
                    z[held, level - 1] += support / len(self.config.seeds)
        return p, z

    def _gates(self, phase, rows, packets):
        """Fit one gate per training limit K and summarise its cross-validated accuracy."""
        groups = {}
        for i, r in enumerate(rows):
            if r.order >= 2:
                groups.setdefault(r.group, []).append(i)
        index = list(groups.values())
        first = [rows[i[0]] for i in index]
        order = np.array([r.order for r in first])
        y = np.array([np.mean([rows[j].y for j in i], axis=0) for i in index])
        p_all, z_all = (np.array([v[i].mean(0) for i in index]) for v in packets)
        stable = (to_moduli(y) > 0).all(1)
        gates, table, detail = {}, [], []
        for top in range(2, self.config.max_level + 1):
            use = np.flatnonzero((order <= top) & stable)
            available = np.arange(1, top + 1) <= order[use][:, None]
            p, z = p_all[use, :top], reliability_features(p_all[use, :top], z_all[use, :top], available)
            systems = [first[i].system for i in use]
            gate, cv, summary = select_gate(
                p, y[use], z, available, systems, phase, self.config.gate_penalties, jobs=self.jobs,
                notify=lambda penalty, top=top: self._step(0, f"gate {phase} K={top}")(f"penalty {penalty}"))
            gates[str(top)] = dict(**gate.state(), **{k: summary[k] for k in ("penalty", "cv_score")})
            table += accuracy_table(phase, top, order[use], y[use], apply_floor(cv["prediction"]), cv["reference_c0"], cv["c0"])
            if top == self.config.max_level:
                for j, i in enumerate(use):
                    detail.append(dict(phase=phase, composition=composition_text(first[i].composition), elements=int(order[i]),
                                       **{f"{c}_reference": y[i][n] for n, c in enumerate(("C11", "C12", "C44"))},
                                       **{f"{c}_predicted": cv["prediction"][j][n] for n, c in enumerate(("C11", "C12", "C44"))},
                                       **{f"{c}_reference": cv["reference_c0"][j][n] for n, c in enumerate(("C0", "C0_low", "C0_high"))},
                                       **{f"{c}_predicted": cv["c0"][j][n] for n, c in enumerate(("C0", "C0_low", "C0_high"))}))
        return gates, table, detail


def accuracy_table(phase, top, order, y, prediction, c0_reference, c0_prediction) -> list:
    """Errors per alloy order: Cij in GPa, C0 midpoint error, range coverage and hit rate."""
    rows = []
    for n in [*sorted(set(order.tolist())), "all"]:
        use = np.ones(len(order), bool) if n == "all" else order == n
        rows.append(dict(phase=phase, K=top, elements=n, compositions=int(use.sum()),
                         **accuracy(y[use], prediction[use], c0_reference[use], c0_prediction[use])))
    return rows


def accuracy(y, prediction, c0_reference, c0_prediction) -> dict:
    """C0 MAE counts alloys with a defined C0; coverage and hit rate count an undefined prediction as zero."""
    known = np.isfinite(c0_reference).all(1)
    valid = known & np.isfinite(c0_prediction).all(1)
    a, b = c0_reference[known], np.nan_to_num(c0_prediction[known], nan=-1.0)
    width = np.maximum(a[:, 2] - a[:, 1], 1e-12)
    overlap = np.clip(np.minimum(a[:, 2], b[:, 2]) - np.maximum(a[:, 1], b[:, 1]), 0, None)
    hit = (b[:, 1] <= a[:, 0]) & (a[:, 0] <= b[:, 2])
    mae = np.abs(prediction - y).mean(0)

    def rounded(value, digits):
        return round(float(value), digits)
    return dict(MAE_C11=rounded(mae[0], 3), MAE_C12=rounded(mae[1], 3), MAE_C44=rounded(mae[2], 3),
                MAE_C0=rounded(np.abs(c0_prediction[valid, 0] - c0_reference[valid, 0]).mean(), 5) if valid.any() else None,
                C0_range_coverage_percent=rounded(100 * (overlap / width).mean(), 1) if known.any() else None,
                C0_hit_rate_percent=rounded(100 * hit.mean(), 1) if known.any() else None,
                undefined_C0=int((known & ~valid).sum()))
