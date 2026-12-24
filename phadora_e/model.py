"""Saving, loading and applying a complete model.

A model folder holds `config.json` (settings, pure-element level, gates) and one NumPy
archive per expert.
"""
from __future__ import annotations

import json
import os
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from .chemistry import PHASES, Record, make_record
from .elastic import apply_floor, contrast_factor, to_moduli
from .expert import Expert, TrainingReference
from .gate import Gate, Support, reliability_features
from .lattice import unpack_pure_labels
from .unary import UnaryExpert

FORMAT = "phadora-e-model"
FORMAT_VERSION = 1
MAX_QUERY_ELEMENTS = 9
NOTES = {
    "unseen": "not in the training alloys: {}",
    "no_reference": "no pure-element reference for {} of the alloy",
    "floor": "C' or C44 raised to 1 GPa",
    "unstable": "C0 not defined (elastically unstable)",
}


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=1, allow_nan=False), encoding="utf-8")
    os.replace(temporary, path)


def save_expert(folder, name, expert) -> dict:
    """Write one expert and return its entry for config.json."""
    arrays, meta = expert.state()
    path = Path(folder) / "experts" / f"{name}.npz"
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(name + ".tmp.npz")
    np.savez_compressed(temporary, **arrays)
    os.replace(temporary, path)
    return dict(file=f"experts/{name}.npz", **meta)


def save_config(folder, name, phases, seeds, training):
    write_json(Path(folder) / "config.json", dict(
        format=FORMAT, format_version=FORMAT_VERSION, name=name,
        created=datetime.now(timezone.utc).strftime("%Y-%m-%d"), seeds=list(seeds), training=training, phases=phases))


class Predictor:
    """Load a model folder and predict C11, C12, C44 (GPa) and the contrast factor C0.

    >>> model = Predictor("Phadora-E")
    >>> model.predict_one("CoCrFeMnNi", "FCC")["C0"]

    `training_data` is the optional training table of the model.  With it, known parent alloys
    use their labels and the gate sees which alloys are covered; without it the encoders
    predict the parent alloys and every alloy counts as not covered.
    """

    def __init__(self, model_dir, device="cpu", training_data=None):
        self.folder = Path(model_dir)
        path = self.folder / "config.json"
        if not path.is_file():
            raise FileNotFoundError(f"No config.json in {self.folder}")
        self.config = json.loads(path.read_text(encoding="utf-8"))
        if self.config.get("format") != FORMAT:
            raise ValueError(f"{path} does not describe a Phadora-E model")
        if self.config["format_version"] > FORMAT_VERSION:
            raise ValueError("This model was saved by a newer version of the program")
        self.device = resolve_device(device)
        self.phases = [p for p in PHASES if p in self.config["phases"]]
        self._unary = {p: UnaryExpert.from_state(self.config["phases"][p]["unary"]) for p in self.phases}
        self._pure = {p: unpack_pure_labels(p, self.config["phases"][p]["pure_parents"]) for p in self.phases}
        self._experts, self._rows, self._support, self._reference = {}, None, {}, {}
        if training_data is not None:
            from .dataset import training_set
            self._rows = training_set(training_data)[0]

    def max_level(self, phase) -> int:
        return max(int(k) for k in self.config["phases"][phase]["gates"])

    @property
    def expert_count(self) -> int:
        return sum(len(p["experts"]) for p in self.config["phases"].values())

    def _expert(self, phase, level, seed) -> Expert:
        key = (phase, level, seed)
        if key not in self._experts:
            entry = next(e for e in self.config["phases"][phase]["experts"] if (e["level"], e["seed"]) == (level, seed))
            with np.load(self.folder / entry["file"], allow_pickle=False) as archive:
                arrays = {k: archive[k] for k in archive.files}
            self._experts[key] = Expert.from_state(arrays, entry, self.device)
        return self._experts[key]

    def _known_rows(self, phase, level):
        return [r for r in self._rows if r.phase == phase and r.order <= level]

    def _support_features(self, phase, level, rows):
        if (phase, level) not in self._support:
            if self._rows is not None:
                known = self._known_rows(phase, level)
            else:   # only the pure elements are known
                known = [make_record(phase, {e: 1.0}, m) for m, e in self._unary[phase].methods()] if level == 1 else []
            self._support[phase, level] = Support(known, level)
        return self._support[phase, level].features(rows)

    def _training_reference(self, phase, level, seed):
        if self._rows is None:
            return None
        key = (phase, level, seed)
        if key not in self._reference:
            self._reference[key] = TrainingReference(self._known_rows(phase, level), seed)
        return self._reference[key]

    def _level_predictions(self, phase, rows, cap, tick):
        """(n, cap, 3) predictions, (n, cap) availability, support features, missing fraction."""
        n, order = len(rows), np.array([r.order for r in rows])
        available = np.arange(1, cap + 1) <= order[:, None]
        p, z = np.zeros((n, cap, 3)), np.zeros((n, cap, 5))
        p[:, 0], missing = self._unary[phase].predict(rows)
        for level in range(1, cap + 1):
            use = np.flatnonzero(available[:, level - 1])
            part = [rows[i] for i in use]
            if part:
                z[use, level - 1] = self._support_features(phase, level, part)
            if level > 1:
                for seed in self.config["seeds"]:
                    if part:
                        p[use, level - 1] += self._expert(phase, level, seed).predict(
                            part, self._training_reference(phase, level, seed), self._pure[phase]) / len(self.config["seeds"])
                    tick()
        return p, z, available, missing

    def check(self, record: Record):
        if record.phase not in self.phases:
            raise ValueError(f"This model has no {record.phase} part")
        if record.order > MAX_QUERY_ELEMENTS:
            raise ValueError(f"At most {MAX_QUERY_ELEMENTS} elements are supported")
        unknown = [e for e in record.composition if e not in self._unary[record.phase].paths.index]
        if unknown:
            raise ValueError("Unsupported element: " + ", ".join(unknown))

    def predict(self, records, cap=None, floor=True, c0=True, progress=None, batch=512) -> list:
        """Predict a list of Records; returns one dictionary per record, in the same order.

        cap: use only the levels L1..cap.  floor: raise C' and C44 to at least 1 GPa.
        progress: called with a fraction between 0 and 1.
        """
        records = list(records)
        for r in records:
            self.check(r)
        results, jobs = [None] * len(records), []
        for phase in self.phases:
            index = [i for i, r in enumerate(records) if r.phase == phase]
            top = min(cap or 99, self.max_level(phase))
            if top < 2:
                raise ValueError("cap must be at least 2")
            jobs += [(phase, top, index[s:s + batch]) for s in range(0, len(index), batch)]
        total = sum((top - 1) * len(self.config["seeds"]) + 1 for _, top, _ in jobs) or 1
        done = 0

        def tick():
            nonlocal done
            done += 1
            if progress:
                progress(done / total)

        for phase, top, index in jobs:
            rows = [records[i] for i in index]
            p, z, available, missing = self._level_predictions(phase, rows, top, tick)
            gate = self.config["phases"][phase]["gates"][str(top)]
            raw, weights = Gate(**{k: gate[k] for k in ("theta", "mean", "std")}).apply(
                p, reliability_features(p, z, available), available)
            final = apply_floor(raw) if floor else raw
            for j, i in enumerate(index):
                results[i] = self._result(rows[j], raw[j], final[j], p[j], weights[j], available[j], missing[j], c0)
            tick()
        return results

    def _result(self, row, raw, final, levels, weights, available, missing, c0):
        bulk, cprime, c44 = to_moduli(final)
        factor = contrast_factor(final, row.phase) if c0 else None
        never_seen = sorted(set(row.composition) - set(self.config["phases"][row.phase]["elements"]))
        flags = []   # (code in NOTES, detail)
        if never_seen:
            flags.append(("unseen", ", ".join(never_seen)))
        if missing > 0:
            flags.append(("no_reference", f"{missing:.0%}"))
        if np.abs(final - raw).max() > 1e-10:
            flags.append(("floor", ""))
        if c0 and factor is None:
            flags.append(("unstable", ""))
        return dict(id=row.record_id, phase=row.phase, composition=dict(row.composition), method=row.method,
                    C11=float(final[0]), C12=float(final[1]), C44=float(final[2]),
                    B=float(bulk), Cprime=float(cprime), zener=float(c44 / cprime) if cprime > 0 else None,
                    C0=factor.midpoint if factor else None, C0_low=factor.low if factor else None,
                    C0_high=factor.high if factor else None, C0_edge=factor.edge if factor else None,
                    C0_screw=factor.screw if factor else None,
                    raw=[float(v) for v in raw], weights={f"L{k + 1}": float(w) for k, w in enumerate(weights)},
                    levels={f"L{k + 1}": [float(v) for v in levels[k]] for k in range(len(weights)) if available[k]},
                    flags=flags, notes="; ".join(NOTES[code].format(detail) for code, detail in flags))

    def predict_one(self, composition, phase, method="CPA", temperature_K=None, pressure_GPa=None, **options) -> dict:
        return self.predict([make_record(phase, composition, method, temperature_K, pressure_GPa)], **options)[0]


def resolve_device(device) -> str:
    import torch
    if device in (None, "auto"):
        return "cuda" if torch.cuda.is_available() else "cpu"
    if str(device).startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but PyTorch cannot use a GPU")
    return str(device)


def result_rows(results):
    """Flat rows for CSV/XLSX export."""
    from .chemistry import composition_text
    for r in results:
        yield {"id": r["id"], "phase": r["phase"], "composition": composition_text(r["composition"]),
               "method_group": r["method"], "C11_GPa": round(r["C11"], 3), "C12_GPa": round(r["C12"], 3),
               "C44_GPa": round(r["C44"], 3), "B_GPa": round(r["B"], 3), "Cprime_GPa": round(r["Cprime"], 3),
               "A_Zener": None if r["zener"] is None else round(r["zener"], 4),
               **{k: None if r[k] is None else round(r[k], 5) for k in ("C0", "C0_low", "C0_high", "C0_edge", "C0_screw")},
               **{f"weight_{k}": round(w, 4) for k, w in r["weights"].items()}, "notes": r["notes"]}
