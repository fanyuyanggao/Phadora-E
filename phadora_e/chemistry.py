"""Alloy records: composition parsing, normalisation and calculation conditions."""
from __future__ import annotations

import math
import re
from dataclasses import dataclass, replace
from typing import Mapping, Optional

PHASES = ("BCC", "FCC")
METHODS = ("PAW", "CPA", "OTHER")
ROOM_TEMPERATURE_K = 298.15
AMBIENT_PRESSURE_GPA = 0.000101325

_TOKEN = re.compile(r"([A-Z][a-z]?)\s*[:=]?\s*((?:[0-9]+\.?[0-9]*|\.[0-9]+)(?:[eE][-+]?[0-9]+)?)?")


def normalize(composition: Mapping[str, float]) -> dict:
    """Drop zero amounts, scale to a sum of one and sort by element symbol."""
    values = {str(e): float(x) for e, x in composition.items()}
    if not values or any(not math.isfinite(x) or x < 0 for x in values.values()):
        raise ValueError("Element amounts must be finite and non-negative")
    values = {e: x for e, x in values.items() if x > 0}
    total = math.fsum(values.values())
    if total <= 0:
        raise ValueError("Empty composition")
    return {e: x / total for e, x in sorted(values.items())}


def parse_composition(text: str) -> dict:
    """Read 'CoCrFeMnNi', 'Al0.3CoCrFeNi', 'Nb:0.25 Ta:0.25 ...' or 'Cu 70, Zn 30'."""
    text = str(text).strip()
    if any(c in text for c in "()[]{}\uff08\uff09"):
        raise ValueError(f"Brackets are not supported, give the amount of every element: {text!r}")
    compact = re.sub(r"[\s,;|_%/]+", " ", text)
    amounts, end = {}, 0
    for match in _TOKEN.finditer(compact):
        if compact[end:match.start()].strip():
            raise ValueError(f"Cannot read the composition: {text!r}")
        element, value = match.group(1), match.group(2)
        amounts[element] = amounts.get(element, 0.0) + (1.0 if value is None else float(value))
        end = match.end()
    if not amounts or compact[end:].strip():
        raise ValueError(f"Cannot read the composition: {text!r}")
    return normalize(amounts)


def composition_text(composition: Mapping[str, float], digits: int = 6) -> str:
    return " ".join(f"{e}:{round(x, digits):g}" for e, x in composition.items())


@dataclass(frozen=True)
class Record:
    """One alloy with its calculation conditions and, for training rows, its labels."""

    phase: str
    composition: dict
    method: str = "CPA"
    temperature_K: Optional[float] = None   # None: not reported, room temperature is used
    pressure_GPa: Optional[float] = None    # None: not reported, ambient pressure is used
    y: Optional[tuple] = None               # (C11, C12, C44) in GPa
    record_id: str = ""
    source: str = ""
    magnetism: str = ""

    @property
    def order(self) -> int:
        return len(self.composition)

    @property
    def conditions(self) -> tuple:
        """Temperature, pressure and the two 'not reported' flags."""
        t, p = self.temperature_K, self.pressure_GPa
        return (ROOM_TEMPERATURE_K if t is None else t, AMBIENT_PRESSURE_GPA if p is None else p,
                t is None, p is None)

    @property
    def key(self) -> tuple:
        """Identifies a model input (no label, no identity)."""
        return (self.phase, self.method, self.temperature_K, self.pressure_GPa,
                tuple(self.composition.items()))

    @property
    def host_key(self) -> tuple:
        """Identifies a parent alloy at the same conditions (composition to 7 decimals)."""
        return (self.phase, self.method, self.temperature_K, self.pressure_GPa,
                rounded(self.composition, 7))

    @property
    def group(self) -> str:
        """Composition group; repeated records of one composition always stay together."""
        return self.phase + "|" + "|".join(f"{e}:{x:.10f}" for e, x in self.composition.items())

    @property
    def system(self) -> str:
        return "|".join(self.composition)

    def with_composition(self, composition: Mapping[str, float]) -> "Record":
        return replace(self, composition=normalize(composition), y=None, record_id="", source="")

    def without(self, element: str) -> "Record":
        return self.with_composition({e: x for e, x in self.composition.items() if e != element})


def rounded(composition: Mapping[str, float], digits: int) -> tuple:
    return tuple((e, round(x, digits)) for e, x in composition.items())


def make_record(phase, composition, method="CPA", temperature_K=None, pressure_GPa=None, **extra) -> Record:
    """Validate user input and build a Record."""
    phase = str(phase or "").strip().upper()
    if phase not in PHASES:
        raise ValueError(f"Phase must be BCC or FCC, got {phase!r}")
    method = str(method or "CPA").strip().upper()
    if method == "EXPERIMENT":
        method = "PAW"
    if method not in METHODS:
        method = "OTHER"
    comp = parse_composition(composition) if isinstance(composition, str) else normalize(composition)

    def number(value):
        if value is None or (isinstance(value, str) and not value.strip()):
            return None
        value = float(value)
        return None if math.isnan(value) else value

    return Record(phase, comp, method, number(temperature_K), number(pressure_GPa), **extra)
