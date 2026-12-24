"""Cubic elastic constants: coordinate changes, the reporting floor and the contrast factor C0.

C0 is the average dislocation contrast factor of the h00 reflections, computed with the
vendored DISCO/cfactor code for {110}<111> slip in BCC and {111}<110> slip in FCC.  The
midpoint is the mean of the pure-edge and pure-screw values; the range runs between them.
"""
from __future__ import annotations

import functools
import multiprocessing
import os
import sys
from typing import NamedTuple, Optional

import numpy as np

FLOOR_GPA = 1.0
SLIP = {"BCC": ([1, -1, 0], [1, 1, 1]), "FCC": ([1, 1, 1], [1, -1, 0])}


def to_moduli(cij):
    """(C11, C12, C44) -> (B, C', C44)."""
    c = np.asarray(cij, dtype=float)
    return np.stack(((c[..., 0] + 2 * c[..., 1]) / 3, (c[..., 0] - c[..., 1]) / 2, c[..., 2]), axis=-1)


def from_moduli(q):
    """(B, C', C44) -> (C11, C12, C44)."""
    q = np.asarray(q, dtype=float)
    return np.stack((q[..., 0] + 4 * q[..., 1] / 3, q[..., 0] - 2 * q[..., 1] / 3, q[..., 2]), axis=-1)


def shear(cij):
    return to_moduli(cij)[..., 1:]


def apply_floor(cij, floor: float = FLOOR_GPA):
    """Keep B and raise C' and C44 to at least `floor` GPa."""
    q = to_moduli(cij)
    q[..., 1:] = np.maximum(q[..., 1:], floor)
    return from_moduli(q)


class C0(NamedTuple):
    midpoint: float
    low: float
    high: float
    edge: float
    screw: float


@functools.lru_cache(maxsize=None)
def _geometry(phase: str, angle: float):
    from .third_party.disco.contrast import AveGeoMatrix
    return AveGeoMatrix(_disco_input((200.0, 100.0, 50.0), phase, angle), [1, 0, 0])


def _disco_input(cij, phase, angle):
    from .third_party.disco.models import CellParam, ContrastFactorInput, ElastConst, SlipSystem
    c11, c12, c44 = map(float, cij)
    matrix = np.zeros((6, 6))
    matrix[:3, :3] = c12
    np.fill_diagonal(matrix[:3, :3], c11)
    np.fill_diagonal(matrix[3:, 3:], c44)
    plane, burgers = SLIP[phase]
    return ContrastFactorInput(SlipSystem(plane, burgers, angle), CellParam.cubic(1.0), ElastConst(matrix),
                               laue_symbol="m3m", space_group=225)


@functools.lru_cache(maxsize=200_000)
def _contrast_factor(c11, c12, c44, phase) -> Optional[C0]:
    from .third_party.disco.elasticity import elastic_E_matrix
    largest = max(1.0, abs(c11), abs(c12), abs(c44))
    if not (c11 - c12 > 1e-8 * largest and c44 > 1e-8 and c11 + 2 * c12 > 1e-8):
        return None
    try:
        edge, screw = (float(np.sum(_geometry(phase, angle) * elastic_E_matrix(_disco_input((c11, c12, c44), phase, angle))))
                       for angle in (90.0, 0.0))
    except Exception:
        return None
    if not np.isfinite([edge, screw]).all() or min(edge, screw) < 0:
        return None
    return C0((edge + screw) / 2, min(edge, screw), max(edge, screw), edge, screw)


def contrast_factor(cij, phase: str) -> Optional[C0]:
    """C0 of one cubic crystal, or None if it is elastically unstable."""
    return _contrast_factor(*(float(v) for v in cij), phase)


def contrast_factors(table, phase: str, jobs: int = 1):
    """C0 for many crystals as an (n, 3) array of midpoint, low, high; unstable rows are NaN."""
    rows = [tuple(round(float(v), 4) for v in c) for c in table]
    todo = sorted(set(rows))
    if jobs != 1 and len(todo) > 300:
        chunks = [todo[i::64] for i in range(64)]
        workers = min(os.cpu_count() or 1 if jobs < 0 else jobs, 32)
        if getattr(sys, "frozen", False):   # joblib cannot start workers from the packaged program
            from concurrent.futures import ProcessPoolExecutor
            with ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context("spawn")) as pool:
                parts = list(pool.map(_chunk, chunks, [phase] * len(chunks)))
        else:
            from joblib import Parallel, delayed
            parts = Parallel(n_jobs=workers)(delayed(_chunk)(c, phase) for c in chunks)
        found = {k: v for part in parts for k, v in part}
    else:
        found = dict(_chunk(todo, phase))
    return np.array([found[r] for r in rows]).reshape(len(rows), 3)


def _chunk(rows, phase):
    out = []
    for row in rows:
        value = _contrast_factor(*row, phase)
        out.append((row, tuple(value[:3]) if value else (np.nan,) * 3))
    return out
