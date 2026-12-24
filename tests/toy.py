"""Synthetic alloy table for the tests."""
import csv
import itertools

import numpy as np

ELEMENTS = {"BCC": {"Nb": (240, 130, 30), "Mo": (450, 160, 110), "Ta": (260, 160, 75), "Ti": (120, 100, 45), "V": (230, 120, 45)},
            "FCC": {"Ni": (250, 150, 125), "Co": (290, 160, 140), "Cu": (170, 120, 75), "Pd": (220, 170, 75), "Fe": (200, 140, 120)}}


def rows(phase, seed=0, repeats=2):
    rng, pure = np.random.default_rng(seed), ELEMENTS[phase]
    for order in (1, 2, 3, 4):
        for subset in itertools.combinations(pure, order):
            for repeat in range(1 if order == 1 or (order == 4 and repeats == 2) else repeats):
                x = np.ones(order) / order if repeat == 0 else rng.dirichlet(np.ones(order) * 4)
                y = x @ np.array([pure[e] for e in subset], float) + (1 - x @ x) * np.array([12.0, 6.0, 9.0]) + rng.normal(0, 1, 3)
                yield dict(record_id=f"{phase}-{'-'.join(subset)}-{repeat}", phase=phase,
                           composition=" ".join(f"{e}:{v!r}" for e, v in zip(subset, x.tolist())),
                           C11_GPa=y[0], C12_GPa=y[1], C44_GPa=y[2], method_group="PAW" if repeat else "CPA", source="toy")


def write(path, phases=("BCC", "FCC"), repeats=2):
    table = [r for p in phases for r in rows(p, repeats=repeats)]
    with open(path, "w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, table[0])
        writer.writeheader()
        writer.writerows(table)
    return table
