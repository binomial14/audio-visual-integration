"""Per-item labels from per-order correctness, and their summary statistics.

solved(setting) = the gold option is chosen in at least ceil(frac * n) of the n orders run (frac default 2/3: 16 of 24,
3 of 4). Unparsed replies count as wrong. Item label from the four settings:
  TEXT      solved in t
  A / V     not TEXT; solved in a only / v only
  A|V       not TEXT; solved in both a and v
  A+V       solved only in av (not t, a or v)
  UNSOLVED  none of the above (av not solved and no single input solves it)
Across models (combine): a setting counts as solved if any model solves it, so an item is single-stream if either
model solves it from one stream."""
from __future__ import annotations

import math
import random
from fractions import Fraction

LABELS = ("TEXT", "A", "V", "A|V", "A+V", "UNSOLVED")


def parse_frac(s: str) -> Fraction:
    f = Fraction(s)
    if not 0 < f <= 1:
        raise ValueError(f"threshold must be in (0, 1], got {s}")
    return f


def needed(n_orders: int, frac: Fraction) -> int:
    """Orders that must pick gold: ceil(frac * n), exact in rationals."""
    return max(1, math.ceil(frac * n_orders))


def is_solved(n_correct: int, n_orders: int, frac: Fraction) -> bool:
    return n_correct >= needed(n_orders, frac)


def label(solved: dict[str, bool]) -> str:
    """solved: setting -> bool for t, a, v, av."""
    if solved["t"]:
        return "TEXT"
    if solved["a"] and solved["v"]:
        return "A|V"
    if solved["a"]:
        return "A"
    if solved["v"]:
        return "V"
    if solved["av"]:
        return "A+V"
    return "UNSOLVED"


def combine(per_model: list[dict[str, bool]]) -> dict[str, bool]:
    return {s: any(m[s] for m in per_model) for s in ("t", "a", "v", "av")}


def luck_floor(n_orders: int, frac: Fraction, k: int) -> float:
    """P(solved) for a model guessing uniformly and independently among k options in each order."""
    m, p = needed(n_orders, frac), 1.0 / k
    return sum(math.comb(n_orders, j) * p ** j * (1 - p) ** (n_orders - j) for j in range(m, n_orders + 1))


def shares(labels: list[str]) -> dict[str, float]:
    n = len(labels)
    return {c: (sum(x == c for x in labels) / n if n else float("nan")) for c in LABELS}


def bootstrap(labels: list[str], n_boot: int, seed: int,
              clusters: list | None = None) -> dict[str, tuple[float, float, float]]:
    """Share of each label with a percentile 95% CI from resampling items with replacement; with clusters (one id per
    item, e.g. a family of matched clips), whole clusters are resampled."""
    rng = random.Random(seed)
    n = len(labels)
    point = shares(labels)
    if n == 0:
        return {c: (float("nan"),) * 3 for c in LABELS}
    groups: list[list[str]] = []
    if clusters is not None and any(c is not None for c in clusters):
        by: dict = {}
        for lab, c in zip(labels, clusters):
            by.setdefault(c, []).append(lab)
        groups = list(by.values())
    else:
        groups = [[lab] for lab in labels]
    draws = {c: [] for c in LABELS}
    for _ in range(n_boot):
        s = shares([lab for _ in range(len(groups)) for lab in groups[rng.randrange(len(groups))]])
        for c in LABELS:
            draws[c].append(s[c])
    out = {}
    for c in LABELS:
        d = sorted(draws[c])
        out[c] = (point[c], d[int(0.025 * (n_boot - 1))], d[int(0.975 * (n_boot - 1))])
    return out
