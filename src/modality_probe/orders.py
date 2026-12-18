"""Option orders shown to the model.

An order is a tuple of original option indices: order[slot] = the option shown at letter slot `slot`. Options marked
fixed (e.g. DAVE's trailing "none of the above") stay at their original slots at the end; only the others move.

Order sets (--orders):
  all       every permutation of the movable options (k! for k movable; 24 for 4)
  cyclic    the k cyclic shifts of the movable options (a Latin square: every option at every slot once)
  random:N  N distinct permutations drawn with a seeded RNG (all of them if N >= k!)
  identity  the dataset's own order only (for evaluating models, not for probing)
Yes / no items have answer-line forms instead (prompts.YN_FORMS; yn_orders).
The cyclic shifts are a subset of `all`, so labels from the 4 cyclic orders can be computed from an `all` run
(cyclic_indices)."""
from __future__ import annotations

import itertools
import random


def movable(n_options: int, n_fixed: int) -> list[int]:
    if not 0 <= n_fixed < n_options:
        raise ValueError(f"need 0 <= n_fixed < n_options, got {n_fixed}, {n_options}")
    return list(range(n_options - n_fixed))


def _with_fixed(perm: tuple[int, ...], n_options: int, n_fixed: int) -> tuple[int, ...]:
    return tuple(perm) + tuple(range(n_options - n_fixed, n_options))


def all_orders(n_options: int, n_fixed: int = 0) -> list[tuple[int, ...]]:
    """All permutations of the movable options, identity first (itertools order), fixed options appended."""
    return [_with_fixed(p, n_options, n_fixed) for p in itertools.permutations(movable(n_options, n_fixed))]


def cyclic_orders(n_options: int, n_fixed: int = 0) -> list[tuple[int, ...]]:
    """Shift r shows movable option (r + j) % m at slot j."""
    m = len(movable(n_options, n_fixed))
    return [_with_fixed(tuple((r + j) % m for j in range(m)), n_options, n_fixed) for r in range(m)]


def random_orders(n_options: int, n_fixed: int, n: int, rng: random.Random) -> list[tuple[int, ...]]:
    pool = all_orders(n_options, n_fixed)
    return pool if n >= len(pool) else rng.sample(pool, n)


def orders_for(spec: str, n_options: int, n_fixed: int, rng: random.Random) -> list[tuple[int, ...]]:
    """The order set named by spec ("all", "cyclic", "random:N" or "identity")."""
    if spec == "identity":  # the dataset's own option order only (model evaluation, not probing)
        return [tuple(range(n_options))]
    if spec == "all":
        return all_orders(n_options, n_fixed)
    if spec == "cyclic":
        return cyclic_orders(n_options, n_fixed)
    if spec.startswith("random:"):
        return random_orders(n_options, n_fixed, int(spec.split(":", 1)[1]), rng)
    raise ValueError(f"unknown order set {spec!r}")


def cyclic_indices(orders: list[tuple[int, ...]], n_options: int, n_fixed: int) -> list[int]:
    """Positions in `orders` of the cyclic shifts (all must be present)."""
    pos = {tuple(o): i for i, o in enumerate(orders)}
    cyc = cyclic_orders(n_options, n_fixed)
    missing = [c for c in cyc if c not in pos]
    if missing:
        raise ValueError(f"cyclic orders {missing} not in the order set")
    return [pos[c] for c in cyc]


def yn_orders(spec: str, n_forms: int) -> list[tuple[int, ...]]:
    """Forms of a yes / no item, as one-element orders: all forms for "all" (and any other MC spec), or the listed
    forms for "yn:1,2,3" (to add forms to an earlier run that used form 0 only)."""
    if spec.startswith("yn:"):
        forms = [int(x) for x in spec[3:].split(",") if x]
        if not forms or any(not 0 <= f < n_forms for f in forms):
            raise ValueError(f"bad yes/no forms {spec!r}")
        return [(f,) for f in forms]
    return [(f,) for f in range(n_forms)]
