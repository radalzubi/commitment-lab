"""Independent finite search for the optimal score on small instances."""
from __future__ import annotations

from collections import defaultdict
from math import isclose

from .model import Inputs, generate, solve


def finite_score(p: Inputs, *, oracle: bool = False) -> float:
    """Enumerate q and CVaR breakpoints, then minimize by observed history.

    For any fixed policy, one optimal tail threshold is an attainable loss.
    Searching the union of all attainable losses therefore suffices. With q
    and the threshold fixed, distinct observation groups optimize separately.
    No solver, constraint matrix, or replay routine is used in this check.
    """
    leaves = generate(p)
    best = float("inf")
    for q in range(p.max_regular + 1):
        by_signal = defaultdict(list)
        thresholds = {0.0}
        for leaf in leaves:
            losses = []
            for rush in range(p.max_rush + 1):
                available = p.opening + p.pack * (q + rush) + leaf.received
                cost = (q * p.pack * p.regular_cost + rush * p.pack * p.rush_cost
                        + max(0, leaf.demand - available) * p.shortage_cost
                        + max(0, available - leaf.demand) * p.surplus_cost)
                losses.append(cost)
                if p.risk:
                    thresholds.add(cost)
            key = (leaf.demand, leaf.received if oracle else leaf.confirmed)
            by_signal[key].append((leaf.probability, losses))
        for eta in thresholds:
            score = p.risk * eta
            for group in by_signal.values():
                score += min(
                    sum(prob * ((1 - p.risk) * losses[r]
                                + p.risk * max(0, losses[r] - eta) / (1 - p.alpha))
                        for prob, losses in group)
                    for r in range(p.max_rush + 1)
                )
            best = min(best, score)
    return best


def audit(p: Inputs) -> dict:
    if (1 + p.max_regular) * (1 + p.max_rush) ** 2 > 100_000:
        raise ValueError("Use a smaller instance for the finite audit")
    checks = {}
    for oracle in (False, True):
        actual = solve(p, oracle=oracle).score
        expected = finite_score(p, oracle=oracle)
        if not isclose(actual, expected, abs_tol=1e-5, rel_tol=1e-7):
            raise ArithmeticError(f"MILP {actual} disagrees with finite search {expected}")
        checks["oracle" if oracle else "planned"] = {
            "milp": actual, "finite": expected, "absolute_error": abs(actual - expected)
        }
    return checks
