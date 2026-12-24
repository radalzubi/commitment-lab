"""Finite-scenario stochastic MILP and independent policy replay.

All quantities are units except q and r (whole cases). Costs are synthetic USD.
The planning model never creates a decision indexed by hidden receipt status.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from math import ceil, isclose, isfinite
from typing import Iterable

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp


@dataclass(frozen=True)
class Inputs:
    demand: int = 96
    late: float = 0.30
    risk: float = 0.25
    alpha: float = 0.90
    confirmation: float = 0.60  # P(confirmed before review | on time)
    opening: int = 12
    inbound: int = 48
    pack: int = 12
    max_regular: int = 16
    max_rush: int = 4
    regular_cost: float = 2.50
    rush_cost: float = 4.25
    shortage_cost: float = 9.00
    surplus_cost: float = 0.80

    def __post_init__(self):
        for name in ("demand", "opening", "inbound", "pack", "max_regular", "max_rush"):
            v = getattr(self, name)
            if type(v) is not int or v < 0 or (v == 0 and name in ("demand", "pack")):
                raise ValueError(f"Invalid integer quantity: {name}")
        for name in ("late", "risk", "confirmation", "alpha", "regular_cost",
                     "rush_cost", "shortage_cost", "surplus_cost"):
            v = getattr(self, name)
            if isinstance(v, bool) or not isinstance(v, (float, int)) or not isfinite(v):
                raise ValueError(f"Expected finite number: {name}")
            if name.endswith("_cost"):
                if v <= 0:
                    raise ValueError(f"Expected positive cost: {name}")
            elif not 0 <= v <= 1:
                raise ValueError(f"Expected fraction in [0, 1]: {name}")
        if self.alpha >= 1:
            raise ValueError("alpha must be less than 1")

    @property
    def demand_levels(self) -> tuple[int, int, int]:
        spread = max(1, round(0.28 * self.demand))
        return self.demand - spread, self.demand, self.demand + spread

    def baseline_cases(self) -> int:
        gap = self.demand - self.opening - (1 - self.late) * self.inbound
        return min(self.max_regular, max(0, ceil(gap / self.pack - 1e-12)))


@dataclass(frozen=True)
class Leaf:
    demand: int
    received: int
    confirmed: bool
    probability: float

    def observation(self, oracle: bool = False) -> tuple[int, str]:
        if oracle:
            return self.demand, "on-time" if self.received else "late"
        return self.demand, "confirmed" if self.confirmed else "pending"


def generate(p: Inputs) -> tuple[Leaf, ...]:
    """Build only positive-mass branches. Demand and carrier state are independent."""
    on_time = 1 - p.late
    states = (
        (p.inbound, True, on_time * p.confirmation),
        (p.inbound, False, on_time * (1 - p.confirmation)),
        (0, False, p.late),
    )
    return tuple(Leaf(d, y, seen, pd * py)
                 for d, pd in zip(p.demand_levels, (0.25, 0.50, 0.25))
                 for y, seen, py in states if py > 0)


def weighted_cvar(costs: Iterable[float], probs: Iterable[float], alpha: float) -> float:
    """Average the most expensive 1-alpha mass, splitting the cutoff atom."""
    losses, weights = tuple(costs), tuple(probs)
    if not 0 <= alpha < 1 or len(losses) != len(weights):
        raise ValueError("Invalid confidence or mismatched costs and probabilities")
    if (not all(isfinite(w) and w >= 0 for w in weights)
            or not all(isfinite(x) for x in losses)
            or not isclose(sum(weights), 1, abs_tol=1e-10)):
        raise ValueError("Expected finite losses and a probability distribution")
    remaining = 1 - alpha
    total = 0.0
    for cost, weight in sorted(zip(losses, weights), reverse=True):
        take = min(remaining, weight)
        total += cost * take
        remaining -= take
        if remaining <= 0:
            break
    return total / (1 - alpha)


@dataclass(frozen=True)
class Outcome:
    leaf: Leaf
    rush: int
    shortage: int
    surplus: int
    cost: float


@dataclass(frozen=True)
class Result:
    cases: int
    mean: float
    tail: float
    score: float
    outcomes: tuple[Outcome, ...]
    oracle: bool


def replay(p: Inputs, cases: int, decisions: dict[tuple[int, str], int], *,
           oracle: bool = False) -> Result:
    """Price actions independently from solver slacks and fail on illegal actions."""
    if type(cases) is not int or not 0 <= cases <= p.max_regular:
        raise ValueError("Regular order outside case limits")
    leaves = generate(p)
    if set(decisions) != {s.observation(oracle) for s in leaves}:
        raise ValueError("Decision keys must match exactly the observable histories")
    out = []
    for s in leaves:
        rush = decisions[s.observation(oracle)]
        if type(rush) is not int or not 0 <= rush <= p.max_rush:
            raise ValueError("Rush order outside case limits")
        net = p.opening + s.received + (cases + rush) * p.pack - s.demand
        lost, left = max(-net, 0), max(net, 0)
        cost = (cases * p.pack * p.regular_cost + rush * p.pack * p.rush_cost
                + lost * p.shortage_cost + left * p.surplus_cost)
        out.append(Outcome(s, rush, lost, left, cost))
    mean = sum(o.leaf.probability * o.cost for o in out)
    tail = weighted_cvar((o.cost for o in out), (s.probability for s in leaves), p.alpha)
    return Result(cases, mean, tail, (1 - p.risk) * mean + p.risk * tail, tuple(out), oracle)


def solve(p: Inputs, *, fixed_cases: int | None = None, oracle: bool = False) -> Result:
    """Solve one nonanticipative plan, optionally conditioning on a fixed first order."""
    if fixed_cases is not None and (type(fixed_cases) is not int
                                    or not 0 <= fixed_cases <= p.max_regular):
        raise ValueError("fixed_cases must be feasible and integral")
    leaves = generate(p)
    groups = sorted({s.observation(oracle) for s in leaves})
    rush = {group: i + 1 for i, group in enumerate(groups)}
    # Variable blocks: q, shared rush actions, VaR threshold, short, surplus, excess.
    n = len(leaves)
    eta = len(rush) + 1
    short, surplus, excess = (eta + 1 + k * n for k in range(3))
    size = excess + n
    integer = np.zeros(size)
    integer[:eta] = 1
    lo, hi = np.zeros(size), np.full(size, np.inf)
    hi[0] = p.max_regular
    hi[1:eta] = p.max_rush
    if fixed_cases is not None:
        lo[0] = hi[0] = fixed_cases

    balance = np.zeros((n, size))
    rhs = np.empty(n)
    costs = np.zeros((n, size))
    prob = np.array([s.probability for s in leaves])
    for i, s in enumerate(leaves):
        action = rush[s.observation(oracle)]
        idx = [0, action, short + i, surplus + i]
        balance[i, idx] = (p.pack, p.pack, 1, -1)
        rhs[i] = s.demand - s.received - p.opening
        costs[i, idx] = (p.pack * p.regular_cost, p.pack * p.rush_cost,
                         p.shortage_cost, p.surplus_cost)

    excess_rows = costs.copy()
    excess_rows[:, eta] = -1
    excess_rows[:, excess:] = -np.eye(n)
    mean = prob @ costs
    tail = np.zeros(size)
    tail[eta] = 1
    tail[excess:] = prob / (1 - p.alpha)
    objective = (1 - p.risk) * mean + p.risk * tail
    constraints = [LinearConstraint(balance, rhs, rhs),
                   LinearConstraint(excess_rows, -np.inf, 0)]

    def run(c):
        result = milp(c, integrality=integer, bounds=Bounds(lo, hi),
                      constraints=constraints, options={"mip_rel_gap": 0.0})
        if not result.success:
            raise RuntimeError(f"HiGHS failed: {result.message}")
        return result

    solution = run(objective)
    best = solution.fun
    if p.risk == 1:
        # Pure tail risk can leave every other state unconstrained by the score.
        constraints.append(LinearConstraint(objective, -np.inf, best + 1e-7))
        solution = run(mean)
    x = solution.x
    if np.max(np.abs(x[:eta] - np.rint(x[:eta]))) > 1e-5:
        raise ArithmeticError("Solver returned fractional case counts")
    result = replay(p, round(x[0]), {k: round(x[v]) for k, v in rush.items()}, oracle=oracle)
    if not isclose(result.score, best, rel_tol=1e-7, abs_tol=1e-5):
        raise ArithmeticError("Independent policy replay disagrees with optimizer")
    return result


def summarize(p: Inputs, *, curve: bool = False) -> dict:
    chosen = solve(p)
    baseline = solve(p, fixed_cases=p.baseline_cases())
    oracle = solve(p, oracle=True)
    if not oracle.score - 1e-5 <= chosen.score <= baseline.score + 1e-5:
        raise ArithmeticError("Expected perfect receipt information ≤ planned ≤ baseline")
    report = {
        "inputs": asdict(p),
        "chosen": asdict(chosen),
        "baseline": asdict(baseline),
        "oracle": asdict(oracle),
    }
    if curve:
        report["curve"] = [[q, solve(p, fixed_cases=q).score]
                           for q in range(p.max_regular + 1)]
    return report
