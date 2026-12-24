"""Build the browser explorer's precomputed data using the same solver."""
from dataclasses import asdict
from itertools import product

from .model import Inputs, summarize

AXES = {"demand": [72, 96, 120, 144], "late": [0.1, 0.3, 0.5, 0.7],
        "risk": [0, 0.25, 0.5, 0.75]}


def cents(x: float) -> float:
    return round(x + 1e-10, 2)


def grid() -> dict:
    rows = []
    for demand, late, risk in product(*AXES.values()):
        p = Inputs(demand=demand, late=late, risk=risk)
        report = summarize(p, curve=True)
        best = report["chosen"]
        cases = best["cases"]
        rows.append({
            "demand": demand, "late": late, "risk": risk,
            "cases": cases, "units": p.pack * cases,
            "mean": cents(best["mean"]), "tail": cents(best["tail"]),
            "score": cents(best["score"]),
            "baseline": cents(report["baseline"]["score"]),
            "oracle": cents(report["oracle"]["score"]),
            "baselineCases": report["baseline"]["cases"],
            "curve": [[q, cents(s)] for q, s in report["curve"]],
        })
    defaults = asdict(Inputs())
    return {"pack": defaults["pack"], "alpha": defaults["alpha"], "axes": AXES,
            "constants": {k: v for k, v in defaults.items() if k not in AXES},
            "rows": rows}
