"""Check every displayed cost against the example and a finite search."""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from commitment_lab.audit import finite_score
from commitment_lab.grid import cents
from commitment_lab.model import Inputs


def check(path: Path) -> None:
    base = json.loads((ROOT / "examples/grid.json").read_text())
    candidate = json.loads(path.read_text())
    if candidate["axes"] != base["axes"] or candidate["constants"] != base["constants"]:
        raise ValueError("Parameter grids differ")
    if len(candidate["rows"]) != len(base["rows"]):
        raise ValueError("Missing or unexpected parameter combinations")
    for recorded, actual in zip(base["rows"], candidate["rows"]):
        # Optimal actions need not be unique. Compare objectives and the whole
        # curve, allowing equivalent case counts that achieve the same optimum.
        for key in ("demand", "late", "risk", "score", "baseline", "oracle", "curve"):
            if recorded[key] != actual[key]:
                raise ValueError(f"Grid changed at {key}: {actual}")
        instance = Inputs(**base["constants"], **{k: actual[k] for k in base["axes"]})
        for field in ("score", "oracle"):
            optimum = cents(finite_score(instance, oracle=field == "oracle"))
            if actual[field] != optimum:
                raise ValueError(f"Finite search disagrees on {field}: {actual}")
    print(f"Cross-checked {len(candidate['rows'])} plans and perfect-information bounds.")


if __name__ == "__main__":
    check(Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "examples/grid.json")
