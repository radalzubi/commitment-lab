"""Run with python -m commitment_lab --help."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from .audit import audit
from .grid import grid
from .model import Inputs, summarize


def main(argv=None):
    cli = argparse.ArgumentParser(prog="commitment-lab", description="Plan a case order with delayed receipts.")
    modes = cli.add_subparsers(dest="mode", required=True)
    for name, label in [("solve", "Output the selected policy and two comparisons"),
                        ("audit", "Check the MILP by a separate finite search"),
                        ("grid", "Export all 64 demo settings and their cost curves")]:
        parser = modes.add_parser(name, help=label)
        parser.add_argument("--out", type=Path, help="Write JSON here instead of stdout")
        if name == "grid":
            continue
        parser.add_argument("--config", type=Path, help="JSON file of Inputs overrides")
        parser.add_argument("--demand", type=int, help="Mean demand, in units")
        parser.add_argument("--late", type=float, help="Probability of a late inbound shipment")
        parser.add_argument("--risk", type=float, help="Weight given to the tail cost")
        parser.add_argument("--confirmation", type=float,
                            help="Chance an on-time shipment is confirmed by review")
        if name == "solve":
            parser.add_argument("--curve", action="store_true",
                                help="Reoptimize each feasible initial order quantity")
    args = cli.parse_args(argv)
    try:
        if args.mode == "grid":
            if args.out and args.out.is_dir():
                cli.error("Choose a file for --out")
            result = grid()
            text = json.dumps(result, separators=(",", ":"), allow_nan=False)
        else:
            if args.config and args.out and args.config.resolve() == args.out.resolve():
                cli.error("--out must not overwrite the config")
            params = json.loads(args.config.read_text(encoding="utf-8")) if args.config else {}
            if not isinstance(params, dict):
                cli.error("Expected a JSON object in --config")
            params.update({k: getattr(args, k) for k in ("demand", "late", "risk", "confirmation")
                           if getattr(args, k) is not None})
            scenario = Inputs(**params)
            result = (audit(scenario) if args.mode == "audit"
                      else summarize(scenario, curve=args.curve))
            text = json.dumps(result, indent=2, allow_nan=False)
        if args.out:
            args.out.write_text(text + "\n", encoding="utf-8")
        else:
            print(text)
    except (OSError, ValueError, TypeError, ArithmeticError, RuntimeError) as exc:
        cli.error(str(exc))


if __name__ == "__main__":
    main()
