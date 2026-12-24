import json
import random
import unittest
from dataclasses import replace
from itertools import product
from pathlib import Path

from commitment_lab import Inputs, generate, solve, summarize, weighted_cvar
from commitment_lab.audit import audit, finite_score
from commitment_lab.model import replay

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"


class ScenarioTests(unittest.TestCase):
    def test_marginals_and_delayed_receipts(self):
        p = Inputs()
        leaves = generate(p)
        self.assertEqual(len(leaves), 9)
        self.assertAlmostEqual(sum(s.probability for s in leaves), 1)
        self.assertAlmostEqual(sum(s.probability * s.demand for s in leaves), p.demand)
        self.assertAlmostEqual(sum(s.probability for s in leaves if s.received == 0), p.late)
        observed = sum(s.probability for s in leaves if s.confirmed)
        self.assertAlmostEqual(observed, (1 - p.late) * p.confirmation)
        self.assertEqual(len({s.observation() for s in leaves}), 6)

    def test_zero_probability_branches_are_pruned(self):
        for late in [0, 1]:
            with self.subTest(late=late):
                leaves = generate(Inputs(late=late, confirmation=1))
                self.assertEqual(len(leaves), 3)
                self.assertTrue(all(s.probability > 0 for s in leaves))

    def test_fractional_cutoff(self):
        # Worst 10% includes all 3% at $100 and only 7% at $20.
        costs, probabilities = [100, 20, 1], [0.03, 0.10, 0.87]
        self.assertAlmostEqual(weighted_cvar(costs, probabilities, 0.9), 44)
        self.assertAlmostEqual(weighted_cvar(costs, probabilities, 0), 5.87)
        self.assertAlmostEqual(weighted_cvar(costs, probabilities, 0.99), 100)

    def test_invalid_distributions(self):
        for costs, weights, alpha in [([1], [1], 1), ([1], [0.7], 0.5),
                                      ([9], [1, 0], 0.5), ([1, 2], [-1, 2], 0.5),
                                      ([float("nan")], [1], 0.5)]:
            with self.assertRaises(ValueError):
                weighted_cvar(costs, weights, alpha)

    def test_bad_inputs(self):
        for bad in [dict(late=1.1), dict(risk=-1), dict(alpha=1),
                    dict(regular_cost=float("nan")), dict(demand=True), dict(pack=0),
                    dict(confirmation=float("inf")), dict(max_rush=1.4)]:
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                Inputs(**bad)

    def test_regular_and_rush_limits(self):
        p = Inputs()
        with self.assertRaises(ValueError):
            solve(p, fixed_cases=p.max_regular + 1)
        with self.assertRaises(ValueError):
            replay(p, 1, {s.observation(): 5 for s in generate(p)})
        with self.assertRaises(ValueError):
            replay(p, 1, {s.observation(True): 1 for s in generate(p)})


class DecisionTests(unittest.TestCase):
    def test_common_information_implies_common_rush_action(self):
        p = Inputs(risk=0.5)
        plan = solve(p)
        pending = [o for o in plan.outcomes if not o.leaf.confirmed and o.leaf.demand == 123]
        self.assertEqual({o.leaf.received for o in pending}, {48, 0})
        self.assertEqual({o.rush for o in pending}, {2})
        self.assertEqual({o.surplus for o in pending}, {45, 0})
        self.assertEqual({o.shortage for o in pending}, {0, 3})

    def test_inventory_conservation(self):
        p = Inputs()
        plan = solve(p)
        for o in plan.outcomes:
            supply = p.opening + o.leaf.received + (plan.cases + o.rush) * p.pack
            self.assertEqual(supply + o.shortage, o.leaf.demand + o.surplus)
            self.assertEqual(o.shortage * o.surplus, 0)

    def test_against_independent_optimizer(self):
        rng = random.Random(1234)
        for _ in range(14):
            p = Inputs(demand=rng.randint(27, 145), late=rng.random(), risk=rng.random(),
                       alpha=rng.choice([0, 0.5, 0.9, 0.95]), confirmation=rng.random(),
                       pack=rng.randint(5, 17), max_regular=rng.randint(0, 10),
                       max_rush=rng.randint(0, 4), inbound=rng.randrange(12, 55))
            with self.subTest(p=p):
                for record in audit(p).values():
                    self.assertLess(record["absolute_error"], 1e-5)

    def test_brute_force_for_tiny_problem(self):
        p = Inputs(demand=17, opening=0, pack=9, max_regular=2, max_rush=1, inbound=13)
        signals = sorted({s.observation() for s in generate(p)})
        best = min(replay(p, q, dict(zip(signals, r))).score
                   for q in range(3) for r in product(range(2), repeat=len(signals)))
        self.assertAlmostEqual(solve(p).score, best)
        self.assertAlmostEqual(finite_score(p), best)

    def test_oracle_dominance_and_fair_baseline(self):
        p = Inputs(risk=0.5)
        results = summarize(p, curve=True)
        chosen, baseline, oracle = (results[k] for k in ("chosen", "baseline", "oracle"))
        self.assertEqual(p.baseline_cases(), 5)
        self.assertEqual(chosen["cases"], 7)
        self.assertAlmostEqual(chosen["score"], 300.9795)
        self.assertAlmostEqual(baseline["score"], 310.284)
        self.assertAlmostEqual(oracle["score"], 274.98)
        self.assertLess(oracle["score"], chosen["score"])
        self.assertLess(chosen["score"], baseline["score"])
        self.assertAlmostEqual(chosen["score"], min(score for _, score in results["curve"]))

    def test_full_confirmation_closes_information_gap(self):
        for p in [Inputs(confirmation=1), Inputs(late=1), Inputs(late=0),
                  Inputs(inbound=0), Inputs(max_rush=0)]:
            with self.subTest(p=p):
                self.assertAlmostEqual(solve(p).score, solve(p, oracle=True).score, places=5)

    def test_tail_only_and_mean_only(self):
        p = Inputs(risk=0)
        self.assertAlmostEqual(solve(p).mean, solve(p).score)
        for alpha in (0, 0.9, 0.99):
            tail = replace(p, risk=1, alpha=alpha)
            self.assertAlmostEqual(solve(tail).tail, finite_score(tail), places=5)

    def test_grid_is_complete_and_consistent(self):
        data = json.loads((EXAMPLES / "grid.json").read_text())
        axes = data["axes"]
        self.assertEqual(len(data["rows"]), 64)
        self.assertEqual({(r["demand"], r["late"], r["risk"]) for r in data["rows"]},
                         set(product(axes["demand"], axes["late"], axes["risk"])))
        for row in data["rows"]:
            self.assertEqual(row["cases"] * data["pack"], row["units"])
            self.assertLessEqual(row["oracle"], row["score"])
            self.assertLessEqual(row["score"], row["baseline"])
            self.assertAlmostEqual(row["score"], min(c for _, c in row["curve"]))
            self.assertEqual(row["score"], dict(row["curve"])[row["cases"]])
            self.assertEqual(row["baseline"], dict(row["curve"])[row["baselineCases"]])
            self.assertAlmostEqual(row["score"], row["mean"] * (1 - row["risk"])
                                   + row["tail"] * row["risk"], delta=0.011)


if __name__ == "__main__":
    unittest.main()
