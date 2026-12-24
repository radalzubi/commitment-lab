# Commitment Lab

**A shipment arrives at 8:55. Its receipt posts at 9:15. What can a buyer safely order at 9:00?**

A purchasing simulation can know something the buyer cannot. This project measures how much that timing error can change a recommendation. A two-stage integer program chooses whole cases, a second implementation checks the optimum, and every result can be traced to individual demand and delivery outcomes.

This is a standalone portfolio study with synthetic inputs. All dollar amounts describe modeled costs. No customer records, proprietary systems or observed business results are included.

[Inspect the model](commitment_lab/model.py) · [Read the independent check](commitment_lab/audit.py) · [See every outcome](examples/plan.json) · [Inspect the 64-setting explorer data](examples/grid.json)

## One decision in numbers

The [sample distributor](examples/distributor.json) has 12 units on hand, 48 in transit and mean demand of 96. There is a 30% chance the inbound order misses the cutoff. Only 60% of on-time orders have a posted receipt when rush purchasing closes.

The buyer weights expected cost and the average cost in the worst 10% of outcomes equally.

| Policy | Initial cases | Expected cost | Worst 10% average | Equal-weight score |
| --- | ---: | ---: | ---: | ---: |
| Order to the mean, then optimize rush orders | 5 | $233.27 | $387.30 | $310.28 |
| Optimize using available information | **7** | $256.66 | $345.30 | **$300.98** |
| Perfect receipt visibility at review | 6 | $222.21 | $327.75 | $274.98 |

The extra two cases increase expected cost by $23.39 and cut tail cost by $42.00. The strategy wins only under the chosen risk preference. The perfect-information score is a lower bound on this objective. Its $26.00 gap measures the modeled value of eliminating receipt uncertainty at review. It is not a prediction of cash savings.

The most revealing branch has 123 units of demand and a pending receipt. The buyer orders two rush cases in both possible worlds.

| Actual inbound at cutoff | What the buyer sees | Rush cases | Final position |
| --- | --- | ---: | --- |
| 48 units, confirmation delayed | Pending | 2 | 45 units left |
| 0 units, shipment late | Pending | 2 | 3 units short |

The same action leads to different outcomes because the shipment state is hidden. A policy that orders differently in these two rows would require information the buyer does not yet have.

## Run it

From this directory, using Python 3.12 and a virtual environment:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m commitment_lab solve --config examples/distributor.json --curve --out plan.json
python -m commitment_lab audit --config examples/distributor.json
python -m unittest discover -s tests -v
```

On Windows PowerShell, activate with `.venv\Scripts\Activate.ps1`. To install the command-line entry point, run `python -m pip install .` and substitute `commitment-lab` for `python -m commitment_lab`.

### Three experiments

```bash
# Fully visible receipts eliminate the oracle's informational advantage.
python -m commitment_lab solve --config examples/distributor.json --confirmation 1

# Put all weight on expectation. Compare cases and tail cost with the example.
python -m commitment_lab solve --config examples/distributor.json --risk 0

# Reproduce the data used by a static browser explorer, then verify it.
python -m commitment_lab grid --out regenerated.json
python scripts/check_grid.py regenerated.json
```

Explicit flags override the configuration file. Without a config, the risk weight defaults to 0.25. The worked example sets it to 0.50. Use `python -m commitment_lab solve --help` for available overrides. All fields in [the sample config](examples/distributor.json) are tunable. Costs are in dollars per unit, probabilities are fractions, and order caps are measured in cases.

## Timing and information

1. **Commit.** Choose one regular order of up to 16 cases before seeing demand or shipment status. The case pack is 12 units.
2. **Review.** Firm demand is now visible. The receipt is confirmed or pending. Choose up to four additional rush cases. Regular and rush orders both arrive by fulfillment.
3. **Settle.** Charge the buyer for the two new orders, unmet demand and surplus. The existing inbound shipment has already been purchased, so its acquisition cost is sunk.

Demand is the center value plus or minus a spread equal to 28% of the center, rounded to whole units with a minimum spread of one. The three probabilities are 25%, 50%, 25%. Demand is independent of shipping. For each demand level, three shipping branches have probabilities

| Branch | Probability | Signal |
| --- | ---: | --- |
| Arrived and posted | $(1-p)f$ | Confirmed |
| Arrived but unposted | $(1-p)(1-f)$ | Pending |
| Late | $p$ | Pending |

Here $p$ denotes the late probability and $f$ the conditional confirmation rate. In the sample, the conditional probability of a late shipment given a pending receipt is $0.30/(0.30+0.70\times0.40) \approx 51.72\%$. Treating every pending order as missing is also an error.

## Model

Let $q$ be the regular case count, $r_{g(s)}$ the rush case count shared by every scenario with the same visible history, $K$ the case pack, $I$ opening units, $Y_s$ the actual inbound units and $D_s$ demand. Each scenario has nonnegative shortages $u_s$ and surplus $v_s$.

```math
I + Y_s + K(q+r_{g(s)}) + u_s - v_s = D_s
```

```math
C_s = K(c_q q + c_r r_{g(s)}) + c_u u_s + c_v v_s
```

The ordinary history key is **(firm demand, receipt posted)**. A separate oracle run uses **(firm demand, actual receipt)**. A single variable per history enforces nonanticipativity directly. In either run the initial order is shared across the entire tree.

The objective blends expected loss and conditional value at risk. With weight $\lambda$, confidence $\alpha$, scenario mass $\pi_s$, threshold $\eta$ and excess $z_s$, solve

```math
\min\quad (1-\lambda)\sum_s\pi_s C_s
+\lambda\left(\eta+\frac{1}{1-\alpha}\sum_s\pi_s z_s\right)
\quad\text{subject to}\quad z_s\geq C_s-\eta,\quad z_s\geq 0.
```

All costs are nonnegative, so the threshold may be restricted to nonnegative values. At a risk weight of one, a second optimization minimizes mean cost among tail-optimal solutions within a small numerical tolerance. HiGHS solves the MILP through SciPy.

The baseline fixes only the first order to the rounded-up expected demand gap after expected inbound and opening stock, clipped to feasible bounds. The same risk objective and information rules optimize its rush orders. The cost curve repeats that calculation for every feasible initial quantity. With static scenario probabilities, this is a precommitted policy. Reoptimizing tail risk separately after each observation would solve a different problem.

## How the answer is checked

- **Replay.** Recompute inventory, scenario costs and weighted tail loss from integer actions. Sort losses and split the probability mass of the cutoff scenario. Compare with the MILP objective.
- **Independent finite search.** For a fixed first order and threshold, rush decisions separate by visible history. Search the finite set of attainable losses as thresholds, since one optimal threshold is an atom of the finite loss distribution. This check shares the synthetic scenario generator but uses neither the LP constraints nor the replay routine.
- **Invariants.** With the same inputs, the oracle score cannot exceed the planned score, which cannot exceed the baseline score. Full receipt visibility must close the oracle gap. The tests also compare against brute force on a tiny instance and use seeded parameter sweeps.
- **Reproduction.** The grid checker compares cost curves with the saved fixture and checks all 64 planned scores and 64 perfect-information scores by independent search. Grid costs are rounded to cents for display. Raw JSON plans retain floating-point precision.

## Boundaries

The experiment models one product, one purchasing review and exogenous uncertainty. It assumes firm demand is known at review, the supplier never posts a false confirmation, and there is no substitution across products. Pending can include both unposted and missing shipments. A live deployment would require estimated joint demand and lead-time distributions, actual confirmation timestamps, and an out-of-sample comparison with historical buyer decisions. The finite audit is intended for small instances.

## Source map

| File | Responsibility |
| --- | --- |
| [model.py](commitment_lab/model.py) | Scenario tree, MILP, cost replay and bounded comparisons |
| [audit.py](commitment_lab/audit.py) | Solver-independent search on small instances |
| [grid.py](commitment_lab/grid.py) | Export the 64-setting grid of 17-point curves |
| [test_model.py](tests/test_model.py) | Behavioral tests and mathematical invariants |
| [check_grid.py](scripts/check_grid.py) | Cross-check precomputed scores |
