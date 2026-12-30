# counterfactual-tempo-backtest Specification

## Purpose

Generates counterfactual RTE 2026 red-day pseudo-labels across historical winters (2017–2026), implements the reference Python RTE 2026 + AR(1) Monte Carlo probability engine, evaluates probabilistic performance (including out-of-time winter 2026–2027 and V1 comparison), and exports golden parity vectors for mobile testing.

## Requirements

### Requirement: Counterfactual 2026-rule pseudo-label replay on 2017-2026 winters
The backtest engine SHALL replay the deterministic RTE 2026 selection algorithm sequentially across each historical winter (2017–2018 through 2025–2026) using realized daily `peak_residual_load_mw` (normalized or matched to the 2026–2027 threshold scale), guide-curve threshold adjustments, monthly cumulative tunnels, and calendar exclusions to produce counterfactual `is_red_day_2026` labels.

#### Scenario: Counterfactual winter respects all RTE 2026 invariants
- **WHEN** counterfactual replay completes on any complete historical winter between 2017–2018 and 2025–2026
- **THEN** total selected counterfactual red days equal `22`, cumulative end-of-December count equals `6`, no streak exceeds `5` consecutive red days, and no weekend, French public holiday, Dec 24, or Dec 31 is selected

### Requirement: Reference AR(1) Monte Carlo multi-day probability simulation
Given a reference date `J`, current season red-day state, and 5 ONNX point predictions $\hat{y}_{J+1..\,J+5}$ in MW, the reference simulator SHALL draw $N \ge 1000$ correlated AR(1) residual trajectories using $\sigma(1..5)$ and $\rho$, step each trajectory sequentially through Layer 0 rules and adjusted RTE thresholds while updating simulated stock day-by-day, and output `P(Jour Rouge)` for `J+1..J+5`.

#### Scenario: Cannibalization and stock depletion across consecutive cold days
- **WHEN** only `1` red day remains in the monthly or annual quota and both `J+1` and `J+2` have high predicted MW peaks
- **THEN** the sum of simulated `P(Jour Rouge)` across the remaining days in that window does not exceed `1.0` (up to Monte Carlo sampling precision)

#### Scenario: Forced end-of-month tunnel clearing
- **WHEN** the number of remaining eligible workdays in a month equals the remaining red days required to reach that month's minimum cumulative tunnel (e.g., reaching `6` by Dec 30)
- **THEN** the engine assigns `P(Jour Rouge) = 1.0` to each of those remaining eligible workdays regardless of predicted MW

### Requirement: Probabilistic backtest, out-of-time 2026-2027 evaluation, and V1 benchmark
The evaluation suite SHALL compute Brier Score, reliability/calibration curves, PR-AUC, and F1/F2 by forecast horizon $h \in \{1..5\}$ using Leave-One-Winter-Out OOF predictions on counterfactual winters 2017–2026 and out-of-time predictions on winter 2026–2027, and SHALL benchmark V2 against the V1 ONNX classifier on a shared evaluation slice.

#### Scenario: Out-of-time evaluation on winter 2026-2027
- **WHEN** evaluating winter 2026–2027 (never used to fit the out-of-time benchmark model)
- **THEN** the backtest compares V2 `P(Jour Rouge)` and V1 ONNX probabilities against official observed 2026–2027 Tempo red days using identical PR-AUC, Brier Score, and F1/F2 metrics

### Requirement: Cross-language golden test vector export
The Python reference engine SHALL export deterministic golden test fixtures (`data/reference/mc_golden_vectors.json`) covering normal days, calendar exclusions, 5-day streak caps, forced end-of-month clearing, and seeded AR(1) Monte Carlo trajectories so the TypeScript engine can assert exact parity.

#### Scenario: Deterministic seeded trajectory fixture generation
- **WHEN** the golden fixture generator runs with a fixed PRNG algorithm and seed
- **THEN** it writes input states, ONNX MW predictions, and expected `P(Jour Rouge)` vectors for `J+1..J+5` to `data/reference/mc_golden_vectors.json`
