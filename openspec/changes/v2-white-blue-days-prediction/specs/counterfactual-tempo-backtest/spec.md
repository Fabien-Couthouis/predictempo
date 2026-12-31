# Spec Delta

## ADDED Requirements

### Requirement: Coupled 3-color counterfactual replay on 2017-2026 full seasons
The backtest engine SHALL replay the coupled RTE 2026–2027 Red (PP) and White selection rules sequentially across each complete historical Tempo season (September 1 – August 31, 2017–2018 through 2025–2026) using realized `peak_residual_load_mw` and `mean_residual_load_6h6h_mw` to produce counterfactual 3-color labels (`BLUE`, `WHITE`, `RED`).

#### Scenario: Coupled full-season counterfactual invariants
- **WHEN** coupled counterfactual replay completes on any full historical Tempo season (2017–2018 through 2025–2026)
- **THEN** total counterfactual Red days equal `22`, total counterfactual White days equal `43`, no Sunday is White or Red, no Red day occurs outside eligible Nov–Mar workdays, and Red decisions take strict precedence over White decisions while decrementing the shared 65-day combined stock

### Requirement: Reference bivariate 3-state AR(1) Monte Carlo simulation
Given a reference date `J`, season state (`season_red_stock`, `season_white_stock`, `consecutive_red_days`, optional `known_tomorrow_color`), and 5-day `peak` and `mean_6h6h` MW forecasts, the simulator SHALL draw $N \ge 1000$ correlated bivariate AR(1) trajectories using $\sigma_{\text{peak}}(1..5)$, $\sigma_{\text{mean}}(1..5)$, temporal persistence, and $\rho_{\text{peak,mean}}$, propagate coupled stocks, and output `P(Blue)`, `P(White)`, and `P(Red)` summing to `1.0`.

#### Scenario: Probabilities sum to 1.0 and respect Sunday and quota invariants
- **WHEN** simulating `J+1..J+5` across mixed weekdays, Saturdays, Sundays, and public holidays
- **THEN** for every horizon `h`, `P(Blue)[h] + P(White)[h] + P(Red)[h] == 1.0` within floating-point precision
- **AND** any Sunday receives `P(Blue) = 1.0`, `P(White) = 0.0`, `P(Red) = 0.0`
- **AND** when `season_white_stock == 43` with Red stock still remaining, borderline Red workdays receive `P(White) = 0.0` and `P(Blue) + P(Red) == 1.0`

#### Scenario: Combined stock coupling across consecutive days
- **WHEN** a simulated trajectory draws a Red or White day on `J+1`
- **THEN** `s_rem` decreases by `1` for `J+2..J+5`, raising `seuil_blanc` by `+375` MW on subsequent days in that trajectory

### Requirement: Three-color probabilistic backtest and Precision/Recall threshold sweep
The evaluation suite SHALL compute multi-class Brier Score, per-color PR-AUC, and 3x3 confusion matrices on Leave-One-Season-Out OOF full-year predictions (2017–2026) and out-of-time 2026–2027 observations (including Sep–Dec 2026 White/Blue actuals), and SHALL emit Precision, Recall, and alert-rate sweep tables over probability thresholds `0.05..0.85` (step `0.05`) for both Red and White, reported overall and segmented by `J+1..J+2` vs `J+3..J+5`.

#### Scenario: Precision/Recall threshold sweep output for operating point selection
- **WHEN** running the 3-color backtest sweep on OOF predictions
- **THEN** the suite outputs a structured table listing `threshold`, `precision`, `recall`, `f1`, `f2`, and predicted alert rate (days/season) for every grid point in `0.05..0.85` across overall, `J+1..J+2`, and `J+3..J+5` slices

## MODIFIED Requirements

### Requirement: Cross-language golden test vector export
The Python reference engine SHALL export deterministic golden test fixtures (`data/reference/mc_golden_vectors.json`) covering normal days, calendar exclusions, 5-day streak caps, forced end-of-month clearing, and seeded AR(1) Monte Carlo trajectories — including bivariate 3-color (`BLUE`, `WHITE`, `RED`) cases covering Sundays, Saturdays, non-Sunday public holidays, White quota exhaustion prior to Red exhaustion, end-of-season `Vidage`, official tomorrow Blue/White/Red overrides, and borderline Red/White coupling — so the TypeScript engine can assert exact parity.

#### Scenario: Deterministic seeded trajectory fixture generation
- **WHEN** the golden fixture generator runs with a fixed PRNG algorithm and seed
- **THEN** it writes input states, ONNX MW predictions (`peak` and `mean_6h6h`), and expected `P(Blue)`, `P(White)`, and `P(Red)` vectors for `J+1..J+5` to `data/reference/mc_golden_vectors.json`
