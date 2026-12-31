# hybrid-tempo-decision-engine Specification
## Purpose

Combines deterministic RTE 2026 rules (Layer 0), local ONNX `peak_residual_load_mw` inference (Layer 1), and 1,000-trajectory AR(1) Monte Carlo stock simulation (Layer 2) in TypeScript to surface calibrated 5-day `P(Jour Rouge)` predictions in the mobile UI.

## Requirements

### Requirement: Layer 0 calendar exclusions and quota ceilings
The TypeScript decision engine SHALL enforce `P(Jour Rouge) = 0.0` for dates outside Nov 1–Mar 31, weekends, French public holidays, December 24, December 31, days where monthly or annual red-day ceilings are exhausted, and workdays immediately following 5 consecutive red days.

#### Scenario: Fifth consecutive red day blocks sixth day
- **WHEN** Monday through Friday (`J-4..J`) are all red days or a trajectory accumulates 5 consecutive red days
- **THEN** the immediately following workday receives `P(Jour Rouge) = 0.0`

#### Scenario: December 24, December 31, and exhausted December quota
- **WHEN** evaluating horizons spanning late December or after `6` cumulative red days have already been consumed by December
- **THEN** December 24, December 31, and any remaining December days after the `6`-day ceiling receive `P(Jour Rouge) = 0.0`

### Requirement: Layer 0 official tomorrow override and forced monthly clearing
The TypeScript decision engine SHALL enforce deterministic `1.0` or `0.0` on `J+1` when tomorrow's official Tempo color is published, and SHALL enforce `P(Jour Rouge) = 1.0` when remaining eligible workdays in a month equal the remaining red days needed to reach that month's minimum tunnel.

#### Scenario: Official tomorrow color overrides J+1 and updates J+2..J+5 stock
- **WHEN** `tomorrowColor` is published as `TempoColor.RED` (or `BLUE`/`WHITE`)
- **THEN** `J+1` receives `P(Jour Rouge) = 1.0` (or `0.0`) and `J+2..J+5` trajectories start from the updated post-`J+1` stock and streak

#### Scenario: Forced clearing at month end
- **WHEN** `4` cumulative red days have been used by December 28 and only `2` eligible December workdays remain (`Dec 29` and `Dec 30`, since `Dec 31` is excluded)
- **THEN** both `Dec 29` and `Dec 30` receive `P(Jour Rouge) = 1.0`

### Requirement: Layer 1 local ONNX peak residual load inference
The ONNX prediction service SHALL load the bundled tuned 21-feature V2 regression `.onnx` model and `model_config_v2.json`, assemble 21 `float32` feature tensors in the exact schema order (`6` calendar/structural + `15` national weighted weather/inertia aggregates derived from all `11` cities in `cities.json`) for `J+1..J+5`, and execute `onnxruntime-react-native` CPU inference to obtain 5 predicted `peak_residual_load_mw` values.

#### Scenario: Feature schema validation against model_config_v2.json
- **WHEN** preparing ONNX input tensors for 5 forecast days
- **THEN** every one of the 21 input names in `session.inputNames` / `model_config_v2.json["feature_columns"]` is populated with a `[5, 1]` `float32` tensor containing finite values with zero `NaN`s and zero per-city tensor keys

### Requirement: Layer 2 AR(1) Monte Carlo trajectory and stock simulation
The TypeScript decision engine SHALL simulate `1000` correlated bivariate 5-day trajectories using $\sigma_{\text{peak}}(1..5)$, $\sigma_{\text{mean}}(1..5)$, temporal persistence $\rho_{\text{peak}}$, $\rho_{\text{mean}}$, and cross-target correlation $\rho_{\text{peak,mean}}$ from `model_config_v2.json` and `model_config_white.json` (with an optional PRNG seed for deterministic testing), evaluate Red precedence against `seuil_ajuste(date, simulatedRedStock)` and White eligibility against `seuil_blanc(j, simulatedRemainingCombinedStock)` from `thresholds_2026_2027.json` while updating `(simulatedRedStock, simulatedWhiteStock, simulatedRedStreak)` dynamically along each trajectory, and return `probabilitiesBlue`, `probabilitiesWhite`, `probabilitiesRed` (summing to `1.0`), `deterministicLayer0` flags (true only when a single color reaches `1.0` without threshold evaluation), and `decisionReasons` for `J+1..J+5`.

#### Scenario: Cross-language parity against Python golden test vectors
- **WHEN** running the TypeScript engine with the fixed seed and inputs from `mc_golden_vectors.json`
- **THEN** output `P(Blue)`, `P(White)`, and `P(Red)` vectors for `J+1..J+5` match the Python reference probabilities within `1e-6`

#### Scenario: Off-winter April-October forecasting runs White/Blue only
- **WHEN** running the simulation on a date between April 1 and October 31
- **THEN** every horizon receives `P(Red) = 0.0` while non-Sunday eligible days produce calibrated `P(White)` and `P(Blue)` summing to `1.0`

### Requirement: Six-day UI display with true red-day probability
`RedDaysWidget` SHALL display the header `"PredicTempo"` and 6 days (`Aujourd'hui` plus `J+1..J+5`), omit internal model version labels (such as `"V2"`) from the loading screen and all user-facing copy, render confirmed days (`Aujourd'hui`, published `J+1`, and Layer 0 deterministic days such as Sundays or exhausted quotas) in their confirmed Tempo color (`BLUE`, `WHITE`, `RED`) with a right-aligned `checkmark-circle` icon, render threshold-driven predicted days using config-driven thresholds (`red_moderate_threshold`, `red_high_threshold`, `white_decision_threshold`) across 4 clean card appearances (Blue, White, Pink/rose for moderate Red risk, and Red for high Red risk — replacing legacy soft green) without text badges at rest, and support tap-to-expand progressive disclosure displaying a 3-color proportional probability bar with exact percentages (`Bleu X% · Blanc Y% · Rouge Z%`) plus predicted MW vs threshold details or the explicit French deterministic/official reason.

#### Scenario: Loading screen omits internal model version
- **WHEN** the widget is fetching weather/Tempo data and computing predictions
- **THEN** the loading screen displays clean user-facing French text (e.g., `"Calcul des prévisions..."`) and does not mention `"V2"` or other internal version labels anywhere in the UI

#### Scenario: Low red-day probability displayed on non-red predicted day
- **WHEN** `J+2` has `P(Red) < red_moderate_threshold` with `P(White) = 0.72, P(Blue) = 0.25, P(Red) = 0.03` and `J+3` has `P(Blue) = 0.85, P(White) = 0.15, P(Red) = 0.00`
- **THEN** `J+2` renders with White card styling and `J+3` renders with Blue card styling (neither shows a checkmark icon or legacy soft-green styling)
- **AND** tapping `J+2` expands the 3-color proportional bar showing `Bleu 25% · Blanc 72% · Rouge 3%` alongside the predicted 6h–6h mean MW vs White threshold, and collapses on a second tap

#### Scenario: Moderate and high risk predicted days
- **WHEN** `J+3` has `red_moderate_threshold <= P(Red) < red_high_threshold` (e.g., `B 2% · Bl 68% · R 30%`, or `B 70% · Bl 0% · R 30%` after 43/43 Whites are spent) and `J+4` has `P(Red) >= red_high_threshold`
- **THEN** `J+3` renders in Pink (rose) styling and `J+4` renders in Red styling
- **AND** tapping `J+3` expands the 3-color proportional bar clearly showing whether the non-Red mass is White or Blue along with peak/mean MW vs thresholds

#### Scenario: Deterministic Layer 0 or official RTE day progressive disclosure
- **WHEN** a day is fixed by official RTE or a deterministic Layer 0 rule (e.g., Sunday = confirmed Blue, exhausted 43/43 White quota outside winter, forced clearing) and the user taps the card
- **THEN** the card displays the `checkmark-circle` icon and expands to show the explicit French reason (e.g., `Couleur officielle RTE`, `Dimanche (toujours bleu)`, `Quota blanc 43/43 atteint`, `Apurement forcé de fin de saison`) rather than a misleading MW threshold

### Requirement: Layer 0 White-day eligibility, quota ceilings, and forced clearing
The TypeScript decision engine SHALL enforce `P(Blue) = 1.0` on every Sunday year-round, enforce `P(White) = 0.0` once `43` seasonal White days have been consumed, enforce deterministic official `J+1` color propagation (`BLUE`, `WHITE`, or `RED`) into both Red and White stocks, and enforce forced White clearing (`Vidage`) when remaining non-Sunday days through August 31 are less than or equal to the remaining White quota.

#### Scenario: Sunday is deterministically Blue year-round
- **WHEN** evaluating any Sunday in September through August
- **THEN** the engine assigns `P(Blue) = 1.0`, `P(White) = 0.0`, `P(Red) = 0.0`, sets `deterministicLayer0 = true`, and reports the Sunday deterministic reason

#### Scenario: Exhausted White quota forces Blue on non-Red days
- **WHEN** `seasonWhiteDaysCount == 43` while Red quota still remains on an eligible winter workday
- **THEN** the engine assigns `P(White) = 0.0` and splits probability exclusively between `P(Red)` and `P(Blue)`

#### Scenario: Official tomorrow White day updates combined stock for J+2..J+5
- **WHEN** `tomorrowColor` is published as `TempoColor.WHITE`
- **THEN** `J+1` receives `P(White) = 1.0`, `P(Red) = 0.0`, `P(Blue) = 0.0`, and `J+2..J+5` trajectories start with `seasonWhiteDaysCount + 1` (raising subsequent `seuil_blanc` by `+375` MW) and `consecutiveRedDays = 0`

### Requirement: Layer 1 parallel ONNX 06:00-06:00 mean residual load inference
The ONNX prediction service SHALL load `lgbm_mean_residual_load_6h6h_v2.onnx` and `model_config_white.json` alongside the existing peak-load ONNX session, assemble finite `[5, 1]` `float32` tensors matching `model_config_white.json["feature_columns"]` (including `is_public_holiday`, `installed_solar_capacity_mw`, and 6h–6h solar/weather aggregates), and run both ONNX sessions in parallel to produce 5 `peak_residual_load_mw` and 5 `mean_residual_load_6h6h_mw` point forecasts.

#### Scenario: Parallel dual-model inference with schema validation
- **WHEN** computing 5-day forecasts on any date of the Tempo year (September 1 – August 31)
- **THEN** both ONNX sessions execute in parallel with zero missing or non-finite feature values and return 5 finite `predictedPeakMw` and 5 finite `predictedMean6h6hMw` values
