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
The TypeScript decision engine SHALL simulate `1000` correlated 5-day residual load trajectories using $\sigma(1..5)$ and $\rho$ from `model_config_v2.json` (supporting an optional PRNG seed for deterministic testing), compare each eligible day's simulated load against `seuil_ajuste(date, simulatedStock)` from `thresholds_2026_2027.json` while dynamically updating `simulatedStock` and consecutive streaks along each trajectory, and return `P(Jour Rouge)`, `deterministicLayer0` flags (true only when `0%` or `100%` is fixed without threshold evaluation), and `decisionReasons` for `J+1..J+5`.

#### Scenario: Cross-language parity against Python golden test vectors
- **WHEN** running the TypeScript engine with the fixed seed and inputs from `mc_golden_vectors.json`
- **THEN** output `P(Jour Rouge)` values for `J+1..J+5` match the Python reference probabilities within `1e-6`

### Requirement: Six-day UI display with true red-day probability
`RedDaysWidget` SHALL display 6 days (`Aujourd'hui` plus `J+1..J+5`), render official Tempo colors (`BLUE`, `WHITE`, `RED`) with a right-aligned `checkmark-circle` icon on every confirmed day (`Aujourd'hui`, published `J+1`, and days fixed by a deterministic Layer 0 rule), render 3-tier predicted risk colors (soft green for `P(Jour Rouge) < 0.20`, rose for `0.20 <= P(Jour Rouge) < 0.55`, red for `P(Jour Rouge) >= 0.55`) without a `Certain` badge on cards at rest, and support tap-to-expand progressive disclosure showing true `P(Jour Rouge)` (`0.0%` to `100.0%`) plus either `Pic prévu : X,X GW · Seuil ~Y,Y GW` (when model/threshold-driven) or the explicit French deterministic/official reason (without a misleading GW threshold).

#### Scenario: Low red-day probability displayed on non-red predicted day
- **WHEN** `J+2` is model/threshold-driven with `P(Jour Rouge) = 0.08` (`< 0.20`) and the user taps `J+2`
- **THEN** the card renders in soft green styling with no checkmark icon, expands to display `8.0%` (not `92.0%`) and `Pic prévu : X,X GW · Seuil ~Y,Y GW`, and collapses on a second tap

#### Scenario: Moderate and high risk predicted days
- **WHEN** `J+3` has `P(Jour Rouge) = 0.38` (`0.20 <= p < 0.55`) and `J+4` has `P(Jour Rouge) = 0.74` (`p >= 0.55`)
- **THEN** `J+3` renders in rose styling and `J+4` renders in red styling

#### Scenario: Deterministic Layer 0 or official RTE day progressive disclosure
- **WHEN** a day is fixed by official RTE (with `checkmark-circle` icon) or a Layer 0 deterministic rule such as weekend/holiday/24–31 déc./quota/5-day streak/forced clearing and the user taps the card
- **THEN** the expanded card displays the explicit French reason (e.g., `Couleur officielle RTE`, `Week-end non éligible`, `Apurement forcé de fin de mois`) rather than a GW threshold
