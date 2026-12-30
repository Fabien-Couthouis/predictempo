# Spec Delta

## Purpose

Combines deterministic RTE 2026 rules (Layer 0), local ONNX `peak_residual_load_mw` inference (Layer 1), and 1,000-trajectory AR(1) Monte Carlo stock simulation (Layer 2) in TypeScript to surface calibrated 5-day `P(Jour Rouge)` predictions in the mobile UI.

## ADDED Requirements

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
The ONNX prediction service SHALL load the bundled V2 regression `.onnx` model and `model_config_v2.json`, assemble `float32` feature tensors in the exact schema order for `J+1..J+5`, and execute `onnxruntime-react-native` CPU inference to obtain 5 predicted `peak_residual_load_mw` values.

#### Scenario: Feature schema validation against model_config_v2.json
- **WHEN** preparing ONNX input tensors for 5 forecast days
- **THEN** every input name in `session.inputNames` is populated with a `[5, 1]` `float32` tensor containing finite values with zero `NaN`s

### Requirement: Layer 2 AR(1) Monte Carlo trajectory and stock simulation
The TypeScript decision engine SHALL simulate `1000` correlated 5-day residual load trajectories using $\sigma(1..5)$ and $\rho$ from `model_config_v2.json` (supporting an optional PRNG seed for deterministic testing), compare each eligible day's simulated load against `seuil_ajuste(date, simulatedStock)` from `thresholds_2026_2027.json` while dynamically updating `simulatedStock` and consecutive streaks along each trajectory, and return `P(Jour Rouge)` for `J+1..J+5`.

#### Scenario: Cross-language parity against Python golden test vectors
- **WHEN** running the TypeScript engine with the fixed seed and inputs from `mc_golden_vectors.json`
- **THEN** output `P(Jour Rouge)` values for `J+1..J+5` match the Python reference probabilities within `1e-6`

### Requirement: Six-day UI display with true red-day probability
`RedDaysWidget` SHALL display 6 days (`Aujourd'hui` plus `J+1..J+5`), assign square colors from official Tempo colors when known or by comparing `P(Jour Rouge)` against the configured V2 decision threshold when predicted, and display true `P(Jour Rouge)` (from `0.0%` to `100.0%`) on interaction rather than `P(predicted class)`.

#### Scenario: Low red-day probability displayed on non-red predicted day
- **WHEN** `J+2` has `P(Jour Rouge) = 0.08` (below the red decision threshold) and the user presses `J+2`
- **THEN** the widget renders `J+2` as non-red (`BLUE_OR_WHITE`) and displays `8.0%` (the probability of a red day, not `92.0%`)
