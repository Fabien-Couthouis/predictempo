# peak-residual-load-modeling Specification

## Purpose

Trains, validates, and exports a single physical LightGBM regression model predicting daily `peak_residual_load_mw` with train/serve-aligned features, Leave-One-Winter-Out temporal cross-validation, calibrated horizon forecast uncertainty $\sigma(h)$, and single-output ONNX parity.

## Requirements

### Requirement: Train-serve aligned physical feature engineering
The feature pipeline SHALL encode `day_of_year` via cyclical $\sin(2\pi \cdot d / 365.25)$ and $\cos(2\pi \cdot d / 365.25)$ transforms inside the ONNX-exportable preprocessor, include `dayofweek`, French school holiday and bridge-day indicators, `installed_wind_capacity_mw`, seasonal trend/offset, peak-hour temperatures (08:00–10:00, 18:00–20:00), `J-1..J-3` thermal inertia, and peak-hour `wind_speed_100m`, and SHALL exclude `is_week_day` and `red_days_last_week`.

#### Scenario: Cyclical day-of-year continuity across calendar year boundary
- **WHEN** transforming December 31 and January 1 through `SinCosTransformer`
- **THEN** the resulting `(sin, cos)` vectors are adjacent on the unit circle using period `365.25` rather than jumping discontinuously as month integers

#### Scenario: Removal of legacy regulatory and leaking features
- **WHEN** inspecting the training feature matrix `X`
- **THEN** neither `is_week_day` nor `red_days_last_week` nor any historical Tempo color column is present in `X`

### Requirement: Leave-One-Winter-Out temporal cross-validation
Model selection and out-of-fold evaluation SHALL partition eligible winter workdays (`is_eligible_red_day = true`) using `GroupKFold` grouped by Tempo winter season (November 1 of year $Y$ through March 31 of year $Y+1$), never splitting days from the same winter across training and validation folds.

#### Scenario: Zero intra-winter leakage across CV folds
- **WHEN** generating cross-validation splits for winters 2017–2018 through 2025–2026
- **THEN** every validation fold contains exclusively rows from held-out winter season(s) absent from the corresponding training fold
- **AND** reports overall MAE/RMSE in MW as well as top-decile (`>= P90` actual `peak_residual_load_mw`) MAE/RMSE and bias

### Requirement: Multi-horizon error standard deviation calibration
The modeling pipeline SHALL estimate and export horizon-specific prediction error standard deviations $\sigma(h)$ in MW for horizons $h \in \{1, 2, 3, 4, 5\}$ together with an AR(1) day-to-day error correlation coefficient $\rho \in [0, 1)$ by combining Leave-One-Winter-Out OOF model residuals with horizon-dependent NWP weather degradation.

#### Scenario: Monotonic horizon uncertainty profile
- **WHEN** `model_config_v2.json` is generated after OOF residual calibration
- **THEN** $\sigma(h)$ is positive and non-decreasing with horizon ($\sigma(1) \le \sigma(2) \le \dots \le \sigma(5)$) and $\rho$ lies strictly within $[0, 1)$

### Requirement: Simplified single-output ONNX regression export and parity
The export pipeline SHALL convert `Pipeline([SinCosTransformer, LGBMRegressor])` directly to ONNX without classification calibration or label-threshold graph surgery, optimize the graph with `onnxslim`, verify numerical parity against scikit-learn using `onnxruntime`, and emit `model_config_v2.json` documenting the exact ordered input schema.

#### Scenario: Numerical parity between scikit-learn and onnxruntime
- **WHEN** running `onnxruntime.InferenceSession` on `float32` test inputs across all eligible winter rows
- **THEN** the ONNX model exposes a single `float32` MW prediction output matching `pipeline.predict(X)` within `atol=1.0` MW (`rtol=1e-4`)
