# mean-residual-load-modeling Specification

## Purpose

Trains, validates, calibrates, and exports a dedicated full-year physical regression model predicting daily 06:00–06:00 mean residual load (`mean_residual_load_6h6h_mw`) with solar irradiance, installed PV capacity, and bivariate residual uncertainty for Tempo White and Blue day prediction.

## Requirements

### Requirement: Train-serve aligned full-year solar and thermal feature engineering
The mean-load feature pipeline SHALL encode `day_of_year` cyclically with period `365.25` inside the ONNX graph, include `dayofweek`, `is_public_holiday`, French school holiday and bridge-day indicators, seasonal `installed_wind_capacity_mw` and `installed_solar_capacity_mw`, seasonal trend offset, 06:00–06:00 national temperature, wind, and `shortwave_radiation` solar aggregates, plus causal `J-1..J-3` thermal inertia, and SHALL exclude all historical Tempo color columns.

#### Scenario: Public holiday and solar inputs included without target leakage
- **WHEN** constructing the training feature matrix for `mean_residual_load_6h6h_mw` across all non-Sunday days
- **THEN** `is_public_holiday`, `installed_solar_capacity_mw`, and national weighted solar irradiance features are present as finite `float32` columns
- **AND** no historical Tempo color or regulatory stock column is present in the feature matrix

#### Scenario: Cyclical continuity across calendar year boundary
- **WHEN** transforming December 31 and January 1 through the cyclical day-of-year encoder
- **THEN** the encoded `(sin, cos)` coordinates are continuous across the year boundary using period `365.25`

### Requirement: Leave-One-Season-Out full-year temporal cross-validation
Model selection and out-of-fold evaluation for `mean_residual_load_6h6h_mw` SHALL partition all non-Sunday Tempo-year days (`is_eligible_white_day = true`, September 1 through August 31) using season-grouped cross-validation by Tempo season (`YYYY-(YYYY+1)`), never splitting days from the same Tempo season across training and validation folds.

#### Scenario: Zero intra-season leakage across full-year CV folds
- **WHEN** generating cross-validation splits for Tempo seasons 2017–2018 through 2025–2026
- **THEN** every validation fold contains exclusively rows from held-out Tempo season(s) absent from the training fold, including Saturdays, public holidays, and shoulder months (April–June, September–October)
- **AND** evaluation reports overall MAE/RMSE/bias in MW as well as breakdown across core winter (Nov–Mar), shoulder months (Sep–Oct, Apr–Jun), and Saturdays/holidays

### Requirement: Bivariate horizon error and cross-target correlation calibration
The calibration pipeline SHALL estimate horizon-specific standard deviations $\sigma_{\text{mean}}(h)$ in MW for $h \in \{1..5\}$ (combining out-of-fold residuals with NWP temperature, wind, and solar forecast uncertainty), a lag-1 AR(1) temporal autocorrelation $\rho_{\text{mean}} \in [0, 1)$, and the empirical same-day cross-target residual correlation $\rho_{\text{peak,mean}} \in (-1, 1)$ between the peak-load and mean-load models on shared eligible winter workdays.

#### Scenario: Monotonic mean-load horizon uncertainty and valid bivariate correlation
- **WHEN** `model_config_white.json` is generated after out-of-fold residual calibration
- **THEN** $\sigma_{\text{mean}}(h)$ is positive and monotonically non-decreasing across horizons `1..5`
- **AND** $\rho_{\text{mean}} \in [0, 1)$ and $\rho_{\text{peak,mean}} \in (-1, 1)$ form a positive-definite 2x2 residual correlation matrix with the peak model

### Requirement: Single-output mean-load ONNX export and numerical parity
The export pipeline SHALL export the full-year mean-load regression pipeline as an optimized single-output `float32` ONNX model (`lgbm_mean_residual_load_6h6h_v2.onnx`), verify numerical parity against the reference Python estimator across all non-Sunday rows, and emit `model_config_white.json` documenting the exact ordered input schema, uncertainty parameters, and seasonal solar capacity lookup.

#### Scenario: Numerical parity between reference model and onnxruntime
- **WHEN** running ONNX inference on `float32` test inputs across all non-Sunday rows (including Saturdays, holidays, and summer/shoulder days)
- **THEN** the ONNX model returns a single `float32` MW prediction matching the Python model within `atol=1.0` MW (`rtol=1e-4`)
- **AND** the existing peak-load model (`lgbm_peak_residual_load_v2.onnx`) remains unmodified
