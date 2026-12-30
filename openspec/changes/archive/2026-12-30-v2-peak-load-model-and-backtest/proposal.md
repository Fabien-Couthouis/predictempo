# Proposal

## Why

The V1 model (`LGBMClassifier` wrapped in `CalibratedClassifierCV` and post-processed with a hardcoded ONNX probability threshold) directly predicts historical `is_red_day` labels from 2017–2024 using random `train_test_split` and `StratifiedKFold(shuffle=True)`, suffering from temporal leakage across consecutive winter days and learning an obsolete regulatory rule. Under the 2026 RTE rule, `predictempo` needs a leak-free physical regressor predicting `peak_residual_load_mw` paired with calibrated multi-horizon error distributions $\sigma(h)$ and a counterfactual/out-of-time backtest proving end-to-end probabilistic accuracy before shipping to mobile.

## What Changes

- **BREAKING (ML Target & ONNX Contract)**: Replace the binary `CalibratedClassifierCV(LGBMClassifier)` ONNX pipeline (2 outputs: thresholded `label` + `probabilities`) with a single `Pipeline([SinCosTransformer, LGBMRegressor])` outputting continuous **`peak_residual_load_mw`** (`float32`, shape `[N, 1]`), slimmed with `onnxslim` and verified for `onnxruntime` parity.
- **Train/Serve-Aligned Feature Engineering**: Upgrade `SinCosTransformer` from `month / 12` to `day_of_year / 365.25`; add `dayofweek`, French school holidays, bridge days (*ponts*), seasonal installed wind capacity (`installed_wind_capacity_mw`), and trend/offset features alongside peak-hour temperatures, `J-1..J-3` thermal inertia, and peak-hour `wind_speed_100m`; remove `is_week_day` and `red_days_last_week`.
- **Temporal Validation & Horizon Uncertainty $\sigma(h)$**: Replace random splits in `notebooks/modeling.ipynb` with **Leave-One-Winter-Out `GroupKFold`** by Tempo winter season, evaluate MAE/RMSE overall and on the top decile of residual load, and calibrate horizon-dependent error standard deviations $\sigma(h)$ for $h \in \{1..5\}$ (combining OOF model residuals with weather forecast horizon uncertainty, plus AR(1) day-to-day error correlation $\rho$) exported in `model_config_v2.json`.
- **Counterfactual (2017–2026) & Out-of-Time (2026–2027) Backtest**: Replay the deterministic RTE 2026 rule (thresholds, guide curve, monthly tunnels, exclusions) on actual eCO2mix curves from 2017–2026 to generate 2026-rule counterfactual red-day labels; evaluate the full ONNX + AR(1) Monte Carlo pipeline on counterfactual winters and out-of-time on winter 2026–2027 (Brier Score, reliability/calibration curve, PR-AUC, F1/F2), benchmark fairly against the V1 model, and export golden parity vectors for TypeScript tests.

## Capabilities

### New Capabilities
- `peak-residual-load-modeling`: Feature engineering, Leave-One-Winter-Out training of the `LGBMRegressor` on `peak_residual_load_mw`, horizon error calibration $\sigma(h)$, and simplified single-output ONNX + metadata export.
- `counterfactual-tempo-backtest`: Reference Python RTE 2026 rule engine, AR(1) Monte Carlo probability simulator, 2017–2026 counterfactual pseudo-labeling, out-of-time 2026–2027 evaluation, V1 benchmark, and cross-language golden test vectors.

### Modified Capabilities

## Impact

- **Notebooks & Python modules**: Refactors `notebooks/modeling.ipynb` and introduces reusable Python modules for feature engineering, RTE 2026 simulation, and counterfactual backtesting (consumes processed datasets and `thresholds_2026_2027.json` from `v2-data-pipeline-and-rte-thresholds`).
- **Python dependencies**: Adds French calendar/holiday utilities if needed (e.g., `jours-feries-france` / `vacances-scolaires-france` or deterministic built-in tables so exact logic is mirrored in TypeScript without drift).
- **Exported artifacts for mobile**: Produces the new `.onnx` regression model and `model_config_v2.json` (ordered feature schema, $\sigma(1..5)$, AR(1) $\rho$, seasonal wind capacity, decision threshold) plus golden Monte Carlo test fixtures consumed by `v2-mobile-app-hybrid-prediction`.
