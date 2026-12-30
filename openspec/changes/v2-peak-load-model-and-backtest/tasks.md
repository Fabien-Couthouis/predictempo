# Tasks

## 1. Portable Feature Engineering & School/Bridge Calendar

- [ ] 1.1 Create shared French Zone A/B/C school holiday and bridge-day reference (`data/reference/holidays_fr.json` + `src/predictempo/features.py`) computing `day_of_year`, `dayofweek`, `school_holidays_count`, `is_bridge_day`, `installed_wind_capacity_mw`, and seasonal trend without `is_week_day` or `red_days_last_week`; verify with unit tests on known winter holidays and bridge Fridays/Mondays
- [ ] 1.2 Refactor `SinCosTransformer` and its `skl2onnx` custom converter (`sin_cos_converter`) from `month / 12` to `day_of_year / 365.25`, and verify via unit test that scikit-learn and ONNX outputs match on Dec 31 / Jan 1 boundary inputs

## 2. Leave-One-Winter-Out `LGBMRegressor` Training & $\sigma(h)$ Calibration

- [ ] 2.1 Implement Leave-One-Winter-Out (`GroupKFold` by `winter_season`) training and evaluation in `src/predictempo/modeling.py` and `notebooks/modeling.ipynb` on eligible winter workdays (`2017-2018`..`2025-2026`), reporting overall and top-decile (`>= P90`) MAE/RMSE in MW and checking historical demand-response (*effacement*) residuals against `prevision_j1`
- [ ] 2.2 Calibrate horizon error standard deviations $\sigma(h)$ for $h \in \{1..5\}$ and AR(1) lag-1 residual correlation $\rho$ from upper-regime OOF residuals + horizon NWP degradation, and verify via test that $\sigma(1) \le \dots \le \sigma(5)$ and $0 \le \rho < 1$
- [ ] 2.3 Export `Pipeline([SinCosTransformer, LGBMRegressor])` directly to ONNX (`lgbm_peak_residual_load_v2.onnx`), optimize with `onnxslim`, emit `data/reference/model_config_v2.json`, and verify `onnxruntime` numerical parity (`atol <= 1.0` MW) across all eligible dataset rows

## 3. Reference RTE 2026 Engine, Counterfactual Replay & Backtest vs V1

- [ ] 3.1 Implement the reference Python RTE 2026 rule engine and seeded Mulberry32/Box-Muller AR(1) Monte Carlo simulator (`src/predictempo/decision_engine.py`), and verify unit tests cover calendar exclusions (including Dec 24 & Dec 31), monthly cumulative tunnels, 5-day streak cap, forced end-of-month clearing, and stock cannibalization
- [ ] 3.2 Run counterfactual RTE 2026 replay on historical eCO2mix curves (`2017-2018`..`2025-2026`) to generate `is_red_day_2026` pseudo-labels, and verify every complete winter produces exactly 22 red days with 6 cumulative red days by Dec 31 and zero ineligible dates
- [ ] 3.3 Execute head-to-head probabilistic backtest (ONNX + 1,000-trajectory Monte Carlo) against the V1 ONNX model (`lgbm_model_red_days_2026_01_14.onnx`, reporting both date-aligned V1 and as-served 1-day-shifted V1) on identical unseen dates: (a) real out-of-time Nov–Dec 2026 (`2026-11-01`..`2026-12-31` against official 2026–2027 Tempo red days), (b) out-of-sample winters `2024-2025` + `2025-2026` (with V2 trained on `<= 2023-2024` matching V1's cutoff), and (c) full 2017–2026 Leave-One-Winter-Out counterfactual OOF; report PR-AUC, Brier Score, calibration curves, F1, F2, Precision, Recall, and confusion matrices in `notebooks/modeling.ipynb`
- [ ] 3.4 Export deterministic cross-language parity fixtures (`data/reference/mc_golden_vectors.json`) covering edge cases and seeded 1,000-trajectory Monte Carlo runs, and verify schema completeness via pytest
