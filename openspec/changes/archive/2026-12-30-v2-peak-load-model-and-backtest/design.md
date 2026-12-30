# Design

## Context

See `proposal.md` for motivation. In `notebooks/modeling.ipynb` (V1):
- Validation uses `train_test_split(test_size=0.2, random_state=42)` followed by `StratifiedKFold(n_splits=5, shuffle=True)`, leaking synoptic cold waves (`J-1`, `J+1`) into training folds.
- `CalibratedClassifierCV(ensemble=True)` wraps 5 `LGBMClassifier` folds and requires custom ONNX graph surgery (`adjust_thresold_for_label` slicing positive class probabilities at `THRESHOLD = 0.2`), which moreover triggers an `onnxruntime` shape warning (`Error merging shape info for output 'label' source:{-1,1} target:{-1}`).
- `SinCosTransformer` operates on integer `month / 12`, creating 30-day step jumps at month boundaries (e.g., Jan 31 vs Feb 1).

This change consumes `data/processed/tempo_v2_winter_dataset.parquet`, `data/reference/cities.json`, and `data/reference/thresholds_2026_2027.json` produced by `v2-data-pipeline-and-rte-thresholds`.

## Goals / Non-Goals

**Goals:**
- Train a single leak-free `LGBMRegressor` predicting `peak_residual_load_mw` on eligible winter workdays (`is_eligible_red_day == True`).
- Keep feature definitions 100% reproducible in pure TypeScript without external runtime APIs beyond Open-Meteo and `api-couleur-tempo.fr`.
- Prove end-to-end probabilistic calibration via counterfactual (2017–2026) and out-of-time (2026–2027) backtesting before freezing `lgbm_peak_residual_load_v2.onnx` and `model_config_v2.json`.

**Non-Goals:**
- Two-model decomposition (separate gross consumption and wind load-factor regressors — deferred beyond V2.0).
- Empirical NWP error calibration via Open-Meteo Previous Runs API (deferred to V2.1; V2.0 combines OOF physical residuals with parametric horizon weather degradation anchored to RTE's ~2.8% J-2/J-1 benchmark).

## Decisions

### 1. Portable feature set with zero Python/TypeScript skew
- **Choice**: Restrict all model inputs to `float32` scalar columns (`[Batch, 1]` per named input, preserving the existing `onnxruntime-react-native` dictionary input pattern in `onnxPrediction.tsx` or a clean schema driven by `model_config_v2.json`):
  1. `day_of_year` (`1..366`, transformed inside ONNX by `SinCosTransformer` with multiplier $2\pi / 365.25$).
  2. Calendar activity features: `dayofweek` (`0=Mon .. 4=Fri`), `school_holidays_count` (`0..3` metropolitan zones A/B/C on break, or `[0, 1]` fraction from a compact embedded JSON holiday calendar 2016–2028), `is_bridge_day` (`1.0` for Monday before a Tuesday holiday or Friday after a Thursday holiday).
  3. Structural grid trend features: `installed_wind_capacity_mw` (from `wind_capacity_mw.json`) and `winter_start_year` (or years since 2017 offset to capture post-2022 sobriety / electrification structural shift in base load).
  4. Hourly & inertia weather features (computed identically in Python and TypeScript from hourly `temperature_2m` and `wind_speed_100m` in `Europe/Paris`):
     - Per-city (11 cities) and national weighted aggregates: evening-peak (`18h–20h`) and morning-peak (`08h–10h`) mean `temperature_2m` and `wind_speed_100m`.
     - Thermal inertia: national / city rolling mean temperatures over `J-1`, `J-2`, `J-3` (and cold-wave buildup delta `T_evening(J) - T_mean_3d(J-1..J-3)`).
- **Rationale**: Compact static JSON lookup tables for French public holidays and Zone A/B/C school holidays (2016–2028, <15 KB) eliminate third-party date-library discrepancies between Python and React Native/Hermes.

### 2. Leave-One-Winter-Out (`GroupKFold`) & tail-aware LightGBM objective
- **Choice**: Group eligible training workdays (`2017-2018` through `2025-2026`, holding `2026-2027` strictly out-of-time for evaluation before optional final production refit) by `winter_season`. Tune regularized `LGBMRegressor` (`objective="regression"` / L2, comparing against Huber or asymmetric high-load sample weighting during CV) monitoring both global RMSE/MAE and **top-decile (`>= P90`) MAE/RMSE**, since red-day selection only depends on decision accuracy near the upper tail (`~55–75 GW` residual load).
- **Rationale**: Random K-Fold underestimates error by 30–50% due to multi-day weather autocorrelation; Leave-One-Winter-Out directly measures generalization to an unseen winter's synoptic regime and wind fleet size.

### 3. Horizon uncertainty $\sigma(h)$ and AR(1) correlation $\rho$
- **Choice**: Decompose total forecast error at horizon $h \in \{1..5\}$ as:
  $$\sigma(h) = \sqrt{\sigma_{\text{model, tail}}^2 + \sigma_{\text{meteo}}^2(h)}$$
  where $\sigma_{\text{model, tail}}$ (and empirical lag-1 residual autocorrelation $\rho_{\text{model}}$) are estimated directly from Leave-One-Winter-Out OOF residuals in the upper load regime (`>= P75` residual load, avoiding heteroscedastic dilution from mild autumn/spring days), and $\sigma_{\text{meteo}}(h)$ scales smoothly with horizon $h \in \{1..5\}$ (anchored via temperature/wind perturbation sensitivity of the trained `LGBMRegressor` to standard NWP forecast RMSE growth from J+1 to J+5, cross-checked against RTE's ~2.8% J-2/J-1 forecast error benchmark).
  Trajectory noise across $h = 1..5$ is generated via a stationary-variance-scaled AR(1) Gaussian innovation process:
  $$z_1 \sim \mathcal{N}(0, 1), \quad z_h = \rho z_{h-1} + \sqrt{1 - \rho^2}\,\epsilon_h \quad (\epsilon_h \sim \mathcal{N}(0, 1)), \quad \tilde{y}_{J+h} = \hat{y}_{J+h} + \sigma(h)\,z_h$$
- **Rationale**: Preserves marginal standard deviation $\sigma(h)$ at every horizon $h$ while capturing multi-day cold-spell/wind-lull persistence ($\rho > 0$), which is critical for realistic multi-day stock cannibalization in Monte Carlo trajectories. Using Mulberry32 + Box-Muller in both Python golden tests and TypeScript makes seeded trajectories bit-for-bit reproducible across languages!

### 4. Counterfactual 2017–2026 pseudo-label calibration & V1 benchmark protocol
- **Choice**: Notice a subtle physical trend when replaying 2026–2027 MW thresholds on 2017–2025 eCO2mix curves: between 2017 and 2026, French wind + solar capacity roughly doubled AND post-2022 sobriety lowered structural load. Replaying raw 2026 MW thresholds unadjusted on 2018 could either over-trigger or under-trigger before guide-curve spring correction. Therefore, counterfactual replay will test the RTE 2026 threshold table directly (with its built-in guide-curve spring adjustment + monthly forced tunnels, which guarantee 22 days/winter) AND verify whether detrending historical residual load to 2026 installed-park reference conditions improves counterfactual realism—documenting both in the backtest notebook/report.
- **Fair V1 comparison on identical out-of-sample dates**: Because `lgbm_model_red_days_2026_01_14.onnx` was trained on an 80% random split of `2017-11`..`2024-03` (creating in-sample leakage if V1 is scored prior to April 2024), V1 and V2 SHALL be benchmarked head-to-head on two strictly leak-free, identical-date test sets using Open-Meteo `TN`/`TX` inputs for V1 alongside hourly Open-Meteo inputs for V2:
  1. **Real 2026-rule out-of-time slice (Nov–Dec 2026: `2026-11-01`..`2026-12-31`, 61 days / 6 actual RTE 2026 red days)** — comparing V2 (`LGBMRegressor` trained strictly on `<= 2025-2026` + RTE 2026 engine + Monte Carlo) against V1 ONNX (both *date-aligned V1* and *as-served V1 with its 1-day shift bug*) on PR-AUC, Brier Score, F1, F2, Precision, Recall, and confusion matrices by horizon $h \in \{1..5\}$.
  2. **Multi-winter out-of-sample counterfactual slice (`2024-2025` & `2025-2026`, ~302 winter days / 44 counterfactual 2026-rule red days)** — comparing V1 ONNX against a V2 fold trained strictly on `<= 2023-2024` (same training cutoff as V1!) for statistically robust multi-winter comparison, complemented by full 9-winter Leave-One-Winter-Out OOF metrics (`2017–2026`) for V2.

### 5. Simplified ONNX export (`SinCosTransformer` + `LGBMRegressor`)
- **Choice**: Update `sin_cos_converter` in `skl2onnx` to locate `day_of_year` and multiply by `np.array([2 * np.pi / 365.25], dtype=np.float32)`, register `LGBMRegressor` with `calculate_linear_regressor_output_shapes` and `convert_lightgbm`, delete `CalibratedClassifierCV` and `adjust_thresold_for_label`, run `onnxslim.slim(model)`, and assert `np.allclose` in `onnxruntime` across all rows.

## Risks / Trade-offs

- **[Risk] Historical demand-response (*effacement*) lowers realized eCO2mix `consommation` by ~1–2 GW on actual historical red/PP1 days, potentially biasing top-tail regression downward** → Mitigation: Quantify OOF residuals specifically on historical red days and compare against `prevision_j1` (RTE's day-ahead forecast prior to real-time surprises); if a systematic negative residual appears on historical red days, document and evaluate target adjustment or sample weighting.
- **[Risk] Overfitting hyperparameters across 9 historical winters (~1,000 eligible workdays)** → Mitigation: Keep `LGBMRegressor` shallow (`max_depth <= 4..5`, strong `min_child_samples` and L1/L2 regularization) and curate compact national + regional wind/temperature aggregations if raw 11-city × multi-slot dimensionality degrades Leave-One-Winter-Out CV.
