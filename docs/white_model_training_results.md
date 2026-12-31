# White 6h–6h Mean Residual Load Model — Training & Evaluation Results

Complete training, cross-validation, ablation, bivariate calibration, ONNX parity, and 3-color backtest record for `lgbm_mean_residual_load_6h6h_v2.onnx` (`data/reference/model_config_white.json`).

## 1. Dataset & Training Scope

- **Source dataset**: `data/processed/tempo_v2_full_year_dataset.parquet` (`3,407` daily rows, `2017-09-01` .. `2026-12-29`, `0` NaNs).
- **Target**: `mean_residual_load_6h6h_mw` — 24-hour mean of `(Consommation_h - Eolien_h - Solaire_h)` from `06:00` day `D` to `05:59` day `D+1` (`Europe/Paris` local time, `>= 23` valid hours).
- **Eligibility filter**: All non-Sunday days (`is_eligible_white_day = true`, Sep 1 – Aug 31, including Saturdays and public holidays):
  - **Training / LOSO CV (`2017-2018` .. `2025-2026`)**: `2,817` rows across 9 Tempo seasons.
  - **Full evaluation & ONNX parity (`2017-2018` .. `2026-12-29`)**: `2,920` rows.
- **Validation scheme**: Leave-One-Season-Out `GroupKFold` grouped by `winter_season` (9 folds, zero intra-season leakage).

## 2. Features & Preprocessing

- **Preprocessing**: `SinCosTransformer` encodes `day_of_year` into $(\sin(2\pi \cdot d / 365.25), \cos(2\pi \cdot d / 365.25))$ inside the ONNX graph and passes through the remaining 22 `float32` features.
- **23 Input Features** (`V2_WHITE_FEATURE_COLUMNS`):
  - **Calendar & structural (8)**: `day_of_year`, `dayofweek`, `is_public_holiday`, `school_holidays_count`, `is_bridge_day`, `installed_wind_capacity_mw`, `installed_solar_capacity_mw`, `years_since_2017`.
  - **National 6h–6h weather & solar (6)**: `nat_temp_6h6h_mean`, `nat_temp_morning`, `nat_temp_evening`, `nat_wind_6h6h_mean`, `nat_solar_6h6h_mean` (`shortwave_radiation` weighted by regional `solar_weight` in `cities.json`), `nat_solar_mw_proxy` (`nat_solar_6h6h_mean * installed_solar_capacity_mw / 1000`).
  - **Thermal inertia (9)**: `nat_temp_mean_lag1..3`, `nat_temp_mean_3d_lag`, `nat_temp_evening_lag1..3`, `nat_temp_evening_3d_lag`, `nat_cold_wave_delta`.

## 3. Hyperparameter Tuning & Selected Model

28 regularized LightGBM candidates were evaluated via 9-fold Leave-One-Season-Out CV, ranked by:
$$\text{score} = 0.4 \cdot \text{RMSE}_{\text{overall}} + 0.3 \cdot \text{RMSE}_{\text{core\_winter}} + 0.3 \cdot \text{RMSE}_{\text{shoulder}}$$

### Top-5 Tuning Leaderboard

| Rank | `max_depth` | `num_leaves` | `lr` | `n_est` | `min_child` | `alpha` | `lambda` | `colsample` | `tail_w` | MAE (MW) | RMSE (MW) | Winter RMSE | Shoulder RMSE | Score |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **1** | **3** | **8** | **0.05** | **450** | **25** | **5.0** | **1.0** | **1.00** | **1.5** | **1,439.1** | **1,905.0** | **2,145.2** | **1,856.2** | **1,962.4** |
| 2 | 4 | 6 | 0.05 | 350 | 15 | 0.5 | 5.0 | 1.00 | 1.5 | 1,443.4 | 1,917.0 | 2,201.6 | 1,809.1 | 1,970.0 |
| 3 | 5 | 6 | 0.04 | 450 | 25 | 1.0 | 1.0 | 0.85 | 1.0 | 1,442.0 | 1,919.1 | 2,216.8 | 1,800.7 | 1,972.9 |
| 4 | 4 | 8 | 0.04 | 450 | 15 | 0.5 | 5.0 | 0.75 | 1.0 | 1,447.0 | 1,930.2 | 2,278.5 | 1,768.3 | 1,986.1 |
| 5 | 3 | 8 | 0.04 | 350 | 25 | 1.0 | 1.0 | 0.85 | 1.5 | 1,481.1 | 1,938.6 | 2,243.9 | 1,797.2 | 1,987.8 |

(`tail_w = 1.5` applies sample weight `1.5` to training rows `>= P75` of `mean_residual_load_6h6h_mw`; `subsample = 0.8`, `subsample_freq = 1`.)

## 4. Leave-One-Season-Out CV Results

### By Regime Slice (`2017-2018` .. `2025-2026`)

| Slice | Samples | MAE (MW) | RMSE (MW) | Bias (MW) | $R^2$ |
|---|---:|---:|---:|---:|---:|
| **Overall (Sep–Aug non-Sundays)** | 2,817 | 1,439.1 | 1,905.0 | -289.8 | 0.969 |
| **Core winter (Nov–Mar)** | 1,166 | 1,656.6 | 2,145.2 | -338.0 | 0.951 |
| **Shoulder months (Sep–Oct, Apr–Jun)** | 1,172 | 1,392.1 | 1,856.2 | -282.3 | 0.883 |
| **Summer (Jul–Aug)** | 479 | 1,024.4 | 1,308.1 | -190.6 | 0.906 |
| **Saturdays & public holidays** | 550 | 1,336.4 | 1,745.3 | +31.6 | 0.970 |
| **Top decile (`>= 62,046 MW`)** | 282 | 1,799.7 | 2,246.4 | -1,192.4 | — |

### Per-Season Fold Breakdown

| Season | Samples | MAE (MW) | RMSE (MW) | Bias (MW) | Notes |
|---|---:|---:|---:|---:|---|
| `2017-2018` | 313 | 1,442.5 | 1,911.6 | -1,090.2 | Early-period baseline |
| `2018-2019` | 313 | 2,212.3 | 2,588.8 | -2,056.2 | Pre-COVID structural demand shift |
| `2019-2020` | 313 | 1,929.0 | 2,693.2 | +692.4 | COVID-19 lockdown demand shock |
| `2020-2021` | 313 | 1,281.7 | 1,642.3 | -248.8 | Post-2020 regime |
| `2021-2022` | 313 | 1,152.5 | 1,551.9 | -585.2 | Post-2020 regime |
| `2022-2023` | 313 | 1,091.5 | 1,402.0 | +207.5 | Energy sobriety winter |
| `2023-2024` | 314 | 1,125.1 | 1,407.5 | +67.2 | — |
| `2024-2025` | 312 | 1,325.3 | 1,649.0 | +220.4 | — |
| `2025-2026` | 313 | 1,392.3 | 1,812.1 | +185.5 | — |

## 5. Feature Ablation Study (9-Fold LOSO CV)

| Variant | Features | MAE (MW) | RMSE (MW) | $\Delta$ RMSE | Core Winter RMSE | Shoulder RMSE | Sat/Holiday RMSE |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Full-Year White V2 (active)** | 23 | **1,439.1** | **1,905.0** | **0.0** | **2,145.2** | **1,856.2** | **1,745.3** |
| `- Solar MW proxy` | 22 | 1,484.2 | 1,939.4 | +34.3 | 2,168.3 | 1,897.8 | 1,717.7 |
| `- All solar features` | 20 | 1,557.6 | 2,023.5 | +118.4 | 2,272.8 | 1,970.1 | 1,858.7 |
| `- Cyclical day_of_year` | 22 | 1,605.3 | 2,062.8 | +157.8 | 2,301.9 | 1,843.8 | 1,881.1 |
| `- Public holiday indicator` | 22 | 1,546.7 | 2,074.3 | +169.2 | 2,280.4 | 2,056.8 | 2,481.7 |
| `- Thermal inertia J-1..J-3 lags` | 14 | 1,648.7 | 2,220.7 | +315.6 | 2,573.8 | 2,129.1 | 2,115.6 |
| `- 6h-6h wind speed` | 22 | 2,401.4 | 3,025.5 | +1,120.4 | 3,369.1 | 2,931.3 | 2,979.2 |
| `- Structural capacities & trend` | 19 | 3,601.5 | 4,215.2 | +2,310.1 | 4,889.6 | 3,771.1 | 3,825.2 |

## 6. Bivariate Uncertainty Calibration & ONNX Export

- **Model error (active White regime: Oct–Jun non-Sundays, `y >= P50`)**: $\sigma_{\text{model}} = 2,084.11\text{ MW}$.
- **AR(1) persistence**: $\rho_{\text{mean}} = 0.7341$.
- **Cross-target residual correlation** (`932` shared eligible winter workdays): $\rho_{\text{peak,mean}} = 0.7322$, stationary innovation correlation $\tilde{\rho} = 0.7559$.
- **NWP perturbation assumptions**: Temperature `0.7..2.5 °C`, Wind `3.5..11.5 km/h`, Solar relative RMSE `12%, 16%, 20%, 24%, 28%` (`J+1..J+5`).
  - $\sigma_{\text{meteo}}(1..5) = [1484.00, 2039.18, 2677.12, 3386.77, 4072.95]\text{ MW}$
  - Total $\sigma_{\text{mean}}(1..5) = [2558.47, 2915.78, 3392.71, 3976.64, 4575.20]\text{ MW}$
- **ONNX export & parity**: `data/reference/lgbm_mean_residual_load_6h6h_v2.onnx` (`222,422` bytes, single `tensor(float)` output `variable`), `max_abs_err = 0.0703 MW`, `mean_abs_err = 0.0189 MW` over `2,920` rows.

## 7. Coupled 3-Color Backtest & Locked UI Thresholds

- **9-Season LOWO (`2017-2018`..`2025-2026`, `n = 16,345`, `1,000` trajectories)**:
  - Multi-class Brier: `0.0572`
  - `BLUE` (`13,420` pos): PR-AUC `0.9993`, Brier `0.0180`
  - `WHITE` (`1,935` pos): PR-AUC `0.9433`, Brier `0.0239`
  - `RED` (`990` pos): PR-AUC `0.9142`, Brier `0.0153`
  - Argmax Confusion Matrix (`B/W/R`): `[[13264, 119, 37], [199, 1621, 115], [85, 127, 778]]`
- **Live OOT (`2026-2027` Sep–Dec, `n = 590`)**:
  - Multi-class Brier: `0.0840`
  - `BLUE` (`470` pos): PR-AUC `0.9989`, Brier `0.0259`
  - `WHITE` (`95` pos): PR-AUC `0.8962`, Brier `0.0417`
  - `RED` (`25` pos): PR-AUC `0.8220`, Brier `0.0165`
- **Locked UI thresholds** (`data/reference/model_config_white.json["ui_thresholds"]`):
  - `red_moderate_threshold = 0.20` (LOWO Red: `95.7%` recall, `66.1%` precision, `31.8` alert days/yr)
  - `red_high_threshold = 0.50` (LOWO Red: `77.0%` recall, `85.5%` precision, `19.8` alert days/yr)
  - `white_decision_threshold = 0.45` (LOWO White: `87.3%` recall, `85.8%` precision, `43.7` alert days/yr)
