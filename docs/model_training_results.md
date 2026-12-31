# PredicTempo V2 Model Training & Evaluation Results

Complete training, cross-validation, feature ablation, uncertainty calibration, ONNX parity, and backtest record for both physical LightGBM models in PredicTempo V2.

## Experiment Log

| Model | Target | ONNX & Config Artifacts | Experiment Run Date | Dataset Cutoff | Training / Total Eligible Rows |
|---|---|---|---|---|---|
| **Red / PP Peak** | `peak_residual_load_mw` | `data/reference/lgbm_peak_residual_load_v2.onnx`, `data/reference/model_config_v2.json` | **2026-12-30** (`1c6f905`) | `2026-12-29` | `932` train (`2017-2026`) / `971` total |
| **White / Blue 6h–6h Mean** | `mean_residual_load_6h6h_mw` | `data/reference/lgbm_mean_residual_load_6h6h_v2.onnx`, `data/reference/model_config_white.json` | **2026-12-31** (`a1e0717`) | `2026-12-29` | `2,817` train (`2017-2026`) / `2,920` total |
| **Joint Bivariate & 3-Color Backtest** | `BLUE` / `WHITE` / `RED` | `data/reference/model_config_white.json` (`ui_thresholds`) | **2026-12-31** (`a1e0717`) | `2026-12-29` | `16,345` LOWO / `590` OOT (`2026-2027`) |

---

## Part 1 — Red / PP Peak Residual Load Model (`2026-12-30`)

### 1.1 Dataset, Features & Preprocessing

- **Source dataset**: `data/processed/tempo_v2_winter_dataset.parquet` (`1,420` daily rows, `143` columns, `2017-11-01` .. `2026-12-29`, `~834 KB`, built `2026-12-30`, Nov 1 – Mar 31, `0` NaNs).
- **Target**: `peak_residual_load_mw` — daily maximum of hourly `(Consommation_h - Eolien_h - Solaire_h)` in `Europe/Paris` local time.
- **Eligibility filter**: `is_eligible_red_day = true` (winter Mon–Fri excluding French public holidays, Dec 24, Dec 31):
  - **Training / LOWO CV (`2017-2018` .. `2025-2026`)**: `932` rows across 9 winter seasons.
  - **Full evaluation & ONNX parity (`2017-2018` .. `2026-12-29`)**: `971` rows.
- **Validation scheme**: Leave-One-Winter-Out `GroupKFold` grouped by `winter_season` (9 folds, zero intra-season leakage).
- **Preprocessing**: `SinCosTransformer` encodes `day_of_year` into $(\sin(2\pi \cdot d / 365.25), \cos(2\pi \cdot d / 365.25))$ inside the ONNX graph.
- **21 Input Features** (`V2_FEATURE_COLUMNS`):
  - **Calendar & structural (6)**: `day_of_year`, `dayofweek`, `school_holidays_count`, `is_bridge_day`, `installed_wind_capacity_mw`, `years_since_2017`.
  - **National weighted weather (6)**: `nat_temp_morning`, `nat_temp_evening`, `nat_temp_mean`, `nat_wind_morning`, `nat_wind_evening`, `nat_wind_mean`.
  - **Thermal inertia (9)**: `nat_temp_mean_lag1..3`, `nat_temp_mean_3d_lag`, `nat_temp_evening_lag1..3`, `nat_temp_evening_3d_lag`, `nat_cold_wave_delta`.

### 1.2 Hyperparameter Tuning & Selected Model

40 regularized LightGBM candidates (4 curated + 36 random) were evaluated via 9-fold Leave-One-Winter-Out CV, ranked by:
$$\text{score} = 0.5 \cdot \text{RMSE}_{\text{overall}} + 0.5 \cdot \text{RMSE}_{\text{P90}}$$

| Rank | `max_depth` | `num_leaves` | `lr` | `n_est` | `min_child` | `alpha` | `lambda` | `colsample` | `tail_w` | MAE (MW) | RMSE (MW) | P90 MAE | P90 RMSE | P90 Bias | Score |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **1** | **4** | **4** | **0.05** | **450** | **15** | **1.0** | **1.0** | **1.00** | **2.0** | **2,107.6** | **2,757.4** | **1,751.8** | **2,268.2** | **-1,344.4** | **2,512.8** |
| 2 | 3 | 4 | 0.05 | 300 | 25 | 1.0 | 1.0 | 1.00 | 2.0 | 2,134.6 | 2,781.6 | 1,875.1 | 2,477.2 | -1,515.3 | 2,629.4 |
| 3 | 3 | 4 | 0.03 | 450 | 15 | 0.5 | 5.0 | 0.85 | 2.0 | 2,181.5 | 2,842.5 | 1,947.5 | 2,581.8 | -1,631.3 | 2,712.2 |
| 4 | 4 | 15 | 0.04 | 300 | 20 | 1.0 | 5.0 | 0.80 | 2.0 | 2,160.2 | 2,837.3 | 2,022.4 | 2,649.7 | -1,598.0 | 2,743.5 |
| 5 | 4 | 10 | 0.02 | 450 | 15 | 5.0 | 1.0 | 1.00 | 2.0 | 2,187.9 | 2,849.4 | 2,108.1 | 2,797.6 | -1,733.7 | 2,823.5 |

(`tail_w = 2.0` applies sample weight `2.0` to training rows `>= P75` of `peak_residual_load_mw`; `subsample = 0.8`, `subsample_freq = 1`.)

### 1.3 Leave-One-Winter-Out CV & Effacement Analysis

- **Overall (`n = 932`)**: MAE `2,107.6 MW`, RMSE `2,757.4 MW`, $R^2 = 0.920$, Bias `-377.7 MW`.
- **Top decile (`>= 77,808.8 MW`, `n = 94`)**: MAE `1,751.8 MW`, RMSE `2,268.2 MW`, Bias `-1,344.4 MW`.

| Winter Season | Samples | MAE (MW) | RMSE (MW) | Bias (MW) |
|---|---:|---:|---:|---:|
| `2017-2018` | 105 | 2,276.2 | 3,195.9 | -1,824.1 |
| `2018-2019` | 102 | 2,458.8 | 2,857.5 | -2,330.4 |
| `2019-2020` | 102 | 2,952.4 | 4,103.1 | -499.6 |
| `2020-2021` | 103 | 1,989.3 | 2,410.4 | +1,057.9 |
| `2021-2022` | 105 | 1,740.6 | 2,192.5 | -1,093.5 |
| `2022-2023` | 107 | 1,731.3 | 2,178.7 | +376.2 |
| `2023-2024` | 105 | 1,543.2 | 1,904.7 | +562.1 |
| `2024-2025` | 101 | 1,927.4 | 2,381.4 | +183.4 |
| `2025-2026` | 102 | 2,389.6 | 2,969.1 | +159.6 |

- **Demand-response (effacement) residual check** (`n_actual_red = 192`, `n_non_red = 740`):
  - OOF residual (`y - y_hat`): Red mean `+675.5 MW` (median `+790.2 MW`), Non-Red mean `+300.4 MW`, High-load Non-Red (`>= P80`) mean `+1,989.5 MW`.
  - Actual vs RTE J-1 forecast (`y - prevision_j1_residual`): Red mean `+452.0 MW` (median `+284.5 MW`), Non-Red mean `+341.6 MW` (median `+337.2 MW`).

### 1.4 Feature Ablation Study (9-Fold LOWO CV)

| Variant | Features | MAE (MW) | RMSE (MW) | $R^2$ | P90 MAE | P90 RMSE | $\Delta$ RMSE | $\Delta$ P90 RMSE |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Aggregated V2 (21 features - active)** | 21 | **2,107.6** | **2,757.4** | **0.9195** | **1,751.8** | **2,268.2** | **0.0** | **0.0** |
| `+ Per-city weather (Full 76 features)` | 76 | 2,129.7 | 2,796.1 | 0.9172 | 1,899.9 | 2,433.4 | +38.7 | +165.2 |
| `- Morning peak slots` | 19 | 2,133.3 | 2,772.6 | 0.9186 | 1,831.3 | 2,356.1 | +15.2 | +87.9 |
| `- Calendar activity (dow/school/bridge)` | 18 | 2,147.6 | 2,779.7 | 0.9182 | 1,821.6 | 2,260.4 | +22.3 | -7.8 |
| `- Thermal inertia J-1..J-3 lags` | 12 | 2,260.7 | 2,972.8 | 0.9065 | 2,260.0 | 2,948.5 | +215.3 | +680.3 |
| `- Cyclical day_of_year` | 20 | 2,338.0 | 3,064.6 | 0.9006 | 1,860.8 | 2,409.2 | +307.1 | +141.0 |
| `- Wind speed features` | 18 | 2,862.2 | 3,641.4 | 0.8597 | 2,179.4 | 2,657.3 | +884.0 | +389.1 |
| `- Structural trend & wind capacity` | 19 | 4,135.8 | 4,947.8 | 0.7409 | 3,609.6 | 4,436.5 | +2,190.4 | +2,168.3 |
| `V1-like baseline (9-city TN/TX + doy)` | 19 | 4,506.2 | 5,503.7 | 0.6794 | 3,835.5 | 4,626.3 | +2,746.3 | +2,358.1 |

### 1.5 Uncertainty Calibration & ONNX Parity

- **Upper-quartile model error (`y >= P75`)**: $\sigma_{\text{model}} = 2,124.79\text{ MW}$, AR(1) $\rho_{\text{peak}} = 0.5937$.
- **Horizon NWP + total uncertainty**: $\sigma_{\text{meteo}}(1..5) = [1160.90, 1593.67, 2238.12, 2832.11, 3621.26]\text{ MW}$, total $\sigma_{\text{peak}}(1..5) = [2421.25, 2656.03, 3086.09, 3540.57, 4198.60]\text{ MW}$.
- **ONNX export & parity**: `data/reference/lgbm_peak_residual_load_v2.onnx` (`122,362` bytes, single `tensor(float)` output `variable`), `max_abs_err = 0.0703 MW`, `mean_abs_err = 0.0197 MW` over `971` rows.

---

## Part 2 — White / Blue 6h–6h Mean Residual Load Model (`2026-12-31`)

### 2.1 Dataset, Features & Preprocessing

- **Source dataset**: `data/processed/tempo_v2_full_year_dataset.parquet` (`3,407` daily rows, `186` columns, `2017-09-01` .. `2026-12-29`, `2.5 MB` / `2,531,055` bytes, built `2026-12-31`, Sep 1 – Aug 31, `0` NaNs).
- **Target**: `mean_residual_load_6h6h_mw` — 24-hour mean of `(Consommation_h - Eolien_h - Solaire_h)` from `06:00` day `D` to `05:59` day `D+1` (`Europe/Paris` local time, `>= 23` valid hours).
- **Eligibility filter**: All non-Sunday days (`is_eligible_white_day = true`, Sep 1 – Aug 31, including Saturdays and public holidays):
  - **Training / LOSO CV (`2017-2018` .. `2025-2026`)**: `2,817` rows across 9 Tempo seasons.
  - **Full evaluation & ONNX parity (`2017-2018` .. `2026-12-29`)**: `2,920` rows.
- **Validation scheme**: Leave-One-Season-Out `GroupKFold` grouped by `winter_season` (9 folds, zero intra-season leakage).
- **Preprocessing**: `SinCosTransformer` encodes `day_of_year` into $(\sin(2\pi \cdot d / 365.25), \cos(2\pi \cdot d / 365.25))$ inside the ONNX graph and passes through the remaining 22 `float32` features.
- **23 Input Features** (`V2_WHITE_FEATURE_COLUMNS`):
  - **Calendar & structural (8)**: `day_of_year`, `dayofweek`, `is_public_holiday`, `school_holidays_count`, `is_bridge_day`, `installed_wind_capacity_mw`, `installed_solar_capacity_mw`, `years_since_2017`.
  - **National 6h–6h weather & solar (6)**: `nat_temp_6h6h_mean`, `nat_temp_morning`, `nat_temp_evening`, `nat_wind_6h6h_mean`, `nat_solar_6h6h_mean` (`shortwave_radiation` weighted by regional `solar_weight` in `cities.json`), `nat_solar_mw_proxy` (`nat_solar_6h6h_mean * installed_solar_capacity_mw / 1000`).
  - **Thermal inertia (9)**: `nat_temp_mean_lag1..3`, `nat_temp_mean_3d_lag`, `nat_temp_evening_lag1..3`, `nat_temp_evening_3d_lag`, `nat_cold_wave_delta`.

### 2.2 Hyperparameter Tuning & Selected Model

28 regularized LightGBM candidates were evaluated via 9-fold Leave-One-Season-Out CV, ranked by:
$$\text{score} = 0.4 \cdot \text{RMSE}_{\text{overall}} + 0.3 \cdot \text{RMSE}_{\text{core\_winter}} + 0.3 \cdot \text{RMSE}_{\text{shoulder}}$$

| Rank | `max_depth` | `num_leaves` | `lr` | `n_est` | `min_child` | `alpha` | `lambda` | `colsample` | `tail_w` | MAE (MW) | RMSE (MW) | Winter RMSE | Shoulder RMSE | Score |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **1** | **3** | **8** | **0.05** | **450** | **25** | **5.0** | **1.0** | **1.00** | **1.5** | **1,439.1** | **1,905.0** | **2,145.2** | **1,856.2** | **1,962.4** |
| 2 | 4 | 6 | 0.05 | 350 | 15 | 0.5 | 5.0 | 1.00 | 1.5 | 1,443.4 | 1,917.0 | 2,201.6 | 1,809.1 | 1,970.0 |
| 3 | 5 | 6 | 0.04 | 450 | 25 | 1.0 | 1.0 | 0.85 | 1.0 | 1,442.0 | 1,919.1 | 2,216.8 | 1,800.7 | 1,972.9 |
| 4 | 4 | 8 | 0.04 | 450 | 15 | 0.5 | 5.0 | 0.75 | 1.0 | 1,447.0 | 1,930.2 | 2,278.5 | 1,768.3 | 1,986.1 |
| 5 | 3 | 8 | 0.04 | 350 | 25 | 1.0 | 1.0 | 0.85 | 1.5 | 1,481.1 | 1,938.6 | 2,243.9 | 1,797.2 | 1,987.8 |

(`tail_w = 1.5` applies sample weight `1.5` to training rows `>= P75` of `mean_residual_load_6h6h_mw`; `subsample = 0.8`, `subsample_freq = 1`.)

### 2.3 Leave-One-Season-Out CV Results

| Slice | Samples | MAE (MW) | RMSE (MW) | Bias (MW) | $R^2$ |
|---|---:|---:|---:|---:|---:|
| **Overall (Sep–Aug non-Sundays)** | 2,817 | 1,439.1 | 1,905.0 | -289.8 | 0.969 |
| **Core winter (Nov–Mar)** | 1,166 | 1,656.6 | 2,145.2 | -338.0 | 0.951 |
| **Shoulder months (Sep–Oct, Apr–Jun)** | 1,172 | 1,392.1 | 1,856.2 | -282.3 | 0.883 |
| **Summer (Jul–Aug)** | 479 | 1,024.4 | 1,308.1 | -190.6 | 0.906 |
| **Saturdays & public holidays** | 550 | 1,336.4 | 1,745.3 | +31.6 | 0.970 |
| **Top decile (`>= 62,046 MW`)** | 282 | 1,799.7 | 2,246.4 | -1,192.4 | — |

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

### 2.4 Feature Ablation Study (9-Fold LOSO CV)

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

### 2.5 Uncertainty Calibration & ONNX Parity

- **Active White regime (`Oct–Jun` non-Sundays, `y >= P50`)**: $\sigma_{\text{model}} = 2,084.11\text{ MW}$, AR(1) $\rho_{\text{mean}} = 0.7341$.
- **NWP perturbation assumptions**: Temperature `0.7..2.5 °C`, Wind `3.5..11.5 km/h`, Solar relative RMSE `12%, 16%, 20%, 24%, 28%` (`J+1..J+5`).
  - $\sigma_{\text{meteo}}(1..5) = [1484.00, 2039.18, 2677.12, 3386.77, 4072.95]\text{ MW}$
  - Total $\sigma_{\text{mean}}(1..5) = [2558.47, 2915.78, 3392.71, 3976.64, 4575.20]\text{ MW}$
- **ONNX export & parity**: `data/reference/lgbm_mean_residual_load_6h6h_v2.onnx` (`222,422` bytes, single `tensor(float)` output `variable`), `max_abs_err = 0.0703 MW`, `mean_abs_err = 0.0189 MW` over `2,920` rows.

---

## Part 3 — Joint Bivariate Calibration, 3-Color Backtest & Locked UI Thresholds (`2026-12-31`)

- **Cross-target residual correlation** (`932` shared eligible winter workdays):
  - $\rho_{\text{peak}} = 0.5937$, $\rho_{\text{mean}} = 0.7341$, $\rho_{\text{peak,mean}} = 0.7322$, stationary innovation correlation $\tilde{\rho} = 0.7559$.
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
