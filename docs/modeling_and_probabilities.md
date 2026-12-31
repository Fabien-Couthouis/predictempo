# PredicTempo V2 Modeling & Probability Estimation

Starting November 1, 2026, RTE/CRE replaced the historical EDF Tempo red-day formula with the unified *Période de Pointe (PP)* capacity rule driven by the **daily hourly peak of residual load in MW** ($\max_h(\text{Consumption}_h - \text{Wind}_h - \text{Solar}_h)$), while **Tempo White days** (43/year, eligible year-round September 1 – August 31 except Sundays) compare the **24-hour mean residual load from `06:00` day `D` to `06:00` day `D+1`** (`mean_residual_load_6h6h_mw`) against a linear threshold coupled to the combined 65-day White+Red stock.

Instead of predicting discrete color labels directly (like V1), PredicTempo V2 combines **two specialized physical regression models** (`peak` for Red/PP and `mean_6h6h` for White/Blue) with a **deterministic regulatory engine** and a **correlated bivariate AR(1) Monte Carlo simulation** to produce calibrated `P(Blue)`, `P(White)`, and `P(Red)` probabilities summing to `1.0` for `J+1..J+5`.

## End-to-End Architecture

```mermaid
flowchart LR
    A["Open-Meteo Hourly Forecasts\n(11 cities, past_days=3, forecast_days=7\ntemp, wind, shortwave_radiation)"] --> B1["Layer 1a: Peak ONNX LGBMRegressor\n(21 features -> peak_residual_load_mw)"]
    A --> B2["Layer 1b: Mean 6h-6h ONNX LGBMRegressor\n(23 features -> mean_residual_load_6h6h_mw)"]
    C["RTE Season State\n(redStock, whiteStock, streak, official J+1)"] --> D["Layer 2: 1,000-Trajectory Bivariate\nAR(1) Monte Carlo Simulation"]
    B1 --> D
    B2 --> D
    E["Bivariate Uncertainty Config\nsigma_peak(1..5), sigma_mean(1..5)\nrho_peak, rho_mean, rho_peak_mean"] --> D
    F["RTE 2026-2027 Rules\n(PP + White thresholds, tunnels, Vidage)"] --> D
    D --> G["P(Blue), P(White), P(Red) for J+1..J+5\n+ Layer 0 deterministic flags"]
```

## 1. Layer 1 — Physical Load Regression (Dual ONNX Models)

### 1.1 Peak Residual Load Model (Red / PP)

- **Model**: `Pipeline([SinCosTransformer, LGBMRegressor])` exported to ONNX and slimmed with `onnxslim` (`lgbm_peak_residual_load_v2.onnx`, ~120 KB).
- **Target**: Continuous daily peak residual load `peak_residual_load_mw` (`float32`, output shape `[N, 1]`).
- **Training window**: Eligible winter workdays across Tempo seasons `2017-2018` through `2025-2026` (`932` rows), evaluated via **Leave-One-Winter-Out `GroupKFold`**.
- **21 input features** (`data/reference/model_config_v2.json`):
  - **Calendar & regime (6)**: `day_of_year` ($\sin/\cos$ period `365.25`), `dayofweek`, `school_holidays_count`, `is_bridge_day`, `installed_wind_capacity_mw`, `years_since_2017`.
  - **National weighted weather (6)**: `nat_temp_morning`, `nat_temp_evening`, `nat_temp_mean`, `nat_wind_morning`, `nat_wind_evening`, `nat_wind_mean` (aggregated over 11 cities from `cities.json` with `load_weight` and `wind_weight`).
  - **Thermal inertia & cold-wave features (9)**: `J-1..J-3` lags and 3-day rolling means for mean/evening temperatures, plus `nat_cold_wave_delta`.

### 1.2 Full-Year 6h–6h Mean Residual Load Model (White / Blue)

- **Model**: Dedicated `Pipeline([SinCosTransformer, LGBMRegressor])` exported to `lgbm_mean_residual_load_6h6h_v2.onnx` (`222,422` bytes; `data/reference/model_config_white.json`), leaving `lgbm_peak_residual_load_v2.onnx` completely untouched.
- **Target**: Continuous 24-hour mean residual load `mean_residual_load_6h6h_mw` over `06:00 D .. 05:59 D+1` (`Europe/Paris`, `>= 23` valid hours).
- **Training scope & CV**: All non-Sunday days (`is_eligible_white_day = true`, Sep 1 – Aug 31, including Saturdays and public holidays) across 9 Tempo seasons `2017-2018` through `2025-2026` (`2,817` training rows; `2,920` total non-Sunday rows through Dec 2026), evaluated via **Leave-One-Season-Out `GroupKFold`** by `winter_season`.
- **Hyperparameter selection**: Deterministic regularized search over 28 candidates minimizing `0.4 * overall_rmse + 0.3 * core_winter_rmse + 0.3 * shoulder_rmse`. Selected configuration:
  - `max_depth = 3`, `num_leaves = 8`, `n_estimators = 450`, `learning_rate = 0.05`, `min_child_samples = 25`, `subsample = 0.8`, `colsample_bytree = 1.0`, `reg_alpha = 5.0`, `reg_lambda = 1.0`, `tail_weight = 1.5` (applied to rows `>= P75` of `mean_residual_load_6h6h_mw`).
- **23 input features** (`data/reference/model_config_white.json["feature_columns"]`):
  - **Calendar & structural (8)**: `day_of_year` ($\sin/\cos$ period `365.25`), `dayofweek`, `is_public_holiday`, `school_holidays_count`, `is_bridge_day`, `installed_wind_capacity_mw`, `installed_solar_capacity_mw`, `years_since_2017`.
  - **National 6h–6h weather & solar (6)**: `nat_temp_6h6h_mean`, `nat_temp_morning`, `nat_temp_evening`, `nat_wind_6h6h_mean`, `nat_solar_6h6h_mean` (Open-Meteo `shortwave_radiation` weighted by regional `solar_weight` in `cities.json`), `nat_solar_mw_proxy` (`nat_solar_6h6h_mean * installed_solar_capacity_mw / 1000`).
  - **Thermal inertia (9)**: `nat_temp_mean_lag1..3`, `nat_temp_mean_3d_lag`, `nat_temp_evening_lag1..3`, `nat_temp_evening_3d_lag`, `nat_cold_wave_delta`.
- **ONNX numerical parity**: Verified against the scikit-learn/LightGBM reference pipeline across all `2,920` non-Sunday rows (`max_abs_err = 0.0703 MW`, `mean_abs_err = 0.0189 MW`).

#### White Model Leave-One-Season-Out CV Results

| Slice | Samples | MAE (MW) | RMSE (MW) | Bias (MW) | $R^2$ |
|---|---:|---:|---:|---:|---:|
| **Overall (Sep–Aug non-Sundays)** | 2,817 | 1,439.1 | 1,905.0 | -289.8 | 0.969 |
| **Core winter (Nov–Mar)** | 1,166 | 1,656.6 | 2,145.2 | -338.0 | 0.951 |
| **Shoulder months (Sep–Oct, Apr–Jun)** | 1,172 | 1,392.1 | 1,856.2 | -282.3 | 0.883 |
| **Summer (Jul–Aug)** | 479 | 1,024.4 | 1,308.1 | -190.6 | 0.906 |
| **Saturdays & public holidays** | 550 | 1,336.4 | 1,745.3 | +31.6 | 0.970 |
| **Top decile (`>= 62,046 MW`)** | 282 | 1,799.7 | 2,246.4 | -1,192.4 | — |

Per-season OOF accuracy is strongest in recent post-2020 seasons (`2020-2021` to `2025-2026`: MAE `1,091.5–1,392.3 MW`, RMSE `1,402.0–1,812.1 MW`), while `2018-2019` (pre-COVID structural demand shift, bias `-2,056.2 MW`) and `2019-2020` (COVID lockdown shock, RMSE `2,693.2 MW`) account for most of the historical variance.

#### White Model Feature Ablation Insights (LOSO CV)

| Variant | Features | Overall RMSE (MW) | $\Delta$ RMSE | Shoulder RMSE (MW) | Sat/Holiday RMSE (MW) |
|---|---:|---:|---:|---:|---:|
| **Full-Year White V2 (active)** | 23 | **1,905.0** | **0.0** | **1,856.2** | **1,745.3** |
| `- Solar MW proxy` | 22 | 1,939.4 | +34.3 | 1,897.8 | 1,717.7 |
| `- All solar features` | 20 | 2,023.5 | +118.4 | 1,970.1 | 1,858.7 |
| `- Cyclical day_of_year` | 22 | 2,062.8 | +157.8 | 1,843.8 | 1,881.1 |
| `- Public holiday indicator` | 22 | 2,074.3 | +169.2 | 2,056.8 | 2,481.7 |
| `- Thermal inertia lags` | 14 | 2,220.7 | +315.6 | 2,129.1 | 2,115.6 |
| `- 6h-6h wind speed` | 22 | 3,025.5 | +1,120.4 | 2,931.3 | 2,979.2 |
| `- Structural capacities & trend` | 19 | 4,215.2 | +2,310.1 | 3,771.1 | 3,825.2 |

Key takeaways:
- Removing `is_public_holiday` degrades Saturday/holiday RMSE by `+736.4 MW` (`1,745.3 -> 2,481.7 MW`).
- Solar irradiance + installed PV capacity (`nat_solar_6h6h_mean`, `installed_solar_capacity_mw`, `nat_solar_mw_proxy`) improve overall RMSE by `118.4 MW` and shoulder-month RMSE by `114.0 MW`.

## 2. Bivariate Uncertainty Calibration ($\sigma_p(h)$, $\sigma_m(h)$, $\rho_p$, $\rho_m$, $\rho_{pm}$)

There is **no post-hoc probability calibration** (such as Platt scaling or isotonic regression); calibration is handled upstream via empirical OOF residual variance, NWP sensitivity propagation, and cross-target correlation:

1. **Peak model residual & AR(1) persistence (`model_config_v2.json`)**:
   - $\sigma_{\text{peak,model}} = \text{std}(y_{\text{peak}} - \hat{y}_{\text{peak,OOF}} \mid y_{\text{peak}} \ge P_{75}) = 2124.79\text{ MW}$, $\rho_{\text{peak}} = 0.5937$.
   - NWP assumptions: `NWP_TEMP_RMSE_C` (`0.7, 1.0, 1.4, 1.9, 2.5 °C`) and `NWP_WIND_RMSE_KMH` (`3.5, 5.0, 7.0, 9.0, 11.5 km/h`), perturbed 20× per row with 85% synoptic / 15% local city noise + lag propagation.

2. **White 6h–6h model residual, AR(1) persistence & solar NWP propagation (`model_config_white.json`)**:
   - $\sigma_{\text{mean,model}} = 2084.11\text{ MW}$ computed over the active White-threshold regime (Oct–Jun non-Sundays with $y_{\text{mean}} \ge P_{50}$).
   - $\rho_{\text{mean}} = 0.7341$ (consecutive-day lag-1 autocorrelation of OOF residuals).
   - Adds relative solar irradiance perturbation `NWP_SOLAR_REL_RMSE_BY_HORIZON` (`12%, 16%, 20%, 24%, 28%` for `J+1..J+5`), updating both `nat_solar_6h6h_mean` and `nat_solar_mw_proxy`.

3. **Cross-target residual correlation**:
   - Estimated on `932` shared eligible winter workdays (`2017-2018..2025-2026`):
     $$\rho_{\text{peak,mean}} = 0.7322, \qquad \tilde{\rho} = \frac{\rho_{\text{peak,mean}}(1 - \rho_{\text{peak}}\rho_{\text{mean}})}{\sqrt{(1 - \rho_{\text{peak}}^2)(1 - \rho_{\text{mean}}^2)}} = 0.7559$$

| Horizon | Peak $\sigma_{\text{model}}$ | Peak $\sigma_{\text{meteo}}(h)$ | **Peak Total $\sigma_p(h)$** | Mean $\sigma_{\text{model}}$ | Mean $\sigma_{\text{meteo}}(h)$ | **Mean Total $\sigma_m(h)$** |
|---|---|---|---|---|---|---|
| `J+1` | 2,125 MW | 1,161 MW | **2,421 MW** | 2,084 MW | 1,484 MW | **2,558 MW** |
| `J+2` | 2,125 MW | 1,594 MW | **2,656 MW** | 2,084 MW | 2,039 MW | **2,916 MW** |
| `J+3` | 2,125 MW | 2,238 MW | **3,086 MW** | 2,084 MW | 2,677 MW | **3,393 MW** |
| `J+4` | 2,125 MW | 2,832 MW | **3,541 MW** | 2,084 MW | 3,387 MW | **3,977 MW** |
| `J+5` | 2,125 MW | 3,621 MW | **4,199 MW** | 2,084 MW | 4,073 MW | **4,575 MW** |

## 3. Layer 0 — Deterministic Regulatory Rules (Red & White)

Within each day evaluation (`evaluateSingleDayTempoColor` / `evaluate_single_day_tempo_color`):

1. **Official `J+1` color**: If RTE has already published `BLUE`, `WHITE`, or `RED` for tomorrow, that color is applied deterministically and updates `redStock`, `whiteStock`, and `redStreak`.
2. **Red / PP precedence**: On eligible winter workdays (Nov 1 – Mar 31, Mon–Fri, excluding French public holidays, Dec 24, Dec 31), check annual quota (`22`), monthly cumulative tunnel (`Nov [0,3]`, `Dec [6,6]`, `Jan [13,19]`, `Feb [20,22]`, `Mar [22,22]`), 5-day streak cap, end-of-month forced clearing (*apurement forcé*), and $y^{\text{peak,sim}}_h \ge \text{seuil\_ajusté}(j, \text{simRedStock})$.
3. **White / Blue evaluation** (when not Red; resets `redStreak = 0`):
   - **Sunday**: Always deterministically `BLUE`.
   - **White quota exhausted** (`simWhiteStock >= 43`): `BLUE`.
   - **End-of-season forced clearing (`Vidage`)**: If remaining non-Sunday days through August 31 (inclusive) $\le (43 - \text{simWhiteStock})$, force `WHITE`.
   - **Combined 65-day stock**: Let $s_{\text{rem}} = 65 - (\text{simRedStock} + \text{simWhiteStock})$. If $s_{\text{rem}} \le 0$, `BLUE`; otherwise `WHITE` iff:
     $$y^{\text{mean,sim}}_h \ge \text{seuil\_blanc}(j, s_{\text{rem}}) = 92100 - 225 \cdot j - 375 \cdot s_{\text{rem}}$$
     where $j \in \{1..366\}$ is the Tempo season day index (`Sep 1 = 1`), verified cell-for-cell against `tableauseuils_tempoblanc_2627.xlsx`.

## 4. Layer 2 — Bivariate AR(1) Monte Carlo Simulation

The engine runs **`N = 1,000` correlated 5-day trajectories** initialized with `(seasonRedStock, seasonWhiteStock, consecutiveRedDays)`. For each trajectory and horizon $h = 1..5$:

1. Draw two independent standard normals $(\varepsilon_{p,h}, \varepsilon_{m,h})$ via deterministic `Mulberry32` + Box-Muller (always drawn even on Layer 0 days for stream invariance).
2. Sample correlated standardized errors with exact marginal $\mathcal{N}(0, 1)$ and stationary cross-target correlation $\rho_{pm}$:
   - At $h = 1$: $z_{p,1} = \varepsilon_{p,1}$, $z_{m,1} = \rho_{pm}\varepsilon_{p,1} + \sqrt{1 - \rho_{pm}^2}\,\varepsilon_{m,1}$.
   - At $h \ge 2$:
     $$u_{p,h} = \varepsilon_{p,h}, \qquad u_{m,h} = \tilde{\rho}\varepsilon_{p,h} + \sqrt{1 - \tilde{\rho}^2}\,\varepsilon_{m,h}$$
     $$z_{p,h} = \rho_p z_{p,h-1} + \sqrt{1 - \rho_p^2}\,u_{p,h}, \qquad z_{m,h} = \rho_m z_{m,h-1} + \sqrt{1 - \rho_m^2}\,u_{m,h}$$
3. Simulate $y^{\text{peak,sim}}_h = \hat{y}^{\text{peak}}_h + \sigma_p(h) z_{p,h}$ and $y^{\text{mean,sim}}_h = \hat{y}^{\text{mean}}_h + \sigma_m(h) z_{m,h}$, apply Layer 0/threshold rules, and propagate `(simRedStock, simWhiteStock, simRedStreak)` into day $h + 1$.
4. Aggregate trajectory counts into `P(Blue)`, `P(White)`, and `P(Red)` summing to `1.0`.

### 3-Color Probabilistic Backtest & Locked UI Thresholds

- **9-Season LOWO (`2017-2018..2025-2026`, `n = 16,345`)**: Multi-class Brier `0.0572`, PR-AUC `0.9993` (`BLUE`), `0.9433` (`WHITE`), `0.9142` (`RED`).
- **Live OOT (`2026-2027` Sep–Dec, `n = 590`)**: Multi-class Brier `0.0840`, PR-AUC `0.9989` (`BLUE`), `0.8962` (`WHITE`), `0.8220` (`RED`).
- **Locked UI decision thresholds** (`model_config_white.json["ui_thresholds"]`):
  - `red_moderate_threshold = 0.20` (Pink warning card: `95.7%` Red recall, `66.1%` precision on LOWO).
  - `red_high_threshold = 0.50` (Solid Red card: `77.0%` Red recall, `85.5%` precision on LOWO).
  - `white_decision_threshold = 0.45` (White vs Blue when `P(Red) < 0.20`: `87.3%` White recall, `85.8%` precision, `43.7` predicted days/year).

## Key References

- Peak modeling & calibration: `src/predictempo/modeling.py`, `data/reference/model_config_v2.json`
- White 6h–6h modeling & bivariate calibration: `src/predictempo/modeling_white.py`, `data/reference/model_config_white.json`
- Training & CV results (both models): `docs/model_training_results.md`
- Python reference decision engine: `src/predictempo/decision_engine.py`
- 3-color backtest & threshold sweeps: `src/predictempo/backtest.py`
- TypeScript mobile decision engine: `predictempo-app/services/tempoDecisionEngine.ts`
- Cross-language parity fixtures: `data/reference/mc_golden_vectors.json`
