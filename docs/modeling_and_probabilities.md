# PredicTempo V2 Modeling & Probability Estimation

Starting November 1, 2026, RTE/CRE replaced the historical EDF Tempo red-day formula with the unified *Période de Pointe (PP)* capacity rule driven by the **daily hourly peak of residual load in MW** ($\max_h(\text{Consumption}_h - \text{Wind}_h - \text{Solar}_h)$), guide-curve-adjusted MW thresholds, monthly cumulative tunnels, and calendar exclusions.

Instead of predicting a binary red-day label directly (like V1), PredicTempo V2 combines a **physical regression model** with a **deterministic regulatory engine** and an **AR(1) Monte Carlo simulation** to produce calibrated red-day probabilities for `J+1..J+5`.

## End-to-End Architecture

```mermaid
flowchart LR
    A["Open-Meteo Hourly Forecasts\n(11 cities, past_days=3, forecast_days=6)"] --> B["Layer 1: ONNX LGBMRegressor\n(21 features -> peak_residual_load_mw)"]
    C["RTE Season State\n(stock, streak, official J+1)"] --> D["Layer 2: 1,000-Trajectory\nAR(1) Monte Carlo Simulation"]
    B --> D
    E["Uncertainty Config\nsigma(1..5), rho"] --> D
    F["RTE 2026-2027 Rules\n(thresholds, tunnels, exclusions)"] --> D
    D --> G["P(Red Day) for J+1..J+5\n+ Layer 0 deterministic flags"]
```

## 1. Layer 1 — Physical Load Regression (ONNX)

- **Model**: `Pipeline([SinCosTransformer, LGBMRegressor])` exported to ONNX and slimmed with `onnxslim` (`lgbm_peak_residual_load_v2.onnx`, ~120 KB).
- **Target**: Continuous daily peak residual load `peak_residual_load_mw` (`float32`, output shape `[N, 1]`).
- **Training window**: Tempo winter seasons `2017-2018` through `2025-2026`, evaluated via **Leave-One-Winter-Out `GroupKFold`** to avoid temporal leakage across consecutive winter days.
- **21 input features** (defined in `data/reference/model_config_v2.json` and mirrored verbatim in TypeScript):
  - **Calendar & regime (6)**: `day_of_year` (transformed via $\sin/\cos$ with period `365.25`), `dayofweek`, `school_holidays_count`, `is_bridge_day`, `installed_wind_capacity_mw`, `years_since_2017`.
  - **National weighted weather (6)**: `nat_temp_morning`, `nat_temp_evening`, `nat_temp_mean`, `nat_wind_morning`, `nat_wind_evening`, `nat_wind_mean` (aggregated over 11 cities from `cities.json` with load/wind weights).
  - **Thermal inertia & cold-wave features (9)**: `J-1..J-3` lags and 3-day rolling means for mean/evening temperatures, plus `nat_cold_wave_delta`.

## 2. Uncertainty Calibration ($\sigma(h)$ and $\rho$)

The point forecast $\hat{y}_h$ is paired with a horizon-dependent error standard deviation $\sigma(h)$ and a day-to-day error correlation $\rho$. There is **no post-hoc probability calibration** (such as Platt scaling or isotonic regression); calibration is handled upstream via the noise parameters in `model_config_v2.json`:

1. **Model residual error (empirical)**:
   $$\sigma_{\text{model}} = \text{std}(y - \hat{y}_{\text{OOF}} \mid y \ge P_{75}) = 2124.79 \text{ MW}$$
   Computed from out-of-fold Leave-One-Winter-Out residuals on the upper quartile of residual load.

2. **AR(1) temporal correlation (empirical)**:
   $$\rho = 0.5937$$
   Estimated as the lag-1 autocorrelation of daily out-of-fold residuals. Because model and weather errors persist from one day to the next, consecutive days are simulated with correlated noise rather than independent draws.

3. **Weather forecast error propagation (hybrid)**:
   Because historical Open-Meteo forecast archives are not bundled, representative NWP RMSE assumptions are hard-coded in `src/predictempo/modeling.py`:
   - `NWP_TEMP_RMSE_C_BY_HORIZON`: `J+1: 0.7°C`, `J+2: 1.0°C`, `J+3: 1.4°C`, `J+4: 1.9°C`, `J+5: 2.5°C`
   - `NWP_WIND_RMSE_KMH_BY_HORIZON`: `J+1: 3.5 km/h`, `J+2: 5.0 km/h`, `J+3: 7.0 km/h`, `J+4: 9.0 km/h`, `J+5: 11.5 km/h`

   These weather errors are translated into **MW** using the real model and real upper-regime days (`y >= P75`): each row is perturbed 20 times with spatially correlated noise (85% synoptic + 15% local city noise, plus lag propagation for `h >= 2`), passed back through `fitted_pipeline.predict()`, and `sigma_meteo_mw_by_horizon` is the standard deviation of `pred_perturbed - pred_base`.

4. **Combined horizon standard deviation**:
   $$\sigma(h) = \sqrt{\sigma_{\text{model}}^2 + \sigma_{\text{meteo}}(h)^2}$$
   enforced to be monotonically non-decreasing with horizon $h$:

| Horizon | $\sigma_{\text{model}}$ | $\sigma_{\text{meteo}}(h)$ | Total $\sigma(h)$ |
|---|---|---|---|
| `J+1` | 2,125 MW | 1,161 MW | **2,421 MW** |
| `J+2` | 2,125 MW | 1,594 MW | **2,656 MW** |
| `J+3` | 2,125 MW | 2,238 MW | **3,086 MW** |
| `J+4` | 2,125 MW | 2,832 MW | **3,541 MW** |
| `J+5` | 2,125 MW | 3,621 MW | **4,199 MW** |

## 3. Layer 0 — Deterministic Regulatory Rules

Before comparing load against a threshold, `evaluateSingleDayRte2026()` (`predictempo-app/services/tempoDecisionEngine.ts`) enforces hard RTE 2026–2027 rules that force a day to `0%` or `100%`:

1. Official `J+1` color already published by RTE/EDF.
2. Ineligible calendar date: outside Nov–Mar, weekends, French public holidays, Dec 24, or Dec 31.
3. Annual quota exhausted (`22/22` red days consumed).
4. Monthly cumulative ceiling reached (Nov: `3`, Dec: `6`, Jan: `19`, Feb: `22`, Mar: `22`).
5. Maximum streak of `5` consecutive red days reached.
6. End-of-month forced clearing (*apurement forcé*) when remaining eligible days in the month are required to meet the monthly cumulative minimum.

If none of those triggers apply, the day is red iff the simulated residual load meets the spring-adjusted MW threshold:

$$y^{\text{sim}}_h \ge \text{seuil\_ajusté}(j, \text{simStock})$$

where $\text{seuil\_ajusté}(j, s)$ adjusts the base RTE table value using the deviation from the guide curve $\Delta s = s - S_{\text{guide}}(j)$.

## 4. Layer 2 — AR(1) Monte Carlo Simulation

The mobile app runs **`N = 1,000` correlated 5-day trajectories** initialized with the current season red-day stock (`seasonStock`) and active consecutive red-day streak (`consecutiveRedDays`).

Within each trajectory, for horizon $h = 1..5$:

1. Draw $\varepsilon_h \sim \mathcal{N}(0, 1)$ via **Box-Muller** using a deterministic `Mulberry32` PRNG (bit-exact parity between Python and TypeScript).
2. Update the correlated standardized error:
   $$z_1 = \varepsilon_1, \qquad z_h = \rho \, z_{h-1} + \sqrt{1 - \rho^2} \, \varepsilon_h$$
   (so $\text{Var}(z_h) = 1$ for every horizon).
3. Compute the simulated daily peak load:
   $$y^{\text{sim}}_h = \hat{y}_h + \sigma(h) \cdot z_h$$
4. Run `evaluateSingleDayRte2026()` and propagate the updated `simStock` and `simStreak` into day $h+1$. Because a simulated red day at `J+1` raises the adjusted threshold (or consumes a monthly/streak slot) on `J+2..J+5`, multi-day stock coupling emerges naturally.

Finally, the displayed probability for each horizon $h$ is simply the empirical red-day frequency across trajectories:

$$P(\text{Red}_h) = \frac{\text{count}(\text{trajectory is red on day } h)}{1000}$$

## Key References

- Python modeling & calibration: `src/predictempo/modeling.py`
- Python reference decision engine: `src/predictempo/decision_engine.py`
- Exported model metadata: `data/reference/model_config_v2.json`
- TypeScript mobile decision engine: `predictempo-app/services/tempoDecisionEngine.ts`
- Cross-language parity fixtures: `data/reference/mc_golden_vectors.json`
