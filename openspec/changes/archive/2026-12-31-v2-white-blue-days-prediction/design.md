# Design

## Context

PredicTempo V2 predicts `P(Jour Rouge)` on winter workdays (Nov 1 – Mar 31) via a 3-layer hybrid architecture: Layer 0 deterministic RTE 2026 PP rules, Layer 1 a 21-feature ONNX LightGBM regressor (`lgbm_peak_residual_load_v2.onnx`, 120 KB) predicting `peak_residual_load_mw`, and Layer 2 a 1,000-trajectory AR(1) Monte Carlo simulator mirrored bit-for-bit between Python (`src/predictempo/decision_engine.py`) and TypeScript (`predictempo-app/services/tempoDecisionEngine.ts`).

See [proposal.md](proposal.md) for motivation and capability scope. Extending V2 to full-year 3-color prediction (`Bleu`, `Blanc`, `Rouge`) introduces three structural constraints derived from RTE's 2026–2027 documentation (`methode_selection_couleurtempo_2026-11-18.pdf`, `tableauseuils_tempoblanc_2627.xlsx`):

1. **Distinct physical target**: White days compare the **24h mean residual load from `06:00 D` to `06:00 D+1`** (`mean_residual_load_6h6h_mw`) against a linear threshold, whereas Red/PP compares daily hourly **peak** residual load (`peak_residual_load_mw`). Empirically (ODRÉ 2024–2026), `peak - mean_6h6h` varies by 7.6–9.6 GW with ~1.8 GW RMSE, and midday solar averages 4.1–6.4 GW in March–June.
2. **Coupled quotas & asymmetric calendar rules**: White days (43/year) run September 1 – August 31 excluding **Sundays only** (Saturdays, non-Sunday public holidays, and Dec 24/31 are eligible; no streak cap). Every Red OR White draw decrements the shared combined stock $s_{\text{rem}} = 65 - (n_{\text{red}} + n_{\text{white}})$, raising `seuil_blanc` by `+375` MW, while `whites_consumed == 43` independently caps White even when Red quota remains (which occurred before Red exhaustion in 4 of the last 5 counterfactual winters).
3. **Single-screen mobile UX**: `predictempo-app` renders a single 6-day card list (`Aujourd'hui` + `J+1..J+5`), requiring glanceable safety signaling for expensive Red days alongside full 3-color transparency.

## Goals / Non-Goals

**Goals:**
- Predict calibrated `P(Blue)`, `P(White)`, and `P(Red)` summing to `1.0` year-round (Sep 1 – Aug 31) with zero regression to the existing Red peak ONNX model.
- Capture intraday solar impact on `mean_residual_load_6h6h_mw` via Open-Meteo `shortwave_radiation`, regional `solar_weight`, and seasonal `installed_solar_capacity_mw`.
- Maintain bit-exact PRNG (`Mulberry32` + Box-Muller) and `<= 1e-6` probability parity between Python and TypeScript across all 3 colors.
- Make UI alert thresholds (`red_moderate_threshold`, `red_high_threshold`, `white_decision_threshold`) config-driven and selectable from an empirical OOF Precision/Recall sweep before final mobile lock-in.

**Non-Goals:**
- Retraining or modifying `lgbm_peak_residual_load_v2.onnx` or `tempo_v2_winter_dataset.parquet`.
- Polling RTE J-2 early *Période de Pointe (PP)* signals (`backlog.md` #2).
- Adding multi-tab navigation or persistent local SQLite weather storage to the mobile app.

## Decisions

### 1. Dual Specialized ONNX Models (Option A2) over Single Peak-to-Mean Bridge or Multi-Output ONNX

- **Decision**: Keep `lgbm_peak_residual_load_v2.onnx` untouched for Red/PP and add a second slimmed single-output ONNX regressor (`lgbm_mean_residual_load_6h6h_v2.onnx`, ~120 KB) + `model_config_white.json` specifically targeting `mean_residual_load_6h6h_mw` across all non-Sunday days (Sep 1 – Aug 31).
- **Alternatives considered**:
  - *Single peak model + peak-to-mean bridge*: Adds ~1.8 GW structural conversion RMSE, struggles with spring midday solar variance, and risks diluting winter-peak Red accuracy if retrained on full-year Saturdays/holidays.
  - *Single multi-output ONNX*: `MultiOutputRegressor(LGBMRegressor)` internally wraps two independent boosters anyway (same ~240 KB footprint), adds `skl2onnx` converter complexity, and forces both heads to share training rows, feature sets, and `tail_weight`.
- **Rationale**: Zero regression risk to Red predictions, clean separation of solar/holiday features into the White model, negligible mobile overhead (+~120 KB asset, parallel `Promise.all` inference < 5 ms).

### 2. Full-Year Dataset Companion & 6h–6h Solar-Aware Features

- **Decision**: Keep `tempo_v2_winter_dataset.parquet` intact and generate a companion `tempo_v2_full_year_dataset.parquet` (Sep 1 – Aug 31, seasons `2017-2018..2026-2027`). Extend Open-Meteo archive & mobile forecast queries with hourly `shortwave_radiation` and `forecast_days = 7` (`nDaysToPredict + 2`) so `J+5`'s exact `06:00 D .. 05:59 D+1` (`Europe/Paris`) window is complete. Add regional `solar_weight` per city in `cities.json` (weighted toward French PV capacity regions: Nouvelle-Aquitaine, Occitanie, PACA, Auvergne-Rhône-Alpes) and `installed_solar_capacity_mw` (causal prior-year ODRÉ value + 2026 projection in `wind_capacity_mw.json`).
- **Feature schema (`model_config_white.json`)**:
  - Calendar & structural (8): `day_of_year` (encoded via `SinCosTransformer`, period `365.25`), `dayofweek`, `is_public_holiday`, `school_holidays_count`, `is_bridge_day`, `installed_wind_capacity_mw`, `installed_solar_capacity_mw`, `years_since_2017`.
  - National 6h–6h weather & solar (6): `nat_temp_6h6h_mean`, `nat_temp_morning`, `nat_temp_evening`, `nat_wind_6h6h_mean`, `nat_solar_6h6h_mean` (W/m², weighted by `solar_weight`), `nat_solar_mw_proxy` (`nat_solar_6h6h_mean * installed_solar_capacity_mw / 1000.0`, validated via feature ablation).
  - Thermal inertia (9): causal `J-1..J-3` temperature lags and 3-day rolling means (`nat_temp_mean_lag1..3`, `nat_temp_mean_3d_lag`, `nat_temp_evening_lag1..3`, `nat_temp_evening_3d_lag`, `nat_cold_wave_delta`).
- **Alternative considered**: Reusing calendar `0h–24h` weather without solar irradiance. Rejected because solar averages 4.1–6.4 GW in March–June (10.6% of White days fall in Apr–Jun) and `00:00–05:59` of `D+1` is trivially available with `forecast_days = 7`.

### 3. White Threshold Representation inside `thresholds_2026_2027.json`

- **Decision**: Add a compact `white_thresholds` block inside `data/reference/thresholds_2026_2027.json`:
  ```json
  "white_thresholds": {
    "source_workbook": "tableauseuils_tempoblanc_2627.xlsx",
    "annual_quota": 43,
    "combined_quota": 65,
    "season_start_mm_dd": "09-01",
    "excluded_weekday": 6,
    "coeff_a_mw": 92100.0,
    "coeff_b_mw_per_day": 225.0,
    "coeff_c_mw_per_stock": 375.0
  }
  ```
  During build/validation in `thresholds.py`, assert `A - B * j - C * s_rem` matches every numeric cell in `tableauseuils_tempoblanc_2627.xlsx` (`0` mismatches) and that `Vidage` occurs iff `remaining_non_sundays_until_aug31(d, inclusive=True) <= remaining_white_quota`.
- **Alternative considered**: Serializing the 365 x 65 Excel grid as JSON (~200 KB). Rejected because the RTE formula is exact closed-form and 3 numbers make annual RTE updates trivial and atomic alongside Red thresholds.

### 4. Bivariate Stationary AR(1) Monte Carlo Engine (Python & TypeScript Parity)

- **Decision**: Extend the 1,000-trajectory Monte Carlo simulator to sample correlated standardized errors $(z_{p,h}, z_{m,h})$ with exact marginal $\mathcal{N}(0, 1)$ and stationary cross-target correlation $\rho_{pm} = \rho_{\text{peak,mean}}$ at every horizon $h = 1..5$:
  - Draw two independent standard normals $(\varepsilon_{p,h}, \varepsilon_{m,h})$ via `Mulberry32` + Box-Muller on **every** `(trajectory, h)` iteration (stream-invariant even on Layer 0 days).
  - At $h = 1$:
    $$z_{p,1} = \varepsilon_{p,1}, \qquad z_{m,1} = \rho_{pm}\varepsilon_{p,1} + \sqrt{1 - \rho_{pm}^2}\,\varepsilon_{m,1}$$
  - At $h \ge 2$, using innovation correlation $\tilde{\rho} = \text{clip}\!\left(\frac{\rho_{pm}(1 - \rho_p \rho_m)}{\sqrt{(1 - \rho_p^2)(1 - \rho_m^2)}},\, -0.999,\, 0.999\right)$:
    $$u_{p,h} = \varepsilon_{p,h}, \qquad u_{m,h} = \tilde{\rho}\varepsilon_{p,h} + \sqrt{1 - \tilde{\rho}^2}\,\varepsilon_{m,h}$$
    $$z_{p,h} = \rho_p z_{p,h-1} + \sqrt{1 - \rho_p^2}\,u_{p,h}, \qquad z_{m,h} = \rho_m z_{m,h-1} + \sqrt{1 - \rho_m^2}\,u_{m,h}$$
  - Simulated loads: $y^{\text{peak,sim}}_h = \hat{y}^{\text{peak}}_h + \sigma_{\text{peak}}(h) z_{p,h}$ and $y^{\text{mean,sim}}_h = \hat{y}^{\text{mean}}_h + \sigma_{\text{mean}}(h) z_{m,h}$.
  - Per-day precedence inside each trajectory:
    1. If `h == 1` and official `known_tomorrow_color` is `RED`/`WHITE`/`BLUE`: apply official color, update `simRedStock`, `simWhiteStock`, `simRedStreak`.
    2. Else evaluate Red/PP rule (`evaluateSingleDayRte2026`) on $y^{\text{peak,sim}}_h$. If RED -> increment `simRedStock` & `simRedStreak`.
    3. Else reset `simRedStreak = 0`, and evaluate White rule:
       - If Sunday (`dow == 6`) or `simWhiteStock >= 43` -> BLUE.
       - Else if `remainingNonSundaysUntilAug31(d, inclusive=True) <= (43 - simWhiteStock)` -> WHITE (`Vidage`), increment `simWhiteStock`.
       - Else compute `s_rem = 65 - (simRedStock + simWhiteStock)`; if $y^{\text{mean,sim}}_h \ge A - B \cdot j - C \cdot s_{\text{rem}}$ -> WHITE, increment `simWhiteStock`; else BLUE.
- **Calibration**: Estimate $\sigma_{\text{mean,model}}$ from Leave-One-Season-Out OOF residuals (computed over upper-active regime around White thresholds, e.g., Oct–Jun non-Sundays where `mean_6h6h` is near/above threshold), $\rho_{\text{mean}}$ from consecutive-day OOF residuals, $\rho_{\text{peak,mean}}$ from paired OOF residuals on shared eligible winter workdays, and $\sigma_{\text{mean,meteo}}(h)$ via spatially correlated NWP perturbations of temperature, wind, and relative solar irradiance (`~12%` at `J+1` to `~28%` at `J+5`).

### 5. Empirical Precision/Recall Threshold Selection & Mobile UI Mapping

- **Decision**:
  - Store `red_moderate_threshold`, `red_high_threshold`, and `white_decision_threshold` in `model_config_white.json` (or shared `ui_thresholds` block), eliminating the hard-coded `HIGH_RISK_THRESHOLD = 0.55` in `onnxPrediction.tsx`.
  - Include an explicit workflow checkpoint after running the 3-color OOF backtest: print Precision / Recall / Alert-Rate sweep tables across `0.05..0.85` (step `0.05`) for overall, `J+1..J+2`, and `J+3..J+5`, pause for user selection (e.g., `>= 90%` or `>= 95%` Red recall with highest precision), and persist the chosen thresholds into config before finalizing mobile UI tests.
  - **Mobile card mapping (`red_days_prediction.tsx`)**:
    - Header: `"PredicTempo"`.
    - Loading copy: `"Calcul des prévisions..."` (removing internal `"V2"` wording from all user-facing UI text).
    - Confirmed days (official RTE or Layer 0 deterministic with single color `== 1.0`): official color styling (`BLUE` `#44d3ca`, `WHITE` `#FFFFFF`, `RED` `#e53935`) + right-aligned `checkmark-circle`.
    - Predicted days at rest (no legacy green):
      - `P(Red) >= red_high_threshold` -> **Red** (`#e53935`)
      - `red_moderate_threshold <= P(Red) < red_high_threshold` -> **Pink / rose** (`#fde2e4`) — preserves recall-oriented Red safety warning whether the non-Red fallback is White or Blue
      - `P(Red) < red_moderate_threshold` -> **White** (`#FFFFFF`) if `P(White) >= white_decision_threshold` (or `P(White) >= P(Blue)` when `white_decision_threshold == 0.5`), else **Blue** (`#44d3ca`)
    - Tap-to-expand disclosure:
      - Renders a horizontal **3-color proportional bar** (Blue / White / Red segments) with exact labels `Bleu X% · Blanc Y% · Rouge Z%`.
      - Shows MW detail line when threshold-driven (e.g., `Pic X,X/Y,Y GW · Moy A,A/B,B GW` in winter when both models evaluate thresholds, or `Moy. 6h-6h : A,A GW · Seuil ~B,B GW` outside winter / on Saturdays & holidays) OR the explicit French deterministic/official reason (`Couleur officielle RTE`, `Dimanche (toujours bleu)`, `Quota blanc 43/43 atteint`, `Apurement forcé de fin de saison`, etc.).

### 6. Season State & Caching (`redDaysRetriever.tsx`)

- **Decision**: Add `seasonWhiteDaysCount` to `TempoSeasonState`, counted over `dateStr >= "${seasonStartYear}-09-01" && dateStr <= referenceDate` where `codeJour === 2` (while keeping `seasonRedDaysCount` counted from `${seasonStartYear}-11-01`). Update the `/api/stats` fallback to read `joursBlancsConsommes` (or `43 - joursBlancsRestants`), and include `seasonWhiteDaysCount` in the `onnxPrediction.tsx` cache key.

## Risks / Trade-offs

- **[Open-Meteo archive re-download time / rate limits]** → Re-downloading 10 years of hourly data with `shortwave_radiation` for 11 cities requires ~22 chunked API calls; reuse existing exponential backoff + `0.35s` pacing in `openmeteo.py`, and preserve backwards compatibility for existing columns.
- **[`shortwave_radiation` availability at `J+6 00:00..05:00`]** → Open-Meteo `best_match` provides 7–16 day hourly coverage for `shortwave_radiation` (and nighttime 00:00–05:00 radiation is `0.0 W/m²`), mitigating horizon nulls; add explicit validation and unit test coverage in `weatherForecastRetriever.test.ts`.
- **[Seasonal solar capacity growth (`2017` ~7.6 GW vs `2026` ~35 GW)]** → Strong multi-year PV growth could cause non-stationary bias if ignored; explicitly include causal `installed_solar_capacity_mw` and test `nat_solar_mw_proxy` in Leave-One-Season-Out feature ablation.
- **[Pink card ambiguity when 43/43 Whites are spent]** → In 4 of 5 recent winters, White quota exhausted before Red quota, turning late-winter Pink days into Red-or-Blue instead of Red-or-White; the tap-to-expand 3-color proportional bar immediately surfaces `Bleu 70% · Blanc 0% · Rouge 30%` without cluttering the card at rest.
- **[Bivariate stationary innovation correlation bound]** → If empirical $|\rho_{pm}|$ is very high while $\rho_p \ne \rho_m$, $\tilde{\rho}$ can theoretically approach `±1`; clamping $\tilde{\rho} \in [-0.999, 0.999]$ guarantees positive definiteness and finite `Math.sqrt(1 - rhoTilde * rhoTilde)`.

## Migration Plan

1. **Data & reference artifacts**: Extend `cities.json` (`solar_weight`), `wind_capacity_mw.json` (2026 solar projection), `openmeteo.py` (`shortwave_radiation` + 6h–6h features), `odre.py` (`mean_residual_load_6h6h_mw`), `thresholds.py` (`white_thresholds`), and build `tempo_v2_full_year_dataset.parquet`. Verify all existing winter & peak-model tests still pass.
2. **Model training & backtest**: Train and export `lgbm_mean_residual_load_6h6h_v2.onnx` + `model_config_white.json`, implement bivariate 3-state Python `decision_engine.py`, run full-year 3-color backtest + Precision/Recall threshold sweep, and pause at the user threshold-selection checkpoint.
3. **Lock thresholds & export parity assets**: Write user-selected thresholds into config, regenerate `mc_golden_vectors.json`, and sync reference JSON/ONNX assets into `predictempo-app/assets/`.
4. **Mobile services & UI**: Update `frenchCalendar.ts`, `weatherForecastRetriever.tsx`, `redDaysRetriever.tsx`, `tempoDecisionEngine.ts`, `onnxPrediction.tsx`, and `red_days_prediction.tsx`; verify full `pytest` and `yarn test` suites pass.
5. **Rollback**: Existing `lgbm_peak_residual_load_v2.onnx` and `tempo_v2_winter_dataset.parquet` are never overwritten, so reverting the branch cleanly restores V2.0.0 Red-only behavior.
