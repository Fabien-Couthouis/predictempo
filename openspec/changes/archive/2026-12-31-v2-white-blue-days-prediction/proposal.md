# Proposal

## Why

PredicTempo V2 currently predicts only `P(Jour Rouge)` on winter workdays (November 1 – March 31) and collapses all non-red days into an opaque `BLUE_OR_WHITE` outcome. Under RTE's official 2026–2027 Tempo methodology (`methode_selection_couleurtempo_2026-11-18.pdf`), **White days** (43/year, eligible year-round September 1 – August 31 except Sundays) follow a distinct physical metric — the **24-hour mean residual load from 06:00 day D to 06:00 day D+1** — compared against a recalibrated linear threshold coupled to the combined 65-day White+Red stock. Extending the V2 physical-hybrid engine to predict all three Tempo colors (`Bleu`, `Blanc`, `Rouge`) year-round gives users actionable forecasts across the entire Tempo season without degrading existing Red-day accuracy.

## What Changes

- **Full-year data & solar ingestion**: Extend ODRÉ eCO2mix processing to compute `mean_residual_load_6h6h_mw` (06:00 D to 05:59 D+1 `Europe/Paris`) alongside `peak_residual_load_mw`, add causal `installed_solar_capacity_mw` (with a 2026–2027 projection), add regional `solar_weight` per city in `cities.json`, ingest hourly `shortwave_radiation` from Open-Meteo Archive, and emit a companion full-year dataset (`tempo_v2_full_year_dataset.parquet`) while keeping `tempo_v2_winter_dataset.parquet` untouched.
- **RTE 2026–2027 White-day rules**: Embed validated White threshold parameters (`A = 92100 MW`, `B = 225 MW/jour`, `C = 375 MW/jour`, `43` White quota, `65` combined White+Red quota, Sundays-only exclusion, end-of-season `Vidage` clearing) into `data/reference/thresholds_2026_2027.json`, verified cell-for-cell against `data/raw/rte/tableauseuils_tempoblanc_2627.xlsx`.
- **Dedicated second ONNX model (Option A2)**: Keep `lgbm_peak_residual_load_v2.onnx` completely unchanged for Red/PP, and train a second lightweight physical LightGBM regressor (`lgbm_mean_residual_load_6h6h_v2.onnx` + `model_config_white.json`) targeting `mean_residual_load_6h6h_mw` over all non-Sunday days (Sep 1 – Aug 31, including Saturdays and public holidays) with solar irradiance, installed solar capacity, and `is_public_holiday`.
- **Joint bivariate 3-state AR(1) Monte Carlo**: Extend both the Python reference engine and the TypeScript mobile engine to sample correlated `(peak, mean_6h6h)` horizon errors (2x2 Cholesky + AR(1) temporal persistence) and propagate coupled `(redStock, whiteStock)` quotas across 1,000 trajectories to produce calibrated `P(Blue)`, `P(White)`, and `P(Red)` summing to `1.0`.
- **3-color backtest & Precision/Recall threshold sweep**: Extend counterfactual replay, out-of-time evaluation (including live 2026–2027 Sep–Dec White/Blue actuals), golden parity vectors (`mc_golden_vectors.json`), and add a Precision / Recall / Alert-Rate threshold sweep table (overall and split by `J+1..J+2` vs `J+3..J+5`) so the user can select final config-driven `red_moderate_threshold`, `red_high_threshold`, and `white_decision_threshold` operating points.
- **Mobile weather, season state & UI updates**:
  - Fetch `shortwave_radiation` and `forecast_days = 7` in Open-Meteo mobile forecasts so `J+5` covers the exact `06:00 D .. 05:59 D+1` window.
  - Track `seasonWhiteDaysCount` (since September 1) in `redDaysRetriever.tsx` (both `/api/joursTempo` and `/api/stats` fallback).
  - Run both ONNX models in parallel in `onnxPrediction.tsx`.
  - Rename the mobile header from `"Les Jours Rouges"` to **`"PredicTempo"`**, remove internal `"V2"` wording from the loading screen (`"Calcul des prévisions..."`), display clean predicted **`Blue` / `White` / `Pink` (borderline Red) / `Red`** cards (retaining the `checkmark-circle` icon for official RTE and Layer 0 deterministic days), and expand on tap to show a **3-color proportional probability bar with percentages** (`Bleu / Blanc / Rouge`) plus MW vs threshold details or deterministic French reason.
- **Explicitly out of scope**: Polling RTE J-2 early *Période de Pointe (PP)* signals (`backlog.md` item #2) remains deferred to a future change.

## Capabilities

### New Capabilities
- `mean-residual-load-modeling`: Full-year non-Sunday physical LightGBM regression model targeting `mean_residual_load_6h6h_mw` with solar irradiance, installed solar capacity, public-holiday indicator, Leave-One-Season-Out CV, bivariate residual uncertainty calibration ($\sigma_{\text{mean}}(h)$, $\rho_{\text{mean}}$, $\rho_{\text{peak,mean}}$), and single-output ONNX export parity.

### Modified Capabilities
- `energy-and-weather-ingestion`: Compute `mean_residual_load_6h6h_mw` from ODRÉ eCO2mix, attach seasonal `installed_solar_capacity_mw`, add per-city `solar_weight` in `cities.json`, ingest Open-Meteo hourly `shortwave_radiation` with 6h–6h aggregation, and emit a validated full-year dataset alongside the winter dataset.
- `rte-tempo-2026-thresholds`: Extend `thresholds_2026_2027.json` schema, validator, and calendar evaluators with the RTE 2026–2027 linear White-day threshold parameters (`A, B, C`), Sundays-only eligibility (`is_eligible_white_day`), 43/65 stock rules, and end-of-season `Vidage` clearing.
- `counterfactual-tempo-backtest`: Extend counterfactual replay, Python reference Monte Carlo simulator, backtest metrics, Precision/Recall threshold sweeps, and golden parity vectors to coupled 3-color (`BLUE`, `WHITE`, `RED`) full-year predictions.
- `openmeteo-hourly-forecast`: Add hourly `shortwave_radiation`, extend `forecast_days` to `7` (`nDaysToPredict + 2`), and emit exact `06:00 D .. 05:59 D+1` national weather/solar features alongside existing calendar-day peak features.
- `tempo-season-state`: Extend `TempoSeasonState` to compute and expose `seasonWhiteDaysCount` consumed since September 1 from `/api/joursTempo?periode=<YYYY-YYYY>` and `/api/stats` fallback.
- `hybrid-tempo-decision-engine`: Run parallel Red (`peak`) and White (`mean_6h6h`) local ONNX sessions, execute bivariate 3-state AR(1) Monte Carlo returning `P(Blue)`, `P(White)`, `P(Red)` with config-driven thresholds, rename the app header to `PredicTempo`, and render Blue/White/Pink/Red cards with a 3-color tap-to-expand probability bar.

## Impact

- **Python pipeline**: `src/predictempo/data/odre.py`, `cities.py`, `openmeteo.py`, `calendar_fr.py`, `thresholds.py`, `build_dataset.py`, `features.py`, `modeling.py` (or sibling `modeling_white.py`), `decision_engine.py`, `backtest.py`, and corresponding `tests/test_*.py` suites.
- **Shared reference & bundled mobile assets**: `data/reference/cities.json`, `wind_capacity_mw.json`, `thresholds_2026_2027.json`, `lgbm_mean_residual_load_6h6h_v2.onnx` (~120 KB), `model_config_white.json`, `mc_golden_vectors.json` (mirrored to `predictempo-app/assets/`). Existing `lgbm_peak_residual_load_v2.onnx` remains untouched.
- **Mobile app**: `predictempo-app/services/frenchCalendar.ts`, `weatherForecastRetriever.tsx`, `redDaysRetriever.tsx`, `tempoDecisionEngine.ts`, `onnxPrediction.tsx`, `app/(tabs)/red_days_prediction.tsx`, and Jest tests under `predictempo-app/services/__tests__/` and `app/(tabs)/__tests__/`.
- **External APIs**: Open-Meteo archive/forecast requests add `shortwave_radiation` and `forecast_days=7` (free tier, no auth change); `api-couleur-tempo.fr` already returns White days (`codeJour = 2`) on the existing season endpoint.
- **Documentation**: Update `docs/modeling_and_probabilities.md`, `docs/data_pipeline_v2.md`, and `backlog.md`.
