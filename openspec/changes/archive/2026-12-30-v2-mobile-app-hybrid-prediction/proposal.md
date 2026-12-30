# Proposal

## Why

The React Native / Expo app (`predictempo-app`) currently feeds a V1 binary classifier ONNX model and exhibits several critical issues uncovered during codebase audit: (1) a 1-day alignment bug where Open-Meteo weather for `[J..J+3]` is paired with calendar dates `[J+1..J+4]`, (2) only 4 future days displayed instead of 5 (`J+1..J+5`), (3) `models: "meteofrance_seamless"` returning `null` values starting on `J+4` morning (ARPEGE ~102h horizon limit), (4) missing `REIMS` coordinates and no wind or thermal inertia inputs, (5) no awareness of Tempo season/monthly red-day stock or consecutive streaks, and (6) UI probability display showing `P(predicted class)` instead of `P(Jour Rouge)`. Migrating to V2.0 requires wiring hourly Open-Meteo forecasts, full season Tempo counters, the new MW regressor `.onnx`, and a local TypeScript RTE 2026 rule + Monte Carlo engine.

## What Changes

- **Tempo Season State Service (`redDaysRetriever.tsx`)**: Replace sequential 5-day last-week HTTP polling and non-expiring global caches with single-request season history/stats retrieval (`/api/joursTempo?periode=...` + `/api/stats` fallback) and date/11:00-CET-aware caching to compute cumulative season red days (since Nov 1), current-month red days, active consecutive red-day streak, and official `J` / `J+1` colors.
- **Hourly Open-Meteo Service & Bug Fixes (`weatherForecastRetriever.tsx`)**: Switch to hourly `temperature_2m` and `wind_speed_100m` using shared coordinates from `cities.json` (including `REIMS` and `RENNES`), `&past_days=3` for stateless `J-1..J-3` thermal inertia, `&forecast_days=6` (`timezone: "Europe/Paris"`) to cover `J` plus all 5 future horizons `J+1..J+5` with exact date matching (fixing the V1 1-day shift bug), and an NWP model selection (`best_match` or `ecmwf_ifs025`) free of `meteofrance_seamless` `J+4`/`J+5` `null` values.
- **BREAKING (ONNX Wrapper & 3-Layer Decision Engine)**: Refactor `onnxPrediction.tsx` and extract a pure TypeScript RTE 2026 + Monte Carlo engine (`tempoDecisionEngine.ts`) executing:
  - **Layer 0 (0% / 100% deterministic overrides)**: weekends, French public holidays, Dec 24 & Dec 31, annual/monthly ceiling exhaustion, 5-consecutive-red-day cap, end-of-month forced stock clearing (*apurement forcé*), and official `J+1` color when published.
  - **Layer 1 (Physical ONNX regression)**: build the 21-feature `[5, 1]` `float32` tensor schema matching `model_config_v2.json` (`day_of_year`, `dayofweek`, `school_holidays_count`, `is_bridge_day`, `installed_wind_capacity_mw`, `years_since_2017`, plus 15 national weighted weather & thermal inertia aggregates computed from the 11 `cities.json` cities; ~120 KB) and infer `peak_residual_load_mw` for `J+1..J+5`.
  - **Layer 2 (AR(1) Monte Carlo simulation)**: simulate 1,000 correlated 5-day trajectories using $\sigma(h)$ and $\rho$ from `model_config_v2.json`, updating simulated red-day stock and guide-curve-adjusted thresholds (`thresholds_2026_2027.json`) day-by-day to output calibrated `P(Jour Rouge)` and per-horizon deterministic Layer 0 flags/reasons.
- **UI & Unit Test Suite (`red_days_prediction.tsx`, Jest)**: Display `Aujourd'hui` + 5 predicted days (`J+1..J+5`), use 3-tier risk visual styling (soft green `< 0.20`, rose `0.20 <= p < 0.55`, red `>= 0.55` or official `RED`, reserving white `#FFFFFF` exclusively for official Tempo White days) with a right-aligned `checkmark-circle` icon on confirmed days (official RTE or deterministic Layer 0), and provide tap-to-expand progressive disclosure showing `P(Jour Rouge)` alongside either predicted GW peak vs adjusted threshold or the explicit French deterministic Layer 0 / official RTE reason, plus Jest unit and Python-parity tests.

## Capabilities

### New Capabilities
- `tempo-season-state`: Retrieval, computation, and date-aware caching of Tempo season red-day counters (cumulative, monthly, consecutive streak) and official `J`/`J+1` colors.
- `openmeteo-hourly-forecast`: Multi-city hourly Open-Meteo retrieval (`temperature_2m`, `wind_speed_100m`) with `past_days=3` and 5-day ahead `Europe/Paris` aggregation without horizon `null`s or date-shift skew.
- `hybrid-tempo-decision-engine`: Three-layer local TypeScript prediction pipeline combining deterministic RTE 2026 rules, ONNX `peak_residual_load_mw` inference, and 1,000-trajectory AR(1) Monte Carlo stock simulation, surfaced in the mobile UI for `Aujourd'hui` + `J+1..J+5`.

### Modified Capabilities

## Impact

- **Mobile app services & UI**: Modifies `predictempo-app/services/redDaysRetriever.tsx`, `predictempo-app/services/weatherForecastRetriever.tsx`, `predictempo-app/services/onnxPrediction.tsx`, and `predictempo-app/app/(tabs)/red_days_prediction.tsx`; adds pure TS modules for French calendar/holidays, RTE 2026 rules, and Monte Carlo simulation.
- **Bundled assets**: Replaces `predictempo-app/assets/neural_networks/lgbm_model_red_days_2026_01_14.onnx` with the V2 regression `.onnx` model and bundles `cities.json`, `thresholds_2026_2027.json`, and `model_config_v2.json` produced by the preceding changes.
- **Testing**: Adds unit and golden-vector parity tests under `predictempo-app/**/__tests__/` executable via `yarn test` (`jest-expo`).
