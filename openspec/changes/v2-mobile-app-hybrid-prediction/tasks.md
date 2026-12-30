# Tasks

## 1. Bundled Reference Configs & French Calendar Utilities

- [x] 1.1 Bundle `cities.json`, `thresholds_2026_2027.json`, `holidays_fr.json`, `model_config_v2.json`, and `lgbm_peak_residual_load_v2.onnx` into `predictempo-app/assets/`, and verify TypeScript JSON imports resolve cleanly with `npx tsc --noEmit`
- [x] 1.2 Implement pure TypeScript French calendar and RTE 2026 eligibility utilities (`predictempo-app/services/frenchCalendar.ts`) covering public holidays, Easter Monday, Dec 24 & Dec 31 exclusions, bridge days, Zone A/B/C school holiday counts, `dayOfYear`, and remaining eligible workdays in month; verify with Jest unit tests across 2026–2028 dates

## 2. Tempo Season State Service (`redDaysRetriever.tsx`)

- [x] 2.1 Refactor `predictempo-app/services/redDaysRetriever.tsx` to fetch `/api/joursTempo?periode=<YYYY-YYYY>` (with `/api/stats` cross-check/fallback), compute `seasonRedDaysCount`, `monthRedDaysCount`, `consecutiveRedDays`, `todayColor`, and `tomorrowColor` in `Europe/Paris` time, and apply date/11:00-CET-aware TTL caching without caching errors; verify with Jest unit tests using mocked API responses (pre-11h unknown tomorrow, post-11h red tomorrow, streak boundaries, transient HTTP failure)

## 3. Hourly Open-Meteo Forecast Service (`weatherForecastRetriever.tsx`)

- [x] 3.1 Refactor `predictempo-app/services/weatherForecastRetriever.tsx` to load coordinates from `cities.json` (including `REIMS` and `RENNES`), query hourly `temperature_2m` and `wind_speed_100m` with `past_days=3`, `forecast_days=6`, and `timezone="Europe/Paris"` (using `best_match` / configured NWP model without `meteofrance_seamless` `J+4`/`J+5` nulls), and bucket strictly by `YYYY-MM-DD` to compute morning/evening peak and `J-1..J-3` inertia features for `J+1..J+5`; verify with Jest unit tests proving zero 1-day shift and zero `NaN`s

## 4. Pure TypeScript RTE 2026 + AR(1) Monte Carlo Engine & ONNX Integration

- [x] 4.1 Implement `predictempo-app/services/tempoDecisionEngine.ts` with Layer 0 deterministic overrides (official `J+1` color, calendar exclusions, monthly/annual ceilings, 5-consecutive-day cap, end-of-month forced clearing) and Layer 2 seedable 1,000-trajectory Mulberry32/Box-Muller AR(1) Monte Carlo stock simulation; verify with Jest unit tests for all Layer 0 edge cases plus exact `1e-6` parity against `mc_golden_vectors.json`
- [x] 4.2 Refactor `predictempo-app/services/onnxPrediction.tsx` to assemble `[5, 1]` `float32` tensors matching `model_config_v2.json`, run the V2 `.onnx` regressor for `J+1..J+5` MW peaks, invoke `tempoDecisionEngine`, and use date-aware non-error caching; verify with Jest unit tests mocking `InferenceSession`

## 5. Six-Day Mobile UI & End-to-End Checks

- [x] 5.1 Update `predictempo-app/app/(tabs)/red_days_prediction.tsx` to render 6 days (`Aujourd'hui` + `J+1..J+5`) responsively, display true `P(Jour Rouge)` (`0.0%–100.0%`) on press, and avoid double-overriding `J+1` outside the engine; verify component rendering test, `npx tsc --noEmit`, `yarn lint`, and `yarn test --watchAll=false` all pass

## 6. 21-Feature Model Sync & Progressive-Disclosure Risk UI

- [x] 6.1 Sync tuned 21-feature V2 artifacts (`lgbm_peak_residual_load_v2.onnx` and `model_config_v2.json`) from `data/reference/` into `predictempo-app/assets/`, verify 21-tensor ONNX assembly in `onnxPrediction.tsx`, and verify `1e-6` parity against updated `data/reference/mc_golden_vectors.json`
- [x] 6.2 Expose deterministic Layer 0 flags, French reasons, risk levels, and `Officiel`/`Certain` badges in `tempoDecisionEngine.ts` & `onnxPrediction.tsx`, and update `red_days_prediction.tsx` with 3-tier visual risk styling, badges, and tap-to-expand progressive disclosure (`P(Jour Rouge)` + GW peak vs threshold OR explicit Layer 0 reason); verify with Jest tests, `npx tsc --noEmit`, `yarn lint`, and `yarn test --watchAll=false`
