# Design

## Context

See `proposal.md` for full problem statement. Codebase inspection of `predictempo-app` uncovered six concrete issues in V1 that this design resolves alongside the V2 architecture shift:
1. **1-day weather/calendar offset bug**: `weatherForecastRetriever.tsx` requests `forecast_days: nDaysToPredict` (returning `[J, J+1, J+2, J+3]`), while `onnxPrediction.tsx` loops `i = 1..nDaysToPredict` (`[J+1, J+2, J+3, J+4]`), pairing day `J+k-1`'s weather with day `J+k`'s calendar features.
2. **4 future days instead of 5**: `red_days_prediction.tsx` sets `nDaysToDisplay = 5` (`Aujourd'hui` + `J+1..J+4`) and calls `areRedDays(4)`. V2 requires `Aujourd'hui` + `J+1..J+5` (`nDaysToDisplay = 6`, `nDaysToPredict = 5`).
3. **`meteofrance_seamless` `null` cliff on `J+4`/`J+5`**: Live API testing confirmed `models: "meteofrance_seamless"` returns `null` for both `temperature_2m` and `wind_speed_100m` starting around `+102h` (`J+4 08:00`), which would feed `NaN` into ONNX for `J+4` and `J+5`.
4. **Missing `REIMS` coordinate**: `cityNameToLatitudeLongitude` lacks `REIMS` (`UndefinedCityError`).
5. **Fragile Tempo history & sticky failure caches**: `isThereOneRedDayLastWeek` issues 5 sequential HTTP calls for the prior civil week and caches forever in module globals (`colorCache`, `predictionCache`), including caching all-zero dummy predictions on transient errors.
6. **Inverted UI probability display**: `onnxPrediction.tsx` line 116 extracts `probs[i * 2 + label]`, so a green card with `8%` red-day risk displayed `92.0%` when pressed.

## Goals / Non-Goals

**Goals:**
- Keep the RTE 2026 rule + AR(1) Monte Carlo engine in **100% pure TypeScript** (zero React Native / Expo / ONNX imports) so `yarn test` runs fast deterministic unit and Python-parity tests in Node/Jest.
- Guarantee <50 ms total local inference + 1,000-trajectory Monte Carlo latency on mobile devices (5,000 scalar arithmetic iterations take <2 ms in Hermes JS).
- Bundle shared JSON artifacts (`cities.json`, `thresholds_2026_2027.json`, `model_config_v2.json`, `holidays_fr.json`) directly from the common contract generated in Changes 1 & 2.

**Non-Goals:**
- Persistent local storage (`AsyncStorage` / SQLite): `&past_days=3` on Open-Meteo and `/api/joursTempo?periode=...` on `api-couleur-tempo.fr` keep the app completely stateless across installs.
- RTE *Signaux PP* endpoint polling at J-2 noon (deferred to V2.1).

## Decisions

### 1. Single-call Tempo season state with smart TTL cache (`redDaysRetriever.tsx`)
- **Choice**: Compute current Tempo season string (`YYYY-(YYYY+1)`, rolling over on September 1; red-day season Nov 1–Mar 31) and fetch `GET https://www.api-couleur-tempo.fr/api/joursTempo?periode=${periode}` (which returns ~120–365 compact objects `{ dateJour, codeJour, libCouleur }` in ~8 KB, including `tomorrow` whenever published!). Retain `GET /api/stats` and `/today` + `/tomorrow` as lightweight verification/fallback.
- **State derivation**: Filter `dateJour >= "${seasonStartYear}-11-01"` and `<= todayStr` (plus `tomorrowStr` when `codeJour !== 0`) to compute `seasonRedDaysCount`, `monthRedDaysCount` (for reference month), `consecutiveRedDays` (counting backwards across contiguous red days—noting that weekends/holidays break or bound streaks per RTE workday rules; specifically RTE prohibits >5 consecutive red days, i.e., Mon–Fri = 5 max since Sat/Sun are never red!), `todayColor`, and `tomorrowColor`.
- **Cache policy**: Key by `todayStr` (`Europe/Paris`) + `ttlMs` (e.g., 15 minutes when `tomorrowColor === UNKNOWN` and local time >= 10:45 CET, 2 hours otherwise), and **never** cache thrown/error fallbacks.

### 2. Open-Meteo hourly retrieval with `best_match` (or `ecmwf_ifs025`), `past_days=3`, `forecast_days=6`
- **Choice**: Load coordinates from bundled `cities.json`. Request:
  ```ts
  {
    latitude: latitudes,
    longitude: longitudes,
    hourly: ["temperature_2m", "wind_speed_100m"],
    past_days: 3,
    forecast_days: 6, // covers J (today) + J+1..J+5
    timezone: "Europe/Paris",
  }
  ```
  Omit `"models": "meteofrance_seamless"` so Open-Meteo uses `best_match` (seamlessly blending Météo-France AROME/ARPEGE up to J+4 with ECMWF IFS through J+5 with **0 nulls**, or `ecmwf_ifs025` if configured in `model_config_v2.json` based on Phase 2/3 validation).
- **Date-keyed bucketing**: Convert each hourly timestamp into its `Europe/Paris` `YYYY-MM-DD` date key and `0..23` local hour (`Intl.DateTimeFormat('en-CA', { timeZone: 'Europe/Paris', ... })` or `utcOffsetSeconds` arithmetic verified across DST transitions), bucket into `Map<YYYY-MM-DD, HourlyBucket>`, and explicitly look up `targetDate = J+h` ($h \in \{1..5\}$) plus lags `J+h-1`, `J+h-2`, `J+h-3`. Throw a typed `FetchWeatherError` if any required bucket or hour is missing rather than silently shifting array indices!

### 3. Pure TypeScript 3-layer engine (`services/tempoDecisionEngine.ts` + `services/frenchCalendar.ts`)
- **Choice**: Separate prediction into three composable modules:
  1. `frenchCalendar.ts`: Pure functions for French metropolitan public holidays (fixed + Meeus/Jones/Butcher Easter algorithm for Easter Monday), Dec 24 & Dec 31 exclusion, bridge days (`isBridgeDay`), school holiday count from bundled compact JSON (`2025–2030`), `dayOfYear`, and remaining eligible workdays in the month (`countRemainingEligibleDaysInMonth(date)`).
  2. `onnxPrediction.tsx`: Thin orchestrator that fetches `TempoSeasonState` and `HourlyWeatherFeatures` (computed across all 11 cities from `cities.json`), assembles the 21 `[5, 1]` `float32` tensors listed in `model_config_v2.json["feature_columns"]` (6 calendar/structural + 15 national weighted weather/inertia aggregates), runs `InferenceSession` on the tuned ~120 KB V2 `.onnx` regressor to get `predictedPeakMw: number[]` (`length = 5`), and invokes `simulateRedDayProbabilities(...)` with $\sigma(1..5) = [2421.25, 2656.03, 3086.09, 3540.57, 4198.60]$, $\rho = 0.5937$, and `decision_threshold = 0.20`.
  3. `tempoDecisionEngine.ts`:
     - **Layer 0 (per trajectory step $h = 1..5$)**:
       - If $h = 1$ and `tomorrowColor !== UNKNOWN`: deterministic `isRed = (tomorrowColor === RED)` (`prob = 1.0` or `0.0`), updating initial stock & streak for $h = 2..5$!
       - If `!isEligibleRedDay(date)` or `seasonStock >= 22` or `seasonStock >= monthMaxCumul` or `consecutiveStreak >= 5`: `isRed = false`.
       - Else if `seasonStock + remainingEligibleDaysInMonth <= monthMinCumul` (*apurement forcé* — every remaining eligible day in the month MUST be red to satisfy the monthly tunnel minimum, e.g., reaching 6 by Dec 30): `isRed = true`.
     - **Layer 2 (1,000 AR(1) Monte Carlo trajectories)**:
       - Uses an injectable seedable PRNG (`mulberry32(seed)` + Box-Muller, defaulting to `Math.random` or fixed seed in deterministic mode) identical to Python's golden generator:
         $z_1 \sim \mathcal{N}(0, 1)$, $z_h = \rho z_{h-1} + \sqrt{1 - \rho^2}\epsilon_h$, $\tilde{y}_h = \hat{y}_h + \sigma(h) z_h$.
       - Evaluates $\tilde{y}_h \ge \text{seuil\_ajusté}(\text{date}_h, \text{simSeasonStock})$, updates `simSeasonStock` and `simConsecutiveStreak` along each trajectory, tracks per-horizon `thresholdCount` and non-threshold Layer 0 reasons so `deterministicLayer0[h]` is true iff `thresholdCount === 0 && (prob === 0 || prob === 1)`, and averages `redCount[h] / N_TRAJECTORIES`.

### 4. UI update in `red_days_prediction.tsx`
- **Choice**: Expand `nDaysToDisplay` from `5` to `6` (`Aujourd'hui` + 5 forecast days `J+1..J+5`, inside a responsive `ScrollView` with `minHeight: 54` cards), render official Tempo colors with a right-aligned `checkmark-circle` icon (`Ionicons`) on every confirmed day (official RTE or deterministic Layer 0), render 3-tier traffic-light + rose risk colors for predicted days (soft green `#c8f2c2` for `p < 0.20`, rose `#fde2e4` for `0.20 <= p < 0.55`, red `#e53935` for `p >= 0.55` — reserving white `#FFFFFF` exclusively for official Tempo White days) without a `Certain` badge on cards at rest, and toggle tap-to-expand progressive disclosure showing `${(probRed * 100).toFixed(1)}%` plus either `Pic prévu : X,X GW · Seuil ~Y,Y GW` (threshold-driven) or the explicit French deterministic/official reason (`Couleur officielle RTE`, `Week-end non éligible`, `Jour férié non éligible`, `24 / 31 déc. non éligible`, `Quota mensuel atteint`, `Quota annuel 22/22 atteint`, `Plafond de 5 jours rouges consécutifs`, `Apurement forcé de fin de mois`).

## Risks / Trade-offs

- **[Risk] Timezone inconsistency if user travels outside `Europe/Paris`** → Mitigation: Format all Tempo dates and Open-Meteo hour buckets explicitly in `Europe/Paris` timezone rather than relying on device-local `Date.getHours()` / `toISOString()` (note: `toISOString()` in V1 `redDaysRetriever.tsx` line 73 actually converted local midnight to UTC, shifting dates backwards by 1 day between 00:00 and 01:00 CET!).
- **[Risk] 6 day cards overflowing smaller Android viewports vertically** → Mitigation: Wrap `daysContainer` in a responsive layout / `ScrollView` or compact card margins slightly so all 6 days render cleanly without clipping.
