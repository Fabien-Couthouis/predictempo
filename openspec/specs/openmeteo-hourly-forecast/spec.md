# openmeteo-hourly-forecast Specification
## Purpose

Fetches multi-city hourly Open-Meteo weather series (`temperature_2m` and `wind_speed_100m`) with 3-day lookback (`past_days=3`) and 5-day lookahead (`J+1..J+5`) in `Europe/Paris` time, computing peak-hour and thermal-inertia features identically to the Python training pipeline.

## Requirements

### Requirement: Multi-city hourly forecast and 3-day history retrieval without horizon nulls
The weather forecast service SHALL query Open-Meteo using the bundled `cities.json` coordinates (including `REIMS` and `RENNES`) for hourly `temperature_2m` and `wind_speed_100m` with `past_days=3`, `forecast_days=6`, and `timezone="Europe/Paris"`, using an NWP model configuration (`best_match` or `ecmwf_ifs025`) that provides complete non-null hourly coverage through the end of `J+5`.

#### Scenario: Complete hourly series through J+5 evening peak
- **WHEN** requesting forecasts on day `J` for horizons `J+1` through `J+5`
- **THEN** the returned hourly series covers `J-3 00:00` through `J+5 23:00` in `Europe/Paris` local time with zero `null` or `NaN` values on `J+4` and `J+5`

### Requirement: Exact calendar alignment and stateless thermal inertia aggregation
The weather feature builder SHALL align hourly buckets by explicit `Europe/Paris` `YYYY-MM-DD` date strings so each target horizon `J+h` ($h \in \{1..5\}$) receives morning-peak (08h–10h) and evening-peak (18h–20h) `temperature_2m` and `wind_speed_100m` strictly from date `J+h`, and causal `3`-day thermal inertia strictly from `[J+h-3, J+h-2, J+h-1]`.

#### Scenario: Prevention of V1 off-by-one day shift
- **WHEN** building weather features on day `J` for tomorrow (`J+1`) through `J+5`
- **THEN** `J`'s daytime hours are used exclusively as the `1`-day lag (`(J+1) - 1`) for `J+1`'s thermal inertia and never as `J+1`'s direct forecast weather

#### Scenario: Stateless J+1 thermal inertia from past_days=3
- **WHEN** the app launches cold with no local database or cached weather history
- **THEN** `J+1`'s 3-day thermal inertia is computed directly from `[J-2, J-1, J]` returned via `past_days=3`
