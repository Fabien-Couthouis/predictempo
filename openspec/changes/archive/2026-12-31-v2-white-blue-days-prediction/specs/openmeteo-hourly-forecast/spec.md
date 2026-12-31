# Spec Delta

## ADDED Requirements

### Requirement: Tempo-day 06:00-06:00 weather and solar feature aggregation
The weather feature builder SHALL compute Tempo-day `06:00 D .. 05:59 D+1` (`Europe/Paris`) national weighted temperature (`load_weight`), wind speed (`wind_weight`), and `shortwave_radiation` (`solar_weight`) aggregates plus 6h–6h thermal inertia features for each horizon `J+1..J+5` alongside the existing calendar-day peak features, matching the Python training pipeline feature schema identically.

#### Scenario: J+5 Tempo-day window spans into J+6 early morning
- **WHEN** building features on day `J` for horizon `J+5`
- **THEN** `J+5`'s 6h–6h weather and solar features aggregate hours `06:00..23:00` of `J+5` together with hours `00:00..05:00` of `J+6` in `Europe/Paris` time with zero missing values
- **AND** `J+1..J+5` calendar-day peak features remain identical to the existing V2 Red peak feature contract

## MODIFIED Requirements

### Requirement: Multi-city hourly forecast and 3-day history retrieval without horizon nulls
The weather forecast service SHALL query Open-Meteo using the bundled `cities.json` coordinates (including `REIMS` and `RENNES`) for hourly `temperature_2m`, `wind_speed_100m`, and `shortwave_radiation` with `past_days=3`, `forecast_days=7` (`nDaysToPredict + 2`), and `timezone="Europe/Paris"`, using an NWP model configuration (`best_match` or `ecmwf_ifs025`) that provides complete non-null hourly coverage through at least `J+6 05:00`.

#### Scenario: Complete hourly series through J+5 evening peak
- **WHEN** requesting forecasts on day `J` for horizons `J+1` through `J+5`
- **THEN** the returned hourly series covers `J-3 00:00` through `J+5 23:00` in `Europe/Paris` local time with zero `null` or `NaN` values on `J+4` and `J+5`

#### Scenario: Complete hourly series through J+6 early morning
- **WHEN** requesting forecasts on day `J` for horizons `J+1` through `J+5` with `forecast_days=7`
- **THEN** the returned hourly series extends through at least `J+6 05:00` in `Europe/Paris` local time with zero `null` or `NaN` values for `temperature_2m`, `wind_speed_100m`, and `shortwave_radiation`
