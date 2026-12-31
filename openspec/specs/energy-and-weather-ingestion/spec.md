# energy-and-weather-ingestion Specification

## Purpose

Ingests, aggregates, and merges ODRÉ electricity grid series (eCO2mix residual load and annual installed wind capacity) with Open-Meteo Historical hourly weather across a shared city-coordinate registry to build leak-free winter datasets for `peak_residual_load_mw` modeling and counterfactual backtesting.

## Requirements

### Requirement: Daily peak residual load computation from ODRÉ eCO2mix
The pipeline SHALL ingest `eco2mix-national-cons-def` and `eco2mix-national-tr` in `Europe/Paris` local time, deduplicate overlapping timestamps by prioritizing `cons-def`, filter out sub-hourly rows where `consommation`, `eolien`, or `solaire` is null, aggregate valid sub-hourly points into hourly means, and compute daily `peak_residual_load_mw` as `max_h(Consommation_h - Eolien_h - Solaire_h)` over hours 00..23.

#### Scenario: Sub-hourly 15-minute null rows in historical eCO2mix
- **WHEN** an eCO2mix day contains `:00` and `:30` populated values alongside `:15` and `:45` null entries
- **THEN** the pipeline drops the null sub-hourly rows before computing each hourly mean
- **AND** computes `peak_residual_load_mw` from the 24 non-null hourly residual load values without propagating `NaN`

#### Scenario: Seamless consolidation across definitive and real-time datasets
- **WHEN** a winter season spans dates covered by `eco2mix-national-cons-def` and recent months only available in `eco2mix-national-tr`
- **THEN** the pipeline merges both sources without duplicate timestamps, preferring `eco2mix-national-cons-def` whenever both exist
- **AND** retains daily peak `prevision_j1` alongside realized load for demand-response (*effacement*) error diagnostics

### Requirement: Seasonal installed wind capacity attachment
The pipeline SHALL ingest `parc-national-annuel-prod-eolien-solaire` and attach an `installed_wind_capacity_mw` value to every dataset date without future leakage, supporting an explicit configuration entry for the ongoing winter when the annual ODRÉ record is not yet published.

#### Scenario: Historical winter date capacity lookup
- **WHEN** building dataset rows for a historical winter date between 2017 and 2025
- **THEN** the pipeline assigns `installed_wind_capacity_mw` using the known annual/seasonal national installed wind capacity in MW with no null values

#### Scenario: Current 2026-2027 season capacity fallback
- **WHEN** `parc-national-annuel-prod-eolien-solaire` only lists years up to `2025`
- **THEN** the pipeline resolves `2026`–`2027` `installed_wind_capacity_mw` from the versioned reference configuration so training and mobile serving use the exact same scalar

### Requirement: Shared city coordinate registry
The system SHALL maintain a single versioned JSON registry (`data/reference/cities.json`) defining city identifiers, latitudes, longitudes, `load_weight`, `wind_weight`, and regional `solar_weight` shared across Python historical ingestion and mobile forecast retrieval, including `REIMS` and `RENNES` alongside the core metropolitan consumption centers.

#### Scenario: Registry validation includes key wind and load cities
- **WHEN** the shared city registry is loaded by the data pipeline or mobile app
- **THEN** every configured city has finite metropolitan France `latitude` and `longitude` coordinates and positive `load_weight`, `wind_weight`, and `solar_weight` values summing to `1.0` across all cities
- **AND** both `REIMS` and `RENNES` are present with identical coordinates and weights in Python and mobile bundles

### Requirement: Open-Meteo Historical hourly peak and thermal inertia features
The pipeline SHALL fetch hourly `temperature_2m`, `wind_speed_100m`, and `shortwave_radiation` from Open-Meteo Historical Weather (`Europe/Paris`) from October 2016 onward for all cities in `cities.json`, deriving daily morning-peak (08:00–10:00) and evening-peak (18:00–20:00) aggregations, Tempo-day `06:00 D .. 05:59 D+1` national temperature, wind, and solar irradiance aggregates, plus causal `J-1..J-3` rolling temperature inertia features.

#### Scenario: Thermal inertia on November 1 without NaN
- **WHEN** computing `J-1..J-3` rolling temperature features for November 1 of any winter season
- **THEN** the pipeline uses the ingested late-October (`Oct 29..31`) weather rows so November 1 has complete lag features with zero `NaN`s

#### Scenario: Thermal inertia on September 1 without NaN
- **WHEN** computing `J-1..J-3` rolling temperature features for September 1 of any Tempo season
- **THEN** the pipeline uses the preceding late-August (`Aug 29..31`) weather rows so September 1 has complete lag features with zero `NaN`s

#### Scenario: Causal lag calculation
- **WHEN** computing thermal inertia features for day `J`
- **THEN** rolling lags `J-1`, `J-2`, and `J-3` depend strictly on observations prior to day `J`

#### Scenario: Tempo-day 6h-6h solar and weather aggregation
- **WHEN** aggregating hourly Open-Meteo data for Tempo day `D`
- **THEN** 6h–6h national temperature, wind, and solar irradiance features aggregate hours `06:00..23:00` of day `D` and `00:00..05:00` of day `D+1` weighted by `load_weight`, `wind_weight`, and `solar_weight` respectively

### Requirement: Clean merged winter dataset output
The pipeline SHALL merge the daily ODRÉ target table, installed wind capacity, Open-Meteo weather features, and RTE 2026 calendar eligibility flag (`is_eligible_red_day`) into a validated winter dataset (November 1 to March 31) containing zero missing feature or target values.

#### Scenario: Merged winter dataset integrity check
- **WHEN** the merge pipeline completes for winters 2017–2018 through 2026–2027
- **THEN** the output dataset contains zero `NaN` values across all target and feature columns
- **AND** each row carries both `is_eligible_red_day` (for filtering eligible training workdays) and full winter continuity (for seasonal backtest replay)

### Requirement: Daily 06:00-06:00 mean residual load computation from ODRÉ eCO2mix
The ODRÉ ingestion pipeline SHALL also compute `mean_residual_load_6h6h_mw` for each Tempo day `D` as the mean of hourly `(Consommation_h - Eolien_h - Solaire_h)` from `06:00` inclusive on day `D` through `05:59` on day `D+1` in `Europe/Paris` local time, requiring at least 23 valid hourly observations in that 24-hour window.

#### Scenario: Tempo billing-day 6h-6h mean alignment across midnight
- **WHEN** computing `mean_residual_load_6h6h_mw` for calendar date `D`
- **THEN** hours `06:00..23:00` of date `D` and hours `00:00..05:00` of date `D+1` in `Europe/Paris` time are averaged into date `D`
- **AND** days with fewer than 23 valid hourly residual-load observations in that window are excluded

### Requirement: Seasonal installed solar capacity attachment
The pipeline SHALL attach a causal `installed_solar_capacity_mw` scalar to every dataset date from ODRÉ `parc-national-annuel-prod-eolien-solaire` using the known prior-year capacity for each Tempo season `YYYY-(YYYY+1)`, with a versioned reference projection for the ongoing `2026-2027` season when ODRÉ has not yet published `2026`.

#### Scenario: Causal solar capacity lookup across historical and current seasons
- **WHEN** building dataset rows for Tempo seasons 2017–2018 through 2026–2027
- **THEN** every row receives a positive finite `installed_solar_capacity_mw` matching the versioned reference JSON without future leakage or null values

### Requirement: Clean merged full-year dataset output
The pipeline SHALL produce a validated full-year Tempo dataset (`tempo_v2_full_year_dataset.parquet`) spanning September 1 through August 31 for seasons 2017–2018 onward with zero `NaN` values, containing `peak_residual_load_mw`, `mean_residual_load_6h6h_mw`, `installed_solar_capacity_mw`, 6h–6h weather and solar features, and both `is_eligible_red_day` and `is_eligible_white_day` flags, while preserving the existing winter dataset (`tempo_v2_winter_dataset.parquet`).

#### Scenario: Full-year dataset integrity across all 12 months
- **WHEN** the full-year dataset build completes for Tempo seasons 2017–2018 through 2026–2027
- **THEN** the output covers September 1 through August 31 (including Saturdays, Sundays, public holidays, and shoulder/summer months) with zero `NaN` values across all target and feature columns
- **AND** `tempo_v2_winter_dataset.parquet` continues to pass all existing winter integrity invariants
