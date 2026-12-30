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
The system SHALL maintain a single versioned JSON registry (`data/reference/cities.json`) defining city identifiers, latitudes, and longitudes shared across Python historical ingestion and mobile forecast retrieval, including `REIMS` and `RENNES` alongside the core metropolitan consumption centers.

#### Scenario: Registry validation includes key wind and load cities
- **WHEN** the shared city registry is loaded by the data pipeline
- **THEN** every configured city has finite metropolitan France `latitude` and `longitude` coordinates
- **AND** both `REIMS` and `RENNES` are present with identical coordinates to those bundled in the mobile app

### Requirement: Open-Meteo Historical hourly peak and thermal inertia features
The pipeline SHALL fetch hourly `temperature_2m` and `wind_speed_100m` from Open-Meteo Historical Weather (`Europe/Paris`) from October 2016 onward for all cities in `cities.json`, deriving daily morning-peak (08:00–10:00) and evening-peak (18:00–20:00) aggregations plus causal `J-1..J-3` rolling temperature inertia features.

#### Scenario: Thermal inertia on November 1 without NaN
- **WHEN** computing `J-1..J-3` rolling temperature features for November 1 of any winter season
- **THEN** the pipeline uses the ingested late-October (`Oct 29..31`) weather rows so November 1 has complete lag features with zero `NaN`s

#### Scenario: Causal lag calculation
- **WHEN** computing thermal inertia features for day `J`
- **THEN** rolling lags `J-1`, `J-2`, and `J-3` depend strictly on observations prior to day `J`

### Requirement: Clean merged winter dataset output
The pipeline SHALL merge the daily ODRÉ target table, installed wind capacity, Open-Meteo weather features, and RTE 2026 calendar eligibility flag (`is_eligible_red_day`) into a validated winter dataset (November 1 to March 31) containing zero missing feature or target values.

#### Scenario: Merged winter dataset integrity check
- **WHEN** the merge pipeline completes for winters 2017–2018 through 2026–2027
- **THEN** the output dataset contains zero `NaN` values across all target and feature columns
- **AND** each row carries both `is_eligible_red_day` (for filtering eligible training workdays) and full winter continuity (for seasonal backtest replay)
