# Proposal

## Why

On November 1, 2026, RTE and CRE replaced the historical EDF Tempo red-day selection formula (daily normalized net load over 06:00–06:00) with the unified *Période de Pointe (PP)* capacity mechanism rule driven by the **daily hourly peak of residual load in MW** (`max_h(Consommation_h - Éolien_h - Solaire_h)`), published MW threshold tables adjusted against a guide curve, strict monthly cumulative tunnels, and new calendar exclusions (December 24 and 31). Meanwhile, the V1 data pipeline relies on broken Windows/Selenium Météo-France station scraping (`TN`/`TX` only, no wind, ending in March 2024), creating both regulatory concept drift and severe train/serve weather skew against the Open-Meteo mobile app.

## What Changes

- **BREAKING (Data Pipeline)**: Replace legacy Météo-France station scraping notebooks (`notebooks/download_meteo_data.ipynb`, `notebooks/temperature_dataset_creation.ipynb`, `notebooks/merge_meteo_red_days_data.ipynb`) with reproducible Python CLI ingestion modules using Open-Meteo Historical Weather and ODRÉ APIs.
- **ODRÉ Target & Wind Capacity Ingestion**: Ingest `eco2mix-national-cons-def` (consolidated history from 2017) and `eco2mix-national-tr` (recent/real-time through 2026–2027), handle 15-minute `null` rows via valid hourly averaging before daily `max`, compute `peak_residual_load_mw`, retain `prevision_j1` for demand-response (*effacement*) diagnostics, and attach annual/seasonal installed wind capacity from `parc-national-annuel-prod-eolien-solaire` (with explicit 2026–2027 projection/config).
- **Shared City Registry & Open-Meteo Historical Ingestion**: Establish a single versioned city-coordinate registry (`data/reference/cities.json`) shared between Python training and the React Native app—reintegrating key wind basins `REIMS` (currently missing from the app's coordinate map) and `RENNES`—and ingest hourly `temperature_2m` and `wind_speed_100m` from Open-Meteo Historical Archive (2017–2027, `Europe/Paris`) to compute morning/evening peak features (08:00–10:00, 18:00–20:00) and `J-1..J-3` thermal inertia without `NaN`s.
- **Versioned RTE 2026–2027 Thresholds & Eligibility Reference**: Introduce `data/reference/thresholds_2026_2027.json` (plus schema validation and import helper from official RTE Portail Services parameters) encoding base MW thresholds by date/stock, guide curve $S_{\text{guide}}(j)$, spring adjustment parameters, monthly cumulative tunnels (Nov: 0–3, Dec: 6, Jan: 13–19, Feb: 20–22, Mar: 22), and hard calendar exclusions (weekends, French public holidays, Dec 24, Dec 31, max 5 consecutive red days).

## Capabilities

### New Capabilities
- `energy-and-weather-ingestion`: Reproducible ingestion, hourly aggregation, and leak-free merging of ODRÉ eCO2mix residual load, installed wind capacity, and Open-Meteo Historical hourly weather across shared V2 city coordinates.
- `rte-tempo-2026-thresholds`: Versioned schema, validation, and calendar eligibility rules for RTE 2026–2027 Tempo / *Période de Pointe* MW thresholds, guide curve adjustments, and monthly cumulative tunnels.

### Modified Capabilities

## Impact

- **Python codebase**: Adds structured data pipeline package/scripts (e.g., `src/predictempo/data/` or `scripts/`) and unit tests; supersedes `notebooks/download_meteo_data.ipynb`, `notebooks/temperature_dataset_creation.ipynb`, and `notebooks/merge_meteo_red_days_data.ipynb` (allowing removal of `selenium` and `beautifulsoup4` dependencies once retired).
- **Data & shared assets**: Creates `data/reference/cities.json` and `data/reference/thresholds_2026_2027.json` (designed to be consumed by both Python backtesting and `predictempo-app`), plus processed winter datasets under `data/processed/`.
- **External APIs (training/build time)**: ODRÉ Opendatasoft Explore API v2.1 (`odre.opendatasoft.com`) and Open-Meteo Historical Weather API (`archive-api.open-meteo.com/v1/archive`).
