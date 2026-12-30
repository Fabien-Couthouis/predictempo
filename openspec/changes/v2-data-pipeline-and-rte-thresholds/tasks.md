# Tasks

## 1. Python Package, Shared References & Official Tempo History Download

- [ ] 1.1 Configure `src/predictempo/` package layout and `pytest` in `pyproject.toml`, and verify `uv run pytest` executes cleanly
- [ ] 1.2 Create `data/reference/cities.json` with the confirmed 11 V2 cities (9 V1 cities + `REIMS` and `RENNES`) and write a unit test verifying schema validity and coordinate bounds
- [ ] 1.3 Create French metropolitan holiday and RTE 2026 calendar eligibility module (`src/predictempo/data/calendar_fr.py`) covering weekends, public holidays, Dec 24, and Dec 31, plus automated download of official Zone A/B/C school holidays (`data.education.gouv.fr` API `fr-en-calendrier-scolaire` → `data/raw/holidays/` → `data/reference/holidays_fr.json`); verify with unit tests across winters 2017–2027
- [ ] 1.4 Implement automated download of official Tempo day history (`2016-2017` through `2026-2027`, including observed Nov–Dec 2026 colors) from `https://www.api-couleur-tempo.fr/api/joursTempo?periode=<YYYY-YYYY>` into `data/raw/tempo/`, and verify `2026-2027` includes all observed Nov–Dec 2026 red days

## 2. RTE 2026–2027 Thresholds Download, Extraction & Validation

- [ ] 2.1 Implement automated download script (`src/predictempo/data/download_rte_thresholds.py`) fetching public RTE 2026–2027 *Nouveau mécanisme de capacité / Signaux PP* parameter files/documents from `services-rte.com` (and CRE deliberation 2026-189 reference parameters) into `data/raw/rte/`, and verify downloaded raw files are cached and non-empty
- [ ] 2.2 Implement the `thresholds_2026_2027.json` parser, schema, `seuil_ajuste` evaluator, and monthly cumulative tunnel definitions (`Nov 0..3`, `Dec 6..6`, `Jan 13..19`, `Feb 20..22`, `Mar 22..22`) in `src/predictempo/data/thresholds.py`, and verify with unit tests on positive/negative guide-curve stock deviations
- [ ] 2.3 Run the extraction CLI to generate and validate `data/reference/thresholds_2026_2027.json` from `data/raw/rte/`, and verify the validator passes across all Nov 1–Mar 31 dates and stock levels `0..22`

## 3. ODRÉ eCO2mix & Installed Wind Capacity Download & Aggregation

- [ ] 3.1 Implement ODRÉ downloader and processor (`src/predictempo/data/odre.py`) downloading `eco2mix-national-cons-def` and `eco2mix-national-tr` exports via Opendatasoft API v2.1 into `data/raw/odre/`, deduplicating in `Europe/Paris` time (`cons-def` priority), filtering 15-min nulls before hourly averaging, and computing daily `peak_residual_load_mw` + `prevision_j1` diagnostics; verify raw download CLI and unit tests on synthetic 15-min/30-min/DST fixtures
- [ ] 3.2 Implement automated download of `parc-national-annuel-prod-eolien-solaire` into `data/raw/odre/` and generate causal seasonal lookup `data/reference/wind_capacity_mw.json` (including 2026–2027), verifying zero `NaN`s across 2017–2027 dates

## 4. Open-Meteo Historical Download & Winter Dataset Assembly

- [ ] 4.1 Implement Open-Meteo Historical Archive downloader and aggregator (`src/predictempo/data/openmeteo.py`) downloading hourly `temperature_2m` and `wind_speed_100m` (`Europe/Paris`, from `2016-10-25` through latest available 2026–2027 dates) for all 11 cities in `cities.json` into `data/raw/openmeteo/`, computing morning (08h–10h) and evening (18h–20h) peak features, daily `TN`/`TX` (for exact V1 benchmark compatibility), and causal `J-1..J-3` thermal inertia; verify with unit tests that Nov 1 rows have zero `NaN`s and strictly causal lags
- [ ] 4.2 Implement end-to-end dataset builder (`src/predictempo/data/build_dataset.py`) running all missing raw downloads automatically and merging ODRÉ targets, wind capacity, Open-Meteo features, official Tempo colors (2016–2027), and `is_eligible_red_day` into `data/processed/tempo_v2_winter_dataset.parquet`; verify via automated integrity tests (zero `NaN`s, coverage through Dec 2026)
- [ ] 4.3 Document the single-command CLI download & dataset build workflow in `README.md` (or `docs/data_pipeline_v2.md`) and verify running the documented `uv run` command executes end-to-end
