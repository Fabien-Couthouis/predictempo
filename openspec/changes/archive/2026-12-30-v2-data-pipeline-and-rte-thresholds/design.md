# Design

## Context

See `proposal.md` for regulatory motivation. An audit of the current V1 repository revealed four structural data issues that shape this design:
1. **Unreproducible Windows scraping**: `notebooks/download_meteo_data.ipynb` hardcodes `D:\chrome-win64\chromedriver.exe` with Selenium to scrape gzipped Météo-France station CSVs (`TN`/`TX` only; `FF2M` wind was 100% `NaN` and `FFM` was dropped).
2. **City & coordinate drift between training and app**: `temperature_dataset_creation.ipynb` selected 13 Météo-France airport/station coordinates, `modeling.ipynb` dropped `MONTPELLIER` (365 `NaN`s in 2023), `REIMS`, `RENNES`, and `NICE` (leaving 9 cities), while `predictempo-app/services/weatherForecastRetriever.tsx` hardcodes 14 city-center coordinates (`BREST` and `NANCY` added, **`REIMS` completely missing**).
3. **ODRÉ data granularity & boundary traps**: Live verification against `odre.opendatasoft.com` API v2.1 confirms `eco2mix-national-cons-def` (520k records) and `eco2mix-national-tr` (~5.8k records) mix 30-min and 15-min rows where `:15`/`:45` are `null` historically, and `parc-national-annuel-prod-eolien-solaire` currently stops at `annee = "2025"` (`25,789.5 MW`).
4. **RTE Portail Services threshold source**: Official RTE 2026–2027 PP/Tempo parameter tables are distributed via Portail Services RTE (typically XLSX/CSV downloads) and must be compiled into a portable, schema-validated JSON file shared between Python and React Native.

## Goals / Non-Goals

**Goals:**
- Provide deterministic, idempotent Python CLI scripts (runnable via `uv run`) with local raw-response caching (`data/raw/`) so dataset rebuilds do not hammer external APIs.
- Guarantee zero train/serve coordinate or aggregation skew by driving both historical Open-Meteo ingestion and the mobile app from `data/reference/cities.json`.
- Produce a single clean winter dataset (`data/processed/tempo_v2_winter_dataset.parquet`) preserving all November 1–March 31 days (for continuous season simulation) alongside an `is_eligible_red_day` boolean column (for filtering eligible workdays during `LGBMRegressor` training).

**Non-Goals:**
- Model training, hyperparameter search, ONNX export, and Monte Carlo backtesting (covered in `v2-peak-load-model-and-backtest`).
- Real-time RTE *Signaux PP* API integration (deferred to V2.1).

## Decisions

### 1. Package layout under `src/predictempo/` + CLI entrypoints
- **Choice**: Move data logic out of notebooks into modular Python files (`src/predictempo/data/odre.py`, `openmeteo.py`, `calendar_fr.py`, `thresholds.py`, `build_dataset.py`) configured as a buildable `uv` package in `pyproject.toml`, with thin CLI runners and unit tests (`tests/`).
- **Rationale**: Eliminates notebook execution-order fragility and allows `v2-peak-load-model-and-backtest` (`modeling.ipynb` and backtest scripts) to import exact calendar and aggregation functions directly.
- **Alternative considered**: Keeping 3 Jupyter notebooks (`download_*`, `merge_*`). Rejected because automated testing, incremental updates for 2026–2027, and schema validation are brittle in notebooks.

### 2. ODRÉ ingestion via Parquet/JSON export + `Europe/Paris` hourly resampling
- **Choice**: Download `eco2mix-national-cons-def` (filtered to `date >= 2016-10-25`) and `eco2mix-national-tr` via Opendatasoft v2.1 `/exports/parquet` (or paginated `/records` for incremental updates), parse `date_heure` as UTC → convert to `Europe/Paris`, deduplicate on `date_heure` (`cons-def` wins over `tr`), drop rows where any of `consommation`, `eolien`, `solaire` is null, group by `(local_date, local_hour)` mean, compute `residual_load_mw = consommation - eolien - solaire`, and take `max_{h in 0..23}` per local civil day (`00:00–23:59` `Europe/Paris`). Also store daily peak `prevision_j1 - eolien - solaire` as a diagnostic column (not a training feature) to quantify demand-response (*effacement*) bias on historical red/EJP days.
- **Rationale**: Using Opendatasoft's `/exports/parquet` endpoint fetches 10 years of half-hourly records in seconds without 10,000-offset pagination limits on `/records`. Averaging valid sub-hourly points into hourly blocks first neutralizes the 15-min `null` trap and matches RTE's hourly peak definition.

### 3. Installed wind capacity (`installed_wind_capacity_mw`) interpolation & 2026–2027 config
- **Choice**: Map ODRÉ's end-of-year (`Dec 31` of year $Y$) `parc_installe_eolien` values using either season-start capacity (end of year $Y-1$ / linear monthly interpolation between Dec 31 of $Y-1$ and Dec 31 of $Y$, strictly causal) and store the seasonal reference table in `data/reference/wind_capacity_mw.json` including an explicit 2026–2027 entry (extrapolated ~27,000 MW from ODRÉ 2023→2024→2025 ~1.3–1.8 GW/yr trend, updatable as soon as ODRÉ publishes 2026).
- **Rationale**: `parc-national-annuel-prod-eolien-solaire` only contains up to `2025` today, and the mobile app cannot query ODRÉ at inference time. Storing a causal seasonal lookup JSON ensures bit-for-bit parity between training, 2026–2027 out-of-time backtesting, and mobile inference.

### 4. Shared 11-city (extensible) registry & Open-Meteo Historical hourly aggregation
- **Choice**: Create `data/reference/cities.json` with the 9 active V1 cities (`BORDEAUX`, `LILLE`, `LYON`, `MARSEILLE`, `NANTES`, `PARIS`, `STRASBOURG`, `TOULON`, `TOULOUSE`) **plus** `REIMS` (`49.258329, 4.031696`) and `RENNES` (`48.117266, -1.677792`) = **11 cities** covering major population/heating centers and northern/eastern/western wind corridors (keeping the schema extensible if ablation in Phase 2 retains `BREST`/`NANCY`). Query `https://archive-api.open-meteo.com/v1/archive` with `hourly=temperature_2m,wind_speed_100m&timezone=Europe/Paris` from `2016-10-25` (so `J-1..J-3` thermal inertia is populated on `2016-11-01` / `2017-11-01`).
- **Peak-hour aggregations per city (and population/wind-weighted national aggregates)**:
  - Morning peak (`08:00, 09:00, 10:00`) mean `temperature_2m` and `wind_speed_100m`.
  - Evening peak (`18:00, 19:00, 20:00`) mean `temperature_2m` and `wind_speed_100m` (primary winter peak driver when solar is zero).
  - Daily min/max/mean `temperature_2m` and causal rolling means over `J-1`, `J-2`, `J-3` for building thermal inertia.
- **Rationale**: Every single aggregation uses only hours within `[J-3..J]` in `Europe/Paris` local time, which the mobile app can reproduce statelessly in a single Open-Meteo call using `&past_days=3&forecast_days=6&timezone=Europe/Paris`.

### 5. `thresholds_2026_2027.json` dual-mode schema (explicit matrix + parametric guide curve)
- **Choice**: Support an explicit schema in `data/reference/thresholds_2026_2027.json` containing:
  - `season`: `"2026-2027"`, `annual_quota`: `22`, `max_consecutive_red_days`: `5`,
  - `excluded_mm_dd`: `["12-24", "12-31"]`,
  - `monthly_cumulative_tunnels`: `{ "11": [0, 3], "12": [6, 6], "01": [13, 19], "02": [20, 22], "03": [22, 22] }`,
  - `guide_curve` ($S_{\text{guide}}(j)$ by `MM-DD`), `spring_params` ($\lambda_1, \lambda_2$), and `base_thresholds_mw` (matrix indexed by `MM-DD` or winter day index and remaining stock `1..22`, plus a converter CLI to ingest an official RTE Portail Services CSV/XLSX export).
- **Rationale**: Decouples the simulation engine from RTE's spreadsheet layout and makes annual parameter refreshes for 2027–2028 a pure JSON update.

## Risks / Trade-offs

- **[Risk] Official RTE Portail Services 2026–2027 parameter format (PDF/XLSX/web endpoints on `services-rte.com`)** → Mitigation: Provide an automated download & extraction script (`download_rte_thresholds.py`) targeting public RTE Portail Services *Mécanisme de capacité / Signaux PP* publications and CRE deliberation 2026-189 into `data/raw/rte/`, parsing and validating `data/reference/thresholds_2026_2027.json` (and failing loudly with the exact URL if any manual portal login is ever gated).
- **[Risk] Open-Meteo Historical Archive rate-limiting on 11 cities × 10 years** → Mitigation: Open-Meteo Archive supports multi-coordinate batching or chunked multi-year requests; cache raw Parquet per city in `data/raw/openmeteo/` with backoff so re-runs take <1 second offline.
- **[Risk] Realized eCO2mix `consommation` understates counterfactual demand by ~1–2 GW on historical red/PP1 days due to industrial & Tempo demand response (*effacement*)** → Mitigation: Persist `prevision_j1` and historical Tempo/PP flags (downloaded automatically from `api-couleur-tempo.fr` for 2016–2027) as metadata columns in the dataset so Phase 2/3 residual analysis can measure residual bias on historical red days without leaking future targets.
