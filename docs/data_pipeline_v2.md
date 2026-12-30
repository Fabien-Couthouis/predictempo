# PredicTempo V2 Data Pipeline & RTE 2026–2027 Thresholds

The V2 data pipeline replaces the legacy V1 Windows/Selenium Météo-France scraping notebooks with reproducible, cached Python CLI modules under `src/predictempo/data/`.

## Single-Command Build

Run the full pipeline (automatically downloading any missing raw files into `data/raw/`, generating `data/reference/` artifacts, and building `data/processed/tempo_v2_winter_dataset.parquet`):

```bash
uv run predictempo-build-dataset
```

To refresh the active `2026-2027` season (`api-couleur-tempo.fr`, ODRÉ `eco2mix-national-cons-def` + `eco2mix-national-tr` + `parc-national-annuel-prod-eolien-solaire`, and Open-Meteo up to the latest ODRÉ date) while keeping historical Tempo/RTE/holiday caches intact:

```bash
uv run predictempo-build-dataset --refresh-current
```

## Individual CLI Commands

| Command | Output | Description |
|---|---|---|
| `uv run predictempo-download-holidays` | `data/raw/holidays/`, `data/reference/holidays_fr.json` | Downloads Zone A/B/C school holidays (`data.education.gouv.fr`) and compiles French metropolitan public holidays + Dec 24/31 exclusions |
| `uv run predictempo-download-tempo` | `data/raw/tempo/` | Downloads official Tempo day history (`2016-2017..2026-2027`) from `api-couleur-tempo.fr` with automatic RTE open-data fallback for pre-2019 seasons |
| `uv run predictempo-download-rte` | `data/raw/rte/` | Downloads public RTE PP/Tempo methodology PDFs, CRE Délibération `2026-189`, and Tempo Blanc XLSX |
| `uv run predictempo-build-thresholds` | `data/reference/thresholds_2026_2027.json` | Generates & validates RTE 2026–2027 thresholds, guide curve, spring parameters, and monthly cumulative tunnels (supports `--rte-xlsx <path>` for authenticated RTE Portail Services PP tables) |
| `uv run predictempo-download-odre` | `data/raw/odre/`, `data/reference/wind_capacity_mw.json` | Downloads `eco2mix-national-cons-def`, `eco2mix-national-tr`, and `parc-national-annuel-prod-eolien-solaire` via ODRÉ API v2.1 |
| `uv run predictempo-download-openmeteo` | `data/raw/openmeteo/` | Downloads hourly `temperature_2m` and `wind_speed_100m` (`Europe/Paris`, from `2016-10-25`) for all 11 cities in `data/reference/cities.json` |
| `uv run predictempo-build-dataset` | `data/processed/tempo_v2_winter_dataset.parquet` | Runs all missing downloads and assembles the zero-`NaN` winter dataset (`2017-2018..2026-2027`) |

## Verification

```bash
uv run pytest -v
```
