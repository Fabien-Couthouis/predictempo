"""ODRÉ eCO2mix residual load and installed wind capacity ingestion."""

from __future__ import annotations

import argparse
from datetime import date, timedelta
import json
from pathlib import Path
from typing import Any

import pandas as pd
import requests

from predictempo.data.calendar_fr import get_winter_season, get_winter_start_year
from predictempo.data.paths import RAW_DIR, REFERENCE_DIR

ODRE_BASE_URL = "https://odre.opendatasoft.com/api/explore/v2.1/catalog/datasets"
CONS_DEF_PARQUET_URL = f"{ODRE_BASE_URL}/eco2mix-national-cons-def/exports/parquet"
TR_PARQUET_URL = f"{ODRE_BASE_URL}/eco2mix-national-tr/exports/parquet"
PARC_WIND_JSON_URL = f"{ODRE_BASE_URL}/parc-national-annuel-prod-eolien-solaire/exports/json"

DEFAULT_ODRE_RAW_DIR = RAW_DIR / "odre"
DEFAULT_WIND_CAP_PATH = REFERENCE_DIR / "wind_capacity_mw.json"
DEFAULT_2026_WIND_PROJECTION_MW = 27000.0
DEFAULT_2026_SOLAR_PROJECTION_MW = 35000.0


def _download_binary(url: str, params: dict[str, str], dest: Path, force: bool, timeout: int = 120) -> Path:
    if dest.exists() and dest.stat().st_size > 0 and not force:
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    resp = requests.get(url, params=params, timeout=timeout)
    resp.raise_for_status()
    if len(resp.content) == 0:
        raise ValueError(f"Empty download from {url}")
    dest.write_bytes(resp.content)
    return dest


def download_odre_cons_def(
    raw_dir: Path | str = DEFAULT_ODRE_RAW_DIR,
    force: bool = False,
) -> Path:
    """Download `eco2mix-national-cons-def` (>= 2016-10-25) as Parquet."""
    return _download_binary(
        CONS_DEF_PARQUET_URL,
        params={
            "where": "date_heure >= date'2016-10-25'",
            "select": "date_heure,consommation,prevision_j1,eolien,solaire",
        },
        dest=Path(raw_dir) / "eco2mix-national-cons-def.parquet",
        force=force,
    )


def download_odre_tr(
    raw_dir: Path | str = DEFAULT_ODRE_RAW_DIR,
    force: bool = False,
) -> Path:
    """Download `eco2mix-national-tr` as Parquet."""
    return _download_binary(
        TR_PARQUET_URL,
        params={"select": "date_heure,consommation,prevision_j1,eolien,solaire"},
        dest=Path(raw_dir) / "eco2mix-national-tr.parquet",
        force=force,
    )


def download_wind_capacity_raw(
    raw_dir: Path | str = DEFAULT_ODRE_RAW_DIR,
    force: bool = False,
    timeout: int = 30,
) -> Path:
    """Download ODRÉ `parc-national-annuel-prod-eolien-solaire` JSON."""
    dest = Path(raw_dir) / "parc_eolien_solaire.json"
    if dest.exists() and dest.stat().st_size > 0 and not force:
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    resp = requests.get(PARC_WIND_JSON_URL, timeout=timeout)
    resp.raise_for_status()
    payload = resp.json()
    if not isinstance(payload, list) or not payload:
        raise ValueError("Empty wind capacity payload from ODRÉ")
    dest.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return dest


def process_odre_frames(
    df_def: pd.DataFrame,
    df_tr: pd.DataFrame,
    min_valid_hours: int = 23,
    require_6h6h: bool = False,
) -> pd.DataFrame:
    """Consolidate cons-def + tr in Europe/Paris time and compute daily peak & 6h-6h mean residual load."""
    frames: list[pd.DataFrame] = []
    for priority, frame in ((0, df_def), (1, df_tr)):
        if frame is not None and not frame.empty:
            sub = frame[["date_heure", "consommation", "prevision_j1", "eolien", "solaire"]].copy()
            sub["_source_priority"] = priority
            frames.append(sub)

    if not frames:
        raise ValueError("Both df_def and df_tr are empty")

    combined = pd.concat(frames, ignore_index=True)
    combined["dt_utc"] = pd.to_datetime(combined["date_heure"], utc=True)
    combined = combined.sort_values(["dt_utc", "_source_priority"])
    combined = combined.drop_duplicates(subset=["dt_utc"], keep="first")

    # Filter out 15-min null rows before hourly averaging
    combined = combined.dropna(subset=["consommation", "eolien", "solaire"]).copy()
    for col in ("consommation", "prevision_j1", "eolien", "solaire"):
        combined[col] = pd.to_numeric(combined[col], errors="coerce")
    combined = combined.dropna(subset=["consommation", "eolien", "solaire"]).copy()

    dt_paris = combined["dt_utc"].dt.tz_convert("Europe/Paris")
    combined["local_date"] = dt_paris.dt.strftime("%Y-%m-%d")
    combined["local_hour"] = dt_paris.dt.hour
    combined["hour_bucket_utc"] = combined["dt_utc"].dt.floor("h")

    hourly = (
        combined.groupby(["local_date", "hour_bucket_utc"], as_index=False)
        .agg(
            consommation=("consommation", "mean"),
            eolien=("eolien", "mean"),
            solaire=("solaire", "mean"),
            prevision_j1=("prevision_j1", "mean"),
            local_hour=("local_hour", "first"),
            min_prio=("_source_priority", "min"),
            max_prio=("_source_priority", "max"),
        )
    )
    hourly["residual_load_mw"] = hourly["consommation"] - hourly["eolien"] - hourly["solaire"]
    hourly["prevision_j1_residual_mw"] = hourly["prevision_j1"] - hourly["eolien"] - hourly["solaire"]

    # Tempo-day 06:00 D .. 05:59 D+1 alignment in Europe/Paris local time
    local_dt = pd.to_datetime(hourly["local_date"])
    hourly["tempo_date"] = local_dt.where(
        hourly["local_hour"] >= 6,
        local_dt - pd.Timedelta(days=1),
    ).dt.strftime("%Y-%m-%d")

    tempo_6h6h = (
        hourly.groupby("tempo_date", as_index=False)
        .agg(
            n_valid_hours_6h6h=("hour_bucket_utc", "count"),
            mean_residual_load_6h6h_mw=("residual_load_mw", "mean"),
        )
    )
    tempo_6h6h.loc[
        tempo_6h6h["n_valid_hours_6h6h"] < min_valid_hours,
        "mean_residual_load_6h6h_mw",
    ] = float("nan")

    # Identify peak hour per day
    idx_peak = hourly.groupby("local_date")["residual_load_mw"].idxmax()
    peak_hours = hourly.loc[idx_peak, ["local_date", "local_hour"]].rename(
        columns={"local_hour": "peak_hour_paris"}
    )

    daily = (
        hourly.groupby("local_date", as_index=False)
        .agg(
            n_valid_hours=("hour_bucket_utc", "count"),
            peak_residual_load_mw=("residual_load_mw", "max"),
            peak_consommation_mw=("consommation", "max"),
            peak_prevision_j1_mw=("prevision_j1", "max"),
            peak_prevision_j1_residual_mw=("prevision_j1_residual_mw", "max"),
            min_prio=("min_prio", "min"),
            max_prio=("max_prio", "max"),
        )
        .merge(peak_hours, on="local_date", how="left")
    )

    daily = daily[daily["n_valid_hours"] >= min_valid_hours].copy()
    daily["odre_source"] = daily.apply(
        lambda r: "cons-def" if r["max_prio"] == 0 else ("tr" if r["min_prio"] == 1 else "mixed"),
        axis=1,
    )
    daily = (
        daily.drop(columns=["min_prio", "max_prio"])
        .rename(columns={"local_date": "date"})
        .merge(tempo_6h6h, left_on="date", right_on="tempo_date", how="left")
        .drop(columns=["tempo_date"])
    )
    daily["n_valid_hours_6h6h"] = daily["n_valid_hours_6h6h"].fillna(0).astype(int)
    if require_6h6h:
        daily = daily[daily["n_valid_hours_6h6h"] >= min_valid_hours].copy()

    daily = daily.sort_values("date").reset_index(drop=True)
    return daily


def load_odre_daily(
    raw_dir: Path | str = DEFAULT_ODRE_RAW_DIR,
    require_6h6h: bool = False,
) -> pd.DataFrame:
    """Load cached ODRÉ Parquet files and return processed daily table."""
    target = Path(raw_dir)
    df_def = pd.read_parquet(target / "eco2mix-national-cons-def.parquet")
    df_tr = pd.read_parquet(target / "eco2mix-national-tr.parquet")
    return process_odre_frames(df_def, df_tr, require_6h6h=require_6h6h)


def build_wind_capacity_reference(
    raw_path: Path | str = DEFAULT_ODRE_RAW_DIR / "parc_eolien_solaire.json",
    output_path: Path | str = DEFAULT_WIND_CAP_PATH,
    projection_2026_mw: float = DEFAULT_2026_WIND_PROJECTION_MW,
    projection_2026_solar_mw: float = DEFAULT_2026_SOLAR_PROJECTION_MW,
) -> dict[str, Any]:
    """Build causal seasonal installed wind & solar capacity lookup JSON (2016-2027)."""
    records = json.loads(Path(raw_path).read_text(encoding="utf-8"))
    annual_wind: dict[str, float] = {}
    annual_solar: dict[str, float] = {}

    for rec in records:
        yr = str(rec.get("annee", "")).strip()
        if not yr.isdigit():
            continue
        if rec.get("parc_installe_eolien") is not None:
            annual_wind[yr] = round(float(rec["parc_installe_eolien"]), 2)
        if rec.get("parc_installe_solaire") is not None:
            annual_solar[yr] = round(float(rec["parc_installe_solaire"]), 2)

    projected_years: list[str] = []
    if "2026" not in annual_wind:
        annual_wind["2026"] = round(float(projection_2026_mw), 2)
        projected_years.append("2026")
    if "2026" not in annual_solar:
        annual_solar["2026"] = round(float(projection_2026_solar_mw), 2)
        if "2026" not in projected_years:
            projected_years.append("2026")

    season_capacity_mw: dict[str, float] = {}
    season_solar_capacity_mw: dict[str, float] = {}
    for start_yr in range(2016, 2027):
        season = f"{start_yr}-{start_yr + 1}"
        if str(start_yr) not in annual_wind:
            raise ValueError(f"Missing installed wind capacity for year {start_yr}")
        if str(start_yr) not in annual_solar:
            raise ValueError(f"Missing installed solar capacity for year {start_yr}")
        season_capacity_mw[season] = annual_wind[str(start_yr)]
        season_solar_capacity_mw[season] = annual_solar[str(start_yr)]

    ref = {
        "source": "ODRÉ parc-national-annuel-prod-eolien-solaire + 2026-2027 seasonal projection",
        "unit": "MW",
        "causality_rule": "Tempo season YYYY-(YYYY+1) uses known year-YYYY installed wind and solar capacity",
        "projected_years": projected_years,
        "annual_dec31_wind_mw": dict(sorted(annual_wind.items())),
        "annual_dec31_solar_mw": dict(sorted(annual_solar.items())),
        "season_capacity_mw": season_capacity_mw,
        "season_solar_capacity_mw": season_solar_capacity_mw,
    }
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(ref, ensure_ascii=False, indent=2), encoding="utf-8")
    return ref


def load_wind_capacity_reference(path: Path | str = DEFAULT_WIND_CAP_PATH) -> dict[str, Any]:
    """Load `data/reference/wind_capacity_mw.json`."""
    return json.loads(Path(path).read_text(encoding="utf-8"))


def lookup_wind_capacity_mw(day: date | str, wind_ref: dict[str, Any]) -> float:
    """Resolve causal `installed_wind_capacity_mw` for any date."""
    season = get_winter_season(day)
    season_map = wind_ref["season_capacity_mw"]
    if season in season_map:
        return float(season_map[season])
    start_yr = str(get_winter_start_year(day))
    return float(wind_ref["annual_dec31_wind_mw"][start_yr])


def lookup_solar_capacity_mw(day: date | str, wind_ref: dict[str, Any]) -> float:
    """Resolve causal `installed_solar_capacity_mw` for any date."""
    season = get_winter_season(day)
    season_map = wind_ref.get("season_solar_capacity_mw", {})
    if season in season_map:
        return float(season_map[season])
    start_yr = str(get_winter_start_year(day))
    return float(wind_ref["annual_dec31_solar_mw"][start_yr])


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Download ODRÉ eCO2mix and wind capacity.")
    parser.add_argument("--force", action="store_true", help="Re-download all ODRÉ files.")
    parser.add_argument("--refresh-tr", action="store_true", help="Re-download eco2mix-national-tr.")
    parser.add_argument("--raw-dir", type=Path, default=DEFAULT_ODRE_RAW_DIR)
    parser.add_argument("--wind-output", type=Path, default=DEFAULT_WIND_CAP_PATH)
    args = parser.parse_args(argv)

    download_odre_cons_def(raw_dir=args.raw_dir, force=args.force)
    download_odre_tr(raw_dir=args.raw_dir, force=args.force or args.refresh_tr)
    wind_raw = download_wind_capacity_raw(raw_dir=args.raw_dir, force=args.force)
    wind_ref = build_wind_capacity_reference(raw_path=wind_raw, output_path=args.wind_output)

    daily = load_odre_daily(raw_dir=args.raw_dir)
    print(
        f"ODRÉ daily table ready: {len(daily)} days "
        f"({daily['date'].min()} .. {daily['date'].max()}), "
        f"2026-2027 wind={wind_ref['season_capacity_mw']['2026-2027']} MW"
    )


if __name__ == "__main__":
    main()
