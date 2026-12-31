"""Open-Meteo Historical Archive hourly downloader and causal daily feature aggregator."""

from __future__ import annotations

import argparse
from datetime import date, datetime, timedelta
from pathlib import Path
import time
from typing import Iterable
from zoneinfo import ZoneInfo

import pandas as pd
import requests

from predictempo.data.cities import CitySpec, load_cities
from predictempo.data.paths import RAW_DIR

OPENMETEO_ARCHIVE_URL = "https://archive-api.open-meteo.com/v1/archive"
DEFAULT_OPENMETEO_RAW_DIR = RAW_DIR / "openmeteo"
DEFAULT_START_DATE = "2016-10-25"
PARIS_TZ = ZoneInfo("Europe/Paris")

MORNING_PEAK_HOURS = (8, 9, 10)
EVENING_PEAK_HOURS = (18, 19, 20)


def _default_end_date() -> str:
    return (datetime.now(PARIS_TZ).date() - timedelta(days=1)).isoformat()


def _year_chunks(start_iso: str, end_iso: str, chunk_years: int = 2) -> list[tuple[str, str]]:
    start = date.fromisoformat(start_iso)
    end = date.fromisoformat(end_iso)
    chunks: list[tuple[str, str]] = []
    cur = start
    while cur <= end:
        chunk_end_year = min(cur.year + chunk_years - 1, end.year)
        chunk_end = min(date(chunk_end_year, 12, 31), end)
        chunks.append((cur.isoformat(), chunk_end.isoformat()))
        cur = chunk_end + timedelta(days=1)
    return chunks


def _fetch_openmeteo_chunk(
    session: requests.Session,
    city: CitySpec,
    start_iso: str,
    end_iso: str,
    max_retries: int = 5,
    timeout: int = 60,
) -> pd.DataFrame:
    params = {
        "latitude": city.latitude,
        "longitude": city.longitude,
        "start_date": start_iso,
        "end_date": end_iso,
        "hourly": "temperature_2m,wind_speed_100m,shortwave_radiation",
        "timezone": "Europe/Paris",
    }
    for attempt in range(max_retries + 1):
        try:
            resp = session.get(OPENMETEO_ARCHIVE_URL, params=params, timeout=timeout)
            if resp.status_code in (429, 500, 502, 503, 504) and attempt < max_retries:
                time.sleep(2.0 * (2 ** attempt))
                continue
            resp.raise_for_status()
            payload = resp.json()
            hourly = payload.get("hourly")
            if not hourly or "time" not in hourly:
                raise ValueError(f"Invalid Open-Meteo response for {city.id} ({start_iso}..{end_iso})")
            return pd.DataFrame(
                {
                    "time": hourly["time"],
                    "temperature_2m": hourly["temperature_2m"],
                    "wind_speed_100m": hourly["wind_speed_100m"],
                    "shortwave_radiation": hourly["shortwave_radiation"],
                }
            )
        except requests.exceptions.RequestException:
            if attempt >= max_retries:
                raise
            time.sleep(2.0 * (2 ** attempt))
    raise RuntimeError(f"Failed to fetch Open-Meteo for {city.id}")


def download_city_openmeteo(
    city: CitySpec,
    start_date: str = DEFAULT_START_DATE,
    end_date: str | None = None,
    raw_dir: Path | str = DEFAULT_OPENMETEO_RAW_DIR,
    force: bool = False,
) -> Path:
    """Download and cache hourly Open-Meteo Archive Parquet for a single city."""
    end_iso = end_date or _default_end_date()
    target_dir = Path(raw_dir)
    target_dir.mkdir(parents=True, exist_ok=True)
    out_path = target_dir / f"{city.id}.parquet"

    if out_path.exists() and out_path.stat().st_size > 0 and not force:
        cached = pd.read_parquet(out_path)
        if not cached.empty and {"temperature_2m", "wind_speed_100m", "shortwave_radiation"}.issubset(cached.columns):
            min_d = str(cached["time"].min())[:10]
            max_d = str(cached["time"].max())[:10]
            sub = cached[(cached["time"].str[:10] >= start_date) & (cached["time"].str[:10] <= end_iso)]
            if (
                min_d <= start_date
                and max_d >= end_iso
                and not sub[["temperature_2m", "wind_speed_100m", "shortwave_radiation"]].isna().any().any()
            ):
                return out_path

    frames: list[pd.DataFrame] = []
    with requests.Session() as session:
        for c_start, c_end in _year_chunks(start_date, end_iso, chunk_years=5):
            frames.append(_fetch_openmeteo_chunk(session, city, c_start, c_end))
            time.sleep(0.35)

    df = pd.concat(frames, ignore_index=True)
    df = df.drop_duplicates(subset=["time"]).sort_values("time").reset_index(drop=True)
    df.to_parquet(out_path, index=False)
    return out_path


def download_all_cities_openmeteo(
    cities: Iterable[CitySpec] | None = None,
    start_date: str = DEFAULT_START_DATE,
    end_date: str | None = None,
    raw_dir: Path | str = DEFAULT_OPENMETEO_RAW_DIR,
    force: bool = False,
) -> dict[str, Path]:
    """Download and cache hourly Open-Meteo Archive Parquet for all configured cities."""
    city_list = list(cities) if cities is not None else load_cities()
    end_iso = end_date or _default_end_date()
    return {
        city.id: download_city_openmeteo(
            city,
            start_date=start_date,
            end_date=end_iso,
            raw_dir=raw_dir,
            force=force,
        )
        for city in city_list
    }


def _aggregate_single_city(city_id: str, df_hourly: pd.DataFrame, min_valid_hours: int = 23) -> pd.DataFrame:
    df = df_hourly[["time", "temperature_2m", "wind_speed_100m"]].dropna().copy()
    df["date"] = df["time"].astype(str).str.slice(0, 10)
    df["hour"] = df["time"].astype(str).str.slice(11, 13).astype(int)

    # Filter out partial trailing days
    hour_counts = df.groupby("date")["hour"].count()
    valid_dates = hour_counts[hour_counts >= min_valid_hours].index
    df = df[df["date"].isin(valid_dates)].copy()

    daily_all = df.groupby("date", as_index=False).agg(
        **{
            f"TN_{city_id}": ("temperature_2m", "min"),
            f"TX_{city_id}": ("temperature_2m", "max"),
            f"temp_mean_{city_id}": ("temperature_2m", "mean"),
            f"wind_mean_{city_id}": ("wind_speed_100m", "mean"),
        }
    )

    morning = (
        df[df["hour"].isin(MORNING_PEAK_HOURS)]
        .groupby("date", as_index=False)
        .agg(
            **{
                f"temp_morning_{city_id}": ("temperature_2m", "mean"),
                f"wind_morning_{city_id}": ("wind_speed_100m", "mean"),
            }
        )
    )
    evening = (
        df[df["hour"].isin(EVENING_PEAK_HOURS)]
        .groupby("date", as_index=False)
        .agg(
            **{
                f"temp_evening_{city_id}": ("temperature_2m", "mean"),
                f"wind_evening_{city_id}": ("wind_speed_100m", "mean"),
            }
        )
    )
    daily_cal = daily_all.merge(morning, on="date", how="inner").merge(evening, on="date", how="inner")

    if "shortwave_radiation" not in df_hourly.columns:
        return daily_cal

    df_6h = df_hourly[["time", "temperature_2m", "wind_speed_100m", "shortwave_radiation"]].dropna().copy()
    df_6h["date"] = df_6h["time"].astype(str).str.slice(0, 10)
    df_6h["hour"] = df_6h["time"].astype(str).str.slice(11, 13).astype(int)
    local_dt = pd.to_datetime(df_6h["date"])
    df_6h["tempo_date"] = local_dt.where(
        df_6h["hour"] >= 6,
        local_dt - pd.Timedelta(days=1),
    ).dt.strftime("%Y-%m-%d")

    counts_6h = df_6h.groupby("tempo_date")["hour"].count()
    valid_6h_dates = counts_6h[counts_6h >= min_valid_hours].index
    df_6h = df_6h[df_6h["tempo_date"].isin(valid_6h_dates)]

    daily_6h = df_6h.groupby("tempo_date", as_index=False).agg(
        **{
            f"temp_6h6h_mean_{city_id}": ("temperature_2m", "mean"),
            f"wind_6h6h_mean_{city_id}": ("wind_speed_100m", "mean"),
            f"solar_6h6h_mean_{city_id}": ("shortwave_radiation", "mean"),
        }
    )
    return daily_cal.merge(daily_6h, left_on="date", right_on="tempo_date", how="left").drop(columns=["tempo_date"])


def aggregate_openmeteo_daily(
    city_frames: dict[str, pd.DataFrame],
    cities: list[CitySpec] | None = None,
) -> pd.DataFrame:
    """Aggregate hourly Open-Meteo data across all cities into daily + causal inertia features."""
    city_list = cities if cities is not None else load_cities()
    merged: pd.DataFrame | None = None
    for city in city_list:
        if city.id not in city_frames:
            raise KeyError(f"Missing Open-Meteo frame for city {city.id}")
        city_daily = _aggregate_single_city(city.id, city_frames[city.id])
        merged = city_daily if merged is None else merged.merge(city_daily, on="date", how="inner")

    assert merged is not None
    merged = merged.sort_values("date").reset_index(drop=True)

    # Weighted national aggregates
    merged["nat_temp_morning"] = sum(merged[f"temp_morning_{c.id}"] * c.load_weight for c in city_list)
    merged["nat_temp_evening"] = sum(merged[f"temp_evening_{c.id}"] * c.load_weight for c in city_list)
    merged["nat_temp_mean"] = sum(merged[f"temp_mean_{c.id}"] * c.load_weight for c in city_list)
    merged["nat_temp_min"] = sum(merged[f"TN_{c.id}"] * c.load_weight for c in city_list)
    merged["nat_temp_max"] = sum(merged[f"TX_{c.id}"] * c.load_weight for c in city_list)

    merged["nat_wind_morning"] = sum(merged[f"wind_morning_{c.id}"] * c.wind_weight for c in city_list)
    merged["nat_wind_evening"] = sum(merged[f"wind_evening_{c.id}"] * c.wind_weight for c in city_list)
    merged["nat_wind_mean"] = sum(merged[f"wind_mean_{c.id}"] * c.wind_weight for c in city_list)

    if all(f"solar_6h6h_mean_{c.id}" in merged.columns for c in city_list):
        merged["nat_temp_6h6h_mean"] = sum(merged[f"temp_6h6h_mean_{c.id}"] * c.load_weight for c in city_list)
        merged["nat_wind_6h6h_mean"] = sum(merged[f"wind_6h6h_mean_{c.id}"] * c.wind_weight for c in city_list)
        merged["nat_solar_6h6h_mean"] = sum(merged[f"solar_6h6h_mean_{c.id}"] * c.solar_weight for c in city_list)

    # Strictly causal J-1..J-3 thermal inertia computed on full contiguous dates
    merged["nat_temp_mean_lag1"] = merged["nat_temp_mean"].shift(1)
    merged["nat_temp_mean_lag2"] = merged["nat_temp_mean"].shift(2)
    merged["nat_temp_mean_lag3"] = merged["nat_temp_mean"].shift(3)
    merged["nat_temp_mean_3d_lag"] = (
        merged["nat_temp_mean_lag1"] + merged["nat_temp_mean_lag2"] + merged["nat_temp_mean_lag3"]
    ) / 3.0

    merged["nat_temp_evening_lag1"] = merged["nat_temp_evening"].shift(1)
    merged["nat_temp_evening_lag2"] = merged["nat_temp_evening"].shift(2)
    merged["nat_temp_evening_lag3"] = merged["nat_temp_evening"].shift(3)
    merged["nat_temp_evening_3d_lag"] = (
        merged["nat_temp_evening_lag1"] + merged["nat_temp_evening_lag2"] + merged["nat_temp_evening_lag3"]
    ) / 3.0

    merged["nat_cold_wave_delta"] = merged["nat_temp_evening"] - merged["nat_temp_mean_3d_lag"]

    for c in city_list:
        col = f"temp_mean_{c.id}"
        merged[f"temp_mean_3d_lag_{c.id}"] = (
            merged[col].shift(1) + merged[col].shift(2) + merged[col].shift(3)
        ) / 3.0

    return merged


def load_openmeteo_daily(
    cities: list[CitySpec] | None = None,
    raw_dir: Path | str = DEFAULT_OPENMETEO_RAW_DIR,
) -> pd.DataFrame:
    """Load cached per-city Open-Meteo Parquet files and aggregate into daily features."""
    city_list = cities if cities is not None else load_cities()
    target_dir = Path(raw_dir)
    frames = {
        city.id: pd.read_parquet(target_dir / f"{city.id}.parquet")
        for city in city_list
    }
    return aggregate_openmeteo_daily(frames, cities=city_list)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Download Open-Meteo Archive hourly weather for V2 cities.")
    parser.add_argument("--start-date", default=DEFAULT_START_DATE)
    parser.add_argument("--end-date", default=None)
    parser.add_argument("--raw-dir", type=Path, default=DEFAULT_OPENMETEO_RAW_DIR)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args(argv)

    paths = download_all_cities_openmeteo(
        start_date=args.start_date,
        end_date=args.end_date,
        raw_dir=args.raw_dir,
        force=args.force,
    )
    daily = load_openmeteo_daily(raw_dir=args.raw_dir)
    print(
        f"Open-Meteo daily features ready for {len(paths)} cities: "
        f"{len(daily)} days ({daily['date'].min()} .. {daily['date'].max()})"
    )


if __name__ == "__main__":
    main()
