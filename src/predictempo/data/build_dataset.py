"""End-to-end V2 winter dataset assembly combining ODRÉ, Open-Meteo, Tempo history, and RTE 2026 rules."""

from __future__ import annotations

import argparse
from datetime import date, timedelta
from pathlib import Path

import pandas as pd

from predictempo.data.calendar_fr import (
    DEFAULT_HOLIDAYS_REF_PATH,
    DEFAULT_HOLIDAYS_RAW_PATH,
    build_holidays_reference,
    download_school_holidays_raw,
    get_tempo_day_index,
    get_winter_season,
    get_winter_start_year,
    is_bridge_day,
    is_eligible_red_day,
    is_eligible_white_day,
    is_in_winter_window,
    is_public_holiday,
    is_rte_2026_excluded_date,
    load_holidays_reference,
    school_holidays_count,
)
from predictempo.data.cities import load_cities
from predictempo.data.download_rte_thresholds import DEFAULT_RTE_RAW_DIR, download_rte_documents
from predictempo.data.odre import (
    DEFAULT_ODRE_RAW_DIR,
    DEFAULT_WIND_CAP_PATH,
    build_wind_capacity_reference,
    download_odre_cons_def,
    download_odre_tr,
    download_wind_capacity_raw,
    load_odre_daily,
    load_wind_capacity_reference,
    lookup_solar_capacity_mw,
    lookup_wind_capacity_mw,
)
from predictempo.data.openmeteo import (
    DEFAULT_OPENMETEO_RAW_DIR,
    download_all_cities_openmeteo,
    load_openmeteo_daily,
)
from predictempo.data.paths import PROCESSED_DIR
from predictempo.data.tempo_history import (
    DEFAULT_TEMPO_RAW_DIR,
    download_all_tempo_seasons,
    load_tempo_history,
)
from predictempo.data.thresholds import (
    DEFAULT_THRESHOLDS_PATH,
    build_thresholds_2026_2027,
    load_thresholds,
)

DEFAULT_DATASET_PATH = PROCESSED_DIR / "tempo_v2_winter_dataset.parquet"
DEFAULT_FULL_YEAR_DATASET_PATH = PROCESSED_DIR / "tempo_v2_full_year_dataset.parquet"


def _compute_red_days_last_week(dates: pd.Series, red_dates: set[date]) -> list[bool]:
    result: list[bool] = []
    for d_str in dates:
        d = date.fromisoformat(str(d_str))
        days_to_last_monday = d.weekday() + 7
        last_monday = d - timedelta(days=days_to_last_monday)
        had_red = any((last_monday + timedelta(days=offset)) in red_dates for offset in range(5))
        result.append(had_red)
    return result


def _prepare_merged_daily(
    force_downloads: bool = False,
    refresh_current: bool = False,
    require_6h6h: bool = False,
) -> tuple[pd.DataFrame, dict, dict]:
    """Ensure all raw/reference artifacts exist and return merged daily ODRÉ + meteo + Tempo frame."""
    cities = load_cities()

    # 1. French holidays & school calendar
    if force_downloads or not DEFAULT_HOLIDAYS_REF_PATH.exists():
        raw_hol = download_school_holidays_raw(raw_path=DEFAULT_HOLIDAYS_RAW_PATH, force=force_downloads)
        build_holidays_reference(raw_path=raw_hol, output_path=DEFAULT_HOLIDAYS_REF_PATH)
    holidays_ref = load_holidays_reference(DEFAULT_HOLIDAYS_REF_PATH)

    # 2. Official Tempo history (2016-2017 .. 2026-2027)
    download_all_tempo_seasons(
        raw_dir=DEFAULT_TEMPO_RAW_DIR,
        force=force_downloads,
        refresh_current=refresh_current,
    )
    tempo_df = load_tempo_history(DEFAULT_TEMPO_RAW_DIR)

    # 3. RTE 2026-2027 thresholds
    if force_downloads or not DEFAULT_THRESHOLDS_PATH.exists():
        download_rte_documents(output_dir=DEFAULT_RTE_RAW_DIR, force=force_downloads)
        build_thresholds_2026_2027(raw_rte_dir=DEFAULT_RTE_RAW_DIR, output_path=DEFAULT_THRESHOLDS_PATH)
    else:
        load_thresholds(DEFAULT_THRESHOLDS_PATH)

    # 4. ODRÉ eCO2mix & wind/solar capacity
    download_odre_cons_def(raw_dir=DEFAULT_ODRE_RAW_DIR, force=force_downloads or refresh_current)
    download_odre_tr(raw_dir=DEFAULT_ODRE_RAW_DIR, force=force_downloads or refresh_current)
    wind_raw = download_wind_capacity_raw(raw_dir=DEFAULT_ODRE_RAW_DIR, force=force_downloads or refresh_current)
    if force_downloads or refresh_current or not DEFAULT_WIND_CAP_PATH.exists():
        build_wind_capacity_reference(raw_path=wind_raw, output_path=DEFAULT_WIND_CAP_PATH)
    wind_ref = load_wind_capacity_reference(DEFAULT_WIND_CAP_PATH)
    odre_daily = load_odre_daily(DEFAULT_ODRE_RAW_DIR, require_6h6h=require_6h6h)

    # 5. Open-Meteo Historical hourly weather through latest ODRÉ complete date (+1 day for 6h-6h)
    max_odre_date = str(odre_daily["date"].max())
    meteo_end_date = (
        (date.fromisoformat(max_odre_date) + timedelta(days=1)).isoformat()
        if require_6h6h
        else max_odre_date
    )
    download_all_cities_openmeteo(
        cities=cities,
        end_date=meteo_end_date,
        raw_dir=DEFAULT_OPENMETEO_RAW_DIR,
        force=force_downloads,
    )
    meteo_daily = load_openmeteo_daily(cities=cities, raw_dir=DEFAULT_OPENMETEO_RAW_DIR)

    # 6. Merge ODRÉ targets, Open-Meteo features, and Tempo history
    merged = (
        odre_daily.merge(meteo_daily, on="date", how="inner")
        .merge(tempo_df, on="date", how="inner")
        .sort_values("date")
        .reset_index(drop=True)
    )

    red_dates = {date.fromisoformat(d) for d in tempo_df.loc[tempo_df["is_actual_red_day"], "date"]}
    merged["red_days_last_week"] = _compute_red_days_last_week(merged["date"], red_dates)
    return merged, holidays_ref, wind_ref


def build_v2_winter_dataset(
    start_season: str = "2017-2018",
    force_downloads: bool = False,
    refresh_current: bool = False,
    output_path: Path | str = DEFAULT_DATASET_PATH,
) -> pd.DataFrame:
    """Ensure all raw/reference artifacts exist and build `tempo_v2_winter_dataset.parquet`."""
    merged, holidays_ref, wind_ref = _prepare_merged_daily(
        force_downloads=force_downloads,
        refresh_current=refresh_current,
        require_6h6h=False,
    )

    # Filter to winter window (Nov 1 - Mar 31) from start_season onward
    parsed_dates = [date.fromisoformat(d) for d in merged["date"]]
    merged["winter_season"] = [get_winter_season(d) for d in parsed_dates]
    in_winter = pd.Series([is_in_winter_window(d) for d in parsed_dates], index=merged.index)
    df = merged[in_winter & (merged["winter_season"] >= start_season)].copy().reset_index(drop=True)

    winter_dates = [date.fromisoformat(d) for d in df["date"]]
    df["winter_start_year"] = [get_winter_start_year(d) for d in winter_dates]
    df["year"] = [d.year for d in winter_dates]
    df["month"] = [d.month for d in winter_dates]
    df["day"] = [d.day for d in winter_dates]
    df["day_of_year"] = [d.timetuple().tm_yday for d in winter_dates]
    df["dayofweek"] = [d.weekday() for d in winter_dates]
    df["is_week_day"] = df["dayofweek"] < 5
    df["is_public_holiday"] = [is_public_holiday(d) for d in winter_dates]
    df["is_rte_2026_excluded"] = [is_rte_2026_excluded_date(d) for d in winter_dates]
    df["is_bridge_day"] = [is_bridge_day(d) for d in winter_dates]
    df["school_holidays_count"] = [school_holidays_count(d, holidays_ref) for d in winter_dates]
    df["is_eligible_red_day"] = [is_eligible_red_day(d) for d in winter_dates]
    df["installed_wind_capacity_mw"] = [lookup_wind_capacity_mw(d, wind_ref) for d in winter_dates]

    nan_counts = df.isna().sum()
    cols_with_nan = nan_counts[nan_counts > 0]
    if not cols_with_nan.empty:
        raise ValueError(f"Output winter dataset contains NaN values: {cols_with_nan.to_dict()}")

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out, index=False)
    return df


def build_v2_full_year_dataset(
    start_season: str = "2017-2018",
    force_downloads: bool = False,
    refresh_current: bool = False,
    output_path: Path | str = DEFAULT_FULL_YEAR_DATASET_PATH,
) -> pd.DataFrame:
    """Build the full-year (Sep 1 - Aug 31) Tempo V2 dataset with 6h-6h residual load and solar features."""
    merged, holidays_ref, wind_ref = _prepare_merged_daily(
        force_downloads=force_downloads,
        refresh_current=refresh_current,
        require_6h6h=True,
    )

    parsed_dates = [date.fromisoformat(d) for d in merged["date"]]
    merged["winter_season"] = [get_winter_season(d) for d in parsed_dates]
    df = merged[
        (merged["winter_season"] >= start_season) & (merged["tempo_color"] != "UNKNOWN")
    ].copy().reset_index(drop=True)

    full_dates = [date.fromisoformat(d) for d in df["date"]]
    df["winter_start_year"] = [get_winter_start_year(d) for d in full_dates]
    df["tempo_day_index"] = [get_tempo_day_index(d) for d in full_dates]
    df["year"] = [d.year for d in full_dates]
    df["month"] = [d.month for d in full_dates]
    df["day"] = [d.day for d in full_dates]
    df["day_of_year"] = [d.timetuple().tm_yday for d in full_dates]
    df["dayofweek"] = [d.weekday() for d in full_dates]
    df["is_week_day"] = df["dayofweek"] < 5
    df["is_public_holiday"] = [is_public_holiday(d) for d in full_dates]
    df["is_rte_2026_excluded"] = [is_rte_2026_excluded_date(d) for d in full_dates]
    df["is_bridge_day"] = [is_bridge_day(d) for d in full_dates]
    df["school_holidays_count"] = [school_holidays_count(d, holidays_ref) for d in full_dates]
    df["is_eligible_red_day"] = [is_eligible_red_day(d) for d in full_dates]
    df["is_eligible_white_day"] = [is_eligible_white_day(d) for d in full_dates]
    df["is_actual_white_day"] = df["tempo_code"] == 2
    df["installed_wind_capacity_mw"] = [lookup_wind_capacity_mw(d, wind_ref) for d in full_dates]
    df["installed_solar_capacity_mw"] = [lookup_solar_capacity_mw(d, wind_ref) for d in full_dates]
    df["nat_solar_mw_proxy"] = df["nat_solar_6h6h_mean"] * df["installed_solar_capacity_mw"] / 1000.0

    nan_counts = df.isna().sum()
    cols_with_nan = nan_counts[nan_counts > 0]
    if not cols_with_nan.empty:
        raise ValueError(f"Output full-year dataset contains NaN values: {cols_with_nan.to_dict()}")

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out, index=False)
    return df


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Build the V2 PredicTempo Parquet datasets.")
    parser.add_argument("--start-season", default="2017-2018")
    parser.add_argument("--force", action="store_true", help="Re-download all raw data.")
    parser.add_argument("--refresh-current", action="store_true", help="Refresh 2026-2027 Tempo & ODRÉ tr.")
    parser.add_argument("--output", type=Path, default=DEFAULT_DATASET_PATH)
    parser.add_argument("--full-year-output", type=Path, default=DEFAULT_FULL_YEAR_DATASET_PATH)
    parser.add_argument("--winter-only", action="store_true", help="Only build winter dataset.")
    parser.add_argument("--full-year-only", action="store_true", help="Only build full-year dataset.")
    args = parser.parse_args(argv)

    if not args.full_year_only:
        df = build_v2_winter_dataset(
            start_season=args.start_season,
            force_downloads=args.force,
            refresh_current=args.refresh_current,
            output_path=args.output,
        )
        print(
            f"Built {args.output}: {len(df)} rows x {len(df.columns)} cols "
            f"({df['date'].min()} .. {df['date'].max()}, "
            f"eligible={int(df['is_eligible_red_day'].sum())}, "
            f"actual_reds={int(df['is_actual_red_day'].sum())})"
        )

    if not args.winter_only:
        df_fy = build_v2_full_year_dataset(
            start_season=args.start_season,
            force_downloads=args.force,
            refresh_current=args.refresh_current,
            output_path=args.full_year_output,
        )
        print(
            f"Built {args.full_year_output}: {len(df_fy)} rows x {len(df_fy.columns)} cols "
            f"({df_fy['date'].min()} .. {df_fy['date'].max()}, "
            f"eligible_white={int(df_fy['is_eligible_white_day'].sum())}, "
            f"actual_whites={int(df_fy['is_actual_white_day'].sum())})"
        )


if __name__ == "__main__":
    main()
