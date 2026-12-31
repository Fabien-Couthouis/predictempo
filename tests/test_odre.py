"""Unit tests for ODRÉ eCO2mix consolidation, DST handling, and wind capacity lookup."""

from __future__ import annotations

from datetime import date, timedelta
import math

import pandas as pd
import pytest

from predictempo.data.odre import (
    DEFAULT_WIND_CAP_PATH,
    load_wind_capacity_reference,
    lookup_solar_capacity_mw,
    lookup_wind_capacity_mw,
    process_odre_frames,
)


def _make_15min_day(day_str: str, base_load: float, *, include_null_15_45: bool = True) -> pd.DataFrame:
    ts = pd.date_range(f"{day_str} 00:00", f"{day_str} 23:45", freq="15min", tz="Europe/Paris")
    rows = []
    for t in ts:
        is_quarter = t.minute in (15, 45)
        if include_null_15_45 and is_quarter:
            cons, eol, sol, prev = None, None, None, base_load
        else:
            hour_bump = 4000.0 if t.hour == 19 else 0.0
            cons = base_load + hour_bump
            eol = 2000.0
            sol = 500.0
            prev = cons + 300.0
        rows.append(
            {
                "date_heure": t.tz_convert("UTC").isoformat(),
                "consommation": cons,
                "prevision_j1": prev,
                "eolien": eol,
                "solaire": sol,
            }
        )
    return pd.DataFrame(rows)


def test_process_odre_filters_15min_nulls_and_prioritizes_cons_def() -> None:
    df_def = _make_15min_day("2026-01-15", 60000.0, include_null_15_45=True)
    df_tr_overlap = _make_15min_day("2026-01-15", 99999.0, include_null_15_45=True)
    df_tr_new = _make_15min_day("2026-01-16", 61000.0, include_null_15_45=False)
    df_tr = pd.concat([df_tr_overlap, df_tr_new], ignore_index=True)

    daily = process_odre_frames(df_def, df_tr)
    assert list(daily["date"]) == ["2026-01-15", "2026-01-16"]

    row_15 = daily.iloc[0]
    assert row_15["odre_source"] == "cons-def"
    assert row_15["n_valid_hours"] == 24
    # Peak at 19h: 60000 + 4000 - 2000 - 500 = 61500
    assert row_15["peak_residual_load_mw"] == pytest.approx(61500.0)
    assert row_15["peak_hour_paris"] == 19

    row_16 = daily.iloc[1]
    assert row_16["odre_source"] == "tr"
    assert row_16["peak_residual_load_mw"] == pytest.approx(62500.0)


def test_process_odre_handles_dst_and_drops_partial_day() -> None:
    # Spring forward (23h): 2024-03-31; Fall back (25h): 2024-10-27
    df_spring = _make_15min_day("2024-03-31", 50000.0)
    df_fall = _make_15min_day("2024-10-27", 52000.0)
    df_partial = _make_15min_day("2024-10-28", 53000.0).iloc[:48]  # only 12 hours

    daily = process_odre_frames(pd.concat([df_spring, df_fall, df_partial], ignore_index=True), pd.DataFrame())
    assert list(daily["date"]) == ["2024-03-31", "2024-10-27"]
    assert list(daily["n_valid_hours"]) == [23, 25]


@pytest.mark.skipif(not DEFAULT_WIND_CAP_PATH.exists(), reason="wind_capacity_mw.json not yet generated")
def test_wind_capacity_reference_covers_2017_to_2027_without_nan() -> None:
    ref = load_wind_capacity_reference()
    cur = date(2017, 11, 1)
    end = date(2027, 3, 31)
    while cur <= end:
        if cur.month in (11, 12, 1, 2, 3):
            cap = lookup_wind_capacity_mw(cur, ref)
            assert math.isfinite(cap) and cap > 10000.0
        cur += timedelta(days=1)
    assert lookup_wind_capacity_mw(date(2026, 12, 1), ref) == pytest.approx(
        ref["season_capacity_mw"]["2026-2027"]
    )


def test_process_odre_6h6h_alignment_and_dst() -> None:
    # Day 1: 00..05 -> cons=40000, 06..23 -> cons=50000 (residual = cons - 2500)
    # Day 2: 00..05 -> cons=60000, 06..23 -> cons=70000
    def make_split_day(day_str: str, early_cons: float, late_cons: float) -> pd.DataFrame:
        ts = pd.date_range(f"{day_str} 00:00", f"{day_str} 23:45", freq="15min", tz="Europe/Paris")
        rows = []
        for t in ts:
            if t.minute in (15, 45):
                continue
            cons = early_cons if t.hour < 6 else late_cons
            rows.append(
                {
                    "date_heure": t.tz_convert("UTC").isoformat(),
                    "consommation": cons,
                    "prevision_j1": cons,
                    "eolien": 2000.0,
                    "solaire": 500.0,
                }
            )
        return pd.DataFrame(rows)

    d1 = make_split_day("2026-01-15", 40000.0, 50000.0)
    d2 = make_split_day("2026-01-16", 60000.0, 70000.0)
    combined = pd.concat([d1, d2], ignore_index=True)

    daily = process_odre_frames(combined, pd.DataFrame(), require_6h6h=False)
    assert list(daily["date"]) == ["2026-01-15", "2026-01-16"]
    # 2026-01-15 6h-6h averages 18h of (50000-2500)=47500 and 6h of (60000-2500)=57500 -> 50000
    assert daily.iloc[0]["n_valid_hours_6h6h"] == 24
    assert daily.iloc[0]["mean_residual_load_6h6h_mw"] == pytest.approx(50000.0)
    # 2026-01-16 lacks 2026-01-17 00..05 -> 18h < 23 -> NaN
    assert daily.iloc[1]["n_valid_hours_6h6h"] == 18
    assert math.isnan(daily.iloc[1]["mean_residual_load_6h6h_mw"])

    daily_req = process_odre_frames(combined, pd.DataFrame(), require_6h6h=True)
    assert list(daily_req["date"]) == ["2026-01-15"]

    # DST 6h-6h transitions:
    # 2024-03-30 06:00 .. 2024-03-31 05:59 crosses spring-forward (23 hours)
    # 2024-10-26 06:00 .. 2024-10-27 05:59 crosses fall-back (25 hours)
    dst_frames = pd.concat(
        [
            _make_15min_day("2024-03-30", 50000.0),
            _make_15min_day("2024-03-31", 50000.0),
            _make_15min_day("2024-10-26", 52000.0),
            _make_15min_day("2024-10-27", 52000.0),
        ],
        ignore_index=True,
    )
    dst_daily = process_odre_frames(dst_frames, pd.DataFrame(), require_6h6h=True)
    assert list(dst_daily["date"]) == ["2024-03-30", "2024-10-26"]
    assert list(dst_daily["n_valid_hours_6h6h"]) == [23, 25]


@pytest.mark.skipif(not DEFAULT_WIND_CAP_PATH.exists(), reason="wind_capacity_mw.json not yet generated")
def test_solar_capacity_reference_covers_2017_to_2027_without_nan() -> None:
    ref = load_wind_capacity_reference()
    cur = date(2017, 9, 1)
    end = date(2027, 8, 31)
    while cur <= end:
        cap = lookup_solar_capacity_mw(cur, ref)
        assert math.isfinite(cap) and cap > 5000.0
        cur += timedelta(days=1)
    assert lookup_solar_capacity_mw(date(2026, 12, 1), ref) == pytest.approx(35000.0)
