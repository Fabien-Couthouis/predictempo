"""Unit tests for ODRÉ eCO2mix consolidation, DST handling, and wind capacity lookup."""

from __future__ import annotations

from datetime import date, timedelta
import math

import pandas as pd
import pytest

from predictempo.data.odre import (
    DEFAULT_WIND_CAP_PATH,
    load_wind_capacity_reference,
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
