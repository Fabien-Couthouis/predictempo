"""Unit tests for Open-Meteo hourly aggregation and strict lag causality."""

from __future__ import annotations

import pandas as pd
import pytest

from predictempo.data.cities import load_cities
from predictempo.data.openmeteo import DEFAULT_OPENMETEO_RAW_DIR, aggregate_openmeteo_daily


def _make_hourly_city_df(
    dates_and_temps: dict[str, tuple[float, float] | tuple[float, float, float]],
) -> pd.DataFrame:
    rows = []
    for d_str, vals in dates_and_temps.items():
        base_temp = vals[0]
        base_wind = vals[1]
        base_solar = vals[2] if len(vals) > 2 else 200.0
        for h in range(24):
            # Distinct morning (8,9,10) and evening (18,19,20) profiles
            if h in (8, 9, 10):
                t = base_temp + 2.0
                w = base_wind + 5.0
            elif h in (18, 19, 20):
                t = base_temp - 1.0
                w = base_wind - 2.0
            else:
                t = base_temp
                w = base_wind
            s = base_solar if 8 <= h <= 17 else 0.0
            rows.append(
                {
                    "time": f"{d_str}T{h:02d}:00",
                    "temperature_2m": t,
                    "wind_speed_100m": w,
                    "shortwave_radiation": s,
                }
            )
    return pd.DataFrame(rows)


def test_nov1_zero_nans_and_strict_lag_causality() -> None:
    cities = load_cities()
    base_schedule = {
        "2026-10-29": (10.0, 20.0),
        "2026-10-30": (8.0, 18.0),
        "2026-10-31": (6.0, 16.0),
        "2026-11-01": (4.0, 12.0),
        "2026-11-02": (5.0, 14.0),
    }
    frames = {c.id: _make_hourly_city_df(base_schedule) for c in cities}
    daily = aggregate_openmeteo_daily(frames, cities=cities)

    nov1 = daily[daily["date"] == "2026-11-01"].iloc[0]
    assert not nov1.isna().any()
    assert nov1["temp_morning_PARIS"] == pytest.approx(6.0)
    assert nov1["temp_evening_PARIS"] == pytest.approx(3.0)
    assert nov1["TN_PARIS"] == pytest.approx(3.0)
    assert nov1["TX_PARIS"] == pytest.approx(6.0)
    assert nov1["wind_morning_REIMS"] == pytest.approx(17.0)
    assert nov1["wind_evening_REIMS"] == pytest.approx(10.0)

    # Check 3-day lag on Nov 1 uses strictly Oct 29..31
    # Daily mean for (base_temp): (3*(b+2) + 3*(b-1) + 18*b) / 24 = b + 0.125
    expected_3d = ((10.125) + (8.125) + (6.125)) / 3.0
    assert nov1["nat_temp_mean_3d_lag"] == pytest.approx(expected_3d)

    # Mutate Nov 1 temperature sharply; Nov 1's own lags MUST NOT change
    perturbed = dict(base_schedule)
    perturbed["2026-11-01"] = (-10.0, 5.0)
    frames_pert = {c.id: _make_hourly_city_df(perturbed) for c in cities}
    daily_pert = aggregate_openmeteo_daily(frames_pert, cities=cities)
    nov1_pert = daily_pert[daily_pert["date"] == "2026-11-01"].iloc[0]
    assert nov1_pert["nat_temp_mean_3d_lag"] == pytest.approx(nov1["nat_temp_mean_3d_lag"])
    assert nov1_pert["nat_temp_evening_3d_lag"] == pytest.approx(nov1["nat_temp_evening_3d_lag"])


def test_6h6h_solar_aggregation_and_sep1_inertia() -> None:
    cities = load_cities()
    # Aug 29..Sep 2 so Sep 1 has complete 3-day inertia and 6h-6h window
    schedule = {
        "2026-08-29": (18.0, 10.0, 400.0),
        "2026-08-30": (20.0, 12.0, 420.0),
        "2026-08-31": (22.0, 14.0, 440.0),
        "2026-09-01": (24.0, 16.0, 480.0),
        "2026-09-02": (12.0, 8.0, 100.0),
    }
    frames = {}
    for c in cities:
        # Give BORDEAUX/TOULOUSE higher solar to verify solar_weight weighting
        if c.id in ("BORDEAUX", "TOULOUSE"):
            c_sched = {d: (t, w, s * 1.5) for d, (t, w, s) in schedule.items()}
        else:
            c_sched = schedule
        frames[c.id] = _make_hourly_city_df(c_sched)

    daily = aggregate_openmeteo_daily(frames, cities=cities)
    sep1 = daily[daily["date"] == "2026-09-01"].iloc[0]
    assert not sep1.isna().any()
    assert sep1["nat_solar_6h6h_mean"] > 0.0
    # Sep 1 06:00..23:00 has 10 daytime hours (08..17); Sep 2 00:00..05:00 has 0 daytime hours -> 480 * 10 / 24 = 200
    # Weighted by 0.42 * 1.5 + 0.58 * 1.0 = 1.21 -> 200 * 1.21 = 242.0
    assert sep1["nat_solar_6h6h_mean"] == pytest.approx(242.0)

    # Trailing day (2026-09-02) has no Sep 3 00..05 -> NaN 6h-6h
    sep2 = daily[daily["date"] == "2026-09-02"].iloc[0]
    assert pd.isna(sep2["nat_solar_6h6h_mean"])


def test_raw_openmeteo_parquets_exist_if_downloaded() -> None:
    if not (DEFAULT_OPENMETEO_RAW_DIR / "PARIS.parquet").exists():
        pytest.skip("Open-Meteo raw Parquet files not yet downloaded")
    for city in load_cities():
        p = DEFAULT_OPENMETEO_RAW_DIR / f"{city.id}.parquet"
        assert p.exists() and p.stat().st_size > 0
        df = pd.read_parquet(p)
        assert "shortwave_radiation" in df.columns
        assert str(df["time"].max())[:10] >= "2026-12-30"
        assert not df[["temperature_2m", "wind_speed_100m", "shortwave_radiation"]].isna().any().any()
