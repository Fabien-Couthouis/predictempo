"""Integrity tests for the assembled V2 winter Parquet dataset."""

from __future__ import annotations

import pandas as pd
import pytest

from predictempo.data.build_dataset import DEFAULT_DATASET_PATH
from predictempo.data.cities import load_cities
from predictempo.data.odre import load_wind_capacity_reference


@pytest.mark.skipif(not DEFAULT_DATASET_PATH.exists(), reason="tempo_v2_winter_dataset.parquet not yet built")
def test_v2_winter_dataset_integrity_and_coverage() -> None:
    df = pd.read_parquet(DEFAULT_DATASET_PATH)
    assert not df.empty
    assert df["date"].is_unique

    # Zero NaNs across every column
    assert int(df.isna().sum().sum()) == 0

    # Coverage from 2017-2018 through 2026-2027 (at least through late Dec 2026)
    seasons = sorted(df["winter_season"].unique())
    assert seasons[0] == "2017-2018"
    assert "2026-2027" in seasons
    assert df["date"].max() >= "2026-12-28"

    # Complete 151/152 day counts for completed winters 2017-2018 .. 2025-2026
    for season in seasons[:-1]:
        n_days = int((df["winter_season"] == season).sum())
        assert n_days in (151, 152), f"Unexpected day count {n_days} for {season}"

    # All 11 cities (including REIMS and RENNES) present with hourly & inertia features
    for city in load_cities():
        for prefix in ("TN", "TX", "temp_morning", "temp_evening", "wind_morning", "wind_evening", "temp_mean_3d_lag"):
            assert f"{prefix}_{city.id}" in df.columns

    # RTE 2026 calendar eligibility checks
    dec24 = df[df["date"] == "2026-12-24"].iloc[0]
    assert not bool(dec24["is_eligible_red_day"])
    nov26 = df[df["date"] == "2026-11-26"].iloc[0]
    assert bool(nov26["is_eligible_red_day"])
    assert bool(nov26["is_actual_red_day"])

    # Wind capacity parity with wind_capacity_mw.json
    wind_ref = load_wind_capacity_reference()
    s2627 = df[df["winter_season"] == "2026-2027"]
    assert (s2627["installed_wind_capacity_mw"] == wind_ref["season_capacity_mw"]["2026-2027"]).all()
