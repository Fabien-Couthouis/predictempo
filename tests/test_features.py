"""Unit tests for portable V2 feature engineering and legacy feature removal."""

from __future__ import annotations

from datetime import date

import numpy as np
import pandas as pd
import pytest

from predictempo.data.build_dataset import DEFAULT_DATASET_PATH, DEFAULT_FULL_YEAR_DATASET_PATH
from predictempo.data.calendar_fr import DEFAULT_HOLIDAYS_REF_PATH
from predictempo.features import (
    FORBIDDEN_LEGACY_COLUMNS,
    V2_FEATURE_COLUMNS,
    V2_WHITE_FEATURE_COLUMNS,
    build_feature_matrix,
    compute_calendar_and_structural_features,
    compute_white_calendar_and_structural_features,
)


@pytest.mark.skipif(not DEFAULT_HOLIDAYS_REF_PATH.exists(), reason="holidays_fr.json not yet generated")
def test_calendar_and_structural_features_holidays_and_bridges() -> None:
    test_dates = [
        date(2025, 12, 26),  # Bridge Friday after Thu Dec 25, 2025; all 3 zones on break
        date(2026, 1, 2),    # Bridge Friday after Thu Jan 1, 2026; all 3 zones on break
        date(2026, 1, 5),    # Normal Monday outside school breaks
        date(2018, 12, 24),  # Bridge Monday before Tue Dec 25, 2018
        date(2018, 12, 31),  # Bridge Monday before Tue Jan 1, 2019
        date(2027, 2, 18),   # Staggered Feb break (1..3 zones)
    ]
    df = compute_calendar_and_structural_features(test_dates)
    assert list(df.columns) == [
        "day_of_year",
        "dayofweek",
        "school_holidays_count",
        "is_bridge_day",
        "installed_wind_capacity_mw",
        "years_since_2017",
    ]
    assert all(dtype == np.float32 for dtype in df.dtypes)

    # Bridge Fridays
    assert df.loc[0, "is_bridge_day"] == 1.0
    assert df.loc[0, "dayofweek"] == 4.0
    assert df.loc[0, "school_holidays_count"] == 3.0
    assert df.loc[1, "is_bridge_day"] == 1.0
    assert df.loc[1, "day_of_year"] == 2.0

    # Normal Monday
    assert df.loc[2, "is_bridge_day"] == 0.0
    assert df.loc[2, "school_holidays_count"] == 0.0
    assert df.loc[2, "years_since_2017"] == 8.0  # 2025-2026 season

    # Bridge Mondays
    assert df.loc[3, "is_bridge_day"] == 1.0
    assert df.loc[4, "is_bridge_day"] == 1.0
    assert df.loc[3, "years_since_2017"] == 1.0  # 2018-2019 season

    # Staggered Feb 2027
    assert 1.0 <= df.loc[5, "school_holidays_count"] <= 3.0
    assert df.loc[5, "years_since_2017"] == 9.0  # 2026-2027 season
    assert df.loc[5, "installed_wind_capacity_mw"] == pytest.approx(27000.0)


@pytest.mark.skipif(not DEFAULT_DATASET_PATH.exists(), reason="tempo_v2_winter_dataset.parquet not yet built")
def test_build_feature_matrix_excludes_legacy_columns_and_matches_schema() -> None:
    raw_df = pd.read_parquet(DEFAULT_DATASET_PATH)
    elig = raw_df[raw_df["is_eligible_red_day"]].copy()

    X = build_feature_matrix(elig)
    assert len(X) == len(elig)
    assert list(X.columns) == list(V2_FEATURE_COLUMNS)
    assert len(X.columns) == 21
    assert all(dtype == np.float32 for dtype in X.dtypes)
    assert int(X.isna().sum().sum()) == 0

    for forbidden in FORBIDDEN_LEGACY_COLUMNS:
        assert forbidden not in X.columns

    with pytest.raises(ValueError, match="Forbidden legacy/target columns"):
        build_feature_matrix(elig, feature_columns=[*V2_FEATURE_COLUMNS, "is_week_day"])


@pytest.mark.skipif(not DEFAULT_HOLIDAYS_REF_PATH.exists(), reason="holidays_fr.json not yet generated")
def test_white_calendar_and_structural_features() -> None:
    test_dates = [
        date(2026, 12, 25),  # Christmas (Fri)
        date(2027, 1, 1),    # New Year (Fri)
        date(2027, 3, 29),   # Easter Monday
        date(2027, 5, 15),   # Normal Saturday in May
    ]
    df = compute_white_calendar_and_structural_features(test_dates)
    assert list(df.columns) == [
        "day_of_year",
        "dayofweek",
        "is_public_holiday",
        "school_holidays_count",
        "is_bridge_day",
        "installed_wind_capacity_mw",
        "installed_solar_capacity_mw",
        "years_since_2017",
    ]
    assert all(dtype == np.float32 for dtype in df.dtypes)
    assert list(df["is_public_holiday"]) == [1.0, 1.0, 1.0, 0.0]
    assert all(cap == pytest.approx(35000.0) for cap in df["installed_solar_capacity_mw"])


@pytest.mark.skipif(not DEFAULT_FULL_YEAR_DATASET_PATH.exists(), reason="tempo_v2_full_year_dataset.parquet not yet built")
def test_build_white_feature_matrix_excludes_legacy_columns_and_matches_schema() -> None:
    raw_df = pd.read_parquet(DEFAULT_FULL_YEAR_DATASET_PATH)
    elig = raw_df[raw_df["is_eligible_white_day"]].copy()

    X = build_feature_matrix(elig, feature_columns=V2_WHITE_FEATURE_COLUMNS)
    assert len(X) == len(elig)
    assert list(X.columns) == list(V2_WHITE_FEATURE_COLUMNS)
    assert len(X.columns) == 23
    assert all(dtype == np.float32 for dtype in X.dtypes)
    assert int(X.isna().sum().sum()) == 0

    for forbidden in ("is_actual_white_day", "tempo_color", "cf_color_2026"):
        with pytest.raises(ValueError, match="Forbidden legacy/target columns"):
            build_feature_matrix(elig, feature_columns=[*V2_WHITE_FEATURE_COLUMNS, forbidden])
