"""Train/serve-aligned V2 feature engineering and ONNX-exportable SinCosTransformer."""

from __future__ import annotations

from datetime import date, datetime
from typing import Any, Sequence

import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor
from onnxmltools.convert.lightgbm.operator_converters.LightGbm import convert_lightgbm
from skl2onnx import update_registered_converter
from skl2onnx.algebra.onnx_ops import OnnxConcat, OnnxCos, OnnxMul, OnnxSin
from skl2onnx.common.data_types import FloatTensorType
from skl2onnx.common.shape_calculator import calculate_linear_regressor_output_shapes
from sklearn.base import BaseEstimator, TransformerMixin

from predictempo.data.calendar_fr import (
    get_winter_start_year,
    is_bridge_day,
    is_public_holiday,
    load_holidays_reference,
    school_holidays_count,
)
from predictempo.data.odre import (
    load_wind_capacity_reference,
    lookup_solar_capacity_mw,
    lookup_wind_capacity_mw,
)

TREND_BASE_YEAR = 2017
SIN_COS_COLUMN = "day_of_year"
SIN_COS_PERIOD = 365.25

FORBIDDEN_LEGACY_COLUMNS: tuple[str, ...] = (
    "is_week_day",
    "red_days_last_week",
    "is_actual_red_day",
    "is_red_day",
    "is_actual_white_day",
    "is_white_day",
    "is_red_day_2026",
    "is_white_day_2026",
    "cf_color_2026",
    "cf_stock_before",
    "cf_stock_after",
    "cf_red_stock_before",
    "cf_red_stock_after",
    "cf_white_stock_before",
    "cf_white_stock_after",
    "tempo_code",
    "tempo_color",
)

CITY_IDS: tuple[str, ...] = (
    "BORDEAUX",
    "LILLE",
    "LYON",
    "MARSEILLE",
    "NANTES",
    "PARIS",
    "REIMS",
    "RENNES",
    "STRASBOURG",
    "TOULON",
    "TOULOUSE",
)

CALENDAR_AND_STRUCTURAL_COLUMNS: tuple[str, ...] = (
    "day_of_year",
    "dayofweek",
    "school_holidays_count",
    "is_bridge_day",
    "installed_wind_capacity_mw",
    "years_since_2017",
)

NATIONAL_WEATHER_COLUMNS: tuple[str, ...] = (
    "nat_temp_morning",
    "nat_temp_evening",
    "nat_temp_mean",
    "nat_wind_morning",
    "nat_wind_evening",
    "nat_wind_mean",
    "nat_temp_mean_lag1",
    "nat_temp_mean_lag2",
    "nat_temp_mean_lag3",
    "nat_temp_mean_3d_lag",
    "nat_temp_evening_lag1",
    "nat_temp_evening_lag2",
    "nat_temp_evening_lag3",
    "nat_temp_evening_3d_lag",
    "nat_cold_wave_delta",
)

CITY_WEATHER_COLUMNS: tuple[str, ...] = tuple(
    f"{prefix}_{city_id}"
    for city_id in CITY_IDS
    for prefix in (
        "temp_morning",
        "temp_evening",
        "wind_morning",
        "wind_evening",
        "temp_mean_3d_lag",
    )
)

V2_FULL_FEATURE_COLUMNS: tuple[str, ...] = (
    CALENDAR_AND_STRUCTURAL_COLUMNS + NATIONAL_WEATHER_COLUMNS + CITY_WEATHER_COLUMNS
)

V2_FEATURE_COLUMNS: tuple[str, ...] = (
    CALENDAR_AND_STRUCTURAL_COLUMNS + NATIONAL_WEATHER_COLUMNS
)

WHITE_CALENDAR_AND_STRUCTURAL_COLUMNS: tuple[str, ...] = (
    "day_of_year",
    "dayofweek",
    "is_public_holiday",
    "school_holidays_count",
    "is_bridge_day",
    "installed_wind_capacity_mw",
    "installed_solar_capacity_mw",
    "years_since_2017",
)

WHITE_NATIONAL_WEATHER_COLUMNS: tuple[str, ...] = (
    "nat_temp_6h6h_mean",
    "nat_temp_morning",
    "nat_temp_evening",
    "nat_wind_6h6h_mean",
    "nat_solar_6h6h_mean",
    "nat_solar_mw_proxy",
    "nat_temp_mean_lag1",
    "nat_temp_mean_lag2",
    "nat_temp_mean_lag3",
    "nat_temp_mean_3d_lag",
    "nat_temp_evening_lag1",
    "nat_temp_evening_lag2",
    "nat_temp_evening_lag3",
    "nat_temp_evening_3d_lag",
    "nat_cold_wave_delta",
)

V2_WHITE_FEATURE_COLUMNS: tuple[str, ...] = (
    WHITE_CALENDAR_AND_STRUCTURAL_COLUMNS + WHITE_NATIONAL_WEATHER_COLUMNS
)


def _parse_date(value: date | datetime | str) -> date:
    if isinstance(value, datetime):
        return value.date()
    if isinstance(value, date):
        return value
    return date.fromisoformat(str(value))


def compute_calendar_and_structural_features(
    dates: Sequence[date | datetime | str],
    holidays_ref: dict[str, Any] | None = None,
    wind_ref: dict[str, Any] | None = None,
) -> pd.DataFrame:
    """Compute portable calendar and structural grid features for a sequence of dates."""
    hol = holidays_ref if holidays_ref is not None else load_holidays_reference()
    wind = wind_ref if wind_ref is not None else load_wind_capacity_reference()

    rows: list[dict[str, float]] = []
    for raw_d in dates:
        d = _parse_date(raw_d)
        rows.append(
            {
                "day_of_year": float(d.timetuple().tm_yday),
                "dayofweek": float(d.weekday()),
                "school_holidays_count": float(school_holidays_count(d, hol)),
                "is_bridge_day": 1.0 if is_bridge_day(d) else 0.0,
                "installed_wind_capacity_mw": float(lookup_wind_capacity_mw(d, wind)),
                "years_since_2017": float(get_winter_start_year(d) - TREND_BASE_YEAR),
            }
        )

    return pd.DataFrame(rows, columns=list(CALENDAR_AND_STRUCTURAL_COLUMNS), dtype=np.float32)


def compute_white_calendar_and_structural_features(
    dates: Sequence[date | datetime | str],
    holidays_ref: dict[str, Any] | None = None,
    wind_ref: dict[str, Any] | None = None,
) -> pd.DataFrame:
    """Compute portable calendar and structural grid features for the full-year White model."""
    hol = holidays_ref if holidays_ref is not None else load_holidays_reference()
    wind = wind_ref if wind_ref is not None else load_wind_capacity_reference()

    rows: list[dict[str, float]] = []
    for raw_d in dates:
        d = _parse_date(raw_d)
        rows.append(
            {
                "day_of_year": float(d.timetuple().tm_yday),
                "dayofweek": float(d.weekday()),
                "is_public_holiday": 1.0 if is_public_holiday(d) else 0.0,
                "school_holidays_count": float(school_holidays_count(d, hol)),
                "is_bridge_day": 1.0 if is_bridge_day(d) else 0.0,
                "installed_wind_capacity_mw": float(lookup_wind_capacity_mw(d, wind)),
                "installed_solar_capacity_mw": float(lookup_solar_capacity_mw(d, wind)),
                "years_since_2017": float(get_winter_start_year(d) - TREND_BASE_YEAR),
            }
        )

    return pd.DataFrame(rows, columns=list(WHITE_CALENDAR_AND_STRUCTURAL_COLUMNS), dtype=np.float32)


def build_feature_matrix(
    df: pd.DataFrame,
    feature_columns: Sequence[str] = V2_FEATURE_COLUMNS,
    holidays_ref: dict[str, Any] | None = None,
    wind_ref: dict[str, Any] | None = None,
) -> pd.DataFrame:
    """Assemble the float32 V2 feature matrix without legacy or leaking columns."""
    forbidden_requested = [c for c in feature_columns if c in FORBIDDEN_LEGACY_COLUMNS]
    if forbidden_requested:
        raise ValueError(f"Forbidden legacy/target columns requested in X: {forbidden_requested}")

    work = df.copy()
    if "years_since_2017" in feature_columns and "years_since_2017" not in work.columns:
        if "winter_start_year" in work.columns:
            work["years_since_2017"] = work["winter_start_year"].astype(np.float32) - float(TREND_BASE_YEAR)
        elif "date" in work.columns:
            work["years_since_2017"] = [
                float(get_winter_start_year(_parse_date(d)) - TREND_BASE_YEAR) for d in work["date"]
            ]

    missing_cal = [c for c in WHITE_CALENDAR_AND_STRUCTURAL_COLUMNS if c in feature_columns and c not in work.columns]
    if missing_cal:
        if "date" not in work.columns:
            raise KeyError(f"Missing calendar/structural columns {missing_cal} and no 'date' column to derive them")
        cal_df = compute_white_calendar_and_structural_features(
            work["date"].tolist(),
            holidays_ref=holidays_ref,
            wind_ref=wind_ref,
        )
        for col in missing_cal:
            work[col] = cal_df[col].to_numpy(dtype=np.float32)

    if (
        "nat_solar_mw_proxy" in feature_columns
        and "nat_solar_mw_proxy" not in work.columns
        and "nat_solar_6h6h_mean" in work.columns
        and "installed_solar_capacity_mw" in work.columns
    ):
        work["nat_solar_mw_proxy"] = (
            work["nat_solar_6h6h_mean"].astype(np.float32)
            * work["installed_solar_capacity_mw"].astype(np.float32)
            / np.float32(1000.0)
        )

    missing = [c for c in feature_columns if c not in work.columns]
    if missing:
        raise KeyError(f"Missing required feature columns: {missing}")

    X = work[list(feature_columns)].astype(np.float32)
    nan_cols = X.columns[X.isna().any()].tolist()
    if nan_cols:
        raise ValueError(f"Feature matrix contains NaNs in columns: {nan_cols}")
    return X


class SinCosTransformer(BaseEstimator, TransformerMixin):
    """Cyclically encode `day_of_year` via sin/cos with period 365.25 and pass through other columns."""

    def __init__(self, column: str = SIN_COS_COLUMN, period: float = SIN_COS_PERIOD) -> None:
        self.column = column
        self.period = period

    def fit(self, X: pd.DataFrame | np.ndarray, y: Any = None) -> "SinCosTransformer":
        if isinstance(X, pd.DataFrame):
            cols = list(X.columns)
            if self.column not in cols:
                raise ValueError(f"Column {self.column!r} not found in input DataFrame")
            self.feature_names_in_ = np.asarray(cols, dtype=object)
            self.column_index_ = cols.index(self.column)
        else:
            self.column_index_ = 0
        return self

    def transform(self, X: pd.DataFrame | np.ndarray) -> np.ndarray:
        if isinstance(X, pd.DataFrame):
            if self.column not in X.columns:
                raise ValueError(f"Column {self.column!r} not found in input DataFrame")
            doy = X[self.column].to_numpy(dtype=np.float32)
            other_cols = X.drop(columns=[self.column]).to_numpy(dtype=np.float32)
        else:
            arr = np.asarray(X, dtype=np.float32)
            col_idx = getattr(self, "column_index_", 0)
            doy = arr[:, col_idx]
            other_cols = np.delete(arr, col_idx, axis=1)

        angle = np.float32(2.0 * np.pi / float(self.period)) * doy
        sin_feat = np.sin(angle).astype(np.float32)
        cos_feat = np.cos(angle).astype(np.float32)
        if other_cols.shape[1] == 0:
            return np.column_stack([sin_feat, cos_feat]).astype(np.float32)
        return np.column_stack([sin_feat, cos_feat, other_cols]).astype(np.float32)


def sin_cos_shape_calculator(operator: Any) -> None:
    """Compute output shape `[Batch, K + 1]` for `K` scalar/vector inputs."""
    batch_dim = operator.inputs[0].type.shape[0]
    n_inputs = sum(inp.type.shape[1] for inp in operator.inputs)
    operator.outputs[0].type = FloatTensorType([batch_dim, n_inputs + 1])


def sin_cos_converter(scope: Any, operator: Any, container: Any) -> None:
    """Convert `SinCosTransformer` into ONNX Mul -> Sin/Cos -> Concat ops."""
    raw_op = operator.raw_operator
    col_name = getattr(raw_op, "column", SIN_COS_COLUMN)
    period = float(getattr(raw_op, "period", SIN_COS_PERIOD))

    doy_input = None
    others = []
    for inp in operator.inputs:
        if inp.raw_name == col_name:
            doy_input = inp
        else:
            others.append(inp)

    if doy_input is None:
        raise ValueError(f"Input {col_name!r} not found in operator inputs.")

    multiplier = np.array([2.0 * np.pi / period], dtype=np.float32)
    scaled_x = OnnxMul(doy_input, multiplier, op_version=container.target_opset)
    sin_node = OnnxSin(scaled_x, op_version=container.target_opset)
    cos_node = OnnxCos(scaled_x, op_version=container.target_opset)

    OnnxConcat(
        sin_node,
        cos_node,
        *others,
        axis=1,
        op_version=container.target_opset,
        output_names=operator.outputs[0].full_name,
    ).add_to(scope, container)


def register_onnx_converters() -> None:
    """Register `SinCosTransformer` and `LGBMRegressor` converters with `skl2onnx`."""
    update_registered_converter(
        SinCosTransformer,
        "SinCosTransformer",
        sin_cos_shape_calculator,
        sin_cos_converter,
    )
    update_registered_converter(
        LGBMRegressor,
        "LightGbmLGBMRegressor",
        calculate_linear_regressor_output_shapes,
        convert_lightgbm,
    )

