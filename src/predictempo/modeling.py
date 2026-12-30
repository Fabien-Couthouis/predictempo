"""Leave-One-Winter-Out LightGBM peak residual load modeling, calibration, and ONNX export."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
import json
import math
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import onnx
import onnxruntime as ort
import onnxslim
import pandas as pd
from lightgbm import LGBMRegressor
from skl2onnx import convert_sklearn
from skl2onnx.common.data_types import FloatTensorType
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import Pipeline

from predictempo.data.cities import load_cities
from predictempo.data.odre import load_wind_capacity_reference
from predictempo.data.paths import REFERENCE_DIR
from predictempo.features import (
    CITY_IDS,
    CITY_WEATHER_COLUMNS,
    SIN_COS_COLUMN,
    SIN_COS_PERIOD,
    SinCosTransformer,
    TREND_BASE_YEAR,
    V2_FEATURE_COLUMNS,
    V2_FULL_FEATURE_COLUMNS,
    build_feature_matrix,
    register_onnx_converters,
)

DEFAULT_ONNX_PATH = REFERENCE_DIR / "lgbm_peak_residual_load_v2.onnx"
DEFAULT_MODEL_CONFIG_PATH = REFERENCE_DIR / "model_config_v2.json"
DEFAULT_TRAIN_MAX_SEASON = "2025-2026"
TARGET_COLUMN = "peak_residual_load_mw"

NWP_TEMP_RMSE_C_BY_HORIZON: dict[int, float] = {1: 0.7, 2: 1.0, 3: 1.4, 4: 1.9, 5: 2.5}
NWP_WIND_RMSE_KMH_BY_HORIZON: dict[int, float] = {1: 3.5, 2: 5.0, 3: 7.0, 4: 9.0, 5: 11.5}

DEFAULT_LGBM_PARAMS: dict[str, Any] = {
    "objective": "regression",
    "n_estimators": 250,
    "learning_rate": 0.04,
    "max_depth": 4,
    "num_leaves": 12,
    "min_child_samples": 15,
    "subsample": 0.8,
    "subsample_freq": 1,
    "colsample_bytree": 0.8,
    "reg_alpha": 1.0,
    "reg_lambda": 5.0,
    "random_state": 42,
    "n_jobs": 1,
    "force_row_wise": True,
    "verbose": -1,
}


@dataclass(frozen=True)
class CvFoldResult:
    season: str
    n_samples: int
    mae_mw: float
    rmse_mw: float
    bias_mw: float


@dataclass(frozen=True)
class CvSummary:
    oof_predictions: np.ndarray
    overall_metrics: dict[str, float]
    fold_results: list[CvFoldResult]


@dataclass(frozen=True)
class EffacementAnalysis:
    n_actual_red: int
    n_non_red: int
    oof_resid_red_mean_mw: float
    oof_resid_red_median_mw: float
    oof_resid_non_red_mean_mw: float
    oof_resid_high_load_non_red_mean_mw: float
    j1_diff_red_mean_mw: float
    j1_diff_red_median_mw: float
    j1_diff_non_red_mean_mw: float
    j1_diff_non_red_median_mw: float


@dataclass(frozen=True)
class HorizonUncertainty:
    sigma_model_tail_mw: float
    sigma_meteo_mw_by_horizon: dict[str, float]
    sigma_mw_by_horizon: dict[str, float]
    ar1_rho: float
    upper_regime_threshold_mw: float
    upper_regime_mean_mw: float
    rte_pct_h1: float
    rte_pct_h2: float


@dataclass(frozen=True)
class TrainingArtifacts:
    onnx_path: Path
    config_path: Path
    config: dict[str, Any]
    cv_summary: CvSummary
    effacement: EffacementAnalysis
    uncertainty: HorizonUncertainty
    leaderboard: list[dict[str, Any]]


def filter_eligible_training_data(
    df: pd.DataFrame,
    max_season: str = DEFAULT_TRAIN_MAX_SEASON,
) -> pd.DataFrame:
    """Filter dataset to eligible winter workdays up to `max_season` inclusive."""
    mask = df["is_eligible_red_day"].astype(bool) & (df["winter_season"] <= max_season)
    return df.loc[mask].sort_values("date").reset_index(drop=True)


def build_pipeline(
    lgbm_params: dict[str, Any] | None = None,
    use_sin_cos: bool = True,
) -> Pipeline:
    """Build `Pipeline([SinCosTransformer, LGBMRegressor])` (or direct regressor when `use_sin_cos=False`)."""
    params = dict(DEFAULT_LGBM_PARAMS)
    if lgbm_params:
        params.update(lgbm_params)
    steps: list[tuple[str, Any]] = []
    if use_sin_cos:
        steps.append(("preprocessor", SinCosTransformer()))
    steps.append(("regressor", LGBMRegressor(**params)))
    return Pipeline(steps)


def compute_regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    """Compute overall and top-decile (`>= P90`) MAE, RMSE, R2, and bias in MW."""
    y_t = np.asarray(y_true, dtype=np.float64)
    y_p = np.asarray(y_pred, dtype=np.float64)
    p90 = float(np.quantile(y_t, 0.90))
    mask90 = y_t >= p90
    return {
        "n_samples": float(len(y_t)),
        "mae_mw": float(mean_absolute_error(y_t, y_p)),
        "rmse_mw": float(root_mean_squared_error(y_t, y_p)),
        "r2": float(r2_score(y_t, y_p)),
        "bias_mw": float(np.mean(y_p - y_t)),
        "p90_threshold_mw": p90,
        "p90_n_samples": float(np.sum(mask90)),
        "p90_mae_mw": float(mean_absolute_error(y_t[mask90], y_p[mask90])),
        "p90_rmse_mw": float(root_mean_squared_error(y_t[mask90], y_p[mask90])),
        "p90_bias_mw": float(np.mean(y_p[mask90] - y_t[mask90])),
    }


def run_leave_one_winter_out_cv(
    df_elig: pd.DataFrame,
    feature_columns: Sequence[str] = V2_FEATURE_COLUMNS,
    lgbm_params: dict[str, Any] | None = None,
    tail_weight: float = 1.0,
    use_sin_cos: bool = True,
) -> CvSummary:
    """Evaluate `LGBMRegressor` with Leave-One-Winter-Out `GroupKFold` by `winter_season`."""
    X = build_feature_matrix(df_elig, feature_columns=feature_columns)
    y = df_elig[TARGET_COLUMN].to_numpy(dtype=np.float64)
    groups = df_elig["winter_season"].to_numpy()
    unique_seasons = sorted(df_elig["winter_season"].unique())

    gkf = GroupKFold(n_splits=len(unique_seasons))
    oof = np.zeros(len(df_elig), dtype=np.float64)
    fold_results: list[CvFoldResult] = []

    for tr_idx, va_idx in gkf.split(X, y, groups):
        tr_seasons = set(groups[tr_idx])
        va_seasons = set(groups[va_idx])
        assert tr_seasons.isdisjoint(va_seasons), f"Temporal leakage across folds: {tr_seasons & va_seasons}"
        assert len(va_seasons) == 1, f"Expected 1 held-out winter per fold, got {va_seasons}"

        pipe = build_pipeline(lgbm_params, use_sin_cos=use_sin_cos)
        fit_kwargs: dict[str, Any] = {}
        if tail_weight != 1.0:
            p75 = float(np.quantile(y[tr_idx], 0.75))
            weights = np.where(y[tr_idx] >= p75, float(tail_weight), 1.0)
            fit_kwargs["regressor__sample_weight"] = weights

        pipe.fit(X.iloc[tr_idx], y[tr_idx], **fit_kwargs)
        preds = pipe.predict(X.iloc[va_idx]).astype(np.float64)
        oof[va_idx] = preds

        season_name = next(iter(va_seasons))
        fold_results.append(
            CvFoldResult(
                season=season_name,
                n_samples=len(va_idx),
                mae_mw=float(mean_absolute_error(y[va_idx], preds)),
                rmse_mw=float(root_mean_squared_error(y[va_idx], preds)),
                bias_mw=float(np.mean(preds - y[va_idx])),
            )
        )

    fold_results.sort(key=lambda r: r.season)
    overall = compute_regression_metrics(y, oof)
    return CvSummary(oof_predictions=oof, overall_metrics=overall, fold_results=fold_results)


def select_best_model_config(
    df_elig: pd.DataFrame,
    feature_columns: Sequence[str] = V2_FEATURE_COLUMNS,
    n_random_candidates: int = 36,
    seed: int = 42,
) -> tuple[dict[str, Any], float, list[dict[str, Any]]]:
    """Run a light deterministic regularized hyperparameter search via Leave-One-Winter-Out CV."""
    candidates: list[tuple[dict[str, Any], float]] = [
        ({"objective": "regression", "max_depth": 3, "num_leaves": 8, "n_estimators": 250, "learning_rate": 0.04, "min_child_samples": 15, "reg_alpha": 1.0, "reg_lambda": 5.0, "colsample_bytree": 0.8}, 1.0),
        ({"objective": "regression", "max_depth": 4, "num_leaves": 12, "n_estimators": 250, "learning_rate": 0.04, "min_child_samples": 15, "reg_alpha": 1.0, "reg_lambda": 5.0, "colsample_bytree": 0.8}, 1.0),
        ({"objective": "regression", "max_depth": 4, "num_leaves": 15, "n_estimators": 300, "learning_rate": 0.04, "min_child_samples": 20, "reg_alpha": 1.0, "reg_lambda": 5.0, "colsample_bytree": 0.8}, 2.0),
        ({"objective": "regression", "max_depth": 3, "num_leaves": 7, "n_estimators": 300, "learning_rate": 0.03, "min_child_samples": 20, "reg_alpha": 1.0, "reg_lambda": 10.0, "colsample_bytree": 0.85}, 1.5),
    ]

    rng = np.random.default_rng(seed)
    seen_keys: set[tuple[Any, ...]] = set()
    for ov, w in candidates:
        seen_keys.add(
            (
                ov["max_depth"],
                ov["num_leaves"],
                ov["learning_rate"],
                ov["n_estimators"],
                ov["min_child_samples"],
                ov["reg_alpha"],
                ov["reg_lambda"],
                ov["colsample_bytree"],
                w,
            )
        )

    depth_choices = [2, 3, 4]
    leaves_choices = [4, 7, 10, 15]
    lr_choices = [0.02, 0.03, 0.04, 0.05]
    n_est_choices = [200, 300, 450]
    min_child_choices = [15, 25, 35]
    alpha_choices = [0.5, 1.0, 5.0]
    lambda_choices = [1.0, 5.0, 15.0, 30.0]
    colsample_choices = [0.7, 0.85, 1.0]
    weight_choices = [1.0, 1.5, 2.0]

    attempts = 0
    while len(candidates) < 4 + n_random_candidates and attempts < 500:
        attempts += 1
        md = int(rng.choice(depth_choices))
        valid_leaves = [lv for lv in leaves_choices if lv <= (2 ** md)]
        nl = int(rng.choice(valid_leaves))
        lr = float(rng.choice(lr_choices))
        ne = int(rng.choice(n_est_choices))
        mc = int(rng.choice(min_child_choices))
        ra = float(rng.choice(alpha_choices))
        rl = float(rng.choice(lambda_choices))
        cs = float(rng.choice(colsample_choices))
        tw = float(rng.choice(weight_choices))
        key = (md, nl, lr, ne, mc, ra, rl, cs, tw)
        if key in seen_keys:
            continue
        seen_keys.add(key)
        candidates.append(
            (
                {
                    "objective": "regression",
                    "max_depth": md,
                    "num_leaves": nl,
                    "learning_rate": lr,
                    "n_estimators": ne,
                    "min_child_samples": mc,
                    "reg_alpha": ra,
                    "reg_lambda": rl,
                    "colsample_bytree": cs,
                },
                tw,
            )
        )

    ranked: list[tuple[float, dict[str, Any], float, dict[str, Any]]] = []

    for override, weight in candidates:
        params = dict(DEFAULT_LGBM_PARAMS)
        params.update(override)
        cv = run_leave_one_winter_out_cv(
            df_elig,
            feature_columns=feature_columns,
            lgbm_params=params,
            tail_weight=weight,
        )
        m = cv.overall_metrics
        score = 0.5 * m["rmse_mw"] + 0.5 * m["p90_rmse_mw"]
        entry = {
            "objective": params["objective"],
            "max_depth": params["max_depth"],
            "num_leaves": params["num_leaves"],
            "learning_rate": params["learning_rate"],
            "n_estimators": params["n_estimators"],
            "min_child_samples": params["min_child_samples"],
            "reg_alpha": params["reg_alpha"],
            "reg_lambda": params["reg_lambda"],
            "colsample_bytree": params["colsample_bytree"],
            "tail_weight": weight,
            "mae_mw": round(m["mae_mw"], 1),
            "rmse_mw": round(m["rmse_mw"], 1),
            "p90_mae_mw": round(m["p90_mae_mw"], 1),
            "p90_rmse_mw": round(m["p90_rmse_mw"], 1),
            "p90_bias_mw": round(m["p90_bias_mw"], 1),
            "selection_score": round(score, 1),
            "_params": params,
        }
        ranked.append((score, params, weight, entry))

    ranked.sort(key=lambda item: item[0])
    leaderboard = [item[3] for item in ranked]
    _, best_params, best_weight, _ = ranked[0]
    return best_params, best_weight, leaderboard


def run_feature_ablation_study(
    df_elig: pd.DataFrame,
    lgbm_params: dict[str, Any],
    tail_weight: float = 1.0,
) -> list[dict[str, Any]]:
    """Evaluate feature-group ablations around the 21-feature aggregated V2 baseline."""
    v1_cities = [c.id for c in load_cities() if c.v1_active]
    v1_weather_cols = [f"TN_{cid}" for cid in v1_cities] + [f"TX_{cid}" for cid in v1_cities]

    inertia_set = {
        "nat_temp_mean_lag1",
        "nat_temp_mean_lag2",
        "nat_temp_mean_lag3",
        "nat_temp_mean_3d_lag",
        "nat_temp_evening_lag1",
        "nat_temp_evening_lag2",
        "nat_temp_evening_lag3",
        "nat_temp_evening_3d_lag",
        "nat_cold_wave_delta",
    }
    wind_set = {"nat_wind_morning", "nat_wind_evening", "nat_wind_mean"}
    structural_set = {"installed_wind_capacity_mw", "years_since_2017"}
    calendar_set = {"dayofweek", "school_holidays_count", "is_bridge_day"}
    morning_set = {"nat_temp_morning", "nat_wind_morning"}

    ablation_specs: list[tuple[str, list[str], bool]] = [
        ("Aggregated V2 (21 features - active)", list(V2_FEATURE_COLUMNS), True),
        ("+ Per-city weather (Full 76 features)", list(V2_FULL_FEATURE_COLUMNS), True),
        ("- Thermal inertia J-1..J-3 lags", [c for c in V2_FEATURE_COLUMNS if c not in inertia_set], True),
        ("- Wind speed features", [c for c in V2_FEATURE_COLUMNS if c not in wind_set], True),
        ("- Structural trend & wind capacity", [c for c in V2_FEATURE_COLUMNS if c not in structural_set], True),
        ("- Calendar activity (dow/school/bridge)", [c for c in V2_FEATURE_COLUMNS if c not in calendar_set], True),
        ("- Cyclical day_of_year", [c for c in V2_FEATURE_COLUMNS if c != SIN_COS_COLUMN], False),
        ("- Morning peak slots", [c for c in V2_FEATURE_COLUMNS if c not in morning_set], True),
        ("V1-like weather baseline (9-city TN/TX + day_of_year)", [SIN_COS_COLUMN, *v1_weather_cols], True),
    ]

    results: list[dict[str, Any]] = []
    base_rmse: float | None = None
    base_p90_rmse: float | None = None

    for name, cols, use_sc in ablation_specs:
        cv = run_leave_one_winter_out_cv(
            df_elig,
            feature_columns=cols,
            lgbm_params=lgbm_params,
            tail_weight=tail_weight,
            use_sin_cos=use_sc,
        )
        m = cv.overall_metrics
        if base_rmse is None:
            base_rmse = m["rmse_mw"]
            base_p90_rmse = m["p90_rmse_mw"]
        results.append(
            {
                "name": name,
                "n_features": len(cols),
                "mae_mw": round(m["mae_mw"], 1),
                "rmse_mw": round(m["rmse_mw"], 1),
                "r2": round(m["r2"], 4),
                "p90_mae_mw": round(m["p90_mae_mw"], 1),
                "p90_rmse_mw": round(m["p90_rmse_mw"], 1),
                "p90_bias_mw": round(m["p90_bias_mw"], 1),
                "delta_rmse_mw": round(m["rmse_mw"] - base_rmse, 1),
                "delta_p90_rmse_mw": round(m["p90_rmse_mw"] - float(base_p90_rmse), 1),
            }
        )

    return results


def analyze_effacement_residuals(df_elig: pd.DataFrame, oof_pred: np.ndarray) -> EffacementAnalysis:
    """Check historical demand-response (effacement) residuals on red days vs J-1 RTE forecast."""
    y_actual = df_elig[TARGET_COLUMN].to_numpy(dtype=np.float64)
    oof_resid = y_actual - np.asarray(oof_pred, dtype=np.float64)
    j1_diff = y_actual - df_elig["peak_prevision_j1_residual_mw"].to_numpy(dtype=np.float64)
    is_red = df_elig["is_actual_red_day"].to_numpy(dtype=bool)
    p80 = float(np.quantile(y_actual, 0.80))
    high_non_red = (~is_red) & (y_actual >= p80)

    return EffacementAnalysis(
        n_actual_red=int(np.sum(is_red)),
        n_non_red=int(np.sum(~is_red)),
        oof_resid_red_mean_mw=float(np.mean(oof_resid[is_red])),
        oof_resid_red_median_mw=float(np.median(oof_resid[is_red])),
        oof_resid_non_red_mean_mw=float(np.mean(oof_resid[~is_red])),
        oof_resid_high_load_non_red_mean_mw=float(np.mean(oof_resid[high_non_red])),
        j1_diff_red_mean_mw=float(np.mean(j1_diff[is_red])),
        j1_diff_red_median_mw=float(np.median(j1_diff[is_red])),
        j1_diff_non_red_mean_mw=float(np.mean(j1_diff[~is_red])),
        j1_diff_non_red_median_mw=float(np.median(j1_diff[~is_red])),
    )


def _compute_ar1_lag1_correlation(df_elig: pd.DataFrame, residuals: np.ndarray) -> float:
    """Estimate empirical lag-1 autocorrelation across consecutive calendar days within seasons."""
    work = pd.DataFrame(
        {
            "date": df_elig["date"].to_numpy(),
            "winter_season": df_elig["winter_season"].to_numpy(),
            "resid": residuals,
        }
    )
    pairs_prev: list[float] = []
    pairs_curr: list[float] = []
    for _, g in work.groupby("winter_season"):
        g = g.sort_values("date").reset_index(drop=True)
        dates = [date.fromisoformat(str(d)) for d in g["date"]]
        res = g["resid"].to_numpy(dtype=np.float64)
        for i in range(1, len(g)):
            if (dates[i] - dates[i - 1]).days == 1:
                pairs_prev.append(float(res[i - 1]))
                pairs_curr.append(float(res[i]))
    if len(pairs_prev) < 10:
        return 0.0
    corr = float(np.corrcoef(pairs_prev, pairs_curr)[0, 1])
    if not math.isfinite(corr):
        return 0.0
    return float(max(0.0, min(0.95, corr)))


def calibrate_horizon_uncertainty(
    df_elig: pd.DataFrame,
    oof_pred: np.ndarray,
    fitted_pipeline: Pipeline,
    feature_columns: Sequence[str] = V2_FEATURE_COLUMNS,
    n_mc_perturb: int = 20,
    seed: int = 42,
) -> HorizonUncertainty:
    """Calibrate sigma(h) for h=1..5 and AR(1) rho from upper-regime OOF residuals + NWP sensitivity."""
    y = df_elig[TARGET_COLUMN].to_numpy(dtype=np.float64)
    residuals = y - np.asarray(oof_pred, dtype=np.float64)
    p75 = float(np.quantile(y, 0.75))
    upper_mask = y >= p75
    upper_resid = residuals[upper_mask]
    sigma_model_tail_mw = float(np.std(upper_resid, ddof=1))
    upper_mean_mw = float(np.mean(y[upper_mask]))
    rho = _compute_ar1_lag1_correlation(df_elig, residuals)

    X_upper = build_feature_matrix(df_elig.loc[upper_mask], feature_columns=feature_columns)
    pred_base = fitted_pipeline.predict(X_upper).astype(np.float64)

    cities = load_cities()
    load_weights = {c.id: c.load_weight for c in cities}
    wind_weights = {c.id: c.wind_weight for c in cities}

    rng = np.random.default_rng(seed)
    sigma_meteo_by_h: dict[str, float] = {}
    sigma_total_by_h: dict[str, float] = {}
    n_rows = len(X_upper)
    prev_total = 0.0

    for h in range(1, 6):
        sig_t = NWP_TEMP_RMSE_C_BY_HORIZON[h]
        sig_w = NWP_WIND_RMSE_KMH_BY_HORIZON[h]
        diffs: list[np.ndarray] = []

        for _ in range(n_mc_perturb):
            Xp = X_upper.copy()
            # Spatially coherent synoptic + local city error
            syn_t = rng.normal(0.0, math.sqrt(0.85) * sig_t, size=n_rows)
            syn_w = rng.normal(0.0, math.sqrt(0.85) * sig_w, size=n_rows)

            nat_t_delta = np.zeros(n_rows, dtype=np.float64)
            nat_w_delta = np.zeros(n_rows, dtype=np.float64)
            for cid in CITY_IDS:
                loc_t_m = rng.normal(0.0, math.sqrt(0.15) * sig_t, size=n_rows)
                loc_t_e = rng.normal(0.0, math.sqrt(0.15) * sig_t, size=n_rows)
                loc_w_m = rng.normal(0.0, math.sqrt(0.15) * sig_w, size=n_rows)
                loc_w_e = rng.normal(0.0, math.sqrt(0.15) * sig_w, size=n_rows)

                dt_m = syn_t + loc_t_m
                dt_e = syn_t + loc_t_e
                dw_m = syn_w + loc_w_m
                dw_e = syn_w + loc_w_e

                for col, delta in (
                    (f"temp_morning_{cid}", dt_m),
                    (f"temp_evening_{cid}", dt_e),
                ):
                    if col in Xp.columns:
                        Xp[col] = (Xp[col].to_numpy(dtype=np.float64) + delta).astype(np.float32)

                for col, delta in (
                    (f"wind_morning_{cid}", dw_m),
                    (f"wind_evening_{cid}", dw_e),
                ):
                    if col in Xp.columns:
                        Xp[col] = np.maximum(0.0, Xp[col].to_numpy(dtype=np.float64) + delta).astype(np.float32)

                nat_t_delta += load_weights[cid] * 0.5 * (dt_m + dt_e)
                nat_w_delta += wind_weights[cid] * 0.5 * (dw_m + dw_e)

            for col in ("nat_temp_morning", "nat_temp_evening", "nat_temp_mean"):
                if col in Xp.columns:
                    Xp[col] = (Xp[col].to_numpy(dtype=np.float64) + nat_t_delta).astype(np.float32)

            # Propagate forecast uncertainty into J-1..J-3 lags when h >= 2
            lag_count = min(h - 1, 3)
            if lag_count > 0:
                for lag_i in range(1, lag_count + 1):
                    lag_sig_t = NWP_TEMP_RMSE_C_BY_HORIZON[h - lag_i]
                    lag_dt = rng.normal(0.0, lag_sig_t, size=n_rows)
                    for col in (f"nat_temp_mean_lag{lag_i}", f"nat_temp_evening_lag{lag_i}"):
                        if col in Xp.columns:
                            Xp[col] = (Xp[col].to_numpy(dtype=np.float64) + lag_dt).astype(np.float32)

            if all(c in Xp.columns for c in ("nat_temp_mean_lag1", "nat_temp_mean_lag2", "nat_temp_mean_lag3", "nat_temp_mean_3d_lag")):
                Xp["nat_temp_mean_3d_lag"] = (
                    (
                        Xp["nat_temp_mean_lag1"].to_numpy(dtype=np.float64)
                        + Xp["nat_temp_mean_lag2"].to_numpy(dtype=np.float64)
                        + Xp["nat_temp_mean_lag3"].to_numpy(dtype=np.float64)
                    )
                    / 3.0
                ).astype(np.float32)
            if all(c in Xp.columns for c in ("nat_temp_evening_lag1", "nat_temp_evening_lag2", "nat_temp_evening_lag3", "nat_temp_evening_3d_lag")):
                Xp["nat_temp_evening_3d_lag"] = (
                    (
                        Xp["nat_temp_evening_lag1"].to_numpy(dtype=np.float64)
                        + Xp["nat_temp_evening_lag2"].to_numpy(dtype=np.float64)
                        + Xp["nat_temp_evening_lag3"].to_numpy(dtype=np.float64)
                    )
                    / 3.0
                ).astype(np.float32)
            if all(c in Xp.columns for c in ("nat_temp_evening", "nat_temp_mean_3d_lag", "nat_cold_wave_delta")):
                Xp["nat_cold_wave_delta"] = (
                    Xp["nat_temp_evening"].to_numpy(dtype=np.float64)
                    - Xp["nat_temp_mean_3d_lag"].to_numpy(dtype=np.float64)
                ).astype(np.float32)

            for col in ("nat_wind_morning", "nat_wind_evening", "nat_wind_mean"):
                if col in Xp.columns:
                    Xp[col] = np.maximum(0.0, Xp[col].to_numpy(dtype=np.float64) + nat_w_delta).astype(np.float32)

            pred_p = fitted_pipeline.predict(Xp).astype(np.float64)
            diffs.append(pred_p - pred_base)

        stacked = np.concatenate(diffs)
        sig_meteo = float(np.std(stacked, ddof=1))
        sig_total = float(math.hypot(sigma_model_tail_mw, sig_meteo))
        if sig_total < prev_total:
            sig_total = prev_total
        prev_total = sig_total

        sigma_meteo_by_h[str(h)] = round(sig_meteo, 2)
        sigma_total_by_h[str(h)] = round(sig_total, 2)

    return HorizonUncertainty(
        sigma_model_tail_mw=round(sigma_model_tail_mw, 2),
        sigma_meteo_mw_by_horizon=sigma_meteo_by_h,
        sigma_mw_by_horizon=sigma_total_by_h,
        ar1_rho=round(rho, 4),
        upper_regime_threshold_mw=round(p75, 2),
        upper_regime_mean_mw=round(upper_mean_mw, 2),
        rte_pct_h1=round(100.0 * sigma_total_by_h["1"] / upper_mean_mw, 2),
        rte_pct_h2=round(100.0 * sigma_total_by_h["2"] / upper_mean_mw, 2),
    )


def export_onnx_model(
    pipeline: Pipeline,
    feature_columns: Sequence[str] = V2_FEATURE_COLUMNS,
    onnx_path: Path | str = DEFAULT_ONNX_PATH,
    model_name: str = "lgbm_peak_residual_load_v2",
) -> Path:
    """Convert `Pipeline([SinCosTransformer, LGBMRegressor])` to slimmed single-output ONNX."""
    register_onnx_converters()
    initial_types = [(col, FloatTensorType([None, 1])) for col in feature_columns]
    raw_model = convert_sklearn(
        pipeline,
        model_name,
        initial_types=initial_types,
        target_opset={"": 12, "ai.onnx.ml": 2},
        doc_string=(
            "PredicTempo V2 peak residual load regressor (MW). "
            f"Inputs ({len(feature_columns)}): {','.join(feature_columns)}"
        ),
    )
    slim_model = onnxslim.slim(raw_model)
    out = Path(onnx_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    onnx.save(slim_model, str(out))
    return out


def predict_onnx(onnx_path: Path | str, X_df: pd.DataFrame) -> np.ndarray:
    """Run CPU `onnxruntime.InferenceSession` on a DataFrame matching ONNX input names."""
    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    input_names = [inp.name for inp in sess.get_inputs()]
    ort_inputs = {
        name: X_df[name].to_numpy(dtype=np.float32).reshape(-1, 1)
        for name in input_names
    }
    output_name = sess.get_outputs()[0].name
    preds = sess.run([output_name], ort_inputs)[0]
    return np.asarray(preds, dtype=np.float32).reshape(-1)


def verify_onnx_parity(
    pipeline: Pipeline,
    onnx_path: Path | str,
    X_df: pd.DataFrame,
    atol: float = 1.0,
    rtol: float = 1e-4,
) -> dict[str, Any]:
    """Assert single float32 ONNX output matches `pipeline.predict(X_df)` within tolerance."""
    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    outputs = sess.get_outputs()
    if len(outputs) != 1:
        raise ValueError(f"Expected 1 ONNX output, got {len(outputs)}: {[o.name for o in outputs]}")
    if outputs[0].type != "tensor(float)":
        raise ValueError(f"Expected float32 ONNX output, got {outputs[0].type}")

    pred_onnx = predict_onnx(onnx_path, X_df)
    pred_sk = np.asarray(pipeline.predict(X_df), dtype=np.float32).reshape(-1)
    if not np.allclose(pred_onnx, pred_sk, rtol=rtol, atol=atol):
        max_err = float(np.max(np.abs(pred_onnx - pred_sk)))
        raise AssertionError(f"ONNX parity failed: max_abs_err={max_err:.4f} MW > atol={atol}")

    abs_diff = np.abs(pred_onnx - pred_sk)
    return {
        "output_name": outputs[0].name,
        "output_type": outputs[0].type,
        "n_rows": int(len(X_df)),
        "max_abs_err_mw": float(np.max(abs_diff)),
        "mean_abs_err_mw": float(np.mean(abs_diff)),
    }


def train_and_export_v2(
    dataset_path: Path | str | None = None,
    onnx_path: Path | str = DEFAULT_ONNX_PATH,
    config_path: Path | str = DEFAULT_MODEL_CONFIG_PATH,
    max_train_season: str = DEFAULT_TRAIN_MAX_SEASON,
    feature_columns: Sequence[str] = V2_FEATURE_COLUMNS,
) -> TrainingArtifacts:
    """Run LOWO CV, select regularized LGBM, calibrate sigma(h)/rho, export ONNX + config."""
    from predictempo.data.build_dataset import DEFAULT_DATASET_PATH

    src = Path(dataset_path) if dataset_path is not None else DEFAULT_DATASET_PATH
    df_all = pd.read_parquet(src)
    df_elig_train = filter_eligible_training_data(df_all, max_season=max_train_season)
    df_all_elig = df_all[df_all["is_eligible_red_day"].astype(bool)].sort_values("date").reset_index(drop=True)
    X_all_elig = build_feature_matrix(df_all_elig, feature_columns=feature_columns)

    _, _, leaderboard_raw = select_best_model_config(
        df_elig_train, feature_columns=feature_columns
    )

    X_train = build_feature_matrix(df_elig_train, feature_columns=feature_columns)
    y_train = df_elig_train[TARGET_COLUMN].to_numpy(dtype=np.float64)

    best_params: dict[str, Any] | None = None
    tail_weight = 1.0
    prod_pipeline: Pipeline | None = None
    saved_onnx: Path | None = None
    parity: dict[str, Any] | None = None

    for entry in leaderboard_raw:
        cand_params = dict(entry["_params"])
        cand_weight = float(entry["tail_weight"])
        cand_pipe = build_pipeline(cand_params)
        fit_kwargs: dict[str, Any] = {}
        if cand_weight != 1.0:
            p75 = float(np.quantile(y_train, 0.75))
            fit_kwargs["regressor__sample_weight"] = np.where(y_train >= p75, cand_weight, 1.0)
        cand_pipe.fit(X_train, y_train, **fit_kwargs)

        cand_onnx = export_onnx_model(
            cand_pipe,
            feature_columns=feature_columns,
            onnx_path=onnx_path,
        )
        try:
            cand_parity = verify_onnx_parity(cand_pipe, cand_onnx, X_all_elig, atol=1.0, rtol=1e-4)
        except AssertionError:
            continue

        best_params = cand_params
        tail_weight = cand_weight
        prod_pipeline = cand_pipe
        saved_onnx = cand_onnx
        parity = cand_parity
        break

    if best_params is None or prod_pipeline is None or saved_onnx is None or parity is None:
        raise RuntimeError("No candidate model satisfied ONNX parity (atol <= 1.0 MW)")

    leaderboard = [{k: v for k, v in row.items() if k != "_params"} for row in leaderboard_raw]

    cv_summary = run_leave_one_winter_out_cv(
        df_elig_train,
        feature_columns=feature_columns,
        lgbm_params=best_params,
        tail_weight=tail_weight,
    )
    effacement = analyze_effacement_residuals(df_elig_train, cv_summary.oof_predictions)
    feature_ablation = run_feature_ablation_study(
        df_elig_train,
        lgbm_params=best_params,
        tail_weight=tail_weight,
    )

    uncertainty = calibrate_horizon_uncertainty(
        df_elig_train,
        cv_summary.oof_predictions,
        prod_pipeline,
        feature_columns=feature_columns,
    )

    wind_ref = load_wind_capacity_reference()
    config: dict[str, Any] = {
        "version": "2.0",
        "model_filename": Path(saved_onnx).name,
        "target": TARGET_COLUMN,
        "target_unit": "MW",
        "output_name": parity["output_name"],
        "training_seasons": sorted(df_elig_train["winter_season"].unique().tolist()),
        "trend_base_year": TREND_BASE_YEAR,
        "openmeteo_model": "best_match",
        "feature_columns": list(feature_columns),
        "sin_cos": {"column": SIN_COS_COLUMN, "period": SIN_COS_PERIOD},
        "lgbm_params": best_params,
        "tail_weight": tail_weight,
        "sigma_model_tail_mw": uncertainty.sigma_model_tail_mw,
        "sigma_meteo_mw_by_horizon": uncertainty.sigma_meteo_mw_by_horizon,
        "sigma_mw_by_horizon": uncertainty.sigma_mw_by_horizon,
        "ar1_rho": uncertainty.ar1_rho,
        "mc_trajectories": 1000,
        "decision_threshold": 0.50,
        "installed_wind_capacity_by_season_mw": wind_ref["season_capacity_mw"],
        "cv_metrics": {
            "overall": {k: round(v, 3) for k, v in cv_summary.overall_metrics.items()},
            "per_winter": [
                {
                    "season": r.season,
                    "n_samples": r.n_samples,
                    "mae_mw": round(r.mae_mw, 1),
                    "rmse_mw": round(r.rmse_mw, 1),
                    "bias_mw": round(r.bias_mw, 1),
                }
                for r in cv_summary.fold_results
            ],
        },
        "effacement_analysis": {
            "n_actual_red": effacement.n_actual_red,
            "n_non_red": effacement.n_non_red,
            "oof_resid_red_mean_mw": round(effacement.oof_resid_red_mean_mw, 1),
            "oof_resid_red_median_mw": round(effacement.oof_resid_red_median_mw, 1),
            "oof_resid_non_red_mean_mw": round(effacement.oof_resid_non_red_mean_mw, 1),
            "oof_resid_high_load_non_red_mean_mw": round(effacement.oof_resid_high_load_non_red_mean_mw, 1),
            "j1_diff_red_mean_mw": round(effacement.j1_diff_red_mean_mw, 1),
            "j1_diff_red_median_mw": round(effacement.j1_diff_red_median_mw, 1),
            "j1_diff_non_red_mean_mw": round(effacement.j1_diff_non_red_mean_mw, 1),
            "j1_diff_non_red_median_mw": round(effacement.j1_diff_non_red_median_mw, 1),
        },
        "feature_ablation": feature_ablation,
        "tuning_leaderboard_top5": leaderboard[:5],
        "onnx_parity": parity,
    }
    cfg_out = Path(config_path)
    cfg_out.parent.mkdir(parents=True, exist_ok=True)
    cfg_out.write_text(json.dumps(config, ensure_ascii=False, indent=2), encoding="utf-8")

    return TrainingArtifacts(
        onnx_path=saved_onnx,
        config_path=cfg_out,
        config=config,
        cv_summary=cv_summary,
        effacement=effacement,
        uncertainty=uncertainty,
        leaderboard=leaderboard,
    )


def main() -> None:
    artifacts = train_and_export_v2()
    m = artifacts.cv_summary.overall_metrics
    u = artifacts.uncertainty
    print(
        f"Exported V2 ONNX: {artifacts.onnx_path} "
        f"(parity max_err={artifacts.config['onnx_parity']['max_abs_err_mw']:.4f} MW)"
    )
    print(
        f"LOWO CV: MAE={m['mae_mw']:.1f} MW, RMSE={m['rmse_mw']:.1f} MW, "
        f"P90 MAE={m['p90_mae_mw']:.1f} MW, P90 RMSE={m['p90_rmse_mw']:.1f} MW"
    )
    print(f"Uncertainty: sigma={u.sigma_mw_by_horizon}, rho={u.ar1_rho}, RTE_h1={u.rte_pct_h1}%, RTE_h2={u.rte_pct_h2}%")
    print("Top 5 Tuning Leaderboard:")
    for row in artifacts.leaderboard[:5]:
        print(" ", row)


if __name__ == "__main__":
    main()
