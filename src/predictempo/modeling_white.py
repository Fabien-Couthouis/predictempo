"""Full-year non-Sunday 6h-6h mean residual load modeling, bivariate calibration, and ONNX export."""

from __future__ import annotations

from dataclasses import dataclass
import json
import math
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import Pipeline

from predictempo.data.odre import load_wind_capacity_reference
from predictempo.data.paths import REFERENCE_DIR
from predictempo.features import (
    SIN_COS_COLUMN,
    SIN_COS_PERIOD,
    TREND_BASE_YEAR,
    V2_WHITE_FEATURE_COLUMNS,
    build_feature_matrix,
)
from predictempo.modeling import (
    DEFAULT_LGBM_PARAMS,
    DEFAULT_MODEL_CONFIG_PATH,
    DEFAULT_TRAIN_MAX_SEASON,
    NWP_TEMP_RMSE_C_BY_HORIZON,
    NWP_WIND_RMSE_KMH_BY_HORIZON,
    CvFoldResult,
    _compute_ar1_lag1_correlation,
    build_pipeline,
    compute_regression_metrics,
    export_onnx_model,
    filter_eligible_training_data,
    run_leave_one_winter_out_cv,
    verify_onnx_parity,
)

DEFAULT_WHITE_ONNX_PATH = REFERENCE_DIR / "lgbm_mean_residual_load_6h6h_v2.onnx"
DEFAULT_WHITE_MODEL_CONFIG_PATH = REFERENCE_DIR / "model_config_white.json"
WHITE_TARGET_COLUMN = "mean_residual_load_6h6h_mw"

NWP_SOLAR_REL_RMSE_BY_HORIZON: dict[int, float] = {1: 0.12, 2: 0.16, 3: 0.20, 4: 0.24, 5: 0.28}
DEFAULT_UI_THRESHOLDS: dict[str, float] = {
    "red_moderate_threshold": 0.20,
    "red_high_threshold": 0.55,
    "white_decision_threshold": 0.50,
}


@dataclass(frozen=True)
class WhiteCvSummary:
    oof_predictions: np.ndarray
    overall_metrics: dict[str, float]
    slice_metrics: dict[str, dict[str, float]]
    fold_results: list[CvFoldResult]


@dataclass(frozen=True)
class BivariateUncertainty:
    sigma_model_mw: float
    sigma_meteo_mw_by_horizon: dict[str, float]
    sigma_mw_by_horizon: dict[str, float]
    ar1_rho: float
    rho_peak_mean: float
    innovation_rho_tilde: float
    active_regime_threshold_mw: float
    active_regime_mean_mw: float
    n_shared_winter_workdays: int


@dataclass(frozen=True)
class WhiteTrainingArtifacts:
    onnx_path: Path
    config_path: Path
    config: dict[str, Any]
    cv_summary: WhiteCvSummary
    uncertainty: BivariateUncertainty
    feature_ablation: list[dict[str, Any]]
    leaderboard: list[dict[str, Any]]


def filter_eligible_white_training_data(
    df: pd.DataFrame,
    max_season: str = DEFAULT_TRAIN_MAX_SEASON,
) -> pd.DataFrame:
    """Filter full-year dataset to non-Sunday days up to `max_season` inclusive."""
    mask = df["is_eligible_white_day"].astype(bool) & (df["winter_season"] <= max_season)
    return df.loc[mask].sort_values("date").reset_index(drop=True)


def _slice_stats(y_true: np.ndarray, y_pred: np.ndarray, include_r2: bool = False) -> dict[str, float]:
    out = {
        "n_samples": float(len(y_true)),
        "mae_mw": float(mean_absolute_error(y_true, y_pred)),
        "rmse_mw": float(root_mean_squared_error(y_true, y_pred)),
        "bias_mw": float(np.mean(y_pred - y_true)),
    }
    if include_r2:
        out["r2"] = float(r2_score(y_true, y_pred))
    return out


def compute_white_slice_metrics(
    df_elig: pd.DataFrame,
    oof_predictions: np.ndarray,
) -> dict[str, dict[str, float]]:
    """Compute overall, core-winter, shoulder-month, summer, and Saturday/holiday metrics."""
    y_t = df_elig[WHITE_TARGET_COLUMN].to_numpy(dtype=np.float64)
    y_p = np.asarray(oof_predictions, dtype=np.float64)
    months = df_elig["month"].to_numpy(dtype=int)
    dow = df_elig["dayofweek"].to_numpy(dtype=int)
    is_hol = df_elig["is_public_holiday"].to_numpy(dtype=bool)

    core_winter_mask = np.isin(months, [11, 12, 1, 2, 3])
    shoulder_mask = np.isin(months, [9, 10, 4, 5, 6])
    summer_mask = np.isin(months, [7, 8])
    sat_hol_mask = (dow == 5) | is_hol

    return {
        "overall": compute_regression_metrics(y_t, y_p),
        "core_winter": _slice_stats(y_t[core_winter_mask], y_p[core_winter_mask], include_r2=True),
        "shoulder_months": _slice_stats(y_t[shoulder_mask], y_p[shoulder_mask], include_r2=True),
        "summer": _slice_stats(y_t[summer_mask], y_p[summer_mask], include_r2=True),
        "saturdays_and_holidays": _slice_stats(y_t[sat_hol_mask], y_p[sat_hol_mask], include_r2=True),
    }


def run_leave_one_season_out_cv_white(
    df_elig: pd.DataFrame,
    feature_columns: Sequence[str] = V2_WHITE_FEATURE_COLUMNS,
    lgbm_params: dict[str, Any] | None = None,
    tail_weight: float = 1.0,
    use_sin_cos: bool = True,
) -> WhiteCvSummary:
    """Evaluate `LGBMRegressor` with Leave-One-Season-Out `GroupKFold` by Tempo season."""
    X = build_feature_matrix(df_elig, feature_columns=feature_columns)
    y = df_elig[WHITE_TARGET_COLUMN].to_numpy(dtype=np.float64)
    groups = df_elig["winter_season"].to_numpy()
    unique_seasons = sorted(df_elig["winter_season"].unique())

    gkf = GroupKFold(n_splits=len(unique_seasons))
    oof = np.zeros(len(df_elig), dtype=np.float64)
    fold_results: list[CvFoldResult] = []

    for tr_idx, va_idx in gkf.split(X, y, groups):
        tr_seasons = set(groups[tr_idx])
        va_seasons = set(groups[va_idx])
        assert tr_seasons.isdisjoint(va_seasons), f"Temporal leakage across folds: {tr_seasons & va_seasons}"
        assert len(va_seasons) == 1, f"Expected 1 held-out season per fold, got {va_seasons}"

        pipe = build_pipeline(lgbm_params, use_sin_cos=use_sin_cos)
        fit_kwargs: dict[str, Any] = {}
        if tail_weight != 1.0:
            p75 = float(np.quantile(y[tr_idx], 0.75))
            fit_kwargs["regressor__sample_weight"] = np.where(y[tr_idx] >= p75, float(tail_weight), 1.0)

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
    slice_metrics = compute_white_slice_metrics(df_elig, oof)
    return WhiteCvSummary(
        oof_predictions=oof,
        overall_metrics=slice_metrics["overall"],
        slice_metrics=slice_metrics,
        fold_results=fold_results,
    )


def select_best_white_model_config(
    df_elig: pd.DataFrame,
    feature_columns: Sequence[str] = V2_WHITE_FEATURE_COLUMNS,
    n_random_candidates: int = 24,
    seed: int = 42,
) -> tuple[dict[str, Any], float, list[dict[str, Any]]]:
    """Run deterministic regularized hyperparameter search via Leave-One-Season-Out CV."""
    candidates: list[tuple[dict[str, Any], float]] = [
        ({"objective": "regression", "max_depth": 4, "num_leaves": 12, "n_estimators": 300, "learning_rate": 0.04, "min_child_samples": 20, "reg_alpha": 1.0, "reg_lambda": 5.0, "colsample_bytree": 0.85}, 1.0),
        ({"objective": "regression", "max_depth": 4, "num_leaves": 8, "n_estimators": 400, "learning_rate": 0.04, "min_child_samples": 20, "reg_alpha": 1.0, "reg_lambda": 5.0, "colsample_bytree": 0.85}, 1.0),
        ({"objective": "regression", "max_depth": 5, "num_leaves": 15, "n_estimators": 350, "learning_rate": 0.03, "min_child_samples": 25, "reg_alpha": 1.0, "reg_lambda": 10.0, "colsample_bytree": 0.85}, 1.0),
        ({"objective": "regression", "max_depth": 4, "num_leaves": 12, "n_estimators": 350, "learning_rate": 0.04, "min_child_samples": 20, "reg_alpha": 1.0, "reg_lambda": 5.0, "colsample_bytree": 0.9}, 1.5),
    ]

    rng = np.random.default_rng(seed)
    seen_keys: set[tuple[Any, ...]] = {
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
        for ov, w in candidates
    }

    depth_choices = [3, 4, 5]
    leaves_choices = [6, 8, 12, 16, 20]
    lr_choices = [0.03, 0.04, 0.05]
    n_est_choices = [250, 350, 450]
    min_child_choices = [15, 25, 35]
    alpha_choices = [0.5, 1.0, 5.0]
    lambda_choices = [1.0, 5.0, 15.0]
    colsample_choices = [0.75, 0.85, 1.0]
    weight_choices = [1.0, 1.5]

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
        cv = run_leave_one_season_out_cv_white(
            df_elig,
            feature_columns=feature_columns,
            lgbm_params=params,
            tail_weight=weight,
        )
        m_ov = cv.slice_metrics["overall"]
        m_win = cv.slice_metrics["core_winter"]
        m_sh = cv.slice_metrics["shoulder_months"]
        score = 0.4 * m_ov["rmse_mw"] + 0.3 * m_win["rmse_mw"] + 0.3 * m_sh["rmse_mw"]
        entry = {
            "max_depth": params["max_depth"],
            "num_leaves": params["num_leaves"],
            "learning_rate": params["learning_rate"],
            "n_estimators": params["n_estimators"],
            "min_child_samples": params["min_child_samples"],
            "reg_alpha": params["reg_alpha"],
            "reg_lambda": params["reg_lambda"],
            "colsample_bytree": params["colsample_bytree"],
            "tail_weight": weight,
            "mae_mw": round(m_ov["mae_mw"], 1),
            "rmse_mw": round(m_ov["rmse_mw"], 1),
            "core_winter_rmse_mw": round(m_win["rmse_mw"], 1),
            "shoulder_rmse_mw": round(m_sh["rmse_mw"], 1),
            "selection_score": round(score, 1),
            "_params": params,
        }
        ranked.append((score, params, weight, entry))

    ranked.sort(key=lambda item: item[0])
    leaderboard = [item[3] for item in ranked]
    _, best_params, best_weight, _ = ranked[0]
    return best_params, best_weight, leaderboard


def run_white_feature_ablation_study(
    df_elig: pd.DataFrame,
    lgbm_params: dict[str, Any],
    tail_weight: float = 1.0,
) -> list[dict[str, Any]]:
    """Evaluate feature-group ablations around the 23-feature White V2 baseline."""
    solar_all_set = {"nat_solar_6h6h_mean", "installed_solar_capacity_mw", "nat_solar_mw_proxy"}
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
    structural_set = {"installed_wind_capacity_mw", "installed_solar_capacity_mw", "nat_solar_mw_proxy", "years_since_2017"}

    ablation_specs: list[tuple[str, list[str], bool]] = [
        ("Full-Year White V2 (23 features - active)", list(V2_WHITE_FEATURE_COLUMNS), True),
        ("- Solar MW proxy (nat_solar_mw_proxy)", [c for c in V2_WHITE_FEATURE_COLUMNS if c != "nat_solar_mw_proxy"], True),
        ("- All solar features (irradiance, capacity, proxy)", [c for c in V2_WHITE_FEATURE_COLUMNS if c not in solar_all_set], True),
        ("- Thermal inertia J-1..J-3 lags", [c for c in V2_WHITE_FEATURE_COLUMNS if c not in inertia_set], True),
        ("- 6h-6h wind (nat_wind_6h6h_mean)", [c for c in V2_WHITE_FEATURE_COLUMNS if c != "nat_wind_6h6h_mean"], True),
        ("- Public holiday indicator (is_public_holiday)", [c for c in V2_WHITE_FEATURE_COLUMNS if c != "is_public_holiday"], True),
        ("- Structural capacities & trend", [c for c in V2_WHITE_FEATURE_COLUMNS if c not in structural_set], True),
        ("- Cyclical day_of_year", [c for c in V2_WHITE_FEATURE_COLUMNS if c != SIN_COS_COLUMN], False),
    ]

    results: list[dict[str, Any]] = []
    base_rmse: float | None = None
    base_sh_rmse: float | None = None

    for name, cols, use_sc in ablation_specs:
        cv = run_leave_one_season_out_cv_white(
            df_elig,
            feature_columns=cols,
            lgbm_params=lgbm_params,
            tail_weight=tail_weight,
            use_sin_cos=use_sc,
        )
        m_ov = cv.slice_metrics["overall"]
        m_win = cv.slice_metrics["core_winter"]
        m_sh = cv.slice_metrics["shoulder_months"]
        m_sat = cv.slice_metrics["saturdays_and_holidays"]
        if base_rmse is None:
            base_rmse = m_ov["rmse_mw"]
            base_sh_rmse = m_sh["rmse_mw"]
        results.append(
            {
                "name": name,
                "n_features": len(cols),
                "mae_mw": round(m_ov["mae_mw"], 1),
                "rmse_mw": round(m_ov["rmse_mw"], 1),
                "core_winter_rmse_mw": round(m_win["rmse_mw"], 1),
                "shoulder_rmse_mw": round(m_sh["rmse_mw"], 1),
                "sat_hol_rmse_mw": round(m_sat["rmse_mw"], 1),
                "delta_rmse_mw": round(m_ov["rmse_mw"] - base_rmse, 1),
                "delta_shoulder_rmse_mw": round(m_sh["rmse_mw"] - float(base_sh_rmse), 1),
            }
        )

    return results


def calibrate_bivariate_uncertainty(
    df_white_elig: pd.DataFrame,
    oof_white_pred: np.ndarray,
    fitted_white_pipeline: Pipeline,
    df_full_all: pd.DataFrame,
    peak_config_path: Path | str = DEFAULT_MODEL_CONFIG_PATH,
    feature_columns: Sequence[str] = V2_WHITE_FEATURE_COLUMNS,
    n_mc_perturb: int = 20,
    seed: int = 42,
) -> BivariateUncertainty:
    """Calibrate sigma_mean(1..5), AR(1) rho_mean, and cross-target rho_peak_mean."""
    y_mean = df_white_elig[WHITE_TARGET_COLUMN].to_numpy(dtype=np.float64)
    mean_residuals = y_mean - np.asarray(oof_white_pred, dtype=np.float64)

    # Upper-active regime around White thresholds (Oct-Jun non-Sundays, >= median mean load)
    p50 = float(np.quantile(y_mean, 0.50))
    active_mask = df_white_elig["month"].isin([10, 11, 12, 1, 2, 3, 4, 5, 6]).to_numpy() & (y_mean >= p50)
    sigma_model_mw = float(np.std(mean_residuals[active_mask], ddof=1))
    active_mean_mw = float(np.mean(y_mean[active_mask]))
    rho_mean = _compute_ar1_lag1_correlation(df_white_elig, mean_residuals)

    # Cross-target residual correlation on shared eligible winter workdays
    peak_cfg = json.loads(Path(peak_config_path).read_text(encoding="utf-8"))
    max_season = str(df_white_elig["winter_season"].max())
    df_peak_elig = filter_eligible_training_data(df_full_all, max_season=max_season)
    peak_cv = run_leave_one_winter_out_cv(
        df_peak_elig,
        feature_columns=peak_cfg["feature_columns"],
        lgbm_params=peak_cfg["lgbm_params"],
        tail_weight=float(peak_cfg.get("tail_weight", 1.0)),
    )
    peak_resid = df_peak_elig["peak_residual_load_mw"].to_numpy(dtype=np.float64) - peak_cv.oof_predictions
    peak_series = pd.Series(peak_resid, index=df_peak_elig["date"].astype(str))
    mean_series = pd.Series(mean_residuals, index=df_white_elig["date"].astype(str))
    shared = pd.concat({"peak": peak_series, "mean": mean_series}, axis=1, join="inner").dropna()
    if len(shared) < 100:
        raise ValueError(f"Expected >= 100 shared winter workdays for bivariate calibration, got {len(shared)}")

    rho_peak_mean = float(np.corrcoef(shared["peak"].to_numpy(), shared["mean"].to_numpy())[0, 1])
    if not (-0.99 < rho_peak_mean < 0.99) or not math.isfinite(rho_peak_mean):
        raise ValueError(f"Invalid cross-target correlation rho_peak_mean={rho_peak_mean}")

    rho_peak = float(peak_cfg["ar1_rho"])
    innov_rho_tilde = (
        rho_peak_mean * (1.0 - rho_peak * rho_mean)
        / math.sqrt((1.0 - rho_peak * rho_peak) * (1.0 - rho_mean * rho_mean))
    )
    innov_rho_tilde = float(max(-0.999, min(0.999, innov_rho_tilde)))

    # NWP perturbation sensitivity for h = 1..5
    X_active = build_feature_matrix(df_white_elig.loc[active_mask], feature_columns=feature_columns)
    pred_base = fitted_white_pipeline.predict(X_active).astype(np.float64)
    n_rows = len(X_active)
    rng = np.random.default_rng(seed)

    sigma_meteo_by_h: dict[str, float] = {}
    sigma_total_by_h: dict[str, float] = {}
    prev_total = 0.0

    for h in range(1, 6):
        sig_t = NWP_TEMP_RMSE_C_BY_HORIZON[h]
        sig_w = NWP_WIND_RMSE_KMH_BY_HORIZON[h]
        sig_s_rel = NWP_SOLAR_REL_RMSE_BY_HORIZON[h]
        diffs: list[np.ndarray] = []

        for _ in range(n_mc_perturb):
            Xp = X_active.copy()
            dt = rng.normal(0.0, sig_t, size=n_rows)
            dw = rng.normal(0.0, sig_w, size=n_rows)
            ds_rel = rng.normal(0.0, sig_s_rel, size=n_rows)

            for col in ("nat_temp_6h6h_mean", "nat_temp_morning", "nat_temp_evening"):
                if col in Xp.columns:
                    Xp[col] = (Xp[col].to_numpy(dtype=np.float64) + dt).astype(np.float32)

            if "nat_wind_6h6h_mean" in Xp.columns:
                Xp["nat_wind_6h6h_mean"] = np.maximum(
                    0.0, Xp["nat_wind_6h6h_mean"].to_numpy(dtype=np.float64) + dw
                ).astype(np.float32)

            if "nat_solar_6h6h_mean" in Xp.columns:
                solar_p = np.maximum(
                    0.0, Xp["nat_solar_6h6h_mean"].to_numpy(dtype=np.float64) * (1.0 + ds_rel)
                )
                Xp["nat_solar_6h6h_mean"] = solar_p.astype(np.float32)
                if "nat_solar_mw_proxy" in Xp.columns and "installed_solar_capacity_mw" in Xp.columns:
                    cap = Xp["installed_solar_capacity_mw"].to_numpy(dtype=np.float64)
                    Xp["nat_solar_mw_proxy"] = (solar_p * cap / 1000.0).astype(np.float32)

            # Propagate temperature forecast uncertainty into J-1..J-3 lags when h >= 2
            lag_count = min(h - 1, 3)
            if lag_count > 0:
                for lag_i in range(1, lag_count + 1):
                    lag_dt = rng.normal(0.0, NWP_TEMP_RMSE_C_BY_HORIZON[h - lag_i], size=n_rows)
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

            pred_p = fitted_white_pipeline.predict(Xp).astype(np.float64)
            diffs.append(pred_p - pred_base)

        sig_meteo = float(np.std(np.concatenate(diffs), ddof=1))
        sig_total = float(math.hypot(sigma_model_mw, sig_meteo))
        if sig_total < prev_total:
            sig_total = prev_total
        prev_total = sig_total

        sigma_meteo_by_h[str(h)] = round(sig_meteo, 2)
        sigma_total_by_h[str(h)] = round(sig_total, 2)

    return BivariateUncertainty(
        sigma_model_mw=round(sigma_model_mw, 2),
        sigma_meteo_mw_by_horizon=sigma_meteo_by_h,
        sigma_mw_by_horizon=sigma_total_by_h,
        ar1_rho=round(rho_mean, 4),
        rho_peak_mean=round(rho_peak_mean, 4),
        innovation_rho_tilde=round(innov_rho_tilde, 4),
        active_regime_threshold_mw=round(p50, 2),
        active_regime_mean_mw=round(active_mean_mw, 2),
        n_shared_winter_workdays=int(len(shared)),
    )


def validate_white_model_config(cfg: dict[str, Any]) -> None:
    """Validate `model_config_white.json` schema, uncertainty bounds, and UI thresholds."""
    required = {
        "version",
        "model_filename",
        "target",
        "feature_columns",
        "sigma_mw_by_horizon",
        "ar1_rho",
        "rho_peak_mean",
        "installed_solar_capacity_by_season_mw",
        "ui_thresholds",
    }
    missing = required - set(cfg.keys())
    if missing:
        raise ValueError(f"model_config_white.json missing keys: {sorted(missing)}")
    if cfg["target"] != WHITE_TARGET_COLUMN:
        raise ValueError(f"Expected target {WHITE_TARGET_COLUMN!r}, got {cfg['target']!r}")

    sigmas = [float(cfg["sigma_mw_by_horizon"][str(h)]) for h in range(1, 6)]
    if any(not math.isfinite(s) or s <= 0.0 for s in sigmas):
        raise ValueError(f"Invalid sigma_mw_by_horizon: {sigmas}")
    if sigmas != sorted(sigmas):
        raise ValueError(f"sigma_mw_by_horizon must be monotonically non-decreasing: {sigmas}")

    rho = float(cfg["ar1_rho"])
    if not (0.0 <= rho < 1.0):
        raise ValueError(f"ar1_rho must be in [0, 1), got {rho}")

    rho_pm = float(cfg["rho_peak_mean"])
    if not (-1.0 < rho_pm < 1.0):
        raise ValueError(f"rho_peak_mean must be in (-1, 1), got {rho_pm}")

    ui = cfg["ui_thresholds"]
    r_mod = float(ui["red_moderate_threshold"])
    r_high = float(ui["red_high_threshold"])
    w_dec = float(ui["white_decision_threshold"])
    if not (0.0 < r_mod < r_high < 1.0):
        raise ValueError(f"Invalid red UI thresholds: moderate={r_mod}, high={r_high}")
    if not (0.0 < w_dec < 1.0):
        raise ValueError(f"Invalid white_decision_threshold: {w_dec}")


def save_ui_thresholds_to_white_config(
    red_moderate_threshold: float,
    red_high_threshold: float,
    white_decision_threshold: float,
    config_path: Path | str = DEFAULT_WHITE_MODEL_CONFIG_PATH,
) -> dict[str, Any]:
    """Persist user-selected Precision/Recall UI thresholds into `model_config_white.json`."""
    p = Path(config_path)
    cfg = json.loads(p.read_text(encoding="utf-8"))
    cfg["ui_thresholds"] = {
        "red_moderate_threshold": round(float(red_moderate_threshold), 4),
        "red_high_threshold": round(float(red_high_threshold), 4),
        "white_decision_threshold": round(float(white_decision_threshold), 4),
    }
    validate_white_model_config(cfg)
    p.write_text(json.dumps(cfg, ensure_ascii=False, indent=2), encoding="utf-8")
    return cfg


def train_and_export_white_v2(
    dataset_path: Path | str | None = None,
    onnx_path: Path | str = DEFAULT_WHITE_ONNX_PATH,
    config_path: Path | str = DEFAULT_WHITE_MODEL_CONFIG_PATH,
    peak_config_path: Path | str = DEFAULT_MODEL_CONFIG_PATH,
    max_train_season: str = DEFAULT_TRAIN_MAX_SEASON,
    feature_columns: Sequence[str] = V2_WHITE_FEATURE_COLUMNS,
) -> WhiteTrainingArtifacts:
    """Run full-year LOSO CV, bivariate calibration, and export White ONNX + config."""
    from predictempo.data.build_dataset import DEFAULT_FULL_YEAR_DATASET_PATH

    src = Path(dataset_path) if dataset_path is not None else DEFAULT_FULL_YEAR_DATASET_PATH
    df_all = pd.read_parquet(src).sort_values("date").reset_index(drop=True)
    df_elig_train = filter_eligible_white_training_data(df_all, max_season=max_train_season)
    df_all_elig = df_all[df_all["is_eligible_white_day"].astype(bool)].sort_values("date").reset_index(drop=True)
    X_all_elig = build_feature_matrix(df_all_elig, feature_columns=feature_columns)

    _, _, leaderboard_raw = select_best_white_model_config(
        df_elig_train, feature_columns=feature_columns
    )

    X_train = build_feature_matrix(df_elig_train, feature_columns=feature_columns)
    y_train = df_elig_train[WHITE_TARGET_COLUMN].to_numpy(dtype=np.float64)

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
            model_name="lgbm_mean_residual_load_6h6h_v2",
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
        raise RuntimeError("No candidate White model satisfied ONNX parity (atol <= 1.0 MW)")

    leaderboard = [{k: v for k, v in row.items() if k != "_params"} for row in leaderboard_raw]
    cv_summary = run_leave_one_season_out_cv_white(
        df_elig_train,
        feature_columns=feature_columns,
        lgbm_params=best_params,
        tail_weight=tail_weight,
    )
    feature_ablation = run_white_feature_ablation_study(
        df_elig_train,
        lgbm_params=best_params,
        tail_weight=tail_weight,
    )
    uncertainty = calibrate_bivariate_uncertainty(
        df_elig_train,
        cv_summary.oof_predictions,
        prod_pipeline,
        df_all,
        peak_config_path=peak_config_path,
        feature_columns=feature_columns,
    )

    wind_ref = load_wind_capacity_reference()
    config: dict[str, Any] = {
        "version": "2.0",
        "model_filename": Path(saved_onnx).name,
        "target": WHITE_TARGET_COLUMN,
        "target_unit": "MW",
        "output_name": parity["output_name"],
        "training_seasons": sorted(df_elig_train["winter_season"].unique().tolist()),
        "trend_base_year": TREND_BASE_YEAR,
        "openmeteo_model": "best_match",
        "feature_columns": list(feature_columns),
        "sin_cos": {"column": SIN_COS_COLUMN, "period": SIN_COS_PERIOD},
        "lgbm_params": best_params,
        "tail_weight": tail_weight,
        "sigma_model_mw": uncertainty.sigma_model_mw,
        "sigma_meteo_mw_by_horizon": uncertainty.sigma_meteo_mw_by_horizon,
        "sigma_mw_by_horizon": uncertainty.sigma_mw_by_horizon,
        "ar1_rho": uncertainty.ar1_rho,
        "rho_peak_mean": uncertainty.rho_peak_mean,
        "innovation_rho_tilde": uncertainty.innovation_rho_tilde,
        "n_shared_winter_workdays": uncertainty.n_shared_winter_workdays,
        "mc_trajectories": 1000,
        "ui_thresholds": dict(DEFAULT_UI_THRESHOLDS),
        "installed_wind_capacity_by_season_mw": wind_ref["season_capacity_mw"],
        "installed_solar_capacity_by_season_mw": wind_ref["season_solar_capacity_mw"],
        "cv_metrics": {
            slice_name: {k: round(v, 3) for k, v in metrics.items()}
            for slice_name, metrics in cv_summary.slice_metrics.items()
        }
        | {
            "per_season": [
                {
                    "season": r.season,
                    "n_samples": r.n_samples,
                    "mae_mw": round(r.mae_mw, 1),
                    "rmse_mw": round(r.rmse_mw, 1),
                    "bias_mw": round(r.bias_mw, 1),
                }
                for r in cv_summary.fold_results
            ]
        },
        "feature_ablation": feature_ablation,
        "tuning_leaderboard_top5": leaderboard[:5],
        "onnx_parity": parity,
    }
    validate_white_model_config(config)
    cfg_out = Path(config_path)
    cfg_out.parent.mkdir(parents=True, exist_ok=True)
    cfg_out.write_text(json.dumps(config, ensure_ascii=False, indent=2), encoding="utf-8")

    return WhiteTrainingArtifacts(
        onnx_path=saved_onnx,
        config_path=cfg_out,
        config=config,
        cv_summary=cv_summary,
        uncertainty=uncertainty,
        feature_ablation=feature_ablation,
        leaderboard=leaderboard,
    )


def main() -> None:
    art = train_and_export_white_v2()
    print(f"Exported White ONNX: {art.onnx_path} ({art.onnx_path.stat().st_size} bytes)")
    print(f"Exported White Config: {art.config_path}")
    print("\n=== White 6h-6h LOSO CV Slice Metrics ===")
    for name in ("overall", "core_winter", "shoulder_months", "summer", "saturdays_and_holidays"):
        m = art.cv_summary.slice_metrics[name]
        print(
            f"  {name:24s}: n={int(m['n_samples']):4d} MAE={m['mae_mw']:.1f} MW "
            f"RMSE={m['rmse_mw']:.1f} MW Bias={m['bias_mw']:+.1f} MW"
        )
    print("\n=== Feature Ablation ===")
    for row in art.feature_ablation:
        print(
            f"  {row['name']:52s} | RMSE={row['rmse_mw']:6.1f} (d={row['delta_rmse_mw']:+5.1f}) "
            f"| Shoulder={row['shoulder_rmse_mw']:6.1f} (d={row['delta_shoulder_rmse_mw']:+5.1f})"
        )
    u = art.uncertainty
    print(
        f"\nBivariate Uncertainty: sigma_model={u.sigma_model_mw} MW, "
        f"sigma(1..5)={[u.sigma_mw_by_horizon[str(h)] for h in range(1, 6)]}, "
        f"rho_mean={u.ar1_rho}, rho_peak_mean={u.rho_peak_mean}, "
        f"innov_rho_tilde={u.innovation_rho_tilde}"
    )
    print(f"ONNX Parity: max_abs_err={art.config['onnx_parity']['max_abs_err_mw']:.4f} MW")


if __name__ == "__main__":
    main()
