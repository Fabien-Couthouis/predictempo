"""Head-to-head probabilistic backtest (V2 ONNX + AR(1) MC vs V1 ONNX) across OOT and LOWO slices."""

from __future__ import annotations

import argparse
from datetime import date, timedelta
import json
from pathlib import Path
import subprocess
import tempfile
from typing import Any, Sequence

import numpy as np
import onnxruntime as ort
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    fbeta_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import GroupKFold

from predictempo.data.build_dataset import DEFAULT_DATASET_PATH, DEFAULT_FULL_YEAR_DATASET_PATH
from predictempo.data.openmeteo import load_openmeteo_daily
from predictempo.data.paths import PROJECT_ROOT, RAW_DIR
from predictempo.data.thresholds import RteThresholds, load_thresholds
from predictempo.decision_engine import (
    generate_counterfactual_labels,
    generate_coupled_counterfactual_labels,
    simulate_red_day_probabilities,
    simulate_tempo_color_probabilities,
)
from predictempo.features import V2_FEATURE_COLUMNS, build_feature_matrix
from predictempo.modeling import (
    DEFAULT_MODEL_CONFIG_PATH,
    DEFAULT_ONNX_PATH,
    TARGET_COLUMN,
    build_pipeline,
    calibrate_horizon_uncertainty,
    export_onnx_model,
    filter_eligible_training_data,
    predict_onnx,
    run_leave_one_winter_out_cv,
)
from predictempo.modeling_white import (
    DEFAULT_WHITE_MODEL_CONFIG_PATH,
    DEFAULT_WHITE_ONNX_PATH,
    WHITE_TARGET_COLUMN,
    filter_eligible_white_training_data,
)

DEFAULT_V1_ONNX_PATH = (
    PROJECT_ROOT
    / "predictempo-app"
    / "assets"
    / "neural_networks"
    / "lgbm_model_red_days_2026_01_14.onnx"
)
DEFAULT_TEMPO_2026_2027_PATH = RAW_DIR / "tempo" / "tempo_2026-2027.json"
TEMPO_COLORS: tuple[str, ...] = ("BLUE", "WHITE", "RED")
THRESHOLD_SWEEP_GRID: tuple[float, ...] = tuple(round(0.05 * k, 2) for k in range(1, 18))


def _compute_causal_red_days_last_week(df_sorted: pd.DataFrame, label_col: str) -> np.ndarray:
    """Compute V1 `red_days_last_week` (prior civil week Mon..Fri) from `label_col`."""
    red_dates = {
        date.fromisoformat(str(d))
        for d, flag in zip(df_sorted["date"], df_sorted[label_col])
        if bool(flag)
    }
    out = np.zeros(len(df_sorted), dtype=np.float32)
    for idx, d_str in enumerate(df_sorted["date"]):
        d = date.fromisoformat(str(d_str))
        last_monday = d - timedelta(days=d.weekday() + 7)
        if any((last_monday + timedelta(days=offset)) in red_dates for offset in range(5)):
            out[idx] = 1.0
    return out


def _resolve_v1_onnx_path(v1_onnx_path: Path | str = DEFAULT_V1_ONNX_PATH) -> Path:
    """Return V1 ONNX path, extracting from git HEAD into gitignored `data/raw/v1_model/` if removed from app."""
    p = Path(v1_onnx_path)
    if p.exists():
        return p
    cached = RAW_DIR / "v1_model" / "lgbm_model_red_days_2026_01_14.onnx"
    if cached.exists() and cached.stat().st_size > 0:
        return cached
    cached.parent.mkdir(parents=True, exist_ok=True)
    blob = subprocess.check_output(
        ["git", "show", "HEAD:predictempo-app/assets/neural_networks/lgbm_model_red_days_2026_01_14.onnx"],
        cwd=str(PROJECT_ROOT),
    )
    cached.write_bytes(blob)
    return cached


def score_v1_onnx(
    df_slice: pd.DataFrame,
    label_col: str,
    v1_onnx_path: Path | str = DEFAULT_V1_ONNX_PATH,
    shift_weather_by_1_day: bool = False,
    meteo_daily: pd.DataFrame | None = None,
) -> pd.Series:
    """Score V1 ONNX classifier (`date-aligned` or `as-served 1-day-shifted`) on `df_slice`."""
    ordered = df_slice.sort_values("date").reset_index(drop=True)
    resolved_v1 = _resolve_v1_onnx_path(v1_onnx_path)
    sess = ort.InferenceSession(str(resolved_v1), providers=["CPUExecutionProvider"])
    input_names = [inp.name for inp in sess.get_inputs()]
    prob_output_name = sess.get_outputs()[1].name

    weather_df = ordered
    if shift_weather_by_1_day:
        full_meteo = meteo_daily if meteo_daily is not None else load_openmeteo_daily()
        shifted_dates = [
            (date.fromisoformat(str(d)) - timedelta(days=1)).isoformat()
            for d in ordered["date"]
        ]
        lookup = pd.DataFrame({"_weather_date": shifted_dates, "_target_date": ordered["date"].tolist()})
        weather_df = lookup.merge(
            full_meteo, left_on="_weather_date", right_on="date", how="left"
        )
        if weather_df[[c for c in input_names if c.startswith(("TN_", "TX_"))]].isna().any().any():
            raise ValueError("Missing d-1 Open-Meteo weather for 1-day-shifted V1 scoring")

    dates = [date.fromisoformat(str(d)) for d in ordered["date"]]
    ort_inputs: dict[str, np.ndarray] = {}
    for name in input_names:
        if name.startswith(("TN_", "TX_")):
            ort_inputs[name] = weather_df[name].to_numpy(dtype=np.float32).reshape(-1, 1)
        elif name == "is_week_day":
            ort_inputs[name] = np.array([1.0 if d.weekday() < 5 else 0.0 for d in dates], dtype=np.float32).reshape(-1, 1)
        elif name == "red_days_last_week":
            ort_inputs[name] = _compute_causal_red_days_last_week(ordered, label_col).reshape(-1, 1)
        elif name == "month":
            ort_inputs[name] = np.array([float(d.month) for d in dates], dtype=np.float32).reshape(-1, 1)
        else:
            raise KeyError(f"Unexpected V1 ONNX input: {name}")

    probs = sess.run([prob_output_name], ort_inputs)[0]
    return pd.Series(np.asarray(probs[:, 1], dtype=np.float64), index=ordered["date"].astype(str))


def run_mc_backtest_over_seasons(
    df_slice: pd.DataFrame,
    predicted_mw_by_date: pd.Series,
    label_col: str,
    thresholds: RteThresholds,
    sigma_by_horizon: Sequence[float],
    rho: float,
    n_trajectories: int = 1000,
    base_seed: int = 42,
) -> pd.DataFrame:
    """Run causal day-by-day 5-horizon AR(1) Monte Carlo backtest across `df_slice`."""
    records: list[dict[str, Any]] = []
    ordered_all = df_slice.sort_values("date").reset_index(drop=True)

    for season, g in ordered_all.groupby("winter_season", sort=True):
        g = g.sort_values("date").reset_index(drop=True)
        date_to_idx = {str(d): i for i, d in enumerate(g["date"])}
        dates_list = [date.fromisoformat(str(d)) for d in g["date"]]
        labels = [bool(x) for x in g[label_col]]

        # Start at Oct 31 (stock=0, streak=0) so Nov 1..Nov 5 are scored at h=1..5, then advance J
        stock = 0
        streak = 0
        first_ref = dates_list[0] - timedelta(days=1)
        ref_candidates: list[tuple[date, int, int]] = [(first_ref, 0, 0)]

        for idx, d in enumerate(dates_list):
            if labels[idx]:
                stock += 1
                streak += 1
            else:
                streak = 0
            ref_candidates.append((d, stock, streak))

        for ref_date, ref_stock, ref_streak in ref_candidates:
            horizons: list[int] = []
            target_dates: list[str] = []
            peaks: list[float] = []
            y_trues: list[int] = []

            for h in range(1, 6):
                tgt_iso = (ref_date + timedelta(days=h)).isoformat()
                if tgt_iso not in date_to_idx:
                    break
                row_i = date_to_idx[tgt_iso]
                if bool(g.loc[row_i, "is_eligible_red_day"]):
                    mw = float(predicted_mw_by_date.loc[tgt_iso])
                else:
                    mw = 0.0
                horizons.append(h)
                target_dates.append(tgt_iso)
                peaks.append(mw)
                y_trues.append(int(labels[row_i]))

            if not horizons:
                continue

            mc = simulate_red_day_probabilities(
                reference_date=ref_date,
                predicted_peaks_mw=peaks,
                season_stock=ref_stock,
                consecutive_red_days=ref_streak,
                thresholds=thresholds,
                sigma_by_horizon=sigma_by_horizon[: len(horizons)],
                rho=rho,
                n_trajectories=n_trajectories,
                seed=base_seed + ref_date.toordinal(),
                known_tomorrow_color=None,
            )
            for h, tgt_iso, y_t, p_v2, mw in zip(
                horizons, target_dates, y_trues, mc.probabilities, peaks
            ):
                records.append(
                    {
                        "winter_season": season,
                        "reference_date": ref_date.isoformat(),
                        "target_date": tgt_iso,
                        "horizon": h,
                        "y_true": y_t,
                        "prob_v2": float(p_v2),
                        "pred_mw": float(mw),
                    }
                )

    return pd.DataFrame(records)


def compute_probabilistic_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float = 0.50,
    n_bins: int = 10,
) -> dict[str, Any]:
    """Compute PR-AUC, Brier Score, F1, F2, Precision, Recall, confusion matrix, and calibration bins."""
    yt = np.asarray(y_true, dtype=int)
    yp = np.asarray(y_prob, dtype=np.float64)
    y_pred = (yp >= threshold).astype(int)

    cm = confusion_matrix(yt, y_pred, labels=[0, 1])
    pr_auc = float(average_precision_score(yt, yp)) if yt.sum() > 0 else 0.0
    brier = float(brier_score_loss(yt, yp))

    edges = np.linspace(0.0, 1.0, n_bins + 1)
    bins: list[dict[str, float]] = []
    ece = 0.0
    n_total = float(len(yt))
    for i in range(n_bins):
        lo, hi = edges[i], edges[i + 1]
        if i == n_bins - 1:
            mask = (yp >= lo) & (yp <= hi)
        else:
            mask = (yp >= lo) & (yp < hi)
        cnt = int(np.sum(mask))
        if cnt > 0:
            mp = float(np.mean(yp[mask]))
            ep = float(np.mean(yt[mask]))
            ece += (cnt / n_total) * abs(mp - ep)
            bins.append(
                {
                    "bin_low": round(float(lo), 2),
                    "bin_high": round(float(hi), 2),
                    "count": cnt,
                    "mean_pred_prob": round(mp, 4),
                    "empirical_pos_rate": round(ep, 4),
                }
            )

    return {
        "n_samples": int(len(yt)),
        "n_positives": int(np.sum(yt)),
        "threshold": float(threshold),
        "pr_auc": round(pr_auc, 4),
        "brier_score": round(brier, 4),
        "ece": round(float(ece), 4),
        "f1": round(float(f1_score(yt, y_pred, zero_division=0)), 4),
        "f2": round(float(fbeta_score(yt, y_pred, beta=2, zero_division=0)), 4),
        "precision": round(float(precision_score(yt, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(yt, y_pred, zero_division=0)), 4),
        "confusion_matrix": cm.tolist(),
        "calibration_bins": bins,
    }


def _summarize_comparison_frame(
    bt_df: pd.DataFrame,
    v2_threshold: float,
    v1_threshold: float = 0.20,
    include_v1: bool = True,
) -> dict[str, Any]:
    """Summarize overall and per-horizon metrics for V2 and (optionally) V1 variants."""
    summary: dict[str, Any] = {
        "v2": {
            "overall": compute_probabilistic_metrics(bt_df["y_true"], bt_df["prob_v2"], threshold=v2_threshold),
            "by_horizon": {
                str(h): compute_probabilistic_metrics(
                    g["y_true"], g["prob_v2"], threshold=v2_threshold
                )
                for h, g in bt_df.groupby("horizon")
            },
        }
    }
    if include_v1 and "prob_v1_aligned" in bt_df.columns:
        summary["v1_date_aligned"] = {
            "overall": compute_probabilistic_metrics(bt_df["y_true"], bt_df["prob_v1_aligned"], threshold=v1_threshold),
            "by_horizon": {
                str(h): compute_probabilistic_metrics(
                    g["y_true"], g["prob_v1_aligned"], threshold=v1_threshold
                )
                for h, g in bt_df.groupby("horizon")
            },
        }
        summary["v1_as_served_shifted"] = {
            "overall": compute_probabilistic_metrics(bt_df["y_true"], bt_df["prob_v1_shifted"], threshold=v1_threshold),
            "by_horizon": {
                str(h): compute_probabilistic_metrics(
                    g["y_true"], g["prob_v1_shifted"], threshold=v1_threshold
                )
                for h, g in bt_df.groupby("horizon")
            },
        }
    return summary


def calibrate_decision_threshold_f2(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    """Select F2-maximizing probability threshold on LOWO OOF predictions."""
    yt = np.asarray(y_true, dtype=int)
    yp = np.asarray(y_prob, dtype=np.float64)
    best_th = 0.50
    best_f2 = -1.0
    for th in np.round(np.arange(0.20, 0.66, 0.05), 2):
        score = float(fbeta_score(yt, (yp >= th).astype(int), beta=2, zero_division=0))
        if score > best_f2:
            best_f2 = score
            best_th = float(th)
    return best_th


def _predict_elig_mw_with_onnx(
    df_slice: pd.DataFrame,
    onnx_path: Path | str,
    feature_columns: Sequence[str],
) -> pd.Series:
    """Predict MW via ONNX for eligible rows in `df_slice`, indexed by ISO date."""
    elig = df_slice[df_slice["is_eligible_red_day"].astype(bool)].sort_values("date").reset_index(drop=True)
    X_elig = build_feature_matrix(elig, feature_columns=feature_columns)
    preds = predict_onnx(onnx_path, X_elig)
    return pd.Series(preds.astype(np.float64), index=elig["date"].astype(str))


def run_full_backtest_suite(
    dataset_path: Path | str = DEFAULT_DATASET_PATH,
    model_config_path: Path | str = DEFAULT_MODEL_CONFIG_PATH,
    onnx_path: Path | str = DEFAULT_ONNX_PATH,
    v1_onnx_path: Path | str = DEFAULT_V1_ONNX_PATH,
    n_trajectories: int = 1000,
    update_decision_threshold: bool = True,
) -> dict[str, Any]:
    """Run all 3 required backtest slices: (a) OOT 2026-2027, (b) 2024-2026 cutoff-matched, (c) 2017-2026 LOWO."""
    cfg = json.loads(Path(model_config_path).read_text(encoding="utf-8"))
    th = load_thresholds()
    df_all = pd.read_parquet(dataset_path).sort_values("date").reset_index(drop=True)
    feature_cols: list[str] = list(cfg["feature_columns"])
    lgbm_params: dict[str, Any] = dict(cfg["lgbm_params"])
    tail_weight = float(cfg.get("tail_weight", 1.0))
    sigmas = [float(cfg["sigma_mw_by_horizon"][str(h)]) for h in range(1, 6)]
    rho = float(cfg["ar1_rho"])

    meteo_daily = load_openmeteo_daily()

    # Counterfactual 2026-rule labels for 2017-2018 .. 2025-2026
    df_hist = df_all[df_all["winter_season"] <= "2025-2026"].copy()
    df_hist_cf = generate_counterfactual_labels(df_hist, thresholds=th)

    # --- Slice (c): Full 2017-2026 LOWO OOF counterfactual backtest ---
    df_elig_hist = filter_eligible_training_data(df_hist_cf, max_season="2025-2026")
    X_elig_hist = build_feature_matrix(df_elig_hist, feature_columns=feature_cols)
    y_elig_hist = df_elig_hist[TARGET_COLUMN].to_numpy(dtype=np.float64)
    groups = df_elig_hist["winter_season"].to_numpy()
    gkf = GroupKFold(n_splits=df_elig_hist["winter_season"].nunique())

    oof_onnx_mw = pd.Series(dtype=np.float64)
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp_path = Path(tmpdir)
        for fold_idx, (tr_idx, va_idx) in enumerate(gkf.split(X_elig_hist, y_elig_hist, groups)):
            pipe = build_pipeline(lgbm_params)
            fit_kw: dict[str, Any] = {}
            if tail_weight != 1.0:
                p75 = float(np.quantile(y_elig_hist[tr_idx], 0.75))
                fit_kw["regressor__sample_weight"] = np.where(y_elig_hist[tr_idx] >= p75, tail_weight, 1.0)
            pipe.fit(X_elig_hist.iloc[tr_idx], y_elig_hist[tr_idx], **fit_kw)
            fold_onnx = export_onnx_model(pipe, feature_columns=feature_cols, onnx_path=tmp_path / f"fold_{fold_idx}.onnx")
            preds_va = predict_onnx(fold_onnx, X_elig_hist.iloc[va_idx])
            fold_dates = df_elig_hist.iloc[va_idx]["date"].astype(str).tolist()
            oof_onnx_mw = pd.concat([oof_onnx_mw, pd.Series(preds_va.astype(np.float64), index=fold_dates)])

    bt_c = run_mc_backtest_over_seasons(
        df_slice=df_hist_cf,
        predicted_mw_by_date=oof_onnx_mw,
        label_col="is_red_day_2026",
        thresholds=th,
        sigma_by_horizon=sigmas,
        rho=rho,
        n_trajectories=n_trajectories,
        base_seed=42,
    )

    calibrated_threshold = calibrate_decision_threshold_f2(bt_c["y_true"].to_numpy(), bt_c["prob_v2"].to_numpy())
    if update_decision_threshold:
        cfg["decision_threshold"] = calibrated_threshold
        Path(model_config_path).write_text(json.dumps(cfg, ensure_ascii=False, indent=2), encoding="utf-8")

    # --- Slice (b): Cutoff-matched out-of-sample 2024-2025 + 2025-2026 (trained <= 2023-2024) ---
    df_elig_b_train = filter_eligible_training_data(df_hist_cf, max_season="2023-2024")
    cv_b = run_leave_one_winter_out_cv(
        df_elig_b_train,
        feature_columns=feature_cols,
        lgbm_params=lgbm_params,
        tail_weight=tail_weight,
    )
    X_b_tr = build_feature_matrix(df_elig_b_train, feature_columns=feature_cols)
    y_b_tr = df_elig_b_train[TARGET_COLUMN].to_numpy(dtype=np.float64)
    pipe_b = build_pipeline(lgbm_params)
    fit_kw_b: dict[str, Any] = {}
    if tail_weight != 1.0:
        p75_b = float(np.quantile(y_b_tr, 0.75))
        fit_kw_b["regressor__sample_weight"] = np.where(y_b_tr >= p75_b, tail_weight, 1.0)
    pipe_b.fit(X_b_tr, y_b_tr, **fit_kw_b)
    unc_b = calibrate_horizon_uncertainty(
        df_elig_b_train,
        cv_b.oof_predictions,
        pipe_b,
        feature_columns=feature_cols,
    )
    sigmas_b = [float(unc_b.sigma_mw_by_horizon[str(h)]) for h in range(1, 6)]

    df_slice_b = df_hist_cf[df_hist_cf["winter_season"].isin(["2024-2025", "2025-2026"])].copy()
    with tempfile.TemporaryDirectory() as tmpdir:
        onnx_b = export_onnx_model(pipe_b, feature_columns=feature_cols, onnx_path=Path(tmpdir) / "v2_cutoff_2024.onnx")
        mw_b = _predict_elig_mw_with_onnx(df_slice_b, onnx_b, feature_cols)

    bt_b = run_mc_backtest_over_seasons(
        df_slice=df_slice_b,
        predicted_mw_by_date=mw_b,
        label_col="is_red_day_2026",
        thresholds=th,
        sigma_by_horizon=sigmas_b,
        rho=unc_b.ar1_rho,
        n_trajectories=n_trajectories,
        base_seed=1042,
    )
    v1_b_aligned = score_v1_onnx(df_slice_b, "is_red_day_2026", v1_onnx_path=v1_onnx_path, shift_weather_by_1_day=False, meteo_daily=meteo_daily)
    v1_b_shifted = score_v1_onnx(df_slice_b, "is_red_day_2026", v1_onnx_path=v1_onnx_path, shift_weather_by_1_day=True, meteo_daily=meteo_daily)
    bt_b["prob_v1_aligned"] = bt_b["target_date"].map(v1_b_aligned).astype(np.float64)
    bt_b["prob_v1_shifted"] = bt_b["target_date"].map(v1_b_shifted).astype(np.float64)

    # --- Slice (a): Real out-of-time Nov-Dec 2026 (2026-2027) ---
    df_slice_a = df_all[df_all["winter_season"] == "2026-2027"].copy()
    mw_a = _predict_elig_mw_with_onnx(df_slice_a, onnx_path, feature_cols)
    bt_a = run_mc_backtest_over_seasons(
        df_slice=df_slice_a,
        predicted_mw_by_date=mw_a,
        label_col="is_actual_red_day",
        thresholds=th,
        sigma_by_horizon=sigmas,
        rho=rho,
        n_trajectories=n_trajectories,
        base_seed=2042,
    )
    v1_a_aligned = score_v1_onnx(df_slice_a, "is_actual_red_day", v1_onnx_path=v1_onnx_path, shift_weather_by_1_day=False, meteo_daily=meteo_daily)
    v1_a_shifted = score_v1_onnx(df_slice_a, "is_actual_red_day", v1_onnx_path=v1_onnx_path, shift_weather_by_1_day=True, meteo_daily=meteo_daily)
    bt_a["prob_v1_aligned"] = bt_a["target_date"].map(v1_a_aligned).astype(np.float64)
    bt_a["prob_v1_shifted"] = bt_a["target_date"].map(v1_a_shifted).astype(np.float64)

    # Verify Dec 30 forced clearing (official red #6) & Dec 31 exclusion
    dec30_check = simulate_red_day_probabilities(
        reference_date=date(2026, 12, 29),
        predicted_peaks_mw=[55000.0] * 5,
        season_stock=5,
        consecutive_red_days=0,
        thresholds=th,
        sigma_by_horizon=sigmas,
        rho=rho,
        n_trajectories=n_trajectories,
        seed=42,
    )

    return {
        "calibrated_decision_threshold": calibrated_threshold,
        "slice_a_oot_2026_2027": {
            "date_range": [str(df_slice_a["date"].min()), str(df_slice_a["date"].max())],
            "metrics": _summarize_comparison_frame(bt_a, v2_threshold=calibrated_threshold, include_v1=True),
            "dec30_forced_and_dec31_excluded_check": {
                "dates": dec30_check.dates[:2],
                "probabilities": dec30_check.probabilities[:2],
            },
            "predictions_df": bt_a,
        },
        "slice_b_cutoff_2024_2026": {
            "cutoff_train_max_season": "2023-2024",
            "cutoff_sigma_by_horizon": sigmas_b,
            "cutoff_ar1_rho": unc_b.ar1_rho,
            "metrics": _summarize_comparison_frame(bt_b, v2_threshold=calibrated_threshold, include_v1=True),
            "predictions_df": bt_b,
        },
        "slice_c_lowo_2017_2026": {
            "metrics": _summarize_comparison_frame(bt_c, v2_threshold=calibrated_threshold, include_v1=False),
            "predictions_df": bt_c,
        },
    }


def run_coupled_mc_backtest_over_seasons(
    df_slice: pd.DataFrame,
    predicted_peak_mw_by_date: pd.Series,
    predicted_mean_mw_by_date: pd.Series,
    color_col: str,
    thresholds: RteThresholds,
    sigma_peak_by_horizon: Sequence[float],
    sigma_mean_by_horizon: Sequence[float],
    rho_peak: float,
    rho_mean: float,
    rho_peak_mean: float,
    n_trajectories: int = 1000,
    base_seed: int = 42,
) -> pd.DataFrame:
    """Run causal day-by-day 5-horizon bivariate 3-color AR(1) Monte Carlo backtest."""
    records: list[dict[str, Any]] = []
    ordered_all = df_slice.sort_values("date").reset_index(drop=True)

    for season, g in ordered_all.groupby("winter_season", sort=True):
        g = g.sort_values("date").reset_index(drop=True)
        date_to_idx = {str(d): i for i, d in enumerate(g["date"])}
        dates_list = [date.fromisoformat(str(d)) for d in g["date"]]
        colors = [str(c).upper() for c in g[color_col]]

        red_stock = 0
        white_stock = 0
        streak = 0
        first_ref = dates_list[0] - timedelta(days=1)
        ref_candidates: list[tuple[date, int, int, int]] = [(first_ref, 0, 0, 0)]

        for idx, d in enumerate(dates_list):
            c = colors[idx]
            if c == "RED":
                red_stock += 1
                streak += 1
            elif c == "WHITE":
                white_stock += 1
                streak = 0
            else:
                streak = 0
            ref_candidates.append((d, red_stock, white_stock, streak))

        for ref_date, r_stock, w_stock, r_streak in ref_candidates:
            horizons: list[int] = []
            target_dates: list[str] = []
            peaks: list[float] = []
            means: list[float] = []
            y_true_colors: list[str] = []

            for h in range(1, 6):
                tgt_iso = (ref_date + timedelta(days=h)).isoformat()
                if tgt_iso not in date_to_idx:
                    break
                row_i = date_to_idx[tgt_iso]
                peak_mw = (
                    float(predicted_peak_mw_by_date.loc[tgt_iso])
                    if bool(g.loc[row_i, "is_eligible_red_day"])
                    else 0.0
                )
                mean_mw = (
                    float(predicted_mean_mw_by_date.loc[tgt_iso])
                    if bool(g.loc[row_i, "is_eligible_white_day"])
                    else 0.0
                )
                horizons.append(h)
                target_dates.append(tgt_iso)
                peaks.append(peak_mw)
                means.append(mean_mw)
                y_true_colors.append(colors[row_i])

            if not horizons:
                continue

            mc = simulate_tempo_color_probabilities(
                reference_date=ref_date,
                predicted_peaks_mw=peaks,
                predicted_means_6h6h_mw=means,
                season_red_stock=r_stock,
                season_white_stock=w_stock,
                consecutive_red_days=r_streak,
                thresholds=thresholds,
                sigma_peak_by_horizon=sigma_peak_by_horizon[: len(horizons)],
                sigma_mean_by_horizon=sigma_mean_by_horizon[: len(horizons)],
                rho_peak=rho_peak,
                rho_mean=rho_mean,
                rho_peak_mean=rho_peak_mean,
                n_trajectories=n_trajectories,
                seed=base_seed + ref_date.toordinal(),
                known_tomorrow_color=None,
            )
            for h, tgt_iso, y_c, pb, pw, pr, pk, mn in zip(
                horizons,
                target_dates,
                y_true_colors,
                mc.probabilities_blue,
                mc.probabilities_white,
                mc.probabilities_red,
                peaks,
                means,
            ):
                records.append(
                    {
                        "winter_season": season,
                        "reference_date": ref_date.isoformat(),
                        "target_date": tgt_iso,
                        "horizon": h,
                        "y_true_color": y_c,
                        "prob_blue": float(pb),
                        "prob_white": float(pw),
                        "prob_red": float(pr),
                        "pred_peak_mw": float(pk),
                        "pred_mean_mw": float(mn),
                    }
                )

    return pd.DataFrame(records)


def _compute_3color_block(
    df_block: pd.DataFrame,
    red_threshold: float,
    white_threshold: float,
) -> dict[str, Any]:
    yt_colors = df_block["y_true_color"].to_numpy()
    pb = df_block["prob_blue"].to_numpy(dtype=np.float64)
    pw = df_block["prob_white"].to_numpy(dtype=np.float64)
    pr = df_block["prob_red"].to_numpy(dtype=np.float64)

    ib = (yt_colors == "BLUE").astype(np.float64)
    iw = (yt_colors == "WHITE").astype(np.float64)
    ir = (yt_colors == "RED").astype(np.float64)

    multiclass_brier = float(np.mean((ib - pb) ** 2 + (iw - pw) ** 2 + (ir - pr) ** 2))

    per_color: dict[str, dict[str, float | int]] = {}
    for color, y_bin, prob in (("BLUE", ib, pb), ("WHITE", iw, pw), ("RED", ir, pr)):
        n_pos = int(np.sum(y_bin))
        pr_auc = float(average_precision_score(y_bin, prob)) if 0 < n_pos < len(y_bin) else 0.0
        brier = float(brier_score_loss(y_bin, prob))
        per_color[color] = {
            "n_positives": n_pos,
            "pr_auc": round(pr_auc, 4),
            "brier": round(brier, 4),
        }

    pred_hier = np.where(
        pr >= red_threshold,
        "RED",
        np.where(pw >= white_threshold, "WHITE", "BLUE"),
    )
    cm_hier = confusion_matrix(yt_colors, pred_hier, labels=list(TEMPO_COLORS)).tolist()

    probs_mat = np.column_stack([pb, pw, pr])
    pred_argmax = np.asarray(TEMPO_COLORS)[np.argmax(probs_mat, axis=1)]
    cm_argmax = confusion_matrix(yt_colors, pred_argmax, labels=list(TEMPO_COLORS)).tolist()

    return {
        "n_samples": int(len(df_block)),
        "multiclass_brier": round(multiclass_brier, 4),
        "per_color": per_color,
        "confusion_matrix_labels": list(TEMPO_COLORS),
        "confusion_matrix_hierarchical": cm_hier,
        "confusion_matrix_argmax": cm_argmax,
    }


def compute_multiclass_tempo_metrics(
    bt_df: pd.DataFrame,
    red_threshold: float = 0.50,
    white_threshold: float = 0.50,
) -> dict[str, Any]:
    """Compute multi-class Brier, per-color PR-AUC, and 3x3 confusion matrices overall and by horizon."""
    return {
        "overall": _compute_3color_block(bt_df, red_threshold, white_threshold),
        "by_horizon": {
            str(h): _compute_3color_block(g, red_threshold, white_threshold)
            for h, g in bt_df.groupby("horizon")
        },
    }


def _compute_sweep_slice(
    df_slice: pd.DataFrame,
    target_color: str,
    prob_col: str,
    thresholds: Sequence[float],
) -> list[dict[str, float]]:
    yt = (df_slice["y_true_color"].to_numpy() == target_color).astype(int)
    yp = df_slice[prob_col].to_numpy(dtype=np.float64)
    n_seasons = max(1, int(df_slice["winter_season"].nunique()))
    n_horizons = max(1, int(df_slice["horizon"].nunique()))

    rows: list[dict[str, float]] = []
    for th in thresholds:
        y_pred = (yp >= th).astype(int)
        days_per_season = float(np.sum(y_pred)) / float(n_seasons * n_horizons)
        rows.append(
            {
                "threshold": float(th),
                "precision": round(float(precision_score(yt, y_pred, zero_division=0)), 4),
                "recall": round(float(recall_score(yt, y_pred, zero_division=0)), 4),
                "f1": round(float(f1_score(yt, y_pred, zero_division=0)), 4),
                "f2": round(float(fbeta_score(yt, y_pred, beta=2, zero_division=0)), 4),
                "alert_rate_days_per_season": round(days_per_season, 1),
                "alert_rate_pct": round(100.0 * float(np.mean(y_pred)), 2),
            }
        )
    return rows


def compute_threshold_sweep(
    bt_df: pd.DataFrame,
    target_color: str,
    prob_col: str,
    thresholds: Sequence[float] = THRESHOLD_SWEEP_GRID,
) -> dict[str, list[dict[str, float]]]:
    """Compute Precision / Recall / Alert-Rate sweep over `0.05..0.85` for overall, J+1..J+2, and J+3..J+5."""
    return {
        "overall": _compute_sweep_slice(bt_df, target_color, prob_col, thresholds),
        "j1_j2": _compute_sweep_slice(bt_df[bt_df["horizon"].isin([1, 2])], target_color, prob_col, thresholds),
        "j3_j5": _compute_sweep_slice(bt_df[bt_df["horizon"].isin([3, 4, 5])], target_color, prob_col, thresholds),
    }


def _compute_loso_oof_series(
    df_elig: pd.DataFrame,
    target_col: str,
    feature_columns: Sequence[str],
    lgbm_params: dict[str, Any],
    tail_weight: float,
) -> pd.Series:
    X = build_feature_matrix(df_elig, feature_columns=feature_columns)
    y = df_elig[target_col].to_numpy(dtype=np.float64)
    groups = df_elig["winter_season"].to_numpy()
    gkf = GroupKFold(n_splits=df_elig["winter_season"].nunique())

    oof = pd.Series(dtype=np.float64)
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp_path = Path(tmpdir)
        for fold_idx, (tr_idx, va_idx) in enumerate(gkf.split(X, y, groups)):
            pipe = build_pipeline(lgbm_params)
            fit_kw: dict[str, Any] = {}
            if tail_weight != 1.0:
                p75 = float(np.quantile(y[tr_idx], 0.75))
                fit_kw["regressor__sample_weight"] = np.where(y[tr_idx] >= p75, tail_weight, 1.0)
            pipe.fit(X.iloc[tr_idx], y[tr_idx], **fit_kw)
            fold_onnx = export_onnx_model(
                pipe,
                feature_columns=feature_columns,
                onnx_path=tmp_path / f"fold_{fold_idx}.onnx",
            )
            preds_va = predict_onnx(fold_onnx, X.iloc[va_idx])
            fold_dates = df_elig.iloc[va_idx]["date"].astype(str).tolist()
            oof = pd.concat([oof, pd.Series(preds_va.astype(np.float64), index=fold_dates)])
    return oof


def run_full_3color_backtest_suite(
    dataset_path: Path | str = DEFAULT_FULL_YEAR_DATASET_PATH,
    peak_config_path: Path | str = DEFAULT_MODEL_CONFIG_PATH,
    white_config_path: Path | str = DEFAULT_WHITE_MODEL_CONFIG_PATH,
    peak_onnx_path: Path | str = DEFAULT_ONNX_PATH,
    white_onnx_path: Path | str = DEFAULT_WHITE_ONNX_PATH,
    n_trajectories: int = 1000,
) -> dict[str, Any]:
    """Run full-year 3-color LOWO (2017-2026) + OOT (2026-2027) backtest and threshold sweeps."""
    peak_cfg = json.loads(Path(peak_config_path).read_text(encoding="utf-8"))
    white_cfg = json.loads(Path(white_config_path).read_text(encoding="utf-8"))
    th = load_thresholds()
    df_all = pd.read_parquet(dataset_path).sort_values("date").reset_index(drop=True)

    sig_p = [float(peak_cfg["sigma_mw_by_horizon"][str(h)]) for h in range(1, 6)]
    sig_m = [float(white_cfg["sigma_mw_by_horizon"][str(h)]) for h in range(1, 6)]
    rho_p = float(peak_cfg["ar1_rho"])
    rho_m = float(white_cfg["ar1_rho"])
    rho_pm = float(white_cfg["rho_peak_mean"])

    # --- LOWO 2017-2018 .. 2025-2026 ---
    df_hist = df_all[df_all["winter_season"] <= "2025-2026"].copy()
    df_hist_cf = generate_coupled_counterfactual_labels(df_hist, thresholds=th)

    df_peak_elig = filter_eligible_training_data(df_hist_cf, max_season="2025-2026")
    oof_peak = _compute_loso_oof_series(
        df_peak_elig,
        TARGET_COLUMN,
        peak_cfg["feature_columns"],
        peak_cfg["lgbm_params"],
        float(peak_cfg.get("tail_weight", 1.0)),
    )

    df_white_elig = filter_eligible_white_training_data(df_hist_cf, max_season="2025-2026")
    oof_mean = _compute_loso_oof_series(
        df_white_elig,
        WHITE_TARGET_COLUMN,
        white_cfg["feature_columns"],
        white_cfg["lgbm_params"],
        float(white_cfg.get("tail_weight", 1.0)),
    )

    bt_lowo = run_coupled_mc_backtest_over_seasons(
        df_slice=df_hist_cf,
        predicted_peak_mw_by_date=oof_peak,
        predicted_mean_mw_by_date=oof_mean,
        color_col="cf_color_2026",
        thresholds=th,
        sigma_peak_by_horizon=sig_p,
        sigma_mean_by_horizon=sig_m,
        rho_peak=rho_p,
        rho_mean=rho_m,
        rho_peak_mean=rho_pm,
        n_trajectories=n_trajectories,
        base_seed=42,
    )

    # --- Live OOT 2026-2027 (Sep-Dec 2026 actuals) ---
    df_oot = df_all[df_all["winter_season"] == "2026-2027"].copy()
    oot_peak_elig = df_oot[df_oot["is_eligible_red_day"].astype(bool)].sort_values("date").reset_index(drop=True)
    oot_white_elig = df_oot[df_oot["is_eligible_white_day"].astype(bool)].sort_values("date").reset_index(drop=True)

    oot_peak_mw = pd.Series(
        predict_onnx(peak_onnx_path, build_feature_matrix(oot_peak_elig, peak_cfg["feature_columns"])).astype(float),
        index=oot_peak_elig["date"].astype(str),
    )
    oot_mean_mw = pd.Series(
        predict_onnx(white_onnx_path, build_feature_matrix(oot_white_elig, white_cfg["feature_columns"])).astype(float),
        index=oot_white_elig["date"].astype(str),
    )
    bt_oot = run_coupled_mc_backtest_over_seasons(
        df_slice=df_oot,
        predicted_peak_mw_by_date=oot_peak_mw,
        predicted_mean_mw_by_date=oot_mean_mw,
        color_col="tempo_color",
        thresholds=th,
        sigma_peak_by_horizon=sig_p,
        sigma_mean_by_horizon=sig_m,
        rho_peak=rho_p,
        rho_mean=rho_m,
        rho_peak_mean=rho_pm,
        n_trajectories=n_trajectories,
        base_seed=2042,
    )

    ui = white_cfg.get("ui_thresholds", {})
    r_th = float(ui.get("red_moderate_threshold", 0.20))
    w_th = float(ui.get("white_decision_threshold", 0.50))

    return {
        "lowo_2017_2026": {
            "metrics": compute_multiclass_tempo_metrics(bt_lowo, red_threshold=r_th, white_threshold=w_th),
            "predictions_df": bt_lowo,
        },
        "oot_2026_2027": {
            "date_range": [str(df_oot["date"].min()), str(df_oot["date"].max())],
            "metrics": compute_multiclass_tempo_metrics(bt_oot, red_threshold=r_th, white_threshold=w_th),
            "predictions_df": bt_oot,
        },
        "threshold_sweeps": {
            "red": compute_threshold_sweep(bt_lowo, "RED", "prob_red"),
            "white": compute_threshold_sweep(bt_lowo, "WHITE", "prob_white"),
        },
    }


def format_threshold_sweep_table(rows: Sequence[dict[str, float]]) -> str:
    """Format Precision / Recall / Alert-Rate sweep rows as a readable ASCII table."""
    lines = ["th    | Prec   | Rec    | F1     | F2     | Days/Yr | Alert%"]
    lines.append("------+--------+--------+--------+--------+---------+-------")
    for r in rows:
        lines.append(
            f"{r['threshold']:4.2f}  | {r['precision']:6.4f} | {r['recall']:6.4f} | "
            f"{r['f1']:6.4f} | {r['f2']:6.4f} | {r['alert_rate_days_per_season']:7.1f} | {r['alert_rate_pct']:5.2f}%"
        )
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Run PredicTempo V2 backtest suite.")
    parser.add_argument("--three-color", action="store_true", help="Run full-year 3-color backtest & sweep.")
    parser.add_argument("--n-trajectories", type=int, default=1000)
    args = parser.parse_args(argv)

    if args.three_color:
        res = run_full_3color_backtest_suite(n_trajectories=args.n_trajectories)
        for label in ("lowo_2017_2026", "oot_2026_2027"):
            ov = res[label]["metrics"]["overall"]
            print(f"\n=== 3-Color {label} (n={ov['n_samples']}, Brier={ov['multiclass_brier']:.4f}) ===")
            for color in TEMPO_COLORS:
                c = ov["per_color"][color]
                print(f"  {color:5s}: pos={c['n_positives']:4d} PR-AUC={c['pr_auc']:.4f} Brier={c['brier']:.4f}")
            print(f"  CM hierarchical (B/W/R): {ov['confusion_matrix_hierarchical']}")
            print(f"  CM argmax       (B/W/R): {ov['confusion_matrix_argmax']}")

        for color_key in ("red", "white"):
            for slice_key in ("overall", "j1_j2", "j3_j5"):
                print(f"\n=== {color_key.upper()} Threshold Sweep ({slice_key}) ===")
                print(format_threshold_sweep_table(res["threshold_sweeps"][color_key][slice_key]))
        return

    res = run_full_backtest_suite(n_trajectories=args.n_trajectories)
    print(f"Calibrated V2 decision_threshold (F2-optimal on LOWO OOF): {res['calibrated_decision_threshold']}")
    for key in ("slice_a_oot_2026_2027", "slice_b_cutoff_2024_2026", "slice_c_lowo_2017_2026"):
        print(f"\n=== {key} ===")
        for model_name, block in res[key]["metrics"].items():
            ov = block["overall"]
            print(
                f"  {model_name:22s}: PR-AUC={ov['pr_auc']:.4f} Brier={ov['brier_score']:.4f} "
                f"F1={ov['f1']:.4f} F2={ov['f2']:.4f} Prec={ov['precision']:.4f} Rec={ov['recall']:.4f} "
                f"CM={ov['confusion_matrix']}"
            )


if __name__ == "__main__":
    main()
