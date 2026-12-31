"""Unit tests for counterfactual 2017-2026 RTE 2026 replay and probabilistic backtest."""

from __future__ import annotations

import json

import pandas as pd
import pytest

from predictempo.backtest import (
    DEFAULT_V1_ONNX_PATH,
    THRESHOLD_SWEEP_GRID,
    compute_multiclass_tempo_metrics,
    compute_probabilistic_metrics,
    compute_threshold_sweep,
    run_coupled_mc_backtest_over_seasons,
    run_mc_backtest_over_seasons,
    score_v1_onnx,
)
from predictempo.data.build_dataset import DEFAULT_DATASET_PATH, DEFAULT_FULL_YEAR_DATASET_PATH
from predictempo.data.thresholds import DEFAULT_THRESHOLDS_PATH, get_monthly_tunnel, load_thresholds
from predictempo.decision_engine import generate_counterfactual_labels, generate_coupled_counterfactual_labels
from predictempo.features import build_feature_matrix
from predictempo.modeling import DEFAULT_MODEL_CONFIG_PATH, DEFAULT_ONNX_PATH, predict_onnx
from predictempo.modeling_white import DEFAULT_WHITE_MODEL_CONFIG_PATH, DEFAULT_WHITE_ONNX_PATH


@pytest.mark.skipif(
    not (DEFAULT_DATASET_PATH.exists() and DEFAULT_THRESHOLDS_PATH.exists()),
    reason="Dataset or thresholds not yet generated",
)
def test_counterfactual_replay_invariants_across_2017_2026() -> None:
    df = pd.read_parquet(DEFAULT_DATASET_PATH)
    df_hist = df[df["winter_season"] <= "2025-2026"].copy()
    th = load_thresholds()

    replayed = generate_counterfactual_labels(df_hist, thresholds=th)
    assert len(replayed) == len(df_hist)
    assert "is_red_day_2026" in replayed.columns

    # Zero ineligible dates selected (weekends, holidays, Dec 24, Dec 31)
    assert int(replayed.loc[~replayed["is_eligible_red_day"], "is_red_day_2026"].sum()) == 0

    for season, g in replayed.groupby("winter_season"):
        g = g.sort_values("date")
        assert int(g["is_red_day_2026"].sum()) == 22, f"{season} did not produce 22 red days"
        dec_cum = int(g.loc[g["month"].isin([11, 12]), "is_red_day_2026"].sum())
        assert dec_cum == 6, f"{season} Dec cumulative={dec_cum} != 6"
        assert int(g["cf_streak_after"].max()) <= 5, f"{season} exceeded 5-day streak cap"

        # Check end-of-month cumulative tunnel bounds for all 5 winter months
        cum = 0
        for m in (11, 12, 1, 2, 3):
            cum += int(g.loc[g["month"] == m, "is_red_day_2026"].sum())
            min_m, max_m = get_monthly_tunnel(th, m)
            assert min_m <= cum <= max_m, f"{season} month {m}: cum={cum} not in [{min_m}, {max_m}]"


@pytest.mark.skipif(
    not (
        DEFAULT_DATASET_PATH.exists()
        and DEFAULT_ONNX_PATH.exists()
        and DEFAULT_MODEL_CONFIG_PATH.exists()
    ),
    reason="Dataset or V2 ONNX artifacts missing",
)
def test_oot_2026_2027_v2_vs_v1_backtest_and_metrics() -> None:
    cfg = json.loads(DEFAULT_MODEL_CONFIG_PATH.read_text(encoding="utf-8"))
    th = load_thresholds()
    df = pd.read_parquet(DEFAULT_DATASET_PATH)
    oot = df[df["winter_season"] == "2026-2027"].sort_values("date").reset_index(drop=True)

    elig = oot[oot["is_eligible_red_day"].astype(bool)].reset_index(drop=True)
    X_elig = build_feature_matrix(elig, feature_columns=cfg["feature_columns"])
    mw_series = pd.Series(predict_onnx(DEFAULT_ONNX_PATH, X_elig).astype(float), index=elig["date"].astype(str))

    sigmas = [float(cfg["sigma_mw_by_horizon"][str(h)]) for h in range(1, 6)]
    bt = run_mc_backtest_over_seasons(
        df_slice=oot,
        predicted_mw_by_date=mw_series,
        label_col="is_actual_red_day",
        thresholds=th,
        sigma_by_horizon=sigmas,
        rho=float(cfg["ar1_rho"]),
        n_trajectories=200,
        base_seed=42,
    )
    assert not bt.empty
    assert set(bt["horizon"].unique()) == {1, 2, 3, 4, 5}

    v1_aligned = score_v1_onnx(oot, "is_actual_red_day", shift_weather_by_1_day=False)
    v1_shifted = score_v1_onnx(oot, "is_actual_red_day", shift_weather_by_1_day=True)
    bt["prob_v1_aligned"] = bt["target_date"].map(v1_aligned)
    bt["prob_v1_shifted"] = bt["target_date"].map(v1_shifted)
    assert not bt[["prob_v2", "prob_v1_aligned", "prob_v1_shifted"]].isna().any().any()

    m_v2 = compute_probabilistic_metrics(bt["y_true"], bt["prob_v2"], threshold=float(cfg["decision_threshold"]))
    m_v1 = compute_probabilistic_metrics(bt["y_true"], bt["prob_v1_aligned"], threshold=0.20)
    assert 0.0 <= m_v2["pr_auc"] <= 1.0
    assert 0.0 <= m_v2["brier_score"] <= 1.0
    assert sum(sum(row) for row in m_v2["confusion_matrix"]) == len(bt)
    assert sum(sum(row) for row in m_v1["confusion_matrix"]) == len(bt)


@pytest.mark.skipif(
    not (DEFAULT_FULL_YEAR_DATASET_PATH.exists() and DEFAULT_THRESHOLDS_PATH.exists()),
    reason="Full-year dataset or thresholds not yet generated",
)
def test_coupled_3color_counterfactual_replay_invariants() -> None:
    df = pd.read_parquet(DEFAULT_FULL_YEAR_DATASET_PATH)
    df_hist = df[df["winter_season"] <= "2025-2026"].copy()
    th = load_thresholds()

    replayed = generate_coupled_counterfactual_labels(df_hist, thresholds=th)
    assert len(replayed) == len(df_hist)
    assert int(replayed.loc[~replayed["is_eligible_red_day"], "is_red_day_2026"].sum()) == 0
    assert int(replayed.loc[~replayed["is_eligible_white_day"], "is_white_day_2026"].sum()) == 0

    for season, g in replayed.groupby("winter_season"):
        assert int(g["is_red_day_2026"].sum()) == 22, f"{season} red count != 22"
        assert int(g["is_white_day_2026"].sum()) == 43, f"{season} white count != 43"
        assert int(((g["dayofweek"] == 6) & (g["cf_color_2026"] != "BLUE")).sum()) == 0


@pytest.mark.skipif(
    not (
        DEFAULT_FULL_YEAR_DATASET_PATH.exists()
        and DEFAULT_ONNX_PATH.exists()
        and DEFAULT_MODEL_CONFIG_PATH.exists()
        and DEFAULT_WHITE_ONNX_PATH.exists()
        and DEFAULT_WHITE_MODEL_CONFIG_PATH.exists()
    ),
    reason="Full-year dataset or White ONNX artifacts missing",
)
def test_oot_2026_2027_3color_backtest_and_threshold_sweep() -> None:
    peak_cfg = json.loads(DEFAULT_MODEL_CONFIG_PATH.read_text(encoding="utf-8"))
    white_cfg = json.loads(DEFAULT_WHITE_MODEL_CONFIG_PATH.read_text(encoding="utf-8"))
    th = load_thresholds()
    df = pd.read_parquet(DEFAULT_FULL_YEAR_DATASET_PATH)
    oot = df[df["winter_season"] == "2026-2027"].sort_values("date").reset_index(drop=True)

    peak_elig = oot[oot["is_eligible_red_day"].astype(bool)].reset_index(drop=True)
    white_elig = oot[oot["is_eligible_white_day"].astype(bool)].reset_index(drop=True)
    peak_mw = pd.Series(
        predict_onnx(DEFAULT_ONNX_PATH, build_feature_matrix(peak_elig, peak_cfg["feature_columns"])).astype(float),
        index=peak_elig["date"].astype(str),
    )
    mean_mw = pd.Series(
        predict_onnx(DEFAULT_WHITE_ONNX_PATH, build_feature_matrix(white_elig, white_cfg["feature_columns"])).astype(float),
        index=white_elig["date"].astype(str),
    )

    bt = run_coupled_mc_backtest_over_seasons(
        df_slice=oot,
        predicted_peak_mw_by_date=peak_mw,
        predicted_mean_mw_by_date=mean_mw,
        color_col="tempo_color",
        thresholds=th,
        sigma_peak_by_horizon=[float(peak_cfg["sigma_mw_by_horizon"][str(h)]) for h in range(1, 6)],
        sigma_mean_by_horizon=[float(white_cfg["sigma_mw_by_horizon"][str(h)]) for h in range(1, 6)],
        rho_peak=float(peak_cfg["ar1_rho"]),
        rho_mean=float(white_cfg["ar1_rho"]),
        rho_peak_mean=float(white_cfg["rho_peak_mean"]),
        n_trajectories=200,
        base_seed=42,
    )
    assert not bt.empty
    prob_sum = bt["prob_blue"] + bt["prob_white"] + bt["prob_red"]
    assert (prob_sum - 1.0).abs().max() < 1e-9

    m = compute_multiclass_tempo_metrics(bt)
    ov = m["overall"]
    assert 0.0 <= ov["multiclass_brier"] <= 2.0
    assert ov["per_color"]["WHITE"]["pr_auc"] > 0.0
    assert sum(sum(r) for r in ov["confusion_matrix_hierarchical"]) == len(bt)

    sweep = compute_threshold_sweep(bt, "WHITE", "prob_white")
    for key in ("overall", "j1_j2", "j3_j5"):
        assert len(sweep[key]) == len(THRESHOLD_SWEEP_GRID)
