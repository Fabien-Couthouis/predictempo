"""Unit tests for Leave-One-Winter-Out training, effacement checks, sigma(h), and ONNX parity."""

from __future__ import annotations

import json

import numpy as np
import onnxruntime as ort
import pandas as pd
import pytest

from predictempo.data.build_dataset import DEFAULT_DATASET_PATH, DEFAULT_FULL_YEAR_DATASET_PATH
from predictempo.features import V2_FEATURE_COLUMNS, V2_WHITE_FEATURE_COLUMNS, build_feature_matrix
from predictempo.modeling import (
    DEFAULT_MODEL_CONFIG_PATH,
    DEFAULT_ONNX_PATH,
    analyze_effacement_residuals,
    build_pipeline,
    calibrate_horizon_uncertainty,
    filter_eligible_training_data,
    predict_onnx,
    run_leave_one_winter_out_cv,
)
from predictempo.modeling_white import (
    DEFAULT_WHITE_MODEL_CONFIG_PATH,
    DEFAULT_WHITE_ONNX_PATH,
    WHITE_TARGET_COLUMN,
    calibrate_bivariate_uncertainty,
    filter_eligible_white_training_data,
    run_leave_one_season_out_cv_white,
    validate_white_model_config,
)


@pytest.mark.skipif(not DEFAULT_DATASET_PATH.exists(), reason="tempo_v2_winter_dataset.parquet not yet built")
def test_leave_one_winter_out_cv_and_effacement_analysis() -> None:
    df = pd.read_parquet(DEFAULT_DATASET_PATH)
    elig = filter_eligible_training_data(df, max_season="2025-2026")
    assert len(elig) == 932
    assert elig["winter_season"].nunique() == 9

    cv = run_leave_one_winter_out_cv(elig)
    assert len(cv.fold_results) == 9
    assert len(cv.oof_predictions) == len(elig)
    assert cv.overall_metrics["mae_mw"] < 3000.0
    assert cv.overall_metrics["p90_mae_mw"] < 3500.0

    eff = analyze_effacement_residuals(elig, cv.oof_predictions)
    assert eff.n_actual_red > 150
    assert eff.n_non_red > 600
    assert abs(eff.j1_diff_red_mean_mw) < 2000.0

    pipe = build_pipeline()
    X = build_feature_matrix(elig)
    y = elig["peak_residual_load_mw"].to_numpy(dtype=np.float64)
    pipe.fit(X, y)

    unc = calibrate_horizon_uncertainty(elig, cv.oof_predictions, pipe, n_mc_perturb=5)
    sigmas = [unc.sigma_mw_by_horizon[str(h)] for h in range(1, 6)]
    assert all(s > 0.0 for s in sigmas)
    assert sigmas == sorted(sigmas), f"Expected non-decreasing sigma(h), got {sigmas}"
    assert 0.0 <= unc.ar1_rho < 1.0


@pytest.mark.skipif(
    not (DEFAULT_ONNX_PATH.exists() and DEFAULT_MODEL_CONFIG_PATH.exists() and DEFAULT_DATASET_PATH.exists()),
    reason="V2 ONNX artifacts not yet exported",
)
def test_exported_v2_onnx_and_config_parity() -> None:
    cfg = json.loads(DEFAULT_MODEL_CONFIG_PATH.read_text(encoding="utf-8"))
    assert cfg["version"] == "2.0"
    assert cfg["target"] == "peak_residual_load_mw"
    assert cfg["feature_columns"] == list(V2_FEATURE_COLUMNS)

    sigmas = [float(cfg["sigma_mw_by_horizon"][str(h)]) for h in range(1, 6)]
    assert all(s > 0.0 for s in sigmas)
    assert sigmas == sorted(sigmas)
    assert 0.0 <= float(cfg["ar1_rho"]) < 1.0

    sess = ort.InferenceSession(str(DEFAULT_ONNX_PATH), providers=["CPUExecutionProvider"])
    assert [i.name for i in sess.get_inputs()] == list(V2_FEATURE_COLUMNS)
    outputs = sess.get_outputs()
    assert len(outputs) == 1
    assert outputs[0].type == "tensor(float)"

    df = pd.read_parquet(DEFAULT_DATASET_PATH)
    elig_all = df[df["is_eligible_red_day"].astype(bool)].sort_values("date").reset_index(drop=True)
    X_all = build_feature_matrix(elig_all)

    elig_train = filter_eligible_training_data(df, max_season="2025-2026")
    X_tr = build_feature_matrix(elig_train)
    y_tr = elig_train["peak_residual_load_mw"].to_numpy(dtype=np.float64)
    pipe = build_pipeline(cfg["lgbm_params"])
    tail_weight = float(cfg.get("tail_weight", 1.0))
    fit_kwargs = {}
    if tail_weight != 1.0:
        p75 = float(np.quantile(y_tr, 0.75))
        fit_kwargs["regressor__sample_weight"] = np.where(y_tr >= p75, tail_weight, 1.0)
    pipe.fit(X_tr, y_tr, **fit_kwargs)

    pred_onnx = predict_onnx(DEFAULT_ONNX_PATH, X_all)
    pred_sk = np.asarray(pipe.predict(X_all), dtype=np.float32).reshape(-1)
    assert pred_onnx.shape == (len(X_all),)
    np.testing.assert_allclose(pred_onnx, pred_sk, rtol=1e-4, atol=1.0)


@pytest.mark.skipif(
    not DEFAULT_FULL_YEAR_DATASET_PATH.exists(),
    reason="tempo_v2_full_year_dataset.parquet not yet built",
)
def test_leave_one_season_out_white_cv_and_bivariate_calibration() -> None:
    df = pd.read_parquet(DEFAULT_FULL_YEAR_DATASET_PATH)
    elig = filter_eligible_white_training_data(df, max_season="2025-2026")
    assert elig["winter_season"].nunique() == 9
    assert not (elig["dayofweek"] == 6).any()

    cv = run_leave_one_season_out_cv_white(elig)
    assert len(cv.fold_results) == 9
    assert len(cv.oof_predictions) == len(elig)
    for key in ("overall", "core_winter", "shoulder_months", "saturdays_and_holidays"):
        assert key in cv.slice_metrics
        assert cv.slice_metrics[key]["mae_mw"] < 2500.0

    pipe = build_pipeline()
    X = build_feature_matrix(elig, feature_columns=V2_WHITE_FEATURE_COLUMNS)
    y = elig[WHITE_TARGET_COLUMN].to_numpy(dtype=np.float64)
    pipe.fit(X, y)

    unc = calibrate_bivariate_uncertainty(
        elig,
        cv.oof_predictions,
        pipe,
        df,
        n_mc_perturb=5,
    )
    sigmas = [unc.sigma_mw_by_horizon[str(h)] for h in range(1, 6)]
    assert all(s > 0.0 for s in sigmas)
    assert sigmas == sorted(sigmas)
    assert 0.0 <= unc.ar1_rho < 1.0
    assert -1.0 < unc.rho_peak_mean < 1.0
    assert (1.0 - unc.rho_peak_mean ** 2) > 0.0


@pytest.mark.skipif(
    not (
        DEFAULT_WHITE_ONNX_PATH.exists()
        and DEFAULT_WHITE_MODEL_CONFIG_PATH.exists()
        and DEFAULT_FULL_YEAR_DATASET_PATH.exists()
    ),
    reason="White V2 ONNX artifacts not yet exported",
)
def test_exported_white_v2_onnx_and_config_parity() -> None:
    cfg = json.loads(DEFAULT_WHITE_MODEL_CONFIG_PATH.read_text(encoding="utf-8"))
    validate_white_model_config(cfg)
    assert cfg["feature_columns"] == list(V2_WHITE_FEATURE_COLUMNS)

    sess = ort.InferenceSession(str(DEFAULT_WHITE_ONNX_PATH), providers=["CPUExecutionProvider"])
    assert [i.name for i in sess.get_inputs()] == list(V2_WHITE_FEATURE_COLUMNS)
    outputs = sess.get_outputs()
    assert len(outputs) == 1
    assert outputs[0].type == "tensor(float)"

    df = pd.read_parquet(DEFAULT_FULL_YEAR_DATASET_PATH)
    elig_all = df[df["is_eligible_white_day"].astype(bool)].sort_values("date").reset_index(drop=True)
    X_all = build_feature_matrix(elig_all, feature_columns=V2_WHITE_FEATURE_COLUMNS)

    elig_train = filter_eligible_white_training_data(df, max_season="2025-2026")
    X_tr = build_feature_matrix(elig_train, feature_columns=V2_WHITE_FEATURE_COLUMNS)
    y_tr = elig_train[WHITE_TARGET_COLUMN].to_numpy(dtype=np.float64)
    pipe = build_pipeline(cfg["lgbm_params"])
    tail_weight = float(cfg.get("tail_weight", 1.0))
    fit_kwargs = {}
    if tail_weight != 1.0:
        p75 = float(np.quantile(y_tr, 0.75))
        fit_kwargs["regressor__sample_weight"] = np.where(y_tr >= p75, tail_weight, 1.0)
    pipe.fit(X_tr, y_tr, **fit_kwargs)

    pred_onnx = predict_onnx(DEFAULT_WHITE_ONNX_PATH, X_all)
    pred_sk = np.asarray(pipe.predict(X_all), dtype=np.float32).reshape(-1)
    assert pred_onnx.shape == (len(X_all),)
    np.testing.assert_allclose(pred_onnx, pred_sk, rtol=1e-4, atol=1.0)
