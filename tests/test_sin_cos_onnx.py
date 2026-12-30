"""Unit tests for SinCosTransformer day_of_year continuity and skl2onnx parity."""

from __future__ import annotations

import numpy as np
import onnxruntime as ort
import onnxslim
import pandas as pd
from lightgbm import LGBMRegressor
from skl2onnx import convert_sklearn
from skl2onnx.common.data_types import FloatTensorType
from sklearn.base import clone
from sklearn.pipeline import Pipeline

from predictempo.features import SinCosTransformer, register_onnx_converters


def test_sin_cos_continuity_across_year_boundary() -> None:
    df = pd.DataFrame(
        {
            "day_of_year": [365.0, 366.0, 1.0, 182.625],
            "nat_temp_evening": [4.0, 4.0, 4.0, 20.0],
        },
        dtype=np.float32,
    )
    tf = clone(SinCosTransformer()).fit(df)
    out = tf.transform(df)
    assert out.shape == (4, 3)
    assert out.dtype == np.float32

    # Unit circle norm == 1
    norms = np.hypot(out[:, 0], out[:, 1])
    np.testing.assert_allclose(norms, 1.0, atol=1e-6)

    # Dec 31 (365) and Jan 1 (1) must be adjacent on the unit circle (~0.022 rad apart)
    dist_365_to_1 = float(np.hypot(out[0, 0] - out[2, 0], out[0, 1] - out[2, 1]))
    dist_366_to_1 = float(np.hypot(out[1, 0] - out[2, 0], out[1, 1] - out[2, 1]))
    assert dist_365_to_1 < 0.025
    assert dist_366_to_1 < 0.015


def test_sin_cos_and_pipeline_onnx_parity_on_year_boundary() -> None:
    register_onnx_converters()

    X_train = pd.DataFrame(
        {
            "day_of_year": [1.0, 31.0, 60.0, 305.0, 335.0, 365.0, 366.0, 15.0],
            "nat_temp_evening": [2.0, 4.0, 8.0, 12.0, 6.0, 3.0, 3.5, 1.0],
            "installed_wind_capacity_mw": [27000.0] * 8,
        },
        dtype=np.float32,
    )
    y_train = np.array([72000.0, 70000.0, 63000.0, 58000.0, 67000.0, 71000.0, 70500.0, 74000.0], dtype=np.float32)

    pipe = Pipeline(
        [
            ("preprocessor", SinCosTransformer()),
            ("regressor", LGBMRegressor(n_estimators=15, min_child_samples=1, random_state=42, verbose=-1)),
        ]
    )
    pipe.fit(X_train, y_train)

    initial_types = [(c, FloatTensorType([None, 1])) for c in X_train.columns]
    onnx_model = convert_sklearn(
        pipe,
        "sin_cos_pipeline_test",
        initial_types=initial_types,
        target_opset={"": 12, "ai.onnx.ml": 2},
    )
    slim_model = onnxslim.slim(onnx_model)

    sess = ort.InferenceSession(slim_model.SerializeToString(), providers=["CPUExecutionProvider"])
    assert len(sess.get_outputs()) == 1
    assert sess.get_outputs()[0].type == "tensor(float)"

    X_boundary = pd.DataFrame(
        {
            "day_of_year": [365.0, 366.0, 1.0],
            "nat_temp_evening": [3.0, 3.5, 2.0],
            "installed_wind_capacity_mw": [27000.0, 27000.0, 27000.0],
        },
        dtype=np.float32,
    )
    ort_inputs = {c: X_boundary[c].to_numpy(dtype=np.float32).reshape(-1, 1) for c in X_boundary.columns}
    pred_ort = sess.run(None, ort_inputs)[0].reshape(-1)
    pred_sk = pipe.predict(X_boundary)

    np.testing.assert_allclose(pred_ort, pred_sk, rtol=1e-4, atol=1e-2)
