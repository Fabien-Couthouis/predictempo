"""Schema and exact determinism tests for `data/reference/mc_golden_vectors.json`."""

from __future__ import annotations

import json

import pytest

from predictempo.data.thresholds import load_thresholds
from predictempo.decision_engine import (
    DEFAULT_GOLDEN_VECTORS_PATH,
    simulate_red_day_probabilities,
)


@pytest.mark.skipif(
    not DEFAULT_GOLDEN_VECTORS_PATH.exists(),
    reason="mc_golden_vectors.json not yet generated",
)
def test_golden_vectors_schema_and_exact_reproducibility() -> None:
    payload = json.loads(DEFAULT_GOLDEN_VECTORS_PATH.read_text(encoding="utf-8"))
    assert payload["version"] == "2.0"
    assert payload["prng"] == "mulberry32"
    assert payload["normal_transform"] == "box_muller_cos"
    assert payload["default_n_trajectories"] == 1000
    assert len(payload["prng_sanity_check"]["first_5_uniforms"]) == 5
    assert len(payload["prng_sanity_check"]["first_5_normals"]) == 5

    cases = payload["cases"]
    assert len(cases) >= 10
    th = load_thresholds()

    by_id = {c["id"]: c for c in cases}
    for cid, case in by_id.items():
        inp = case["input"]
        exp = case["expected"]
        assert len(exp["dates"]) == 5
        assert len(exp["probabilities"]) == 5
        assert len(exp["adjusted_thresholds_mw"]) == 5

        mc = simulate_red_day_probabilities(
            reference_date=inp["reference_date"],
            predicted_peaks_mw=inp["predicted_peaks_mw"],
            season_stock=inp["season_stock"],
            consecutive_red_days=inp["consecutive_red_days"],
            thresholds=th,
            sigma_by_horizon=inp["sigma_by_horizon"],
            rho=inp["ar1_rho"],
            n_trajectories=inp["n_trajectories"],
            seed=inp["seed"],
            known_tomorrow_color=inp["known_tomorrow_color"],
        )
        assert mc.dates == exp["dates"], cid
        assert mc.probabilities == pytest.approx(exp["probabilities"], abs=1e-12), cid
        assert mc.adjusted_thresholds_mw == exp["adjusted_thresholds_mw"], cid

    assert by_id["forced_eom_clearing_dec"]["expected"]["probabilities"] == [1.0, 1.0, 0.0, 0.0, 0.0]
    assert by_id["forced_eom_clearing_mar_with_easter_monday_2027"]["expected"]["probabilities"] == [0.0, 1.0, 1.0, 0.0, 0.0]
    assert by_id["streak_cap_5_days"]["expected"]["probabilities"][0] == 0.0
    assert sum(by_id["stock_cannibalization_nov_ceiling"]["expected"]["probabilities"]) <= 1.0 + 1e-9
    assert sum(by_id["stock_cannibalization_annual_last_day"]["expected"]["probabilities"]) <= 1.0 + 1e-9
    assert by_id["quota_exhausted_22"]["expected"]["probabilities"] == [0.0, 0.0, 0.0, 0.0, 0.0]
