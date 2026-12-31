"""Schema and exact determinism tests for `data/reference/mc_golden_vectors.json`."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from predictempo.data.paths import REFERENCE_DIR
from predictempo.data.thresholds import load_thresholds
from predictempo.decision_engine import (
    DEFAULT_GOLDEN_VECTORS_PATH,
    simulate_red_day_probabilities,
    simulate_tempo_color_probabilities,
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

    bivariate_cases = payload["bivariate_cases"]
    assert len(bivariate_cases) >= 9
    biv_by_id = {c["id"]: c for c in bivariate_cases}
    for cid, case in biv_by_id.items():
        inp = case["input"]
        exp = case["expected"]
        assert len(exp["dates"]) == 5
        assert len(exp["probabilities_blue"]) == 5
        assert len(exp["probabilities_white"]) == 5
        assert len(exp["probabilities_red"]) == 5

        mc3 = simulate_tempo_color_probabilities(
            reference_date=inp["reference_date"],
            predicted_peaks_mw=inp["predicted_peaks_mw"],
            predicted_means_6h6h_mw=inp["predicted_means_6h6h_mw"],
            season_red_stock=inp["season_red_stock"],
            season_white_stock=inp["season_white_stock"],
            consecutive_red_days=inp["consecutive_red_days"],
            thresholds=th,
            sigma_peak_by_horizon=inp["sigma_peak_by_horizon"],
            sigma_mean_by_horizon=inp["sigma_mean_by_horizon"],
            rho_peak=inp["rho_peak"],
            rho_mean=inp["rho_mean"],
            rho_peak_mean=inp["rho_peak_mean"],
            n_trajectories=inp["n_trajectories"],
            seed=inp["seed"],
            known_tomorrow_color=inp["known_tomorrow_color"],
        )
        assert mc3.dates == exp["dates"], cid
        assert mc3.probabilities_blue == pytest.approx(exp["probabilities_blue"], abs=1e-12), cid
        assert mc3.probabilities_white == pytest.approx(exp["probabilities_white"], abs=1e-12), cid
        assert mc3.probabilities_red == pytest.approx(exp["probabilities_red"], abs=1e-12), cid
        assert mc3.adjusted_red_thresholds_mw == exp["adjusted_red_thresholds_mw"], cid
        assert mc3.white_thresholds_mw == exp["white_thresholds_mw"], cid
        assert mc3.deterministic_layer0 == exp["deterministic_layer0"], cid
        assert mc3.decision_reasons == exp["decision_reasons"], cid
        for pb, pw, pr in zip(
            mc3.probabilities_blue,
            mc3.probabilities_white,
            mc3.probabilities_red,
        ):
            assert pb + pw + pr == pytest.approx(1.0, abs=1e-12), cid

    # Specific 3-color invariants
    sun_sat = biv_by_id["sunday_blue_and_saturday_white_jan"]["expected"]
    assert sun_sat["probabilities_red"][1] == 0.0
    assert sun_sat["probabilities_white"][1] > 0.0
    assert (
        sun_sat["probabilities_blue"][2],
        sun_sat["probabilities_white"][2],
        sun_sat["probabilities_red"][2],
    ) == (1.0, 0.0, 0.0)

    w_exh = biv_by_id["white_quota_exhausted_before_red"]["expected"]
    assert all(pw == 0.0 for pw in w_exh["probabilities_white"])
    for pb, pr in zip(w_exh["probabilities_blue"], w_exh["probabilities_red"]):
        assert pb + pr == pytest.approx(1.0, abs=1e-12)

    vidage = biv_by_id["end_of_season_vidage_aug"]["expected"]
    assert vidage["probabilities_blue"][0] == 1.0
    assert vidage["probabilities_white"][1] == 1.0
    assert vidage["probabilities_white"][2] == 1.0

    assert biv_by_id["official_tomorrow_blue"]["expected"]["probabilities_blue"][0] == 1.0
    assert biv_by_id["official_tomorrow_white"]["expected"]["probabilities_white"][0] == 1.0
    assert biv_by_id["official_tomorrow_red"]["expected"]["probabilities_red"][0] == 1.0

    off_winter = biv_by_id["off_winter_spring_white_blue"]["expected"]
    assert all(pr == 0.0 for pr in off_winter["probabilities_red"])


def test_mobile_reference_assets_parity() -> None:
    app_assets = Path(__file__).resolve().parents[1] / "predictempo-app" / "assets"
    for filename in ("thresholds_2026_2027.json", "model_config_white.json", "cities.json"):
        ref_data = json.loads((REFERENCE_DIR / filename).read_text(encoding="utf-8"))
        app_data = json.loads((app_assets / "config" / filename).read_text(encoding="utf-8"))
        assert ref_data == app_data, f"Config mismatch for {filename}"

    white_onnx_ref = REFERENCE_DIR / "lgbm_mean_residual_load_6h6h_v2.onnx"
    white_onnx_app = app_assets / "neural_networks" / "lgbm_mean_residual_load_6h6h_v2.onnx"
    assert white_onnx_app.exists()
    assert white_onnx_ref.read_bytes() == white_onnx_app.read_bytes()
