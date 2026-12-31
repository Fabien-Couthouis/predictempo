"""Unit tests for RTE 2026-2027 threshold schema, validation, and seuil_ajuste."""

from __future__ import annotations

import copy
from datetime import date
import json
import math
from pathlib import Path

import openpyxl
import pytest

from predictempo.data.download_rte_thresholds import DEFAULT_RTE_RAW_DIR
from predictempo.data.thresholds import (
    ALL_WINTER_MM_DD,
    DEFAULT_THRESHOLDS_PATH,
    DEFAULT_WHITE_THRESHOLDS_DICT,
    IMPOSSIBLE_THRESHOLD_MW,
    VIDAGE_THRESHOLD_MW,
    WHITE_WORKBOOK_FILENAME,
    _build_daily_guide_curve_2026_2027,
    compute_seuil_ajuste,
    compute_seuil_blanc,
    get_monthly_tunnel,
    load_thresholds,
    parse_rte_pp_xlsx,
    validate_thresholds,
    validate_white_thresholds_against_xlsx,
)


def _make_synthetic_thresholds_dict() -> dict:
    guide = _build_daily_guide_curve_2026_2027()

    matrix = {
        mm_dd: {str(s): 62000.0 + s * 200.0 for s in range(23)}
        for mm_dd in ALL_WINTER_MM_DD
    }
    return {
        "season": "2026-2027",
        "annual_quota": 22,
        "max_consecutive_red_days": 5,
        "excluded_mm_dd": ["12-24", "12-31"],
        "monthly_cumulative_tunnels": {
            "11": [0, 3],
            "12": [6, 6],
            "01": [13, 19],
            "02": [20, 22],
            "03": [22, 22],
        },
        "spring_params": {
            "lambda_1": 0.035,
            "lambda_2": 0.008,
            "min_multiplier": 0.5,
            "max_multiplier": 1.6,
        },
        "j2_margin_multiplier": 1.03,
        "guide_curve": guide,
        "base_thresholds_mw": matrix,
        "white_thresholds": dict(DEFAULT_WHITE_THRESHOLDS_DICT),
    }


def test_seuil_ajuste_positive_and_negative_deviations(tmp_path: Path) -> None:
    payload = _make_synthetic_thresholds_dict()
    p = tmp_path / "thresholds.json"
    p.write_text(json.dumps(payload), encoding="utf-8")
    th = load_thresholds(p)

    # On 2027-01-31, guide_curve is 16.0
    # Make base threshold identical across stocks 14..18 to isolate spring effect
    for s in ("14", "15", "16", "17", "18"):
        th.base_thresholds_mw["01-31"][s] = 65000.0

    s_at_guide = compute_seuil_ajuste(th, date(2027, 1, 31), 16)
    s_deficit_1 = compute_seuil_ajuste(th, date(2027, 1, 31), 15)
    s_deficit_2 = compute_seuil_ajuste(th, date(2027, 1, 31), 14)
    s_surplus_1 = compute_seuil_ajuste(th, date(2027, 1, 31), 17)
    s_surplus_2 = compute_seuil_ajuste(th, date(2027, 1, 31), 18)

    assert s_at_guide == pytest.approx(65000.0)
    assert s_deficit_2 < s_deficit_1 < s_at_guide < s_surplus_1 < s_surplus_2
    # Quadratic acceleration: |step 2| > |step 1|
    assert (s_surplus_2 - s_surplus_1) > (s_surplus_1 - s_at_guide)
    assert (s_deficit_1 - s_deficit_2) > (s_at_guide - s_deficit_1)


def test_monthly_tunnels_and_validator_rejections() -> None:
    payload = _make_synthetic_thresholds_dict()
    validate_thresholds(payload)

    bad_tunnel = copy.deepcopy(payload)
    bad_tunnel["monthly_cumulative_tunnels"]["12"] = [5, 6]
    with pytest.raises(ValueError, match="monthly_cumulative_tunnels"):
        validate_thresholds(bad_tunnel)

    bad_mw = copy.deepcopy(payload)
    bad_mw["base_thresholds_mw"]["01-15"]["5"] = -10.0
    with pytest.raises(ValueError, match="> 0"):
        validate_thresholds(bad_mw)

    bad_guide = copy.deepcopy(payload)
    bad_guide["guide_curve"]["01-15"] = 0.5
    with pytest.raises(ValueError, match="monotonically"):
        validate_thresholds(bad_guide)

    bad_white = copy.deepcopy(payload)
    del bad_white["white_thresholds"]
    with pytest.raises(ValueError, match="white_thresholds"):
        validate_thresholds(bad_white)

    bad_white_quota = copy.deepcopy(payload)
    bad_white_quota["white_thresholds"]["annual_quota"] = 42
    with pytest.raises(ValueError, match="annual_quota"):
        validate_thresholds(bad_white_quota)


def test_parse_rte_pp_xlsx(tmp_path: Path) -> None:
    wb = openpyxl.Workbook()
    ws = wb.active
    ws.append(["date", "stock_22", "stock_21", "stock_1"])
    ws.append(["2026-11-02", 61500.0, "Vidage", "Impossible"])
    xlsx_path = tmp_path / "pp.xlsx"
    wb.save(xlsx_path)

    parsed = parse_rte_pp_xlsx(xlsx_path)
    assert parsed["11-02"]["0"] == pytest.approx(61500.0)
    assert parsed["11-02"]["1"] == pytest.approx(VIDAGE_THRESHOLD_MW)
    assert parsed["11-02"]["21"] == pytest.approx(IMPOSSIBLE_THRESHOLD_MW)
    assert len(parsed) == 152


@pytest.mark.skipif(not DEFAULT_THRESHOLDS_PATH.exists(), reason="thresholds_2026_2027.json not yet generated")
def test_generated_thresholds_2026_2027_complete_and_valid() -> None:
    th = load_thresholds(DEFAULT_THRESHOLDS_PATH)
    assert len(th.base_thresholds_mw) == 152
    assert get_monthly_tunnel(th, 11) == (0, 3)
    assert get_monthly_tunnel(th, 12) == (6, 6)
    assert get_monthly_tunnel(th, 1) == (13, 19)
    assert get_monthly_tunnel(th, 2) == (20, 22)
    assert get_monthly_tunnel(th, 3) == (22, 22)

    for mm_dd in ALL_WINTER_MM_DD:
        for stock in range(23):
            val = compute_seuil_ajuste(th, mm_dd, stock)
            assert math.isfinite(val) and val > 0.0

    assert th.white_thresholds.annual_quota == 43
    assert th.white_thresholds.combined_quota == 65
    assert th.white_thresholds.coeff_a_mw == pytest.approx(92100.0)
    assert th.white_thresholds.coeff_b_mw_per_day == pytest.approx(225.0)
    assert th.white_thresholds.coeff_c_mw_per_stock == pytest.approx(375.0)


def test_compute_seuil_blanc_and_xlsx_parity() -> None:
    payload = _make_synthetic_thresholds_dict()
    validate_thresholds(payload)

    from predictempo.data.thresholds import WhiteThresholds

    wt = WhiteThresholds(**payload["white_thresholds"])
    # Nov 15 (j = 76) with 2 white and 0 red consumed -> s_rem = 63 -> 92100 - 225*76 - 375*63 = 51375
    assert compute_seuil_blanc(wt, date(2026, 11, 15), 63) == pytest.approx(51375.0)
    assert compute_seuil_blanc(wt, date(2026, 11, 15), 62) == pytest.approx(51750.0)
    assert compute_seuil_blanc(wt, date(2026, 11, 15), 0) == pytest.approx(IMPOSSIBLE_THRESHOLD_MW)
    with pytest.raises(ValueError, match="remaining_combined_stock"):
        compute_seuil_blanc(wt, date(2026, 11, 15), 66)

    xlsx_path = DEFAULT_RTE_RAW_DIR / WHITE_WORKBOOK_FILENAME
    if xlsx_path.exists():
        summary = validate_white_thresholds_against_xlsx(wt, xlsx_path)
        assert summary["mismatches"] == 0
        assert summary["dates_checked"] == 365
        assert summary["vidage_cells_checked"] == 65
