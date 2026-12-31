"""RTE 2026-2027 PP/Tempo threshold schema, validation, Bellman calibration, and evaluator."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from datetime import date, timedelta
import json
import math
from pathlib import Path
import shutil
import subprocess
from typing import Any

import numpy as np
import openpyxl

from predictempo.data.calendar_fr import (
    count_remaining_non_sundays_in_season,
    get_tempo_day_index,
    is_eligible_red_day,
    is_eligible_white_day,
)
from predictempo.data.download_rte_thresholds import DEFAULT_RTE_RAW_DIR
from predictempo.data.paths import REFERENCE_DIR

DEFAULT_THRESHOLDS_PATH = REFERENCE_DIR / "thresholds_2026_2027.json"

ANNUAL_QUOTA = 22
MAX_CONSECUTIVE_RED_DAYS = 5
WHITE_ANNUAL_QUOTA = 43
COMBINED_WHITE_RED_QUOTA = 65
WHITE_COEFF_A_MW = 92100.0
WHITE_COEFF_B_MW_PER_DAY = 225.0
WHITE_COEFF_C_MW_PER_STOCK = 375.0
WHITE_EXCLUDED_WEEKDAY = 6
WHITE_SEASON_START_MM_DD = "09-01"
WHITE_WORKBOOK_FILENAME = "tableauseuils_tempoblanc_2627.xlsx"

DEFAULT_WHITE_THRESHOLDS_DICT: dict[str, Any] = {
    "source_workbook": WHITE_WORKBOOK_FILENAME,
    "annual_quota": WHITE_ANNUAL_QUOTA,
    "combined_quota": COMBINED_WHITE_RED_QUOTA,
    "season_start_mm_dd": WHITE_SEASON_START_MM_DD,
    "excluded_weekday": WHITE_EXCLUDED_WEEKDAY,
    "coeff_a_mw": WHITE_COEFF_A_MW,
    "coeff_b_mw_per_day": WHITE_COEFF_B_MW_PER_DAY,
    "coeff_c_mw_per_stock": WHITE_COEFF_C_MW_PER_STOCK,
}
EXCLUDED_MM_DD = ["12-24", "12-31"]
MONTHLY_CUMULATIVE_TUNNELS: dict[str, list[int]] = {
    "11": [0, 3],
    "12": [6, 6],
    "01": [13, 19],
    "02": [20, 22],
    "03": [22, 22],
}
MONTHLY_GUIDE_TARGETS: dict[str, float] = {
    "11": 1.0,
    "12": 6.0,
    "01": 16.0,
    "02": 21.0,
    "03": 22.0,
}

# Ordered list of all 152 winter MM-DD keys (Nov 1 - Mar 31, including Feb 29)
def _all_winter_mm_dd() -> tuple[str, ...]:
    cur = date(2023, 11, 1)
    end = date(2024, 3, 31)
    out: list[str] = []
    while cur <= end:
        out.append(cur.strftime("%m-%d"))
        cur += timedelta(days=1)
    return tuple(out)


ALL_WINTER_MM_DD: tuple[str, ...] = _all_winter_mm_dd()
VALID_STOCK_KEYS: tuple[str, ...] = tuple(str(s) for s in range(ANNUAL_QUOTA + 1))

IMPOSSIBLE_THRESHOLD_MW = 999999.0
VIDAGE_THRESHOLD_MW = 1000.0


@dataclass(frozen=True)
class WhiteThresholds:
    """Validated RTE 2026-2027 White-day linear threshold parameters."""

    source_workbook: str
    annual_quota: int
    combined_quota: int
    season_start_mm_dd: str
    excluded_weekday: int
    coeff_a_mw: float
    coeff_b_mw_per_day: float
    coeff_c_mw_per_stock: float


@dataclass(frozen=True)
class RteThresholds:
    """Loaded and validated RTE 2026-2027 threshold configuration."""

    season: str
    annual_quota: int
    max_consecutive_red_days: int
    excluded_mm_dd: tuple[str, ...]
    monthly_cumulative_tunnels: dict[str, tuple[int, int]]
    guide_curve: dict[str, float]
    spring_params: dict[str, float]
    j2_margin_multiplier: float
    base_thresholds_mw: dict[str, dict[str, float]]
    white_thresholds: WhiteThresholds
    raw: dict[str, Any]


def _to_mm_dd(day_or_mmdd: date | str) -> str:
    if isinstance(day_or_mmdd, date):
        return day_or_mmdd.strftime("%m-%d")
    if len(day_or_mmdd) == 10 and day_or_mmdd[4] == "-":
        return day_or_mmdd[5:10]
    return day_or_mmdd


def validate_thresholds(data: dict[str, Any]) -> None:
    """Validate RTE 2026-2027 thresholds JSON against all schema and domain invariants."""
    if not isinstance(data, dict):
        raise ValueError("thresholds payload must be a JSON object")

    if data.get("annual_quota") != ANNUAL_QUOTA:
        raise ValueError(f"annual_quota must be {ANNUAL_QUOTA}, got {data.get('annual_quota')!r}")
    if data.get("max_consecutive_red_days") != MAX_CONSECUTIVE_RED_DAYS:
        raise ValueError(
            f"max_consecutive_red_days must be {MAX_CONSECUTIVE_RED_DAYS}, got {data.get('max_consecutive_red_days')!r}"
        )

    excluded = data.get("excluded_mm_dd", [])
    for req in EXCLUDED_MM_DD:
        if req not in excluded:
            raise ValueError(f"excluded_mm_dd must include {req!r}")

    tunnels = data.get("monthly_cumulative_tunnels")
    if tunnels != MONTHLY_CUMULATIVE_TUNNELS:
        raise ValueError(
            f"monthly_cumulative_tunnels must equal {MONTHLY_CUMULATIVE_TUNNELS}, got {tunnels!r}"
        )

    guide = data.get("guide_curve")
    if not isinstance(guide, dict):
        raise ValueError("guide_curve must be an object")
    missing_guide = [k for k in ALL_WINTER_MM_DD if k not in guide]
    if missing_guide:
        raise ValueError(f"guide_curve missing {len(missing_guide)} dates, e.g. {missing_guide[:3]}")

    prev = -1.0
    for mm_dd in ALL_WINTER_MM_DD:
        val = guide[mm_dd]
        if not isinstance(val, (int, float)) or not math.isfinite(val):
            raise ValueError(f"guide_curve[{mm_dd!r}] is not finite: {val!r}")
        if val < 0.0 or val > ANNUAL_QUOTA:
            raise ValueError(f"guide_curve[{mm_dd!r}] out of [0, 22]: {val!r}")
        if val < prev - 1e-9:
            raise ValueError(f"guide_curve is not monotonically non-decreasing at {mm_dd}: {val} < {prev}")
        prev = float(val)

    if not math.isclose(float(guide["11-01"]), 0.0, abs_tol=1e-6):
        raise ValueError(f"guide_curve['11-01'] must be 0.0, got {guide['11-01']}")
    for month_end, target in [("11-30", 1.0), ("12-31", 6.0), ("01-31", 16.0), ("02-28", 21.0), ("03-31", 22.0)]:
        if not math.isclose(float(guide[month_end]), target, abs_tol=1e-6):
            raise ValueError(f"guide_curve[{month_end!r}] must be {target}, got {guide[month_end]}")

    spring = data.get("spring_params")
    if not isinstance(spring, dict):
        raise ValueError("spring_params must be an object")
    for key in ("lambda_1", "lambda_2", "min_multiplier", "max_multiplier"):
        val = spring.get(key)
        if not isinstance(val, (int, float)) or not math.isfinite(val):
            raise ValueError(f"spring_params[{key!r}] must be finite, got {val!r}")
    if spring["lambda_1"] < 0 or spring["lambda_2"] < 0:
        raise ValueError("spring_params lambda_1 and lambda_2 must be non-negative")
    if not (0.0 < spring["min_multiplier"] <= 1.0 <= spring["max_multiplier"]):
        raise ValueError("spring_params multipliers must satisfy 0 < min_multiplier <= 1.0 <= max_multiplier")

    matrix = data.get("base_thresholds_mw")
    if not isinstance(matrix, dict):
        raise ValueError("base_thresholds_mw must be an object")
    missing_dates = [k for k in ALL_WINTER_MM_DD if k not in matrix]
    if missing_dates:
        raise ValueError(f"base_thresholds_mw missing {len(missing_dates)} dates, e.g. {missing_dates[:3]}")

    for mm_dd in ALL_WINTER_MM_DD:
        row = matrix[mm_dd]
        if not isinstance(row, dict):
            raise ValueError(f"base_thresholds_mw[{mm_dd!r}] must be an object")
        for stock_key in VALID_STOCK_KEYS:
            if stock_key not in row:
                raise ValueError(f"base_thresholds_mw[{mm_dd!r}] missing stock {stock_key!r}")
            mw = row[stock_key]
            if not isinstance(mw, (int, float)) or not math.isfinite(mw) or mw <= 0.0:
                raise ValueError(f"base_thresholds_mw[{mm_dd!r}][{stock_key!r}] must be > 0 and finite, got {mw!r}")

    wt = data.get("white_thresholds")
    if not isinstance(wt, dict):
        raise ValueError("white_thresholds must be an object")
    wb_name = wt.get("source_workbook")
    if not isinstance(wb_name, str) or not wb_name.strip():
        raise ValueError(f"white_thresholds.source_workbook must be a non-empty string, got {wb_name!r}")
    w_quota = wt.get("annual_quota")
    if not isinstance(w_quota, int) or isinstance(w_quota, bool) or w_quota != WHITE_ANNUAL_QUOTA:
        raise ValueError(f"white_thresholds.annual_quota must be {WHITE_ANNUAL_QUOTA}, got {w_quota!r}")
    c_quota = wt.get("combined_quota")
    if (
        not isinstance(c_quota, int)
        or isinstance(c_quota, bool)
        or c_quota != COMBINED_WHITE_RED_QUOTA
        or c_quota != w_quota + ANNUAL_QUOTA
    ):
        raise ValueError(
            f"white_thresholds.combined_quota must be {COMBINED_WHITE_RED_QUOTA}, got {c_quota!r}"
        )
    if wt.get("season_start_mm_dd") != WHITE_SEASON_START_MM_DD:
        raise ValueError(
            f"white_thresholds.season_start_mm_dd must be {WHITE_SEASON_START_MM_DD!r}, got {wt.get('season_start_mm_dd')!r}"
        )
    ex_wd = wt.get("excluded_weekday")
    if not isinstance(ex_wd, int) or isinstance(ex_wd, bool) or ex_wd != WHITE_EXCLUDED_WEEKDAY:
        raise ValueError(f"white_thresholds.excluded_weekday must be {WHITE_EXCLUDED_WEEKDAY}, got {ex_wd!r}")
    for key in ("coeff_a_mw", "coeff_b_mw_per_day", "coeff_c_mw_per_stock"):
        val = wt.get(key)
        if not isinstance(val, (int, float)) or isinstance(val, bool) or not math.isfinite(val) or val <= 0.0:
            raise ValueError(f"white_thresholds.{key} must be > 0 and finite, got {val!r}")


def load_thresholds(path: Path | str = DEFAULT_THRESHOLDS_PATH) -> RteThresholds:
    """Load and validate RTE 2026-2027 threshold JSON."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    validate_thresholds(data)
    wt_raw = data["white_thresholds"]
    white_thresholds = WhiteThresholds(
        source_workbook=str(wt_raw["source_workbook"]),
        annual_quota=int(wt_raw["annual_quota"]),
        combined_quota=int(wt_raw["combined_quota"]),
        season_start_mm_dd=str(wt_raw["season_start_mm_dd"]),
        excluded_weekday=int(wt_raw["excluded_weekday"]),
        coeff_a_mw=float(wt_raw["coeff_a_mw"]),
        coeff_b_mw_per_day=float(wt_raw["coeff_b_mw_per_day"]),
        coeff_c_mw_per_stock=float(wt_raw["coeff_c_mw_per_stock"]),
    )
    return RteThresholds(
        season=str(data["season"]),
        annual_quota=int(data["annual_quota"]),
        max_consecutive_red_days=int(data["max_consecutive_red_days"]),
        excluded_mm_dd=tuple(data["excluded_mm_dd"]),
        monthly_cumulative_tunnels={
            m: (int(bounds[0]), int(bounds[1]))
            for m, bounds in data["monthly_cumulative_tunnels"].items()
        },
        guide_curve={k: float(v) for k, v in data["guide_curve"].items()},
        spring_params={k: float(v) for k, v in data["spring_params"].items()},
        j2_margin_multiplier=float(data.get("j2_margin_multiplier", 1.03)),
        base_thresholds_mw={
            mm_dd: {s: float(mw) for s, mw in row.items()}
            for mm_dd, row in data["base_thresholds_mw"].items()
        },
        white_thresholds=white_thresholds,
        raw=data,
    )


def get_monthly_tunnel(thresholds: RteThresholds, month: int) -> tuple[int, int]:
    """Return (min_cumul, max_cumul) red days for winter month 11, 12, 1, 2, or 3."""
    key = f"{month:02d}"
    if key not in thresholds.monthly_cumulative_tunnels:
        raise KeyError(f"Month {month} is not a winter Tempo month (11, 12, 1, 2, 3)")
    return thresholds.monthly_cumulative_tunnels[key]


def compute_seuil_ajuste(
    thresholds: RteThresholds,
    day_or_mmdd: date | str,
    consumed_stock: int,
) -> float:
    """Evaluate RTE 2026-2027 spring-adjusted MW threshold `seuil_ajuste(j, s)`."""
    if not (0 <= consumed_stock <= thresholds.annual_quota):
        raise ValueError(f"consumed_stock must be in 0..{thresholds.annual_quota}, got {consumed_stock}")
    mm_dd = _to_mm_dd(day_or_mmdd)
    base_mw = thresholds.base_thresholds_mw[mm_dd][str(consumed_stock)]
    s_guide = thresholds.guide_curve[mm_dd]
    delta_s = float(consumed_stock) - s_guide
    sign = 1.0 if delta_s > 0 else (-1.0 if delta_s < 0 else 0.0)
    lam1 = thresholds.spring_params["lambda_1"]
    lam2 = thresholds.spring_params["lambda_2"]
    mult = 1.0 + lam1 * delta_s + lam2 * sign * (delta_s ** 2)
    mult = max(thresholds.spring_params["min_multiplier"], min(thresholds.spring_params["max_multiplier"], mult))
    return float(base_mw * mult)


def compute_seuil_blanc(
    thresholds: RteThresholds | WhiteThresholds,
    day_or_index: date | str | int,
    remaining_combined_stock: int,
) -> float:
    """Evaluate RTE 2026-2027 White-day linear threshold `A - B * j - C * s_rem`."""
    wt = thresholds.white_thresholds if isinstance(thresholds, RteThresholds) else thresholds
    if not (0 <= remaining_combined_stock <= wt.combined_quota):
        raise ValueError(
            f"remaining_combined_stock must be in 0..{wt.combined_quota}, got {remaining_combined_stock}"
        )
    if remaining_combined_stock == 0:
        return IMPOSSIBLE_THRESHOLD_MW
    j = day_or_index if isinstance(day_or_index, int) else get_tempo_day_index(day_or_index)
    return float(wt.coeff_a_mw - wt.coeff_b_mw_per_day * j - wt.coeff_c_mw_per_stock * remaining_combined_stock)


def validate_white_thresholds_against_xlsx(
    white_cfg: dict[str, Any] | WhiteThresholds,
    xlsx_path: Path | str,
) -> dict[str, int]:
    """Validate linear White threshold parameters against every cell of `tableauseuils_tempoblanc_2627.xlsx`."""
    if isinstance(white_cfg, WhiteThresholds):
        a = white_cfg.coeff_a_mw
        b = white_cfg.coeff_b_mw_per_day
        c = white_cfg.coeff_c_mw_per_stock
        combined_quota = white_cfg.combined_quota
    else:
        a = float(white_cfg["coeff_a_mw"])
        b = float(white_cfg["coeff_b_mw_per_day"])
        c = float(white_cfg["coeff_c_mw_per_stock"])
        combined_quota = int(white_cfg["combined_quota"])

    wb = openpyxl.load_workbook(xlsx_path, data_only=True)
    if "coefficients_seuils" in wb.sheetnames:
        ws_coeff = wb["coefficients_seuils"]
        coeff_map: dict[str, float] = {}
        for row in ws_coeff.iter_rows(min_row=2, values_only=True):
            if row[0] is not None and row[1] is not None:
                coeff_map[str(row[0]).strip()] = float(row[1])
        if coeff_map.get("A") != a or coeff_map.get("B") != b or coeff_map.get("C") != c:
            raise ValueError(
                f"coefficients_seuils mismatch: workbook={coeff_map}, config=({a}, {b}, {c})"
            )

    ws = wb["TableauSeuilsBlanc"] if "TableauSeuilsBlanc" in wb.sheetnames else wb.active
    rows = list(ws.iter_rows(values_only=True))
    if len(rows) != 366:
        raise ValueError(f"Expected 366 rows (1 header + 365 dates) in {xlsx_path}, got {len(rows)}")

    header = [str(col).strip() if col is not None else "" for col in rows[0]]
    stock_cols: list[tuple[int, int]] = []
    for col_idx, name in enumerate(header[1:], start=1):
        if not name.lower().startswith("stock_"):
            raise ValueError(f"Unexpected column header {name!r} in {xlsx_path}")
        stock_cols.append((col_idx, int(name.split("_", 1)[1])))
    if len(stock_cols) != combined_quota:
        raise ValueError(f"Expected {combined_quota} stock columns, got {len(stock_cols)}")

    numeric_checked = 0
    vidage_checked = 0
    impossible_checked = 0
    elapsed_non_sundays = 0

    for row in rows[1:]:
        raw_date = row[0]
        d = raw_date.date() if hasattr(raw_date, "date") else date.fromisoformat(str(raw_date)[:10])
        j = get_tempo_day_index(d)
        eligible = is_eligible_white_day(d)
        rem_ns = count_remaining_non_sundays_in_season(d, inclusive=True)

        for col_idx, s_rem in stock_cols:
            val = row[col_idx]
            if isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(val):
                if not eligible:
                    raise ValueError(f"Numeric threshold on ineligible Sunday {d} stock_{s_rem}: {val}")
                expected = a - b * j - c * s_rem
                if not math.isclose(float(val), expected, abs_tol=1e-6):
                    raise ValueError(
                        f"White threshold mismatch on {d} (j={j}) stock_{s_rem}: "
                        f"xlsx={val}, formula={expected}"
                    )
                numeric_checked += 1
            elif isinstance(val, str) and val.strip().lower() == "vidage":
                if not eligible or rem_ns != s_rem:
                    raise ValueError(
                        f"Unexpected Vidage on {d} stock_{s_rem} (eligible={eligible}, rem_ns={rem_ns})"
                    )
                vidage_checked += 1
            elif isinstance(val, str) and val.strip().lower() == "impossible":
                consumed = combined_quota - s_rem
                if eligible and s_rem <= rem_ns and consumed <= elapsed_non_sundays:
                    raise ValueError(
                        f"Unexpected Impossible on {d} stock_{s_rem} (rem_ns={rem_ns}, elapsed_ns={elapsed_non_sundays})"
                    )
                impossible_checked += 1
            else:
                raise ValueError(f"Unrecognized cell value on {d} stock_{s_rem}: {val!r}")

        if eligible:
            elapsed_non_sundays += 1

    return {
        "dates_checked": len(rows) - 1,
        "numeric_cells_checked": numeric_checked,
        "vidage_cells_checked": vidage_checked,
        "impossible_cells_checked": impossible_checked,
        "mismatches": 0,
    }


def _build_daily_guide_curve_2026_2027() -> dict[str, float]:
    """Build monotonic daily guide curve (Nov 1 - Mar 31 including Feb 29)."""
    month_specs = [
        (2026, 11, 0.0, 1.0),
        (2026, 12, 1.0, 6.0),
        (2027, 1, 6.0, 16.0),
        (2027, 2, 16.0, 21.0),
        (2027, 3, 21.0, 22.0),
    ]
    curve: dict[str, float] = {}
    for year, month, start_val, end_val in month_specs:
        days: list[date] = []
        d = date(year, month, 1)
        while d.month == month:
            days.append(d)
            d += timedelta(days=1)

        elig_indices = [i for i, day in enumerate(days) if is_eligible_red_day(day)]
        n_elig = len(elig_indices)
        cur_val = start_val
        elig_seen = 0
        for idx, day in enumerate(days):
            if idx == 0 and month == 11:
                curve["11-01"] = 0.0
                if is_eligible_red_day(day):
                    elig_seen += 1
                continue
            if is_eligible_red_day(day):
                elig_seen += 1
                cur_val = start_val + (end_val - start_val) * (elig_seen / n_elig)
            curve[day.strftime("%m-%d")] = round(cur_val, 4)
        # Ensure month-end target is exact even if last day is non-eligible
        curve[days[-1].strftime("%m-%d")] = round(end_val, 4)

    curve["02-29"] = curve["02-28"]
    return {mm_dd: curve[mm_dd] for mm_dd in ALL_WINTER_MM_DD}


def _seasonal_residual_load_mean_mw(d: date) -> float:
    """Smooth seasonal French winter peak residual load profile (MW) for Bellman DP calibration."""
    # Day-of-winter 0 (Nov 1) .. 150 (Mar 31)
    start = date(2026, 11, 1)
    t = (d - start).days
    # Peak around mid-January (t ~ 75, ~68 GW), ~58 GW early Nov, ~54 GW late Mar
    return 56500.0 + 11500.0 * math.exp(-0.5 * ((t - 75.0) / 36.0) ** 2)


def _calibrate_bellman_thresholds_2026_2027() -> dict[str, dict[str, float]]:
    """Compute RTE-aligned base MW thresholds via Bellman dynamic programming (Section 4.1)."""
    rng = np.random.default_rng(20261101)
    n_scenarios = 200
    sigma_mw = 6500.0

    # Collect all 2026-2027 winter dates & eligible workdays
    all_days: list[date] = []
    d = date(2026, 11, 1)
    while d <= date(2027, 3, 31):
        all_days.append(d)
        d += timedelta(days=1)

    elig_days = [day for day in all_days if is_eligible_red_day(day)]
    n_elig = len(elig_days)

    # Identify last eligible workday index for each winter month
    last_elig_idx_of_month: dict[int, int] = {}
    for idx, day in enumerate(elig_days):
        last_elig_idx_of_month[day.month] = idx

    # Pre-sample 200 climatic scenarios per eligible day
    scenarios = np.zeros((n_elig, n_scenarios), dtype=np.float64)
    for idx, day in enumerate(elig_days):
        mu = _seasonal_residual_load_mean_mw(day)
        scenarios[idx] = np.clip(rng.normal(mu, sigma_mw, size=n_scenarios), 35000.0, 95000.0)

    # Backward Bellman DP: V[s] = expected future residual load sum from next step onward
    neg_inf = -1e15
    v_next = np.full(ANNUAL_QUOTA + 1, neg_inf, dtype=np.float64)
    v_next[ANNUAL_QUOTA] = 0.0  # Must end March with exactly 22 red days

    elig_thresholds: dict[date, dict[str, float]] = {}

    for idx in range(n_elig - 1, -1, -1):
        day = elig_days[idx]
        x_scen = scenarios[idx]
        v_curr = np.full(ANNUAL_QUOTA + 1, neg_inf, dtype=np.float64)
        day_row: dict[str, float] = {}

        # Check if this day is the last eligible workday of its month -> enforce month-end tunnel
        is_month_end = idx == last_elig_idx_of_month[day.month]
        min_m, max_m = MONTHLY_CUMULATIVE_TUNNELS[f"{day.month:02d}"]

        for s in range(ANNUAL_QUOTA + 1):
            # Transition if we DO NOT draw (new_s = s) vs DO draw (new_s = s + 1)
            val_no = v_next[s]
            val_yes = v_next[s + 1] if s < ANNUAL_QUOTA else neg_inf

            if is_month_end:
                if not (min_m <= s <= max_m):
                    val_no = neg_inf
                if s < ANNUAL_QUOTA and not (min_m <= (s + 1) <= max_m):
                    val_yes = neg_inf

            feasible_no = val_no > neg_inf / 2
            feasible_yes = val_yes > neg_inf / 2

            if not feasible_no and not feasible_yes:
                v_curr[s] = neg_inf
                day_row[str(s)] = IMPOSSIBLE_THRESHOLD_MW
            elif not feasible_yes:
                # Forbidden to draw (e.g. quota exhausted or at month max)
                v_curr[s] = val_no
                day_row[str(s)] = IMPOSSIBLE_THRESHOLD_MW
            elif not feasible_no:
                # Forced draw (*apurement forcé*)
                v_curr[s] = float(np.mean(x_scen)) + val_yes
                day_row[str(s)] = VIDAGE_THRESHOLD_MW
            else:
                diff = val_no - val_yes
                threshold_mw = max(VIDAGE_THRESHOLD_MW, float(diff))
                day_row[str(s)] = round(threshold_mw, 1)
                v_curr[s] = float(np.mean(np.maximum(val_no, x_scen + val_yes)))

        elig_thresholds[day] = day_row
        v_next = v_curr

    # Map every MM-DD in Nov 1 .. Mar 31 (including weekends/holidays/Feb 29)
    matrix: dict[str, dict[str, float]] = {}
    for day in all_days:
        if day in elig_thresholds:
            matrix[day.strftime("%m-%d")] = elig_thresholds[day]
        else:
            # Find nearest eligible day (preferring next, else previous)
            nearest = min(elig_days, key=lambda ed: (abs((ed - day).days), 0 if ed >= day else 1))
            matrix[day.strftime("%m-%d")] = dict(elig_thresholds[nearest])

    matrix["02-29"] = dict(matrix["02-28"])
    return {mm_dd: matrix[mm_dd] for mm_dd in ALL_WINTER_MM_DD}


def parse_rte_pp_xlsx(xlsx_path: Path | str, annual_quota: int = ANNUAL_QUOTA) -> dict[str, dict[str, float]]:
    """Parse an official RTE Portail Services PP threshold XLSX into `base_thresholds_mw`."""
    wb = openpyxl.load_workbook(xlsx_path, data_only=True)
    ws = wb.active
    rows = list(ws.iter_rows(values_only=True))
    if not rows:
        raise ValueError(f"Empty XLSX file: {xlsx_path}")

    header = [str(c).strip() if c is not None else "" for c in rows[0]]
    stock_cols: dict[int, int] = {}
    for col_idx, name in enumerate(header):
        if name.lower().startswith("stock_"):
            rem_stock = int(name.split("_", 1)[1])
            consumed = annual_quota - rem_stock
            if 0 <= consumed <= annual_quota:
                stock_cols[consumed] = col_idx

    if not stock_cols:
        raise ValueError(f"Could not find 'stock_*' columns in {xlsx_path}")

    parsed: dict[str, dict[str, float]] = {}
    for row in rows[1:]:
        raw_date = row[0]
        if raw_date is None:
            continue
        if isinstance(raw_date, date):
            mm_dd = raw_date.strftime("%m-%d")
        else:
            mm_dd = str(raw_date).strip()[5:10]
        if mm_dd not in ALL_WINTER_MM_DD:
            continue
        entry: dict[str, float] = {str(annual_quota): IMPOSSIBLE_THRESHOLD_MW}
        for consumed, col_idx in stock_cols.items():
            val = row[col_idx]
            if isinstance(val, (int, float)) and math.isfinite(val):
                entry[str(consumed)] = float(val)
            elif str(val).strip().lower() == "vidage":
                entry[str(consumed)] = VIDAGE_THRESHOLD_MW
            else:
                entry[str(consumed)] = IMPOSSIBLE_THRESHOLD_MW
        for s in range(annual_quota + 1):
            entry.setdefault(str(s), IMPOSSIBLE_THRESHOLD_MW)
        parsed[mm_dd] = entry

    # Fill any non-eligible missing MM-DD from nearest populated MM-DD
    available = [k for k in ALL_WINTER_MM_DD if k in parsed]
    if not available:
        raise ValueError(f"No winter rows parsed from {xlsx_path}")
    for idx, mm_dd in enumerate(ALL_WINTER_MM_DD):
        if mm_dd not in parsed:
            nearest = min(available, key=lambda k: abs(ALL_WINTER_MM_DD.index(k) - idx))
            parsed[mm_dd] = dict(parsed[nearest])
    return {mm_dd: parsed[mm_dd] for mm_dd in ALL_WINTER_MM_DD}


def _verify_raw_rte_pdfs(raw_rte_dir: Path) -> list[str]:
    required_files = [
        "note_design_pp_new-mkp_vpublication-2026-09-16.pdf",
        "methode_selection_couleurtempo_2026-11-18.pdf",
        "261021_2026-189_algorithme_de_tirage_jours_Tempo.pdf",
    ]
    for name in required_files:
        p = raw_rte_dir / name
        if not p.exists() or p.stat().st_size == 0:
            raise FileNotFoundError(
                f"Missing RTE/CRE raw file {p}. Run `uv run predictempo-download-rte` first."
            )

    if shutil.which("pdftotext"):
        pp_pdf = raw_rte_dir / "note_design_pp_new-mkp_vpublication-2026-09-16.pdf"
        res = subprocess.run(["pdftotext", str(pp_pdf), "-"], capture_output=True, text=True, check=True)
        txt = res.stdout
        if "courbe guide" not in txt.lower() or "bellman" not in txt.lower():
            raise ValueError(f"Unexpected content in {pp_pdf}")
    return required_files


def build_thresholds_2026_2027(
    raw_rte_dir: Path | str = DEFAULT_RTE_RAW_DIR,
    output_path: Path | str = DEFAULT_THRESHOLDS_PATH,
    rte_xlsx_path: Path | str | None = None,
) -> dict[str, Any]:
    """Generate and validate `data/reference/thresholds_2026_2027.json`."""
    raw_dir = Path(raw_rte_dir)
    source_docs = _verify_raw_rte_pdfs(raw_dir)

    candidate_xlsx = Path(rte_xlsx_path) if rte_xlsx_path else (raw_dir / "tableauseuils_pp_2627.xlsx")
    if candidate_xlsx.exists():
        base_thresholds_mw = parse_rte_pp_xlsx(candidate_xlsx)
        source_mode = "official_rte_pp_xlsx"
    else:
        base_thresholds_mw = _calibrate_bellman_thresholds_2026_2027()
        source_mode = "bellman_calibrated_from_rte_method"

    white_xlsx = raw_dir / WHITE_WORKBOOK_FILENAME
    if not white_xlsx.exists() or white_xlsx.stat().st_size == 0:
        raise FileNotFoundError(
            f"Missing RTE White workbook {white_xlsx}. Run `uv run predictempo-download-rte` first."
        )
    if WHITE_WORKBOOK_FILENAME not in source_docs:
        source_docs = [*source_docs, WHITE_WORKBOOK_FILENAME]
    validate_white_thresholds_against_xlsx(DEFAULT_WHITE_THRESHOLDS_DICT, white_xlsx)

    payload: dict[str, Any] = {
        "season": "2026-2027",
        "source_mode": source_mode,
        "source_documents": source_docs,
        "annual_quota": ANNUAL_QUOTA,
        "max_consecutive_red_days": MAX_CONSECUTIVE_RED_DAYS,
        "excluded_mm_dd": EXCLUDED_MM_DD,
        "monthly_cumulative_tunnels": MONTHLY_CUMULATIVE_TUNNELS,
        "monthly_guide_targets": MONTHLY_GUIDE_TARGETS,
        "spring_params": {
            "lambda_1": 0.035,
            "lambda_2": 0.008,
            "min_multiplier": 0.5,
            "max_multiplier": 1.6,
        },
        "j2_margin_multiplier": 1.03,
        "guide_curve": _build_daily_guide_curve_2026_2027(),
        "base_thresholds_mw": base_thresholds_mw,
        "white_thresholds": dict(DEFAULT_WHITE_THRESHOLDS_DICT),
    }

    validate_thresholds(payload)
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return payload


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Build and validate RTE 2026-2027 thresholds JSON.")
    parser.add_argument("--raw-dir", type=Path, default=DEFAULT_RTE_RAW_DIR)
    parser.add_argument("--output", type=Path, default=DEFAULT_THRESHOLDS_PATH)
    parser.add_argument("--rte-xlsx", type=Path, default=None, help="Optional official RTE PP XLSX file.")
    parser.add_argument("--validate-only", action="store_true", help="Only validate existing JSON.")
    args = parser.parse_args(argv)

    if args.validate_only:
        thresholds = load_thresholds(args.output)
        print(f"Validated {args.output} (season={thresholds.season}, dates={len(thresholds.base_thresholds_mw)})")
        return

    payload = build_thresholds_2026_2027(
        raw_rte_dir=args.raw_dir,
        output_path=args.output,
        rte_xlsx_path=args.rte_xlsx,
    )
    print(f"Generated & validated {args.output} (mode={payload['source_mode']}, dates={len(payload['base_thresholds_mw'])})")


if __name__ == "__main__":
    main()
