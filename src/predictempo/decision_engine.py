"""Reference Python RTE 2026 rule engine, AR(1) Monte Carlo simulator, and counterfactual replay."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from datetime import date, datetime, timedelta
import json
import math
from pathlib import Path
from typing import Any, Sequence

import pandas as pd

from predictempo.data.calendar_fr import (
    count_remaining_eligible_days_in_month,
    is_eligible_red_day,
)
from predictempo.data.paths import REFERENCE_DIR
from predictempo.data.thresholds import (
    RteThresholds,
    compute_seuil_ajuste,
    get_monthly_tunnel,
    load_thresholds,
)

MASK32 = 0xFFFFFFFF
DEFAULT_GOLDEN_VECTORS_PATH = REFERENCE_DIR / "mc_golden_vectors.json"


class Mulberry32:
    """Deterministic 32-bit PRNG matching TypeScript `Math.imul` / `>>> 0` bit-for-bit."""

    def __init__(self, seed: int) -> None:
        self._state = int(seed) & MASK32

    def next_float(self) -> float:
        self._state = (self._state + 0x6D2B79F5) & MASK32
        t = self._state
        t = ((t ^ (t >> 15)) * (t | 1)) & MASK32
        t = (t ^ ((t + (((t ^ (t >> 7)) * (t | 61)) & MASK32)) & MASK32)) & MASK32
        return ((t ^ (t >> 14)) & MASK32) / 4294967296.0


def next_standard_normal(rng: Mulberry32) -> float:
    """Box-Muller standard normal sample matching TypeScript implementation."""
    u1 = rng.next_float()
    if u1 < 1e-12:
        u1 = 1e-12
    u2 = rng.next_float()
    return math.sqrt(-2.0 * math.log(u1)) * math.cos(2.0 * math.pi * u2)


def _to_date(value: date | datetime | str) -> date:
    if isinstance(value, datetime):
        return value.date()
    if isinstance(value, date):
        return value
    return date.fromisoformat(str(value))


@dataclass(frozen=True)
class StepDecision:
    is_red: bool
    next_stock: int
    next_streak: int
    adjusted_threshold_mw: float | None
    reason: str


@dataclass(frozen=True)
class MonteCarloResult:
    dates: list[str]
    probabilities: list[float]
    predicted_peaks_mw: list[float]
    adjusted_thresholds_mw: list[float | None]


def evaluate_single_day_rte_2026(
    target_date: date | str,
    load_mw: float,
    season_stock: int,
    consecutive_red_days: int,
    thresholds: RteThresholds,
    known_color: str | None = None,
) -> StepDecision:
    """Evaluate Layer 0 regulatory constraints and RTE 2026-2027 adjusted MW threshold for 1 day."""
    d = _to_date(target_date)

    if known_color is not None and known_color.upper() != "UNKNOWN":
        is_red = known_color.upper() == "RED"
        next_stock = season_stock + (1 if is_red else 0)
        next_streak = (consecutive_red_days + 1) if is_red else 0
        return StepDecision(
            is_red=is_red,
            next_stock=next_stock,
            next_streak=next_streak,
            adjusted_threshold_mw=None,
            reason="official_known",
        )

    if not is_eligible_red_day(d):
        return StepDecision(
            is_red=False,
            next_stock=season_stock,
            next_streak=0,
            adjusted_threshold_mw=None,
            reason="ineligible_date",
        )

    min_m, max_m = get_monthly_tunnel(thresholds, d.month)
    rem_elig = count_remaining_eligible_days_in_month(d, inclusive=True)

    if season_stock >= thresholds.annual_quota:
        return StepDecision(False, season_stock, 0, None, "annual_quota_exhausted")
    if season_stock >= max_m:
        return StepDecision(False, season_stock, 0, None, "monthly_max_reached")
    if consecutive_red_days >= thresholds.max_consecutive_red_days:
        return StepDecision(False, season_stock, 0, None, "streak_cap_reached")
    if season_stock + rem_elig <= min_m:
        return StepDecision(
            True,
            season_stock + 1,
            consecutive_red_days + 1,
            None,
            "forced_monthly_clearing",
        )

    seuil = compute_seuil_ajuste(thresholds, d, season_stock)
    is_red = float(load_mw) >= seuil
    return StepDecision(
        is_red=is_red,
        next_stock=season_stock + (1 if is_red else 0),
        next_streak=(consecutive_red_days + 1) if is_red else 0,
        adjusted_threshold_mw=seuil,
        reason="threshold",
    )


def simulate_red_day_probabilities(
    reference_date: date | str,
    predicted_peaks_mw: Sequence[float],
    season_stock: int,
    consecutive_red_days: int,
    thresholds: RteThresholds,
    sigma_by_horizon: Sequence[float],
    rho: float,
    n_trajectories: int = 1000,
    seed: int = 42,
    known_tomorrow_color: str | None = None,
) -> MonteCarloResult:
    """Run N-trajectory AR(1) Monte Carlo stock-aware simulation for J+1..J+H."""
    ref_d = _to_date(reference_date)
    horizon_count = len(predicted_peaks_mw)
    if horizon_count == 0 or len(sigma_by_horizon) != horizon_count:
        raise ValueError("predicted_peaks_mw and sigma_by_horizon must be non-empty and equal length")
    if not (0.0 <= rho < 1.0):
        raise ValueError(f"rho must satisfy 0 <= rho < 1, got {rho}")
    if n_trajectories < 1:
        raise ValueError(f"n_trajectories must be >= 1, got {n_trajectories}")
    if not (0 <= season_stock <= thresholds.annual_quota):
        raise ValueError(f"season_stock out of range: {season_stock}")

    target_dates = [ref_d + timedelta(days=h + 1) for h in range(horizon_count)]
    innov_scale = math.sqrt(1.0 - rho * rho)
    rng = Mulberry32(seed)
    red_counts = [0] * horizon_count

    # Precompute calendar & threshold lookups once per horizon (50x faster, bit-identical)
    is_elig: list[bool] = [is_eligible_red_day(d) for d in target_dates]
    min_m_list: list[int] = [0] * horizon_count
    max_m_list: list[int] = [0] * horizon_count
    rem_elig_list: list[int] = [0] * horizon_count
    seuil_table: list[list[float]] = [[] for _ in range(horizon_count)]
    annual_quota = thresholds.annual_quota
    max_streak = thresholds.max_consecutive_red_days

    for idx, d in enumerate(target_dates):
        if is_elig[idx]:
            min_m, max_m = get_monthly_tunnel(thresholds, d.month)
            min_m_list[idx] = min_m
            max_m_list[idx] = max_m
            rem_elig_list[idx] = count_remaining_eligible_days_in_month(d, inclusive=True)
            seuil_table[idx] = [
                compute_seuil_ajuste(thresholds, d, s) for s in range(annual_quota + 1)
            ]

    known_t1 = (
        known_tomorrow_color.upper()
        if known_tomorrow_color is not None and known_tomorrow_color.upper() != "UNKNOWN"
        else None
    )
    sigmas_f = [float(s) for s in sigma_by_horizon]
    peaks_f = [float(p) for p in predicted_peaks_mw]

    for _ in range(n_trajectories):
        sim_stock = int(season_stock)
        sim_streak = int(consecutive_red_days)
        z = 0.0
        for idx in range(horizon_count):
            # Always draw from PRNG for stream invariance across Python & TypeScript
            eps = next_standard_normal(rng)
            z = eps if idx == 0 else rho * z + innov_scale * eps
            sim_load = peaks_f[idx] + sigmas_f[idx] * z

            if idx == 0 and known_t1 is not None:
                is_red = known_t1 == "RED"
            elif not is_elig[idx]:
                is_red = False
            elif (
                sim_stock >= annual_quota
                or sim_stock >= max_m_list[idx]
                or sim_streak >= max_streak
            ):
                is_red = False
            elif sim_stock + rem_elig_list[idx] <= min_m_list[idx]:
                is_red = True
            else:
                is_red = sim_load >= seuil_table[idx][sim_stock]

            if is_red:
                red_counts[idx] += 1
                sim_stock += 1
                sim_streak += 1
            else:
                sim_streak = 0

    probabilities = [count / float(n_trajectories) for count in red_counts]
    adjusted_thresholds: list[float | None] = []
    for idx in range(horizon_count):
        if is_elig[idx] and season_stock < annual_quota:
            adjusted_thresholds.append(round(seuil_table[idx][season_stock], 2))
        else:
            adjusted_thresholds.append(None)

    return MonteCarloResult(
        dates=[d.isoformat() for d in target_dates],
        probabilities=probabilities,
        predicted_peaks_mw=[float(x) for x in predicted_peaks_mw],
        adjusted_thresholds_mw=adjusted_thresholds,
    )


def replay_counterfactual_winter(
    season_df: pd.DataFrame,
    thresholds: RteThresholds,
    load_col: str = "peak_residual_load_mw",
) -> pd.DataFrame:
    """Replay deterministic RTE 2026 rules sequentially on a single winter's eCO2mix curve."""
    ordered = season_df.sort_values("date").copy()
    stock = 0
    streak = 0
    is_red_list: list[bool] = []
    stock_before_list: list[int] = []
    stock_after_list: list[int] = []
    streak_after_list: list[int] = []
    reason_list: list[str] = []

    for _, row in ordered.iterrows():
        stock_before_list.append(stock)
        decision = evaluate_single_day_rte_2026(
            target_date=str(row["date"]),
            load_mw=float(row[load_col]),
            season_stock=stock,
            consecutive_red_days=streak,
            thresholds=thresholds,
            known_color=None,
        )
        is_red_list.append(decision.is_red)
        stock = decision.next_stock
        streak = decision.next_streak
        stock_after_list.append(stock)
        streak_after_list.append(streak)
        reason_list.append(decision.reason)

    ordered["is_red_day_2026"] = is_red_list
    ordered["cf_stock_before"] = stock_before_list
    ordered["cf_stock_after"] = stock_after_list
    ordered["cf_streak_after"] = streak_after_list
    ordered["cf_reason"] = reason_list
    return ordered


def generate_counterfactual_labels(
    df: pd.DataFrame,
    thresholds: RteThresholds,
    load_col: str = "peak_residual_load_mw",
) -> pd.DataFrame:
    """Replay RTE 2026 rules across all winter seasons in `df`."""
    parts = [
        replay_counterfactual_winter(season_df, thresholds=thresholds, load_col=load_col)
        for _, season_df in df.groupby("winter_season", sort=True)
    ]
    return pd.concat(parts, ignore_index=True).sort_values("date").reset_index(drop=True)


def replay_counterfactual_detrended(
    df: pd.DataFrame,
    thresholds: RteThresholds,
    reference_seasons: tuple[str, ...] = ("2024-2025", "2025-2026"),
) -> pd.DataFrame:
    """Sensitivity replay shifting historical winters' eligible mean load to 2024-2026 scale."""
    elig_ref = df[df["is_eligible_red_day"].astype(bool) & df["winter_season"].isin(reference_seasons)]
    ref_mean = float(elig_ref["peak_residual_load_mw"].mean())

    work = df.copy()
    shifted_loads = work["peak_residual_load_mw"].to_numpy(dtype=float).copy()
    for season, g in work.groupby("winter_season"):
        elig_s = g[g["is_eligible_red_day"].astype(bool)]
        if elig_s.empty:
            continue
        delta = ref_mean - float(elig_s["peak_residual_load_mw"].mean())
        shifted_loads[g.index] += delta

    work["_detrended_load_mw"] = shifted_loads
    replayed = generate_counterfactual_labels(work, thresholds=thresholds, load_col="_detrended_load_mw")
    replayed = replayed.rename(columns={"is_red_day_2026": "is_red_day_2026_detrended"})
    return replayed.drop(columns=["_detrended_load_mw"])


def export_mc_golden_vectors(
    thresholds: RteThresholds | None = None,
    model_config_path: Path | str = REFERENCE_DIR / "model_config_v2.json",
    output_path: Path | str = DEFAULT_GOLDEN_VECTORS_PATH,
    n_trajectories: int = 1000,
) -> dict[str, Any]:
    """Export deterministic cross-language Monte Carlo parity fixtures for TypeScript tests."""
    th = thresholds if thresholds is not None else load_thresholds()
    cfg = json.loads(Path(model_config_path).read_text(encoding="utf-8"))
    sigmas = [float(cfg["sigma_mw_by_horizon"][str(h)]) for h in range(1, 6)]
    rho = float(cfg["ar1_rho"])

    rng_u = Mulberry32(42)
    first_5_uniforms = [rng_u.next_float() for _ in range(5)]
    rng_n = Mulberry32(42)
    first_5_normals = [next_standard_normal(rng_n) for _ in range(5)]

    case_specs: list[dict[str, Any]] = [
        {
            "id": "normal_cold_wave_jan",
            "description": "Mid-January cold wave with balanced stock (10/22)",
            "reference_date": "2027-01-10",
            "season_stock": 10,
            "consecutive_red_days": 0,
            "known_tomorrow_color": "UNKNOWN",
            "predicted_peaks_mw": [66000.0, 69500.0, 71000.0, 68000.0, 64000.0],
            "seed": 101,
        },
        {
            "id": "calendar_exclusions_dec24_dec25_weekend",
            "description": "Dec 24 (excluded), Dec 25 (Christmas), Dec 26-27 (weekend), Dec 28 (eligible)",
            "reference_date": "2026-12-23",
            "season_stock": 2,
            "consecutive_red_days": 0,
            "known_tomorrow_color": "UNKNOWN",
            "predicted_peaks_mw": [95000.0, 95000.0, 95000.0, 95000.0, 72000.0],
            "seed": 102,
        },
        {
            "id": "calendar_exclusions_dec31_jan01",
            "description": "Dec 31 (excluded), Jan 1 (public holiday), Jan 2-3 (weekend), Jan 4 (eligible)",
            "reference_date": "2026-12-30",
            "season_stock": 6,
            "consecutive_red_days": 1,
            "known_tomorrow_color": "UNKNOWN",
            "predicted_peaks_mw": [95000.0, 95000.0, 95000.0, 95000.0, 69000.0],
            "seed": 103,
        },
        {
            "id": "streak_cap_5_days",
            "description": "5 consecutive red days already active -> J+1 blocked (0.0), streak resets for J+2",
            "reference_date": "2027-01-10",
            "season_stock": 10,
            "consecutive_red_days": 5,
            "known_tomorrow_color": "UNKNOWN",
            "predicted_peaks_mw": [90000.0, 75000.0, 72000.0, 68000.0, 65000.0],
            "seed": 104,
        },
        {
            "id": "forced_eom_clearing_dec",
            "description": "Dec 28 ref with stock=4 (min Dec=6) -> Dec 29 & Dec 30 forced 1.0 even at 40 GW",
            "reference_date": "2026-12-28",
            "season_stock": 4,
            "consecutive_red_days": 0,
            "known_tomorrow_color": "UNKNOWN",
            "predicted_peaks_mw": [40000.0, 40000.0, 95000.0, 95000.0, 95000.0],
            "seed": 105,
        },
        {
            "id": "forced_eom_clearing_mar_with_easter_monday_2027",
            "description": "Mar 28 ref with stock=20 (min Mar=22): Mar 29 Easter Mon=0.0, Mar 30-31 forced 1.0",
            "reference_date": "2027-03-28",
            "season_stock": 20,
            "consecutive_red_days": 0,
            "known_tomorrow_color": "UNKNOWN",
            "predicted_peaks_mw": [95000.0, 38000.0, 38000.0, 95000.0, 95000.0],
            "seed": 106,
        },
        {
            "id": "stock_cannibalization_nov_ceiling",
            "description": "Only 1 red day remaining in Nov tunnel (stock=2, max=3) across 5 high-load days",
            "reference_date": "2026-11-22",
            "season_stock": 2,
            "consecutive_red_days": 0,
            "known_tomorrow_color": "UNKNOWN",
            "predicted_peaks_mw": [70000.0, 72000.0, 71000.0, 70500.0, 69000.0],
            "seed": 107,
        },
        {
            "id": "stock_cannibalization_annual_last_day",
            "description": "Only 1 annual red day remaining (stock=21/22) in Feb across 5 high-load days",
            "reference_date": "2027-02-07",
            "season_stock": 21,
            "consecutive_red_days": 0,
            "known_tomorrow_color": "UNKNOWN",
            "predicted_peaks_mw": [72000.0, 74000.0, 73000.0, 71000.0, 70000.0],
            "seed": 108,
        },
        {
            "id": "official_known_tomorrow_red",
            "description": "Official J+1=RED published at 11h -> P[0]=1.0, consumes 1 stock for J+2..J+5",
            "reference_date": "2027-01-17",
            "season_stock": 14,
            "consecutive_red_days": 2,
            "known_tomorrow_color": "RED",
            "predicted_peaks_mw": [55000.0, 71000.0, 72000.0, 73000.0, 70000.0],
            "seed": 109,
        },
        {
            "id": "official_known_tomorrow_blue",
            "description": "Official J+1=BLUE published at 11h -> P[0]=0.0 and resets streak to 0",
            "reference_date": "2027-01-17",
            "season_stock": 14,
            "consecutive_red_days": 4,
            "known_tomorrow_color": "BLUE",
            "predicted_peaks_mw": [85000.0, 71000.0, 72000.0, 73000.0, 70000.0],
            "seed": 110,
        },
        {
            "id": "quota_exhausted_22",
            "description": "Annual quota exhausted (stock=22) -> all horizons 0.0",
            "reference_date": "2027-02-14",
            "season_stock": 22,
            "consecutive_red_days": 0,
            "known_tomorrow_color": "UNKNOWN",
            "predicted_peaks_mw": [90000.0] * 5,
            "seed": 111,
        },
    ]

    cases: list[dict[str, Any]] = []
    for spec in case_specs:
        mc = simulate_red_day_probabilities(
            reference_date=spec["reference_date"],
            predicted_peaks_mw=spec["predicted_peaks_mw"],
            season_stock=spec["season_stock"],
            consecutive_red_days=spec["consecutive_red_days"],
            thresholds=th,
            sigma_by_horizon=sigmas,
            rho=rho,
            n_trajectories=n_trajectories,
            seed=spec["seed"],
            known_tomorrow_color=spec["known_tomorrow_color"],
        )
        cases.append(
            {
                "id": spec["id"],
                "description": spec["description"],
                "input": {
                    "reference_date": spec["reference_date"],
                    "season_stock": spec["season_stock"],
                    "consecutive_red_days": spec["consecutive_red_days"],
                    "known_tomorrow_color": spec["known_tomorrow_color"],
                    "predicted_peaks_mw": spec["predicted_peaks_mw"],
                    "sigma_by_horizon": sigmas,
                    "ar1_rho": rho,
                    "n_trajectories": n_trajectories,
                    "seed": spec["seed"],
                },
                "expected": {
                    "dates": mc.dates,
                    "probabilities": mc.probabilities,
                    "adjusted_thresholds_mw": mc.adjusted_thresholds_mw,
                },
            }
        )

    payload: dict[str, Any] = {
        "version": "2.0",
        "prng": "mulberry32",
        "normal_transform": "box_muller_cos",
        "default_n_trajectories": n_trajectories,
        "tolerance": 1e-6,
        "prng_sanity_check": {
            "seed": 42,
            "first_5_uniforms": first_5_uniforms,
            "first_5_normals": first_5_normals,
        },
        "cases": cases,
    }
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return payload


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Export deterministic Monte Carlo golden vectors.")
    parser.add_argument("--output", type=Path, default=DEFAULT_GOLDEN_VECTORS_PATH)
    parser.add_argument("--n-trajectories", type=int, default=1000)
    args = parser.parse_args(argv)

    payload = export_mc_golden_vectors(
        output_path=args.output,
        n_trajectories=args.n_trajectories,
    )
    print(f"Exported {len(payload['cases'])} golden MC vectors to {args.output}")


if __name__ == "__main__":
    main()
