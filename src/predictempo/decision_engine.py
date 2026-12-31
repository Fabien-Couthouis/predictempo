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
    count_remaining_non_sundays_in_season,
    get_tempo_day_index,
    is_eligible_red_day,
    is_eligible_white_day,
)
from predictempo.data.paths import REFERENCE_DIR
from predictempo.data.thresholds import (
    RteThresholds,
    compute_seuil_ajuste,
    compute_seuil_blanc,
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


@dataclass(frozen=True)
class TempoColorStepDecision:
    color: str
    next_red_stock: int
    next_white_stock: int
    next_red_streak: int
    red_threshold_mw: float | None
    white_threshold_mw: float | None
    reason: str


@dataclass(frozen=True)
class TempoColorMonteCarloResult:
    dates: list[str]
    probabilities_blue: list[float]
    probabilities_white: list[float]
    probabilities_red: list[float]
    predicted_peaks_mw: list[float]
    predicted_means_6h6h_mw: list[float]
    adjusted_red_thresholds_mw: list[float | None]
    white_thresholds_mw: list[float | None]
    deterministic_layer0: list[bool]
    decision_reasons: list[str]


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


def evaluate_single_day_tempo_color(
    target_date: date | str,
    peak_load_mw: float,
    mean_load_6h6h_mw: float,
    season_red_stock: int,
    season_white_stock: int,
    consecutive_red_days: int,
    thresholds: RteThresholds,
    known_color: str | None = None,
) -> TempoColorStepDecision:
    """Evaluate coupled RTE 2026-2027 Red (PP) and White rules for a single Tempo day."""
    d = _to_date(target_date)
    wt = thresholds.white_thresholds

    if known_color is not None and known_color.upper() != "UNKNOWN":
        c = known_color.upper()
        if c not in ("BLUE", "WHITE", "RED"):
            raise ValueError(f"Unsupported known_color: {known_color!r}")
        return TempoColorStepDecision(
            color=c,
            next_red_stock=season_red_stock + (1 if c == "RED" else 0),
            next_white_stock=season_white_stock + (1 if c == "WHITE" else 0),
            next_red_streak=(consecutive_red_days + 1) if c == "RED" else 0,
            red_threshold_mw=None,
            white_threshold_mw=None,
            reason="official_known",
        )

    red_dec = evaluate_single_day_rte_2026(
        target_date=d,
        load_mw=peak_load_mw,
        season_stock=season_red_stock,
        consecutive_red_days=consecutive_red_days,
        thresholds=thresholds,
        known_color=None,
    )
    if red_dec.is_red:
        return TempoColorStepDecision(
            color="RED",
            next_red_stock=red_dec.next_stock,
            next_white_stock=season_white_stock,
            next_red_streak=red_dec.next_streak,
            red_threshold_mw=red_dec.adjusted_threshold_mw,
            white_threshold_mw=None,
            reason=red_dec.reason if red_dec.reason != "threshold" else "red_threshold",
        )

    # Non-Red: reset red streak to 0 and evaluate White rules
    if not is_eligible_white_day(d):
        return TempoColorStepDecision(
            color="BLUE",
            next_red_stock=season_red_stock,
            next_white_stock=season_white_stock,
            next_red_streak=0,
            red_threshold_mw=red_dec.adjusted_threshold_mw,
            white_threshold_mw=None,
            reason="sunday_blue",
        )

    if season_white_stock >= wt.annual_quota:
        return TempoColorStepDecision(
            color="BLUE",
            next_red_stock=season_red_stock,
            next_white_stock=season_white_stock,
            next_red_streak=0,
            red_threshold_mw=red_dec.adjusted_threshold_mw,
            white_threshold_mw=None,
            reason="white_quota_exhausted",
        )

    rem_non_sundays = count_remaining_non_sundays_in_season(d, inclusive=True)
    rem_white_quota = wt.annual_quota - season_white_stock
    if rem_non_sundays <= rem_white_quota:
        return TempoColorStepDecision(
            color="WHITE",
            next_red_stock=season_red_stock,
            next_white_stock=season_white_stock + 1,
            next_red_streak=0,
            red_threshold_mw=red_dec.adjusted_threshold_mw,
            white_threshold_mw=None,
            reason="forced_white_clearing",
        )

    s_rem = wt.combined_quota - (season_red_stock + season_white_stock)
    if s_rem <= 0:
        return TempoColorStepDecision(
            color="BLUE",
            next_red_stock=season_red_stock,
            next_white_stock=season_white_stock,
            next_red_streak=0,
            red_threshold_mw=red_dec.adjusted_threshold_mw,
            white_threshold_mw=None,
            reason="combined_quota_exhausted",
        )

    seuil_blanc = compute_seuil_blanc(thresholds, d, s_rem)
    is_white = float(mean_load_6h6h_mw) >= seuil_blanc
    return TempoColorStepDecision(
        color="WHITE" if is_white else "BLUE",
        next_red_stock=season_red_stock,
        next_white_stock=season_white_stock + (1 if is_white else 0),
        next_red_streak=0,
        red_threshold_mw=red_dec.adjusted_threshold_mw,
        white_threshold_mw=seuil_blanc,
        reason="white_threshold" if is_white else "below_thresholds",
    )


def simulate_tempo_color_probabilities(
    reference_date: date | str,
    predicted_peaks_mw: Sequence[float],
    predicted_means_6h6h_mw: Sequence[float],
    season_red_stock: int,
    season_white_stock: int,
    consecutive_red_days: int,
    thresholds: RteThresholds,
    sigma_peak_by_horizon: Sequence[float],
    sigma_mean_by_horizon: Sequence[float],
    rho_peak: float,
    rho_mean: float,
    rho_peak_mean: float,
    n_trajectories: int = 1000,
    seed: int = 42,
    known_tomorrow_color: str | None = None,
) -> TempoColorMonteCarloResult:
    """Run N-trajectory correlated bivariate AR(1) 3-color Monte Carlo simulation for J+1..J+H."""
    ref_d = _to_date(reference_date)
    horizon_count = len(predicted_peaks_mw)
    if (
        horizon_count == 0
        or len(predicted_means_6h6h_mw) != horizon_count
        or len(sigma_peak_by_horizon) != horizon_count
        or len(sigma_mean_by_horizon) != horizon_count
    ):
        raise ValueError("All forecast and sigma sequences must be non-empty and equal length")
    if not (0.0 <= rho_peak < 1.0) or not (0.0 <= rho_mean < 1.0):
        raise ValueError(f"AR(1) rhos must satisfy 0 <= rho < 1, got peak={rho_peak}, mean={rho_mean}")
    if not (-1.0 < rho_peak_mean < 1.0):
        raise ValueError(f"rho_peak_mean must satisfy -1 < rho < 1, got {rho_peak_mean}")
    if n_trajectories < 1:
        raise ValueError(f"n_trajectories must be >= 1, got {n_trajectories}")

    wt = thresholds.white_thresholds
    if not (0 <= season_red_stock <= thresholds.annual_quota):
        raise ValueError(f"season_red_stock out of range: {season_red_stock}")
    if not (0 <= season_white_stock <= wt.annual_quota):
        raise ValueError(f"season_white_stock out of range: {season_white_stock}")

    target_dates = [ref_d + timedelta(days=h + 1) for h in range(horizon_count)]
    rho_pm = max(-0.999, min(0.999, float(rho_peak_mean)))
    chol_m1 = math.sqrt(1.0 - rho_pm * rho_pm)
    innov_scale_p = math.sqrt(1.0 - rho_peak * rho_peak)
    innov_scale_m = math.sqrt(1.0 - rho_mean * rho_mean)
    rho_tilde = max(
        -0.999,
        min(
            0.999,
            (rho_pm * (1.0 - rho_peak * rho_mean)) / (innov_scale_p * innov_scale_m),
        ),
    )
    chol_m_innov = math.sqrt(1.0 - rho_tilde * rho_tilde)

    rng = Mulberry32(seed)
    blue_counts = [0] * horizon_count
    white_counts = [0] * horizon_count
    red_counts = [0] * horizon_count

    red_quota = thresholds.annual_quota
    white_quota = wt.annual_quota
    combined_quota = wt.combined_quota
    max_streak = thresholds.max_consecutive_red_days

    is_red_elig: list[bool] = [is_eligible_red_day(d) for d in target_dates]
    is_white_elig: list[bool] = [is_eligible_white_day(d) for d in target_dates]
    min_m_list: list[int] = [0] * horizon_count
    max_m_list: list[int] = [0] * horizon_count
    rem_red_elig_list: list[int] = [0] * horizon_count
    rem_non_sundays_list: list[int] = [0] * horizon_count
    seuil_red_table: list[list[float]] = [[] for _ in range(horizon_count)]
    seuil_white_table: list[list[float]] = [[] for _ in range(horizon_count)]

    for idx, d in enumerate(target_dates):
        if is_red_elig[idx]:
            min_m, max_m = get_monthly_tunnel(thresholds, d.month)
            min_m_list[idx] = min_m
            max_m_list[idx] = max_m
            rem_red_elig_list[idx] = count_remaining_eligible_days_in_month(d, inclusive=True)
            seuil_red_table[idx] = [
                compute_seuil_ajuste(thresholds, d, s) for s in range(red_quota + 1)
            ]
        if is_white_elig[idx]:
            rem_non_sundays_list[idx] = count_remaining_non_sundays_in_season(d, inclusive=True)
            j_idx = get_tempo_day_index(d)
            seuil_white_table[idx] = [
                compute_seuil_blanc(wt, j_idx, s_rem) for s_rem in range(combined_quota + 1)
            ]

    known_t1 = (
        known_tomorrow_color.upper()
        if known_tomorrow_color is not None and known_tomorrow_color.upper() != "UNKNOWN"
        else None
    )
    peaks_f = [float(x) for x in predicted_peaks_mw]
    means_f = [float(x) for x in predicted_means_6h6h_mw]
    sig_p_f = [float(x) for x in sigma_peak_by_horizon]
    sig_m_f = [float(x) for x in sigma_mean_by_horizon]

    for _ in range(n_trajectories):
        sim_red_stock = int(season_red_stock)
        sim_white_stock = int(season_white_stock)
        sim_streak = int(consecutive_red_days)
        z_p = 0.0
        z_m = 0.0

        for idx in range(horizon_count):
            # Always draw both normals per step for cross-language PRNG stream invariance
            eps_p = next_standard_normal(rng)
            eps_m = next_standard_normal(rng)
            if idx == 0:
                z_p = eps_p
                z_m = rho_pm * eps_p + chol_m1 * eps_m
            else:
                u_p = eps_p
                u_m = rho_tilde * eps_p + chol_m_innov * eps_m
                z_p = rho_peak * z_p + innov_scale_p * u_p
                z_m = rho_mean * z_m + innov_scale_m * u_m

            sim_peak = peaks_f[idx] + sig_p_f[idx] * z_p
            sim_mean = means_f[idx] + sig_m_f[idx] * z_m

            if idx == 0 and known_t1 is not None:
                color = known_t1
            else:
                is_red = False
                if is_red_elig[idx]:
                    if (
                        sim_red_stock < red_quota
                        and sim_red_stock < max_m_list[idx]
                        and sim_streak < max_streak
                    ):
                        if sim_red_stock + rem_red_elig_list[idx] <= min_m_list[idx]:
                            is_red = True
                        elif sim_peak >= seuil_red_table[idx][sim_red_stock]:
                            is_red = True

                if is_red:
                    color = "RED"
                elif not is_white_elig[idx] or sim_white_stock >= white_quota:
                    color = "BLUE"
                elif rem_non_sundays_list[idx] <= (white_quota - sim_white_stock):
                    color = "WHITE"
                else:
                    s_rem = combined_quota - (sim_red_stock + sim_white_stock)
                    if s_rem <= 0:
                        color = "BLUE"
                    elif sim_mean >= seuil_white_table[idx][s_rem]:
                        color = "WHITE"
                    else:
                        color = "BLUE"

            if color == "RED":
                red_counts[idx] += 1
                sim_red_stock += 1
                sim_streak += 1
            elif color == "WHITE":
                white_counts[idx] += 1
                sim_white_stock += 1
                sim_streak = 0
            else:
                blue_counts[idx] += 1
                sim_streak = 0

    inv_n = 1.0 / float(n_trajectories)
    probs_blue = [c * inv_n for c in blue_counts]
    probs_white = [c * inv_n for c in white_counts]
    probs_red = [c * inv_n for c in red_counts]

    adjusted_red_thresholds: list[float | None] = []
    white_thresholds: list[float | None] = []
    deterministic_layer0: list[bool] = []
    decision_reasons: list[str] = []

    ref_s_rem = max(0, min(combined_quota, combined_quota - (season_red_stock + season_white_stock)))
    for idx in range(horizon_count):
        red_th = (
            round(seuil_red_table[idx][season_red_stock], 2)
            if is_red_elig[idx] and season_red_stock < red_quota
            else None
        )
        white_th = (
            round(seuil_white_table[idx][ref_s_rem], 2)
            if is_white_elig[idx] and season_white_stock < white_quota and ref_s_rem > 0
            else None
        )
        adjusted_red_thresholds.append(red_th)
        white_thresholds.append(white_th)

        pb, pw, pr = probs_blue[idx], probs_white[idx], probs_red[idx]
        is_det = (idx == 0 and known_t1 is not None) or (
            max(pb, pw, pr) >= 1.0 - 1e-12
            and (not is_white_elig[idx] or season_white_stock >= white_quota or (idx == 0 and (
                (is_red_elig[0] and season_red_stock + rem_red_elig_list[0] <= min_m_list[0])
                or rem_non_sundays_list[0] <= (white_quota - season_white_stock)
            )))
        )
        if idx == 0 and known_t1 is not None:
            reason = "official_known"
            is_det = True
        elif not is_white_elig[idx]:
            reason = "sunday_blue"
            is_det = True
        elif season_white_stock >= white_quota and (not is_red_elig[idx] or season_red_stock >= red_quota):
            reason = "white_quota_exhausted"
            is_det = True
        elif pb == 1.0 and pr == 0.0 and pw == 0.0 and ref_s_rem <= 0:
            reason = "combined_quota_exhausted"
            is_det = True
        elif pw == 1.0 and rem_non_sundays_list[idx] <= (white_quota - season_white_stock):
            reason = "forced_white_clearing"
            is_det = True
        elif pr == 1.0 and is_red_elig[idx] and season_red_stock + rem_red_elig_list[idx] <= min_m_list[idx]:
            reason = "forced_monthly_clearing"
            is_det = True
        else:
            reason = "monte_carlo"
            is_det = False

        deterministic_layer0.append(is_det)
        decision_reasons.append(reason)

    return TempoColorMonteCarloResult(
        dates=[d.isoformat() for d in target_dates],
        probabilities_blue=probs_blue,
        probabilities_white=probs_white,
        probabilities_red=probs_red,
        predicted_peaks_mw=peaks_f,
        predicted_means_6h6h_mw=means_f,
        adjusted_red_thresholds_mw=adjusted_red_thresholds,
        white_thresholds_mw=white_thresholds,
        deterministic_layer0=deterministic_layer0,
        decision_reasons=decision_reasons,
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


def replay_coupled_counterfactual_season(
    season_df: pd.DataFrame,
    thresholds: RteThresholds,
    peak_col: str = "peak_residual_load_mw",
    mean_col: str = "mean_residual_load_6h6h_mw",
) -> pd.DataFrame:
    """Replay coupled RTE 2026-2027 Red (PP) and White rules sequentially across 1 full Tempo season."""
    ordered = season_df.sort_values("date").copy()
    red_stock = 0
    white_stock = 0
    streak = 0
    colors: list[str] = []
    red_flags: list[bool] = []
    white_flags: list[bool] = []
    red_before: list[int] = []
    red_after: list[int] = []
    white_before: list[int] = []
    white_after: list[int] = []
    streak_after: list[int] = []
    reasons: list[str] = []

    for _, row in ordered.iterrows():
        red_before.append(red_stock)
        white_before.append(white_stock)
        dec = evaluate_single_day_tempo_color(
            target_date=str(row["date"]),
            peak_load_mw=float(row[peak_col]),
            mean_load_6h6h_mw=float(row[mean_col]),
            season_red_stock=red_stock,
            season_white_stock=white_stock,
            consecutive_red_days=streak,
            thresholds=thresholds,
            known_color=None,
        )
        colors.append(dec.color)
        red_flags.append(dec.color == "RED")
        white_flags.append(dec.color == "WHITE")
        red_stock = dec.next_red_stock
        white_stock = dec.next_white_stock
        streak = dec.next_red_streak
        red_after.append(red_stock)
        white_after.append(white_stock)
        streak_after.append(streak)
        reasons.append(dec.reason)

    ordered["cf_color_2026"] = colors
    ordered["is_red_day_2026"] = red_flags
    ordered["is_white_day_2026"] = white_flags
    ordered["cf_red_stock_before"] = red_before
    ordered["cf_red_stock_after"] = red_after
    ordered["cf_white_stock_before"] = white_before
    ordered["cf_white_stock_after"] = white_after
    ordered["cf_streak_after"] = streak_after
    ordered["cf_reason"] = reasons
    return ordered


def generate_coupled_counterfactual_labels(
    df: pd.DataFrame,
    thresholds: RteThresholds,
    peak_col: str = "peak_residual_load_mw",
    mean_col: str = "mean_residual_load_6h6h_mw",
) -> pd.DataFrame:
    """Replay coupled RTE 2026-2027 Red + White rules across all Tempo seasons in `df`."""
    parts = [
        replay_coupled_counterfactual_season(
            season_df,
            thresholds=thresholds,
            peak_col=peak_col,
            mean_col=mean_col,
        )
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
    white_model_config_path: Path | str = REFERENCE_DIR / "model_config_white.json",
    output_path: Path | str = DEFAULT_GOLDEN_VECTORS_PATH,
    n_trajectories: int = 1000,
) -> dict[str, Any]:
    """Export deterministic cross-language Monte Carlo parity fixtures for TypeScript tests."""
    th = thresholds if thresholds is not None else load_thresholds()
    cfg = json.loads(Path(model_config_path).read_text(encoding="utf-8"))
    sigmas = [float(cfg["sigma_mw_by_horizon"][str(h)]) for h in range(1, 6)]
    rho = float(cfg["ar1_rho"])

    white_cfg = json.loads(Path(white_model_config_path).read_text(encoding="utf-8"))
    sigmas_mean = [float(white_cfg["sigma_mw_by_horizon"][str(h)]) for h in range(1, 6)]
    rho_mean = float(white_cfg["ar1_rho"])
    rho_peak_mean = float(white_cfg["rho_peak_mean"])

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

    bivariate_case_specs: list[dict[str, Any]] = [
        {
            "id": "sunday_blue_and_saturday_white_jan",
            "description": "Fri-Tue mid-Jan: Sat eligible for White, Sun deterministic Blue 1.0",
            "reference_date": "2027-01-14",
            "season_red_stock": 10,
            "season_white_stock": 20,
            "consecutive_red_days": 0,
            "known_tomorrow_color": "UNKNOWN",
            "predicted_peaks_mw": [68000.0, 75000.0, 75000.0, 70000.0, 69000.0],
            "predicted_means_6h6h_mw": [56000.0, 58000.0, 58000.0, 54000.0, 52000.0],
            "seed": 201,
        },
        {
            "id": "public_holiday_white_xmas",
            "description": "Dec 24, Dec 25 holiday (White-eligible), Dec 26 Sat (White-eligible), Dec 27 Sun (Blue), Dec 28 Mon",
            "reference_date": "2026-12-23",
            "season_red_stock": 4,
            "season_white_stock": 15,
            "consecutive_red_days": 0,
            "known_tomorrow_color": "UNKNOWN",
            "predicted_peaks_mw": [90000.0, 90000.0, 90000.0, 90000.0, 72000.0],
            "predicted_means_6h6h_mw": [58000.0, 60000.0, 56000.0, 65000.0, 55000.0],
            "seed": 202,
        },
        {
            "id": "white_quota_exhausted_before_red",
            "description": "White quota exhausted (43/43) with Red stock remaining -> P(White)==0.0, P(Blue)+P(Red)==1.0",
            "reference_date": "2027-02-07",
            "season_red_stock": 18,
            "season_white_stock": 43,
            "consecutive_red_days": 0,
            "known_tomorrow_color": "UNKNOWN",
            "predicted_peaks_mw": [68000.0, 70000.0, 69000.0, 67000.0, 66000.0],
            "predicted_means_6h6h_mw": [65000.0, 66000.0, 65000.0, 64000.0, 63000.0],
            "seed": 203,
        },
        {
            "id": "end_of_season_vidage_aug",
            "description": "End-of-season Vidage: Aug 29 Sun Blue 1.0, Aug 30 & Aug 31 forced White 1.0",
            "reference_date": "2027-08-28",
            "season_red_stock": 22,
            "season_white_stock": 41,
            "consecutive_red_days": 0,
            "known_tomorrow_color": "UNKNOWN",
            "predicted_peaks_mw": [20000.0] * 5,
            "predicted_means_6h6h_mw": [20000.0] * 5,
            "seed": 204,
        },
        {
            "id": "official_tomorrow_blue",
            "description": "Official J+1=BLUE published -> P(Blue)[0]=1.0, resets Red streak to 0",
            "reference_date": "2027-01-17",
            "season_red_stock": 14,
            "season_white_stock": 22,
            "consecutive_red_days": 4,
            "known_tomorrow_color": "BLUE",
            "predicted_peaks_mw": [85000.0, 71000.0, 72000.0, 73000.0, 70000.0],
            "predicted_means_6h6h_mw": [62000.0, 56000.0, 55000.0, 54000.0, 52000.0],
            "seed": 205,
        },
        {
            "id": "official_tomorrow_white",
            "description": "Official J+1=WHITE published -> P(White)[0]=1.0, increments white stock & resets Red streak",
            "reference_date": "2027-01-17",
            "season_red_stock": 14,
            "season_white_stock": 22,
            "consecutive_red_days": 4,
            "known_tomorrow_color": "WHITE",
            "predicted_peaks_mw": [85000.0, 71000.0, 72000.0, 73000.0, 70000.0],
            "predicted_means_6h6h_mw": [40000.0, 56000.0, 55000.0, 54000.0, 52000.0],
            "seed": 206,
        },
        {
            "id": "official_tomorrow_red",
            "description": "Official J+1=RED published -> P(Red)[0]=1.0, increments red stock & streak",
            "reference_date": "2027-01-17",
            "season_red_stock": 14,
            "season_white_stock": 22,
            "consecutive_red_days": 2,
            "known_tomorrow_color": "RED",
            "predicted_peaks_mw": [55000.0, 71000.0, 72000.0, 73000.0, 70000.0],
            "predicted_means_6h6h_mw": [40000.0, 56000.0, 55000.0, 54000.0, 52000.0],
            "seed": 207,
        },
        {
            "id": "borderline_red_white_coupling",
            "description": "Borderline Red/White winter workdays testing bivariate correlation and combined stock coupling",
            "reference_date": "2027-01-10",
            "season_red_stock": 10,
            "season_white_stock": 24,
            "consecutive_red_days": 0,
            "known_tomorrow_color": "UNKNOWN",
            "predicted_peaks_mw": [68500.0, 69500.0, 70000.0, 68000.0, 65000.0],
            "predicted_means_6h6h_mw": [54500.0, 55500.0, 56000.0, 53500.0, 51000.0],
            "seed": 208,
        },
        {
            "id": "off_winter_spring_white_blue",
            "description": "Off-winter April forecast: Red=0.0 across all horizons, White vs Blue active",
            "reference_date": "2027-04-12",
            "season_red_stock": 22,
            "season_white_stock": 38,
            "consecutive_red_days": 0,
            "known_tomorrow_color": "UNKNOWN",
            "predicted_peaks_mw": [55000.0, 56000.0, 54000.0, 52000.0, 50000.0],
            "predicted_means_6h6h_mw": [42000.0, 44500.0, 43000.0, 40000.0, 38000.0],
            "seed": 209,
        },
    ]

    bivariate_cases: list[dict[str, Any]] = []
    for spec in bivariate_case_specs:
        mc3 = simulate_tempo_color_probabilities(
            reference_date=spec["reference_date"],
            predicted_peaks_mw=spec["predicted_peaks_mw"],
            predicted_means_6h6h_mw=spec["predicted_means_6h6h_mw"],
            season_red_stock=spec["season_red_stock"],
            season_white_stock=spec["season_white_stock"],
            consecutive_red_days=spec["consecutive_red_days"],
            thresholds=th,
            sigma_peak_by_horizon=sigmas,
            sigma_mean_by_horizon=sigmas_mean,
            rho_peak=rho,
            rho_mean=rho_mean,
            rho_peak_mean=rho_peak_mean,
            n_trajectories=n_trajectories,
            seed=spec["seed"],
            known_tomorrow_color=spec["known_tomorrow_color"],
        )
        bivariate_cases.append(
            {
                "id": spec["id"],
                "description": spec["description"],
                "input": {
                    "reference_date": spec["reference_date"],
                    "season_red_stock": spec["season_red_stock"],
                    "season_white_stock": spec["season_white_stock"],
                    "consecutive_red_days": spec["consecutive_red_days"],
                    "known_tomorrow_color": spec["known_tomorrow_color"],
                    "predicted_peaks_mw": spec["predicted_peaks_mw"],
                    "predicted_means_6h6h_mw": spec["predicted_means_6h6h_mw"],
                    "sigma_peak_by_horizon": sigmas,
                    "sigma_mean_by_horizon": sigmas_mean,
                    "rho_peak": rho,
                    "rho_mean": rho_mean,
                    "rho_peak_mean": rho_peak_mean,
                    "n_trajectories": n_trajectories,
                    "seed": spec["seed"],
                },
                "expected": {
                    "dates": mc3.dates,
                    "probabilities_blue": mc3.probabilities_blue,
                    "probabilities_white": mc3.probabilities_white,
                    "probabilities_red": mc3.probabilities_red,
                    "adjusted_red_thresholds_mw": mc3.adjusted_red_thresholds_mw,
                    "white_thresholds_mw": mc3.white_thresholds_mw,
                    "deterministic_layer0": mc3.deterministic_layer0,
                    "decision_reasons": mc3.decision_reasons,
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
        "bivariate_cases": bivariate_cases,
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
