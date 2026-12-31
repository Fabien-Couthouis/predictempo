"""Unit tests for RTE 2026 rule engine and seeded AR(1) Monte Carlo simulator."""

from __future__ import annotations

from datetime import date

import pytest

from predictempo.data.thresholds import DEFAULT_THRESHOLDS_PATH, load_thresholds
from predictempo.decision_engine import (
    evaluate_single_day_rte_2026,
    evaluate_single_day_tempo_color,
    simulate_red_day_probabilities,
    simulate_tempo_color_probabilities,
)

TEST_SIGMAS = (2550.0, 2750.0, 3100.0, 3520.0, 4090.0)
TEST_RHO = 0.65


@pytest.mark.skipif(not DEFAULT_THRESHOLDS_PATH.exists(), reason="thresholds_2026_2027.json not yet generated")
def test_calendar_exclusions_including_dec24_and_dec31() -> None:
    th = load_thresholds()
    # Ref 2026-12-23 -> J+1=Dec 24 (excl), J+2=Dec 25 (holiday), J+3=Sat, J+4=Sun, J+5=Dec 28 (elig)
    res_xmas = simulate_red_day_probabilities(
        reference_date=date(2026, 12, 23),
        predicted_peaks_mw=[95000.0] * 5,
        season_stock=2,
        consecutive_red_days=0,
        thresholds=th,
        sigma_by_horizon=TEST_SIGMAS,
        rho=TEST_RHO,
        n_trajectories=500,
        seed=42,
    )
    assert res_xmas.dates == ["2026-12-24", "2026-12-25", "2026-12-26", "2026-12-27", "2026-12-28"]
    assert res_xmas.probabilities[:4] == [0.0, 0.0, 0.0, 0.0]
    assert res_xmas.probabilities[4] == pytest.approx(1.0)

    # Ref 2026-12-30 -> J+1=Dec 31 (excl), J+2=Jan 1 (holiday), J+3=Sat, J+4=Sun, J+5=Jan 4 (elig)
    res_ny = simulate_red_day_probabilities(
        reference_date=date(2026, 12, 30),
        predicted_peaks_mw=[95000.0] * 5,
        season_stock=6,
        consecutive_red_days=0,
        thresholds=th,
        sigma_by_horizon=TEST_SIGMAS,
        rho=TEST_RHO,
        n_trajectories=500,
        seed=42,
    )
    assert res_ny.probabilities[:4] == [0.0, 0.0, 0.0, 0.0]
    assert res_ny.probabilities[4] == pytest.approx(1.0)


@pytest.mark.skipif(not DEFAULT_THRESHOLDS_PATH.exists(), reason="thresholds_2026_2027.json not yet generated")
def test_monthly_tunnels_streak_cap_and_forced_eom_clearing() -> None:
    th = load_thresholds()

    # Monthly max reached in Nov (stock=3, tunnel=[0,3]) -> P=0.0 across Nov
    res_nov_full = simulate_red_day_probabilities(
        reference_date=date(2026, 11, 22),
        predicted_peaks_mw=[95000.0] * 5,
        season_stock=3,
        consecutive_red_days=0,
        thresholds=th,
        sigma_by_horizon=TEST_SIGMAS,
        rho=TEST_RHO,
        n_trajectories=200,
        seed=1,
    )
    assert res_nov_full.probabilities == [0.0, 0.0, 0.0, 0.0, 0.0]

    # 5-day streak cap: consecutive_red_days=5 on Mon 2027-01-11 -> J+1=0.0, J+2 reset streak -> ~1.0
    res_streak = simulate_red_day_probabilities(
        reference_date=date(2027, 1, 10),
        predicted_peaks_mw=[95000.0] * 5,
        season_stock=10,
        consecutive_red_days=5,
        thresholds=th,
        sigma_by_horizon=TEST_SIGMAS,
        rho=TEST_RHO,
        n_trajectories=500,
        seed=7,
    )
    assert res_streak.probabilities[0] == 0.0
    assert res_streak.probabilities[1] == pytest.approx(1.0)

    # Forced EOM clearing in Dec: ref 2026-12-28 with stock=4 (min Dec=6; Dec 29 & Dec 30 only elig days)
    res_eom = simulate_red_day_probabilities(
        reference_date=date(2026, 12, 28),
        predicted_peaks_mw=[40000.0] * 5,
        season_stock=4,
        consecutive_red_days=0,
        thresholds=th,
        sigma_by_horizon=TEST_SIGMAS,
        rho=TEST_RHO,
        n_trajectories=500,
        seed=9,
    )
    # Dec 29 = 1.0, Dec 30 = 1.0, Dec 31 = 0.0 (excl), Jan 1 = 0.0 (holiday), Jan 2 = 0.0 (Sat)
    assert res_eom.probabilities == [1.0, 1.0, 0.0, 0.0, 0.0]


@pytest.mark.skipif(not DEFAULT_THRESHOLDS_PATH.exists(), reason="thresholds_2026_2027.json not yet generated")
def test_stock_cannibalization_known_tomorrow_and_determinism() -> None:
    th = load_thresholds()

    # Only 1 red day left in Nov ceiling (stock=2, max=3) across 5 high-MW weekdays
    res_cannib = simulate_red_day_probabilities(
        reference_date=date(2026, 11, 22),
        predicted_peaks_mw=[70000.0, 72000.0, 71000.0, 70500.0, 69000.0],
        season_stock=2,
        consecutive_red_days=0,
        thresholds=th,
        sigma_by_horizon=TEST_SIGMAS,
        rho=TEST_RHO,
        n_trajectories=1000,
        seed=123,
    )
    assert sum(res_cannib.probabilities) <= 1.0 + 1e-9
    assert 0.0 < res_cannib.probabilities[0] < 1.0

    # Only 1 annual red day left (stock=21, annual=22) across 5 high-MW weekdays
    res_annual = simulate_red_day_probabilities(
        reference_date=date(2027, 2, 7),
        predicted_peaks_mw=[75000.0] * 5,
        season_stock=21,
        consecutive_red_days=0,
        thresholds=th,
        sigma_by_horizon=TEST_SIGMAS,
        rho=TEST_RHO,
        n_trajectories=1000,
        seed=123,
    )
    assert sum(res_annual.probabilities) <= 1.0 + 1e-9

    # Known tomorrow RED forces P[0]=1.0 and reduces remaining annual stock to 0 -> P[1..4]=0.0
    res_known_red = simulate_red_day_probabilities(
        reference_date=date(2027, 2, 7),
        predicted_peaks_mw=[45000.0, 90000.0, 90000.0, 90000.0, 90000.0],
        season_stock=21,
        consecutive_red_days=0,
        thresholds=th,
        sigma_by_horizon=TEST_SIGMAS,
        rho=TEST_RHO,
        n_trajectories=500,
        seed=123,
        known_tomorrow_color="RED",
    )
    assert res_known_red.probabilities == [1.0, 0.0, 0.0, 0.0, 0.0]

    # Bit-exact determinism with same seed
    res_repeat = simulate_red_day_probabilities(
        reference_date=date(2026, 11, 22),
        predicted_peaks_mw=[70000.0, 72000.0, 71000.0, 70500.0, 69000.0],
        season_stock=2,
        consecutive_red_days=0,
        thresholds=th,
        sigma_by_horizon=TEST_SIGMAS,
        rho=TEST_RHO,
        n_trajectories=1000,
        seed=123,
    )
    assert res_cannib.probabilities == res_repeat.probabilities

    # Single-day helper check
    d = evaluate_single_day_rte_2026(date(2027, 3, 29), 95000.0, 21, 0, th)
    assert not d.is_red and d.reason == "ineligible_date"


@pytest.mark.skipif(not DEFAULT_THRESHOLDS_PATH.exists(), reason="thresholds_2026_2027.json not yet generated")
def test_bivariate_3color_mc_invariants_quotas_and_vidage() -> None:
    th = load_thresholds()
    mean_sigmas = (1700.0, 1850.0, 2100.0, 2400.0, 2800.0)

    # 1. Mixed week: Fri Jan 15 .. Tue Jan 19 (includes Sat Jan 16 and Sun Jan 17)
    res = simulate_tempo_color_probabilities(
        reference_date=date(2027, 1, 14),
        predicted_peaks_mw=[68000.0, 75000.0, 75000.0, 70000.0, 69000.0],
        predicted_means_6h6h_mw=[56000.0, 58000.0, 58000.0, 54000.0, 52000.0],
        season_red_stock=10,
        season_white_stock=20,
        consecutive_red_days=0,
        thresholds=th,
        sigma_peak_by_horizon=TEST_SIGMAS,
        sigma_mean_by_horizon=mean_sigmas,
        rho_peak=TEST_RHO,
        rho_mean=0.55,
        rho_peak_mean=0.75,
        n_trajectories=500,
        seed=42,
    )
    for h in range(5):
        total = res.probabilities_blue[h] + res.probabilities_white[h] + res.probabilities_red[h]
        assert total == pytest.approx(1.0)
    # Saturday (index 1): Red=0.0, White>0
    assert res.probabilities_red[1] == 0.0
    assert res.probabilities_white[1] > 0.5
    # Sunday (index 2): deterministic Blue 1.0
    assert (res.probabilities_blue[2], res.probabilities_white[2], res.probabilities_red[2]) == (1.0, 0.0, 0.0)
    assert res.deterministic_layer0[2] is True
    assert res.decision_reasons[2] == "sunday_blue"

    # 2. White quota exhausted (43/43) with Red quota remaining -> P(White)==0.0
    res_w_full = simulate_tempo_color_probabilities(
        reference_date=date(2027, 2, 7),
        predicted_peaks_mw=[68000.0] * 5,
        predicted_means_6h6h_mw=[65000.0] * 5,
        season_red_stock=18,
        season_white_stock=43,
        consecutive_red_days=0,
        thresholds=th,
        sigma_peak_by_horizon=TEST_SIGMAS,
        sigma_mean_by_horizon=mean_sigmas,
        rho_peak=TEST_RHO,
        rho_mean=0.55,
        rho_peak_mean=0.75,
        n_trajectories=500,
        seed=7,
    )
    assert all(pw == 0.0 for pw in res_w_full.probabilities_white)
    for pb, pr in zip(res_w_full.probabilities_blue, res_w_full.probabilities_red):
        assert pb + pr == pytest.approx(1.0)

    # 3. Official tomorrow WHITE -> J+1 White=1.0, increments white stock for J+2..J+5, resets streak
    res_known_white = simulate_tempo_color_probabilities(
        reference_date=date(2027, 1, 14),
        predicted_peaks_mw=[80000.0, 50000.0, 50000.0, 50000.0, 50000.0],
        predicted_means_6h6h_mw=[40000.0, 40000.0, 40000.0, 40000.0, 40000.0],
        season_red_stock=10,
        season_white_stock=20,
        consecutive_red_days=5,
        thresholds=th,
        sigma_peak_by_horizon=TEST_SIGMAS,
        sigma_mean_by_horizon=mean_sigmas,
        rho_peak=TEST_RHO,
        rho_mean=0.55,
        rho_peak_mean=0.75,
        n_trajectories=200,
        seed=9,
        known_tomorrow_color="WHITE",
    )
    assert (res_known_white.probabilities_blue[0], res_known_white.probabilities_white[0], res_known_white.probabilities_red[0]) == (0.0, 1.0, 0.0)
    assert res_known_white.decision_reasons[0] == "official_known"

    # 4. End-of-season Vidage: ref 2027-08-28 (Sat), white_stock=41 -> remaining non-Sundays: Aug 30 (Mon) & Aug 31 (Tue)
    res_vidage = simulate_tempo_color_probabilities(
        reference_date=date(2027, 8, 28),
        predicted_peaks_mw=[20000.0, 20000.0, 20000.0, 20000.0, 20000.0],
        predicted_means_6h6h_mw=[20000.0, 20000.0, 20000.0, 20000.0, 20000.0],
        season_red_stock=22,
        season_white_stock=41,
        consecutive_red_days=0,
        thresholds=th,
        sigma_peak_by_horizon=TEST_SIGMAS,
        sigma_mean_by_horizon=mean_sigmas,
        rho_peak=TEST_RHO,
        rho_mean=0.55,
        rho_peak_mean=0.75,
        n_trajectories=200,
        seed=11,
    )
    # Aug 29 (Sun) = Blue, Aug 30 (Mon) = Vidage White, Aug 31 (Tue) = Vidage White
    assert res_vidage.probabilities_blue[0] == 1.0
    assert res_vidage.probabilities_white[1] == 1.0
    assert res_vidage.probabilities_white[2] == 1.0

    # Single-day helper check for public holiday White eligibility
    dec_hol = evaluate_single_day_tempo_color(date(2026, 12, 25), 90000.0, 60000.0, 4, 15, 0, th)
    assert dec_hol.color == "WHITE"
    assert dec_hol.reason == "white_threshold"
