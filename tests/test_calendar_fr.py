"""Unit tests for French calendar rules, RTE 2026 exclusions, and school holidays."""

from __future__ import annotations

from datetime import date

import pytest

from predictempo.data.calendar_fr import (
    DEFAULT_HOLIDAYS_REF_PATH,
    can_extend_red_streak,
    count_remaining_eligible_days_in_month,
    count_remaining_non_sundays_in_season,
    easter_sunday,
    french_public_holidays,
    get_tempo_day_index,
    get_winter_season,
    is_bridge_day,
    is_eligible_red_day,
    is_eligible_white_day,
    load_holidays_reference,
    school_holidays_count,
)


def test_easter_and_winter_public_holidays() -> None:
    assert easter_sunday(2016) == date(2016, 3, 27)
    assert easter_sunday(2024) == date(2024, 3, 31)
    assert easter_sunday(2027) == date(2027, 3, 28)

    # Easter Monday in March 2016 and March 2027 must be ineligible
    assert not is_eligible_red_day(date(2016, 3, 28))
    assert not is_eligible_red_day(date(2027, 3, 29))

    # Fixed winter public holidays
    for yr in range(2017, 2027):
        holidays = french_public_holidays(yr)
        assert date(yr, 1, 1) in holidays
        assert date(yr, 11, 1) in holidays
        assert date(yr, 11, 11) in holidays
        assert date(yr, 12, 25) in holidays
        assert not is_eligible_red_day(date(yr, 1, 1))
        assert not is_eligible_red_day(date(yr, 11, 1))
        assert not is_eligible_red_day(date(yr, 11, 11))
        assert not is_eligible_red_day(date(yr, 12, 25))


def test_rte_2026_dec24_dec31_weekends_and_window() -> None:
    # Thursday Dec 24, 2026 and Thursday Dec 31, 2026 are weekdays but excluded
    assert date(2026, 12, 24).weekday() == 3
    assert date(2026, 12, 31).weekday() == 3
    assert not is_eligible_red_day(date(2026, 12, 24))
    assert not is_eligible_red_day(date(2026, 12, 31))

    # Normal winter weekdays are eligible
    assert is_eligible_red_day(date(2026, 12, 23))
    assert is_eligible_red_day(date(2026, 12, 30))

    # Weekends and outside Nov-Mar window are ineligible
    assert not is_eligible_red_day(date(2026, 12, 26))  # Saturday
    assert not is_eligible_red_day(date(2026, 12, 27))  # Sunday
    assert not is_eligible_red_day(date(2026, 10, 30))  # Oct Friday
    assert not is_eligible_red_day(date(2027, 4, 1))    # Apr Thursday

    assert get_winter_season(date(2026, 11, 1)) == "2026-2027"
    assert get_winter_season(date(2027, 1, 15)) == "2026-2027"


def test_streak_bridge_day_and_remaining_days() -> None:
    assert can_extend_red_streak(4)
    assert not can_extend_red_streak(5)

    # 2026-01-01 is Thursday -> Friday 2026-01-02 is a bridge day
    assert is_bridge_day(date(2026, 1, 2))
    assert not is_bridge_day(date(2026, 1, 5))

    # On Dec 29, 2026 (Tue): Dec 29 and Dec 30 are eligible; Dec 31 is excluded -> 2
    assert count_remaining_eligible_days_in_month(date(2026, 12, 29), inclusive=True) == 2
    assert count_remaining_eligible_days_in_month(date(2026, 12, 29), inclusive=False) == 1


@pytest.mark.skipif(not DEFAULT_HOLIDAYS_REF_PATH.exists(), reason="holidays_fr.json not yet generated")
def test_school_holidays_across_winters_2017_to_2027() -> None:
    ref = load_holidays_reference()
    for start_yr in range(2017, 2027):
        # Dec 27 is always within Christmas school break for all 3 zones
        assert school_holidays_count(date(start_yr, 12, 27), ref) == 3
        # Jan 15 is always outside school breaks
        assert school_holidays_count(date(start_yr + 1, 1, 15), ref) == 0
        # Feb 18 falls inside winter staggered breaks (at least 1 zone, at most 3)
        feb_count = school_holidays_count(date(start_yr + 1, 2, 18), ref)
        assert 1 <= feb_count <= 3


def test_white_day_eligibility_index_and_remaining_non_sundays() -> None:
    # Sundays are excluded year-round
    assert not is_eligible_white_day(date(2026, 9, 6))
    assert not is_eligible_white_day(date(2026, 12, 27))
    assert not is_eligible_white_day(date(2027, 8, 29))

    # Saturdays, non-Sunday public holidays, Dec 24/31, and August dates are eligible
    assert is_eligible_white_day(date(2026, 12, 26))  # Saturday
    assert is_eligible_white_day(date(2026, 11, 11))  # Armistice (Wed)
    assert is_eligible_white_day(date(2026, 12, 24))  # Dec 24
    assert is_eligible_white_day(date(2026, 12, 25))  # Christmas (Fri)
    assert is_eligible_white_day(date(2026, 12, 31))  # Dec 31
    assert is_eligible_white_day(date(2027, 1, 1))    # New Year (Fri)
    assert is_eligible_white_day(date(2027, 3, 29))   # Easter Monday
    assert is_eligible_white_day(date(2027, 7, 14))   # Bastille Day
    assert is_eligible_white_day(date(2027, 8, 31))   # Season end (Tue)

    # Tempo day index (Sep 1 = 1)
    assert get_tempo_day_index(date(2026, 9, 1)) == 1
    assert get_tempo_day_index(date(2026, 11, 15)) == 76
    assert get_tempo_day_index(date(2027, 8, 31)) == 365
    # Leap season 2023-2024
    assert get_tempo_day_index(date(2024, 2, 29)) == 182
    assert get_tempo_day_index(date(2024, 8, 31)) == 366

    # Remaining non-Sundays through Aug 31
    assert count_remaining_non_sundays_in_season(date(2027, 8, 31), inclusive=True) == 1
    assert count_remaining_non_sundays_in_season(date(2027, 8, 31), inclusive=False) == 0
    assert count_remaining_non_sundays_in_season(date(2027, 8, 30), inclusive=True) == 2
    assert count_remaining_non_sundays_in_season(date(2027, 8, 30), inclusive=False) == 1
    assert count_remaining_non_sundays_in_season(date(2027, 8, 29), inclusive=True) == 2
    assert count_remaining_non_sundays_in_season(date(2027, 8, 29), inclusive=False) == 2
    assert count_remaining_non_sundays_in_season(date(2027, 6, 17), inclusive=True) == 65
