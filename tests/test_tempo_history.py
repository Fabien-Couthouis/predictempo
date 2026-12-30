"""Unit tests for official Tempo day history download & normalization."""

from __future__ import annotations

import pytest

from predictempo.data.tempo_history import (
    DEFAULT_TEMPO_RAW_DIR,
    TEMPO_SEASONS,
    load_tempo_history,
)

EXPECTED_NOV_DEC_2026_REDS = {
    "2026-11-26",
    "2026-11-30",
    "2026-12-07",
    "2026-12-08",
    "2026-12-22",
    "2026-12-30",
}


@pytest.mark.skipif(
    not (DEFAULT_TEMPO_RAW_DIR / "tempo_2026-2027.json").exists(),
    reason="Tempo history raw files not yet downloaded",
)
def test_tempo_history_all_seasons_and_2026_red_days() -> None:
    df = load_tempo_history()
    assert not df.empty
    assert df["date"].is_unique

    for season in TEMPO_SEASONS[:-1]:
        sub = df[df["tempo_season"] == season]
        assert len(sub) >= 365
        expected_reds = 18 if season == "2019-2020" else 22
        assert int(sub["is_actual_red_day"].sum()) == expected_reds

    s2627 = df[df["tempo_season"] == "2026-2027"]
    assert s2627["date"].min() == "2026-09-01"
    observed_reds = set(s2627[s2627["is_actual_red_day"]]["date"])
    assert EXPECTED_NOV_DEC_2026_REDS.issubset(observed_reds)
