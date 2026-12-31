"""French metropolitan public holidays, Zone A/B/C school holidays, and RTE 2026 eligibility."""

from __future__ import annotations

import argparse
import calendar
from datetime import date, datetime, timedelta
import json
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import requests

from predictempo.data.paths import RAW_DIR, REFERENCE_DIR

PARIS_TZ = ZoneInfo("Europe/Paris")
EDUCATION_HOLIDAYS_EXPORT_URL = (
    "https://data.education.gouv.fr/api/explore/v2.1/catalog/datasets/"
    "fr-en-calendrier-scolaire/exports/json"
)
DEFAULT_HOLIDAYS_RAW_PATH = RAW_DIR / "holidays" / "fr_en_calendrier_scolaire_raw.json"
DEFAULT_HOLIDAYS_REF_PATH = REFERENCE_DIR / "holidays_fr.json"
METROPOLITAN_ZONES = ("Zone A", "Zone B", "Zone C")
VALID_POPULATIONS = {"-", "Élèves", "", None}


def _to_date(value: date | str) -> date:
    if isinstance(value, datetime):
        return value.date()
    if isinstance(value, date):
        return value
    return date.fromisoformat(value)


def easter_sunday(year: int) -> date:
    """Compute Gregorian Easter Sunday using Meeus/Jones/Butcher algorithm."""
    a = year % 19
    b = year // 100
    c = year % 100
    d = b // 4
    e = b % 4
    f = (b + 8) // 25
    g = (b - f + 1) // 3
    h = (19 * a + b - d - g + 15) % 30
    i = c // 4
    k = c % 4
    ell = (32 + 2 * e + 2 * i - h - k) % 7
    m = (a + 11 * h + 22 * ell) // 451
    month = (h + ell - 7 * m + 114) // 31
    day = ((h + ell - 7 * m + 114) % 31) + 1
    return date(year, month, day)


def french_public_holidays(year: int) -> set[date]:
    """Return all 11 official French metropolitan public holidays for a calendar year."""
    easter = easter_sunday(year)
    return {
        date(year, 1, 1),   # Jour de l'an
        easter + timedelta(days=1),   # Lundi de Pâques
        date(year, 5, 1),   # Fête du Travail
        date(year, 5, 8),   # Victoire 1945
        easter + timedelta(days=39),  # Ascension
        easter + timedelta(days=50),  # Lundi de Pentecôte
        date(year, 7, 14),  # Fête nationale
        date(year, 8, 15),  # Assomption
        date(year, 11, 1),  # Toussaint
        date(year, 11, 11), # Armistice 1918
        date(year, 12, 25), # Noël
    }


def is_public_holiday(day: date | str) -> bool:
    d = _to_date(day)
    return d in french_public_holidays(d.year)


def is_in_winter_window(day: date | str) -> bool:
    """Return True if date falls in the RTE Tempo red-day window (Nov 1 - Mar 31)."""
    d = _to_date(day)
    return d.month in (11, 12, 1, 2, 3)


def get_winter_start_year(day: date | str) -> int:
    """Return the starting year of the Tempo season (Sep 1 - Aug 31)."""
    d = _to_date(day)
    return d.year if d.month >= 9 else d.year - 1


def get_winter_season(day: date | str) -> str:
    """Return Tempo season label like '2026-2027'."""
    start = get_winter_start_year(day)
    return f"{start}-{start + 1}"


def is_rte_2026_excluded_date(day: date | str) -> bool:
    """Return True for Dec 24 and Dec 31, excluded by CRE deliberation 2026-189."""
    d = _to_date(day)
    return (d.month, d.day) in {(12, 24), (12, 31)}


def is_eligible_red_day(day: date | str) -> bool:
    """Return True if date is eligible for a Tempo red / PP signal under RTE 2026 rules."""
    d = _to_date(day)
    if not is_in_winter_window(d):
        return False
    if d.weekday() >= 5:
        return False
    if is_public_holiday(d):
        return False
    if is_rte_2026_excluded_date(d):
        return False
    return True


def is_eligible_white_day(day: date | str) -> bool:
    """Return True if date is eligible for a Tempo White day (Sep 1 - Aug 31, non-Sunday)."""
    return _to_date(day).weekday() != 6


def get_tempo_day_index(day: date | str) -> int:
    """Return 1-based day index within the Tempo season (Sep 1 = 1, Aug 31 = 365/366)."""
    d = _to_date(day)
    season_start = date(get_winter_start_year(d), 9, 1)
    return (d - season_start).days + 1


def count_remaining_non_sundays_in_season(day: date | str, inclusive: bool = True) -> int:
    """Count remaining non-Sunday days from `day` through August 31 of the same Tempo season."""
    d = _to_date(day)
    season_end = date(get_winter_start_year(d) + 1, 8, 31)
    start = d if inclusive else d + timedelta(days=1)
    if start > season_end:
        return 0
    total_days = (season_end - start).days + 1
    return sum(
        1
        for offset in range(total_days)
        if (start + timedelta(days=offset)).weekday() != 6
    )


def is_bridge_day(day: date | str) -> bool:
    """Return True if weekday is a French bridge day (Mon before Tue holiday or Fri after Thu holiday)."""
    d = _to_date(day)
    if d.weekday() >= 5 or is_public_holiday(d):
        return False
    if d.weekday() == 0:
        return is_public_holiday(d + timedelta(days=1))
    if d.weekday() == 4:
        return is_public_holiday(d - timedelta(days=1))
    return False


def count_remaining_eligible_days_in_month(day: date | str, inclusive: bool = True) -> int:
    """Count remaining RTE-2026-eligible red days in the same calendar month."""
    d = _to_date(day)
    last_dom = calendar.monthrange(d.year, d.month)[1]
    start_day = d.day if inclusive else d.day + 1
    return sum(
        1
        for dom in range(start_day, last_dom + 1)
        if is_eligible_red_day(date(d.year, d.month, dom))
    )


def can_extend_red_streak(consecutive_red_days: int, max_consecutive: int = 5) -> bool:
    """Return True if adding another red day keeps streak <= max_consecutive (RTE limit: 5)."""
    return consecutive_red_days < max_consecutive


def download_school_holidays_raw(
    raw_path: Path | str = DEFAULT_HOLIDAYS_RAW_PATH,
    force: bool = False,
    timeout: int = 30,
) -> Path:
    """Download official Zone A/B/C school holiday records from data.education.gouv.fr."""
    target = Path(raw_path)
    if target.exists() and target.stat().st_size > 0 and not force:
        return target

    target.parent.mkdir(parents=True, exist_ok=True)
    resp = requests.get(
        EDUCATION_HOLIDAYS_EXPORT_URL,
        params={"where": 'zones in ("Zone A", "Zone B", "Zone C")'},
        timeout=timeout,
    )
    resp.raise_for_status()
    payload = resp.json()
    if not isinstance(payload, list) or not payload:
        raise ValueError("Empty or invalid response from data.education.gouv.fr")
    target.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    return target


def _merge_intervals(intervals: list[tuple[date, date]]) -> list[list[str]]:
    if not intervals:
        return []
    ordered = sorted(intervals)
    merged: list[list[date]] = [[ordered[0][0], ordered[0][1]]]
    for start, end in ordered[1:]:
        if start <= merged[-1][1] + timedelta(days=1):
            if end > merged[-1][1]:
                merged[-1][1] = end
        else:
            merged.append([start, end])
    return [[s.isoformat(), e.isoformat()] for s, e in merged]


def build_holidays_reference(
    raw_path: Path | str = DEFAULT_HOLIDAYS_RAW_PATH,
    output_path: Path | str = DEFAULT_HOLIDAYS_REF_PATH,
    min_year: int = 2016,
    max_year: int = 2030,
) -> dict[str, Any]:
    """Parse raw education.gouv.fr records into compact Zone A/B/C & public holiday JSON."""
    records = json.loads(Path(raw_path).read_text(encoding="utf-8"))
    per_zone: dict[str, list[tuple[date, date]]] = {z: [] for z in METROPOLITAN_ZONES}

    for rec in records:
        zone = rec.get("zones")
        if zone not in per_zone:
            continue
        if rec.get("population") not in VALID_POPULATIONS:
            continue
        raw_start = rec.get("start_date")
        raw_end = rec.get("end_date")
        if not raw_start or not raw_end:
            continue

        start_local = datetime.fromisoformat(raw_start).astimezone(PARIS_TZ).date()
        end_local = datetime.fromisoformat(raw_end).astimezone(PARIS_TZ).date()
        if end_local > start_local:
            end_inclusive = end_local - timedelta(days=1)
        else:
            end_inclusive = start_local

        if end_inclusive.year < min_year or start_local.year > max_year:
            continue
        per_zone[zone].append((start_local, end_inclusive))

    reference = {
        "source": "data.education.gouv.fr (fr-en-calendrier-scolaire) + French metropolitan statutory holidays",
        "timezone": "Europe/Paris",
        "zones": {z: _merge_intervals(per_zone[z]) for z in METROPOLITAN_ZONES},
        "public_holidays_by_year": {
            str(y): sorted(d.isoformat() for d in french_public_holidays(y))
            for y in range(min_year, max_year + 1)
        },
        "rte_excluded_mm_dd": ["12-24", "12-31"],
    }

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(reference, ensure_ascii=False, indent=2), encoding="utf-8")
    return reference


def load_holidays_reference(path: Path | str = DEFAULT_HOLIDAYS_REF_PATH) -> dict[str, Any]:
    """Load compiled French holidays reference JSON."""
    return json.loads(Path(path).read_text(encoding="utf-8"))


def school_holidays_count(day: date | str, holidays_ref: dict[str, Any]) -> int:
    """Return number of metropolitan school zones (0..3) on holiday on `day`."""
    iso = _to_date(day).isoformat()
    zones = holidays_ref.get("zones", {})
    count = 0
    for zone_name in METROPOLITAN_ZONES:
        for start_iso, end_iso in zones.get(zone_name, ()):
            if start_iso <= iso <= end_iso:
                count += 1
                break
    return count


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Download and compile French Zone A/B/C school holidays.")
    parser.add_argument("--force", action="store_true", help="Re-download raw JSON even if cached.")
    parser.add_argument("--raw-path", type=Path, default=DEFAULT_HOLIDAYS_RAW_PATH)
    parser.add_argument("--output", type=Path, default=DEFAULT_HOLIDAYS_REF_PATH)
    args = parser.parse_args(argv)

    raw_file = download_school_holidays_raw(raw_path=args.raw_path, force=args.force)
    ref = build_holidays_reference(raw_path=raw_file, output_path=args.output)
    counts = {z: len(intervals) for z, intervals in ref["zones"].items()}
    print(f"Saved French holidays reference to {args.output} (zone intervals: {counts})")


if __name__ == "__main__":
    main()
