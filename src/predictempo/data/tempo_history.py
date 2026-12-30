"""Automated download and normalization of official EDF/RTE Tempo day history (2016-2027)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
from typing import Any

import pandas as pd
import requests

from predictempo.data.paths import RAW_DIR

API_COULEUR_TEMPO_URL = "https://www.api-couleur-tempo.fr/api/joursTempo"
RTE_OPEN_DATA_TEMPO_URL = "https://www.services-rte.com/cms/open_data/v1/tempo"
DEFAULT_TEMPO_RAW_DIR = RAW_DIR / "tempo"
TEMPO_SEASONS: tuple[str, ...] = tuple(f"{y}-{y + 1}" for y in range(2016, 2027))
CURRENT_SEASON = TEMPO_SEASONS[-1]

_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
_RTE_COLOR_MAP: dict[str, tuple[int, str]] = {
    "BLUE": (1, "Bleu"),
    "WHITE": (2, "Blanc"),
    "RED": (3, "Rouge"),
}
_CODE_TO_COLOR: dict[int, str] = {0: "UNKNOWN", 1: "BLUE", 2: "WHITE", 3: "RED"}


def _season_bounds(season: str) -> tuple[str, str]:
    start_yr, end_yr = (int(part) for part in season.split("-"))
    return f"{start_yr}-09-01", f"{end_yr}-08-31"


def _normalize_rte_tempo_payload(payload: dict[str, Any], season: str) -> list[dict[str, Any]]:
    values = payload.get("values", {})
    if not isinstance(values, dict):
        raise ValueError(f"Unexpected RTE Tempo payload for {season}")
    start_iso, end_iso = _season_bounds(season)
    rows: list[dict[str, Any]] = []
    for key, raw_color in sorted(values.items()):
        if not _DATE_RE.match(key):
            continue
        if not (start_iso <= key <= end_iso):
            continue
        mapped = _RTE_COLOR_MAP.get(str(raw_color).upper())
        if mapped is None:
            continue
        code, lib = mapped
        rows.append(
            {
                "dateJour": key,
                "codeJour": code,
                "periode": season,
                "libCouleur": lib,
            }
        )
    return rows


def download_tempo_season(
    season: str,
    raw_dir: Path | str = DEFAULT_TEMPO_RAW_DIR,
    force: bool = False,
    timeout: int = 20,
) -> Path:
    """Download one Tempo season JSON into `data/raw/tempo/tempo_<season>.json`."""
    target_dir = Path(raw_dir)
    target_dir.mkdir(parents=True, exist_ok=True)
    out_path = target_dir / f"tempo_{season}.json"

    if out_path.exists() and out_path.stat().st_size > 2 and not force:
        return out_path

    resp = requests.get(
        API_COULEUR_TEMPO_URL,
        params={"periode": season},
        timeout=timeout,
    )
    resp.raise_for_status()
    records = resp.json()

    if isinstance(records, list) and len(records) > 0:
        out_path.write_text(json.dumps(records, ensure_ascii=False, indent=2), encoding="utf-8")
        return out_path

    # api-couleur-tempo.fr returns [] for seasons prior to 2019-2020; fall back to RTE open data
    rte_resp = requests.get(
        RTE_OPEN_DATA_TEMPO_URL,
        params={"season": season},
        headers={"User-Agent": "Mozilla/5.0"},
        timeout=timeout,
    )
    rte_resp.raise_for_status()
    rte_payload = rte_resp.json()
    rte_cache_path = target_dir / f"rte_tempo_{season}.json"
    rte_cache_path.write_text(json.dumps(rte_payload, ensure_ascii=False), encoding="utf-8")

    normalized = _normalize_rte_tempo_payload(rte_payload, season)
    if not normalized:
        raise ValueError(f"No Tempo records found for season {season} on primary or RTE fallback")
    out_path.write_text(json.dumps(normalized, ensure_ascii=False, indent=2), encoding="utf-8")
    return out_path


def download_all_tempo_seasons(
    raw_dir: Path | str = DEFAULT_TEMPO_RAW_DIR,
    force: bool = False,
    refresh_current: bool = False,
) -> list[Path]:
    """Download all Tempo seasons from 2016-2017 through 2026-2027."""
    paths: list[Path] = []
    for season in TEMPO_SEASONS:
        season_force = force or (refresh_current and season == CURRENT_SEASON)
        paths.append(download_tempo_season(season, raw_dir=raw_dir, force=season_force))
    return paths


def load_tempo_history(raw_dir: Path | str = DEFAULT_TEMPO_RAW_DIR) -> pd.DataFrame:
    """Load cached Tempo season JSONs into a clean, deduplicated daily DataFrame."""
    target_dir = Path(raw_dir)
    rows: list[dict[str, Any]] = []
    for season in TEMPO_SEASONS:
        path = target_dir / f"tempo_{season}.json"
        if not path.exists():
            raise FileNotFoundError(f"Missing Tempo season file: {path}")
        records = json.loads(path.read_text(encoding="utf-8"))
        for rec in records:
            code = int(rec["codeJour"])
            rows.append(
                {
                    "date": str(rec["dateJour"]),
                    "tempo_code": code,
                    "tempo_color": _CODE_TO_COLOR.get(code, "UNKNOWN"),
                    "is_actual_red_day": code == 3,
                    "tempo_season": str(rec.get("periode", season)),
                }
            )
    df = pd.DataFrame(rows)
    df = df.drop_duplicates(subset=["date"], keep="last").sort_values("date").reset_index(drop=True)
    return df


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Download official Tempo history (2016-2027).")
    parser.add_argument("--force", action="store_true", help="Re-download all seasons.")
    parser.add_argument("--refresh-current", action="store_true", help="Re-download current 2026-2027 season.")
    parser.add_argument("--raw-dir", type=Path, default=DEFAULT_TEMPO_RAW_DIR)
    args = parser.parse_args(argv)

    paths = download_all_tempo_seasons(
        raw_dir=args.raw_dir,
        force=args.force,
        refresh_current=args.refresh_current,
    )
    df = load_tempo_history(raw_dir=args.raw_dir)
    reds_2627 = df[(df["tempo_season"] == CURRENT_SEASON) & (df["is_actual_red_day"])]["date"].tolist()
    print(f"Downloaded/verified {len(paths)} Tempo season files ({len(df)} total days).")
    print(f"Observed {CURRENT_SEASON} red days ({len(reds_2627)}): {reds_2627}")


if __name__ == "__main__":
    main()
