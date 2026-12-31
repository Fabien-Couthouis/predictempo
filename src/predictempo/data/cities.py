"""Shared city coordinate registry loader and validator."""

from __future__ import annotations

from dataclasses import dataclass
import json
import math
from pathlib import Path
from typing import Any

from predictempo.data.paths import REFERENCE_DIR

DEFAULT_CITIES_PATH = REFERENCE_DIR / "cities.json"

LAT_MIN = 41.0
LAT_MAX = 51.5
LON_MIN = -5.5
LON_MAX = 10.0
REQUIRED_V2_CITIES = {"REIMS", "RENNES"}


@dataclass(frozen=True)
class CitySpec:
    """Single city entry from the shared V2 city registry."""

    id: str
    name: str
    latitude: float
    longitude: float
    v1_active: bool
    load_weight: float
    wind_weight: float
    solar_weight: float


def validate_cities_payload(payload: dict[str, Any]) -> None:
    """Validate schema, bounds, required cities, and normalized weights."""
    if not isinstance(payload, dict):
        raise ValueError("cities.json payload must be a JSON object")
    if "cities" not in payload or not isinstance(payload["cities"], list) or not payload["cities"]:
        raise ValueError("cities.json must contain a non-empty 'cities' list")

    seen_ids: set[str] = set()
    load_sum = 0.0
    wind_sum = 0.0
    solar_sum = 0.0

    for entry in payload["cities"]:
        if not isinstance(entry, dict):
            raise ValueError("Each city entry must be an object")
        city_id = entry.get("id")
        if not isinstance(city_id, str) or not city_id.strip() or city_id != city_id.upper():
            raise ValueError(f"Invalid city id: {city_id!r}")
        if city_id in seen_ids:
            raise ValueError(f"Duplicate city id: {city_id}")
        seen_ids.add(city_id)

        lat = entry.get("latitude")
        lon = entry.get("longitude")
        if not isinstance(lat, (int, float)) or not math.isfinite(lat) or not (LAT_MIN <= lat <= LAT_MAX):
            raise ValueError(f"{city_id} latitude out of metropolitan France bounds: {lat!r}")
        if not isinstance(lon, (int, float)) or not math.isfinite(lon) or not (LON_MIN <= lon <= LON_MAX):
            raise ValueError(f"{city_id} longitude out of metropolitan France bounds: {lon!r}")

        lw = entry.get("load_weight")
        ww = entry.get("wind_weight")
        sw = entry.get("solar_weight")
        if not isinstance(lw, (int, float)) or isinstance(lw, bool) or not math.isfinite(lw) or lw < 0.0:
            raise ValueError(f"{city_id} invalid load_weight: {lw!r}")
        if not isinstance(ww, (int, float)) or isinstance(ww, bool) or not math.isfinite(ww) or ww < 0.0:
            raise ValueError(f"{city_id} invalid wind_weight: {ww!r}")
        if not isinstance(sw, (int, float)) or isinstance(sw, bool) or not math.isfinite(sw) or sw <= 0.0:
            raise ValueError(f"{city_id} invalid solar_weight: {sw!r}")
        load_sum += float(lw)
        wind_sum += float(ww)
        solar_sum += float(sw)

    missing = REQUIRED_V2_CITIES - seen_ids
    if missing:
        raise ValueError(f"cities.json missing required V2 cities: {sorted(missing)}")

    if not math.isclose(load_sum, 1.0, abs_tol=1e-6):
        raise ValueError(f"load_weight values must sum to 1.0, got {load_sum}")
    if not math.isclose(wind_sum, 1.0, abs_tol=1e-6):
        raise ValueError(f"wind_weight values must sum to 1.0, got {wind_sum}")
    if not math.isclose(solar_sum, 1.0, abs_tol=1e-6):
        raise ValueError(f"solar_weight values must sum to 1.0, got {solar_sum}")


def load_cities(path: Path | str = DEFAULT_CITIES_PATH) -> list[CitySpec]:
    """Load and validate the shared V2 city coordinate registry."""
    target = Path(path)
    payload = json.loads(target.read_text(encoding="utf-8"))
    validate_cities_payload(payload)
    return [
        CitySpec(
            id=item["id"],
            name=item["name"],
            latitude=float(item["latitude"]),
            longitude=float(item["longitude"]),
            v1_active=bool(item.get("v1_active", False)),
            load_weight=float(item["load_weight"]),
            wind_weight=float(item["wind_weight"]),
            solar_weight=float(item["solar_weight"]),
        )
        for item in payload["cities"]
    ]
