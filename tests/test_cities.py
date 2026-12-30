"""Unit tests for the shared 11-city coordinate registry."""

from __future__ import annotations

import copy
import json
import re

import pytest

from predictempo.data.cities import DEFAULT_CITIES_PATH, load_cities, validate_cities_payload
from predictempo.data.paths import PROJECT_ROOT


def test_cities_registry_valid_and_has_11_cities() -> None:
    cities = load_cities()
    assert len(cities) == 11
    ids = {c.id for c in cities}
    assert {"REIMS", "RENNES"}.issubset(ids)
    assert sum(1 for c in cities if c.v1_active) == 9
    assert sum(c.load_weight for c in cities) == pytest.approx(1.0)
    assert sum(c.wind_weight for c in cities) == pytest.approx(1.0)


def test_cities_coordinates_match_mobile_app_for_shared_cities() -> None:
    app_file = PROJECT_ROOT / "predictempo-app" / "services" / "weatherForecastRetriever.tsx"
    text = app_file.read_text(encoding="utf-8")
    matches = re.findall(r'"([A-Z]+)":\s*new Coordinate\(([^,]+),\s*([^)]+)\)', text)
    app_coords = {city: (float(lat), float(lon)) for city, lat, lon in matches}

    cities = {c.id: c for c in load_cities()}
    for city_id, spec in cities.items():
        if city_id == "REIMS":
            # REIMS was missing from V1 mobile app and is added in V2
            assert (spec.latitude, spec.longitude) == (49.258329, 4.031696)
        else:
            assert city_id in app_coords
            assert (spec.latitude, spec.longitude) == pytest.approx(app_coords[city_id])


def test_validate_cities_rejects_out_of_bounds_or_bad_weights() -> None:
    base = json.loads(DEFAULT_CITIES_PATH.read_text(encoding="utf-8"))

    bad_lat = copy.deepcopy(base)
    bad_lat["cities"][0]["latitude"] = 10.0
    with pytest.raises(ValueError, match="latitude"):
        validate_cities_payload(bad_lat)

    bad_weight = copy.deepcopy(base)
    bad_weight["cities"][0]["wind_weight"] = 0.99
    with pytest.raises(ValueError, match="wind_weight"):
        validate_cities_payload(bad_weight)
