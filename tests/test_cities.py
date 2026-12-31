"""Unit tests for the shared 11-city coordinate registry."""

from __future__ import annotations

import copy
import json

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
    assert sum(c.solar_weight for c in cities) == pytest.approx(1.0)
    assert all(c.solar_weight > 0.0 for c in cities)


def test_cities_coordinates_match_mobile_app_for_shared_cities() -> None:
    app_cities_path = PROJECT_ROOT / "predictempo-app" / "assets" / "config" / "cities.json"
    ref_payload = json.loads(DEFAULT_CITIES_PATH.read_text(encoding="utf-8"))
    app_payload = json.loads(app_cities_path.read_text(encoding="utf-8"))
    assert app_payload == ref_payload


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

    bad_solar_sum = copy.deepcopy(base)
    bad_solar_sum["cities"][0]["solar_weight"] = 0.99
    with pytest.raises(ValueError, match="solar_weight"):
        validate_cities_payload(bad_solar_sum)

    bad_solar_nonpos = copy.deepcopy(base)
    bad_solar_nonpos["cities"][0]["solar_weight"] = 0.0
    with pytest.raises(ValueError, match="solar_weight"):
        validate_cities_payload(bad_solar_nonpos)

    missing_solar = copy.deepcopy(base)
    del missing_solar["cities"][0]["solar_weight"]
    with pytest.raises(ValueError, match="solar_weight"):
        validate_cities_payload(missing_solar)
