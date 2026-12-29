"""AQICN station selection: never use a station far from the city."""
import pandas as pd

from agentweather.sources import aqicn

KARACHI = (24.8607, 67.0011)


def _feed(name, lat, lon, aqi=120):
    return {"aqi": aqi, "city": {"name": name, "geo": [lat, lon]},
            "time": {"iso": pd.Timestamp.now(tz="UTC").floor("h").isoformat()},
            "iaqi": {"t": {"v": 22}, "h": {"v": 60}}}


class FakeResponse:
    status_code = 200

    def __init__(self, data):
        self._data = data

    def json(self):
        return {"status": "ok", "data": self._data}


def _patch(monkeypatch, routes):
    calls = []

    def fake_get(url, params=None, timeout=None):
        path = url.replace(aqicn.BASE + "/", "")
        calls.append(path)
        for prefix, data in routes.items():
            if path.startswith(prefix):
                return FakeResponse(data)
        raise AssertionError(f"unexpected AQICN call {path}")

    monkeypatch.setattr(aqicn.requests, "get", fake_get)
    return calls


def test_far_nearest_station_is_replaced_by_a_close_one(monkeypatch):
    calls = _patch(monkeypatch, {
        "feed/geo:": _feed("SAC ISRO Bopal, Ahmedabad, India", 23.03, 72.47),  # ~ 590 km away
        "map/bounds/": [{"uid": 7, "lat": 24.90, "lon": 67.05, "aqi": "130"},
                        {"uid": 8, "lat": 25.40, "lon": 68.36, "aqi": "90"}],
        "feed/@7/": _feed("Karachi station", 24.90, 67.05, aqi=130),
    })
    df = aqicn.fetch_current(*KARACHI, token="t")
    assert len(df) == 1 and df["aqi"].iloc[0] == 130
    assert calls == ["feed/geo:24.8607;67.0011/", "map/bounds/", "feed/@7/"]


def test_no_station_near_the_city_means_no_aqicn_row(monkeypatch):
    _patch(monkeypatch, {
        "feed/geo:": _feed("SAC ISRO Bopal, Ahmedabad, India", 23.03, 72.47),
        "map/bounds/": [],
    })
    assert aqicn.fetch_current(*KARACHI, token="t").empty


def test_close_station_is_used_directly(monkeypatch):
    calls = _patch(monkeypatch, {"feed/geo:": _feed("Karachi US consulate", 24.84, 67.03, aqi=155)})
    df = aqicn.fetch_current(*KARACHI, token="t")
    assert df["aqi"].iloc[0] == 155 and calls == ["feed/geo:24.8607;67.0011/"]


def test_distance_km():
    assert 580 < aqicn.distance_km(*KARACHI, 23.03, 72.47) < 600
