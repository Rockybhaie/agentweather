"""AQICN / World Air Quality Index client.

Docs: https://aqicn.org/json-api/doc/ . The geo feed returns the nearest
station's US-EPA AQI plus station weather (t, h, p, w). The API has no history
endpoint, so AQICN contributes to live hours only (documented in REPORT.md).

"Nearest" can be very far: for Karachi the geo feed has returned a station in
Ahmedabad, about 900 km away. A station is used only if it is within
AQICN_MAX_DISTANCE_KM of the city; otherwise the stations inside a box around
the city are searched, and if there is none AQICN is skipped for that hour.
"""
from __future__ import annotations

import math

import pandas as pd
import requests

from .. import config
from ..utils import log, retry, safe_float

BASE = "https://api.waqi.info"
MAX_STATION_AGE_H = 3  # older station readings are treated as a sensor gap


class AqicnError(RuntimeError):
    pass


@retry(times=3, backoff=2.0)
def _get(path: str, token: str, **params) -> dict | list:
    resp = requests.get(f"{BASE}/{path}", params={"token": token, **params}, timeout=30)
    if resp.status_code >= 400:
        raise AqicnError(f"AQICN {resp.status_code}: {resp.text[:200]}")
    payload = resp.json()
    if payload.get("status") != "ok":
        raise AqicnError(f"AQICN error: {payload.get('data')}")
    return payload["data"]


def distance_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Great-circle distance (haversine)."""
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp, dl = p2 - p1, math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 6371.0 * 2 * math.asin(math.sqrt(a))


def _station_distance(data: dict, lat: float, lon: float) -> float:
    geo = (data.get("city") or {}).get("geo") or []
    try:
        return distance_km(lat, lon, float(geo[0]), float(geo[1]))
    except (IndexError, TypeError, ValueError):
        return float("inf")


def _nearby_station(lat: float, lon: float, token: str, max_km: float) -> dict | None:
    """Feed of the nearest station inside a box around the city, if any."""
    d = max_km / 111.0  # degrees of latitude per km
    box = f"{lat - d},{lon - d * 1.5},{lat + d},{lon + d * 1.5}"
    stations = _get("map/bounds/", token, latlng=box) or []
    ranked = sorted(
        (distance_km(lat, lon, float(s["lat"]), float(s["lon"])), s["uid"])
        for s in stations if s.get("uid") is not None and str(s.get("aqi", "-")).strip() not in ("-", "")
    )
    for dist, uid in ranked:
        if dist > max_km:
            break
        try:
            return _get(f"feed/@{uid}/", token)
        except AqicnError as exc:
            log.warning("AQICN station @%s failed: %s", uid, exc)
    return None


def fetch_current(lat: float, lon: float, token: str) -> pd.DataFrame:
    max_km = config.AQICN_MAX_DISTANCE_KM
    data = _get(f"feed/geo:{lat};{lon}/", token)
    dist = _station_distance(data, lat, lon)
    if dist > max_km:
        name = (data.get("city") or {}).get("name", "unknown")
        log.warning("AQICN nearest station '%s' is %.0f km away (> %.0f km); searching closer stations",
                    name, dist, max_km)
        data = _nearby_station(lat, lon, token, max_km)
        if data is None:
            log.warning("No AQICN station within %.0f km of the city -> AQICN skipped this hour", max_km)
            return pd.DataFrame(columns=["datetime", "source"])
        dist = _station_distance(data, lat, lon)
    iaqi = data.get("iaqi") or {}

    def v(key):
        return safe_float((iaqi.get(key) or {}).get("v"))

    t = data.get("time") or {}
    if t.get("iso"):
        obs_time = pd.Timestamp(t["iso"]).tz_convert("UTC")
    else:
        obs_time = pd.Timestamp.now(tz="UTC")
    now = pd.Timestamp.now(tz="UTC")
    age_h = (now - obs_time).total_seconds() / 3600
    station = (data.get("city") or {}).get("name", "unknown")
    if age_h > MAX_STATION_AGE_H:
        log.warning("AQICN station '%s' reading is %.1f h old -> treated as missing", station, age_h)
        return pd.DataFrame(columns=["datetime", "source"])
    row = {
        "datetime": obs_time.floor("h"),
        "aqi": safe_float(data.get("aqi")),
        "temperature": v("t"),
        "humidity": v("h"),
        "pressure": v("p"),
        "wind_speed": v("w"),
        "dew_point": v("dew"),
        "source": "aqicn",
    }
    log.info("AQICN station '%s' (%.0f km away) AQI=%s at %s", station, dist, row["aqi"], obs_time)
    return pd.DataFrame([row])
