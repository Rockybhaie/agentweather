"""AQICN / World Air Quality Index client.

Docs: https://aqicn.org/json-api/doc/ . The geo feed returns the nearest
station's US-EPA AQI plus station weather (t, h, p, w). The API has no history
endpoint, so AQICN contributes to live hours only (documented in REPORT.md).

"Nearest" can be very far: for Karachi the geo feed has returned a station in
Ahmedabad, about 900 km away. A station is used only if it is within
AQICN_MAX_DISTANCE_KM of the city; otherwise the stations inside a box around
the city are searched (up to 3, nearest first). A station whose last reading is
older than 3 h is offline (the Karachi US Consulate station often is), and if
no close station is current AQICN is skipped for that hour, with the reason
logged.
"""
from __future__ import annotations

import math

import pandas as pd
import requests

from .. import config
from ..utils import log, retry, safe_float

BASE = "https://api.waqi.info"
MAX_STATION_AGE_H = 3  # older station readings are treated as a sensor gap
MAX_TRIES = 3  # nearby stations to try per hour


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


def _nearby_uids(lat: float, lon: float, token: str, max_km: float) -> list[tuple[float, int, str]]:
    """(distance, uid, name) of every station inside a box around the city, nearest first."""
    d = max_km / 111.0  # degrees of latitude per km
    box = f"{lat - d},{lon - d * 1.5},{lat + d},{lon + d * 1.5}"
    stations = _get("map/bounds/", token, latlng=box) or []
    ranked = sorted(
        (distance_km(lat, lon, float(s["lat"]), float(s["lon"])), int(s["uid"]),
         str((s.get("station") or {}).get("name", s["uid"])))
        for s in stations if s.get("uid") is not None
    )
    return [r for r in ranked if r[0] <= max_km]


def _age_h(data: dict) -> float:
    t = data.get("time") or {}
    if not t.get("iso"):
        return 0.0
    return (pd.Timestamp.now(tz="UTC") - pd.Timestamp(t["iso"]).tz_convert("UTC")).total_seconds() / 3600


def _candidates(lat: float, lon: float, token: str, max_km: float):
    """Station feeds to try, nearest first: the geo feed if it is close enough,
    then up to MAX_TRIES stations from the box search."""
    geo = _get(f"feed/geo:{lat};{lon}/", token)
    dist = _station_distance(geo, lat, lon)
    seen = set()
    if dist <= max_km:
        seen.add(geo.get("idx"))
        yield dist, geo
    else:
        name = (geo.get("city") or {}).get("name", "unknown")
        log.warning("AQICN nearest station '%s' is %.0f km away (> %.0f km); searching closer stations",
                    name, dist, max_km)
    tries = 0
    for dist, uid, name in _nearby_uids(lat, lon, token, max_km):
        if uid in seen or tries >= MAX_TRIES:
            continue
        tries += 1
        try:
            yield dist, _get(f"feed/@{uid}/", token)
        except AqicnError as exc:
            log.warning("AQICN station '%s' (@%s) failed: %s", name, uid, exc)


def fetch_current(lat: float, lon: float, token: str) -> pd.DataFrame:
    max_km = config.AQICN_MAX_DISTANCE_KM
    data, dist, checked = None, None, 0
    for dist, feed in _candidates(lat, lon, token, max_km):
        checked += 1
        name = (feed.get("city") or {}).get("name", "unknown")
        age = _age_h(feed)
        if age > MAX_STATION_AGE_H or str(feed.get("aqi", "-")).strip() in ("-", ""):
            log.warning("AQICN station '%s' (%.0f km) has no current reading (last %.1f h ago) -> offline, skipped",
                        name, dist, age)
            continue
        data = feed
        break
    if data is None:
        log.warning("No AQICN station within %.0f km of the city has a current reading (%d checked) "
                    "-> AQICN skipped this hour", max_km, checked)
        return pd.DataFrame(columns=["datetime", "source"])
    iaqi = data.get("iaqi") or {}

    def v(key):
        return safe_float((iaqi.get(key) or {}).get("v"))

    t = data.get("time") or {}
    obs_time = pd.Timestamp(t["iso"]).tz_convert("UTC") if t.get("iso") else pd.Timestamp.now(tz="UTC")
    station = (data.get("city") or {}).get("name", "unknown")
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
