"""AQICN / World Air Quality Index client.

Docs: https://aqicn.org/json-api/doc/ . The geo feed returns the nearest
station's US-EPA AQI plus station weather (t, h, p, w). The API has no history
endpoint, so AQICN contributes to live hours only (documented in REPORT.md).
"""
from __future__ import annotations

import pandas as pd
import requests

from ..utils import log, retry, safe_float

URL = "https://api.waqi.info/feed/geo:{lat};{lon}/"
MAX_STATION_AGE_H = 3  # older station readings are treated as a sensor gap


class AqicnError(RuntimeError):
    pass


@retry(times=3, backoff=2.0)
def _get(lat: float, lon: float, token: str) -> dict:
    resp = requests.get(URL.format(lat=lat, lon=lon), params={"token": token}, timeout=30)
    if resp.status_code >= 400:
        raise AqicnError(f"AQICN {resp.status_code}: {resp.text[:200]}")
    payload = resp.json()
    if payload.get("status") != "ok":
        raise AqicnError(f"AQICN error: {payload.get('data')}")
    return payload["data"]


def fetch_current(lat: float, lon: float, token: str) -> pd.DataFrame:
    data = _get(lat, lon, token)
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
    log.info("AQICN station '%s' AQI=%s at %s", station, row["aqi"], obs_time)
    return pd.DataFrame([row])
