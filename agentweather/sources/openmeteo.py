"""Open-Meteo client (no API key needed).

Open-Meteo is used as the long-history source: it provides hourly reanalysis
weather (ERA5) and CAMS air-quality history including UV index, which lets the
same feature pipeline be backfilled for past dates. It is also queried on every
hourly run (last few days) so missed GitHub Actions runs heal automatically.
"""
from __future__ import annotations

from datetime import date, timedelta

import numpy as np
import pandas as pd
import requests

from ..utils import log, retry

ARCHIVE_URL = "https://archive-api.open-meteo.com/v1/archive"
FORECAST_URL = "https://api.open-meteo.com/v1/forecast"
AIR_URL = "https://air-quality-api.open-meteo.com/v1/air-quality"

WEATHER_VARS = {
    "temperature_2m": "temperature",
    "relative_humidity_2m": "humidity",
    "dew_point_2m": "dew_point",
    "precipitation": "precipitation",
    "pressure_msl": "pressure",
    "cloud_cover": "cloud_cover",
    "wind_speed_10m": "wind_speed",
    "wind_direction_10m": "wind_direction",
}
AIR_VARS = {
    "us_aqi": "aqi",
    "pm2_5": "pm2_5",
    "pm10": "pm10",
    "ozone": "o3",
    "nitrogen_dioxide": "no2",
    "sulphur_dioxide": "so2",
    "carbon_monoxide": "co",
    "uv_index": "uv_index",
}


@retry(times=4, backoff=3.0)
def _get(url: str, params: dict) -> dict:
    resp = requests.get(url, params=params, timeout=60)
    if resp.status_code >= 400:
        raise RuntimeError(f"Open-Meteo {resp.status_code}: {resp.text[:200]}")
    return resp.json()


def _to_frame(payload: dict, mapping: dict) -> pd.DataFrame:
    hourly = payload.get("hourly") or {}
    if not hourly.get("time"):
        return pd.DataFrame(columns=["datetime", *mapping.values()])
    df = pd.DataFrame({"datetime": pd.to_datetime(hourly["time"], utc=True)})
    for src, dst in mapping.items():
        df[dst] = pd.to_numeric(pd.Series(hourly.get(src, [np.nan] * len(df))), errors="coerce").astype(float)
    return df


def _date_chunks(start: date, end: date, days: int):
    cur = start
    while cur <= end:
        nxt = min(cur + timedelta(days=days - 1), end)
        yield cur, nxt
        cur = nxt + timedelta(days=1)


def fetch_weather(lat: float, lon: float, start: date, end: date) -> pd.DataFrame:
    """Hourly weather between two dates (inclusive). Uses the ERA5 archive for
    older data and the forecast API's recent-past data for the last ~10 days."""
    today = pd.Timestamp.now(tz="UTC").date()
    archive_end = min(end, today - timedelta(days=10))
    frames = []
    common = {"latitude": lat, "longitude": lon, "hourly": ",".join(WEATHER_VARS),
              "wind_speed_unit": "ms", "timezone": "GMT"}
    if start <= archive_end:
        for a, b in _date_chunks(start, archive_end, 366):
            log.info("Open-Meteo archive weather %s -> %s", a, b)
            frames.append(_to_frame(_get(ARCHIVE_URL, {**common, "start_date": a.isoformat(), "end_date": b.isoformat()}), WEATHER_VARS))
    recent_start = max(start, archive_end + timedelta(days=1))
    if recent_start <= end:
        log.info("Open-Meteo recent weather %s -> %s", recent_start, end)
        frames.append(_to_frame(_get(FORECAST_URL, {**common, "start_date": recent_start.isoformat(), "end_date": end.isoformat()}), WEATHER_VARS))
    if not frames:
        return pd.DataFrame(columns=["datetime", *WEATHER_VARS.values()])
    return pd.concat(frames, ignore_index=True).drop_duplicates("datetime", keep="last")


def fetch_air_quality(lat: float, lon: float, start: date, end: date) -> pd.DataFrame:
    frames = []
    for a, b in _date_chunks(start, end, 92):
        log.info("Open-Meteo air quality %s -> %s", a, b)
        payload = _get(AIR_URL, {"latitude": lat, "longitude": lon, "hourly": ",".join(AIR_VARS),
                                 "timezone": "GMT", "start_date": a.isoformat(), "end_date": b.isoformat()})
        frames.append(_to_frame(payload, AIR_VARS))
    if not frames:
        return pd.DataFrame(columns=["datetime", *AIR_VARS.values()])
    return pd.concat(frames, ignore_index=True).drop_duplicates("datetime", keep="last")


def fetch_range(lat: float, lon: float, start: date, end: date) -> pd.DataFrame:
    """Weather + air quality merged on the hour; rows in the future are dropped
    so forecasts are never mistaken for observations."""
    weather = fetch_weather(lat, lon, start, end)
    try:
        air = fetch_air_quality(lat, lon, start, end)
    except Exception as exc:  # air quality history is shorter than weather history
        log.warning("Open-Meteo air quality unavailable for %s..%s: %s", start, end, exc)
        air = pd.DataFrame(columns=["datetime", *AIR_VARS.values()])
    df = weather.merge(air, on="datetime", how="outer")
    now = pd.Timestamp.now(tz="UTC").floor("h")
    df = df[df["datetime"] <= now].sort_values("datetime").reset_index(drop=True)
    df["source"] = "openmeteo"
    return df


def fetch_recent(lat: float, lon: float, hours: int = 96) -> pd.DataFrame:
    now = pd.Timestamp.now(tz="UTC")
    start = (now - pd.Timedelta(hours=hours)).date()
    return fetch_range(lat, lon, start, now.date())
