"""OpenWeather client: current weather + Air Pollution API (current & history).

Docs: https://openweathermap.org/current and https://openweathermap.org/api/air-pollution
Pollutant concentrations (ug/m3) are converted to the US EPA AQI.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import requests

from ..aqi import us_aqi_from_concentrations
from ..utils import log, retry, safe_float

BASE = "https://api.openweathermap.org/data/2.5"
COMPONENTS = {"pm2_5": "pm2_5", "pm10": "pm10", "o3": "o3", "no2": "no2", "so2": "so2", "co": "co"}


class OpenWeatherError(RuntimeError):
    pass


@retry(times=3, backoff=2.0)
def _get(path: str, params: dict) -> dict:
    resp = requests.get(f"{BASE}/{path}", params=params, timeout=30)
    if resp.status_code == 401:
        raise OpenWeatherError("OpenWeather rejected the API key (401). New keys can take up to 2 hours to activate.")
    if resp.status_code >= 400:
        raise OpenWeatherError(f"OpenWeather {resp.status_code}: {resp.text[:200]}")
    return resp.json()


def dew_point(temp_c: float, rh: float) -> float:
    """Magnus formula (OpenWeather's free current endpoint has no dew point)."""
    if np.isnan(temp_c) or np.isnan(rh) or rh <= 0:
        return np.nan
    a, b = 17.62, 243.12
    gamma = np.log(rh / 100.0) + a * temp_c / (b + temp_c)
    return float(b * gamma / (a - gamma))


def fetch_current_weather(lat: float, lon: float, api_key: str) -> pd.DataFrame:
    data = _get("weather", {"lat": lat, "lon": lon, "appid": api_key, "units": "metric"})
    main, wind = data.get("main", {}), data.get("wind", {})
    rain = (data.get("rain") or {}).get("1h", 0.0)  # field is absent when it is not raining
    temp, rh = safe_float(main.get("temp")), safe_float(main.get("humidity"))
    row = {
        "datetime": pd.to_datetime(int(data["dt"]), unit="s", utc=True),
        "temperature": temp,
        "humidity": rh,
        "pressure": safe_float(main.get("sea_level", main.get("pressure"))),
        "wind_speed": safe_float(wind.get("speed")),
        "wind_direction": safe_float(wind.get("deg")),
        "cloud_cover": safe_float((data.get("clouds") or {}).get("all")),
        "precipitation": safe_float(rain, 0.0),
        "dew_point": dew_point(temp, rh),
    }
    return pd.DataFrame([row])


def _pollution_frame(payload: dict) -> pd.DataFrame:
    rows = []
    for item in payload.get("list", []):
        comp = item.get("components", {})
        row = {"datetime": pd.to_datetime(int(item["dt"]), unit="s", utc=True)}
        for src, dst in COMPONENTS.items():
            row[dst] = safe_float(comp.get(src))
        rows.append(row)
    if not rows:
        return pd.DataFrame(columns=["datetime", *COMPONENTS.values(), "aqi"])
    df = pd.DataFrame(rows).sort_values("datetime").drop_duplicates("datetime").set_index("datetime")
    df["aqi"] = us_aqi_from_concentrations(df, rolling=True)
    return df.reset_index()


def fetch_air_pollution_history(lat: float, lon: float, api_key: str, start, end) -> pd.DataFrame:
    """Hourly pollutant history (free tier, available since late 2020)."""
    start, end = pd.Timestamp(start), pd.Timestamp(end)
    frames = []
    cur = start
    while cur < end:  # chunk requests to keep payloads small
        nxt = min(cur + pd.Timedelta(days=90), end)
        log.info("OpenWeather air pollution history %s -> %s", cur.date(), nxt.date())
        frames.append(_pollution_frame(_get("air_pollution/history", {
            "lat": lat, "lon": lon, "appid": api_key, "start": int(cur.timestamp()), "end": int(nxt.timestamp())})))
        cur = nxt
    if not frames:
        return pd.DataFrame()
    return pd.concat(frames, ignore_index=True).drop_duplicates("datetime", keep="last")


def fetch_air_pollution_current(lat: float, lon: float, api_key: str) -> pd.DataFrame:
    return _pollution_frame(_get("air_pollution", {"lat": lat, "lon": lon, "appid": api_key}))


def fetch_recent(lat: float, lon: float, api_key: str, hours: int = 96) -> pd.DataFrame:
    """Air-pollution history for the window plus the current weather observation,
    merged per hour. AQI uses 24 h/8 h rolling means, so history is fetched
    with a 24 h lead-in."""
    now = pd.Timestamp.now(tz="UTC")
    pol = fetch_air_pollution_history(lat, lon, api_key, now - pd.Timedelta(hours=hours + 24), now)
    try:
        cur = fetch_air_pollution_current(lat, lon, api_key)
        pol = pd.concat([pol, cur], ignore_index=True).drop_duplicates("datetime", keep="last")
    except Exception as exc:
        log.warning("OpenWeather current air pollution failed: %s", exc)
    if not pol.empty:
        pol = pol.sort_values("datetime").set_index("datetime")
        pol["aqi"] = us_aqi_from_concentrations(pol, rolling=True)
        pol = pol.reset_index()
        pol = pol[pol["datetime"] >= now - pd.Timedelta(hours=hours)]
    weather = fetch_current_weather(lat, lon, api_key)
    for df in (pol, weather):
        if not df.empty:
            df["datetime"] = pd.to_datetime(df["datetime"], utc=True).dt.floor("h")
    df = pol.merge(weather, on="datetime", how="outer") if not pol.empty else weather
    df["source"] = "openweather"
    return df


def fetch_history(lat: float, lon: float, api_key: str, start, end) -> pd.DataFrame:
    """Backfill: OpenWeather's free tier only has history for air pollution."""
    df = fetch_air_pollution_history(lat, lon, api_key, start, end)
    if not df.empty:
        df["datetime"] = pd.to_datetime(df["datetime"], utc=True).dt.floor("h")
        df["source"] = "openweather"
    return df
