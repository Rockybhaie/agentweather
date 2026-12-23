"""Data-source adapters. Every adapter returns a frame in the shared raw schema:
`datetime` (UTC, hourly), `source`, and any subset of config.RAW_VARS."""
from __future__ import annotations

from datetime import date

import numpy as np
import pandas as pd

from .. import config
from ..utils import log, naive_utc, to_ms, utcnow
from . import aqicn, openmeteo, openweather


def to_raw_schema(df: pd.DataFrame, source: str | None = None) -> pd.DataFrame:
    """Normalise to the raw_observations feature-group schema."""
    if df is None or df.empty:
        return pd.DataFrame(columns=["city", "source", "ts", "datetime", *config.RAW_VARS, "ingested_at"])
    out = pd.DataFrame()
    dt = pd.to_datetime(df["datetime"], utc=True).dt.floor("h")
    out["city"] = [config.CITY_KEY] * len(df)
    out["source"] = source or df["source"].astype(str).values
    out["ts"] = (dt.astype("int64") // 1_000_000).astype("int64").values
    out["datetime"] = naive_utc(dt).values
    for var in config.RAW_VARS:
        out[var] = pd.to_numeric(df[var], errors="coerce").astype(float).values if var in df else np.nan
    out["ingested_at"] = naive_utc(utcnow())
    out = out.dropna(subset=config.RAW_VARS, how="all")
    return out.drop_duplicates(["city", "source", "ts"], keep="last").reset_index(drop=True)


def fetch_live(hours: int = config.INGEST_WINDOW_H) -> tuple[pd.DataFrame, dict]:
    """Fetch the recent window from every configured source.

    Returns (raw frame, status dict). A failing source never stops the run:
    its absence is recorded and the hour is fused/imputed from the others.
    """
    frames, status = [], {}
    lat, lon = config.CITY_LAT, config.CITY_LON

    try:
        frames.append(to_raw_schema(openmeteo.fetch_recent(lat, lon, hours), "openmeteo"))
        status["openmeteo"] = f"ok ({len(frames[-1])} rows)"
    except Exception as exc:
        status["openmeteo"] = f"error: {exc}"
        log.error("Open-Meteo failed: %s", exc)

    if config.OPENWEATHER_API_KEY:
        try:
            frames.append(to_raw_schema(openweather.fetch_recent(lat, lon, config.OPENWEATHER_API_KEY, hours), "openweather"))
            status["openweather"] = f"ok ({len(frames[-1])} rows)"
        except Exception as exc:
            status["openweather"] = f"error: {exc}"
            log.error("OpenWeather failed: %s", exc)
    else:
        status["openweather"] = "skipped: OPENWEATHER_API_KEY not set"

    if config.AQICN_TOKEN:
        try:
            frames.append(to_raw_schema(aqicn.fetch_current(lat, lon, config.AQICN_TOKEN), "aqicn"))
            status["aqicn"] = f"ok ({len(frames[-1])} rows)"
        except Exception as exc:
            status["aqicn"] = f"error: {exc}"
            log.error("AQICN failed: %s", exc)
    else:
        status["aqicn"] = "skipped: AQICN_TOKEN not set"

    frames = [f for f in frames if not f.empty]
    raw = pd.concat(frames, ignore_index=True) if frames else to_raw_schema(None)
    return raw, status


def fetch_history(start: date, end: date) -> tuple[pd.DataFrame, dict]:
    """Historical raw data for the backfill (Open-Meteo + OpenWeather air pollution)."""
    frames, status = [], {}
    lat, lon = config.CITY_LAT, config.CITY_LON
    try:
        frames.append(to_raw_schema(openmeteo.fetch_range(lat, lon, start, end), "openmeteo"))
        status["openmeteo"] = f"ok ({len(frames[-1])} rows)"
    except Exception as exc:
        status["openmeteo"] = f"error: {exc}"
        log.error("Open-Meteo history failed: %s", exc)
    if config.OPENWEATHER_API_KEY:
        try:
            ow = openweather.fetch_history(lat, lon, config.OPENWEATHER_API_KEY,
                                           pd.Timestamp(start, tz="UTC"), pd.Timestamp(end, tz="UTC") + pd.Timedelta(days=1))
            frames.append(to_raw_schema(ow, "openweather"))
            status["openweather"] = f"ok ({len(frames[-1])} rows)"
        except Exception as exc:
            status["openweather"] = f"error: {exc}"
            log.error("OpenWeather history failed: %s", exc)
    else:
        status["openweather"] = "skipped: OPENWEATHER_API_KEY not set"
    status["aqicn"] = "skipped: AQICN has no history API (live hours only)"
    frames = [f for f in frames if not f.empty]
    raw = pd.concat(frames, ignore_index=True) if frames else to_raw_schema(None)
    return raw, status


__all__ = ["fetch_live", "fetch_history", "to_raw_schema", "openmeteo", "openweather", "aqicn", "to_ms"]
