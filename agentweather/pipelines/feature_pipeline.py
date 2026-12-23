"""Hourly feature pipeline (run by GitHub Actions every hour).

1. Fetch the recent window from Open-Meteo, OpenWeather and AQICN.
2. Store the raw per-source observations in `raw_observations`.
3. Re-read the window's raw rows (so earlier AQICN/OpenWeather hours are kept),
   fuse them into one record per hour, impute gaps, engineer features.
4. Upsert `weather_features` and, for hours whose +24 h observation now
   exists, `weather_targets`.
Re-processing a multi-day window every hour heals runs that GitHub skipped.
"""
from __future__ import annotations

import pandas as pd

from .. import config, sources
from ..features import process_raw
from ..store import get_store
from ..utils import log, utcnow


def run(hours: int = config.INGEST_WINDOW_H) -> dict:
    store = get_store()
    now = utcnow().floor("h")
    window_start = now - pd.Timedelta(hours=hours)

    raw_new, status = sources.fetch_live(hours)
    for name, st in status.items():
        log.info("source %-11s %s", name, st)
    if raw_new.empty:
        raise RuntimeError(f"No source returned data: {status}")
    store.insert("raw_observations", raw_new)

    raw_hist = store.read("raw_observations", since=window_start - pd.Timedelta(hours=1))
    raw = pd.concat([raw_hist, raw_new], ignore_index=True) if not raw_hist.empty else raw_new
    raw = raw[raw["city"] == config.CITY_KEY].drop_duplicates(["city", "source", "ts"], keep="last")

    features, targets = process_raw(raw, start=window_start, end=now)
    store.insert("weather_features", features)
    store.insert("weather_targets", targets)
    store.flush()

    latest = features.iloc[-1] if not features.empty else None
    summary = {
        "window_start": str(window_start), "window_end": str(now),
        "raw_rows": int(len(raw_new)), "feature_rows": int(len(features)), "target_rows": int(len(targets)),
        "latest_feature_time": str(pd.to_datetime(latest["ts"], unit="ms", utc=True)) if latest is not None else None,
        "latest_sources": int(latest["n_sources"]) if latest is not None else 0,
        "sources": status,
    }
    log.info("Feature pipeline done: %s", summary)
    return summary
