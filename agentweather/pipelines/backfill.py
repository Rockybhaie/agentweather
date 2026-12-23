"""Historical backfill: run the *same* feature pipeline over past dates.

Raw history comes from Open-Meteo (weather + CAMS air quality + UV) and the
OpenWeather Air Pollution history API; AQICN has no history API and joins
from the first live hour. Targets are created by shifting observations 24 h
ahead; the newest 24 h have no target yet and are only used for forecasting.
"""
from __future__ import annotations

from datetime import timedelta

import pandas as pd

from .. import config, sources
from ..features import process_raw
from ..store import get_store
from ..utils import log, utcnow


def run(days: int = config.BACKFILL_DAYS, wait: bool = True) -> dict:
    store = get_store()
    now = utcnow().floor("h")
    start_date = (now - pd.Timedelta(days=days)).date()
    raw, status = sources.fetch_history(start_date, now.date())
    # add the live sources for the most recent hours (AQICN/OpenWeather current)
    try:
        live, live_status = sources.fetch_live(48)
        raw = pd.concat([raw, live], ignore_index=True)
        status.update({f"live_{k}": v for k, v in live_status.items()})
    except Exception as exc:  # pragma: no cover
        log.warning("Live fetch during backfill failed: %s", exc)
    raw = raw.drop_duplicates(["city", "source", "ts"], keep="last")
    for name, st in status.items():
        log.info("backfill source %-16s %s", name, st)
    if raw.empty:
        raise RuntimeError(f"Backfill fetched no data: {status}")

    store.insert("raw_observations", raw)
    start_ts = pd.Timestamp(start_date, tz="UTC")
    features, targets = process_raw(raw, start=start_ts, end=now)
    store.insert("weather_features", features)
    store.insert("weather_targets", targets)
    # wait for Hopsworks materialisation so the training job can read the data
    store.flush(wait=wait)
    summary = {
        "start": str(start_ts), "end": str(now), "raw_rows": int(len(raw)),
        "feature_rows": int(len(features)), "target_rows": int(len(targets)),
        "rows_without_target": int(len(features) - len(targets)),
        "imputed_cells": int(features["n_imputed"].sum()) if not features.empty else 0,
        "sources": status,
    }
    log.info("Backfill done: %s", summary)
    return summary


__all__ = ["run", "timedelta"]
