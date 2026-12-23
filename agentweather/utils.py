"""Small shared helpers: logging, time handling, ids, circular math."""
from __future__ import annotations

import json
import logging
import os
import sys
import time
import uuid
from datetime import datetime, timezone
from functools import wraps

import numpy as np
import pandas as pd


def get_logger(name: str = "agentweather") -> logging.Logger:
    logger = logging.getLogger(name)
    if not logger.handlers:
        handler = logging.StreamHandler(sys.stdout)
        handler.setFormatter(logging.Formatter("%(asctime)s | %(levelname)-7s | %(name)s | %(message)s"))
        logger.addHandler(handler)
        logger.setLevel(os.getenv("AW_LOG_LEVEL", "INFO"))
        logger.propagate = False
    return logger


log = get_logger()


def utcnow() -> pd.Timestamp:
    return pd.Timestamp.now(tz="UTC")


def hour_floor(ts) -> pd.Timestamp:
    t = pd.Timestamp(ts)
    if t.tzinfo is None:
        t = t.tz_localize("UTC")
    return t.tz_convert("UTC").floor("h")


def to_ms(ts) -> int:
    t = pd.Timestamp(ts)
    if t.tzinfo is None:
        t = t.tz_localize("UTC")
    return int(t.value // 1_000_000)


def ms_to_ts(ms) -> pd.Timestamp:
    return pd.to_datetime(int(ms), unit="ms", utc=True)


def naive_utc(series_or_ts):
    """Return tz-naive UTC timestamps (the format written to the feature store)."""
    if isinstance(series_or_ts, (pd.Series, pd.DatetimeIndex)):
        s = pd.to_datetime(series_or_ts, utc=True)
        return s.dt.tz_localize(None) if isinstance(s, pd.Series) else s.tz_localize(None)
    t = pd.Timestamp(series_or_ts)
    if t.tzinfo is None:
        return t
    return t.tz_convert("UTC").tz_localize(None)


def new_id(prefix: str = "") -> str:
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S")
    return f"{prefix}{stamp}-{uuid.uuid4().hex[:8]}"


def dumps(obj) -> str:
    def default(o):
        if isinstance(o, (np.integer,)):
            return int(o)
        if isinstance(o, (np.floating,)):
            return None if np.isnan(o) else float(o)
        if isinstance(o, (pd.Timestamp, datetime)):
            return o.isoformat()
        if isinstance(o, np.ndarray):
            return o.tolist()
        return str(o)

    return json.dumps(obj, default=default, ensure_ascii=False)


def safe_float(x, default=np.nan) -> float:
    try:
        if x is None or x == "-" or x == "":
            return default
        return float(x)
    except (TypeError, ValueError):
        return default


# ---------------------------------------------------------------- circular math
def deg_to_sincos(deg):
    rad = np.deg2rad(np.asarray(deg, dtype=float))
    return np.sin(rad), np.cos(rad)


def sincos_to_deg(s, c):
    return (np.rad2deg(np.arctan2(np.asarray(s, float), np.asarray(c, float))) + 360.0) % 360.0


def angular_diff(a_deg, b_deg):
    """Smallest signed difference a-b in degrees, in [-180, 180)."""
    d = (np.asarray(a_deg, float) - np.asarray(b_deg, float) + 180.0) % 360.0 - 180.0
    return d


def compass(deg: float) -> str:
    if deg is None or (isinstance(deg, float) and np.isnan(deg)):
        return "n/a"
    names = ["N", "NNE", "NE", "ENE", "E", "ESE", "SE", "SSE", "S", "SSW", "SW", "WSW", "W", "WNW", "NW", "NNW"]
    return names[int((float(deg) % 360) / 22.5 + 0.5) % 16]


def in_sector(deg, start: float, end: float):
    deg = np.asarray(deg, float) % 360
    if start <= end:
        return (deg >= start) & (deg <= end)
    return (deg >= start) | (deg <= end)


def retry(times: int = 3, backoff: float = 2.0, exceptions=(Exception,)):
    def deco(fn):
        @wraps(fn)
        def wrapper(*args, **kwargs):
            last = None
            for attempt in range(times):
                try:
                    return fn(*args, **kwargs)
                except exceptions as exc:  # noqa: PERF203
                    last = exc
                    if attempt < times - 1:
                        time.sleep(backoff ** attempt)
            raise last

        return wrapper

    return deco


def set_github_output(name: str, value: str) -> None:
    """Expose a value to later GitHub Actions steps/jobs (no-op outside Actions)."""
    path = os.getenv("GITHUB_OUTPUT")
    if path:
        with open(path, "a", encoding="utf-8") as fh:
            fh.write(f"{name}={value}\n")


def gh_annotation(level: str, title: str, message: str) -> None:
    if os.getenv("GITHUB_ACTIONS") == "true":
        print(f"::{level} title={title}::{message}")
