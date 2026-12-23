"""Metric post-processing, evaluation (RMSE / MAE / R²) and frame assembly."""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import config
from .features import FEATURE_COLS
from .utils import angular_diff, sincos_to_deg


def finalize(metric: str, arr: np.ndarray) -> np.ndarray:
    """Model output (n, k) -> physical values (n,) with bounds enforced."""
    arr = np.asarray(arr, dtype=float)
    if arr.ndim == 1:
        arr = arr[:, None]
    if metric == "wind_direction":
        return sincos_to_deg(arr[:, 0], arr[:, 1])
    v = arr[:, 0]
    if metric == "rain_probability":
        return np.clip(v, 0.0, 1.0)
    if metric == "humidity":
        return np.clip(v, 0.0, 100.0)
    if metric in ("aqi", "precipitation", "uv_index", "wind_speed"):
        return np.clip(v, 0.0, None)
    return v


def score(metric: str, y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    """RMSE, MAE and R² on physical values. Wind direction uses angular error
    (R² compares squared angular error with spread around the circular mean)."""
    t = finalize(metric, y_true)
    p = finalize(metric, y_pred)
    ok = np.isfinite(t) & np.isfinite(p)
    t, p = t[ok], p[ok]
    if len(t) == 0:
        return {"rmse": np.nan, "mae": np.nan, "r2": np.nan, "n": 0}
    if metric == "wind_direction":
        err = angular_diff(p, t)
        mean_dir = sincos_to_deg(np.mean(np.sin(np.deg2rad(t))), np.mean(np.cos(np.deg2rad(t))))
        ss_tot = np.sum(angular_diff(t, mean_dir) ** 2)
    else:
        err = p - t
        ss_tot = np.sum((t - t.mean()) ** 2)
    ss_res = np.sum(err ** 2)
    return {
        "rmse": float(np.sqrt(np.mean(err ** 2))),
        "mae": float(np.mean(np.abs(err))),
        "r2": float(1 - ss_res / ss_tot) if ss_tot > 0 else np.nan,
        "n": int(len(t)),
    }


def abs_errors(metric: str, y_true, y_pred) -> np.ndarray:
    t, p = finalize(metric, y_true), finalize(metric, y_pred)
    return np.abs(angular_diff(p, t)) if metric == "wind_direction" else np.abs(p - t)


def build_frame(features: pd.DataFrame, targets: pd.DataFrame | None = None) -> pd.DataFrame:
    """Join features and targets on `ts` and put them on a complete hourly grid
    (index: tz-aware UTC). Missing feature rows are forward-filled and flagged."""
    if features is None or features.empty:
        return pd.DataFrame()
    f = features.drop_duplicates("ts", keep="last").copy()
    f.index = pd.DatetimeIndex(pd.to_datetime(f["ts"].to_numpy(), unit="ms", utc=True), name="time")
    f = f.sort_index()
    if targets is not None and not targets.empty:
        tcols = [c for c in config.TARGET_COLS + ["target_long_gap"] if c in targets.columns]
        t = targets.drop_duplicates("ts", keep="last").set_index("ts")[tcols]
        f = f.join(t, on="ts")
    for c in config.TARGET_COLS:
        if c not in f:
            f[c] = np.nan
    if "target_long_gap" not in f:
        f["target_long_gap"] = 0
    grid = pd.date_range(f.index.min(), f.index.max(), freq="h", tz="UTC")
    missing = grid.difference(f.index)
    f = f.reindex(grid)
    f["row_filled"] = f.index.isin(missing).astype(int)
    fill_cols = [c for c in FEATURE_COLS + ["wind_direction"] if c in f.columns]
    f[fill_cols] = f[fill_cols].ffill()
    f["ts"] = (f.index.astype("int64") // 1_000_000).astype("int64")
    # targets from long imputed gaps or for filled rows are not trustworthy
    bad = (f["target_long_gap"].fillna(0) > 0) | (f["row_filled"] > 0)
    f.loc[bad, config.TARGET_COLS] = np.nan
    return f
