"""Source fusion and missing-value imputation.

Fusion (one record per UTC hour)
--------------------------------
* Every source is floored to the hour and stored separately in
  `raw_observations` (source is part of the primary key), so nothing is lost.
* For each variable the fused value is the **mean of the sources that report
  it for that hour** (circular mean for wind direction). `n_sources` records
  how many sources contributed to the hour.

Imputation (documented strategy, applied per variable in this order)
--------------------------------------------------------------------
1. Reindex to a complete hourly grid so gaps become explicit NaNs.
2. Short gaps (<= 3 h): time-linear interpolation between the neighbours
   (wind direction is interpolated through its sin/cos components).
3. Medium gaps (<= 48 h): seasonal-naive fill with the value 24 h earlier
   (or, inside history, 24 h later) because weather and AQI follow a strong
   diurnal cycle.
4. Long gaps: hour-of-day climatology of the surrounding window, then a final
   forward/backward fill. Rows filled this way are flagged `long_gap=1` and
   excluded from training targets.
5. Physical bounds are enforced (humidity 0-100, precipitation/UV/AQI >= 0...).
Every imputed cell is counted in `n_imputed` for the dashboard's EDA tab.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import config
from .utils import deg_to_sincos, sincos_to_deg

BOUNDS = {
    "temperature": (-60, 60), "humidity": (0, 100), "precipitation": (0, 300), "wind_speed": (0, 80),
    "pressure": (850, 1100), "cloud_cover": (0, 100), "dew_point": (-70, 40), "uv_index": (0, 20),
    "aqi": (0, 500), "pm2_5": (0, 2000), "pm10": (0, 3000), "o3": (0, 2000), "no2": (0, 2000),
    "so2": (0, 3000), "co": (0, 100000),
}


def fuse_sources(raw: pd.DataFrame) -> pd.DataFrame:
    """Raw multi-source frame -> one row per hour (index: tz-aware UTC)."""
    if raw is None or raw.empty:
        return pd.DataFrame(columns=config.RAW_VARS + ["n_sources"])
    df = raw.copy()
    df["datetime"] = pd.to_datetime(df["ts"], unit="ms", utc=True).dt.floor("h")
    # Physically impossible readings are treated as missing before averaging.
    for var, (lo, hi) in BOUNDS.items():
        if var in df:
            df.loc[(df[var] < lo) | (df[var] > hi), var] = np.nan
    sin, cos = deg_to_sincos(df["wind_direction"])
    df["_wd_sin"], df["_wd_cos"] = sin, cos
    numeric = [v for v in config.RAW_VARS if v != "wind_direction"] + ["_wd_sin", "_wd_cos"]
    grouped = df.groupby("datetime")
    fused = grouped[numeric].mean()
    fused["wind_direction"] = sincos_to_deg(fused["_wd_sin"], fused["_wd_cos"])
    fused.loc[fused["_wd_sin"].isna(), "wind_direction"] = np.nan
    fused = fused.drop(columns=["_wd_sin", "_wd_cos"])
    fused["n_sources"] = grouped["source"].nunique()
    return fused[config.RAW_VARS + ["n_sources"]].sort_index()


def _run_lengths(mask: pd.Series) -> pd.Series:
    """For every True cell, the length of the consecutive True run it belongs to."""
    groups = (mask != mask.shift()).cumsum()
    lengths = mask.groupby(groups).transform("sum")
    return lengths.where(mask, 0).astype(int)


def _impute_series(s: pd.Series) -> tuple[pd.Series, pd.Series, pd.Series]:
    missing = s.isna()
    if not missing.any():
        zeros = pd.Series(False, index=s.index)
        return s, zeros, zeros
    run = _run_lengths(missing)
    out = s.copy()
    # (2) short gaps -> linear interpolation (inside the series only)
    interp = s.interpolate(method="time", limit_area="inside")
    short = missing & (run <= config.SHORT_GAP_H)
    out[short] = interp[short]
    # (3) medium gaps -> same hour yesterday, else tomorrow
    medium = out.isna() & (run <= config.SEASONAL_GAP_H)
    if medium.any():
        prev_day = out.shift(24)
        out[medium] = prev_day[medium]
        still = out.isna() & medium
        out[still] = out.shift(-24)[still]
    # (4) long gaps -> hour-of-day climatology, then ffill/bfill
    long_mask = out.isna()
    if long_mask.any():
        clim = out.groupby(out.index.hour).transform("mean")
        out[long_mask] = clim[long_mask]
        out = out.ffill().bfill()
    return out, missing, long_mask


def impute(fused: pd.DataFrame, start=None, end=None) -> pd.DataFrame:
    """Fill gaps on a complete hourly grid. Adds n_imputed and long_gap columns."""
    if fused.empty:
        return fused.assign(n_imputed=pd.Series(dtype=int), long_gap=pd.Series(dtype=int))
    start = pd.Timestamp(start) if start is not None else fused.index.min()
    end = pd.Timestamp(end) if end is not None else fused.index.max()
    grid = pd.date_range(start.floor("h"), end.floor("h"), freq="h", tz="UTC")
    df = fused.reindex(grid)
    df.index.name = "datetime"
    df["n_sources"] = df["n_sources"].fillna(0)

    n_imputed = pd.Series(0, index=df.index)
    long_gap = pd.Series(False, index=df.index)
    # wind direction through sin/cos so 350 deg and 10 deg average to 0 deg
    s, c = deg_to_sincos(df["wind_direction"])
    df["_wd_sin"], df["_wd_cos"] = s, c
    cols = [v for v in config.RAW_VARS if v != "wind_direction"] + ["_wd_sin", "_wd_cos"]
    key_vars = {"aqi", "temperature", "precipitation", "humidity", "uv_index", "wind_speed", "_wd_sin"}
    for col in cols:
        filled, was_missing, was_long = _impute_series(df[col].astype(float))
        df[col] = filled
        if col != "_wd_cos":
            n_imputed += was_missing.astype(int)
        if col in key_vars:
            long_gap |= was_long
    df["wind_direction"] = sincos_to_deg(df["_wd_sin"], df["_wd_cos"])
    df = df.drop(columns=["_wd_sin", "_wd_cos"])
    for var, (lo, hi) in BOUNDS.items():
        if var in df:
            df[var] = df[var].clip(lo, hi)
    df["n_imputed"] = n_imputed.astype(int)
    df["long_gap"] = long_gap.astype(int)
    return df
