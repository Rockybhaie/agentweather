"""Feature engineering and target creation (shared by backfill and hourly runs).

Features for hour t only use information available at t:
* current fused values of every raw variable (+ sin/cos wind direction, rain flag)
* calendar features in local time: hour, day of week, day of month, month,
  day of year, weekend flag and cyclic encodings
* for key variables: lags (1, 2, 3, 6, 12, 24 h), rates of change
  (1 h, 3 h, 24 h differences) and rolling mean/std/max (3, 6, 24 h)

Targets for hour t are the fused observations at t + 24 h.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import config
from .fusion import fuse_sources, impute
from .utils import deg_to_sincos, naive_utc

KEY_VARS = ["aqi", "temperature", "precipitation", "humidity", "uv_index", "wind_speed", "pm2_5", "pressure"]
LAGS = [1, 2, 3, 6, 12, 24]
DIFFS = [1, 3, 24]
ROLL_MEAN = [3, 6, 24]
ROLL_STD = [24]
ROLL_MAX_VARS = ["aqi", "precipitation", "uv_index", "wind_speed"]
CURRENT_VARS = [v for v in config.RAW_VARS if v != "wind_direction"] + ["wind_dir_sin", "wind_dir_cos", "rain_flag"]
TIME_FEATURES = ["hour", "day_of_week", "day_of_month", "month", "day_of_year", "is_weekend",
                 "hour_sin", "hour_cos", "doy_sin", "doy_cos"]
WARMUP_H = 25  # rows needed before every lag/rolling feature is defined


def feature_columns() -> list[str]:
    cols = list(CURRENT_VARS) + list(TIME_FEATURES)
    for v in KEY_VARS:
        cols += [f"{v}_lag{l}" for l in LAGS]
        cols += [f"{v}_diff{d}h" for d in DIFFS]
        cols += [f"{v}_rmean{w}" for w in ROLL_MEAN]
        cols += [f"{v}_rstd{w}" for w in ROLL_STD]
    cols += [f"{v}_rmax24" for v in ROLL_MAX_VARS]
    cols += ["wind_dir_sin_rmean6", "wind_dir_cos_rmean6", "rain_hours_24", "heat_index"]
    return cols


FEATURE_COLS = feature_columns()
# compact feature set for the LSTM (sequence model sees the history itself)
LSTM_FEATURES = CURRENT_VARS + ["hour_sin", "hour_cos", "doy_sin", "doy_cos", "day_of_week"]


def heat_index_c(temp_c, rh):
    """NWS Rothfusz heat index (deg C). Below 26.7 C it equals the temperature."""
    t = np.asarray(temp_c, float) * 9 / 5 + 32
    r = np.asarray(rh, float)
    hi = (-42.379 + 2.04901523 * t + 10.14333127 * r - 0.22475541 * t * r - 6.83783e-3 * t ** 2
          - 5.481717e-2 * r ** 2 + 1.22874e-3 * t ** 2 * r + 8.5282e-4 * t * r ** 2 - 1.99e-6 * t ** 2 * r ** 2)
    simple = 0.5 * (t + 61.0 + (t - 68.0) * 1.2 + r * 0.094)
    hi = np.where(t < 80, simple, hi)
    hi_c = (hi - 32) * 5 / 9
    return np.where(np.asarray(temp_c, float) < 26.7, np.asarray(temp_c, float), hi_c)


def engineer(hourly: pd.DataFrame) -> pd.DataFrame:
    """Imputed hourly frame (index tz-aware UTC) -> frame with all features."""
    df = hourly.copy()
    df["wind_dir_sin"], df["wind_dir_cos"] = deg_to_sincos(df["wind_direction"])
    df["rain_flag"] = (df["precipitation"] >= config.RAIN_THRESHOLD_MM).astype(float)

    local = df.index.tz_convert(config.CITY_TZ)
    df["hour"] = local.hour
    df["day_of_week"] = local.dayofweek
    df["day_of_month"] = local.day
    df["month"] = local.month
    df["day_of_year"] = local.dayofyear
    df["is_weekend"] = (local.dayofweek >= 5).astype(int)
    df["hour_sin"] = np.sin(2 * np.pi * df["hour"] / 24)
    df["hour_cos"] = np.cos(2 * np.pi * df["hour"] / 24)
    df["doy_sin"] = np.sin(2 * np.pi * df["day_of_year"] / 365.25)
    df["doy_cos"] = np.cos(2 * np.pi * df["day_of_year"] / 365.25)

    new = {}
    for v in KEY_VARS:
        s = df[v]
        for l in LAGS:
            new[f"{v}_lag{l}"] = s.shift(l)
        for d in DIFFS:
            new[f"{v}_diff{d}h"] = s - s.shift(d)
        for w in ROLL_MEAN:
            new[f"{v}_rmean{w}"] = s.rolling(w, min_periods=w).mean()
        for w in ROLL_STD:
            new[f"{v}_rstd{w}"] = s.rolling(w, min_periods=w).std()
    for v in ROLL_MAX_VARS:
        new[f"{v}_rmax24"] = df[v].rolling(24, min_periods=24).max()
    new["wind_dir_sin_rmean6"] = df["wind_dir_sin"].rolling(6, min_periods=6).mean()
    new["wind_dir_cos_rmean6"] = df["wind_dir_cos"].rolling(6, min_periods=6).mean()
    new["rain_hours_24"] = df["rain_flag"].rolling(24, min_periods=24).sum()
    new["heat_index"] = heat_index_c(df["temperature"], df["humidity"])
    df = pd.concat([df, pd.DataFrame(new, index=df.index)], axis=1)
    return df


def make_targets(hourly_feat: pd.DataFrame) -> pd.DataFrame:
    """Shift observations 24 h ahead on the complete hourly grid."""
    h = config.HORIZON_H
    expected = hourly_feat.index + pd.Timedelta(hours=h)
    shifted = hourly_feat.reindex(expected)
    t = pd.DataFrame(index=hourly_feat.index)
    t["t_aqi"] = shifted["aqi"].values
    t["t_temperature"] = shifted["temperature"].values
    t["t_precipitation"] = shifted["precipitation"].values
    t["t_rain"] = shifted["rain_flag"].values
    t["t_humidity"] = shifted["humidity"].values
    t["t_uv_index"] = shifted["uv_index"].values
    t["t_wind_speed"] = shifted["wind_speed"].values
    t["t_wind_dir_sin"] = shifted["wind_dir_sin"].values
    t["t_wind_dir_cos"] = shifted["wind_dir_cos"].values
    t["target_long_gap"] = shifted["long_gap"].values if "long_gap" in shifted else 0
    t["target_ts"] = ((t.index + pd.Timedelta(hours=h)).astype("int64") // 1_000_000).astype("int64")
    return t.dropna(subset=config.TARGET_COLS)


def _with_keys(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    idx = out.index
    out.insert(0, "datetime", naive_utc(pd.Series(idx, index=idx)).values)
    out.insert(0, "ts", (idx.astype("int64") // 1_000_000).astype("int64"))
    out.insert(0, "city", config.CITY_KEY)
    return out.reset_index(drop=True)


def process_raw(raw: pd.DataFrame, start=None, end=None, keep_from=None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """The feature pipeline: raw multi-source observations -> (features, targets).

    `keep_from` drops leading rows whose rolling windows are incomplete; by
    default the first WARMUP_H hours of the window are dropped.
    """
    fused = fuse_sources(raw)
    if fused.empty:
        return pd.DataFrame(), pd.DataFrame()
    hourly = impute(fused, start=start, end=end)
    feat = engineer(hourly)
    targets = make_targets(feat)
    first_complete = feat.index.min() + pd.Timedelta(hours=WARMUP_H)
    keep_from = max(pd.Timestamp(keep_from), first_complete) if keep_from is not None else first_complete
    feat = feat[feat.index >= keep_from]
    targets = targets[targets.index >= keep_from]

    feature_out = feat[FEATURE_COLS + ["wind_direction", "n_sources", "n_imputed", "long_gap"]].copy()
    for c in feature_out.columns:
        if c in ("n_sources", "n_imputed", "long_gap", "hour", "day_of_week", "day_of_month", "month",
                 "day_of_year", "is_weekend"):
            feature_out[c] = feature_out[c].fillna(0).astype("int64")
        else:
            feature_out[c] = feature_out[c].astype(float)
    targets["target_long_gap"] = targets["target_long_gap"].fillna(0).astype("int64")
    return _with_keys(feature_out), _with_keys(targets)
