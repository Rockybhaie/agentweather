"""US EPA Air Quality Index from pollutant concentrations.

OpenWeather reports concentrations in ug/m3, so we convert them to the US EPA
AQI (0-500) to put them on the same scale as AQICN and Open-Meteo `us_aqi`.
Breakpoints follow the EPA technical assistance document (PM2.5 table as
revised in 2024). Averaging periods follow EPA practice: 24 h for PM, 8 h for
O3 and CO, 1 h for NO2 and SO2 (applied as rolling means when history exists).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

# (C_low, C_high, I_low, I_high)
BREAKPOINTS = {
    "pm2_5": [(0.0, 9.0, 0, 50), (9.1, 35.4, 51, 100), (35.5, 55.4, 101, 150), (55.5, 125.4, 151, 200),
              (125.5, 225.4, 201, 300), (225.5, 325.4, 301, 500)],  # ug/m3, 24 h
    "pm10": [(0, 54, 0, 50), (55, 154, 51, 100), (155, 254, 101, 150), (255, 354, 151, 200),
             (355, 424, 201, 300), (425, 604, 301, 500)],  # ug/m3, 24 h
    "o3": [(0, 54, 0, 50), (55, 70, 51, 100), (71, 85, 101, 150), (86, 105, 151, 200),
           (106, 200, 201, 300), (201, 604, 301, 500)],  # ppb, 8 h (1 h table above 200 ppb)
    "no2": [(0, 53, 0, 50), (54, 100, 51, 100), (101, 360, 101, 150), (361, 649, 151, 200),
            (650, 1249, 201, 300), (1250, 2049, 301, 500)],  # ppb, 1 h
    "so2": [(0, 35, 0, 50), (36, 75, 51, 100), (76, 185, 101, 150), (186, 304, 151, 200),
            (305, 604, 201, 300), (605, 1004, 301, 500)],  # ppb, 1 h
    "co": [(0.0, 4.4, 0, 50), (4.5, 9.4, 51, 100), (9.5, 12.4, 101, 150), (12.5, 15.4, 151, 200),
           (15.5, 30.4, 201, 300), (30.5, 50.4, 301, 500)],  # ppm, 8 h
}

# molecular weights (g/mol) for ug/m3 -> ppb at 25 C, 1 atm (molar volume 24.45 L)
MW = {"o3": 48.00, "no2": 46.01, "so2": 64.07, "co": 28.01}

AQI_CATEGORIES = [
    (0, 50, "Good"),
    (51, 100, "Moderate"),
    (101, 150, "Unhealthy for Sensitive Groups"),
    (151, 200, "Unhealthy"),
    (201, 300, "Very Unhealthy"),
    (301, 10_000, "Hazardous"),
]


def ugm3_to_ppb(value, pollutant: str):
    return np.asarray(value, float) * 24.45 / MW[pollutant]


def sub_index(conc, pollutant: str) -> np.ndarray:
    """Linear EPA interpolation; values above the table are capped at 500."""
    conc = np.asarray(conc, dtype=float)
    out = np.full(conc.shape, np.nan)
    table = BREAKPOINTS[pollutant]
    for i, (c_lo, c_hi, i_lo, i_hi) in enumerate(table):
        # treat breakpoints as continuous: upper edge extends to next lower edge
        upper = table[i + 1][0] if i + 1 < len(table) else np.inf
        mask = (conc >= c_lo) & (conc < upper) & np.isnan(out)
        c_clip = np.minimum(conc[mask], c_hi)
        out[mask] = (i_hi - i_lo) / (c_hi - c_lo) * (c_clip - c_lo) + i_lo
    out[conc >= table[-1][1]] = 500.0
    out[conc < 0] = np.nan
    return out


def us_aqi_from_concentrations(df: pd.DataFrame, rolling: bool = True) -> pd.Series:
    """Compute the US AQI for every row of a frame of ug/m3 concentrations.

    `df` must be indexed by time (hourly) when `rolling=True` so EPA averaging
    windows can be applied; the AQI is the maximum pollutant sub-index.
    """
    parts = []
    def roll(col: str, hours: int):
        s = df[col].astype(float)
        if rolling and len(s) > 1:
            return s.rolling(hours, min_periods=1).mean()
        return s

    if "pm2_5" in df:
        parts.append(sub_index(roll("pm2_5", 24), "pm2_5"))
    if "pm10" in df:
        parts.append(sub_index(roll("pm10", 24), "pm10"))
    if "o3" in df:
        parts.append(sub_index(ugm3_to_ppb(roll("o3", 8), "o3"), "o3"))
    if "no2" in df:
        parts.append(sub_index(ugm3_to_ppb(df["no2"].astype(float), "no2"), "no2"))
    if "so2" in df:
        parts.append(sub_index(ugm3_to_ppb(df["so2"].astype(float), "so2"), "so2"))
    if "co" in df:
        parts.append(sub_index(ugm3_to_ppb(roll("co", 8), "co") / 1000.0, "co"))
    if not parts:
        return pd.Series(np.nan, index=df.index)
    stacked = np.vstack(parts)
    with np.errstate(all="ignore"):
        all_nan = np.all(np.isnan(stacked), axis=0)
        result = np.where(all_nan, np.nan, np.nanmax(np.where(np.isnan(stacked), -np.inf, stacked), axis=0))
    return pd.Series(np.round(result, 1), index=df.index)


def aqi_category(aqi: float) -> str:
    if aqi is None or np.isnan(aqi):
        return "Unknown"
    for lo, hi, name in AQI_CATEGORIES:
        if aqi <= hi:
            return name
    return "Hazardous"
