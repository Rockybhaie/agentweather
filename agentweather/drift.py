"""Drift statistics: Population Stability Index (PSI) and KS distance.

PSI = sum((live% - ref%) * ln(live% / ref%)) over bins fixed on the reference.
Rule of thumb: < 0.10 stable, 0.10-0.25 moderate shift, > 0.25 significant.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

# zero-inflated / bounded variables get fixed physical bins instead of quantiles
FIXED_BINS = {
    "precipitation": [0.0, 0.1, 0.5, 1.0, 2.5, 5.0, 10.0, np.inf],
    "uv_index": [0.0, 0.5, 2.0, 4.0, 6.0, 8.0, 10.0, np.inf],
}
EPS = 1e-4


def bin_edges(values: np.ndarray, feature: str, n_bins: int = 10) -> np.ndarray:
    v = np.asarray(values, float)
    v = v[np.isfinite(v)]
    if feature in FIXED_BINS:
        edges = np.array(FIXED_BINS[feature], float)
    else:
        qs = np.quantile(v, np.linspace(0, 1, n_bins + 1)) if len(v) else np.array([0.0, 1.0])
        edges = np.unique(qs)
        if len(edges) < 2:
            edges = np.array([edges[0] - 0.5, edges[0] + 0.5]) if len(edges) else np.array([0.0, 1.0])
    edges = edges.astype(float)
    edges[0], edges[-1] = -np.inf, np.inf
    return edges


def proportions(values: np.ndarray, edges: np.ndarray) -> np.ndarray:
    v = np.asarray(values, float)
    v = v[np.isfinite(v)]
    counts, _ = np.histogram(v, bins=edges)
    total = counts.sum()
    return counts / total if total else np.full(len(counts), 1.0 / len(counts))


def psi(ref_props: np.ndarray, live_props: np.ndarray) -> float:
    r = np.clip(np.asarray(ref_props, float), EPS, None)
    l = np.clip(np.asarray(live_props, float), EPS, None)
    return float(np.sum((l - r) * np.log(l / r)))


def ks_distance(ref_props: np.ndarray, live_props: np.ndarray) -> float:
    return float(np.max(np.abs(np.cumsum(ref_props) - np.cumsum(live_props))))


def reference_table(frame: pd.DataFrame, features: list[str], train_run_id: str, created_at,
                    thresholds: dict | None = None) -> pd.DataFrame:
    thresholds = thresholds or {}
    rows = []
    for f in features:
        if f not in frame:
            continue
        vals = frame[f].to_numpy(dtype=float)
        edges = bin_edges(vals, f)
        props = proportions(vals, edges)
        finite = vals[np.isfinite(vals)]
        rows.append({
            "train_run_id": train_run_id, "feature": f,
            "bin_edges": json.dumps([None if not np.isfinite(e) else float(e) for e in edges]),
            "ref_proportions": json.dumps([float(p) for p in props]),
            "ref_mean": float(finite.mean()) if len(finite) else np.nan,
            "ref_std": float(finite.std()) if len(finite) else np.nan,
            "n": int(len(finite)), "created_at": created_at,
            "psi_threshold": float(thresholds.get(f, {}).get("psi_threshold", 0.25)),
            "z_threshold": float(thresholds.get(f, {}).get("z_threshold", 0.5)),
            "calibration_windows": int(thresholds.get(f, {}).get("n_windows", 0)),
        })
    return pd.DataFrame(rows)


def load_edges(row) -> tuple[np.ndarray, np.ndarray]:
    edges = np.array([(-np.inf if i == 0 else np.inf) if e is None else e
                      for i, e in enumerate(json.loads(row["bin_edges"]))], float)
    props = np.array(json.loads(row["ref_proportions"]), float)
    return edges, props


# ---------------------------------------------------------------- seasonal scoring (pure functions)
SEASON_HALF_WIDTH_DAYS = 21


def seasonal_pool(pool: pd.DataFrame, live: pd.DataFrame, live_window_h: int) -> pd.DataFrame:
    """Rows of `pool` (before the live window) within +-21 days of year (+ half
    the window) of the live window's centre: preceding weeks + same season in
    earlier years."""
    if pool.empty or live.empty:
        return pool.iloc[0:0]
    pool = pool[pool["ts"] < live["ts"].min()]
    centre = pd.to_datetime(live["ts"].median(), unit="ms", utc=True)
    doy = pd.to_datetime(pool["ts"].to_numpy(), unit="ms", utc=True).dayofyear.to_numpy()
    dist = np.abs(doy - centre.dayofyear)
    dist = np.minimum(dist, 365 - dist)
    return pool[dist <= SEASON_HALF_WIDTH_DAYS + live_window_h / 48]


def score_feature(ref_vals: np.ndarray, live_vals: np.ndarray, feature: str) -> dict:
    ref_vals = np.asarray(ref_vals, float)
    live_vals = np.asarray(live_vals, float)
    edges = bin_edges(ref_vals, feature)
    rp, lp = proportions(ref_vals, edges), proportions(live_vals, edges)
    ref_mean, ref_std = float(np.nanmean(ref_vals)), float(np.nanstd(ref_vals))
    live_mean = float(np.nanmean(live_vals))
    z = (live_mean - ref_mean) / ref_std if ref_std > 1e-9 else 0.0
    return {"psi": psi(rp, lp), "ks": ks_distance(rp, lp), "z": float(z), "live_mean": live_mean,
            "ref_mean": ref_mean, "ref_std": ref_std}


def calibrate_thresholds(frame: pd.DataFrame, features: list[str], live_window_h: int, n_windows: int = 80,
                         quantile: float = 0.95, psi_floor: float = 0.25, z_floor: float = 0.5,
                         lookback_days: int = 180, seed: int = 42) -> dict:
    """Per-feature PSI and |z| thresholds = the `quantile` of their values on
    clean historical weeks (the natural week-to-week variability)."""
    df = frame.reset_index(drop=True)
    rng = np.random.default_rng(seed)
    lo = max(live_window_h + 14 * 24, len(df) - lookback_days * 24)
    hi = len(df) - live_window_h
    out = {f: {"psi_threshold": psi_floor, "z_threshold": z_floor, "n_windows": 0} for f in features}
    if hi <= lo:
        return out
    samples = {f: ([], []) for f in features}
    for s0 in rng.integers(lo, hi, size=n_windows):
        live = df.iloc[s0:s0 + live_window_h]
        ref = seasonal_pool(df, live, live_window_h)
        if len(ref) < 7 * 24:
            continue
        for f in features:
            if f in df:
                sc = score_feature(ref[f].to_numpy(), live[f].to_numpy(), f)
                samples[f][0].append(sc["psi"])
                samples[f][1].append(abs(sc["z"]))
    for f, (ps, zs) in samples.items():
        if len(ps) >= 10:
            out[f] = {"psi_threshold": float(max(psi_floor, np.quantile(ps, quantile))),
                      "z_threshold": float(max(z_floor, np.quantile(zs, quantile))), "n_windows": len(ps)}
    return out
