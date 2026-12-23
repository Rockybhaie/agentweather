"""Forecast Agent.

Loads the latest features and the champion model of every metric from the
registry, forecasts each of the next 24 hours (the newest 24 feature rows have
no target yet; row t yields the forecast for t + 24 h), writes every forecast
to the Forecast Ledger in the feature store and passes them on in the state.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .. import config
from ..evaluation import build_frame, finalize
from ..models import Forecaster, NaiveForecaster
from ..registry import get_registry, model_name
from ..store import get_store
from ..utils import naive_utc, utcnow
from .state import AgentState, decide

LOOKBACK_DAYS = config.SARIMAX_FIT_DAYS + 16  # enough history to warm up SARIMAX / LSTM


def _load_model(registry, metric, spec):
    champ = registry.get_champion(model_name(metric))
    if champ is None:
        return NaiveForecaster(metric, spec["targets"], spec["base"]), 0, {"model_type": "naive"}, "no_champion"
    version, path, meta = champ
    try:
        return Forecaster.load(path), int(version), meta, "champion"
    except Exception as exc:
        return NaiveForecaster(metric, spec["targets"], spec["base"]), 0, {"model_type": "naive", "error": str(exc)}, "load_failed"


def forecast_agent(state: AgentState) -> dict:
    store, registry = get_store(), get_registry()
    run_id, run_time = state["run_id"], pd.Timestamp(state["run_time"])
    decisions = []

    feats = store.read("weather_features", since=utcnow() - pd.Timedelta(days=LOOKBACK_DAYS))
    if not feats.empty:
        feats = feats[feats["city"] == config.CITY_KEY]
    if feats.empty:
        decisions.append(decide(state, "forecast", "abort", "No features in the feature store"))
        return {"forecasts": [], "decisions": decisions, "errors": ["no features"]}

    frame = build_frame(feats)
    latest = frame.index[-1]
    staleness = (utcnow() - latest).total_seconds() / 3600
    if staleness > config.STALE_FEATURES_H:
        decisions.append(decide(state, "forecast", "stale_features",
                                f"Latest features are {staleness:.1f} h old – forecasting from them anyway",
                                latest=str(latest)))
    origins = np.arange(max(0, len(frame) - config.HORIZON_H), len(frame))
    origin_times = frame.index[origins]
    target_times = origin_times + pd.Timedelta(hours=config.HORIZON_H)

    rows, models_used = [], {}
    for metric, spec in config.METRICS.items():
        model, version, meta, status = _load_model(registry, metric, spec)
        try:
            values = finalize(metric, model.predict(frame, origins))
        except Exception as exc:  # never leave a metric without a forecast
            decisions.append(decide(state, "forecast", "model_error_fallback_naive",
                                    f"{metric}: {meta.get('model_type')} v{version} failed ({exc}); using naive"))
            model, version, meta, status = NaiveForecaster(metric, spec["targets"], spec["base"]), 0, {"model_type": "naive"}, "predict_failed"
            values = finalize(metric, model.predict(frame, origins))
        q10, q90 = meta.get("residual_q10"), meta.get("residual_q90")
        for k, (o, t) in enumerate(zip(origin_times, target_times)):
            lower = upper = np.nan
            if q10 is not None and metric not in ("rain_probability",):
                lower, upper = values[k] + q10, values[k] + q90
                if metric == "wind_direction":
                    lower, upper = lower % 360, upper % 360
                elif metric in ("aqi", "precipitation", "uv_index", "wind_speed", "humidity"):
                    lower = max(lower, 0.0)
                    upper = min(upper, 100.0) if metric == "humidity" else upper
            rows.append({
                "run_id": run_id, "run_time": naive_utc(run_time), "city": config.CITY_KEY, "metric": metric,
                "origin_ts": int(o.value // 1_000_000), "target_ts": int(t.value // 1_000_000),
                "target_time": naive_utc(t), "lead_h": int((t - latest).total_seconds() // 3600),
                "forecast": float(values[k]), "lower": float(lower), "upper": float(upper),
                "model_type": meta.get("model_type", model.model_type), "model_version": int(version),
                "unit": spec["unit"],
            })
        models_used[metric] = {"model_type": meta.get("model_type", model.model_type), "version": version,
                               "status": status, "val_rmse": meta.get("val_rmse"), "val_mae": meta.get("val_mae")}
        decisions.append(decide(state, "forecast", f"use_{models_used[metric]['model_type']}",
                                f"{metric}: {status} {models_used[metric]['model_type']} v{version}",
                                metric=metric, val_rmse=meta.get("val_rmse")))

    ledger = pd.DataFrame(rows)
    store.insert("forecast_ledger", ledger)
    last = frame.iloc[-1]
    current = {m: float(finalize(m, last[spec["base"]].to_numpy(dtype=float)[None, :])[0])
               for m, spec in config.METRICS.items()}
    current["time"] = str(latest)
    decisions.append(decide(state, "forecast", "forecast_saved",
                            f"{len(ledger)} forecasts ({len(config.METRICS)} metrics x {len(origins)} h) written to the Forecast Ledger",
                            latest_feature_time=str(latest)))
    return {
        "forecasts": ledger.assign(target_time=ledger["target_time"].astype(str), run_time=ledger["run_time"].astype(str)).to_dict("records"),
        "models_used": models_used, "current": current, "latest_feature_time": str(latest),
        "staleness_h": float(staleness), "decisions": decisions,
    }


def forecast_frame(forecasts: list[dict]) -> pd.DataFrame:
    """Forecast rows -> wide frame (index: target time UTC, columns: metrics)."""
    if not forecasts:
        return pd.DataFrame()
    df = pd.DataFrame(forecasts)
    df["target_time"] = pd.to_datetime(df["target_ts"], unit="ms", utc=True)
    return df.pivot_table(index="target_time", columns="metric", values="forecast").sort_index()
