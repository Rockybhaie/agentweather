"""Training pipeline (daily, and whenever the Drift Agent requests it).

* Fetch features and targets from the feature store and join them on `ts`.
* Time-based split: the last VAL_DAYS of targets are validation; training ends
  GAP_H (24 h) earlier so no training target overlaps the validation period.
* Train five forecasters for every metric: naive baseline (value 24 h ago),
  SARIMAX (statistical), Ridge and Random Forest (classical ML), LSTM (deep
  learning). Score each with RMSE, MAE and R² on validation.
* Challenger = best model on validation. The current registry champion is
  re-scored on the *same* validation window; the challenger is registered
  (becoming the new champion) only if its RMSE is lower.
* Store evaluations, decisions, champion validation predictions, the drift
  reference distribution and SHAP/LIME explanations in the feature store.
"""
from __future__ import annotations

import json
import shutil
import tempfile
import time
from pathlib import Path

import numpy as np
import pandas as pd

from .. import config
from ..drift import calibrate_thresholds, reference_table
from ..evaluation import build_frame, finalize, score
from ..explain import lime_table, save_plots, shap_tables
from ..models import (MODEL_FAMILIES, Forecaster, NaiveForecaster, RandomForestForecaster, RidgeForecaster,
                      SarimaxForecaster)
from ..registry import get_registry, model_name
from ..store import get_store
from ..utils import angular_diff, log, naive_utc, new_id, utcnow


def load_training_frame(store=None) -> pd.DataFrame:
    store = store or get_store()
    feats = store.read("weather_features")
    targets = store.read("weather_targets")
    if feats.empty:
        raise RuntimeError("weather_features is empty - run the backfill first")
    feats = feats[feats["city"] == config.CITY_KEY]
    if not targets.empty:
        targets = targets[targets["city"] == config.CITY_KEY]
    return build_frame(feats, targets)


def time_split(frame: pd.DataFrame, val_days: int = config.VAL_DAYS):
    has_t = frame[config.TARGET_COLS].notna().all(axis=1).to_numpy()
    if has_t.sum() < 24 * 7:
        raise RuntimeError(f"Only {int(has_t.sum())} rows with targets - need at least a week of history")
    pos = np.arange(len(frame))
    target_times = frame.index[has_t]
    span_days = (target_times.max() - target_times.min()).total_seconds() / 86400
    val_days = min(val_days, max(2, int(span_days * 0.2)))
    val_start = target_times.max() - pd.Timedelta(days=val_days) + pd.Timedelta(hours=1)
    train_end = val_start - pd.Timedelta(hours=config.GAP_H)
    train_idx = pos[has_t & (frame.index < train_end)]
    val_idx = pos[has_t & (frame.index >= val_start)]
    return train_idx, val_idx, val_days


def _residual_quantiles(metric, y_true, y_pred) -> dict:
    t, p = finalize(metric, y_true), finalize(metric, y_pred)
    res = angular_diff(t, p) if metric == "wind_direction" else t - p
    res = res[np.isfinite(res)]
    if len(res) == 0:
        return {"q10": 0.0, "q90": 0.0}
    return {"q10": float(np.quantile(res, 0.1)), "q90": float(np.quantile(res, 0.9))}


def _train_all(frame, train_idx, model_types):
    """-> {metric: {model_type: fitted forecaster}} plus training times."""
    fitted: dict[str, dict] = {m: {} for m in config.METRICS}
    timings: dict[str, float] = {}
    for metric, spec in config.METRICS.items():
        fitted[metric]["naive"] = NaiveForecaster(metric, spec["targets"], spec["base"])
    if "ridge" in model_types:
        t0 = time.time()
        for metric, spec in config.METRICS.items():
            fitted[metric]["ridge"] = RidgeForecaster(metric, spec["targets"], spec["base"]).fit(frame, train_idx)
        timings["ridge"] = time.time() - t0
    if "random_forest" in model_types:
        t0 = time.time()
        for metric, spec in config.METRICS.items():
            fitted[metric]["random_forest"] = RandomForestForecaster(metric, spec["targets"], spec["base"]).fit(frame, train_idx)
        timings["random_forest"] = time.time() - t0
    if "sarimax" in model_types:
        t0 = time.time()
        for metric, spec in config.METRICS.items():
            log.info("Fitting SARIMAX for %s", metric)
            fitted[metric]["sarimax"] = SarimaxForecaster(metric, spec["targets"], spec["base"]).fit(frame, train_idx)
        timings["sarimax"] = time.time() - t0
    if "lstm" in model_types:
        from ..models.lstm_model import LSTMForecaster

        t0 = time.time()
        lstm = LSTMForecaster().fit(frame, train_idx)
        for metric, spec in config.METRICS.items():
            fitted[metric]["lstm"] = lstm.for_metric(metric, spec["targets"], spec["base"])
        timings["lstm"] = time.time() - t0
    return fitted, timings


def run(reason: str = "scheduled", model_types: list[str] | None = None, explain: bool = True) -> dict:
    model_types = model_types or list(config.MODEL_TYPES)
    store, registry = get_store(), get_registry()
    run_id = new_id("train-")
    trained_at = naive_utc(utcnow())
    log.info("Training run %s (reason=%s)", run_id, reason)

    frame = load_training_frame(store)
    train_idx, val_idx, val_days = time_split(frame)
    log.info("Frame %d rows | train %d rows (%s..%s) | val %d rows (%s..%s)", len(frame), len(train_idx),
             frame.index[train_idx[0]], frame.index[train_idx[-1]], len(val_idx), frame.index[val_idx[0]],
             frame.index[val_idx[-1]])

    fitted, timings = _train_all(frame, train_idx, model_types)

    eval_rows, decision_rows, valpred_rows, summary = [], [], [], {}
    for metric, spec in config.METRICS.items():
        y_val = frame[spec["targets"]].to_numpy(dtype=float)[val_idx]
        scores, preds = {}, {}
        for mtype, model in fitted[metric].items():
            try:
                preds[mtype] = model.predict(frame, val_idx)
                scores[mtype] = score(metric, y_val, preds[mtype])
            except Exception as exc:
                log.error("Validation of %s/%s failed: %s", metric, mtype, exc)
        naive = scores.get("naive", {"rmse": np.nan, "mae": np.nan})
        for mtype, s in scores.items():
            eval_rows.append({
                "train_run_id": run_id, "metric": metric, "model_type": mtype, "family": MODEL_FAMILIES[mtype],
                "rmse": s["rmse"], "mae": s["mae"], "r2": s["r2"], "n_val": s["n"],
                "naive_rmse": naive["rmse"], "naive_mae": naive["mae"],
                "skill_vs_naive": float(1 - s["rmse"] / naive["rmse"]) if naive["rmse"] else np.nan,
                "beats_naive": bool(s["rmse"] < naive["rmse"]),
                "train_seconds": float(timings.get(mtype, 0.0)), "trained_at": trained_at,
            })
        challenger = min(scores, key=lambda m: scores[m]["rmse"])
        ch_score = scores[challenger]

        # ---- champion / challenger on the same validation window
        name = model_name(metric)
        incumbent = registry.get_champion(name)
        inc_rmse, inc_version, inc_type, inc_pred = np.inf, None, None, None
        if incumbent is not None:
            inc_version, inc_dir, inc_meta = incumbent
            inc_type = inc_meta.get("model_type")
            try:
                inc_model = Forecaster.load(inc_dir)
                inc_pred = inc_model.predict(frame, val_idx)
                inc_rmse = score(metric, y_val, inc_pred)["rmse"]
            except Exception as exc:
                log.warning("Could not re-score champion %s v%s: %s", name, inc_version, exc)
        threshold = inc_rmse * (1 - config.CHAMPION_MIN_IMPROVEMENT)
        promote = bool(ch_score["rmse"] < threshold)
        decision = "first_model" if incumbent is None else ("promoted" if promote else "kept_champion")
        version = inc_version
        if promote:
            version = _register(registry, name, metric, spec, fitted[metric][challenger], ch_score, naive,
                                _residual_quantiles(metric, y_val, preds[challenger]), run_id, trained_at,
                                frame, train_idx, val_idx, reason)
        deployed_pred = preds[challenger] if promote or inc_pred is None else inc_pred
        deployed_type = challenger if promote or inc_pred is None else inc_type
        decision_rows.append({
            "train_run_id": run_id, "metric": metric, "reason": reason, "challenger": challenger,
            "challenger_rmse": ch_score["rmse"], "challenger_mae": ch_score["mae"], "challenger_r2": ch_score["r2"],
            "champion_type": inc_type or "none", "champion_version": int(inc_version or 0),
            "champion_rmse": float(inc_rmse) if np.isfinite(inc_rmse) else np.nan,
            "decision": decision, "deployed_version": int(version or 0), "deployed_model": deployed_type,
            "naive_rmse": naive["rmse"], "trained_at": trained_at,
        })
        actual, predicted = finalize(metric, y_val), finalize(metric, deployed_pred)
        for k, p in enumerate(val_idx):
            valpred_rows.append({"train_run_id": run_id, "metric": metric, "ts": int(frame["ts"].iloc[p]),
                                 "datetime": naive_utc(frame.index[p] + pd.Timedelta(hours=config.HORIZON_H)),
                                 "actual": float(actual[k]), "predicted": float(predicted[k]),
                                 "model_type": deployed_type})
        summary[metric] = {"challenger": challenger, "rmse": round(ch_score["rmse"], 4),
                           "naive_rmse": round(naive["rmse"], 4), "decision": decision, "version": version}
        log.info("%-16s challenger=%-13s rmse=%.3f naive=%.3f champion_rmse=%s -> %s", metric, challenger,
                 ch_score["rmse"], naive["rmse"], f"{inc_rmse:.3f}" if np.isfinite(inc_rmse) else "-", decision)

    store.insert("model_evaluations", pd.DataFrame(eval_rows))
    store.insert("training_runs", pd.DataFrame(decision_rows))
    store.insert("validation_predictions", pd.DataFrame(valpred_rows))

    # ---- data-drift reference: recent distribution of the features the models saw
    # thresholds calibrated on the natural week-to-week variability of the training features
    ref_frame = frame[frame.index >= frame.index.max() - pd.Timedelta(days=config.DRIFT_REFERENCE_DAYS)]
    thresholds = calibrate_thresholds(frame, config.DRIFT_FEATURES, config.DRIFT_LIVE_WINDOW_H,
                                      quantile=config.DRIFT_CALIBRATION_QUANTILE, psi_floor=config.PSI_THRESHOLD,
                                      z_floor=config.DRIFT_MIN_Z, seed=config.RANDOM_SEED)
    log.info("Drift thresholds: %s", {f: (round(v["psi_threshold"], 2), round(v["z_threshold"], 2)) for f, v in thresholds.items()})
    store.insert("drift_reference", reference_table(ref_frame, config.DRIFT_FEATURES, run_id, trained_at, thresholds))

    # ---- explainability
    if explain:
        _explain(store, fitted, frame, train_idx, val_idx, run_id)
    store.flush()
    if hasattr(store, "squash_history"):
        # Hourly runs rewrite the current month's files; squashing once a day keeps
        # the Hugging Face repo from accumulating every old copy.
        try:
            store.squash_history()
        except Exception as exc:  # noqa: BLE001 - housekeeping only
            log.warning("Squashing feature store history failed: %s", exc)

    result = {"train_run_id": run_id, "reason": reason, "val_days": val_days, "n_train": int(len(train_idx)),
              "n_val": int(len(val_idx)), "timings_s": {k: round(v, 1) for k, v in timings.items()},
              "metrics": summary}
    config.ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
    (config.ARTIFACT_DIR / "last_training_summary.json").write_text(json.dumps(result, indent=2, default=str))
    return result


def _register(registry, name, metric, spec, model, ch_score, naive, residuals, run_id, trained_at, frame,
              train_idx, val_idx, reason) -> int:
    tmp = Path(tempfile.mkdtemp(prefix=f"{name}_"))
    try:
        model.save(tmp)
        meta = {
            "metric": metric, "model_type": model.model_type, "family": MODEL_FAMILIES[model.model_type],
            "target_cols": spec["targets"], "base_cols": spec["base"],
            "feature_cols": list(getattr(model, "feature_cols", [])),
            "val_rmse": ch_score["rmse"], "val_mae": ch_score["mae"], "val_r2": ch_score["r2"],
            "naive_rmse": naive["rmse"], "naive_mae": naive["mae"], "residual_q10": residuals["q10"],
            "residual_q90": residuals["q90"], "train_run_id": run_id, "trained_at": str(trained_at),
            "train_start": str(frame.index[train_idx[0]]), "train_end": str(frame.index[train_idx[-1]]),
            "val_start": str(frame.index[val_idx[0]]), "val_end": str(frame.index[val_idx[-1]]),
            "n_train": int(len(train_idx)), "n_val": int(len(val_idx)), "reason": reason,
            "city": config.CITY_KEY, "horizon_h": config.HORIZON_H,
        }
        (tmp / "meta.json").write_text(json.dumps(meta, indent=2, default=str), encoding="utf-8")
        metrics = {"val_rmse": ch_score["rmse"], "val_mae": ch_score["mae"],
                   "val_r2": ch_score["r2"] if np.isfinite(ch_score["r2"]) else 0.0,
                   "naive_rmse": naive["rmse"]}
        desc = f"{metric}: {model.model_type} 24h-ahead forecaster (run {run_id}, {reason})"
        return registry.register(name, tmp, metrics, desc)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def _explain(store, fitted, frame, train_idx, val_idx, run_id):
    imps, samples, limes = [], [], []
    for metric in config.METRICS:
        for mtype in ("random_forest", "ridge"):
            model = fitted[metric].get(mtype)
            if model is None:
                continue
            imp, smp = shap_tables(model, frame, val_idx, run_id, with_samples=(mtype == "random_forest"))
            imps.append(imp)
            samples.append(smp)
        rf = fitted[metric].get("random_forest")
        if rf is not None:
            try:
                limes.append(lime_table(rf, frame, train_idx, len(frame) - 1, run_id))
            except Exception as exc:
                log.warning("LIME failed for %s: %s", metric, exc)
    imp = pd.concat(imps, ignore_index=True) if imps else pd.DataFrame()
    store.insert("shap_importance", imp)
    store.insert("shap_samples", pd.concat(samples, ignore_index=True) if samples else pd.DataFrame())
    store.insert("lime_explanations", pd.concat(limes, ignore_index=True) if limes else pd.DataFrame())
    try:
        save_plots(imp, config.REPORTS_DIR / "shap")
    except Exception as exc:  # pragma: no cover
        log.warning("Saving SHAP plots failed: %s", exc)
