"""Drift Agent.

* Data drift – live features (last DRIFT_LIVE_WINDOW_H hours) versus the
  training-feature reference distribution saved by the training pipeline:
  PSI per feature (+ KS distance and mean shift for context).
* Model drift – recent forecast error versus the champion's usual validation
  error: the Forecast Ledger is joined with the observations that have since
  arrived, MAE over the last MODEL_DRIFT_WINDOW_H hours is divided by the
  champion's validation MAE.
* Every score goes to `drift_metrics`; every threshold crossing becomes a
  drift event in `drift_log` (time, metric, drift type, score, threshold,
  action). Significant drift alerts the team (webhook, GitHub issue, Actions
  annotation) and triggers an extra training run, with a cooldown so one
  shift does not cause a retraining storm.
"""
from __future__ import annotations

import os

import numpy as np
import pandas as pd
import requests

from .. import config
from ..drift import ks_distance, load_edges, proportions, psi, score_feature, seasonal_pool
from ..evaluation import abs_errors, build_frame
from ..registry import get_registry, model_name
from ..store import get_store
from ..utils import dumps, gh_annotation, log, naive_utc, new_id, set_github_output, utcnow
from .state import AgentState, decide

FEATURE_TO_METRIC = {"aqi": "aqi", "temperature": "temperature", "precipitation": "precipitation",
                     "humidity": "humidity", "uv_index": "uv_index", "wind_speed": "wind_speed",
                     "wind_dir_sin": "wind_direction", "wind_dir_cos": "wind_direction", "pm2_5": "aqi",
                     "pressure": "pressure"}
# error floors keep tiny validation errors (e.g. dry-season rain) from inflating ratios
MAE_FLOOR = {"aqi": 3.0, "temperature": 0.4, "precipitation": 0.1, "rain_probability": 0.05, "humidity": 2.0,
             "uv_index": 0.25, "wind_speed": 0.3, "wind_direction": 10.0}


def compute_data_drift(store, live: pd.DataFrame, pool: pd.DataFrame | None = None) -> list[dict]:
    """PSI / KS / mean shift of each monitored live feature against its reference.

    Weather is seasonal: comparing a December week with the last 30 days (or
    the whole year) flags 'drift' that is just the calendar. The reference is
    therefore *seasonally matched*: the training-feature rows (before the live
    window and before the reference was created) within +-21 days of year of
    the live window – the preceding weeks plus the same season in earlier
    years. Thresholds are per feature, calibrated by the training pipeline on
    the natural week-to-week variability (95th percentile on clean weeks).
    The stored 30-day reference is the fallback when history is too short.
    """
    ref = store.read("drift_reference")
    if ref.empty or live.empty:
        return []
    latest_run = ref.sort_values("created_at")["train_run_id"].iloc[-1]
    ref = ref[ref["train_run_id"] == latest_run]
    if pool is None:
        pool = store.read("weather_features")
        pool = pool[pool["city"] == config.CITY_KEY] if not pool.empty else pool
        if not pool.empty:
            pool = pool[pd.to_datetime(pool["datetime"]) <= pd.Timestamp(ref["created_at"].max())]
    seasonal = seasonal_pool(pool, live, config.DRIFT_LIVE_WINDOW_H) if pool is not None and not pool.empty else pd.DataFrame()
    use_seasonal = len(seasonal) >= 7 * 24
    scores = []
    for _, row in ref.iterrows():
        f = row["feature"]
        if f not in live:
            continue
        vals = live[f].to_numpy(dtype=float)
        if use_seasonal and f in seasonal:
            sc = score_feature(seasonal[f].to_numpy(dtype=float), vals, f)
            kind, n_ref = "seasonal", int(len(seasonal))
        else:
            edges, ref_props = load_edges(row)
            live_props = proportions(vals, edges)
            live_mean = float(np.nanmean(vals))
            sd = float(row["ref_std"]) if row["ref_std"] and row["ref_std"] > 0 else np.nan
            sc = {"psi": psi(ref_props, live_props), "ks": ks_distance(ref_props, live_props),
                  "z": float((live_mean - row["ref_mean"]) / sd) if np.isfinite(sd) else 0.0,
                  "live_mean": live_mean, "ref_mean": float(row["ref_mean"])}
            kind, n_ref = "recent_30d", int(row["n"])
        psi_thr = float(row.get("psi_threshold", config.PSI_THRESHOLD) or config.PSI_THRESHOLD)
        z_thr = float(row.get("z_threshold", config.DRIFT_MIN_Z) or config.DRIFT_MIN_Z)
        scores.append({"metric": FEATURE_TO_METRIC.get(f, f), "feature": f, "drift_type": "data", "score": sc["psi"],
                       "threshold": psi_thr, "z_threshold": z_thr, "ks": sc["ks"], "live_mean": sc["live_mean"],
                       "ref_mean": sc["ref_mean"], "mean_shift_z": sc["z"], "n_live": int(np.isfinite(vals).sum()),
                       "reference_run": latest_run, "reference": kind, "n_reference": n_ref})
    return scores


def is_data_drift(s: dict) -> bool:
    """Distribution change (PSI) *and* a material mean shift, both beyond the
    feature's calibrated natural variability."""
    return s["score"] >= s["threshold"] and abs(s.get("mean_shift_z", 0.0)) >= s.get("z_threshold", config.DRIFT_MIN_Z)


def is_severe_data_drift(s: dict) -> bool:
    return is_data_drift(s) and abs(s.get("mean_shift_z", 0.0)) >= 2 * s.get("z_threshold", config.DRIFT_MIN_Z)


def is_model_drift(s: dict) -> bool:
    return s["score"] >= config.MODEL_DRIFT_RATIO and s.get("n_live", 0) >= config.MODEL_DRIFT_MIN_SAMPLES


def compute_model_drift(store, champions: dict, now: pd.Timestamp) -> list[dict]:
    window_start = now - pd.Timedelta(hours=config.MODEL_DRIFT_WINDOW_H)
    ledger = store.read("forecast_ledger", since=window_start - pd.Timedelta(hours=2 * config.HORIZON_H))
    feats = store.read("weather_features", since=window_start - pd.Timedelta(hours=2))
    if ledger.empty or feats.empty:
        return []
    feats = feats[feats["city"] == config.CITY_KEY]
    actual = build_frame(feats)
    ledger = ledger[(ledger["city"] == config.CITY_KEY)] if "city" in ledger else ledger
    ledger = ledger.sort_values("run_time").drop_duplicates(["metric", "target_ts"], keep="last")
    ledger = ledger[ledger["target_ts"] >= int(window_start.value // 1_000_000)]
    scores = []
    for metric, spec in config.METRICS.items():
        sub = ledger[ledger["metric"] == metric]
        if sub.empty:
            continue
        joined = sub.merge(actual[["ts", *spec["base"]]], left_on="target_ts", right_on="ts", how="inner")
        if joined.empty:
            continue
        truth = joined[spec["base"]].to_numpy(dtype=float)
        if metric == "wind_direction":
            pred = np.column_stack([np.sin(np.deg2rad(joined["forecast"])), np.cos(np.deg2rad(joined["forecast"]))])
        else:
            pred = joined["forecast"].to_numpy(dtype=float)[:, None]
        err = abs_errors(metric, truth, pred)
        err = err[np.isfinite(err)]
        if len(err) == 0:
            continue
        mae = float(err.mean())
        val_mae = champions.get(metric, {}).get("val_mae")
        if val_mae is None or not np.isfinite(val_mae):
            continue
        ratio = mae / max(float(val_mae), MAE_FLOOR[metric])
        scores.append({"metric": metric, "feature": metric, "drift_type": "model", "score": ratio,
                       "threshold": config.MODEL_DRIFT_RATIO, "recent_mae": mae, "val_mae": float(val_mae),
                       "n_live": int(len(err)), "model_type": champions[metric].get("model_type")})
    return scores


def _champions(state) -> dict:
    used = state.get("models_used") or {}
    if used and all(v.get("val_mae") is not None for v in used.values()):
        return used
    out = {}
    reg = get_registry()
    for metric in config.METRICS:
        champ = reg.get_champion(model_name(metric))
        if champ:
            out[metric] = {"val_mae": champ[2].get("val_mae"), "model_type": champ[2].get("model_type")}
    return out


def notify_team(title: str, body: str, open_issue: bool = True) -> list[str]:
    channels = []
    gh_annotation("warning", title, body.replace("\n", " ")[:900])
    if os.getenv("GITHUB_ACTIONS") == "true":
        channels.append("actions_annotation")
    if config.TEAM_WEBHOOK_URL:
        try:
            requests.post(config.TEAM_WEBHOOK_URL, json={"text": f"*{title}*\n{body}", "content": f"**{title}**\n{body}"},
                          timeout=15).raise_for_status()
            channels.append("webhook")
        except Exception as exc:
            log.warning("Team webhook failed: %s", exc)
    if open_issue and config.DRIFT_OPEN_ISSUE and config.GITHUB_TOKEN and config.GITHUB_REPOSITORY:
        try:
            r = requests.post(f"https://api.github.com/repos/{config.GITHUB_REPOSITORY}/issues",
                              headers={"Authorization": f"Bearer {config.GITHUB_TOKEN}",
                                       "Accept": "application/vnd.github+json"},
                              json={"title": title, "body": body, "labels": ["drift", "agentweather"]}, timeout=20)
            r.raise_for_status()
            channels.append("github_issue")
        except Exception as exc:
            log.warning("Opening GitHub issue failed: %s", exc)
    return channels or ["log_only"]


def trigger_training(reason: str) -> str:
    """Request an extra training run through the best available channel.

    1. workflow_dispatch of the training workflow via the GitHub API (works
       with the Actions GITHUB_TOKEN, keeps the hourly run short);
    2. inside Actions without API access: retrain=true is written to
       $GITHUB_OUTPUT and the hourly workflow's `retrain` job calls training;
    3. locally with AW_INLINE_RETRAIN=true: train in-process.
    """
    if config.GITHUB_TOKEN and config.GITHUB_REPOSITORY:
        try:
            r = requests.post(
                f"https://api.github.com/repos/{config.GITHUB_REPOSITORY}/actions/workflows/{config.TRAINING_WORKFLOW_FILE}/dispatches",
                headers={"Authorization": f"Bearer {config.GITHUB_TOKEN}", "Accept": "application/vnd.github+json"},
                json={"ref": os.getenv("GITHUB_REF_NAME", "main"), "inputs": {"reason": reason}}, timeout=20)
            r.raise_for_status()
            return "workflow_dispatch"
        except Exception as exc:
            log.warning("workflow_dispatch failed (%s) - falling back", exc)
    if os.getenv("GITHUB_ACTIONS") == "true" and os.getenv("GITHUB_OUTPUT"):
        return "github_actions_job"
    if config.INLINE_RETRAIN:
        from ..pipelines import training_pipeline

        training_pipeline.run(reason=reason)
        return "inline"
    return "requested_no_channel"


def _hours_since(ts) -> float:
    if not ts:
        return np.inf
    t = pd.Timestamp(ts)
    t = t.tz_localize("UTC") if t.tzinfo is None else t
    return (utcnow() - t).total_seconds() / 3600


def drift_agent(state: AgentState) -> dict:
    store = get_store()
    now = utcnow()
    check_id = new_id("drift-")
    decisions = []

    live = store.read("weather_features", since=now - pd.Timedelta(hours=config.DRIFT_LIVE_WINDOW_H))
    live = live[live["city"] == config.CITY_KEY] if not live.empty else live
    data_scores = compute_data_drift(store, live)
    model_scores = compute_model_drift(store, _champions(state), now)
    all_scores = data_scores + model_scores
    checked_at = naive_utc(now)
    if all_scores:
        store.insert("drift_metrics", pd.DataFrame([{
            "check_id": check_id, "run_id": state["run_id"], "checked_at": checked_at, "metric": s["feature"],
            "drift_type": s["drift_type"], "score": float(s["score"]), "threshold": float(s["threshold"]),
            "drifted": bool(is_data_drift(s) if s["drift_type"] == "data" else is_model_drift(s)), "n_live": int(s.get("n_live", 0)),
            "details": dumps({k: v for k, v in s.items() if k not in ("metric", "feature", "drift_type", "score", "threshold")}),
        } for s in all_scores]))

    data_events = [s for s in data_scores if is_data_drift(s)]
    model_events = [s for s in model_scores if is_model_drift(s)]
    drifted_metrics = sorted({s["metric"] for s in data_events})
    severe = [s for s in data_events if is_severe_data_drift(s)]
    needs_retrain = bool(model_events) or len(drifted_metrics) >= config.DATA_DRIFT_METRICS_FOR_RETRAIN or bool(severe)

    decisions.append(decide(state, "drift", "drift_checked",
                            f"{len(data_scores)} data-drift and {len(model_scores)} model-drift scores; "
                            f"{len(data_events)} data and {len(model_events)} model threshold crossings",
                            data_drifted=[s["feature"] for s in data_events], model_drifted=[s["metric"] for s in model_events]))

    ledger_state = state.get("ledger", {})
    since_request = _hours_since(ledger_state.get("last_retrain_request_time"))
    trainings = store.read("training_runs", since=now - pd.Timedelta(hours=config.RETRAIN_COOLDOWN_H))
    recently_trained = not trainings.empty
    action, channel = "logged", ""
    if needs_retrain:
        if since_request < config.RETRAIN_COOLDOWN_H or recently_trained:
            action = "suppressed_cooldown"
            decisions.append(decide(state, "drift", "retrain_suppressed",
                                    f"Drift crosses retrain threshold but a training run was requested/ran within "
                                    f"{config.RETRAIN_COOLDOWN_H} h"))
        else:
            reasons = [f"model drift {s['metric']} ratio {s['score']:.2f}" for s in model_events]
            reasons += [f"data drift {s['feature']} PSI {s['score']:.2f}" for s in data_events]
            body = (f"Drift Agent run {state['run_id']} detected drift for {config.CITY_NAME} at {now:%Y-%m-%d %H:%M} UTC.\n\n"
                    + "\n".join(f"- {r}" for r in reasons) + "\n\nAn extra training run has been triggered.")
            channels = notify_team(f"AgentWeather drift detected ({len(reasons)} signal(s))", body)
            channel = trigger_training("drift")
            action = "retrain_triggered"
            decisions.append(decide(state, "drift", "retrain_triggered", f"via {channel}; team alerted via {channels}",
                                    reasons=reasons))
    elif data_events:
        action = "team_alerted"
        notify_team("AgentWeather data drift warning",
                    "\n".join(f"- {s['feature']} PSI {s['score']:.2f} (threshold {s['threshold']})" for s in data_events), open_issue=False)
        decisions.append(decide(state, "drift", "team_alerted", "Data drift below the retrain threshold – team warned only"))

    events = []
    for s in data_events + model_events:
        events.append({
            "event_id": new_id("evt-"), "check_id": check_id, "run_id": state["run_id"], "detected_at": checked_at,
            "metric": s["metric"], "feature": s["feature"], "drift_type": s["drift_type"], "score": float(s["score"]),
            "threshold": float(s["threshold"]),
            "severity": "severe" if s["drift_type"] == "model" or is_severe_data_drift(s) else "significant",
            "action": action, "channel": channel,
            "details": dumps({k: v for k, v in s.items() if k not in ("metric", "feature", "drift_type", "score", "threshold")}),
        })
    if events:
        store.insert("drift_log", pd.DataFrame(events))
    set_github_output("retrain", "true" if channel == "github_actions_job" else "false")
    return {"drift_events": events, "drift_scores": all_scores, "retrain_requested": action == "retrain_triggered",
            "retrain_channel": channel, "decisions": decisions}
