"""Agent performance evaluation: alert quality, drift detection, LLM failures.

`python main.py evaluate-agents` writes `agent_evaluation` (feature store) and
reports/agent_performance.md.

1. Alert quality – the Alert Agent's fixed rules are applied hour by hour to
   the champion models' validation forecasts and to what actually happened;
   precision / recall / F1 per hazard rule plus day-level hit rates.
2. Drift detection – the Drift Agent's data-drift test is run on clean
   historical weeks (false-positive rate) and on the same weeks with an
   injected shift (detection rate); the model-drift test is run on clean
   72 h validation windows and with an injected forecast bias.
3. LLM calls – statistics from `agent_call_log` / `agent_failure_log`, plus a
   fault-injection test proving each failure mode falls back correctly.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import config
from .features import heat_index_c
from .store import get_store
from .utils import dumps, log, naive_utc, new_id, utcnow

HOURLY_RULES = {
    # rule: (metric(s), predicate on a wide frame with physical values)
    "aqi >= 101 (USG)": lambda d: d["aqi"] >= 101,
    "aqi >= 151 (unhealthy)": lambda d: d["aqi"] >= 151,
    "heat index >= 32 °C": lambda d: heat_index_c(d["temperature"], d["humidity"]) >= 32,
    "heat index >= 41 °C": lambda d: heat_index_c(d["temperature"], d["humidity"]) >= 41,
    "temperature >= 40 °C": lambda d: d["temperature"] >= 40,
    "rain >= 2.5 mm/h": lambda d: d["precipitation"] >= 2.5,
    "rain likely (p >= 70%) vs rain observed": lambda d: d["rain_probability"] >= 0.7,
    "humidity >= 90% & T >= 28 °C": lambda d: (d["humidity"] >= 90) & (d["temperature"] >= 28),
    "humidity <= 20%": lambda d: d["humidity"] <= 20,
    "UV >= 6": lambda d: d["uv_index"] >= 6,
    "UV >= 8": lambda d: d["uv_index"] >= 8,
    "wind >= 10.8 m/s": lambda d: d["wind_speed"] >= 10.8,
}


def _prf(pred: np.ndarray, act: np.ndarray) -> dict:
    tp = int((pred & act).sum()); fp = int((pred & ~act).sum()); fn = int((~pred & act).sum())
    precision = tp / (tp + fp) if tp + fp else np.nan
    recall = tp / (tp + fn) if tp + fn else np.nan
    f1 = 2 * precision * recall / (precision + recall) if precision and recall and np.isfinite(precision * recall) else np.nan
    return {"tp": tp, "fp": fp, "fn": fn, "precision": precision, "recall": recall, "f1": f1,
            "actual_hours": int(act.sum()), "alert_hours": int(pred.sum())}


def alert_quality(store) -> list[dict]:
    vp = store.read("validation_predictions")
    if vp.empty:
        return []
    last = vp.sort_values("datetime")["train_run_id"].iloc[-1]
    vp = vp[vp["train_run_id"] == last]
    pred = vp.pivot_table(index="datetime", columns="metric", values="predicted")
    act = vp.pivot_table(index="datetime", columns="metric", values="actual")
    # for rain_probability the "actual" column is the observed 0/1 rain flag
    rows = []
    day_pred_any, day_act_any = {}, {}
    for rule, fn in HOURLY_RULES.items():
        p = np.asarray(fn(pred), dtype=bool)
        a = np.asarray(act["rain_probability"] >= 0.5 if "rain likely" in rule else fn(act), dtype=bool)
        r = _prf(p, a)
        days = pd.to_datetime(pred.index).floor("D")
        dp = pd.Series(p, index=days).groupby(level=0).any()
        da = pd.Series(a, index=days).groupby(level=0).any()
        day_pred_any[rule], day_act_any[rule] = dp, da
        dr = _prf(dp.to_numpy(), da.to_numpy())
        rows.append({"section": "alert_quality", "item": rule, "value": r["f1"],
                     "details": dumps({**r, "day_precision": dr["precision"], "day_recall": dr["recall"],
                                       "hazard_days": dr["actual_hours"], "alert_days": dr["alert_hours"],
                                       "hours": int(len(p)), "train_run_id": last})})
    # micro-average over rules that occurred or were alerted
    tot = {k: sum(int(eval_details(r)[k]) for r in rows) for k in ("tp", "fp", "fn")}
    prec = tot["tp"] / (tot["tp"] + tot["fp"]) if tot["tp"] + tot["fp"] else np.nan
    rec = tot["tp"] / (tot["tp"] + tot["fn"]) if tot["tp"] + tot["fn"] else np.nan
    f1 = 2 * prec * rec / (prec + rec) if np.isfinite(prec) and np.isfinite(rec) and prec + rec else np.nan
    rows.append({"section": "alert_quality", "item": "ALL RULES (micro-average)", "value": f1,
                 "details": dumps({**tot, "precision": prec, "recall": rec, "f1": f1})})
    return rows


def eval_details(row: dict) -> dict:
    import json

    return json.loads(row["details"])


def live_alert_stats(store) -> list[dict]:
    alerts = store.read("alerts")
    runs = store.read("ledger_runs")
    if runs.empty:
        return []
    out = [{"section": "alert_quality", "item": "live: agent runs", "value": float(len(runs)), "details": ""}]
    if not alerts.empty:
        per_run = alerts.groupby("run_id")["rule_id"].nunique()
        out += [
            {"section": "alert_quality", "item": "live: share of runs with an alert", "value": float(len(per_run) / len(runs)), "details": ""},
            {"section": "alert_quality", "item": "live: bulletins written by LLM (share)",
             "value": float(alerts.drop_duplicates("run_id")["text_source"].str.startswith("llm").mean()),
             "details": dumps(alerts.drop_duplicates("run_id")["text_source"].value_counts().to_dict())},
        ]
    return out


def drift_detection(store, trials: int = 40) -> list[dict]:
    from .agents.drift_agent import compute_data_drift, is_data_drift

    feats = store.read("weather_features")
    if feats.empty:
        return []
    feats = feats[feats["city"] == config.CITY_KEY].sort_values("ts").reset_index(drop=True)
    rng = np.random.default_rng(config.RANDOM_SEED + 1)  # different windows from the calibration sample
    W = config.DRIFT_LIVE_WINDOW_H
    # windows from the most recent ~150 days so the seasonal reference has preceding weeks
    lo = max(W + 14 * 24, len(feats) - 150 * 24)
    starts = rng.integers(lo, len(feats) - W, size=trials)
    targets = ["aqi", "temperature", "humidity", "wind_speed"]
    clean_alarm, clean_feature_alarm = [], []
    detect = {(t, k): [] for t in targets for k in (1, 2)}
    for s0 in starts:
        live = feats.iloc[s0:s0 + W].copy()
        scores = compute_data_drift(store, live, pool=feats)
        flagged = [s for s in scores if is_data_drift(s)]
        clean_alarm.append(len(flagged) > 0)
        clean_feature_alarm.append(len(flagged) / max(len(scores), 1))
        for t in targets:
            for k in (1, 2):
                shifted = live.copy()
                shifted[t] = shifted[t] + k * feats[t].std()  # +k standard deviations
                sc = [s for s in compute_data_drift(store, shifted, pool=feats) if s["feature"] == t]
                detect[(t, k)].append(bool(sc and is_data_drift(sc[0])))
    ref = store.read("drift_reference")
    thr = {}
    if not ref.empty:
        ref = ref[ref["train_run_id"] == ref.sort_values("created_at")["train_run_id"].iloc[-1]]
        thr = {r["feature"]: (round(r["psi_threshold"], 2), round(r["z_threshold"], 2)) for _, r in ref.iterrows()}
    rows = [
        {"section": "drift_detection", "item": "data drift: calibrated thresholds (PSI, |z|) per feature",
         "value": float(len(thr)), "details": dumps(thr)},
        {"section": "drift_detection", "item": "data drift: false-alarm rate (clean weeks, any of 10 features)",
         "value": float(np.mean(clean_alarm)), "details": dumps({"trials": trials, "window_h": W})},
        {"section": "drift_detection", "item": "data drift: false-alarm rate (per feature)",
         "value": float(np.mean(clean_feature_alarm)), "details": ""},
    ]
    for (t, k), hits in detect.items():
        rows.append({"section": "drift_detection", "item": f"data drift: detection rate, +{k}σ shift in {t}",
                     "value": float(np.mean(hits)), "details": dumps({"trials": trials})})

    vp = store.read("validation_predictions")
    if not vp.empty:
        last = vp.sort_values("datetime")["train_run_id"].iloc[-1]
        vp = vp[vp["train_run_id"] == last]
        fa, det = [], []
        for metric, g in vp.groupby("metric"):
            if metric == "wind_direction":
                err_all = np.abs((g["predicted"] - g["actual"] + 180) % 360 - 180).to_numpy()
            else:
                err_all = np.abs(g["predicted"] - g["actual"]).to_numpy()
            val_mae = err_all.mean()
            rmse = np.sqrt(np.mean(err_all ** 2))
            from .agents.drift_agent import MAE_FLOOR

            for _ in range(max(5, trials // 4)):
                i = rng.integers(0, max(1, len(g) - config.MODEL_DRIFT_WINDOW_H))
                w = g.iloc[i:i + config.MODEL_DRIFT_WINDOW_H]
                if metric == "wind_direction":
                    e = np.abs((w["predicted"] - w["actual"] + 180) % 360 - 180)
                    e_bias = np.abs((w["predicted"] + 2 * rmse - w["actual"] + 180) % 360 - 180)
                else:
                    e = np.abs(w["predicted"] - w["actual"])
                    e_bias = np.abs(w["predicted"] + 2 * rmse - w["actual"])
                fa.append(e.mean() / max(val_mae, MAE_FLOOR[metric]) >= config.MODEL_DRIFT_RATIO)
                det.append(e_bias.mean() / max(val_mae, MAE_FLOOR[metric]) >= config.MODEL_DRIFT_RATIO)
        rows += [
            {"section": "drift_detection", "item": "model drift: false-alarm rate (clean 72 h windows)",
             "value": float(np.mean(fa)), "details": dumps({"windows": len(fa)})},
            {"section": "drift_detection", "item": "model drift: detection rate (+2×RMSE forecast bias)",
             "value": float(np.mean(det)), "details": dumps({"windows": len(det)})},
        ]
    dlog = store.read("drift_log")
    rows.append({"section": "drift_detection", "item": "live: drift events logged", "value": float(len(dlog)),
                 "details": dumps(dlog["action"].value_counts().to_dict()) if not dlog.empty else ""})
    return rows


class _Resp:
    def __init__(self, status, payload=None, text=""):
        self.status_code, self._payload, self.text = status, payload, text

    def json(self):
        return self._payload


def fallback_injection() -> list[dict]:
    """Drive the Alert and Report agents' LLM step through every failure mode."""
    import requests

    from .agents.llm import LLMClient, Provider

    good_alert = '{"general_public": "WARNING: Unhealthy air. Stay indoors when possible.", ' \
                 '"sensitive_groups": "WARNING: Avoid outdoor exertion and keep medicine at hand.", ' \
                 '"outdoor_workers": "WARNING: Wear N95 masks and take indoor breaks."}'

    def transport_for(mode):
        def t(url, headers=None, json=None, timeout=None):
            if mode == "timeout":
                raise requests.Timeout()
            if mode == "rate_limit":
                return _Resp(429, text="rate limited")
            if mode == "server_error":
                return _Resp(503, text="unavailable")
            if mode == "invalid":
                return _Resp(200, {"choices": [{"message": {"content": "Sorry, I cannot help."}}]})
            return _Resp(200, {"choices": [{"message": {"content": good_alert}}], "usage": {}})
        return t

    validator = lambda text: (text.strip().startswith("{") and "WARNING" in text, "invalid")  # noqa: E731
    chain = [Provider("mock", "http://mock", "k", "primary"), Provider("mock", "http://mock", "k", "secondary")]
    rows = []

    class _NullStore:
        def insert(self, *a, **k):
            pass

    for mode in ("ok", "timeout", "rate_limit", "server_error", "invalid"):
        client = LLMClient("fault-injection", store=_NullStore(), chain=chain, transport=transport_for(mode))
        text, info = client.complete("alert", "sys", "user", validator=validator)
        fell_back = text is None
        expected_fallback = mode != "ok"
        rows.append({"section": "llm_calls", "item": f"fault injection: {mode}",
                     "value": float(fell_back == expected_fallback),
                     "details": dumps({"attempts": len(client.calls), "statuses": [c["status"] for c in client.calls],
                                       "final_source": info["source"]})})
    # mixed: first provider fails, second succeeds
    calls = {"n": 0}

    def flaky(url, headers=None, json=None, timeout=None):
        calls["n"] += 1
        return _Resp(503, text="down") if calls["n"] == 1 else _Resp(200, {"choices": [{"message": {"content": good_alert}}]})

    client = LLMClient("fault-injection", store=_NullStore(), chain=chain, transport=flaky)
    text, info = client.complete("alert", "sys", "user", validator=validator)
    rows.append({"section": "llm_calls", "item": "fault injection: primary down, secondary up",
                 "value": float(text is not None and info["model"] == "secondary"),
                 "details": dumps({"statuses": [c["status"] for c in client.calls], "final_source": info["source"]})})
    return rows


def llm_stats(store) -> list[dict]:
    calls = store.read("agent_call_log")
    fails = store.read("agent_failure_log")
    reports = store.read("weather_reports")
    rows = []
    if calls.empty:
        return rows
    ok = calls["status"] == "success"
    succ = calls[ok]
    rows += [
        {"section": "llm_calls", "item": "total LLM calls", "value": float(len(calls)), "details": ""},
        {"section": "llm_calls", "item": "success rate", "value": float(ok.mean()), "details": ""},
        {"section": "llm_calls", "item": "failed calls (failure log)", "value": float(len(fails)),
         "details": dumps(fails["status"].value_counts().to_dict()) if not fails.empty else ""},
        {"section": "llm_calls", "item": "median latency (ms, successful)",
         "value": float(succ["latency_ms"].median()) if len(succ) else np.nan, "details": ""},
        {"section": "llm_calls", "item": "p95 latency (ms, successful)",
         "value": float(succ["latency_ms"].quantile(0.95)) if len(succ) else np.nan, "details": ""},
    ]
    for agent, g in calls.groupby("agent"):
        rows.append({"section": "llm_calls", "item": f"success rate – {agent} agent", "value": float((g["status"] == "success").mean()),
                     "details": dumps(g["status"].value_counts().to_dict())})
    if not reports.empty:
        rows.append({"section": "llm_calls", "item": "reports published via template fallback (share)",
                     "value": float((reports["text_source"] == "template").mean()),
                     "details": dumps(reports["text_source"].value_counts().to_dict())})
    return rows


def run(drift_trials: int = 40) -> dict:
    store = get_store()
    eval_id = new_id("eval-")
    rows = alert_quality(store) + live_alert_stats(store) + drift_detection(store, drift_trials) + \
        llm_stats(store) + fallback_injection()
    when = naive_utc(utcnow())
    df = pd.DataFrame(rows)
    df.insert(0, "eval_id", eval_id)
    df["evaluated_at"] = when
    df["value"] = df["value"].astype(float)
    store.insert("agent_evaluation", df)
    store.flush()

    md = ["# Agent performance evaluation", "", f"*Evaluation `{eval_id}` – {when:%Y-%m-%d %H:%M} UTC – "
          f"generated by `python main.py evaluate-agents`.*", ""]
    titles = {"alert_quality": "Alert quality (rules on champion validation forecasts vs. observed)",
              "drift_detection": "Drift detection", "llm_calls": "LLM calls and fallbacks"}
    for section, g in df.groupby("section", sort=False):
        md += [f"## {titles.get(section, section)}", "", "| item | value | details |", "|---|---|---|"]
        for _, r in g.iterrows():
            v = "–" if not np.isfinite(r["value"]) else (f"{r['value']:.3f}" if abs(r["value"]) < 10 else f"{r['value']:.0f}")
            item = r["item"].replace("|", "\\|")
            details = str(r["details"])[:220].replace("|", "/")
            md.append(f"| {item} | {v} | {details} |")
        md.append("")
    out = config.REPORTS_DIR / "agent_performance.md"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(md), encoding="utf-8")
    log.info("Agent evaluation written to %s", out)
    return {"eval_id": eval_id, "rows": len(df), "report": str(out),
            "summary": {r["item"]: (round(r["value"], 3) if np.isfinite(r["value"]) else None) for r in rows}}
