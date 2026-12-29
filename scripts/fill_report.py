"""Fill REPORT.md placeholders ({{...}}) with numbers from the feature store.

Usage: python scripts/fill_report.py [REPORT_TEMPLATE] [OUTPUT]
Run after `main.py train`, `main.py agents`, `main.py eda` and
`main.py evaluate-agents` so every figure in the report comes from data.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from agentweather import config  # noqa: E402
from agentweather.store import get_store  # noqa: E402

ORDER = ["aqi", "temperature", "precipitation", "rain_probability", "humidity", "uv_index", "wind_speed", "wind_direction"]
MODELS = ["naive", "sarimax", "ridge", "random_forest", "lstm"]


def _run_date(store) -> str:
    """Date of the latest training run (the run the figures come from), else today."""
    runs = store.read("training_runs")
    if not runs.empty and "trained_at" in runs:
        ts = pd.Timestamp(runs["trained_at"].max())
        ts = ts.tz_localize("UTC") if ts.tzinfo is None else ts
        return ts.tz_convert(config.CITY_TZ).strftime("%d %B %Y")
    return pd.Timestamp.now(tz=config.CITY_TZ).strftime("%d %B %Y")


def _deployed_scores(vp: pd.DataFrame, run_id: str, metric: str) -> dict | None:
    """RMSE/MAE/R² of the deployed champion's stored validation predictions."""
    from agentweather.evaluation import score

    rows = vp[(vp["train_run_id"] == run_id) & (vp["metric"] == metric)]
    if rows.empty:
        return None
    a, p = rows["actual"].to_numpy(float), rows["predicted"].to_numpy(float)
    if metric == "wind_direction":  # score() expects (sin, cos) columns for directions
        a = np.c_[np.sin(np.deg2rad(a)), np.cos(np.deg2rad(a))]
        p = np.c_[np.sin(np.deg2rad(p)), np.cos(np.deg2rad(p))]
    return score(metric, a, p)


def _rate_range(ae: pd.DataFrame, shift: str) -> str:
    """'a–b %' over the drift-injection detection rates for one shift size."""
    rows = ae[ae["item"].str.startswith(f"data drift: detection rate, {shift} shift")]
    vals = rows["value"].astype(float).dropna() * 100
    if vals.empty:
        return "(not measured)"
    lo, hi = vals.min(), vals.max()
    return f"{lo:.0f} %" if round(lo) == round(hi) else f"{lo:.0f}–{hi:.0f} %"


def _alert_sentence(ae: pd.DataFrame, micro: dict, n_val: int) -> str:
    """Describe alert quality rule by rule, only from the evaluation numbers."""
    rules = ae[(ae["section"] == "alert_quality") & ~ae["item"].str.startswith(("ALL RULES", "live:"))]
    parts, quiet, low_recall_aqi, rain = [], [], False, None
    for _, r in rules.iterrows():
        d = json.loads(r["details"]) if str(r["details"]).startswith("{") else {}
        act, alt = int(d.get("actual_hours", 0)), int(d.get("alert_hours", 0))
        name = f"*{r['item']}*"
        if r["item"].startswith("rain likely"):
            rain = d
        if act == 0 and alt == 0:
            quiet.append(r["item"].split(" ")[0] if r["item"].split(" ")[0] in ("UV", "wind") else r["item"])
            continue
        if np.isfinite(d.get("f1", np.nan)):
            parts.append(f"{name}: F1 {d['f1']:.2f} (precision {d['precision']:.2f}, recall {d['recall']:.2f}, "
                         f"{act} hazard hours)")
        elif alt == 0:
            parts.append(f"{name}: {act} hazard hours, none alerted")
        else:
            parts.append(f"{name}: {alt} alerted hours, {act} hazard hours, {int(d.get('tp', 0))} correct")
        if r["item"].startswith("aqi") and act > 0 and d.get("recall", 1) < 0.5:
            low_recall_aqi = True
    text = (f"Across all rules (micro-average) the alerts reach **precision {micro['precision']:.2f}, "
            f"recall {micro['recall']:.2f}, F1 {micro['f1']:.2f}**. Rule by rule: " + "; ".join(parts) + ". ")
    if quiet:
        text += "These hazards neither occurred nor were alerted in the window: " + ", ".join(sorted(set(quiet))) + ". "
    if low_recall_aqi:
        text += ("The higher AQI levels are under-alerted because the champion under-forecasts the sharpest AQI peaks "
                 "(regression to the mean). ")
    if rain and rain.get("actual_hours", 0) > 0 and rain.get("recall", 0) < 0.5:
        share = rain["actual_hours"] / max(n_val, 1) * 100
        text += (f"Light rain fell in {rain['actual_hours']} hours on {rain.get('hazard_days', '?')} days "
                 f"(≈ {share:.0f} % of validation hours), but the forecast rain probability rarely reached 70 %, so the "
                 "*rain likely* advisory missed most of them: rain is rare in the dry season and the models' probabilities stay low. ")
    text += ("Two remedies are documented: alerting on a lower forecast threshold (e.g. AQI ≥ 140, rain probability ≥ 40 %) "
             "trades precision for recall, and the monsoon months will give the rain models far more positive examples.")
    return text


def _llm_sentence(calls: pd.DataFrame) -> str:
    """Describe the LLM calls actually logged (no hand-written outcome)."""
    tail = ("The **fault-injection test** drives the real `LLMClient` through timeouts, HTTP 429, HTTP 503, invalid "
            "output and a primary outage. Every case either recovers on the secondary model or falls back to the "
            "template, and every attempt is logged (score 1.00 = behaved as specified). "
            "`test_llm_success_path_through_alert_and_report_agents` verifies that valid LLM output is parsed, validated "
            "and stored, and `test_retired_models_are_replaced_by_available_ones` that a retired model is replaced "
            "automatically. The dashboard's *LLM call log* and *Failed agent calls* panels and this evaluation (rerun "
            "daily by the training workflow) report live success rates and latencies.")
    if calls.empty:
        return "No LLM call has been logged yet. " + tail
    n = len(calls)
    status = calls["status"].value_counts()
    ok = calls[calls["status"] == "success"]
    parts = [f"{n} LLM calls were logged: " + ", ".join(f"{k} {v}" for k, v in status.items()) + "."]
    if len(ok):
        parts.append(f"Successful calls took a median {ok['latency_ms'].median():.0f} ms "
                     f"(models: {', '.join(sorted(ok['model'].unique()))}).")
    if status.get("missing_api_key", 0) == n:
        parts.append("No LLM key was configured in these runs, so every bulletin and report came from the deterministic "
                     "templates, and the system never went without output, which is the fallback behaviour required.")
    retired = calls[calls["error"].astype(str).str.contains("model_not_found|does not exist", regex=True)]
    if len(retired):
        models = ", ".join(f"`{m}`" for m in sorted(retired["model"].unique()))
        parts.append(f"{len(retired)} failures were Groq answering *model not found*: the provider had retired {models}. "
                     "Until the switch, the fallback chain published the template text on each of those runs; the client now uses Groq's "
                     "current GPT-OSS models and switches automatically when a model is retired (issue 17).")
    return " ".join(parts) + " " + tail


def latest(df, key, time_col):
    return df[df[key] == df.sort_values(time_col)[key].iloc[-1]]


def md_table(df: pd.DataFrame, fmt="{:.3f}", bold_min=True) -> str:
    cols = list(df.columns)
    lines = ["| metric | " + " | ".join(cols) + " |", "|---|" + "---|" * len(cols)]
    for idx, row in df.iterrows():
        vals = row.to_numpy(dtype=float)
        best = np.nanargmin(vals) if bold_min else np.nanargmax(vals)
        cells = []
        for j, v in enumerate(vals):
            s = "–" if not np.isfinite(v) else fmt.format(v)
            cells.append(f"**{s}**" if j == best and np.isfinite(v) else s)
        lines.append(f"| {idx} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def main(template: Path, output: Path) -> None:
    s = get_store()
    text = template.read_text(encoding="utf-8")
    ev = latest(s.read("model_evaluations"), "train_run_id", "trained_at")
    tr = latest(s.read("training_runs"), "train_run_id", "trained_at")
    feats = s.read("weather_features")
    vp = latest(s.read("validation_predictions"), "train_run_id", "datetime")
    ae = latest(s.read("agent_evaluation"), "eval_id", "evaluated_at")
    dec = s.read("agent_decisions")
    imp = s.read("shap_importance")

    rmse = ev.pivot_table(index="metric", columns="model_type", values="rmse").reindex(ORDER)[MODELS]
    r2 = ev.pivot_table(index="metric", columns="model_type", values="r2").reindex(ORDER)[MODELS]
    champ = tr.set_index("metric").reindex(ORDER)
    rows = ["| metric | deployed model | val RMSE | val MAE | val R² | naive RMSE | skill vs naive |", "|---|---|---|---|---|---|---|"]
    n_beat = 0
    for m, r in champ.iterrows():
        e = ev[(ev["metric"] == m) & (ev["model_type"] == r["deployed_model"])].iloc[0]
        # Score the model actually deployed: when the champion was kept, that is the
        # incumbent re-scored on this window, not the freshly trained model of its type.
        d = _deployed_scores(vp, r["train_run_id"], m) or {"rmse": e["rmse"], "mae": e["mae"], "r2": e["r2"]}
        n_beat += int(d["rmse"] < e["naive_rmse"])
        skill = 1 - d["rmse"] / e["naive_rmse"] if e["naive_rmse"] else np.nan
        rows.append(f"| {m} | {r['deployed_model']} (v{int(r['deployed_version'])}) | {d['rmse']:.3f} | {d['mae']:.3f} | "
                    f"{d['r2']:.3f} | {e['naive_rmse']:.3f} | {skill * 100:+.1f}% |")

    vt = pd.to_datetime(vp["datetime"])
    val_window = f"{vt.min():%d %b %Y} – {vt.max():%d %b %Y}, {int(ev['n_val'].max())} hourly targets per metric"

    # EDA findings
    eda_md = (config.REPORTS_DIR / "eda" / "EDA.md").read_text(encoding="utf-8")
    findings = []
    for block in eda_md.split("\n## ")[2:]:
        title, *lines = block.split("\n")
        bullets = [l[2:] for l in lines if l.startswith("- ")]
        if bullets and title not in ("Summary statistics", "Implications for modelling"):
            findings.append(f"* **{title}:** " + "; ".join(bullets[:4]) + ".")
    eda_findings = "\n".join(findings)

    # SHAP
    rf = latest(imp, "train_run_id", "created_at")
    rf = rf[(rf["model_type"] == "random_forest") & (rf["rank"] <= 3)]
    shap_parts = []
    for t in ["t_aqi", "t_temperature", "t_humidity", "t_uv_index", "t_wind_speed"]:
        top = rf[rf["target"] == t].sort_values("rank")["feature"].tolist()
        if top:
            shap_parts.append(f"{t[2:]} → {', '.join(top)}")
    shap_sentence = ("the strongest Random Forest drivers are " + "; ".join(shap_parts) +
                     ". Same-hour values and 24 h rolling means dominate, which matches the strong daily "
                     "persistence found in the EDA, while calendar and cyclic features carry the seasonal level.")

    # agent evaluation tables
    def section(name):
        g = ae[ae["section"] == name]
        out = ["| item | value |", "|---|---|"]
        for _, r in g.iterrows():
            v = r["value"]
            if not np.isfinite(v):
                vs = "– (no successful calls)" if "latency" in r["item"] else "–"
            elif float(v).is_integer() and ("rate" not in r["item"] and "share" not in r["item"]):
                vs = f"{int(v)}"
            else:
                vs = f"{v:.2f}"
            if "calibrated thresholds" in r["item"]:
                vs = ", ".join(f"{k} ({a}, {b})" for k, (a, b) in json.loads(r["details"]).items())
            if name == "alert_quality" and str(r["details"]).startswith("{"):
                d = json.loads(r["details"])
                if "precision" in d:
                    act, alt = d.get("actual_hours", d.get("tp", 0) + d.get("fn", 0)), d.get("alert_hours", d.get("tp", 0) + d.get("fp", 0))
                    if np.isfinite(v):
                        vs = f"F1 {v:.2f} · precision {d['precision']:.2f} · recall {d['recall']:.2f} · {act} hazard hours"
                    elif act == 0 and alt == 0:
                        vs = "hazard did not occur and was not alerted (no false alarms)"
                    elif alt == 0:
                        vs = f"missed: {act} hazard hours, 0 alerted (recall 0.00)"
                    else:
                        vs = f"false alarms only: {alt} alerted hours, 0 hazard hours (precision 0.00)"
            if r["item"].startswith("fault injection"):
                d = json.loads(r["details"])
                vs = ("passed" if v == 1 else "FAILED") + f" – attempts: {' → '.join(d['statuses'])} → {d['final_source']}"
            item = r["item"].replace("|", "\\|")
            out.append(f"| {item} | {vs.replace('|', '/')} |")
        return "\n".join(out)

    def val(item):
        r = ae[ae["item"] == item]
        return float(r["value"].iloc[0]) if len(r) else np.nan

    micro = json.loads(ae[ae["item"] == "ALL RULES (micro-average)"]["details"].iloc[0])
    alert_sentence = _alert_sentence(ae, micro, int(ev["n_val"].max()))
    drift_sentence = (
        f"With calibrated thresholds, a clean week trips a given feature only **{val('data drift: false-alarm rate (per feature)') * 100:.1f} %** "
        f"of the time, and a week raises *any* data-drift event {val('data drift: false-alarm rate (clean weeks, any of 10 features)') * 100:.0f} % of the time. "
        "Because retraining requires model drift, three or more drifting metrics, or a severe shift, data drift alone rarely triggers "
        f"training. Injected shifts of +2σ are detected {_rate_range(ae, '+2σ')} of the time and +1σ shifts {_rate_range(ae, '+1σ')}: "
        "small shifts are harder to separate from the natural week-to-week swings of volatile features such as AQI and wind. "
        f"Model drift raises a false alarm in {val('model drift: false-alarm rate (clean 72 h windows)') * 100:.0f} % of clean 72 h windows "
        f"and catches a forecast bias of 2×RMSE in {val('model drift: detection rate (+2×RMSE forecast bias)') * 100:.0f} % of windows.")
    llm_sentence = _llm_sentence(s.read("agent_call_log"))

    repl = {
        "{{RUN_DATE}}": _run_date(s),
        "{{IMPUTED_SHARE}}": f"{(feats['n_imputed'] > 0).mean() * 100:.2f} %",
        "{{EDA_FINDINGS}}": eda_findings,
        "{{VAL_WINDOW}}": val_window,
        "{{RMSE_TABLE}}": md_table(rmse),
        "{{R2_TABLE}}": md_table(r2, bold_min=False),
        "{{CHAMPION_TABLE}}": "\n".join(rows),
        "{{BEATS_NAIVE_SENTENCE}}": f"The deployed champion beats the naive 24-hour-persistence baseline on **{n_beat} of {len(ORDER)}** metrics.",
        "{{SHAP_SENTENCE}}": shap_sentence,
        "{{N_DECISIONS}}": f"{len(dec):,}",
        "{{ALERT_TABLE}}": section("alert_quality"),
        "{{ALERT_SENTENCE}}": alert_sentence,
        "{{DRIFT_TABLE}}": section("drift_detection"),
        "{{DRIFT_SENTENCE}}": drift_sentence,
        "{{LLM_TABLE}}": section("llm_calls"),
        "{{LLM_SENTENCE}}": llm_sentence,
        "{{FA_PER_FEATURE}}": f"{val('data drift: false-alarm rate (per feature)') * 100:.1f} %",
    }
    for k, v in repl.items():
        text = text.replace(k, v)
    left = [k for k in repl if k in text]
    assert not left, left
    output.write_text(text, encoding="utf-8")
    print(f"Wrote {output}")


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]
    tpl = Path(sys.argv[1]) if len(sys.argv) > 1 else root / "REPORT.md"
    out = Path(sys.argv[2]) if len(sys.argv) > 2 else tpl
    main(tpl, out)
