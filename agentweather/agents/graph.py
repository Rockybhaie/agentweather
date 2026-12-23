"""The agent graph (LangGraph).

    START -> load_ledger -> forecast -> alert --(report due / new alert?)--> report -> drift -> save_ledger -> END
                                              \\------------(not due)-------------/

Four agents (forecast, alert, report, drift) are nodes of one StateGraph.
The shared state is restored at the start of a run from the Forecast Ledger
(`ledger_runs`: last alert signature, last report time, last retrain request,
...) and written back at the end, so agents share memory between hourly runs.
"""
from __future__ import annotations

import json
import time

import pandas as pd
from langgraph.graph import END, START, StateGraph

from .. import config
from ..store import get_store
from ..utils import dumps, log, naive_utc, new_id, utcnow
from .alert_agent import alert_agent
from .drift_agent import drift_agent
from .forecast_agent import forecast_agent
from .report_agent import report_agent, report_due
from .state import AgentState, decide


def load_ledger(state: AgentState) -> dict:
    store = get_store()
    runs = store.read("ledger_runs")
    ledger: dict = {}
    if not runs.empty:
        runs = runs[runs["city"] == config.CITY_KEY] if "city" in runs else runs
        if not runs.empty:
            last = runs.sort_values("run_time").iloc[-1]
            try:
                ledger = json.loads(last["state_json"])
            except Exception:
                ledger = {}
            ledger["previous_run_id"] = last["run_id"]
    d = decide(state, "orchestrator", "ledger_loaded",
               f"Restored shared state from run {ledger.get('previous_run_id', 'none (first run)')}",
               keys=sorted(ledger))
    return {"ledger": ledger, "decisions": [d]}


def route_after_alert(state: AgentState) -> str:
    due, reason = report_due(state)
    decide(state, "orchestrator", "route_report" if due else "skip_report",
           f"Weather report {'due' if due else 'not due'} ({reason})")
    return "report" if due else "drift"


def save_ledger(state: AgentState) -> dict:
    store = get_store()
    prev = state.get("ledger", {}) or {}
    now = utcnow()
    report = state.get("report") or {}
    new_state = {
        "last_run_id": state["run_id"],
        "last_run_time": str(now),
        "run_count": int(prev.get("run_count", 0)) + 1,
        "last_alert_signature": state.get("alert_signature", prev.get("last_alert_signature", [])),
        "last_alert_time": str(now) if state.get("alert_signature") else prev.get("last_alert_time"),
        "last_new_alert_time": str(now) if state.get("new_alert") else prev.get("last_new_alert_time"),
        "last_report_time": report.get("issued_at") or prev.get("last_report_time"),
        "last_report_id": report.get("report_id") or prev.get("last_report_id"),
        "last_retrain_request_time": str(now) if state.get("retrain_requested") else prev.get("last_retrain_request_time"),
        "last_drift_check": str(now),
        "last_models_used": state.get("models_used", prev.get("last_models_used", {})),
        "latest_feature_time": state.get("latest_feature_time"),
    }
    calls = store.read("agent_call_log")
    calls = calls[calls["run_id"] == state["run_id"]] if not calls.empty else calls
    row = {
        "run_id": state["run_id"], "run_time": naive_utc(pd.Timestamp(state["run_time"])), "city": config.CITY_KEY,
        "mode": state.get("mode", "auto"), "status": "ok" if not state.get("errors") else "degraded",
        "errors": dumps(state.get("errors", [])), "latest_feature_time": str(state.get("latest_feature_time")),
        "staleness_h": float(state.get("staleness_h") or 0.0), "n_forecasts": int(len(state.get("forecasts", []))),
        "n_hazards": int(len(state.get("hazards", []))), "new_alert": bool(state.get("new_alert", False)),
        "report_written": bool(report), "report_trigger": str(state.get("report_reason") or ""),
        "drift_events": int(len(state.get("drift_events", []))),
        "retrain_requested": bool(state.get("retrain_requested", False)),
        "retrain_channel": str(state.get("retrain_channel") or ""),
        "llm_calls": int(len(calls)), "llm_failures": int((calls["status"] != "success").sum()) if len(calls) else 0,
        "state_json": dumps(new_state),
    }
    store.insert("ledger_runs", pd.DataFrame([row]))
    d = decide(state, "orchestrator", "ledger_saved", "Shared state persisted to the Forecast Ledger",
               run_count=new_state["run_count"])
    return {"decisions": [d]}


def build_graph():
    g = StateGraph(AgentState)
    g.add_node("load_ledger", load_ledger)
    g.add_node("forecast", forecast_agent)
    g.add_node("alert", alert_agent)
    g.add_node("report", report_agent)
    g.add_node("drift", drift_agent)
    g.add_node("save_ledger", save_ledger)
    g.add_edge(START, "load_ledger")
    g.add_edge("load_ledger", "forecast")
    g.add_edge("forecast", "alert")
    g.add_conditional_edges("alert", route_after_alert, {"report": "report", "drift": "drift"})
    g.add_edge("report", "drift")
    g.add_edge("drift", "save_ledger")
    g.add_edge("save_ledger", END)
    return g.compile()


def run_graph(mode: str = "auto", force_report: bool = False) -> dict:
    t0 = time.time()
    run_id = new_id("run-")
    state: AgentState = {"run_id": run_id, "run_time": str(utcnow()), "mode": mode, "force_report": force_report,
                         "decisions": [], "errors": []}
    log.info("Agent graph run %s (mode=%s)", run_id, mode)
    final = build_graph().invoke(state)
    get_store().flush()
    summary = {
        "run_id": run_id, "duration_s": round(time.time() - t0, 1),
        "latest_feature_time": final.get("latest_feature_time"),
        "forecasts": len(final.get("forecasts", [])),
        "models_used": {m: f"{v['model_type']} v{v['version']}" for m, v in (final.get("models_used") or {}).items()},
        "hazards": [f"{h['level']}: {h['title']}" for h in final.get("hazards", [])],
        "new_alerts": final.get("new_alerts", []),
        "alert_text_source": final.get("alert_source"),
        "report": {"headline": final.get("report", {}).get("headline"), "source": final.get("report", {}).get("text_source"),
                   "trigger": final.get("report_reason")} if final.get("report") else None,
        "drift_events": [f"{e['drift_type']}:{e['feature']} {e['score']:.2f}>={e['threshold']}" for e in final.get("drift_events", [])],
        "retrain_requested": final.get("retrain_requested", False),
        "decisions": len(final.get("decisions", [])),
    }
    return summary
