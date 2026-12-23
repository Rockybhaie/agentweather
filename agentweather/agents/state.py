"""Shared LangGraph state and the agent-decision logger."""
from __future__ import annotations

import operator
from typing import Annotated, Any, TypedDict

import pandas as pd

from ..store import get_store
from ..utils import dumps, log, naive_utc, new_id, utcnow


class AgentState(TypedDict, total=False):
    run_id: str
    run_time: str
    mode: str  # auto | hourly | daily
    force_report: bool
    ledger: dict  # state restored from the Forecast Ledger (previous run)
    latest_feature_time: str
    staleness_h: float
    current: dict  # latest observed (fused) values per metric
    forecasts: list[dict]  # one row per metric and target hour
    models_used: dict
    hazards: list[dict]
    alert_signature: list[str]
    new_alerts: list[str]
    new_alert: bool
    bulletins: dict
    alert_source: str
    report: dict
    report_reason: str
    drift_events: list[dict]
    drift_scores: list[dict]
    retrain_requested: bool
    retrain_channel: str
    decisions: Annotated[list[dict], operator.add]
    errors: Annotated[list[str], operator.add]


def decide(state: AgentState, agent: str, decision: str, reason: str, **details: Any) -> dict:
    """Log one agent decision to the feature store and return it for the state."""
    row = {
        "decision_id": new_id("dec-"), "run_id": state.get("run_id", ""), "agent": agent, "decision": decision,
        "reason": reason, "details": dumps(details), "decided_at": naive_utc(utcnow()),
    }
    get_store().insert("agent_decisions", pd.DataFrame([row]))
    log.info("[%s] %s - %s", agent, decision, reason)
    return row
