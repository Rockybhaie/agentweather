"""Alert Agent.

1. Applies the fixed hazard rules (rules.py) to the 24-hour forecast of all six
   metrics – detection is deterministic, never delegated to the LLM.
2. Writes one alert per hazard and audience (general public, sensitive groups,
   outdoor workers) with rule-based template text.
3. Asks the LLM to turn the hazards into one clear bulletin per audience. The
   output must be valid JSON, cover all three audiences and carry the correct
   severity word; otherwise the next provider is tried and finally the
   template bulletins are used.
4. Compares the hazard signature with the previous run (from the Forecast
   Ledger) to decide whether this is a *new* alert, which triggers the
   Weather Report Agent.
"""
from __future__ import annotations

import json
import re

import pandas as pd

from .. import config
from ..store import get_store
from ..utils import naive_utc, new_id, utcnow
from .forecast_agent import forecast_frame
from .llm import LLMClient
from .rules import AUDIENCES, evaluate_rules, hazards_to_text, template_bulletins, template_message
from .state import AgentState, decide

SYSTEM = ("You are the public-safety alert writer for the {city} weather service. You turn machine-detected "
          "hazards into short, clear alerts. Never invent hazards, numbers or times that are not in the input. "
          "Respond with a JSON object only.")
USER = """Hazards detected by fixed rules for the next 24 hours in {city} (times are local):
{hazards}

Write one alert bulletin for each audience: general_public, sensitive_groups, outdoor_workers.
Rules:
- 2-4 sentences each, plain language, practical protective actions.
- Start each affected bulletin with the highest severity level for that audience in capitals (ADVISORY, WARNING, DANGER or EMERGENCY).
- Quote the peak values and local times given above; do not add new hazards.
- If an audience is not affected by any hazard write exactly: "No hazards expected for this group in the next 24 hours."
Return JSON: {{"general_public": "...", "sensitive_groups": "...", "outdoor_workers": "..."}}"""


def _extract_json(text: str):
    match = re.search(r"\{.*\}", text, flags=re.S)
    if not match:
        raise ValueError("no JSON object in response")
    return json.loads(match.group(0))


def make_validator(hazards):
    top_level = {}
    for aud in AUDIENCES:
        levels = [h.level_rank for h in hazards if aud in h.audiences]
        top_level[aud] = max(levels) if levels else 0
    names = {1: "ADVISORY", 2: "WARNING", 3: "DANGER", 4: "EMERGENCY"}

    def validate(text: str):
        try:
            data = _extract_json(text)
        except Exception as exc:
            return False, f"invalid JSON: {exc}"
        for aud in AUDIENCES:
            msg = data.get(aud)
            if not isinstance(msg, str) or not (20 <= len(msg) <= 900):
                return False, f"missing or bad length for '{aud}'"
            if top_level[aud] and names[top_level[aud]] not in msg.upper():
                return False, f"'{aud}' bulletin lacks severity word {names[top_level[aud]]}"
        return True, ""

    return validate


def alert_agent(state: AgentState) -> dict:
    store = get_store()
    decisions = []
    fc = forecast_frame(state.get("forecasts", []))
    if fc.empty:
        decisions.append(decide(state, "alert", "skip", "No forecasts available"))
        return {"hazards": [], "alert_signature": [], "new_alert": False, "new_alerts": [], "decisions": decisions}

    hazards = evaluate_rules(fc)
    signature = sorted(h.signature for h in hazards)
    previous = state.get("ledger", {}).get("last_alert_signature", []) or []
    new = sorted(set(signature) - set(previous))
    cleared = sorted(set(previous) - set(signature))
    decisions.append(decide(state, "alert", "rules_evaluated",
                            f"{len(hazards)} hazard(s) across {len({h.metric for h in hazards})} metric(s); new={new}; cleared={cleared}",
                            signature=signature, new=new, cleared=cleared))

    bulletins, source = template_bulletins(hazards), "template"
    if hazards:
        llm = LLMClient(state["run_id"], store)
        city = config.CITY_NAME
        text, info = llm.complete("alert", SYSTEM.format(city=city),
                                  USER.format(city=city, hazards=hazards_to_text(hazards)),
                                  validator=make_validator(hazards), max_tokens=700, temperature=0.3)
        if text:
            data = _extract_json(text)
            bulletins = {aud: data[aud].strip() for aud in AUDIENCES}
            source = info["source"]
        decisions.append(decide(state, "alert", "bulletin_" + ("llm" if text else "template_fallback"),
                                f"Bulletins written by {source}", reason_detail=info.get("reason", "")))
    else:
        decisions.append(decide(state, "alert", "no_hazards", "All metrics within safe limits – no LLM call needed"))

    issued = naive_utc(utcnow())
    rows = []
    for h in hazards:
        for aud in h.audiences:
            rows.append({
                "alert_id": new_id("alert-"), "run_id": state["run_id"], "issued_at": issued, "city": config.CITY_KEY,
                "rule_id": h.rule_id, "metric": h.metric, "level": h.level, "level_rank": h.level_rank,
                "title": h.title, "audience": aud, "message": template_message(h, aud),
                "bulletin": bulletins.get(aud, ""), "text_source": source, "peak_value": float(h.peak_value),
                "unit": h.unit, "threshold": float(h.threshold), "peak_time": naive_utc(h.peak_time),
                "start_time": naive_utc(h.start_time), "end_time": naive_utc(h.end_time), "hours": int(h.hours),
                "is_new": h.signature in new,
            })
    if rows:
        store.insert("alerts", pd.DataFrame(rows))
    hazard_dicts = [{**{k: v for k, v in h.__dict__.items()}, "level_rank": h.level_rank, "signature": h.signature,
                     "peak_time": str(h.peak_time), "start_time": str(h.start_time), "end_time": str(h.end_time)}
                    for h in hazards]
    return {"hazards": hazard_dicts, "alert_signature": signature, "new_alerts": new, "new_alert": bool(new),
            "bulletins": bulletins, "alert_source": source, "decisions": decisions}
