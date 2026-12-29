"""Weather Report Agent.

Writes one news-style weather report from the forecasts and alerts. It runs
once a day (first run at/after REPORT_HOUR_LOCAL, or when the last report is
older than REPORT_MAX_AGE_H) and immediately after a new alert. The LLM text
must have a headline, a sensible length, name the city and quote the real
forecast extremes; otherwise the next provider is tried and finally a
deterministic template report is published.
"""
from __future__ import annotations

import re

import numpy as np
import pandas as pd

from .. import config
from ..aqi import aqi_category
from ..store import get_store
from ..utils import compass, naive_utc, new_id, utcnow
from .forecast_agent import forecast_frame
from .llm import LLMClient
from .state import AgentState, decide

SYSTEM = ("You are a newspaper weather correspondent in {city}. Write accurate, engaging, news-style weather "
          "reports for the general public. Use only the numbers provided – never invent data.")
USER = """Write today's weather report for {city} from this 24-hour forecast (local times).

FORECAST SUMMARY
{summary}

ACTIVE ALERTS
{alerts}

Format:
HEADLINE: <one punchy headline, max 14 words>
<dateline in capitals, e.g. "{dateline} —"> then 3 short paragraphs (170-280 words in total):
1) the big picture and what people will feel (temperature, humidity, wind),
2) air quality, UV and rain chances with the key numbers and times,
3) the alerts and practical advice (or reassurance if there are none).
Quote the forecast high of {tmax:.0f}°C and the peak AQI of {aqi_max:.0f}."""


def summarize(fc: pd.DataFrame, current: dict | None = None) -> dict:
    local = fc.index.tz_convert(config.CITY_TZ)

    def at(series, fn):
        i = int(np.argmax(series.values) if fn == "max" else np.argmin(series.values))
        return float(series.iloc[i]), local[i].strftime("%a %H:%M")

    s = {}
    s["tmax"], s["tmax_time"] = at(fc["temperature"], "max")
    s["tmin"], s["tmin_time"] = at(fc["temperature"], "min")
    s["aqi_max"], s["aqi_max_time"] = at(fc["aqi"], "max")
    s["aqi_mean"] = float(fc["aqi"].mean())
    s["hum_max"], _ = at(fc["humidity"], "max")
    s["hum_min"], _ = at(fc["humidity"], "min")
    s["uv_max"], s["uv_max_time"] = at(fc["uv_index"], "max")
    s["wind_max"], s["wind_max_time"] = at(fc["wind_speed"], "max")
    s["wind_mean"] = float(fc["wind_speed"].mean())
    rad = np.deg2rad(fc["wind_direction"].to_numpy())
    s["wind_dir"] = compass(float((np.rad2deg(np.arctan2(np.sin(rad).mean(), np.cos(rad).mean())) + 360) % 360))
    s["rain_total"] = float(fc["precipitation"].sum())
    s["rain_prob_max"], s["rain_prob_time"] = at(fc["rain_probability"], "max")
    s["start"], s["end"] = local[0].strftime("%a %d %b %H:%M"), local[-1].strftime("%a %d %b %H:%M")
    if current:
        s["now_temp"] = current.get("temperature")
        s["now_aqi"] = current.get("aqi")
    return s


def summary_text(s: dict) -> str:
    return "\n".join([
        f"Period: {s['start']} to {s['end']}",
        f"Temperature: high {s['tmax']:.1f}°C ({s['tmax_time']}), low {s['tmin']:.1f}°C ({s['tmin_time']})",
        f"Humidity: {s['hum_min']:.0f}% to {s['hum_max']:.0f}%",
        f"Air quality: peak AQI {s['aqi_max']:.0f} ({aqi_category(s['aqi_max'])}) at {s['aqi_max_time']}, average {s['aqi_mean']:.0f}",
        f"UV index: peak {s['uv_max']:.1f} at {s['uv_max_time']}",
        f"Wind: mostly {s['wind_dir']}, average {s['wind_mean'] * 3.6:.0f} km/h, strongest {s['wind_max'] * 3.6:.0f} km/h at {s['wind_max_time']}",
        f"Rain: {s['rain_total']:.1f} mm expected in total, highest chance {s['rain_prob_max'] * 100:.0f}% at {s['rain_prob_time']}",
    ])


def template_report(s: dict, hazards: list[dict]) -> tuple[str, str]:
    city = config.CITY_NAME
    top = sorted(hazards, key=lambda h: -h["level_rank"])[0] if hazards else None
    if top:
        headline = f"{top['level'].capitalize()} in {city}: {top['title']} expected"
    elif s["rain_prob_max"] >= 0.5:
        headline = f"Showers likely across {city} as temperatures reach {s['tmax']:.0f}°C"
    else:
        feel = "hot" if s["tmax"] >= 35 else "warm" if s["tmax"] >= 27 else "mild" if s["tmax"] >= 18 else "cool"
        headline = f"A {feel}, {'hazy' if s['aqi_max'] > 100 else 'mostly clear'} day ahead for {city} with a high of {s['tmax']:.0f}°C"
    dateline = f"{city.upper()}, {pd.Timestamp.now(tz=config.CITY_TZ).strftime('%B %d').replace(' 0', ' ')} —"
    p1 = (f"{dateline} Residents can expect temperatures between {s['tmin']:.0f}°C and {s['tmax']:.0f}°C over the next "
          f"24 hours, with the warmest weather around {s['tmax_time']}. Humidity will range from {s['hum_min']:.0f}% "
          f"to {s['hum_max']:.0f}%, and {s['wind_dir']} winds will average {s['wind_mean'] * 3.6:.0f} km/h, "
          f"gusting to about {s['wind_max'] * 3.6:.0f} km/h around {s['wind_max_time']}.")
    p2 = (f"Air quality is forecast to peak at an AQI of {s['aqi_max']:.0f} ({aqi_category(s['aqi_max'])}) around "
          f"{s['aqi_max_time']}. The UV index will climb to {s['uv_max']:.0f} near {s['uv_max_time']}. "
          + (f"Rain is possible, with about {s['rain_total']:.1f} mm expected and the highest chance "
             f"({s['rain_prob_max'] * 100:.0f}%) around {s['rain_prob_time']}."
             if s["rain_prob_max"] >= 0.2 or s["rain_total"] >= 0.5 else "Dry conditions are expected throughout."))
    if hazards:
        items = "; ".join(f"{h['level']} – {h['title'].lower()}" for h in sorted(hazards, key=lambda h: -h['level_rank']))
        p3 = (f"The weather service has issued the following alerts: {items}. Sensitive groups and outdoor workers "
              "should follow the protective advice in the alert panel, stay hydrated and limit exertion during peak hours.")
    else:
        p3 = "No weather or air-quality alerts are in force. It is a good day to be outdoors, though sunscreen is advised at midday."
    return headline, "\n\n".join([p1, p2, p3])


_TYPO = str.maketrans({"\u202f": " ", "\u00a0": " ", "\u2009": " ", "\u2011": "-", "\u2010": "-"})


def clean_llm_text(text: str) -> str:
    """Normalise LLM output: plain spaces/hyphens, and a bare 'HEADLINE:' line even
    when the model wraps it in markdown (e.g. '**HEADLINE: ...**' or '## Headline: ...')."""
    text = (text or "").translate(_TYPO)
    lines = []
    for line in text.splitlines():
        m = re.match(r"^[\s#>*_]*HEADLINE\s*:\s*(.*)$", line, flags=re.I)
        if m:
            line = "HEADLINE: " + m.group(1).strip().strip("*_").strip()
        lines.append(line)
    return "\n".join(lines).strip()


def make_validator(s: dict):
    def validate(text: str):
        text = clean_llm_text(text)
        if not re.search(r"^\s*HEADLINE:\s*\S", text, flags=re.I | re.M):
            return False, "missing HEADLINE line"
        words = len(text.split())
        if not 120 <= words <= 450:
            return False, f"length {words} words outside 120-450"
        if config.CITY_NAME.lower() not in text.lower():
            return False, "city not mentioned"
        if f"{s['tmax']:.0f}" not in text and f"{s['aqi_max']:.0f}" not in text:
            return False, "forecast high / peak AQI not quoted (possible hallucination)"
        if re.search(r"as an ai|language model", text, flags=re.I):
            return False, "meta commentary"
        return True, ""

    return validate


def report_due(state: AgentState) -> tuple[bool, str]:
    if state.get("force_report") or state.get("mode") == "daily":
        return True, "daily_run"
    if state.get("new_alert"):
        return True, "new_alert"
    last = state.get("ledger", {}).get("last_report_time")
    now = utcnow()
    if not last:
        return True, "first_report"
    last = pd.Timestamp(last)
    last = last.tz_localize("UTC") if last.tzinfo is None else last
    if (now - last).total_seconds() / 3600 >= config.REPORT_MAX_AGE_H:
        return True, "report_overdue"
    now_local, last_local = now.tz_convert(config.CITY_TZ), last.tz_convert(config.CITY_TZ)
    if now_local.date() > last_local.date() and now_local.hour >= config.REPORT_HOUR_LOCAL:
        return True, "daily_schedule"
    return False, "not_due"


def report_agent(state: AgentState) -> dict:
    store = get_store()
    decisions = []
    fc = forecast_frame(state.get("forecasts", []))
    if fc.empty:
        decisions.append(decide(state, "report", "skip", "No forecasts available"))
        return {"report": {}, "decisions": decisions}
    reason = state.get("report_reason") or report_due(state)[1]
    s = summarize(fc, state.get("current"))
    hazards = state.get("hazards", [])
    alerts_text = "\n".join(f"- {h['level'].upper()}: {h['title']} (peak {h['peak_value']:.1f} {h['unit']})"
                            for h in sorted(hazards, key=lambda h: -h["level_rank"])) or "None"
    dateline = f"{config.CITY_NAME.upper()}, {pd.Timestamp.now(tz=config.CITY_TZ).strftime('%B %d').replace(' 0', ' ')}"
    llm = LLMClient(state["run_id"], store)
    text, info = llm.complete(
        "report", SYSTEM.format(city=config.CITY_NAME),
        USER.format(city=config.CITY_NAME, summary=summary_text(s), alerts=alerts_text, dateline=dateline,
                    tmax=s["tmax"], aqi_max=s["aqi_max"]),
        validator=make_validator(s), max_tokens=900, temperature=0.6)
    if text:
        text = clean_llm_text(text)
        m = re.search(r"^\s*HEADLINE:\s*(.+)$", text, flags=re.I | re.M)
        headline = m.group(1).strip().strip("*").strip()
        body = (text[:m.start()] + text[m.end():]).strip().strip("*").strip()
        source = info["source"]
    else:
        headline, body = template_report(s, hazards)
        source = "template"
    row = {"report_id": new_id("report-"), "run_id": state["run_id"], "issued_at": naive_utc(utcnow()),
           "city": config.CITY_KEY, "headline": headline, "body": body, "trigger": reason, "text_source": source,
           "n_alerts": int(len(hazards)), "summary": summary_text(s)}
    store.insert("weather_reports", pd.DataFrame([row]))
    decisions.append(decide(state, "report", "report_published", f"Trigger={reason}; written by {source}",
                            headline=headline))
    return {"report": {k: str(v) for k, v in row.items()}, "report_reason": reason, "decisions": decisions}
