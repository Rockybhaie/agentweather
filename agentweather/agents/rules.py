"""Fixed hazard rules for all six forecast metrics.

Thresholds follow public guidance:
* AQI – US EPA categories (101 USG, 151 Unhealthy, 201 Very Unhealthy, 301 Hazardous)
* Heat – NWS heat-index bands (32 °C extreme caution, 41 °C danger, 54 °C extreme
  danger) plus an absolute 40 °C temperature warning; cold <= 5 °C / <= 0 °C
* Precipitation – WMO/AMS intensity (2.5 mm/h moderate, 7.6 mm/h heavy),
  24 h accumulation (25 mm urban-flood risk, 50 mm danger), rain probability >= 70 %
* Humidity – oppressive humidity (>= 90 % for 6 h with >= 28 °C), very dry air (<= 20 %)
* UV – WHO UV index bands (6 high, 8 very high, 11 extreme)
* Wind – Beaufort scale (6 strong breeze 10.8 m/s, 7 near gale 13.9, 8 gale 17.2,
  10 storm 24.5) and, for direction, a city-specific "land wind" rule: in
  Karachi a sustained northerly/north-easterly wind cuts off the sea breeze,
  which is the classic heatwave set-up.
Each rule returns at most one hazard (its highest matching level).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .. import config
from ..features import heat_index_c
from ..utils import compass, in_sector

LEVELS = {"advisory": 1, "warning": 2, "danger": 3, "emergency": 4}
AUDIENCES = ["general_public", "sensitive_groups", "outdoor_workers"]
ALL = AUDIENCES


@dataclass
class Hazard:
    rule_id: str
    metric: str
    level: str
    title: str
    peak_value: float
    peak_time: pd.Timestamp
    start_time: pd.Timestamp
    end_time: pd.Timestamp
    hours: int
    threshold: float
    unit: str
    audiences: list[str] = field(default_factory=list)

    @property
    def level_rank(self) -> int:
        return LEVELS[self.level]

    @property
    def signature(self) -> str:
        return f"{self.rule_id}:{self.level}"


def _span(series: pd.Series, mask: pd.Series, peak_fn="max"):
    hit = series[mask]
    peak_time = hit.idxmax() if peak_fn == "max" else hit.idxmin()
    return float(hit.loc[peak_time]), peak_time, hit.index.min(), hit.index.max(), int(mask.sum())


def _banded(series, rule_id, metric, unit, bands, title_fmt, peak_fn="max") -> Hazard | None:
    """bands: list of (threshold, level, audiences, title) ordered from most to least severe."""
    for threshold, level, audiences, title in bands:
        mask = series >= threshold if peak_fn == "max" else series <= threshold
        if mask.any():
            peak, pt, st, et, n = _span(series, mask, peak_fn)
            return Hazard(rule_id, metric, level, title_fmt.format(title=title), peak, pt, st, et, n, threshold,
                          unit, list(audiences))
    return None


def evaluate_rules(fc: pd.DataFrame) -> list[Hazard]:
    """fc: index = target time (UTC), columns = metric names (rain_probability 0-1)."""
    hazards: list[Hazard] = []
    if fc is None or fc.empty:
        return hazards
    fc = fc.sort_index()

    # ---------------------------------------------------------------- AQI
    h = _banded(fc["aqi"], "aqi", "aqi", "US AQI", [
        (301, "emergency", ALL, "Hazardous air quality"),
        (201, "danger", ALL, "Very unhealthy air quality"),
        (151, "warning", ALL, "Unhealthy air quality"),
        (101, "advisory", ["sensitive_groups", "outdoor_workers"], "Air unhealthy for sensitive groups"),
    ], "{title}")
    hazards += [h] if h else []

    # ---------------------------------------------------------------- temperature / heat
    hi = pd.Series(heat_index_c(fc["temperature"], fc["humidity"]), index=fc.index)
    h = _banded(hi, "heat_index", "temperature", "°C heat index", [
        (54, "emergency", ALL, "Extreme danger heat"),
        (41, "danger", ALL, "Dangerous heat"),
        (32, "advisory", ["sensitive_groups", "outdoor_workers"], "Heat stress – extreme caution"),
    ], "{title}")
    hazards += [h] if h else []
    h = _banded(fc["temperature"], "high_temperature", "temperature", "°C", [
        (45, "danger", ALL, "Extreme temperature"),
        (40, "warning", ALL, "Very high temperature"),
    ], "{title}")
    hazards += [h] if h else []
    h = _banded(fc["temperature"], "cold", "temperature", "°C", [
        (0, "warning", ALL, "Freezing temperatures"),
        (5, "advisory", ["sensitive_groups", "outdoor_workers"], "Cold conditions"),
    ], "{title}", peak_fn="min")
    hazards += [h] if h else []

    # ---------------------------------------------------------------- precipitation
    h = _banded(fc["precipitation"], "rain_intensity", "precipitation", "mm/h", [
        (50, "emergency", ALL, "Violent rainfall"),
        (7.6, "warning", ALL, "Heavy rain"),
        (2.5, "advisory", ["general_public", "outdoor_workers"], "Moderate rain"),
    ], "{title}")
    hazards += [h] if h else []
    total = float(fc["precipitation"].sum())
    for threshold, level, title in ((50, "danger", "Flooding risk – very high 24 h rainfall"),
                                    (25, "warning", "Urban flooding risk – high 24 h rainfall")):
        if total >= threshold:
            peak_time = fc["precipitation"].idxmax()
            wet = fc.index[fc["precipitation"] > 0]
            hazards.append(Hazard("rain_accumulation", "precipitation", level, title, total, peak_time,
                                  wet.min(), wet.max(), len(wet), threshold, "mm/24h", ALL))
            break
    h = _banded(fc["rain_probability"] * 100, "rain_probability", "rain_probability", "%", [
        (70, "advisory", ["general_public", "outdoor_workers"], "Rain likely"),
    ], "{title}")
    hazards += [h] if h else []

    # ---------------------------------------------------------------- humidity
    humid = (fc["humidity"] >= 90) & (fc["temperature"] >= 28)
    if humid.sum() >= 6:
        peak, pt, st, et, n = _span(fc["humidity"], humid)
        hazards.append(Hazard("oppressive_humidity", "humidity", "advisory", "Oppressive humidity", peak, pt, st,
                              et, n, 90, "%", ["sensitive_groups", "outdoor_workers"]))
    h = _banded(fc["humidity"], "dry_air", "humidity", "%", [
        (10, "warning", ALL, "Extremely dry air"),
        (20, "advisory", ["sensitive_groups", "general_public"], "Very dry air"),
    ], "{title}", peak_fn="min")
    hazards += [h] if h else []

    # ---------------------------------------------------------------- UV
    h = _banded(fc["uv_index"], "uv", "uv_index", "UV index", [
        (11, "danger", ALL, "Extreme UV"),
        (8, "warning", ALL, "Very high UV"),
        (6, "advisory", ["general_public", "outdoor_workers"], "High UV"),
    ], "{title}")
    hazards += [h] if h else []

    # ---------------------------------------------------------------- wind speed + direction
    h = _banded(fc["wind_speed"], "wind", "wind_speed", "m/s", [
        (24.5, "emergency", ALL, "Storm-force winds"),
        (17.2, "danger", ALL, "Gale-force winds"),
        (13.9, "warning", ALL, "Near-gale winds"),
        (10.8, "advisory", ["outdoor_workers", "general_public"], "Strong winds"),
    ], "{title}")
    hazards += [h] if h else []
    start, end = config.LAND_WIND_SECTOR
    land = pd.Series(in_sector(fc["wind_direction"], start, end), index=fc.index) & (fc["temperature"] >= 35)
    if land.sum() >= 6:
        peak, pt, st, et, n = _span(fc["temperature"], land)
        dom = compass(float(fc.loc[land, "wind_direction"].median()))
        hazards.append(Hazard("land_wind_heat", "wind_direction", "warning",
                              f"Hot {dom} land wind – sea breeze cut off", peak, pt, st, et, n, 35, "°C",
                              ["general_public", "sensitive_groups", "outdoor_workers"]))
    return hazards


# ---------------------------------------------------------------------- template text
ADVICE = {
    "aqi": {
        "general_public": "Reduce prolonged or heavy outdoor exertion; keep windows closed during the worst hours.",
        "sensitive_groups": "People with asthma, heart or lung disease, children and older adults should avoid outdoor exertion and keep medication at hand; consider an N95 mask outdoors.",
        "outdoor_workers": "Employers should schedule lighter duties, rotate staff and provide N95/FFP2 masks; take breaks indoors.",
    },
    "heat_index": {
        "general_public": "Drink water regularly, avoid the midday sun and check on elderly neighbours.",
        "sensitive_groups": "Older adults, young children, pregnant women and people with chronic illness should stay in cool places and avoid exertion.",
        "outdoor_workers": "Follow water-rest-shade: drink water every 15–20 minutes, rest in shade each hour, move heavy work to early morning.",
    },
    "high_temperature": {
        "general_public": "Stay indoors during the hottest hours, keep hydrated and never leave children or pets in vehicles.",
        "sensitive_groups": "Stay in air-conditioned or shaded spaces; watch for dizziness, nausea or confusion (signs of heat stroke).",
        "outdoor_workers": "Stop strenuous work in peak hours, take frequent breaks in shade and watch co-workers for heat illness.",
    },
    "cold": {
        "general_public": "Dress in layers and keep homes ventilated if using gas heaters.",
        "sensitive_groups": "Keep warm; the elderly and infants are at higher risk of cold stress.",
        "outdoor_workers": "Wear insulated layers and take warm breaks.",
    },
    "rain_intensity": {
        "general_public": "Expect slippery roads and waterlogging; avoid underpasses and low-lying roads; stay clear of electric poles and loose wires.",
        "sensitive_groups": "Avoid non-essential travel during heavy bursts.",
        "outdoor_workers": "Pause work near open drains, electrical equipment and at heights during heavy rain.",
    },
    "rain_accumulation": {
        "general_public": "Prepare for urban flooding: keep drains clear, move valuables off the floor and avoid flooded roads.",
        "sensitive_groups": "Arrange help in advance in case of power cuts or flooding.",
        "outdoor_workers": "Secure sites, suspend excavation and electrical work, and plan safe routes home.",
    },
    "rain_probability": {
        "general_public": "Rain is likely – carry an umbrella and allow extra travel time.",
        "sensitive_groups": "Plan journeys to avoid getting caught in rain.",
        "outdoor_workers": "Plan for wet conditions and protect equipment.",
    },
    "oppressive_humidity": {
        "general_public": "Sweat evaporates poorly in this humidity – keep hydrated and rest often.",
        "sensitive_groups": "Humid air can worsen breathing and heat stress – stay in cool, ventilated rooms.",
        "outdoor_workers": "Humidity sharply raises heat strain – increase water and rest breaks.",
    },
    "dry_air": {
        "general_public": "Very dry air can irritate eyes and airways – drink water and moisturise.",
        "sensitive_groups": "Dry air can trigger asthma and nosebleeds – keep inhalers handy.",
        "outdoor_workers": "Stay hydrated; dust and dry air increase respiratory irritation.",
    },
    "uv": {
        "general_public": "Seek shade between 11:00 and 15:00, wear a hat, sunglasses and SPF 30+ sunscreen.",
        "sensitive_groups": "Children and fair-skinned people burn quickly – limit midday exposure.",
        "outdoor_workers": "Cover up with long sleeves and a brimmed hat; reapply sunscreen every two hours.",
    },
    "wind": {
        "general_public": "Secure loose objects, avoid parking under trees and billboards, and take care on the coast.",
        "sensitive_groups": "Wind-blown dust can trigger breathing problems – keep windows closed.",
        "outdoor_workers": "Suspend crane and scaffolding work above safe wind limits; fishermen should not venture out.",
    },
    "land_wind_heat": {
        "general_public": "With the sea breeze cut off, evenings will stay hot – hydrate and stay in shade.",
        "sensitive_groups": "Heatwave conditions: stay in cool places and check on vulnerable relatives.",
        "outdoor_workers": "Heatwave set-up: move heavy work to early morning and enforce rest breaks.",
    },
}


def _fmt_time(ts) -> str:
    return pd.Timestamp(ts).tz_convert(config.CITY_TZ).strftime("%a %H:%M")


def template_message(h: Hazard, audience: str) -> str:
    value = f"{h.peak_value:.0f}" if abs(h.peak_value) >= 10 else f"{h.peak_value:.1f}"
    window = f"{_fmt_time(h.start_time)}–{_fmt_time(h.end_time)}" if h.hours > 1 else _fmt_time(h.peak_time)
    advice = ADVICE.get(h.rule_id, {}).get(audience, "Stay informed and follow official guidance.")
    return (f"{h.level.upper()}: {h.title} expected {window} (local time), peaking at {value} {h.unit} "
            f"around {_fmt_time(h.peak_time)}. {advice}")


def template_bulletins(hazards: list[Hazard]) -> dict[str, str]:
    out = {}
    for aud in AUDIENCES:
        msgs = [template_message(h, aud) for h in sorted(hazards, key=lambda x: -x.level_rank) if aud in h.audiences]
        out[aud] = " ".join(msgs) if msgs else "No hazards expected for this group in the next 24 hours."
    return out


def hazards_to_text(hazards: list[Hazard]) -> str:
    if not hazards:
        return "No hazards."
    lines = []
    for h in sorted(hazards, key=lambda x: -x.level_rank):
        lines.append(f"- {h.level.upper()} | {h.title} | metric={h.metric} | peak {h.peak_value:.1f} {h.unit} at "
                     f"{_fmt_time(h.peak_time)} | window {_fmt_time(h.start_time)}-{_fmt_time(h.end_time)} | "
                     f"audiences: {', '.join(h.audiences)}")
    return "\n".join(lines)


__all__ = ["Hazard", "evaluate_rules", "template_message", "template_bulletins", "hazards_to_text", "LEVELS",
           "AUDIENCES", "np"]
