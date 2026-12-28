"""AgentWeather dashboard (Streamlit).

Run locally:   streamlit run dashboard/app.py
Deploy:        Streamlit Community Cloud -> main file `dashboard/app.py`,
               secret HF_TOKEN (a read token is enough; see README).
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

st.set_page_config(page_title="AgentWeather", page_icon="🌦️", layout="wide")

# Streamlit secrets -> environment (must happen before importing the config)
try:
    for key, value in st.secrets.items():
        if isinstance(value, (str, int, float)):
            os.environ.setdefault(key, str(value))
except Exception:
    pass

from agentweather import config  # noqa: E402
from agentweather.aqi import aqi_category  # noqa: E402
from agentweather.utils import compass  # noqa: E402

# ------------------------------------------------------------------ palette (validated reference instance)
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
OBS, FC = SERIES[0], SERIES[1]
STATUS = {"advisory": "#fbb315", "warning": "#f18a59", "danger": "#dc3c3d", "emergency": "#8b1a1b"}
ICON = {"advisory": "🟡", "warning": "🟠", "danger": "🔴", "emergency": "🟣"}
MODEL_COLORS = {"naive": "#9c9c9c", "sarimax": SERIES[0], "ridge": SERIES[1], "random_forest": SERIES[2], "lstm": SERIES[6]}
GRID = "rgba(0,0,0,0.08)"
METRIC_ORDER = ["aqi", "temperature", "precipitation", "rain_probability", "humidity", "uv_index", "wind_speed", "wind_direction"]


def style(fig: go.Figure, height: int = 300, title: str | None = None) -> go.Figure:
    fig.update_layout(height=height, margin=dict(l=10, r=10, t=40 if title else 10, b=10), title=title,
                      plot_bgcolor="white", paper_bgcolor="white", hovermode="x unified",
                      legend=dict(orientation="h", y=1.12, x=0, title=None), font=dict(size=12, color="#191919"))
    fig.update_xaxes(showgrid=False, linecolor="#d0d0d0")
    fig.update_yaxes(gridcolor=GRID, zeroline=False, linecolor="#d0d0d0")
    return fig


# ------------------------------------------------------------------ data access
@st.cache_resource(show_spinner="Connecting to the feature store…")
def _store():
    from agentweather.store import get_store

    return get_store()


@st.cache_data(ttl=600, show_spinner=False)
def load(name: str, days: float | None = None) -> pd.DataFrame:
    try:
        since = pd.Timestamp.now(tz="UTC") - pd.Timedelta(days=days) if days else None
        return _store().read(name, since=since)
    except Exception as exc:  # pragma: no cover
        st.session_state.setdefault("load_errors", {})[name] = str(exc)
        return pd.DataFrame()


def load_recent(name: str, days: float, fallback_days: float = 60) -> pd.DataFrame:
    """The last `days` of a group; if the pipeline paused, the last `days` it has.

    The sidebar's staleness warning tells the reader how old the data is, so an
    outage shows old data with a warning instead of an empty dashboard.
    """
    df = load(name, days)
    if not df.empty:
        return df
    df = load(name, fallback_days)
    if df.empty:
        return df
    time_col = config.FEATURE_GROUPS[name]["event_time"]
    if time_col in df and pd.api.types.is_datetime64_any_dtype(df[time_col]):
        df = df[df[time_col] >= df[time_col].max() - pd.Timedelta(days=days)]
    return df.reset_index(drop=True)


def latest_by(df: pd.DataFrame, key: str, time_col: str) -> pd.DataFrame:
    if df.empty:
        return df
    last = df.sort_values(time_col)[key].iloc[-1]
    return df[df[key] == last]


def local(ts) -> pd.Series:
    return pd.to_datetime(ts, utc=True).dt.tz_convert(config.CITY_TZ) if isinstance(ts, pd.Series) \
        else pd.Timestamp(ts, tz="UTC").tz_convert(config.CITY_TZ)


def to_local_ms(ms: pd.Series) -> pd.Series:
    return pd.to_datetime(ms, unit="ms", utc=True).dt.tz_convert(config.CITY_TZ)


def observed_metric(feats: pd.DataFrame, metric: str) -> pd.Series:
    if feats.empty:
        return pd.Series(dtype=float)
    f = feats.sort_values("ts")
    if metric == "wind_direction":
        vals = f["wind_direction"]
    elif metric == "rain_probability":
        vals = f["rain_flag"] * 100
    else:
        vals = f[config.METRICS[metric]["base"][0]]
    return pd.Series(vals.to_numpy(), index=to_local_ms(f["ts"]))


# ------------------------------------------------------------------ load everything once
feats_recent = load_recent("weather_features", 3)
ledger = load_recent("forecast_ledger", 3)
runs = load_recent("ledger_runs", 14)
fc_run = latest_by(ledger, "run_id", "run_time") if not ledger.empty else ledger
reports = load("weather_reports", 30)
alerts = load("alerts", 14)

# ------------------------------------------------------------------ sidebar
with st.sidebar:
    st.title("🌦️ AgentWeather")
    st.caption(f"24-hour weather & air-quality forecasts for **{config.CITY_NAME}** "
               f"({config.CITY_LAT:.2f}, {config.CITY_LON:.2f})")
    st.write(f"**Feature store:** `{config.STORE_BACKEND}`")
    if not feats_recent.empty:
        last_obs = to_local_ms(feats_recent["ts"]).max()
        age_h = (pd.Timestamp.now(tz=config.CITY_TZ) - last_obs).total_seconds() / 3600
        st.write(f"**Latest observation:** {last_obs:%d %b %H:%M} ({age_h:.1f} h ago)")
        if age_h > 3:
            st.warning("⚠️ Data is more than 3 hours old – the hourly pipeline may be delayed.")
    if not runs.empty:
        lr = runs.sort_values("run_time").iloc[-1]
        st.write(f"**Last agent run:** {local(lr['run_time']):%d %b %H:%M}")
    if st.button("🔄 Refresh data"):
        st.cache_data.clear()
        st.rerun()
    st.divider()
    st.caption("Pipeline: OpenWeather + AQICN + Open-Meteo → Feature Store (Hugging Face Hub) → SARIMAX / Ridge / "
               "Random Forest / LSTM → Model Registry → LangGraph agents (Forecast, Alert, Report, Drift).")
    if st.session_state.get("load_errors"):
        with st.expander("Load errors"):
            st.json(st.session_state["load_errors"])

if feats_recent.empty and ledger.empty:
    st.title("AgentWeather")
    st.info("No data yet. Run the backfill (`python main.py backfill`), training (`python main.py train`) and "
            "agents (`python main.py agents`) – or trigger the GitHub Actions workflows.")
    st.stop()

tabs = st.tabs(["🌤️ Forecast", "🤖 Agent Activity", "📊 EDA", "🧠 Models & Explainability", "🛰️ Drift & Monitoring"])


# =================================================================== TAB 1: forecast
def fc_series(metric: str) -> pd.DataFrame:
    if fc_run.empty:
        return pd.DataFrame()
    d = fc_run[fc_run["metric"] == metric].sort_values("target_ts").copy()
    d["t"] = to_local_ms(d["target_ts"])
    if metric == "rain_probability":
        d["forecast"] = d["forecast"] * 100
    return d


def metric_chart(metric: str, title: str, unit: str) -> go.Figure:
    obs = observed_metric(feats_recent, metric)
    obs = obs[obs.index >= obs.index.max() - pd.Timedelta(hours=48)] if not obs.empty else obs
    d = fc_series(metric)
    fig = go.Figure()
    if metric not in ("wind_direction", "rain_probability") and not d.empty and d["lower"].notna().any():
        fig.add_trace(go.Scatter(x=pd.concat([d["t"], d["t"][::-1]]), y=pd.concat([d["upper"], d["lower"][::-1]]),
                                 fill="toself", fillcolor="rgba(244,114,48,0.15)", line=dict(width=0),
                                 name="80% interval", hoverinfo="skip"))
    mode = "markers" if metric == "wind_direction" else "lines"
    if not obs.empty:
        fig.add_trace(go.Scatter(x=obs.index, y=obs.values, mode=mode, name="Observed",
                                 line=dict(color=OBS, width=2), marker=dict(size=8, color=OBS),
                                 hovertemplate=f"%{{y:.1f}} {unit}<extra>Observed</extra>"))
    if not d.empty:
        fig.add_trace(go.Scatter(x=d["t"], y=d["forecast"], mode=mode, name="Forecast",
                                 line=dict(color=FC, width=2, dash="dot"), marker=dict(size=8, color=FC),
                                 hovertemplate=f"%{{y:.1f}} {unit}<extra>Forecast</extra>"))
    style(fig, 280, title)
    fig.update_yaxes(title=unit)
    if metric == "wind_direction":
        fig.update_yaxes(range=[0, 360], tickvals=[0, 90, 180, 270, 360], ticktext=["N", "E", "S", "W", "N"])
    return fig


with tabs[0]:
    now_local = pd.Timestamp.now(tz=config.CITY_TZ)
    st.header(f"{config.CITY_NAME} – next 24 hours")
    st.caption(f"Generated {now_local:%A %d %B %Y, %H:%M} local time · forecasts from the latest Forecast Agent run")

    # ---- news-style report
    if not reports.empty:
        rep = reports.sort_values("issued_at").iloc[-1]
        with st.container(border=True):
            st.subheader(f"📰 {rep['headline']}")
            st.caption(f"Issued {local(rep['issued_at']):%d %b %H:%M} · trigger: {rep['trigger']} · written by "
                       f"{rep['text_source']}")
            st.write(rep["body"])
    else:
        st.info("No weather report has been written yet.")

    # ---- KPI tiles: the six metrics
    def peak(metric, fn="max"):
        d = fc_series(metric)
        if d.empty:
            return np.nan, None
        i = d["forecast"].idxmax() if fn == "max" else d["forecast"].idxmin()
        return float(d.loc[i, "forecast"]), d.loc[i, "t"]

    cur = feats_recent.sort_values("ts").iloc[-1] if not feats_recent.empty else None
    cols = st.columns(6)
    aqi_pk, aqi_t = peak("aqi")
    t_hi, t_hi_t = peak("temperature")
    t_lo, _ = peak("temperature", "min")
    rain_total = fc_series("precipitation")["forecast"].sum() if not fc_run.empty else np.nan
    rain_p, rain_t = peak("rain_probability")
    hum_hi, _ = peak("humidity")
    hum_lo, _ = peak("humidity", "min")
    uv_pk, uv_t = peak("uv_index")
    ws_pk, ws_t = peak("wind_speed")
    wd = fc_series("wind_direction")
    wd_dom = compass(float((np.rad2deg(np.arctan2(np.sin(np.deg2rad(wd["forecast"])).mean(),
                                                  np.cos(np.deg2rad(wd["forecast"])).mean())) + 360) % 360)) if not wd.empty else "n/a"
    with cols[0]:
        st.metric("AQI (peak)", f"{aqi_pk:.0f}", help="US EPA AQI")
        st.caption(f"{aqi_category(aqi_pk)} · now {cur['aqi']:.0f}" if cur is not None else "")
    with cols[1]:
        st.metric("Temperature", f"{t_lo:.0f}–{t_hi:.0f} °C")
        st.caption(f"high at {t_hi_t:%H:%M} · now {cur['temperature']:.1f} °C" if cur is not None and t_hi_t is not None else "")
    with cols[2]:
        st.metric("Precipitation", f"{rain_total:.1f} mm")
        st.caption(f"max chance {rain_p:.0f}% at {rain_t:%H:%M}" if rain_t is not None else "")
    with cols[3]:
        st.metric("Humidity", f"{hum_lo:.0f}–{hum_hi:.0f} %")
        st.caption(f"now {cur['humidity']:.0f} %" if cur is not None else "")
    with cols[4]:
        st.metric("UV Index (peak)", f"{uv_pk:.1f}")
        st.caption(f"at {uv_t:%H:%M}" if uv_t is not None else "")
    with cols[5]:
        st.metric("Wind (peak)", f"{ws_pk * 3.6:.0f} km/h")
        st.caption(f"mostly from {wd_dom} · {ws_pk:.1f} m/s")

    active = latest_by(alerts, "run_id", "issued_at") if not alerts.empty and not runs.empty else pd.DataFrame()
    if not active.empty and active["run_id"].iloc[0] == runs.sort_values("run_time")["run_id"].iloc[-1]:
        lv = active.sort_values("level_rank").iloc[-1]
        st.warning(f"{ICON.get(lv['level'], '⚠️')} **{lv['level'].upper()}** – {active['title'].nunique()} active "
                   f"alert(s): {', '.join(active['title'].unique())}. See the *Agent Activity* tab.")

    # ---- charts for every metric
    st.subheader("24-hour forecasts (observed last 48 h → forecast next 24 h)")
    grid = [("aqi", "Air Quality Index", "AQI"), ("temperature", "Temperature", "°C"),
            ("precipitation", "Precipitation", "mm/h"), ("rain_probability", "Rain probability", "%"),
            ("humidity", "Relative humidity", "%"), ("uv_index", "UV Index", "index"),
            ("wind_speed", "Wind speed", "m/s"), ("wind_direction", "Wind direction (from)", "°")]
    for i in range(0, len(grid), 2):
        c1, c2 = st.columns(2)
        for col, (m, title, unit) in zip((c1, c2), grid[i:i + 2]):
            with col:
                if m == "precipitation":
                    d = fc_series(m)
                    obs = observed_metric(feats_recent, m)
                    obs = obs[obs.index >= obs.index.max() - pd.Timedelta(hours=48)] if not obs.empty else obs
                    fig = go.Figure()
                    fig.add_trace(go.Bar(x=obs.index, y=obs.values, name="Observed", marker_color=OBS,
                                         hovertemplate="%{y:.2f} mm<extra>Observed</extra>"))
                    fig.add_trace(go.Bar(x=d["t"], y=d["forecast"], name="Forecast", marker_color=FC,
                                         hovertemplate="%{y:.2f} mm<extra>Forecast</extra>"))
                    style(fig, 280, title).update_yaxes(title="mm/h", rangemode="tozero")
                    st.plotly_chart(fig, width="stretch")
                elif m == "rain_probability":
                    d = fc_series(m)
                    fig = go.Figure(go.Bar(x=d["t"], y=d["forecast"], name="Rain probability", marker_color=FC,
                                           hovertemplate="%{y:.0f}%<extra></extra>"))
                    style(fig, 280, title + " (forecast)").update_yaxes(title="%", range=[0, 100])
                    st.plotly_chart(fig, width="stretch")
                else:
                    st.plotly_chart(metric_chart(m, title, unit), width="stretch")

    # wind rose of the forecast
    if not wd.empty:
        ws = fc_series("wind_speed")
        c1, c2 = st.columns([1, 2])
        with c1:
            fig = go.Figure(go.Barpolar(r=ws["forecast"] * 3.6, theta=wd["forecast"].to_numpy(),
                                        marker_color=FC, opacity=0.85, width=12,
                                        customdata=ws["t"].dt.strftime("%a %H:%M"),
                                        hovertemplate="%{customdata}: %{r:.0f} km/h from %{theta:.0f}°<extra></extra>"))
            fig.update_layout(height=300, margin=dict(l=20, r=20, t=40, b=20), title="Wind rose – next 24 h (km/h)",
                              polar=dict(angularaxis=dict(direction="clockwise", rotation=90)), showlegend=False)
            st.plotly_chart(fig, width="stretch")
        with c2:
            table = pd.DataFrame({"Local time": fc_series("aqi")["t"].dt.strftime("%a %H:%M").values})
            for m, lbl, scale in [("aqi", "AQI", 1), ("temperature", "Temp °C", 1), ("humidity", "Humidity %", 1),
                                  ("precipitation", "Rain mm", 1), ("rain_probability", "Rain %", 1),
                                  ("uv_index", "UV", 1), ("wind_speed", "Wind km/h", 3.6)]:
                table[lbl] = (fc_series(m)["forecast"].values * scale).round(1)
            table["Wind from"] = [compass(v) for v in wd["forecast"].values]
            st.caption("Hourly forecast table")
            st.dataframe(table, hide_index=True, width="stretch", height=300)

    if not fc_run.empty:
        models = fc_run.groupby("metric")[["model_type", "model_version"]].first()
        st.caption("Models used: " + " · ".join(f"{m}: {r.model_type} v{r.model_version}" for m, r in models.iterrows()))


# =================================================================== TAB 2: agent activity
with tabs[1]:
    st.header("Agent Activity")
    decisions = load("agent_decisions", 3)
    calls = load("agent_call_log", 14)
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Agent runs (14 d)", len(runs))
    k2.metric("Alerts issued (14 d)", alerts["title"].nunique() if not alerts.empty else 0)
    k3.metric("Reports written (30 d)", len(reports))
    if not calls.empty:
        ok = (calls["status"] == "success").mean() * 100
        k4.metric("LLM call success (14 d)", f"{ok:.0f}%", help=f"{len(calls)} calls")
    else:
        k4.metric("LLM call success (14 d)", "–")

    st.subheader("🚨 Active alerts")
    if active.empty or active["run_id"].iloc[0] != runs.sort_values("run_time")["run_id"].iloc[-1]:
        st.success("✅ No hazards forecast for the next 24 hours – all six metrics are within safe limits.")
    else:
        st.caption(f"Issued {local(active['issued_at'].max()):%d %b %H:%M} · detection by fixed rules · bulletin text by "
                   f"{active['text_source'].iloc[0]}")
        acols = st.columns(3)
        for col, aud, label in zip(acols, ["general_public", "sensitive_groups", "outdoor_workers"],
                                   ["👥 General public", "🫁 Sensitive groups", "👷 Outdoor workers"]):
            with col, st.container(border=True):
                st.markdown(f"**{label}**")
                sub = active[active["audience"] == aud].sort_values("level_rank", ascending=False)
                if sub.empty:
                    st.write("No hazards expected for this group.")
                    continue
                st.write(sub["bulletin"].iloc[0])
                for _, a in sub.iterrows():
                    st.markdown(f"{ICON.get(a['level'], '⚠️')} **{a['level'].upper()}** · {a['title']} – peak "
                                f"{a['peak_value']:.1f} {a['unit']} at {local(a['peak_time']):%a %H:%M}"
                                + (" · 🆕" if a.get("is_new") else ""))

    c1, c2 = st.columns(2)
    with c1:
        st.subheader("Agent runs")
        if not runs.empty:
            r = runs.sort_values("run_time", ascending=False).copy()
            r["run_time"] = local(r["run_time"]).dt.strftime("%d %b %H:%M")
            st.dataframe(r[["run_time", "status", "n_forecasts", "n_hazards", "new_alert", "report_written",
                            "drift_events", "retrain_requested", "llm_calls", "llm_failures"]],
                         hide_index=True, width="stretch", height=300)
    with c2:
        st.subheader("Alert history")
        if not alerts.empty:
            h = alerts.drop_duplicates(["run_id", "rule_id"]).sort_values("issued_at", ascending=False).copy()
            h["issued"] = local(h["issued_at"]).dt.strftime("%d %b %H:%M")
            h["level"] = h["level"].map(lambda x: f"{ICON.get(x, '')} {x}")
            st.dataframe(h[["issued", "level", "title", "peak_value", "unit", "is_new"]], hide_index=True,
                         width="stretch", height=300)
        else:
            st.write("No alerts in the last 14 days.")

    st.subheader("Agent decision log")
    if not decisions.empty:
        agents_sel = st.multiselect("Agents", sorted(decisions["agent"].unique()), default=sorted(decisions["agent"].unique()))
        d = decisions[decisions["agent"].isin(agents_sel)].sort_values("decided_at", ascending=False).copy()
        d["time"] = local(d["decided_at"]).dt.strftime("%d %b %H:%M:%S")
        st.dataframe(d[["time", "agent", "decision", "reason", "details"]], hide_index=True, width="stretch",
                     height=320)

    st.subheader("LLM call log")
    if not calls.empty:
        c = calls.sort_values("called_at", ascending=False).copy()
        c["time"] = local(c["called_at"]).dt.strftime("%d %b %H:%M:%S")
        s1, s2, s3 = st.columns(3)
        succ = c[c["status"] == "success"]
        s1.metric("Calls", len(c))
        s2.metric("Median latency", f"{succ['latency_ms'].median():.0f} ms" if len(succ) else "–")
        s3.metric("p95 latency", f"{succ['latency_ms'].quantile(0.95):.0f} ms" if len(succ) else "–")
        st.dataframe(c[["time", "agent", "provider", "model", "status", "latency_ms", "attempt", "error"]],
                     hide_index=True, width="stretch", height=250)
        with st.expander("Inspect a call (prompt & response)"):
            cid = st.selectbox("Call", c["call_id"].tolist())
            row = c[c["call_id"] == cid].iloc[0]
            st.text_area("Prompt", row["prompt"], height=200)
            st.text_area("Response", row["response"] or row["error"], height=200)

    with st.expander("📰 Report archive"):
        for _, rep in reports.sort_values("issued_at", ascending=False).head(10).iterrows():
            st.markdown(f"**{rep['headline']}** – {local(rep['issued_at']):%d %b %H:%M} ({rep['trigger']}, {rep['text_source']})")
            st.write(rep["body"])
            st.divider()


# =================================================================== TAB 3: EDA
with tabs[2]:
    st.header("Exploratory data analysis")
    hist = load("weather_features")
    if hist.empty:
        st.info("No feature history yet.")
    else:
        hist = hist.sort_values("ts").drop_duplicates("ts")
        hist["time"] = to_local_ms(hist["ts"])
        span = f"{hist['time'].min():%d %b %Y} – {hist['time'].max():%d %b %Y}"
        st.caption(f"{len(hist):,} hourly records · {span} · fused from up to {int(hist['n_sources'].max())} sources")
        cols_map = {"aqi": "aqi", "temperature": "temperature", "precipitation": "precipitation",
                    "humidity": "humidity", "uv_index": "uv_index", "wind_speed": "wind_speed",
                    "wind_direction": "wind_direction", "pm2_5": "pm2_5", "pressure": "pressure"}
        stats = hist[list(cols_map.values())].describe(percentiles=[0.05, 0.5, 0.95]).T
        stats["skew"] = hist[list(cols_map.values())].skew()
        stats["acf_24h"] = [hist[c].autocorr(24) for c in cols_map.values()]
        st.subheader("Summary statistics")
        st.dataframe(stats.round(2), width="stretch")

        metric = st.selectbox("Metric", list(cols_map), index=0, key="eda_metric")
        col = cols_map[metric]
        series = hist.set_index("time")[col]
        c1, c2 = st.columns(2)
        with c1:
            daily = series.resample("D").agg(["mean", "min", "max"])
            fig = go.Figure()
            fig.add_trace(go.Scatter(x=list(daily.index) + list(daily.index[::-1]),
                                     y=list(daily["max"]) + list(daily["min"][::-1]), fill="toself",
                                     fillcolor="rgba(37,125,224,0.15)", line=dict(width=0), name="daily range",
                                     hoverinfo="skip"))
            fig.add_trace(go.Scatter(x=daily.index, y=daily["mean"], line=dict(color=OBS, width=2), name="daily mean"))
            st.plotly_chart(style(fig, 300, f"{metric}: daily mean and range"), width="stretch")
        with c2:
            fig = go.Figure(go.Histogram(x=series, nbinsx=50, marker_color=OBS, marker_line=dict(color="white", width=1)))
            st.plotly_chart(style(fig, 300, f"{metric}: distribution").update_layout(hovermode="closest"),
                            width="stretch")
        c1, c2 = st.columns(2)
        with c1:
            by_hour = series.groupby(series.index.hour).describe()
            fig = go.Figure()
            fig.add_trace(go.Scatter(x=list(by_hour.index) + list(by_hour.index[::-1]),
                                     y=list(by_hour["75%"]) + list(by_hour["25%"][::-1]), fill="toself",
                                     fillcolor="rgba(37,125,224,0.15)", line=dict(width=0), name="IQR", hoverinfo="skip"))
            fig.add_trace(go.Scatter(x=by_hour.index, y=by_hour["mean"], line=dict(color=OBS, width=2), name="mean",
                                     mode="lines+markers", marker=dict(size=8)))
            style(fig, 300, f"{metric}: diurnal cycle (local hour)").update_xaxes(title="hour", dtick=3)
            st.plotly_chart(fig, width="stretch")
        with c2:
            month = series.index.month
            fig = go.Figure(go.Box(x=month, y=series.values, marker_color=OBS, boxpoints=False, name=metric))
            style(fig, 300, f"{metric}: by month").update_xaxes(title="month", dtick=1)
            st.plotly_chart(fig.update_layout(hovermode="closest"), width="stretch")
        c1, c2 = st.columns(2)
        with c1:
            vals = series.to_numpy(dtype=float)
            vals = vals - np.nanmean(vals)
            lags = np.arange(0, 73)
            denom = np.nansum(vals * vals)
            acf = [np.nansum(vals[l:] * vals[:len(vals) - l]) / denom for l in lags]
            fig = go.Figure(go.Bar(x=lags, y=acf, marker_color=[FC if l in (24, 48, 72) else OBS for l in lags],
                                   hovertemplate="lag %{x} h: %{y:.2f}<extra></extra>"))
            style(fig, 300, f"{metric}: autocorrelation (lags 24/48/72 h highlighted)").update_xaxes(title="lag (h)")
            st.plotly_chart(fig, width="stretch")
        with c2:
            key = ["aqi", "pm2_5", "temperature", "humidity", "dew_point", "uv_index", "wind_speed", "pressure",
                   "cloud_cover", "precipitation"]
            corr = hist[key].corr().round(2)
            fig = go.Figure(go.Heatmap(z=corr.values, x=key, y=key, zmin=-1, zmax=1, text=corr.values,
                                       texttemplate="%{text}", colorscale=[[0, "#257de0"], [0.5, "#efefef"], [1, "#ec4647"]]))
            st.plotly_chart(style(fig, 360, "Correlation matrix").update_layout(hovermode="closest"),
                            width="stretch")
        st.subheader("Data quality: sources and imputation")
        q = hist.set_index("time")[["n_sources", "n_imputed"]].resample("D").mean()
        c1, c2 = st.columns(2)
        with c1:
            st.plotly_chart(style(go.Figure(go.Scatter(x=q.index, y=q["n_sources"], line=dict(color=OBS, width=2),
                                                       name="sources")), 250, "Mean sources per hour (daily)"),
                            width="stretch")
        with c2:
            st.plotly_chart(style(go.Figure(go.Bar(x=q.index, y=q["n_imputed"], marker_color=FC, name="imputed")), 250,
                                  "Mean imputed variables per hour (daily)"), width="stretch")
        raw = load("raw_observations", 30)
        if not raw.empty:
            cov = raw.groupby("source").agg(rows=("ts", "count"), first=("datetime", "min"), last=("datetime", "max"))
            st.caption("Raw observations per source (last 30 days)")
            st.dataframe(cov, width="stretch")
        eda_md = ROOT / "reports" / "eda" / "EDA.md"
        if eda_md.exists():
            with st.expander("Pre-modelling EDA report (reports/eda/EDA.md)"):
                st.markdown(eda_md.read_text(encoding="utf-8").split("![", 1)[0])


# =================================================================== TAB 4: models & explainability
with tabs[3]:
    st.header("Models & explainability")
    evals = load("model_evaluations", 60)
    decisions_tr = load("training_runs", 60)
    if evals.empty:
        st.info("No training run found yet.")
    else:
        ev = latest_by(evals, "train_run_id", "trained_at")
        st.caption(f"Latest training run `{ev['train_run_id'].iloc[0]}` · {local(ev['trained_at'].iloc[0]):%d %b %Y %H:%M} "
                   f"· validation: last {int(ev['n_val'].max())} hourly targets (time-based split)")
        metric_sel = st.radio("Error metric", ["rmse", "mae", "r2"], horizontal=True, format_func=str.upper)
        piv = ev.pivot_table(index="metric", columns="model_type", values=metric_sel).reindex(
            [m for m in METRIC_ORDER if m in ev["metric"].unique()])
        st.dataframe(piv.style.format("{:.3f}").highlight_min(axis=1, color="#cce3fd") if metric_sel != "r2"
                     else piv.style.format("{:.3f}").highlight_max(axis=1, color="#cce3fd"), width="stretch")
        skill = ev.pivot_table(index="metric", columns="model_type", values="skill_vs_naive").reindex(piv.index)
        fig = go.Figure()
        for mt in ["sarimax", "ridge", "random_forest", "lstm"]:
            if mt in skill:
                fig.add_trace(go.Bar(x=skill.index, y=skill[mt] * 100, name=mt, marker_color=MODEL_COLORS[mt],
                                     hovertemplate=f"{mt}: %{{y:.1f}}%<extra></extra>"))
        style(fig, 340, "Skill vs naive baseline (1 − RMSE/RMSE_naive; above 0 = better than 'value 24 h ago')")
        fig.add_hline(y=0, line_color="#666666", line_width=1)
        st.plotly_chart(fig.update_layout(barmode="group", bargap=0.25, bargroupgap=0.05).update_yaxes(title="%"),
                        width="stretch")

        if not decisions_tr.empty:
            st.subheader("Model registry – champion / challenger decisions")
            dt = decisions_tr.sort_values("trained_at", ascending=False).copy()
            dt["trained"] = local(dt["trained_at"]).dt.strftime("%d %b %H:%M")
            st.dataframe(dt[["trained", "metric", "reason", "challenger", "challenger_rmse", "champion_type",
                             "champion_rmse", "decision", "deployed_model", "deployed_version"]],
                         hide_index=True, width="stretch", height=260)

        vp = load("validation_predictions", 60)
        if not vp.empty:
            vp = latest_by(vp, "train_run_id", "datetime")
            m = st.selectbox("Validation: actual vs champion prediction", METRIC_ORDER, key="vp_metric")
            d = vp[vp["metric"] == m].sort_values("datetime")
            fig = go.Figure()
            fig.add_trace(go.Scatter(x=local(d["datetime"]), y=d["actual"], name="Actual", line=dict(color=OBS, width=2),
                                     mode="markers" if m == "wind_direction" else "lines"))
            fig.add_trace(go.Scatter(x=local(d["datetime"]), y=d["predicted"], name=f"Predicted ({d['model_type'].iloc[0] if len(d) else ''})",
                                     line=dict(color=FC, width=2), mode="markers" if m == "wind_direction" else "lines"))
            st.plotly_chart(style(fig, 300), width="stretch")

        st.subheader("SHAP – global feature importance")
        imp = load("shap_importance", 60)
        if not imp.empty:
            imp = latest_by(imp, "train_run_id", "created_at")
            c1, c2 = st.columns(2)
            target = c1.selectbox("Target", sorted(imp["target"].unique()), key="shap_target")
            mtype = c2.selectbox("Model", sorted(imp["model_type"].unique(), reverse=True), key="shap_model")
            g = imp[(imp["target"] == target) & (imp["model_type"] == mtype)].sort_values("mean_abs_shap").tail(15)
            fig = go.Figure(go.Bar(x=g["mean_abs_shap"], y=g["feature"], orientation="h", marker_color=OBS,
                                   hovertemplate="%{y}: %{x:.3f}<extra></extra>"))
            st.plotly_chart(style(fig, 420, f"mean |SHAP| – {target} ({mtype})").update_layout(hovermode="closest"),
                            width="stretch")
            smp = load("shap_samples", 60)
            if not smp.empty:
                smp = latest_by(smp, "train_run_id", "created_at")
                s = smp[smp["target"] == target]
                if not s.empty:
                    order = s.groupby("feature")["shap_value"].apply(lambda v: np.abs(v).mean()).sort_values().index
                    fig = go.Figure()
                    rng = np.random.default_rng(0)
                    for i, feat in enumerate(order):
                        fs = s[s["feature"] == feat]
                        fig.add_trace(go.Scatter(
                            x=fs["shap_value"], y=i + rng.uniform(-0.25, 0.25, len(fs)), mode="markers",
                            marker=dict(size=6, color=fs["feature_value_norm"], cmin=0, cmax=1,
                                        colorscale=[[0, "#257de0"], [0.5, "#efefef"], [1, "#ec4647"]],
                                        showscale=(i == len(order) - 1),
                                        colorbar=dict(title="feature value", tickvals=[0, 1], ticktext=["low", "high"])),
                            name=feat, showlegend=False,
                            customdata=fs["feature_value"],
                            hovertemplate=f"{feat}<br>SHAP %{{x:.3f}}<br>value %{{customdata:.2f}}<extra></extra>"))
                    fig.update_yaxes(tickvals=list(range(len(order))), ticktext=list(order))
                    fig.add_vline(x=0, line_color="#666666", line_width=1)
                    st.plotly_chart(style(fig, 420, f"SHAP beeswarm – {target} (Random Forest, validation rows)")
                                    .update_layout(hovermode="closest").update_xaxes(title="SHAP value"),
                                    width="stretch")
        st.subheader("LIME – why the latest forecast looks the way it does")
        lime = load("lime_explanations", 60)
        if not lime.empty:
            lime = latest_by(lime, "train_run_id", "created_at")
            target = st.selectbox("Target", sorted(lime["target"].unique()), key="lime_target")
            g = lime[lime["target"] == target].sort_values("weight")
            colors = [SERIES[7] if w > 0 else SERIES[0] for w in g["weight"]]
            fig = go.Figure(go.Bar(x=g["weight"], y=g["feature_rule"], orientation="h", marker_color=colors,
                                   hovertemplate="%{y}: %{x:+.3f}<extra></extra>"))
            st.caption(f"Random Forest prediction {g['prediction'].iloc[0]:.2f} for origin "
                       f"{local(g['origin_time'].iloc[0]):%d %b %H:%M}; red pushes the forecast up, blue pushes it down.")
            st.plotly_chart(style(fig, 380).update_layout(hovermode="closest").update_xaxes(title="LIME weight"),
                            width="stretch")


# =================================================================== TAB 5: drift & monitoring
with tabs[4]:
    st.header("Drift & monitoring")
    dlog = load("drift_log", 30)
    dmet = load("drift_metrics", 14)
    fails = load("agent_failure_log", 14)
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Drift events (30 d)", len(dlog))
    k2.metric("Retrains triggered (30 d)", int((dlog["action"] == "retrain_triggered").sum()) if not dlog.empty else 0)
    k3.metric("Failed LLM calls (14 d)", len(fails))
    if not dmet.empty:
        last = latest_by(dmet, "check_id", "checked_at")
        k4.metric("Drifting now", int(last["drifted"].sum()), help="metrics over threshold in the latest check")

    st.subheader("Drift events")
    if dlog.empty:
        st.success("No drift events in the last 30 days.")
    else:
        d = dlog.sort_values("detected_at", ascending=False).copy()
        d["time"] = local(d["detected_at"]).dt.strftime("%d %b %H:%M")
        st.dataframe(d[["time", "metric", "feature", "drift_type", "score", "threshold", "severity", "action", "channel"]],
                     hide_index=True, width="stretch", height=250)

    if not dmet.empty:
        c1, c2 = st.columns(2)
        dmet = dmet.copy()
        dmet["time"] = local(dmet["checked_at"])
        with c1:
            data = dmet[dmet["drift_type"] == "data"]
            feats_sel = st.multiselect("Features (data drift, PSI)", sorted(data["metric"].unique()),
                                       default=["aqi", "temperature", "humidity"][:3])
            fig = go.Figure()
            for i, f in enumerate(feats_sel[:8]):
                ds = data[data["metric"] == f].sort_values("time")
                fig.add_trace(go.Scatter(x=ds["time"], y=ds["score"], name=f, line=dict(color=SERIES[i], width=2)))
            fig.add_hline(y=config.PSI_THRESHOLD, line_dash="dash", line_color=STATUS["danger"],
                          annotation_text=f"threshold {config.PSI_THRESHOLD}")
            st.plotly_chart(style(fig, 320, "Data drift – PSI, live week vs seasonal training reference"),
                            width="stretch")
        with c2:
            model = dmet[dmet["drift_type"] == "model"]
            fig = go.Figure()
            for i, f in enumerate(METRIC_ORDER):
                ds = model[model["metric"] == f].sort_values("time")
                if not ds.empty:
                    fig.add_trace(go.Scatter(x=ds["time"], y=ds["score"], name=f, line=dict(color=SERIES[i], width=2)))
            fig.add_hline(y=config.MODEL_DRIFT_RATIO, line_dash="dash", line_color=STATUS["danger"],
                          annotation_text=f"threshold {config.MODEL_DRIFT_RATIO}×")
            st.plotly_chart(style(fig, 320, "Model drift – recent MAE ÷ validation MAE"), width="stretch")
        latest_scores = latest_by(dmet, "check_id", "checked_at")
        with st.expander("Latest drift check – all scores"):
            st.dataframe(latest_scores[["metric", "drift_type", "score", "threshold", "drifted", "n_live", "details"]],
                         hide_index=True, width="stretch")

    st.subheader("Live accuracy – Forecast Ledger vs observations")
    led7 = load("forecast_ledger", 7)
    feats7 = load("weather_features", 8)
    if not led7.empty and not feats7.empty:
        m = st.selectbox("Metric", METRIC_ORDER, key="acc_metric")
        l = led7[led7["metric"] == m].sort_values("run_time").drop_duplicates("target_ts", keep="last")
        obs = observed_metric(feats7, m)
        l["t"] = to_local_ms(l["target_ts"])
        if m == "rain_probability":
            l["forecast"] *= 100
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=obs.index, y=obs.values, name="Observed", line=dict(color=OBS, width=2),
                                 mode="markers" if m == "wind_direction" else "lines"))
        fig.add_trace(go.Scatter(x=l["t"], y=l["forecast"], name="Forecast (24 h ahead)", line=dict(color=FC, width=2),
                                 mode="markers" if m == "wind_direction" else "lines"))
        st.plotly_chart(style(fig, 300), width="stretch")

    st.subheader("Failed agent calls")
    if fails.empty:
        st.success("No failed LLM calls in the last 14 days.")
    else:
        f = fails.sort_values("called_at", ascending=False).copy()
        f["time"] = local(f["called_at"]).dt.strftime("%d %b %H:%M:%S")
        by = f.groupby("status").size().reset_index(name="count")
        c1, c2 = st.columns([1, 2])
        with c1:
            st.dataframe(by, hide_index=True, width="stretch")
        with c2:
            st.dataframe(f[["time", "agent", "provider", "model", "status", "error", "next_action"]], hide_index=True,
                         width="stretch", height=250)

    ev = load("agent_evaluation")
    if not ev.empty:
        st.subheader("Agent performance evaluation")
        ev = latest_by(ev, "eval_id", "evaluated_at")
        for section, g in ev.groupby("section"):
            with st.expander(section.replace("_", " ").title()):
                st.dataframe(g[["item", "value", "details"]], hide_index=True, width="stretch")
