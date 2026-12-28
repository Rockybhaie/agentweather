import json

import numpy as np
import pandas as pd
import pytest
import requests

from agentweather import config


def _frame(raw):
    from agentweather.evaluation import build_frame
    from agentweather.features import process_raw

    feats, targets = process_raw(raw)
    return build_frame(feats, targets)


def test_sarimax_vectorised_forecast_matches_statsmodels(raw_frame):
    from agentweather.models.sarimax_model import SarimaxForecaster, _model

    frame = _frame(raw_frame)
    m = SarimaxForecaster("temperature", ["t_temperature"], ["temperature"], order=(2, 0, 0),
                          seasonal_order=(1, 1, 0, 24)).fit(frame, np.arange(len(frame) - 100))
    origin = len(frame) - 60
    pred = m.predict(frame, np.array([origin]))[0, 0]
    y = frame["temperature"].to_numpy()[:origin + 1]
    offset = max(0, origin + 1 - (m.fit_days + 14) * 24)
    ref = _model(y[offset:], m.order, m.seasonal_order).filter(m.params["temperature"]).get_forecast(24).predicted_mean[-1]
    assert np.isclose(pred, ref, atol=1e-6)


def test_score_wind_direction_is_circular():
    from agentweather.evaluation import score

    t = np.column_stack([np.sin(np.deg2rad([350, 10])), np.cos(np.deg2rad([350, 10]))])
    p = np.column_stack([np.sin(np.deg2rad([10, 350])), np.cos(np.deg2rad([10, 350]))])
    s = score("wind_direction", t, p)
    assert np.isclose(s["mae"], 20.0)


def test_rules_cover_all_metrics_and_audiences():
    from agentweather.agents.rules import evaluate_rules, template_bulletins

    idx = pd.date_range("2026-06-01", periods=24, freq="h", tz="UTC")
    fc = pd.DataFrame({"aqi": 160.0, "temperature": 41.0, "humidity": 40.0, "precipitation": 0.0,
                       "rain_probability": 0.1, "uv_index": 9.0, "wind_speed": 12.0, "wind_direction": 20.0}, index=idx)
    fc.loc[idx[5], "precipitation"] = 9.0
    hazards = {h.rule_id: h for h in evaluate_rules(fc)}
    assert hazards["aqi"].level == "warning"
    assert hazards["high_temperature"].level == "warning"
    assert hazards["uv"].level == "warning"
    assert hazards["wind"].level == "advisory"
    assert hazards["rain_intensity"].level == "warning"
    assert hazards["land_wind_heat"].metric == "wind_direction"
    bulletins = template_bulletins(list(hazards.values()))
    assert set(bulletins) == {"general_public", "sensitive_groups", "outdoor_workers"}
    calm = fc.assign(aqi=40.0, temperature=24.0, humidity=50.0, precipitation=0.0, uv_index=3.0, wind_speed=3.0,
                     wind_direction=240.0)
    assert evaluate_rules(calm) == []


class _Resp:
    def __init__(self, status, payload=None, text=""):
        self.status_code, self._p, self.text = status, payload, text

    def json(self):
        return self._p


class _NullStore:
    def __init__(self):
        self.rows = {}

    def insert(self, name, df):
        self.rows.setdefault(name, []).append(df)


def test_llm_fallback_chain_logs_every_call():
    from agentweather.agents.llm import LLMClient, Provider

    chain = [Provider("groq", "u", "k", "big"), Provider("groq", "u", "k", "small")]
    seen = []

    def transport(url, headers=None, json=None, timeout=None):
        seen.append(json["model"])
        if json["model"] == "big":
            raise requests.Timeout()
        return _Resp(200, {"choices": [{"message": {"content": "HEADLINE: ok"}}], "usage": {"prompt_tokens": 5}})

    store = _NullStore()
    text, info = LLMClient("r1", store=store, chain=chain, transport=transport).complete("report", "s", "u")
    assert text == "HEADLINE: ok" and info["model"] == "small" and seen == ["big", "small"]
    assert len(store.rows["agent_call_log"]) == 2 and len(store.rows["agent_failure_log"]) == 1
    failed = store.rows["agent_failure_log"][0].iloc[0]
    assert failed["status"] == "timeout" and failed["next_action"] == "next_provider"

    # invalid output on every provider -> None (caller uses its template)
    bad = lambda *a, **k: _Resp(200, {"choices": [{"message": {"content": "nope"}}]})  # noqa: E731
    text, info = LLMClient("r2", store=_NullStore(), chain=chain, transport=bad).complete(
        "alert", "s", "u", validator=lambda t: (False, "bad"))
    assert text is None and info["source"] == "template"
    # no provider configured
    text, info = LLMClient("r3", store=_NullStore(), chain=[]).complete("alert", "s", "u")
    assert text is None and info["reason"] == "missing_api_key"


def test_alert_validator_requires_json_and_severity():
    from agentweather.agents.alert_agent import make_validator
    from agentweather.agents.rules import evaluate_rules

    idx = pd.date_range("2026-06-01", periods=24, freq="h", tz="UTC")
    fc = pd.DataFrame({"aqi": 160.0, "temperature": 25.0, "humidity": 50.0, "precipitation": 0.0,
                       "rain_probability": 0.0, "uv_index": 2.0, "wind_speed": 3.0, "wind_direction": 240.0}, index=idx)
    v = make_validator(evaluate_rules(fc))
    good = json.dumps({a: "WARNING: unhealthy air, limit time outdoors today." for a in
                       ("general_public", "sensitive_groups", "outdoor_workers")})
    assert v(good)[0]
    assert not v(good.replace("WARNING", "Note"))[0]
    assert not v("not json")[0]


@pytest.fixture(params=["local", "huggingface"])
def fresh_backend(request, tmp_path, monkeypatch):
    """A clean feature store + model registry: local parquet or a (fake) Hugging Face Hub."""
    from agentweather import registry as registry_mod
    from agentweather import store as store_mod

    monkeypatch.setattr(config, "MODEL_CACHE_DIR", tmp_path / "model_cache")
    if request.param == "local":
        store = store_mod.LocalStore(tmp_path / "store")
        reg = registry_mod.LocalRegistry(tmp_path / "registry")
    else:
        from tests.fake_hub import FakeHubRepo

        store = store_mod.HuggingFaceStore(repo=FakeHubRepo(tmp_path / "hub_data", "tester/fs"))
        reg = registry_mod.HuggingFaceRegistry(repo=FakeHubRepo(tmp_path / "hub_models", "tester/mr"))
    monkeypatch.setattr(store_mod, "_STORE", store)
    monkeypatch.setattr(registry_mod, "_REGISTRY", reg)
    return request.param


@pytest.mark.slow
def test_end_to_end_training_agents_and_drift(raw_frame, fresh_backend):
    from agentweather.agents.drift_agent import compute_model_drift
    from agentweather.agents.graph import run_graph
    from agentweather.features import process_raw
    from agentweather.pipelines import training_pipeline
    from agentweather.store import get_store
    from agentweather.utils import utcnow

    store = get_store()
    feats, targets = process_raw(raw_frame)
    store.insert("weather_features", feats)
    store.insert("weather_targets", targets)
    store.flush()

    result = training_pipeline.run(reason="test", model_types=["ridge", "random_forest"], explain=False)
    assert set(result["metrics"]) == set(config.METRICS)
    assert all(v["decision"] == "first_model" for v in result["metrics"].values())
    evals = store.read("model_evaluations")
    assert {"naive", "ridge", "random_forest"} <= set(evals["model_type"])
    assert evals[["rmse", "mae", "r2"]].notna().all().all()

    # champion/challenger: a second identical run must not replace the champions
    second = training_pipeline.run(reason="test", model_types=["ridge"], explain=False)
    decisions = {v["decision"] for v in second["metrics"].values()}
    assert decisions <= {"kept_champion", "promoted"}

    summary = run_graph(mode="daily")
    assert summary["forecasts"] == len(config.METRICS) * 24
    ledger = store.read("forecast_ledger")
    assert set(ledger["metric"]) == set(config.METRICS)
    assert store.read("weather_reports")["text_source"].iloc[-1] == "template"  # no LLM key -> fallback
    assert not store.read("agent_failure_log").empty
    runs = store.read("ledger_runs")
    assert len(runs) == 1 and json.loads(runs["state_json"].iloc[0])["run_count"] == 1

    run_graph(mode="hourly")
    runs = store.read("ledger_runs").sort_values("run_time")
    state = json.loads(runs["state_json"].iloc[-1])
    assert state["run_count"] == 2
    # same forecasts -> same hazard signature -> nothing new, no extra report
    assert not bool(runs["new_alert"].iloc[-1]) and not bool(runs["report_written"].iloc[-1])

    # model drift: fake forecasts for hours that have already been observed
    now = utcnow()
    past = feats.tail(48)
    rows = []
    for _, r in past.iterrows():
        rows.append({"run_id": "old", "run_time": (now - pd.Timedelta(hours=30)).tz_localize(None), "city": config.CITY_KEY,
                     "metric": "temperature", "origin_ts": int(r["ts"]) - 86_400_000, "target_ts": int(r["ts"]),
                     "target_time": pd.to_datetime(r["ts"], unit="ms"), "lead_h": 24,
                     "forecast": float(r["temperature"]) + 10.0, "lower": np.nan, "upper": np.nan,
                     "model_type": "ridge", "model_version": 1, "unit": "°C"})
    store.insert("forecast_ledger", pd.DataFrame(rows))
    scores = compute_model_drift(store, {"temperature": {"val_mae": 1.0, "model_type": "ridge"}}, now)
    temp = [s for s in scores if s["metric"] == "temperature"][0]
    assert temp["score"] >= config.MODEL_DRIFT_RATIO and temp["n_live"] >= config.MODEL_DRIFT_MIN_SAMPLES


@pytest.mark.slow
def test_llm_success_path_through_alert_and_report_agents(monkeypatch):
    """A mocked Groq endpoint answers the real prompts; the agents must accept,
    parse and store the LLM text (and log the calls as successes)."""
    import re

    from agentweather.agents import llm as llm_mod
    from agentweather.agents.alert_agent import alert_agent
    from agentweather.agents.report_agent import report_agent
    from agentweather.store import get_store

    monkeypatch.setattr(config, "GROQ_API_KEY", "test-key")

    def fake_post(url, headers=None, json=None, timeout=None):
        user = json["messages"][1]["content"]
        if "alert bulletin" in user:
            words = "ADVISORY / WARNING / DANGER / EMERGENCY"
            content = '{"general_public": "%s: unhealthy air and strong sun expected; limit time outdoors.", ' \
                      '"sensitive_groups": "%s: stay indoors and keep medication close.", ' \
                      '"outdoor_workers": "%s: wear masks, drink water and take shaded breaks."}' % (words, words, words)
        else:
            tmax = re.search(r"forecast high of (\d+)", user).group(1)
            body = " ".join(["Residents of Karachi should expect a warm and hazy day."] * 12)
            content = f"HEADLINE: Hazy skies over Karachi as mercury climbs to {tmax}°C\nKARACHI — {body}"
        return _Resp(200, {"choices": [{"message": {"content": content}}], "usage": {"prompt_tokens": 50}})

    monkeypatch.setattr(llm_mod.requests, "post", fake_post)
    idx = pd.date_range(pd.Timestamp.now(tz="UTC").floor("h"), periods=24, freq="h")
    forecasts = []
    for m, v in {"aqi": 165.0, "temperature": 33.0, "precipitation": 0.0, "rain_probability": 0.05,
                 "humidity": 55.0, "uv_index": 9.0, "wind_speed": 4.0, "wind_direction": 240.0}.items():
        forecasts += [{"metric": m, "target_ts": int(t.value // 1_000_000), "forecast": v} for t in idx]
    state = {"run_id": "run-llm-test", "run_time": str(pd.Timestamp.now(tz="UTC")), "mode": "daily",
             "forecasts": forecasts, "ledger": {}, "decisions": [], "errors": []}
    out = alert_agent(state)
    assert out["alert_source"].startswith("llm:") and out["new_alert"]
    state.update(out)
    rep = report_agent(state)["report"]
    assert rep["text_source"].startswith("llm:") and "Karachi" in rep["headline"]
    calls = get_store().read("agent_call_log")
    mine = calls[calls["run_id"] == "run-llm-test"]
    assert len(mine) == 2 and (mine["status"] == "success").all()


def test_lstm_save_load_roundtrip(raw_frame, tmp_path):
    """An LSTM champion must predict identically after a registry round trip."""
    from agentweather.models import Forecaster
    from agentweather.models.lstm_model import LSTMForecaster

    frame = _frame(raw_frame)
    train_idx = np.arange(60, len(frame) - 200)
    lstm = LSTMForecaster(epochs=2).fit(frame, train_idx)
    view = lstm.for_metric("wind_direction", ["t_wind_dir_sin", "t_wind_dir_cos"], ["wind_dir_sin", "wind_dir_cos"])
    idx = np.arange(len(frame) - 30, len(frame))
    before = view.predict(frame, idx)
    view.save(tmp_path)
    (tmp_path / "meta.json").write_text(json.dumps({"model_type": "lstm"}))
    after = Forecaster.load(tmp_path).predict(frame, idx)
    assert before.shape == (30, 2) and np.allclose(before, after, atol=1e-5)
