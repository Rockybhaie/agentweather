"""LLM client: recover when the provider retires the configured models."""
import json

from agentweather.agents import llm
from agentweather.agents.llm import GROQ_URL, LLMClient, Provider


class Resp:
    def __init__(self, status, body):
        self.status_code = status
        self._body = body
        self.text = json.dumps(body)

    def json(self):
        return self._body


class MemoryStore:
    def __init__(self):
        self.rows = {}

    def insert(self, name, df):
        self.rows.setdefault(name, []).extend(df.to_dict("records"))


def test_retired_models_are_replaced_by_available_ones(monkeypatch):
    monkeypatch.setattr(llm, "_RETIRED", set())
    monkeypatch.setattr(llm, "_DISCOVERED", {})
    alive = {"openai/gpt-oss-120b"}
    sent = []

    def transport(url, headers=None, json=None, timeout=None):
        sent.append(json)
        if json["model"] not in alive:
            return Resp(404, {"error": {"message": f"The model `{json['model']}` does not exist",
                                        "code": "model_not_found"}})
        return Resp(200, {"choices": [{"message": {"content": "ok text"}}], "usage": {}})

    lists = []

    def lister(url, headers=None, timeout=None):
        lists.append(url)
        return Resp(200, {"data": [{"id": "whisper-large-v3"}, {"id": "openai/gpt-oss-120b"},
                                   {"id": "meta-llama/llama-guard-4-12b"}]})

    chain = [Provider("groq", GROQ_URL, "k", "llama-3.3-70b-versatile"),
             Provider("groq", GROQ_URL, "k", "llama-3.1-8b-instant")]
    store = MemoryStore()
    client = LLMClient("run1", store=store, chain=chain, transport=transport, lister=lister)
    text, info = client.complete("report", "sys", "user")
    assert text == "ok text" and info["model"] == "openai/gpt-oss-120b"
    assert [p["model"] for p in sent] == ["llama-3.3-70b-versatile", "openai/gpt-oss-120b"]
    assert sent[-1]["reasoning_effort"] == "low"  # reasoning model gets token headroom
    assert len(lists) == 1
    log = store.rows["agent_call_log"]
    assert [r["status"] for r in log] == ["http_error", "success"]
    assert store.rows["agent_failure_log"][0]["next_action"] == "next_provider"

    # the next call skips the retired model and does not list models again
    sent.clear()
    client.complete("alert", "sys", "user")
    assert [p["model"] for p in sent] == ["openai/gpt-oss-120b"] and len(lists) == 1


def test_all_retired_and_nothing_available_falls_back_to_template(monkeypatch):
    monkeypatch.setattr(llm, "_RETIRED", set())
    monkeypatch.setattr(llm, "_DISCOVERED", {})

    def transport(url, headers=None, json=None, timeout=None):
        return Resp(404, {"error": {"code": "model_not_found", "message": "does not exist"}})

    client = LLMClient("run2", store=MemoryStore(), transport=transport,
                       chain=[Provider("groq", GROQ_URL, "k", "old-model")],
                       lister=lambda *a, **k: Resp(500, {}))
    text, info = client.complete("report", "sys", "user")
    assert text is None and info["source"] == "template"


def test_report_validator_accepts_markdown_headline():
    from agentweather.agents.report_agent import clean_llm_text, make_validator

    body = ("Karachi will see a dry and mild day with a high of 23 °C and a peak AQI of 85. " * 8).strip()
    raw = f"**HEADLINE: Dry Skies Over Karachi\u2019s Mid\u2011Week**\n\n{body}"
    ok, why = make_validator({"tmax": 23.0, "aqi_max": 85.0})(raw)
    assert ok, why
    cleaned = clean_llm_text(raw)
    assert cleaned.splitlines()[0] == "HEADLINE: Dry Skies Over Karachi\u2019s Mid-Week"
    assert "\u202f" not in clean_llm_text("23\u202f°C")
