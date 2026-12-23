"""LLM client with a fallback chain and full call logging.

Chain: Groq primary model -> Groq fallback model -> optional second
OpenAI-compatible provider -> deterministic template (handled by the caller
when `complete` returns None). Every attempt is written to `agent_call_log`
(prompt, response, latency, status) and every failed attempt also to
`agent_failure_log`.
"""
from __future__ import annotations

import time
from dataclasses import dataclass

import pandas as pd
import requests

from .. import config
from ..store import get_store
from ..utils import log, naive_utc, new_id, utcnow

GROQ_URL = "https://api.groq.com/openai/v1/chat/completions"


@dataclass
class Provider:
    name: str
    url: str
    api_key: str | None
    model: str


def providers() -> list[Provider]:
    chain = []
    if config.GROQ_API_KEY:
        chain.append(Provider("groq", GROQ_URL, config.GROQ_API_KEY, config.GROQ_MODEL))
        if config.GROQ_FALLBACK_MODEL and config.GROQ_FALLBACK_MODEL != config.GROQ_MODEL:
            chain.append(Provider("groq", GROQ_URL, config.GROQ_API_KEY, config.GROQ_FALLBACK_MODEL))
    if config.ALT_LLM_BASE_URL and config.ALT_LLM_API_KEY and config.ALT_LLM_MODEL:
        url = config.ALT_LLM_BASE_URL.rstrip("/")
        if not url.endswith("/chat/completions"):
            url += "/chat/completions"
        chain.append(Provider("alt", url, config.ALT_LLM_API_KEY, config.ALT_LLM_MODEL))
    return chain


class LLMClient:
    def __init__(self, run_id: str, store=None, chain: list[Provider] | None = None, transport=None):
        self.run_id = run_id
        self.store = store or get_store()
        self.chain = providers() if chain is None else chain
        self.transport = transport or requests.post  # injectable for tests
        self.calls: list[dict] = []

    def _log(self, row: dict) -> None:
        self.calls.append(row)
        self.store.insert("agent_call_log", pd.DataFrame([row]))
        if row["status"] != "success":
            fail = {k: row[k] for k in ("call_id", "run_id", "agent", "provider", "model", "status", "error",
                                         "latency_ms", "attempt", "called_at")}
            fail["prompt_excerpt"] = row["prompt"][:500]
            fail["next_action"] = row.get("next_action", "")
            self.store.insert("agent_failure_log", pd.DataFrame([fail]))

    def complete(self, agent: str, system: str, user: str, validator=None, max_tokens: int = 700,
                 temperature: float = 0.4) -> tuple[str | None, dict]:
        """Return (text, info). text is None when every provider failed or the
        output never passed `validator` -> caller uses its template fallback."""
        prompt = f"[system]\n{system}\n\n[user]\n{user}"
        if not self.chain:
            row = self._row(agent, "none", "none", prompt, "", 0.0, "missing_api_key",
                            "No LLM provider configured (set GROQ_API_KEY)", 1)
            row["next_action"] = "template_fallback"
            self._log(row)
            return None, {"source": "template", "reason": "missing_api_key"}

        for attempt, prov in enumerate(self.chain, start=1):
            is_last = attempt == len(self.chain)
            t0 = time.perf_counter()
            text, status, error, usage = "", "success", "", {}
            try:
                resp = self.transport(
                    prov.url,
                    headers={"Authorization": f"Bearer {prov.api_key}", "Content-Type": "application/json"},
                    json={"model": prov.model, "temperature": temperature, "max_tokens": max_tokens,
                          "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}]},
                    timeout=config.LLM_TIMEOUT_S,
                )
                if resp.status_code == 429:
                    status, error = "rate_limited", resp.text[:300]
                elif resp.status_code >= 400:
                    status, error = "http_error", f"HTTP {resp.status_code}: {resp.text[:300]}"
                else:
                    body = resp.json()
                    text = (body["choices"][0]["message"]["content"] or "").strip()
                    usage = body.get("usage") or {}
                    if validator is not None:
                        ok, why = validator(text)
                        if not ok:
                            status, error = "invalid_output", why
            except requests.Timeout:
                status, error = "timeout", f"no response within {config.LLM_TIMEOUT_S}s"
            except Exception as exc:  # network errors, malformed JSON, ...
                status, error = "error", f"{type(exc).__name__}: {exc}"[:300]
            latency = (time.perf_counter() - t0) * 1000
            row = self._row(agent, prov.name, prov.model, prompt, text, latency, status, error, attempt, usage)
            if status != "success":
                row["next_action"] = "template_fallback" if is_last else "next_provider"
                log.warning("LLM %s/%s failed for %s (%s): %s", prov.name, prov.model, agent, status, error[:120])
            self._log(row)
            if status == "success":
                return text, {"source": f"llm:{prov.model}", "provider": prov.name, "model": prov.model,
                              "latency_ms": latency, "attempt": attempt}
        return None, {"source": "template", "reason": "all_providers_failed"}

    def _row(self, agent, provider, model, prompt, response, latency, status, error, attempt, usage=None):
        usage = usage or {}
        return {
            "call_id": new_id("llm-"), "run_id": self.run_id, "agent": agent, "provider": provider, "model": model,
            "prompt": prompt, "response": response, "latency_ms": float(round(latency, 1)), "status": status,
            "error": error or "", "attempt": int(attempt),
            "prompt_tokens": int(usage.get("prompt_tokens") or 0),
            "completion_tokens": int(usage.get("completion_tokens") or 0),
            "called_at": naive_utc(utcnow()), "next_action": "",
        }
