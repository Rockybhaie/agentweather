"""LLM client with a fallback chain and full call logging.

Chain: Groq primary model -> Groq fallback model -> optional second
OpenAI-compatible provider -> deterministic template (handled by the caller
when `complete` returns None). Every attempt is written to `agent_call_log`
(prompt, response, latency, status) and every failed attempt also to
`agent_failure_log`.

Providers retire models. When Groq answers "model not found", the client asks
Groq for its current model list once, adds the best available text models to
the chain, and skips the retired model for the rest of the process.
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
GROQ_MODELS_URL = "https://api.groq.com/openai/v1/models"
# preference order when a configured model has been retired
MODEL_PREFERENCE = ("gpt-oss-120b", "gpt-oss-20b", "llama-4", "llama-3.3", "qwen", "kimi", "llama")
NOT_TEXT = ("whisper", "tts", "orpheus", "guard", "safeguard", "embed", "compound", "playai")
_RETIRED: set[str] = set()
_DISCOVERED: dict[str, list[str]] = {}


@dataclass
class Provider:
    name: str
    url: str
    api_key: str | None
    model: str


def providers() -> list[Provider]:
    chain = []
    if config.GROQ_API_KEY:
        for model in dict.fromkeys(m for m in (config.GROQ_MODEL, config.GROQ_FALLBACK_MODEL) if m):
            if model not in _RETIRED:
                chain.append(Provider("groq", GROQ_URL, config.GROQ_API_KEY, model))
        for model in _DISCOVERED.get("groq", []):
            if model not in _RETIRED and all(p.model != model for p in chain):
                chain.append(Provider("groq", GROQ_URL, config.GROQ_API_KEY, model))
    if config.ALT_LLM_BASE_URL and config.ALT_LLM_API_KEY and config.ALT_LLM_MODEL:
        url = config.ALT_LLM_BASE_URL.rstrip("/")
        if not url.endswith("/chat/completions"):
            url += "/chat/completions"
        chain.append(Provider("alt", url, config.ALT_LLM_API_KEY, config.ALT_LLM_MODEL))
    return chain


class LLMClient:
    def __init__(self, run_id: str, store=None, chain: list[Provider] | None = None, transport=None,
                 lister=None):
        self.run_id = run_id
        self.store = store or get_store()
        self.chain = providers() if chain is None else chain
        self.transport = transport or requests.post  # injectable for tests
        self.lister = lister or requests.get  # model list, injectable for tests
        self.calls: list[dict] = []

    @staticmethod
    def _is_retired(prov: Provider, status: str, error: str) -> bool:
        return prov.name == "groq" and status == "http_error" and (
            "model_not_found" in error or "decommissioned" in error or "does not exist" in error)

    def _substitutes(self, prov: Provider) -> list[Provider]:
        """Text models Groq currently serves, best first (fetched once per process)."""
        if prov.name not in _DISCOVERED:
            names: list[str] = []
            try:
                resp = self.lister(GROQ_MODELS_URL, headers={"Authorization": f"Bearer {prov.api_key}"},
                                   timeout=config.LLM_TIMEOUT_S)
                if resp.status_code < 400:
                    ids = [m.get("id", "") for m in resp.json().get("data", []) if m.get("active", True)]
                    ids = [i for i in ids if i and not any(x in i.lower() for x in NOT_TEXT)]
                    rank = {i: next((k for k, pat in enumerate(MODEL_PREFERENCE) if pat in i.lower()), len(MODEL_PREFERENCE))
                            for i in ids}
                    names = sorted(ids, key=lambda i: (rank[i], i))[:3]
            except Exception as exc:  # noqa: BLE001 - discovery is best effort
                log.warning("Could not list %s models: %s", prov.name, exc)
            _DISCOVERED[prov.name] = names
            if names:
                log.warning("%s model '%s' is retired; switching to available models %s", prov.name, prov.model, names)
        return [Provider(prov.name, prov.url, prov.api_key, m) for m in _DISCOVERED[prov.name] if m not in _RETIRED]

    @staticmethod
    def _payload(prov: Provider, system: str, user: str, max_tokens: int, temperature: float) -> dict:
        payload = {"model": prov.model, "temperature": temperature, "max_tokens": max_tokens,
                   "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}]}
        if "gpt-oss" in prov.model:
            # reasoning models spend tokens thinking before they answer
            payload["reasoning_effort"] = "low"
            payload["max_tokens"] = max_tokens + 1500
        return payload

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

        chain = [p for p in self.chain if p.model not in _RETIRED] or list(self.chain)
        attempt = 0
        while attempt < len(chain):
            prov = chain[attempt]
            attempt += 1
            t0 = time.perf_counter()
            text, status, error, usage = "", "success", "", {}
            try:
                resp = self.transport(
                    prov.url,
                    headers={"Authorization": f"Bearer {prov.api_key}", "Content-Type": "application/json"},
                    json=self._payload(prov, system, user, max_tokens, temperature),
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
            if self._is_retired(prov, status, error):
                _RETIRED.add(prov.model)
                tried = {p.model for p in chain}
                fresh = [p for p in self._substitutes(prov) if p.model not in tried]
                chain[attempt:attempt] = fresh  # try the substitutes next
                # later calls: the substitutes take the retired model's place in the chain
                rebuilt: list[Provider] = []
                for p in self.chain:
                    rebuilt.extend(fresh if p.model == prov.model else ([] if p.model in _RETIRED else [p]))
                self.chain = list({p.model: p for p in rebuilt}.values())
            is_last = attempt == len(chain)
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
