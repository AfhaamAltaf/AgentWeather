"""LLM calls with retries, a second model, full logging, and a template fallback.

Any OpenAI-compatible API works (Groq by default). Every attempt goes to agent_call_log and
every failure also goes to failure_log. A reply is rejected if it contains a number that is not
in the facts we supplied, so the LLM can choose words but never change a forecast.
"""
import re
import time

import pandas as pd
import requests

from .. import config as C
from ..store import now

NUMBER = re.compile(r"\d+(?:\.\d+)?")


class LLMError(Exception):
    pass


def check_numbers(text, facts):
    """Raise if the text has a number that the facts do not contain (rounding is allowed)."""
    known = {float(n) for n in NUMBER.findall(facts)}
    allowed = known | {float(round(k)) for k in known} | {24.0}
    wrong = [n for n in NUMBER.findall(re.sub(r"PM ?(2\.5|10)\b", "", text.replace(",", ""))) if float(n) not in allowed]
    if wrong:
        raise LLMError(f"unsupported numbers: {wrong[:5]}")


def _post(model, system, user, json_mode):
    if not C.LLM_API_KEY:
        raise LLMError("no LLM API key set")
    body = dict(model=model, temperature=0.4, max_completion_tokens=1500,
                messages=[dict(role="system", content=system), dict(role="user", content=user)])
    if json_mode:
        body["response_format"] = {"type": "json_object"}
    if "gpt-oss" in model:
        body["reasoning_effort"] = "low"
    r = requests.post(f"{C.LLM_BASE_URL}/chat/completions", json=body, timeout=45,
                      headers={"Authorization": f"Bearer {C.LLM_API_KEY}"})
    if not r.ok:
        raise LLMError(f"HTTP {r.status_code}: {r.text[:200]}")
    text = r.json()["choices"][0]["message"]["content"]
    if not text or not text.strip():
        raise LLMError("empty reply")
    return text.strip()


class LLM:
    def __init__(self, store, run_id):
        self.store, self.run_id, self.n = store, run_id, 0

    def ask(self, agent, system, user, parse, fallback, json_mode=False):
        """Return (result, written_by). parse(text) must raise if the reply is not usable."""
        for attempt, model in enumerate(C.LLM_MODELS):
            model, t0, reply = model.strip(), time.time(), ""
            try:
                reply = _post(model, system, user, json_mode)
                result = parse(reply)
                self._log(agent, model, system, user, reply, t0, "ok")
                return result, model
            except Exception as e:  # noqa: BLE001 - any failure must reach the fallback
                last = attempt == len(C.LLM_MODELS) - 1
                self._log(agent, model, system, user, reply, t0, "rejected" if reply else "failed")
                self.store.write("failure_log", pd.DataFrame([dict(
                    row_id=f"{self.run_id}|{self.n}", created_at=now(), run_id=self.run_id, agent=agent,
                    model=model, error_type=type(e).__name__, error=str(e)[:500],
                    fallback="template" if last else "next model")]))
                if not last and C.LLM_API_KEY:
                    time.sleep(2)
        return fallback(), "template"

    def _log(self, agent, model, system, user, reply, t0, status):
        self.n += 1
        self.store.write("agent_call_log", pd.DataFrame([dict(
            row_id=f"{self.run_id}|{self.n}", created_at=now(), run_id=self.run_id, agent=agent, model=model,
            prompt=f"{system}\n---\n{user}", response=reply, latency_ms=(time.time() - t0) * 1000,
            status=status)]))
