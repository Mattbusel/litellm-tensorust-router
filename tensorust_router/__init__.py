"""Tensorust spend router for LiteLLM.

* ``TensorustRouteClassifier``: a ClassifierPlugin for LiteLLM's Auto Router
  (``classifier_type: custom``). Each request goes to the tier whose model the
  Tensorust router predicts holds quality at the lowest cost.
* ``TensorustSavingsLogger``: a LiteLLM callback that reports the tokens the routed
  call used, so savings are measured on real usage.

Provider keys stay in LiteLLM; only the prompt text and the candidate model ids
are sent to the router. If the router is slow or unreachable the classifier
declines and LiteLLM's ``classifier_fallback`` decides.
"""
from __future__ import annotations

import hashlib
import json
import os
from typing import Any, Mapping, Sequence

import httpx

__all__ = ["TensorustRouteClassifier", "TensorustSavingsLogger", "request_hash", "classifier", "savings_logger"]
__version__ = "0.1.0"

DEFAULT_URL = "https://router.tensorust.com"


def _text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, Sequence) and not isinstance(content, (bytes, bytearray)):
        out = []
        for part in content:
            if isinstance(part, Mapping) and isinstance(part.get("text"), str):
                out.append(part["text"])
        return " ".join(out)
    return ""


def _projection(messages: Sequence[Mapping[str, Any]] | None) -> list[list[str]]:
    rows = []
    for m in messages or ():
        if isinstance(m, Mapping):
            rows.append([str(m.get("role", "")), _text(m.get("content"))])
    return rows


def request_hash(messages: Sequence[Mapping[str, Any]] | None) -> str:
    """Stable hash of (role, text) pairs; the classifier and the logger compute the same value."""
    raw = json.dumps(_projection(messages), ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


class TensorustRouteClassifier:
    """LiteLLM Auto Router classifier plugin.

    ``tiers`` maps each Auto Router tier name to the model that tier really serves, as a
    model id the router knows (``openai/gpt-4o``, ``gpt-4o-mini``,
    ``meta-llama/llama-3.3-70b-instruct``, ``bedrock/meta.llama3-1-8b-instruct-v1:0``; see
    https://router.tensorust.com/v1/models). Tiers whose model the router does not score are
    never chosen by it.
    """

    def __init__(
        self,
        tiers: Mapping[str, str] | None = None,
        api_key: str | None = None,
        baseline: str | None = None,
        base_url: str | None = None,
        lam: float | None = None,
        timeout_s: float = 2.5,
    ) -> None:
        env_tiers = os.environ.get("TENSORUST_ROUTER_TIERS")
        self.tiers: dict[str, str] = dict(tiers or (json.loads(env_tiers) if env_tiers else {}))
        self.api_key = api_key or os.environ.get("TENSORUST_ROUTER_API_KEY")
        self.baseline = baseline or os.environ.get("TENSORUST_ROUTER_BASELINE")
        self.base_url = (base_url or os.environ.get("TENSORUST_ROUTER_URL") or DEFAULT_URL).rstrip("/")
        lam_env = os.environ.get("TENSORUST_ROUTER_LAMBDA")
        self.lam = lam if lam is not None else (float(lam_env) if lam_env else None)
        self.timeout_s = timeout_s
        self._client: httpx.AsyncClient | None = None

    def _headers(self) -> dict[str, str]:
        h = {"content-type": "application/json", "user-agent": f"litellm-tensorust-router/{__version__}"}
        if self.api_key:
            h["authorization"] = f"Bearer {self.api_key}"
        return h

    def body(self, messages: Sequence[Mapping[str, Any]]) -> dict[str, Any] | None:
        if len(self.tiers) < 2:
            return None
        models = list(dict.fromkeys(self.tiers.values()))
        body: dict[str, Any] = {
            "messages": [{"role": r, "content": t} for r, t in _projection(messages)],
            "models": models,
            "request_hash": request_hash(messages),
        }
        # savings are measured against the most expensive tier unless a baseline is set
        body["baseline"] = self.baseline or models[-1]
        if self.lam is not None:
            body["lambda"] = self.lam
        return body

    def tier_for(self, model_id: str, aliases: Mapping[str, Any] | None = None) -> str | None:
        names = {str(model_id).lower()} | {str(v).lower() for v in (aliases or {}).values() if v}
        for tier, m in self.tiers.items():
            if str(m).lower() in names:
                return tier
        return None

    async def classify(self, context: Any) -> str | None:
        messages = getattr(context, "structured_messages", None) or getattr(context, "raw_messages", None) or []
        body = self.body(messages)
        if body is None:
            return None
        if self._client is None:
            self._client = httpx.AsyncClient(timeout=self.timeout_s)
        r = await self._client.post(f"{self.base_url}/v1/route", json=body, headers=self._headers())
        if r.status_code != 200:
            return None
        data = r.json()
        return self.tier_for(data.get("model", ""), data.get("aliases"))


try:  # the logger needs LiteLLM; the classifier does not
    from litellm.integrations.custom_logger import CustomLogger as _Base
except Exception:  # pragma: no cover
    _Base = object  # type: ignore[assignment,misc]


class TensorustSavingsLogger(_Base):  # type: ignore[misc,valid-type]
    """Reports each routed call's token usage to the router so savings are measured, not estimated."""

    def __init__(self, api_key: str | None = None, base_url: str | None = None) -> None:
        if _Base is not object:
            super().__init__()
        self.api_key = api_key or os.environ.get("TENSORUST_ROUTER_API_KEY")
        self.base_url = (base_url or os.environ.get("TENSORUST_ROUTER_URL") or DEFAULT_URL).rstrip("/")

    def usage_body(self, kwargs: Mapping[str, Any], response_obj: Any) -> dict[str, Any] | None:
        usage = getattr(response_obj, "usage", None) or (response_obj.get("usage") if isinstance(response_obj, Mapping) else None)
        if usage is None:
            return None
        get = (lambda k: usage.get(k)) if isinstance(usage, Mapping) else (lambda k: getattr(usage, k, None))
        return {
            "request_hash": request_hash(kwargs.get("messages")),
            "input_tokens": int(get("prompt_tokens") or 0),
            "output_tokens": int(get("completion_tokens") or 0),
        }

    async def async_log_success_event(self, kwargs, response_obj, start_time, end_time):  # noqa: D401
        if not self.api_key:
            return
        body = self.usage_body(kwargs, response_obj)
        if body is None:
            return
        try:
            async with httpx.AsyncClient(timeout=3.0) as c:
                await c.post(f"{self.base_url}/v1/usage", json=body, headers={"authorization": f"Bearer {self.api_key}"})
        except Exception:
            pass  # usage reporting never affects the request


classifier = TensorustRouteClassifier()
savings_logger = TensorustSavingsLogger()
