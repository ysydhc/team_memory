"""Vendor-neutral `/v1/decisions` client and model-capability router.

Inspects configured model names (or explicit protocol overrides) to distinguish
zero-output probability decision models (`/v1/decisions`) from standard chat
completion models (`/v1/chat/completions`), and normalizes both Google Decisions
(dictionary schema) and OpenAI/Azure Decisions (array schema) into a unified result.
"""

from __future__ import annotations

import logging
import os
import time
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Literal

import httpx

from team_memory.config.llm import resolve_default_llm_base_url
from team_memory.services.analysis.usage_ledger import estimate_tokens, record_usage_async
from team_memory.services.llm.egress_guard import assert_egress_safe

if TYPE_CHECKING:
    from team_memory.config import LLMConfig

logger = logging.getLogger("team_memory.decisions_client")

DecisionsProtocol = Literal["google", "openai"]
ModelBackend = Literal["decisions_google", "decisions_openai", "chat"]


class DecisionError(RuntimeError):
    """Raised when a `/v1/decisions` call fails."""


class DecisionBlockedError(DecisionError):
    """Raised when HTTP 200 returns an empty answer due to upstream safety filtering."""


@dataclass
class DecisionQuestion:
    """Protocol-agnostic question specification for `/v1/decisions`."""

    name: str
    kind: Literal["boolean", "choice", "score"]
    instructions: str
    choices: dict[str, str] | None = None
    levels: list[str] | None = None
    true_description: str | None = None
    false_description: str | None = None


@dataclass
class DecisionAnswer:
    """Normalized answer returned by either Google or OpenAI `/v1/decisions`."""

    name: str
    kind: Literal["boolean", "choice", "score"]
    probability: float = 0.0
    choice: str | None = None
    score: float | None = None
    confidence: float = 0.0
    probabilities: dict[str, float] = field(default_factory=dict)


@dataclass
class DecisionBatchResult:
    """Normalized batch response with token telemetry."""

    answers: dict[str, DecisionAnswer]
    input_tokens: int
    latency_ms: int
    model: str
    protocol: DecisionsProtocol


def is_decision_model(model: str | None, protocol: str = "auto") -> bool:
    """Determine from model configuration whether to use `/v1/decisions` or normal chat.

    Returns True when:
    - ``protocol`` is explicitly ``"google"``, ``"openai"``, or ``"decisions"``, OR
    - ``protocol == "auto"`` and ``model`` name matches known decision model patterns
      (e.g. ``*decision*``, ``*decisions*``, ``*gpt-6-luna*``, ``*-luna``).
    """
    proto = (protocol or "auto").strip().lower()
    if proto == "chat":
        return False
    if proto in ("google", "openai", "decisions", "decisions_google", "decisions_openai"):
        return True
    m = (model or "").strip().lower()
    if not m:
        return False
    return (
        "decision" in m
        or m.endswith("-luna")
        or "gpt-6-luna" in m
    )


def infer_decisions_protocol(model: str | None, protocol: str = "auto") -> DecisionsProtocol:
    """Infer whether a decision model expects Google dict schema or OpenAI array schema."""
    proto = (protocol or "auto").strip().lower()
    if proto in ("openai", "decisions_openai"):
        return "openai"
    if proto in ("google", "decisions_google"):
        return "google"
    m = (model or "").strip().lower()
    if any(tok in m for tok in ("luna", "gpt-", "openai", "azure")):
        return "openai"
    return "google"


def infer_model_backend(model: str | None, protocol: str = "auto") -> ModelBackend:
    """Inspect model configuration and return ``decisions_google``, ``decisions_openai``, or ``chat``."""
    if not is_decision_model(model, protocol=protocol):
        return "chat"
    resolved = infer_decisions_protocol(model, protocol=protocol)
    return "decisions_openai" if resolved == "openai" else "decisions_google"


_CLIENT_POOL: dict[tuple[str, float], httpx.AsyncClient] = {}


def _get_shared_async_client(base_url: str, timeout: float) -> httpx.AsyncClient:
    """Reuse persistent Keep-Alive connections to avoid repeated TLS handshakes."""
    key = (base_url, float(timeout))
    existing = _CLIENT_POOL.get(key)
    if existing is not None and not existing.is_closed:
        return existing
    client = httpx.AsyncClient(
        timeout=httpx.Timeout(timeout),
        limits=httpx.Limits(max_keepalive_connections=8, max_connections=16, keepalive_expiry=60.0),
    )
    _CLIENT_POOL[key] = client
    return client


async def close_shared_decisions_clients() -> None:
    """Close pooled HTTP clients (for graceful shutdown or tests)."""
    for client in list(_CLIENT_POOL.values()):
        if not client.is_closed:
            await client.aclose()
    _CLIENT_POOL.clear()


class DecisionsClient:
    """Async client for `/v1/decisions` supporting Google and OpenAI schemas."""

    def __init__(
        self,
        base_url: str,
        model: str,
        api_key: str = "",
        *,
        protocol: str = "auto",
        timeout: float = 10.0,
        http_client: httpx.AsyncClient | None = None,
    ) -> None:
        clean_base = (base_url or resolve_default_llm_base_url("DECISIONS_BASE_URL")).rstrip("/")
        if not clean_base.endswith("/v1"):
            clean_base = f"{clean_base}/v1"
        self._base_url = clean_base
        self._model = (model or "gemini-decision-2").strip()
        self._api_key = api_key
        self._protocol: DecisionsProtocol = infer_decisions_protocol(self._model, protocol)
        self._timeout = float(timeout)
        self._external_client = http_client

    @property
    def model(self) -> str:
        return self._model

    @property
    def protocol(self) -> DecisionsProtocol:
        return self._protocol

    @classmethod
    def from_configs(
        cls,
        *,
        model: str | None = None,
        base_url: str | None = None,
        api_key: str = "",
        api_key_env: str = "GATEWAY_API_KEY",
        protocol: str = "auto",
        timeout: float = 10.0,
        llm_config: LLMConfig | None = None,
    ) -> DecisionsClient:
        resolved_base = (
            base_url
            or (getattr(llm_config, "base_url", "") if llm_config else "")
            or resolve_default_llm_base_url("DECISIONS_BASE_URL")
        )
        resolved_model = (
            model
            or (getattr(llm_config, "model", "") if llm_config else "")
            or "gemini-decision-2"
        )
        resolved_key = (
            api_key
            or (os.environ.get(api_key_env, "") if api_key_env else "")
            or (getattr(llm_config, "api_key", "") if llm_config else "")
            or os.environ.get("GATEWAY_API_KEY", "")
            or os.environ.get("OPENAI_API_KEY", "")
        )
        return cls(
            base_url=resolved_base,
            model=resolved_model,
            api_key=resolved_key,
            protocol=protocol,
            timeout=timeout,
        )

    def _build_payload(
        self,
        input_data: str | list[dict[str, Any]],
        questions: list[DecisionQuestion],
    ) -> dict[str, Any]:
        if self._protocol == "google":
            q_dict: dict[str, dict[str, Any]] = {}
            for q in questions:
                if q.kind == "boolean":
                    entry: dict[str, Any] = {"type": "noul", "instructions": q.instructions}
                    if q.true_description or q.false_description:
                        entry["criteria"] = {
                            "true_description": q.true_description or "Yes",
                            "false_description": q.false_description or "No",
                        }
                    q_dict[q.name] = entry
                elif q.kind == "choice":
                    q_dict[q.name] = {
                        "type": "choice",
                        "instructions": q.instructions,
                        "criteria": dict(q.choices or {}),
                    }
                elif q.kind == "score":
                    q_dict[q.name] = {
                        "type": "score",
                        "instructions": q.instructions,
                        "criteria": list(q.levels or []),
                    }
            return {"model": self._model, "input": input_data, "questions": q_dict}

        q_list: list[dict[str, Any]] = []
        for q in questions:
            if q.kind == "boolean":
                q_list.append({"type": "predicate", "name": q.name, "instructions": q.instructions})
            elif q.kind == "choice":
                q_list.append(
                    {
                        "type": "choice",
                        "name": q.name,
                        "instructions": q.instructions,
                        "choices": [{"value": k, "description": v} for k, v in (q.choices or {}).items()],
                    }
                )
            elif q.kind == "score":
                q_list.append(
                    {
                        "type": "score",
                        "name": q.name,
                        "instructions": q.instructions,
                        "levels": [
                            {"label": f"level_{i}", "description": desc}
                            for i, desc in enumerate(q.levels or [])
                        ],
                    }
                )
        return {"model": self._model, "input": input_data, "questions": q_list}

    def _parse_response(
        self,
        data: dict[str, Any],
        questions: list[DecisionQuestion],
        latency_ms: int,
        est_tokens: int,
    ) -> DecisionBatchResult:
        fb = data.get("prompt_feedback")
        if isinstance(fb, dict) and fb.get("block_reason"):
            raise DecisionBlockedError(f"Decisions input blocked by safety filter: {fb.get('block_reason')}")

        raw_answers = data.get("answers")
        if raw_answers is None:
            raise DecisionError("Decisions response missing 'answers' field")

        q_by_name = {q.name: q for q in questions}
        parsed: dict[str, DecisionAnswer] = {}

        if self._protocol == "google":
            if not isinstance(raw_answers, dict):
                raise DecisionError("Expected dict 'answers' for Google decisions protocol")
            for name, item in raw_answers.items():
                if not isinstance(item, dict) or name not in q_by_name:
                    continue
                q = q_by_name[name]
                if q.kind == "boolean":
                    if "noul" not in item or item.get("noul") is None:
                        raise DecisionError(f"Boolean answer '{name}' missing 'noul' field")
                    prob = float(item["noul"])
                    conf = float(item.get("confidence", max(prob, 1.0 - prob)))
                    parsed[name] = DecisionAnswer(name=name, kind="boolean", probability=prob, confidence=conf)
                elif q.kind == "choice":
                    choice_val = str(item.get("choice") or "")
                    if not choice_val:
                        raise DecisionError(f"Choice answer '{name}' missing 'choice' field")
                    probs = {str(k): float(v) for k, v in (item.get("probabilities") or {}).items()}
                    parsed[name] = DecisionAnswer(
                        name=name,
                        kind="choice",
                        choice=choice_val,
                        confidence=float(item.get("confidence", 0.0)),
                        probabilities=probs,
                    )
                elif q.kind == "score":
                    if "score" not in item or item.get("score") is None:
                        raise DecisionError(f"Score answer '{name}' missing 'score' field")
                    probs = {str(k): float(v) for k, v in (item.get("probabilities") or {}).items()}
                    parsed[name] = DecisionAnswer(
                        name=name,
                        kind="score",
                        score=float(item["score"]),
                        confidence=float(item.get("confidence", 0.0)),
                        probabilities=probs,
                    )
        else:
            if not isinstance(raw_answers, list):
                raise DecisionError("Expected list 'answers' for OpenAI decisions protocol")
            for idx, item in enumerate(raw_answers):
                if not isinstance(item, dict):
                    continue
                name = str(item.get("name") or (questions[idx].name if idx < len(questions) else ""))
                if name not in q_by_name:
                    continue
                q = q_by_name[name]
                if q.kind == "boolean":
                    raw_prob = item.get("probability", item.get("noul"))
                    if raw_prob is None:
                        raise DecisionError(f"Boolean answer '{name}' missing 'probability' field")
                    prob = float(raw_prob)
                    conf = float(item.get("confidence", max(prob, 1.0 - prob)))
                    parsed[name] = DecisionAnswer(name=name, kind="boolean", probability=prob, confidence=conf)
                elif q.kind == "choice":
                    choice_val = str(item.get("choice") or "")
                    if not choice_val:
                        raise DecisionError(f"Choice answer '{name}' missing 'choice' field")
                    raw_probs = item.get("probabilities") or []
                    probs = (
                        {
                            str(p.get("value")): float(p.get("probability", 0.0))
                            for p in raw_probs
                            if isinstance(p, dict)
                        }
                        if isinstance(raw_probs, list)
                        else {str(k): float(v) for k, v in raw_probs.items()}
                    )
                    parsed[name] = DecisionAnswer(
                        name=name,
                        kind="choice",
                        choice=choice_val,
                        confidence=float(item.get("confidence", 0.0)),
                        probabilities=probs,
                    )
                elif q.kind == "score":
                    if "score" not in item or item.get("score") is None:
                        raise DecisionError(f"Score answer '{name}' missing 'score' field")
                    raw_probs = item.get("probabilities") or []
                    probs = (
                        {
                            str(p.get("value", p.get("label", i))): float(p.get("probability", 0.0))
                            for i, p in enumerate(raw_probs)
                            if isinstance(p, dict)
                        }
                        if isinstance(raw_probs, list)
                        else {str(k): float(v) for k, v in raw_probs.items()}
                    )
                    parsed[name] = DecisionAnswer(
                        name=name,
                        kind="score",
                        score=float(item["score"]),
                        confidence=float(item.get("confidence", 0.0)),
                        probabilities=probs,
                    )

        missing = [q.name for q in questions if q.name not in parsed]
        if missing:
            raise DecisionError(f"Incomplete decisions response; missing answers for: {missing}")

        usage = data.get("usage") if isinstance(data.get("usage"), dict) else {}
        in_tokens = int(
            usage.get("total_input_tokens")
            or usage.get("input_tokens")
            or usage.get("prompt_tokens")
            or est_tokens
        )
        return DecisionBatchResult(
            answers=parsed,
            input_tokens=in_tokens,
            latency_ms=latency_ms,
            model=self._model,
            protocol=self._protocol,
        )

    async def decide(
        self,
        input_data: str | list[dict[str, Any]],
        questions: list[DecisionQuestion],
        *,
        caller: str = "decisions_client",
    ) -> DecisionBatchResult:
        """Execute a single-pass `/v1/decisions` query after verifying zero secret egress."""
        if not questions:
            return DecisionBatchResult(
                answers={},
                input_tokens=0,
                latency_ms=0,
                model=self._model,
                protocol=self._protocol,
            )

        payload = self._build_payload(input_data, questions)
        assert_egress_safe(payload, caller=caller)
        headers: dict[str, str] = {"Content-Type": "application/json"}
        if self._api_key:
            headers["Authorization"] = f"Bearer {self._api_key}"

        text_for_est = input_data if isinstance(input_data, str) else str(len(input_data))
        est_tokens = estimate_tokens([text_for_est, *(q.instructions for q in questions)])
        start = time.monotonic()
        client = self._external_client or _get_shared_async_client(self._base_url, self._timeout)

        try:
            resp = await client.post(f"{self._base_url}/decisions", headers=headers, json=payload)
            resp.raise_for_status()
            data = resp.json()
        except (httpx.HTTPError, ValueError) as exc:
            latency_ms = int((time.monotonic() - start) * 1000)
            record_usage_async(
                caller=caller,
                provider="decisions",
                model=self._model,
                prompt_tokens=est_tokens,
                completion_tokens=0,
                latency_ms=latency_ms,
                success=False,
            )
            status_code = getattr(getattr(exc, "response", None), "status_code", None)
            raise DecisionError(
                f"Decisions API request failed (model={self._model}, status={status_code}): {type(exc).__name__}"
            ) from exc

        latency_ms = int((time.monotonic() - start) * 1000)
        try:
            result = self._parse_response(data, questions, latency_ms=latency_ms, est_tokens=est_tokens)
        except DecisionError:
            usage = data.get("usage") if isinstance(data, dict) and isinstance(data.get("usage"), dict) else {}
            failed_in_tokens = int(
                usage.get("total_input_tokens")
                or usage.get("input_tokens")
                or usage.get("prompt_tokens")
                or est_tokens
            )
            record_usage_async(
                caller=caller,
                provider="decisions",
                model=self._model,
                prompt_tokens=failed_in_tokens,
                completion_tokens=0,
                latency_ms=latency_ms,
                success=False,
            )
            raise
        record_usage_async(
            caller=caller,
            provider="decisions",
            model=self._model,
            prompt_tokens=result.input_tokens,
            completion_tokens=0,
            latency_ms=latency_ms,
            success=True,
        )
        return result
