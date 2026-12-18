"""Reranker provider configuration (search pipeline server-side reranking)."""

from __future__ import annotations

import hashlib
from typing import Any, Literal

from pydantic import BaseModel, Field


class RerankerOllamaLLMConfig(BaseModel):
    """Ollama / OpenAI-compatible chat reranker."""

    model: str | None = None
    base_url: str | None = None
    top_k: int = 10
    batch_size: int = 5
    prompt_template: str | None = None


class RerankerCrossEncoderConfig(BaseModel):
    """Local cross-encoder (sentence-transformers)."""

    model_name: str = "cross-encoder/ms-marco-MiniLM-L6-v2"
    device: str = Field(
        default="auto",
        description="Device: 'auto' (prefers mps, then cuda, then cpu), 'mps', 'cuda', or 'cpu'.",
    )
    top_k: int = 10
    timeout_seconds: float = Field(
        default=3.0,
        gt=0.0,
        description="Strict inference timeout (seconds) before graceful fallback to original order.",
    )


class RerankerJinaConfig(BaseModel):
    """Jina Rerank API."""

    api_key: str = ""
    model: str = "jina-reranker-v2-base-multilingual"
    top_k: int = 10


class RerankerDecisionsConfig(BaseModel):
    """Zero-output `/v1/decisions` reranker configuration."""

    model: str | None = None
    base_url: str | None = None
    api_key_env: str = "GATEWAY_API_KEY"
    api_key: str = ""
    protocol: Literal["auto", "google", "openai"] = "auto"
    top_k: int = 10
    max_candidates: int = Field(
        default=20,
        ge=1,
        le=1000,
        description="Max candidates scored in a single shared-input `/v1/decisions` pass.",
    )
    timeout_seconds: float = Field(default=6.0, gt=0.0)
    prior_blend_weight: float = Field(default=0.15, ge=0.0, le=0.5)


class RerankerConfig(BaseModel):
    """Top-level reranker section (see team_memory.reranker.factory)."""

    provider: Literal["none", "auto", "decisions", "ollama_llm", "cross_encoder", "jina"] = "none"
    trigger_mode: Literal["always", "smart_gate"] = Field(
        default="smart_gate",
        description="When 'smart_gate', skips cloud rerank on clear exact-identifier winners.",
    )
    max_document_chars: int = Field(
        default=8000,
        description="Max chars per document text sent to the reranker (title+problem+solution).",
    )
    decisions: RerankerDecisionsConfig = Field(default_factory=RerankerDecisionsConfig)
    ollama_llm: RerankerOllamaLLMConfig = Field(default_factory=RerankerOllamaLLMConfig)
    cross_encoder: RerankerCrossEncoderConfig = Field(default_factory=RerankerCrossEncoderConfig)
    jina: RerankerJinaConfig = Field(default_factory=RerankerJinaConfig)

    def cache_signature(self, llm_config: Any = None) -> str:
        """Stable short string for search cache keys (provider + meaningful params).

        Excludes secrets (e.g. Jina/Decisions api_key); includes effective model,
        base_url, top_k, max_document_chars, and trigger_mode across routed backends.
        """
        if self.provider == "none":
            return "none"
        mode_tag = f"|{self.trigger_mode}|{self.max_document_chars}"
        llm_model = getattr(llm_config, "model", "") if llm_config is not None else ""
        llm_base = getattr(llm_config, "base_url", "") if llm_config is not None else ""
        if self.provider in ("decisions", "auto", "ollama_llm"):
            d = self.decisions
            o = self.ollama_llm
            raw = (
                f"{self.provider}"
                f"|dec:{d.model or ''}:{d.base_url or ''}:{d.protocol}"
                f":{d.top_k}:{d.max_candidates}:{d.prior_blend_weight}"
                f"|chat:{o.model or ''}:{o.base_url or ''}:{o.top_k}:{o.batch_size}:{o.prompt_template or ''}"
                f"|llm:{llm_model or ''}:{llm_base or ''}"
                f"{mode_tag}"
            )
            return f"{self.provider}:" + hashlib.sha256(raw.encode()).hexdigest()[:16]
        if self.provider == "cross_encoder":
            c = self.cross_encoder
            raw = f"cross_encoder|{c.model_name}|{c.device}|{c.top_k}{mode_tag}"
            return "ce:" + hashlib.sha256(raw.encode()).hexdigest()[:16]
        if self.provider == "jina":
            c = self.jina
            raw = f"jina|{c.model}|{c.top_k}{mode_tag}"
            return "jina:" + hashlib.sha256(raw.encode()).hexdigest()[:16]
        return "unknown"
