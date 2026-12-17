"""LLM and extraction configuration."""

from __future__ import annotations

import os

from pydantic import BaseModel, Field

PUBLIC_DEFAULT_LLM_BASE_URL = "https://api.openai.com/v1"
PUBLIC_DEFAULT_LLM_MODEL = "gpt-4o-mini"
PUBLIC_DEFAULT_FALLBACK_LLM_MODEL = "gpt-4o"


def resolve_default_llm_base_url(
    *env_keys: str,
    fallback: str = PUBLIC_DEFAULT_LLM_BASE_URL,
) -> str:
    """Resolve OpenAI-compatible LLM gateway base URL from environment or public fallback."""
    candidates = (
        *env_keys,
        "GATEWAY_BASE_URL",
        "TM_LLM_BASE_URL",
        "TEAM_MEMORY_LLM__BASE_URL",
        "OPENAI_BASE_URL",
    )
    for key in candidates:
        if not key:
            continue
        val = os.environ.get(key, "").strip()
        if val:
            return val
    return fallback


def resolve_default_llm_model(
    *env_keys: str,
    fallback: str = PUBLIC_DEFAULT_LLM_MODEL,
) -> str:
    """Resolve primary LLM model name from environment or public fallback."""
    candidates = (
        *env_keys,
        "TM_LLM_MODEL",
        "TEAM_MEMORY_LLM__MODEL",
        "FAITHFULNESS_LLM_MODEL",
        "OPENAI_MODEL",
    )
    for key in candidates:
        if not key:
            continue
        val = os.environ.get(key, "").strip()
        if val:
            return val
    return fallback


def resolve_default_fallback_llm_model(
    *env_keys: str,
    fallback: str = PUBLIC_DEFAULT_FALLBACK_LLM_MODEL,
) -> str:
    """Resolve fallback/meta LLM model name from environment or public fallback."""
    candidates = (
        *env_keys,
        "TM_FALLBACK_LLM_MODEL",
        "ARENA_META_MODEL",
    )
    for key in candidates:
        if not key:
            continue
        val = os.environ.get(key, "").strip()
        if val:
            return val
    return fallback


class LLMConfig(BaseModel):
    """LLM configuration for document parsing and other AI tasks."""

    provider: str = ""  # openai | generic | ollama (must be configured)
    model: str = ""
    base_url: str = ""
    api_key: str = ""
    prompt_dir: str | None = None
    monthly_budget: float = 0.0


class EntityExtractionConfig(BaseModel):
    """Entity extraction LLM configuration (separate from main LLM)."""

    enabled: bool = True
    model: str = Field(default_factory=resolve_default_llm_model)
    base_url: str = Field(default_factory=resolve_default_llm_base_url)
    api_key_env: str = "GATEWAY_API_KEY"
    timeout: int = 30
    max_concurrent: int = 3


class ExtractionConfig(BaseModel):
    """Experience extraction quality gate and retry configuration."""

    quality_gate: int = 2
    max_retries: int = 1
    few_shot_examples: str | None = None
