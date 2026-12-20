"""Factory function to create an EmbeddingProvider from configuration."""

from __future__ import annotations

import logging
import os

from team_memory.config import Settings
from team_memory.embedding.base import EmbeddingProvider

logger = logging.getLogger("team_memory.embedding.factory")

_TRUTHY_ENV_VALUES = frozenset({"1", "true", "yes", "on"})


def _is_local_fallback_allowed(cfg: object) -> bool:
    """Return True only when local SentenceTransformers fallback is explicitly enabled."""
    if getattr(cfg, "allow_local_fallback", False) is True:
        return True
    env_val = os.environ.get("TEAM_MEMORY_ALLOW_LOCAL_EMBEDDING_FALLBACK", "")
    return env_val.strip().lower() in _TRUTHY_ENV_VALUES


def create_embedding_provider(settings: Settings) -> EmbeddingProvider:
    """Create the configured embedding provider with safe remote degradation.

    Remote fallback chain: configured provider -> Ollama -> OpenAI -> generic.
    Heavy local BAAI/bge-m3 (~2GB RSS) is only loaded when ``provider == 'local'``
    or when ``embedding.allow_local_fallback=True`` /
    ``TEAM_MEMORY_ALLOW_LOCAL_EMBEDDING_FALLBACK=1`` is explicitly set.
    """
    cfg = settings.embedding
    provider = cfg.provider

    def _try_openai() -> EmbeddingProvider | None:
        api_key = cfg.openai.resolved_api_key or os.environ.get("OPENAI_API_KEY", "")
        if api_key:
            from team_memory.embedding.openai_provider import OpenAIEmbedding

            kwargs = {
                "api_key": api_key,
                "model": cfg.openai.model,
                "dim": cfg.openai.dimension,
            }
            if cfg.openai.base_url:
                kwargs["base_url"] = cfg.openai.base_url

            return OpenAIEmbedding(**kwargs)
        return None

    def _try_generic() -> EmbeddingProvider | None:
        api_key = cfg.generic.api_key or os.environ.get("EMBEDDING_API_KEY", "")
        if api_key or cfg.generic.base_url != "http://localhost:8080/v1":
            from team_memory.embedding.generic_provider import GenericEmbedding

            return GenericEmbedding(
                base_url=cfg.generic.base_url,
                api_key=api_key,
                model=cfg.generic.model,
                dim=cfg.generic.dimension,
            )
        return None

    def _try_local() -> EmbeddingProvider | None:
        try:
            from team_memory.embedding.local_provider import LocalEmbedding

            return LocalEmbedding(
                model_name=cfg.local.model_name,
                device=cfg.local.device,
                dim=cfg.local.dimension,
            )
        except Exception:
            return None

    def _make_ollama(ollama_cfg: object) -> EmbeddingProvider | None:
        try:
            from team_memory.embedding.ollama_provider import OllamaEmbedding  # type: ignore[import]

            sub_cfg = getattr(ollama_cfg, "ollama", None) or ollama_cfg
            return OllamaEmbedding(
                model=getattr(sub_cfg, "model", "qwen3-embedding:0.6b"),
                dim=getattr(sub_cfg, "dimension", 1024),
                base_url=getattr(sub_cfg, "base_url", "http://localhost:11434"),
            )
        except Exception:
            return None

    factories = {
        "ollama": lambda: _make_ollama(cfg),
        "openai": _try_openai,
        "generic": _try_generic,
        "local": _try_local,
    }

    if provider not in factories:
        raise ValueError(
            f"Unknown embedding provider '{provider}'. "
            f"Must be one of: {list(factories.keys())}. "
            f"Set embedding.provider in config.development.yaml."
        )
    result = factories[provider]()
    if result is not None:
        logger.info("Embedding provider: %s (configured)", provider)
        return result

    allow_local_fallback = _is_local_fallback_allowed(cfg)
    logger.warning("Configured embedding provider '%s' unavailable, trying fallbacks...", provider)
    fallback_order = (
        ["ollama", "openai", "generic", "local"]
        if allow_local_fallback
        else ["ollama", "openai", "generic"]
    )
    for fb in fallback_order:
        if fb == provider:
            continue
        result = factories[fb]()
        if result is not None:
            logger.warning("Embedding provider degraded to: %s", fb)
            return result

    if provider != "local" and not allow_local_fallback:
        raise RuntimeError(
            f"No remote embedding provider available (configured='{provider}'; automatic fallback to local "
            "SentenceTransformers is disabled by default to prevent ~2GB RAM residency). "
            "Start Ollama, set OPENAI_API_KEY / SILICONFLOW_API_KEY, or explicitly opt in via "
            "embedding.allow_local_fallback=true or TEAM_MEMORY_ALLOW_LOCAL_EMBEDDING_FALLBACK=1 "
            "(or set embedding.provider='local')."
        )

    raise RuntimeError(
        "No embedding provider available. Install sentence-transformers, start Ollama, or set OPENAI_API_KEY."
    )
