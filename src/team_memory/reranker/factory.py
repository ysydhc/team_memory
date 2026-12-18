"""Factory function to create a RerankerProvider based on configuration.

Reads the reranker config section and instantiates the appropriate provider.
Falls back to NoopRerankerProvider if configuration is invalid.
"""

from __future__ import annotations

import logging

from team_memory.config import LLMConfig, RerankerConfig
from team_memory.reranker.base import RerankerProvider
from team_memory.reranker.noop_provider import NoopRerankerProvider

logger = logging.getLogger("team_memory.reranker.factory")


def create_reranker(
    reranker_config: RerankerConfig,
    llm_config: LLMConfig | None = None,
) -> RerankerProvider:
    """Create a RerankerProvider instance from configuration.

    Args:
        reranker_config: Reranker configuration section.
        llm_config: Global LLM config (for ollama_llm provider fallback values).

    Returns:
        A RerankerProvider instance ready to use.
    """
    provider = reranker_config.provider

    if provider == "none":
        logger.info("Reranker: disabled (provider=none)")
        return NoopRerankerProvider()

    if provider in ("decisions", "auto", "ollama_llm"):
        import os

        from team_memory.services.llm.decisions_client import (
            DecisionsClient,
            infer_model_backend,
            is_decision_model,
        )

        dec_cfg = reranker_config.decisions
        chat_cfg = reranker_config.ollama_llm

        prefer_decisions_cfg = True
        if provider == "decisions":
            candidate_model = (
                dec_cfg.model
                or (
                    llm_config.model
                    if (llm_config and is_decision_model(llm_config.model))
                    else None
                )
                or (llm_config.model if llm_config and llm_config.model else None)
                or "gemini-decision-2"
            )
            use_decisions = is_decision_model(candidate_model, protocol=dec_cfg.protocol)
            if not use_decisions and dec_cfg.protocol == "auto":
                logger.info(
                    "Reranker: configured model '%s' is a standard chat model; routing to chat reranker",
                    candidate_model,
                )
        elif provider == "auto":
            if dec_cfg.model:
                candidate_model = dec_cfg.model
                prefer_decisions_cfg = True
            elif chat_cfg.model:
                candidate_model = chat_cfg.model
                prefer_decisions_cfg = False
            else:
                candidate_model = (llm_config.model if llm_config and llm_config.model else "") or "gemini-decision-2"
                prefer_decisions_cfg = True
            use_decisions = is_decision_model(candidate_model, protocol=dec_cfg.protocol)
        else:
            # provider == "ollama_llm": inspect configured model; if user configured a
            # `/v1/decisions` model (e.g. *-decision-2 or *-luna-decisions), route to
            # DecisionsRerankerProvider instead of failing with HTTP 400 on /chat/completions.
            candidate_model = chat_cfg.model or (
                llm_config.model if llm_config and llm_config.model else "gpt-oss:120b-cloud"
            )
            prefer_decisions_cfg = False
            use_decisions = is_decision_model(candidate_model, protocol="auto")

        llm_env_name = getattr(llm_config, "api_key_env", "") if llm_config else ""
        resolved_api_key = (
            dec_cfg.api_key
            or (os.environ.get(dec_cfg.api_key_env, "") if dec_cfg.api_key_env else "")
            or (llm_config.api_key if llm_config else "")
            or (os.environ.get(llm_env_name, "") if llm_env_name else "")
        )
        resolved_base = (
            (dec_cfg.base_url or chat_cfg.base_url)
            if prefer_decisions_cfg
            else (chat_cfg.base_url or dec_cfg.base_url)
        ) or (llm_config.base_url if llm_config and llm_config.base_url else None)
        effective_top_k = dec_cfg.top_k if prefer_decisions_cfg else chat_cfg.top_k

        if use_decisions:
            from team_memory.reranker.decisions_provider import DecisionsRerankerProvider

            protocol = dec_cfg.protocol if provider in ("decisions", "auto") else "auto"
            client = DecisionsClient.from_configs(
                model=candidate_model,
                base_url=resolved_base,
                api_key=resolved_api_key,
                api_key_env=dec_cfg.api_key_env,
                protocol=protocol,
                timeout=dec_cfg.timeout_seconds,
                llm_config=llm_config,
            )
            backend = infer_model_backend(client.model, protocol=protocol)
            logger.info(
                "Reranker: decisions (model=%s, backend=%s, top_k=%d, max_candidates=%d)",
                client.model,
                backend,
                effective_top_k,
                dec_cfg.max_candidates,
            )
            return DecisionsRerankerProvider(
                client=client,
                top_k=effective_top_k,
                max_candidates=dec_cfg.max_candidates,
                max_doc_chars=min(2000, reranker_config.max_document_chars),
                prior_blend_weight=dec_cfg.prior_blend_weight,
            )

        from team_memory.reranker.ollama_llm_provider import (
            OllamaLLMRerankerProvider,
        )

        base_url = resolved_base or "http://localhost:11434"

        logger.info(
            "Reranker: ollama_llm (model=%s, base_url=%s, top_k=%d)",
            candidate_model,
            base_url,
            effective_top_k,
        )
        return OllamaLLMRerankerProvider(
            model=candidate_model,
            base_url=base_url,
            top_k=effective_top_k,
            batch_size=chat_cfg.batch_size,
            prompt_template=chat_cfg.prompt_template,
            api_key=resolved_api_key,
        )

    if provider == "cross_encoder":
        from team_memory.reranker.cross_encoder_provider import (
            CrossEncoderRerankerProvider,
        )

        cfg = reranker_config.cross_encoder
        logger.info(
            "Reranker: cross_encoder (model=%s, device=%s, timeout=%.2fs)",
            cfg.model_name,
            cfg.device,
            cfg.timeout_seconds,
        )
        return CrossEncoderRerankerProvider(
            model_name=cfg.model_name,
            device=cfg.device,
            top_k=cfg.top_k,
            timeout_seconds=cfg.timeout_seconds,
        )

    if provider == "jina":
        from team_memory.reranker.jina_provider import JinaRerankerProvider

        cfg = reranker_config.jina
        logger.info("Reranker: jina (model=%s)", cfg.model)
        return JinaRerankerProvider(
            api_key=cfg.api_key,
            model=cfg.model,
            top_k=cfg.top_k,
        )

    logger.warning("Unknown reranker provider '%s', falling back to noop", provider)
    return NoopRerankerProvider()
