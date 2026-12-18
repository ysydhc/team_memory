"""Zero-output `/v1/decisions` reranker provider.

Scores up to ``max_candidates`` (up to 1,000) documents in a single shared-input
forward pass using calibrated boolean relevance probabilities, eliminating JSON
generation latency and output-token overhead.
"""

from __future__ import annotations

import logging

from team_memory.reranker.base import RerankerProvider, RerankResult
from team_memory.services.llm.decisions_client import (
    DecisionError,
    DecisionQuestion,
    DecisionsClient,
)
from team_memory.services.llm.egress_guard import SecretEgressForbiddenError

logger = logging.getLogger("team_memory.reranker.decisions")


class DecisionsRerankerProvider(RerankerProvider):
    """Single-pass relevance reranker backed by `/v1/decisions`."""

    def __init__(
        self,
        client: DecisionsClient,
        *,
        top_k: int = 10,
        max_candidates: int = 20,
        max_doc_chars: int = 1500,
        prior_blend_weight: float = 0.15,
    ) -> None:
        self._client = client
        self._top_k = max(1, int(top_k))
        self._max_candidates = max(1, min(1000, int(max_candidates)))
        self._max_doc_chars = max(200, int(max_doc_chars))
        self._prior_blend_weight = max(0.0, min(0.5, float(prior_blend_weight)))

    @property
    def client(self) -> DecisionsClient:
        return self._client

    async def rank(
        self,
        query: str,
        documents: list[str],
        top_k: int | None = None,
        document_metadata: list[dict] | None = None,
    ) -> list[RerankResult]:
        """Rerank documents in one `/v1/decisions` batch request.

        Returns an empty list on blocked/failed requests so SearchPipeline._apply_rerank
        treats reranking as skipped (`reranked=False`) and preserves both the pre-rerank
        order and original retrieval scores for downstream adaptive filtering.
        """
        effective_top_k = top_k or self._top_k
        if not documents:
            return []

        scored_count = min(len(documents), self._max_candidates)
        doc_blocks: list[str] = []
        questions: list[DecisionQuestion] = []

        for idx in range(scored_count):
            doc_text = documents[idx]
            truncated = doc_text[: self._max_doc_chars] if len(doc_text) > self._max_doc_chars else doc_text
            key = f"doc_{idx}"
            doc_blocks.append(f"[{key}]\n{truncated}")
            questions.append(
                DecisionQuestion(
                    name=key,
                    kind="boolean",
                    instructions=(
                        f"候选经验 [{key}] 是否直接有助于解决、排障或回答该查询问题？"
                    ),
                )
            )

        shared_input = f"用户查询:\n{query.strip()}\n\n候选经验列表:\n\n" + "\n\n".join(doc_blocks)

        try:
            batch = await self._client.decide(
                shared_input,
                questions,
                caller="decisions_reranker",
            )
        except SecretEgressForbiddenError as exc:
            logger.warning(
                "Blocked outbound rerank call to protect credentials (%s); keeping original retrieval scores",
                exc,
            )
            return []
        except DecisionError as exc:
            logger.warning("Decisions reranker degraded (%s); keeping original retrieval scores", exc)
            return []
        except Exception as exc:
            logger.warning(
                "Unexpected decisions reranker error (%s); keeping original retrieval scores",
                type(exc).__name__,
            )
            return []

        meta = document_metadata or []
        exact_bonus = {"exact": 0.15, "contains": 0.06}
        w = self._prior_blend_weight
        n_total = max(1, len(documents))

        scored_items: list[tuple[int, float]] = []
        for idx in range(scored_count):
            key = f"doc_{idx}"
            ans = batch.answers.get(key)
            prob = ans.probability if ans is not None else 0.0
            rank_prior = (n_total - idx) / n_total
            blended = (1.0 - w) * prob + w * rank_prior
            em = meta[idx].get("exact_title_match", "") if idx < len(meta) and isinstance(meta[idx], dict) else ""
            blended = min(1.0, blended + exact_bonus.get(em, 0.0))
            scored_items.append((idx, blended))

        scored_items.sort(key=lambda pair: pair[1], reverse=True)

        # Append unscored overflow candidates strictly AFTER all model-scored candidates
        # without re-sorting, assigning monotonically decreasing scores below min_scored.
        if len(documents) > scored_count:
            min_scored = scored_items[-1][1] if scored_items else 0.0
            overflow_count = len(documents) - scored_count
            ceiling = min_scored * 0.5
            for offset, idx in enumerate(range(scored_count, len(documents))):
                ratio = (overflow_count - offset) / (overflow_count + 1)
                scored_items.append((idx, ceiling * ratio))

        return [
            RerankResult(
                index=orig_idx,
                score=round(score, 6),
                text=documents[orig_idx],
            )
            for orig_idx, score in scored_items[:effective_top_k]
        ]
