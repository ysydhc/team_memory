"""Search, cache, vector, retrieval, and page-index configuration."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


class RetrievalConfig(BaseModel):
    """Retrieval configuration."""

    max_tokens: int | None = None
    max_count: int = 20
    trim_strategy: Literal["top_k", "summary"] = "top_k"
    top_k_children: int = 3
    # Reserved for future ranking; MVP hybrid search does not read experiences.avg_rating.
    min_avg_rating: float = Field(
        default=0.0,
        description="Min avg feedback rating filter (0=off). Not used in MVP search yet.",
    )
    rating_weight: float = Field(
        default=0.0,
        description="Rating blend weight. Not used in MVP search yet.",
    )
    summary_model: str | None = Field(
        default=None,
        description="LLM model for summary trim; null = llm.model.",
    )


class PageIndexLiteConfig(BaseModel):
    """PageIndex-Lite configuration (used for Archive long-doc retrieval)."""

    enabled: bool = True
    only_long_docs: bool = True
    min_doc_chars: int = 800
    max_tree_depth: int = 4
    max_nodes_per_doc: int = 40
    max_node_chars: int = 1200
    tree_weight: float = 0.15
    min_node_score: float = 0.01
    include_matched_nodes: bool = True


class SearchConfig(BaseModel):
    """Search pipeline configuration."""

    mode: Literal["hybrid", "vector", "fts"] = "hybrid"
    rrf_k: int = 60
    vector_weight: float = 0.7
    fts_weight: float = 0.3
    adaptive_filter: bool = True
    score_gap_threshold: float = 0.15
    min_confidence_ratio: float = 0.6
    adaptive_min_keep: int = 3
    short_query_max_chars: int = 20
    min_similarity_short: float = 0.45
    query_expansion_enabled: bool = False
    query_expansion_timeout_seconds: float = 3.0
    query_expansion_mode: Literal["fallback", "always"] = Field(
        default="fallback",
        description="LLM query expansion mode: 'fallback' (only when 1st pass has low count/similarity) or 'always'.",
    )
    query_expansion_fallback_min_results: int = Field(
        default=3,
        description="Minimum 1st-pass candidates required to skip fallback LLM query expansion.",
    )
    query_expansion_fallback_min_similarity: float = Field(
        default=0.65,
        description="Minimum 1st-pass top-1 similarity required to skip fallback LLM query expansion.",
    )
    embedding_timeout_seconds: float = Field(
        default=3.8,
        description="Hard timeout in seconds for a single query embedding call before degrading to FTS+Graph.",
    )
    sibling_projects: dict[str, list[str]] = Field(
        default_factory=dict,
        description="Explicit cross-project sibling map (e.g. {'mobile_sdk_ios': ['mobile_sdk_android']}).",
    )
    auto_platform_siblings: bool = Field(
        default=True,
        description="Automatically pair <stem>_android <-> <stem>_ios sibling projects during fallback recall.",
    )

    # Popularity boost (反哺排序)
    popularity_enabled: bool = Field(
        default=True,
        description="Enable popularity-based score boost using recall_count/used_count.",
    )
    popularity_recall_weight: float = Field(
        default=0.02,
        description="Weight for recall_count in popularity score (α). Recall is frequent but weak signal.",
    )
    popularity_used_weight: float = Field(
        default=0.1,
        description="Weight for used_count in popularity score (β). Used is rare but strong signal.",
    )
    popularity_decay_lambda: float = Field(
        default=0.05,
        description="Time decay coefficient (λ). exp(-λ×days). ~14-day half-life at 0.05.",
    )
    popularity_age_floor_ratio: float = Field(
        default=0.3,
        description="Floor ratio for age decay: effective_age = max(days(updated_at), days(created_at)×ratio).",
    )
    popularity_scale: float = Field(
        default=0.3,
        description="Overall scale factor (γ) for popularity boost. Prevents popularity from overwhelming relevance.",
    )
    enable_graph: bool = Field(
        default=True,
        description="Enable 2-hop entity-graph PPR retrieval and RRF4 fusion.",
    )
    enable_topic: bool = Field(
        default=True,
        description="Enable topic-cluster auxiliary retrieval in hybrid mode.",
    )
    enable_exact_boost: bool = Field(
        default=True,
        description="Enable exact token/tag match boost after RRF fusion.",
    )
    adaptive_ranking: bool = Field(
        default=True,
        description="Enable intent-adaptive RRF/graph/recency rank profiles based on query intent.",
    )
    epistemic_staleness_ranking: bool = Field(
        default=True,
        description="Enable epistemic tier & staleness calibration after adaptive filtering.",
    )
    crag_low_confidence_threshold: float = Field(
        default=0.58,
        description="Top-1 similarity floor for multi-signal CRAG low_confidence tagging.",
    )
    crag_verifier_enabled: bool = Field(
        default=False,
        description="Enable optional lightweight LLM verifier for borderline low-confidence candidates.",
    )
    crag_verifier_timeout_seconds: float = Field(
        default=1.5,
        description="Strict timeout in seconds for optional CRAG lightweight verifier.",
    )
    binary_quantize_index: bool = Field(
        default=True,
        description="Use pgvector binary_quantize HNSW expression index with two-stage exact cosine reranking.",
    )
    binary_quantize_oversample: int = Field(
        default=10,
        ge=1,
        description="Stage-1 candidate oversampling multiplier for binary-quantized HNSW search.",
    )


class CacheConfig(BaseModel):
    """Query result caching configuration."""

    enabled: bool = True
    backend: Literal["memory", "redis"] = "memory"
    redis_url: str = "redis://localhost:6379/0"
    ttl_seconds: int = 300
    max_size: int = 100
    embedding_cache_size: int = 200


class VectorConfig(BaseModel):
    """Vector index configuration."""

    index_type: Literal["ivfflat", "hnsw"] = "ivfflat"
    hnsw_m: int = 16
    hnsw_ef_construction: int = 200
    hnsw_ef_search: int = 100
