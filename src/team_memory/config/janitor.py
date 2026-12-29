"""Janitor service configuration."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class JanitorConfig:
    """Configuration for the memory janitor service.

    Controls automated cleanup and quality management operations:
    - Quality score decay over time
    - Outdated experience cleanup
    - Soft-deleted record purging
    - Draft expiration
    - Personal memory pruning
    """

    enabled: bool = True
    """Whether janitor operations are enabled."""

    interval_hours: int = 24
    """Hours between scheduled janitor runs."""

    protection_period_days: int = 10
    """Days to protect new experiences from quality decay."""

    decay_per_day: float = 1.0
    """Quality score decay per day for scores >= 50."""

    decay_per_day_low: float = 0.5
    """Quality score decay per day for scores < 50."""

    decay_low_threshold: float = 50.0
    """Score threshold below which slow decay applies."""

    outdated_threshold: float = 0.0
    """Quality score threshold for marking experiences as outdated."""

    auto_soft_delete_outdated: bool = True
    """Whether to automatically soft-delete outdated experiences."""

    stale_prune_days: int = 30
    """Days after which unreferenced (0 recall, 0 use) Bronze/Outdated experiences are soft-deleted."""

    purge_soft_deleted_days: int = 30
    """Days after which soft-deleted experiences are permanently purged."""

    draft_expiry_days: int = 30
    """Days after which draft experiences expire and are soft-deleted."""

    personal_memory_retention_days: int = 90
    """Days to retain dynamic personal memory entries."""

    promotion_enabled: bool = True
    """Whether L2→L3 auto-promotion is enabled."""

    promotion_use_count_threshold: int = 3
    """recall_count reaching this value triggers promotion."""

    promotion_require_used: bool = False
    """When True, promotion strictly requires used_count >= promotion_use_count_threshold."""

    promotion_group_key_threshold: int = 5
    """Same group_key reaching this count triggers promotion."""

    dedup_enabled: bool = True
    """Whether automatic dedup of experiences and search_logs is enabled / 是否启用自动去重."""

    tier_gold: float = 120.0
    """Quality score threshold for Gold tier."""

    tier_silver: float = 60.0
    """Quality score threshold for Silver tier."""

    tier_bronze: float = 20.0
    """Quality score threshold for Bronze tier."""

    promotion_output_dirs: dict[str, str] = field(default_factory=dict)
    """project → Obsidian output directory mapping for promoted Markdown files."""

    response_buffer_retention_days: int = 14
    """Hard TTL (days) for PostgreSQL response_buffer rows regardless of evaluation state."""

    response_buffer_evaluated_retention_days: int = 7
    """Retention days for already-evaluated PostgreSQL response_buffer rows."""

    background_tasks_retention_days: int = 14
    """Retention days for completed/failed PostgreSQL background_tasks rows."""

    deprecated_background_task_types: list[str] = field(default_factory=lambda: ["graphiti_ingest"])
    """Deprecated background_tasks.task_type values purged regardless of status."""

    llm_usage_logs_retention_days: int = 90
    """TTL (days) for llm_usage_logs rows before automatic janitor cleanup."""

    archive_draft_promote_days: int = 7
    """Days after which complete archive drafts (>= min solution chars) auto-promote to published."""

    archive_draft_purge_days: int = 14
    """Hard TTL (days) for incomplete/stub archive drafts."""

    archive_draft_min_solution_chars: int = 120
    """Minimum solution_doc character length for an archive draft to qualify for auto-promotion."""

    embedding_backfill_enabled: bool = True
    """Whether Janitor automatically backfills missing embeddings for experiences and archives."""

    embedding_backfill_batch_limit: int = 20
    """Maximum rows per table (experiences / archives) backfilled per janitor pass."""

    embedding_backfill_interval_minutes: int = 15
    """Periodic interval (minutes) for lightweight missing-embedding sweep in JanitorScheduler."""
