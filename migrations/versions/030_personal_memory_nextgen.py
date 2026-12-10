"""Upgrade personal_memories for counterbalance/dynamic profiles, evidence count, and decay anchor.

Revision ID: 030_personal_memory_nextgen
Revises: 029_llm_usage_logs

Changes:
  1. Widen profile_kind to VARCHAR(24) and allow ('static', 'dynamic', 'counterbalance')
  2. Add evidence_count INTEGER NOT NULL DEFAULT 1
  3. Add last_hit_at TIMESTAMPTZ NULL and backfill from COALESCE(updated_at, created_at)
  4. Add composite index (tenant_id, user_id, profile_kind, priority)
"""

from __future__ import annotations

import sqlalchemy as sa
from alembic import op

revision = "030_personal_memory_nextgen"
down_revision = "029_llm_usage_logs"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.execute(
        "ALTER TABLE personal_memories DROP CONSTRAINT IF EXISTS ck_personal_memories_profile_kind"
    )
    op.alter_column(
        "personal_memories",
        "profile_kind",
        existing_type=sa.String(16),
        type_=sa.String(24),
        nullable=False,
        existing_server_default="static",
    )
    op.create_check_constraint(
        "ck_personal_memories_profile_kind",
        "personal_memories",
        sa.text(
            "(profile_kind)::text = ANY ("
            "ARRAY['static'::text, 'dynamic'::text, 'counterbalance'::text])"
        ),
    )
    op.add_column(
        "personal_memories",
        sa.Column("evidence_count", sa.Integer(), nullable=False, server_default="1"),
    )
    op.add_column(
        "personal_memories",
        sa.Column("last_hit_at", sa.DateTime(timezone=True), nullable=True),
    )
    op.execute(
        "UPDATE personal_memories "
        "SET last_hit_at = COALESCE(updated_at, created_at) "
        "WHERE last_hit_at IS NULL"
    )
    op.create_index(
        "ix_personal_memories_tenant_user_kind_prio",
        "personal_memories",
        ["tenant_id", "user_id", "profile_kind", "priority"],
    )


def downgrade() -> None:
    op.drop_index(
        "ix_personal_memories_tenant_user_kind_prio",
        table_name="personal_memories",
    )
    op.drop_column("personal_memories", "last_hit_at")
    op.drop_column("personal_memories", "evidence_count")
    op.execute(
        "UPDATE personal_memories SET profile_kind = 'static' "
        "WHERE profile_kind NOT IN ('static', 'dynamic')"
    )
    op.execute(
        "ALTER TABLE personal_memories DROP CONSTRAINT IF EXISTS ck_personal_memories_profile_kind"
    )
    op.alter_column(
        "personal_memories",
        "profile_kind",
        existing_type=sa.String(24),
        type_=sa.String(16),
        nullable=False,
        existing_server_default="static",
    )
    op.create_check_constraint(
        "ck_personal_memories_profile_kind",
        "personal_memories",
        sa.text("(profile_kind)::text = ANY (ARRAY['static'::text, 'dynamic'::text])"),
    )
