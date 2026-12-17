"""SQLAlchemy ORM models for team_memory (MVP)."""

from __future__ import annotations

import uuid
from datetime import datetime, timezone

from pgvector.sqlalchemy import Vector
from sqlalchemy import (
    JSON,
    Boolean,
    DateTime,
    Float,
    ForeignKey,
    Integer,
    String,
    Text,
    UniqueConstraint,
)
from sqlalchemy.dialects.postgresql import ARRAY, JSONB, TSVECTOR, UUID
from sqlalchemy.ext.compiler import compiles
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship

from team_memory.storage.tenant_context import get_current_tenant_id


@compiles(UUID, "sqlite")
def _compile_pg_uuid_for_sqlite(type_: UUID, compiler: object, **kw: object) -> str:
    """Compile PostgreSQL UUID as CHAR(32) on SQLite to avoid NUMERIC affinity coercing all-digit UUIDs to float."""
    return "CHAR(32)"


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


# Embedding vector dimension — matches the database schema.
# Updated from 768 (nomic-embed-text) to 1024 (qwen3-embedding:0.6b).
DB_VECTOR_DIM: int = 4096


class Base(DeclarativeBase):
    """Base class for all ORM models."""

    pass


# ============================================================
# Multi-Tenant Core Models (Tenant & TenantMember)
# ============================================================


class Tenant(Base):
    """Organization / workspace tenant for hard data isolation."""

    __tablename__ = "tenants"

    id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    slug: Mapped[str] = mapped_column(String(100), nullable=False, unique=True)
    name: Mapped[str] = mapped_column(String(200), nullable=False)
    settings_json: Mapped[dict] = mapped_column(JSONB, nullable=False, default=dict)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, default=_utcnow)

    members: Mapped[list["TenantMember"]] = relationship(
        back_populates="tenant", cascade="all, delete-orphan"
    )

    def to_dict(self) -> dict:
        return {
            "id": str(self.id),
            "slug": self.slug,
            "name": self.name,
            "settings_json": self.settings_json or {},
            "created_at": self.created_at.isoformat() if self.created_at else None,
        }


class TenantMember(Base):
    """User membership and role within a tenant."""

    __tablename__ = "tenant_members"

    id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    tenant_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        ForeignKey("tenants.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    user_id: Mapped[str] = mapped_column(String(100), nullable=False, index=True)
    role: Mapped[str] = mapped_column(
        String(20), nullable=False, default="member", server_default="member"
    )  # admin | member | viewer
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, default=_utcnow)

    tenant: Mapped[Tenant] = relationship(back_populates="members")

    __table_args__ = (
        UniqueConstraint("tenant_id", "user_id", name="uq_tenant_members_tenant_user"),
    )

    def to_dict(self) -> dict:
        return {
            "id": str(self.id),
            "tenant_id": str(self.tenant_id),
            "user_id": self.user_id,
            "role": self.role,
            "created_at": self.created_at.isoformat() if self.created_at else None,
        }


# ============================================================
# Experience (core entity)
# ============================================================


class Experience(Base):
    """Team experience record — structured knowledge unit."""

    __tablename__ = "experiences"

    id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    tenant_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        ForeignKey("tenants.id", ondelete="CASCADE"),
        nullable=False,
        default=get_current_tenant_id,
        index=True,
    )
    # Parent-child hierarchy: NULL = root/standalone, UUID = child of parent
    parent_id: Mapped[uuid.UUID | None] = mapped_column(
        UUID(as_uuid=True),
        ForeignKey("experiences.id", ondelete="CASCADE"),
        nullable=True,
        index=True,
    )
    title: Mapped[str] = mapped_column(String(500), nullable=False)
    description: Mapped[str] = mapped_column(Text, nullable=False)  # = problem
    solution: Mapped[str | None] = mapped_column(Text, nullable=True)
    tags: Mapped[list[str] | None] = mapped_column(ARRAY(String), default=list)

    # Auto-grouping key: experiences with the same group_key share a parent
    group_key: Mapped[str | None] = mapped_column(String(200), nullable=True, index=True)

    # Type label (free-form, no schema binding)
    experience_type: Mapped[str] = mapped_column(
        String(30), default="general", nullable=False, server_default="general"
    )

    # Vector embedding (DB_VECTOR_DIM dims, matches qwen3-embedding-8b)
    embedding = mapped_column(Vector(DB_VECTOR_DIM), nullable=True)

    # Full-text search (populated via trigger in DB migration)
    fts = mapped_column(TSVECTOR, nullable=True)

    # Source tracking
    source: Mapped[str] = mapped_column(String(50), default="manual")

    # Owner
    created_by: Mapped[str] = mapped_column(String(100), nullable=False)

    # Project isolation
    project: Mapped[str] = mapped_column(String(100), default="default", nullable=False, server_default="default")

    # Visibility & status
    visibility: Mapped[str] = mapped_column(
        String(20), default="project", nullable=False, server_default="project"
    )  # private, project, global
    exp_status: Mapped[str] = mapped_column(
        String(20), default="draft", nullable=False, server_default="draft"
    )  # draft, published, promoted

    # Quality scoring and management
    quality_score: Mapped[float] = mapped_column(Float, default=100.0, nullable=False, server_default="100.0")
    quality_tier: Mapped[str] = mapped_column(String(20), default="Silver", nullable=False, server_default="Silver")
    last_scored_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow)
    is_pinned: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False, server_default="false")

    # Soft delete
    is_deleted: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    deleted_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)

    # Recall counter (incremented when experience appears in search results)
    recall_count: Mapped[int] = mapped_column(Integer, default=0)
    # Used counter (incremented when agent actually references the experience)
    used_count: Mapped[int] = mapped_column(Integer, default=0, nullable=False, server_default="0")
    # Negative feedback counter (incremented when rating <= 2)
    negative_feedback_count: Mapped[int] = mapped_column(Integer, default=0, nullable=False, server_default="0")
    # Implicit feedback counters (populated by background faithfulness/adoption judge, weighted 0.5x)
    implicit_positive_count: Mapped[int] = mapped_column(Integer, default=0, nullable=False, server_default="0")
    implicit_negative_count: Mapped[int] = mapped_column(Integer, default=0, nullable=False, server_default="0")

    # Bi-temporal validity & lifecycle
    valid_from: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), default=_utcnow, nullable=True)
    valid_until: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True, index=True)
    superseded_by_id: Mapped[uuid.UUID | None] = mapped_column(
        UUID(as_uuid=True),
        ForeignKey("experiences.id", ondelete="SET NULL"),
        nullable=True,
    )
    last_verified_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    mutation_history: Mapped[list | None] = mapped_column(JSONB, nullable=True, default=list)

    # Accuracy 4-defenses: epistemic trust tier & code-grounded staleness tracking
    epistemic_tier: Mapped[str] = mapped_column(
        String(20), default="auto_extract", nullable=False, server_default="auto_extract"
    )  # verified | tool_grounded | auto_extract
    evidence_anchors: Mapped[dict | None] = mapped_column(
        JSONB, nullable=False, default=dict, server_default="{}"
    )
    staleness_status: Mapped[str] = mapped_column(
        String(20), default="fresh", nullable=False, server_default="fresh"
    )  # fresh | possibly_stale | stale

    # Timestamps
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow, onupdate=_utcnow)

    # Relationships
    feedbacks: Mapped[list[ExperienceFeedback]] = relationship(
        back_populates="experience", cascade="all, delete-orphan"
    )
    children: Mapped[list[Experience]] = relationship(
        back_populates="parent",
        cascade="all, delete-orphan",
        foreign_keys="Experience.parent_id",
    )
    parent: Mapped[Experience | None] = relationship(
        back_populates="children",
        remote_side=[id],
        foreign_keys="Experience.parent_id",
    )

    def to_dict(self, include_children: bool = False) -> dict:
        """Convert to a dictionary suitable for MCP tool responses."""
        d = {
            "id": str(self.id),
            "parent_id": str(self.parent_id) if self.parent_id else None,
            "title": self.title,
            "description": self.description,
            "solution": self.solution,
            "tags": self.tags or [],
            "group_key": self.group_key,
            "experience_type": self.experience_type or "general",
            "source": self.source,
            "created_by": self.created_by,
            "visibility": self.visibility,
            "status": self.exp_status,
            "project": self.project,
            "quality_score": self.quality_score,
            "quality_tier": self.quality_tier,
            "last_scored_at": (self.last_scored_at.isoformat() if self.last_scored_at else None),
            "is_pinned": self.is_pinned,
            "is_deleted": self.is_deleted,
            "recall_count": self.recall_count,
            "used_count": self.used_count,
            "negative_feedback_count": self.negative_feedback_count or 0,
            "implicit_positive_count": self.implicit_positive_count or 0,
            "implicit_negative_count": self.implicit_negative_count or 0,
            "valid_from": self.valid_from.isoformat() if self.valid_from else None,
            "valid_until": self.valid_until.isoformat() if self.valid_until else None,
            "superseded_by_id": str(self.superseded_by_id) if self.superseded_by_id else None,
            "last_verified_at": (
                self.last_verified_at.isoformat()
                if self.last_verified_at
                else (self.created_at.isoformat() if self.created_at else None)
            ),
            "mutation_history": self.mutation_history or [],
            "epistemic_tier": self.epistemic_tier or "auto_extract",
            "evidence_anchors": self.evidence_anchors if isinstance(self.evidence_anchors, dict) else {},
            "staleness_status": self.staleness_status or "fresh",
            "created_at": self.created_at.isoformat() if self.created_at else None,
            "updated_at": self.updated_at.isoformat() if self.updated_at else None,
        }
        if include_children and self.children:
            d["children"] = [c.to_dict() for c in self.children]
        return d


# ============================================================
# ExperienceFeedback
# ============================================================


class ExperienceFeedback(Base):
    """Feedback for an experience record."""

    __tablename__ = "experience_feedbacks"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    tenant_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        ForeignKey("tenants.id", ondelete="CASCADE"),
        nullable=False,
        default=get_current_tenant_id,
        index=True,
    )
    experience_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        ForeignKey("experiences.id", ondelete="CASCADE"),
        nullable=False,
    )
    rating: Mapped[int] = mapped_column(Integer, nullable=False)  # 1-5, 5=best
    fitness_score: Mapped[int | None] = mapped_column(Integer, nullable=True)  # 1-5 post-use fitness
    comment: Mapped[str | None] = mapped_column(Text, nullable=True)
    feedback_by: Mapped[str] = mapped_column(String(100), nullable=False)
    source: Mapped[str] = mapped_column(
        String(32), nullable=False, default="explicit_user", server_default="explicit_user"
    )  # explicit_user | explicit_agent | implicit_judge
    weight: Mapped[float] = mapped_column(Float, nullable=False, default=1.0, server_default="1.0")
    search_log_id: Mapped[uuid.UUID | None] = mapped_column(UUID(as_uuid=True), nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow)

    experience: Mapped[Experience] = relationship(back_populates="feedbacks")

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "experience_id": str(self.experience_id),
            "rating": self.rating,
            "fitness_score": self.fitness_score,
            "comment": self.comment,
            "feedback_by": self.feedback_by,
            "source": self.source or "explicit_user",
            "weight": float(self.weight if self.weight is not None else 1.0),
            "search_log_id": str(self.search_log_id) if self.search_log_id else None,
            "created_at": self.created_at.isoformat() if self.created_at else None,
        }


# ============================================================
# Archive system
# ============================================================


class Archive(Base):
    """Archive entry: session/plan-level summary doc and attachments."""

    __tablename__ = "archives"

    id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    tenant_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        ForeignKey("tenants.id", ondelete="CASCADE"),
        nullable=False,
        default=get_current_tenant_id,
        index=True,
    )
    title: Mapped[str] = mapped_column(String(500), nullable=False)
    scope: Mapped[str] = mapped_column(String(20), nullable=False, server_default="session")
    scope_ref: Mapped[str | None] = mapped_column(String(200), nullable=True)
    solution_doc: Mapped[str] = mapped_column(Text, nullable=False)
    overview: Mapped[str | None] = mapped_column(Text, nullable=True)
    conversation_summary: Mapped[str | None] = mapped_column(Text, nullable=True)
    raw_conversation: Mapped[str | None] = mapped_column(Text, nullable=True)
    project: Mapped[str] = mapped_column(String(100), nullable=False, server_default="default")
    created_by: Mapped[str] = mapped_column(String(100), nullable=False)
    visibility: Mapped[str] = mapped_column(String(20), nullable=False, server_default="project")
    status: Mapped[str] = mapped_column(String(20), nullable=False, server_default="draft")
    content_type: Mapped[str] = mapped_column(String(50), nullable=False, server_default="session_archive")
    value_summary: Mapped[str | None] = mapped_column(String(500), nullable=True)
    tags: Mapped[list[str] | None] = mapped_column(ARRAY(String), default=list)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, default=_utcnow)
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=_utcnow, onupdate=_utcnow
    )
    embedding = mapped_column(Vector(DB_VECTOR_DIM), nullable=True)

    experience_links: Mapped[list[ArchiveExperienceLink]] = relationship(
        "ArchiveExperienceLink",
        back_populates="archive",
        cascade="all, delete-orphan",
    )
    attachments: Mapped[list[ArchiveAttachment]] = relationship(
        "ArchiveAttachment",
        back_populates="archive",
        cascade="all, delete-orphan",
    )
    tree_nodes: Mapped[list[DocumentTreeNode]] = relationship(
        "DocumentTreeNode",
        back_populates="archive",
        cascade="all, delete-orphan",
        order_by="DocumentTreeNode.node_order",
    )
    upload_failures: Mapped[list["ArchiveUploadFailure"]] = relationship(
        "ArchiveUploadFailure",
        back_populates="archive",
        cascade="all, delete-orphan",
    )


class ArchiveExperienceLink(Base):
    """Many-to-many link between Archive and Experience."""

    __tablename__ = "archive_experience_links"

    tenant_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        ForeignKey("tenants.id", ondelete="CASCADE"),
        nullable=False,
        default=get_current_tenant_id,
        index=True,
    )
    archive_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        ForeignKey("archives.id", ondelete="CASCADE"),
        nullable=False,
        primary_key=True,
    )
    experience_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        ForeignKey("experiences.id", ondelete="CASCADE"),
        nullable=False,
        primary_key=True,
    )
    created_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)

    __table_args__ = (
        UniqueConstraint(
            "archive_id",
            "experience_id",
            name="uq_archive_experience_links_archive_exp",
        ),
    )

    archive: Mapped[Archive] = relationship(back_populates="experience_links")


class ArchiveAttachment(Base):
    """Document/code snapshot or reference attached to an archive."""

    __tablename__ = "archive_attachments"

    id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    tenant_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        ForeignKey("tenants.id", ondelete="CASCADE"),
        nullable=False,
        default=get_current_tenant_id,
        index=True,
    )
    archive_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        ForeignKey("archives.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    kind: Mapped[str] = mapped_column(String(30), nullable=False)
    path: Mapped[str | None] = mapped_column(String(1000), nullable=True)
    content_snapshot: Mapped[str | None] = mapped_column(Text, nullable=True)
    git_commit: Mapped[str | None] = mapped_column(String(64), nullable=True)
    git_refs: Mapped[dict | list | None] = mapped_column(JSONB, nullable=True)
    snippet: Mapped[str | None] = mapped_column(Text, nullable=True)
    source_path: Mapped[str | None] = mapped_column(String(1000), nullable=True)
    created_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)

    archive: Mapped[Archive] = relationship(back_populates="attachments")


class ArchiveUploadFailure(Base):
    """Record of a failed archive attachment upload (Web / API / agent)."""

    __tablename__ = "archive_upload_failures"

    id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    tenant_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        ForeignKey("tenants.id", ondelete="CASCADE"),
        nullable=False,
        default=get_current_tenant_id,
        index=True,
    )
    archive_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        ForeignKey("archives.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, default=_utcnow)
    created_by: Mapped[str | None] = mapped_column(String(100), nullable=True)
    source: Mapped[str] = mapped_column(String(20), nullable=False, server_default="web")
    error_code: Mapped[str] = mapped_column(String(50), nullable=False)
    error_message: Mapped[str] = mapped_column(String(500), nullable=False)
    client_filename_hint: Mapped[str | None] = mapped_column(String(500), nullable=True)
    resolved_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)

    archive: Mapped[Archive] = relationship(back_populates="upload_failures")


# ============================================================
# DocumentTreeNode (bound to Archive for long-doc retrieval)
# ============================================================


class DocumentTreeNode(Base):
    """PageIndex-Lite tree node for long-document section retrieval."""

    __tablename__ = "document_tree_nodes"

    id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    tenant_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        ForeignKey("tenants.id", ondelete="CASCADE"),
        nullable=False,
        default=get_current_tenant_id,
        index=True,
    )
    archive_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        ForeignKey("archives.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    path: Mapped[str] = mapped_column(String(100), nullable=False, index=True)
    node_title: Mapped[str] = mapped_column(String(500), nullable=False)
    depth: Mapped[int] = mapped_column(Integer, nullable=False, default=1)
    node_order: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    content: Mapped[str | None] = mapped_column(Text, nullable=True)
    content_summary: Mapped[str | None] = mapped_column(Text, nullable=True)
    char_count: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    is_leaf: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow, onupdate=_utcnow)

    archive: Mapped[Archive] = relationship(back_populates="tree_nodes")

    def to_dict(self) -> dict:
        return {
            "id": str(self.id),
            "archive_id": str(self.archive_id),
            "path": self.path,
            "node_title": self.node_title,
            "depth": self.depth,
            "node_order": self.node_order,
            "content": self.content,
            "content_summary": self.content_summary,
            "char_count": self.char_count,
            "is_leaf": self.is_leaf,
        }


# ============================================================
# PersonalMemory
# ============================================================


class PersonalMemory(Base):
    """Per-user personal memory: preferences and habits for Agent context."""

    __tablename__ = "personal_memories"

    id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    tenant_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        ForeignKey("tenants.id", ondelete="CASCADE"),
        nullable=False,
        default=get_current_tenant_id,
        index=True,
    )
    user_id: Mapped[str] = mapped_column(String(100), nullable=False, index=True)
    content: Mapped[str] = mapped_column(Text, nullable=False)
    scope: Mapped[str] = mapped_column(
        String(20), default="global", nullable=False, server_default="global"
    )  # global | project (legacy generic/context normalized on write)
    project: Mapped[str | None] = mapped_column(String(100), nullable=True, index=True)
    profile_kind: Mapped[str] = mapped_column(
        String(24), default="static", nullable=False, server_default="static"
    )  # static | dynamic | counterbalance
    context_hint: Mapped[str | None] = mapped_column(String(500), nullable=True)
    persona: Mapped[str] = mapped_column(
        String(20), default="general", nullable=False, server_default="general"
    )  # coding | writing | research | debugging | general
    priority: Mapped[int] = mapped_column(
        Integer, default=50, nullable=False, server_default="50"
    )  # 0-100, higher = load first
    evidence_count: Mapped[int] = mapped_column(
        Integer, default=1, nullable=False, server_default="1"
    )
    last_hit_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True), nullable=True, default=_utcnow
    )
    embedding = mapped_column(Vector(DB_VECTOR_DIM), nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow, onupdate=_utcnow)

    def to_dict(self) -> dict:
        return {
            "id": str(self.id),
            "user_id": self.user_id,
            "content": self.content,
            "scope": self.scope,
            "project": self.project,
            "profile_kind": self.profile_kind,
            "persona": self.persona,
            "priority": self.priority,
            "evidence_count": int(self.evidence_count or 1),
            "last_hit_at": self.last_hit_at.isoformat() if self.last_hit_at else None,
            "context_hint": self.context_hint,
            "created_at": self.created_at.isoformat() if self.created_at else None,
            "updated_at": self.updated_at.isoformat() if self.updated_at else None,
        }


# ============================================================
# ApiKey (authentication)
# ============================================================


class ApiKey(Base):
    """API key for authentication."""

    __tablename__ = "api_keys"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    tenant_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        ForeignKey("tenants.id", ondelete="CASCADE"),
        nullable=False,
        default=get_current_tenant_id,
        index=True,
    )
    key_hash: Mapped[str | None] = mapped_column(String(256), unique=True, nullable=True)
    user_name: Mapped[str] = mapped_column(String(100), nullable=False, index=True)
    role: Mapped[str] = mapped_column(String(50), default="member")
    is_active: Mapped[bool] = mapped_column(Boolean, default=True)
    password_hash: Mapped[str | None] = mapped_column(String(256), nullable=True)
    key_prefix: Mapped[str | None] = mapped_column(String(4), nullable=True)
    key_suffix: Mapped[str | None] = mapped_column(String(4), nullable=True)
    label: Mapped[str | None] = mapped_column(String(100), nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow)


# ============================================================
# BackgroundTask (persistent task queue)
# ============================================================


class BackgroundTask(Base):
    """Persistent background task queue."""

    __tablename__ = "background_tasks"

    id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    task_type: Mapped[str] = mapped_column(String(50), nullable=False, index=True)
    payload: Mapped[dict] = mapped_column(JSON, nullable=False)
    status: Mapped[str] = mapped_column(String(20), nullable=False, server_default="pending", index=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, default=_utcnow)
    started_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    completed_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    error_message: Mapped[str | None] = mapped_column(Text, nullable=True)
    retry_count: Mapped[int] = mapped_column(Integer, nullable=False, server_default="0")
    max_retries: Mapped[int] = mapped_column(Integer, nullable=False, server_default="3")


# ============================================================
# SearchLog (evaluation tracking)
# ============================================================


class SearchLog(Base):
    """Search query log for evaluation."""

    __tablename__ = "search_logs"

    id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    tenant_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        ForeignKey("tenants.id", ondelete="CASCADE"),
        nullable=False,
        default=get_current_tenant_id,
        index=True,
    )
    query: Mapped[str] = mapped_column(Text, nullable=False)
    intent_type: Mapped[str] = mapped_column(String(20), default="unknown")
    project: Mapped[str] = mapped_column(String(100), default="default")
    source: Mapped[str] = mapped_column(String(20), default="mcp")
    result_ids: Mapped[dict | None] = mapped_column(JSON, nullable=True)
    # [{"id": "exp-xxx", "score": 0.85, "source_layer": "L2"}, ...]
    was_used: Mapped[bool | None] = mapped_column(Boolean, nullable=True)  # None=unjudged
    judgment_source: Mapped[str | None] = mapped_column(String(20), nullable=True)  # 'marker'|'fuzzy'|NULL
    agent_response_snippet: Mapped[str | None] = mapped_column(Text, nullable=True)
    stage_metrics: Mapped[dict | None] = mapped_column(JSON, nullable=True)
    stage_counts: Mapped[dict | None] = mapped_column(JSON, nullable=True)
    returned_tokens: Mapped[int | None] = mapped_column(Integer, nullable=True)
    is_noise: Mapped[bool | None] = mapped_column(Boolean, nullable=True)
    noise_reason: Mapped[str | None] = mapped_column(String(20), nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow, onupdate=_utcnow)


# ============================================================
# Entity Graph (L2.5)
# ============================================================


class Entity(Base):
    """Named entity extracted from experiences (tool, concept, person, project, etc.)."""

    __tablename__ = "entities"

    id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    tenant_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        ForeignKey("tenants.id", ondelete="CASCADE"),
        nullable=False,
        default=get_current_tenant_id,
        index=True,
    )
    name: Mapped[str] = mapped_column(String(255), nullable=False, index=True)
    entity_type: Mapped[str] = mapped_column(
        String(50), nullable=False, server_default="concept"
    )  # tool, concept, person, project, config, error
    description: Mapped[str | None] = mapped_column(Text, nullable=True)
    aliases: Mapped[list | None] = mapped_column(JSONB, nullable=True, default=list)
    source_count: Mapped[int] = mapped_column(Integer, nullable=False, server_default="0")
    project: Mapped[str] = mapped_column(String(100), nullable=False, server_default="default", index=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow, onupdate=_utcnow)

    # ORM relationships
    outgoing: Mapped[list["Relationship"]] = relationship(
        "Relationship",
        foreign_keys="Relationship.source_entity_id",
        back_populates="source",
        cascade="all, delete-orphan",
    )
    incoming: Mapped[list["Relationship"]] = relationship(
        "Relationship",
        foreign_keys="Relationship.target_entity_id",
        back_populates="target",
        cascade="all, delete-orphan",
    )
    experience_links: Mapped[list["ExperienceEntity"]] = relationship(
        "ExperienceEntity",
        back_populates="entity",
        cascade="all, delete-orphan",
    )

    __table_args__ = (
        UniqueConstraint("tenant_id", "name", "project", name="uq_entity_tenant_name_project"),
    )

    def to_dict(self) -> dict:
        return {
            "id": str(self.id),
            "name": self.name,
            "entity_type": self.entity_type,
            "description": self.description,
            "aliases": self.aliases or [],
            "source_count": self.source_count,
            "project": self.project,
            "created_at": self.created_at.isoformat() if self.created_at else None,
            "updated_at": self.updated_at.isoformat() if self.updated_at else None,
        }


class Relationship(Base):
    """Directed relationship between two entities."""

    __tablename__ = "relationships"

    id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    tenant_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        ForeignKey("tenants.id", ondelete="CASCADE"),
        nullable=False,
        default=get_current_tenant_id,
        index=True,
    )
    source_entity_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        ForeignKey("entities.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    target_entity_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        ForeignKey("entities.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    relation_type: Mapped[str] = mapped_column(
        String(100), nullable=False, server_default="related_to"
    )  # depends_on, configures, causes, fixes, related_to, uses, part_of
    weight: Mapped[float] = mapped_column(Float, nullable=False, server_default="1.0")
    evidence: Mapped[list | None] = mapped_column(JSONB, nullable=True, default=list)
    # evidence stores list of experience_id strings as supporting references
    valid_from: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), default=_utcnow, nullable=True)
    valid_until: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow)

    source: Mapped["Entity"] = relationship("Entity", foreign_keys=[source_entity_id], back_populates="outgoing")
    target: Mapped["Entity"] = relationship("Entity", foreign_keys=[target_entity_id], back_populates="incoming")

    __table_args__ = (
        UniqueConstraint(
            "source_entity_id",
            "target_entity_id",
            "relation_type",
            name="uq_relationship_src_tgt_type",
        ),
    )

    def to_dict(self) -> dict:
        return {
            "id": str(self.id),
            "source_entity_id": str(self.source_entity_id),
            "target_entity_id": str(self.target_entity_id),
            "relation_type": self.relation_type,
            "weight": self.weight,
            "evidence": self.evidence or [],
            "valid_from": self.valid_from.isoformat() if self.valid_from else None,
            "valid_until": self.valid_until.isoformat() if self.valid_until else None,
            "created_at": self.created_at.isoformat() if self.created_at else None,
        }


class ExperienceEntity(Base):
    """Junction table linking experiences to entities (many-to-many)."""

    __tablename__ = "experience_entities"

    tenant_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        ForeignKey("tenants.id", ondelete="CASCADE"),
        nullable=False,
        default=get_current_tenant_id,
        index=True,
    )
    experience_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        ForeignKey("experiences.id", ondelete="CASCADE"),
        nullable=False,
        primary_key=True,
        index=True,
    )
    entity_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        ForeignKey("entities.id", ondelete="CASCADE"),
        nullable=False,
        primary_key=True,
        index=True,
    )
    role: Mapped[str] = mapped_column(
        String(50), nullable=False, server_default="mentioned"
    )  # mentioned, subject, solution, tool

    entity: Mapped["Entity"] = relationship("Entity", back_populates="experience_links")


class LLMUsageLog(Base):
    """Multi-tenant LLM & Embedding invocation cost ledger (migration 029)."""

    __tablename__ = "llm_usage_logs"

    id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    tenant_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        ForeignKey("tenants.id", ondelete="CASCADE"),
        nullable=False,
        default=get_current_tenant_id,
        index=True,
    )
    caller: Mapped[str] = mapped_column(String(100), nullable=False, default="unknown")
    provider: Mapped[str] = mapped_column(String(64), nullable=False, default="unknown")
    model: Mapped[str] = mapped_column(String(128), nullable=False, default="unknown")
    prompt_tokens: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    completion_tokens: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    latency_ms: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    success: Mapped[bool] = mapped_column(Boolean, nullable=False, default=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow, index=True)

