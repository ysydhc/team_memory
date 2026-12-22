"""Project name resolution utilities.

Shared by both MCP server and Web layer to normalize and resolve
the active project from explicit param > env > config default.
"""

from __future__ import annotations

import os


def normalize_project_name(project: str | None) -> str:
    """Normalize a project name to its canonical slug, then resolve aliases.

    Canonicalization (lowercase, path-basename, separators → "_") is applied
    first so that every write path produces a single stable form regardless of
    whether the caller sent "mobile-sdk-android", a full path, or "MySampleApp".
    Alias resolution runs on the canonical slug.
    Invalid project tokens (e.g. "[", punctuation) return "" so callers safely fall back.
    """
    if not project or not isinstance(project, str):
        return ""
    stripped = project.strip()
    if not stripped:
        return ""
    if stripped == "*":
        return "*"
    if stripped.lower() == "all":
        return "all"
    try:
        from team_memory.project_resolver import (
            canonicalize_project_name,
            is_valid_project_name,
            resolve_alias,
        )
        from team_memory.storage.tenant_context import get_active_tenant_id

        if not is_valid_project_name(stripped):
            return ""
        canonical = canonicalize_project_name(stripped)
        if not canonical:
            return ""
        resolved = resolve_alias(canonical, tenant_id=get_active_tenant_id())
        return resolved if is_valid_project_name(resolved) else ""
    except ImportError:
        import re

        value = stripped.lower().replace("-", "_")
        if not re.match(r"^[a-z0-9_][a-z0-9_-]*$", value):
            return ""
        alias_map = {"team_memory_project": "team_memory"}
        return alias_map.get(value, value)


def resolve_project(project: str | None = None) -> str:
    """Resolve project from explicit param > env > settings default.

    Uses normalize_project_name at each stage. Falls back to "default"
    if nothing is configured.
    """
    from team_memory.bootstrap import get_context

    normalized = normalize_project_name(project)
    if normalized:
        return normalized
    env_project = normalize_project_name(os.environ.get("TEAM_MEMORY_PROJECT", ""))
    if env_project:
        return env_project
    try:
        ctx = get_context()
        default_project = normalize_project_name(ctx.settings.default_project)
        return default_project or "default"
    except RuntimeError:
        return "default"
