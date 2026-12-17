"""Antigravity (AGY) platform hook scripts and shared payload helpers for TeamMemory."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from team_memory.hooks.core.transcript import clean_antigravity_user_input
from team_memory.project_resolver import (
    _aliases,
    _prompt_matches_keyword,
    canonicalize_project_name,
    get_effective_shorthand_aliases,
    match_file_to_candidate_root,
)


def extract_antigravity_prompt(input_data: dict[str, Any]) -> str:
    """Extract clean user prompt from Antigravity hook stdin payload.

    Supports Antigravity's native ``lastUserInput`` (camelCase) as well as
    ``prompt`` / ``user_prompt`` fallbacks, stripping ``<USER_REQUEST>``,
    ``<ADDITIONAL_METADATA>``, and ``<CONTEXT_SUMMARY>`` wrappers.
    """
    raw = str(
        input_data.get("lastUserInput")
        or input_data.get("last_user_input")
        or input_data.get("prompt")
        or input_data.get("user_prompt")
        or ""
    )
    return clean_antigravity_user_input(raw)


def _match_root_by_files(roots: list[str], target_files: list[str]) -> str | None:
    """Return the workspace root best matched by *target_files* (including verified worktrees)."""
    if not target_files or not roots:
        return None
    norm_to_orig = {r.rstrip("/"): r for r in roots if r and r.strip()}
    for tf in target_files:
        matched_norm = match_file_to_candidate_root(str(tf or ""), list(norm_to_orig.keys()))
        if matched_norm and matched_norm in norm_to_orig:
            return norm_to_orig[matched_norm]
    return None


def _match_root_by_prompt(roots: list[str], prompt: str) -> str | None:
    """Return the workspace root explicitly referenced in *prompt* (if any)."""
    prompt_clean = clean_antigravity_user_input(prompt).strip()
    if not prompt_clean or not roots:
        return None
    prompt_lower = prompt_clean.lower()

    # 1. Explicit full path or /<basename>/ path mention (longest first)
    for r in sorted(roots, key=len, reverse=True):
        r_norm = r.rstrip("/")
        bname = Path(r_norm).name.lower()
        if r_norm.lower() in prompt_lower or (bname and f"/{bname}/" in prompt_lower):
            return r

    # 2. Keyword / slug / alias boundary match (longest matched keyword wins)
    shorthand_aliases = get_effective_shorthand_aliases()
    best_root: str | None = None
    best_kw_len = 0

    for r in roots:
        raw_bname = Path(r.rstrip("/")).name
        if not raw_bname:
            continue
        norm_slug = canonicalize_project_name(raw_bname)
        hyphen_slug = norm_slug.replace("_", "-")

        keywords: set[str] = {
            raw_bname.lower(),
            norm_slug.lower(),
            hyphen_slug.lower(),
        }
        for canonical_key, alias_list in shorthand_aliases.items():
            all_forms = {
                canonical_key.lower(),
                canonicalize_project_name(canonical_key).lower(),
                *(a.lower() for a in alias_list),
                *(canonicalize_project_name(a).lower() for a in alias_list),
            }
            if norm_slug.lower() in all_forms or raw_bname.lower() in all_forms:
                keywords.add(canonical_key.lower())
                keywords.update(a.lower() for a in alias_list)

        for alias_key, target_canonical in _aliases.items():
            if canonicalize_project_name(target_canonical).lower() == norm_slug.lower():
                keywords.add(alias_key.lower())

        for kw in keywords:
            if len(kw) >= 2 and _prompt_matches_keyword(prompt_lower, kw):
                if len(kw) > best_kw_len:
                    best_kw_len = len(kw)
                    best_root = r

    return best_root


def extract_antigravity_workspaces(
    input_data: dict[str, Any],
    *,
    prompt: str = "",
    target_files: list[str] | None = None,
) -> list[str]:
    """Extract and prioritize workspace roots from Antigravity hook stdin.

    In multi-folder workspaces (e.g. MultiRepo-Hub with 8+ mounted repos), Antigravity
    passes all mounted folders in ``workspacePaths`` (often sorted alphabetically)
    and a default ``cwd``.  When *target_files* or *prompt* explicitly identifies
    a mounted subproject, that workspace root is promoted to index 0 so both
    SessionStart L0 manifests and downstream observations bind to the active repo.
    """
    raw_ws = input_data.get("workspacePaths") or input_data.get("workspace_roots") or []
    if isinstance(raw_ws, str):
        raw_ws = [raw_ws]
    roots: list[str] = []
    for p in raw_ws:
        s = str(p).strip()
        if s and s not in roots:
            roots.append(s)

    single = str(input_data.get("workspace") or input_data.get("cwd") or "").strip()
    if single and single not in roots:
        # Only prepend cwd when workspacePaths was empty; otherwise append so cwd
        # does not shadow explicit multi-root resolution, unless nothing else matches.
        roots.append(single)

    if len(roots) <= 1:
        return roots

    matched = _match_root_by_files(roots, target_files or [])
    if not matched and prompt:
        matched = _match_root_by_prompt(roots, prompt)

    if matched:
        return [matched, *(r for r in roots if r != matched)]
    return roots

