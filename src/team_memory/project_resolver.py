"""Project name inference — zero-config project identification.

Priority chain:
  1. .tm.toml [project].name — explicit declaration
  2. Git repo basename → snake_case — covers 80%+ projects
  3. Directory basename → snake_case — last resort

Usage:
  from team_memory.project_resolver import infer_project_name, read_tm_toml

  name = infer_project_name()           # from cwd
  name = infer_project_name("/path/to") # from specific dir

  config = read_tm_toml("/path/to")
  # → {"name": "my_project", "aliases": ["old_name"]}
"""

from __future__ import annotations

import logging
import os
import re
import subprocess
from pathlib import Path
from typing import Any

logger = logging.getLogger("team_memory.project_resolver")

# ---------------------------------------------------------------------------
# Global alias registry (populated by .tm.toml at server startup)
# ---------------------------------------------------------------------------

# alias_name → canonical_name (global, populated by .tm.toml / config.toml)
_alias_registry: dict[str, str] = {}
_aliases = _alias_registry

# Per-tenant alias registries for strict multi-tenant isolation:
#   tenant_id_str → {alias_lower_or_raw: canonical_name}
_tenant_alias_registry: dict[str, dict[str, str]] = {}
#   tenant_id_str → {canonical_name: [alias1, alias2, ...]}
_tenant_shorthand_aliases: dict[str, dict[str, list[str]]] = {}

# Client-local [project_aliases] loaded lazily from ~/.config/tm/config.toml
_config_shorthand_aliases: dict[str, list[str]] | None = None
_config_alias_map: dict[str, str] | None = None

# Only TeamMemory's own self-aliases remain built-in; business/domain project
# aliases belong in tenant settings_json["project_aliases"], ~/.config/tm/config.toml
# [project_aliases], or per-repo .tm.toml.
_BUILTIN_SHORTHAND_ALIASES: dict[str, list[str]] = {
    "team_doc": ["tm", "team_memory", "team-memory", "team_doc", "tm-cli", "tm-daemon"],
    "team_memory": ["tm", "team_memory", "team-memory", "team_doc", "tm-cli", "tm-daemon"],
}

_VALID_PROJECT_START_RE = re.compile(r"^[a-zA-Z0-9_]")
_VALID_CANONICAL_PROJECT_RE = re.compile(r"^[a-z0-9_][a-z0-9_-]*$")
_INVALID_PROJECT_CHARS = frozenset("[]{}()=<>|;,'\"`")
_HEX_HASH_PROJECT_RE = re.compile(r"^[0-9a-f]{24,}$", re.IGNORECASE)
_GENERIC_FALLBACK_PROJECTS = frozenset({"home", "users", "yeshouyou"})


def _is_generic_or_hash_project(leaf: str) -> bool:
    """Return True if *leaf* is a hex hash directory or generic OS/home fallback name."""
    low = leaf.strip().lower()
    if not low:
        return True
    if _HEX_HASH_PROJECT_RE.match(low):
        return True
    if low in _GENERIC_FALLBACK_PROJECTS:
        return True
    os_user = (os.environ.get("USER") or "").strip().lower()
    if os_user and os_user not in ("default", "root") and low == os_user:
        return True
    try:
        home_path = Path.home()
        if home_path.parent.name.lower() in ("users", "home") and low == home_path.name.lower():
            return True
    except Exception:
        pass
    return False


def is_valid_project_name(name: str | None) -> bool:
    """Return True if *name* is a valid project identifier or wildcard ('*' / 'all')."""
    if not name or not isinstance(name, str):
        return False
    raw = name.strip()
    if not raw:
        return False
    if raw == "*" or raw.lower() == "all":
        return True
    leaf = raw
    for sep in ("/", "\\"):
        if sep in leaf:
            leaf = leaf.rsplit(sep, 1)[-1].strip()
    if not leaf or not _VALID_PROJECT_START_RE.match(leaf):
        return False
    if any(ch in leaf for ch in _INVALID_PROJECT_CHARS):
        return False
    return not _is_generic_or_hash_project(leaf)


def _normalize_aliases_spec(raw: Any) -> dict[str, list[str]]:
    """Normalize a project_aliases mapping into ``{canonical: [alias, ...]}``.

    Accepts either:
      - ``{"mobile-sdk-android": ["mobile_android", "mobile-sdk-android"]}`` (canonical -> list[str])
      - ``{"mobile_android": "mobile-sdk-android"}`` (alias -> canonical str)
    """
    if not isinstance(raw, dict):
        return {}
    result: dict[str, list[str]] = {}
    for key, val in raw.items():
        k = str(key).strip()
        if not k:
            continue
        if isinstance(val, list):
            cleaned = [str(a).strip() for a in val if str(a).strip()]
            if cleaned:
                result.setdefault(k, []).extend(cleaned)
        elif isinstance(val, str):
            target = val.strip()
            if target:
                result.setdefault(target, []).append(k)
    # Deduplicate preserving order
    return {canon: list(dict.fromkeys(aliases)) for canon, aliases in result.items()}


def _build_flat_alias_map(shorthand: dict[str, list[str]]) -> dict[str, str]:
    """Convert ``{canonical: [alias, ...]}`` into ``{alias_or_norm: canonical_norm}``."""
    flat: dict[str, str] = {}
    for canonical, aliases in shorthand.items():
        canon_norm = canonicalize_project_name(canonical)
        if not canon_norm:
            continue
        for alias in aliases:
            a_raw = alias.strip()
            a_norm = canonicalize_project_name(a_raw)
            if a_raw:
                flat[a_raw] = canon_norm
                flat[a_raw.lower()] = canon_norm
            if a_norm:
                flat[a_norm] = canon_norm
    return flat


def _ensure_config_aliases_loaded() -> None:
    """Lazily load ``[project_aliases]`` from ``~/.config/tm/config.toml``."""
    global _config_shorthand_aliases, _config_alias_map
    if _config_shorthand_aliases is not None and _config_alias_map is not None:
        return
    cfg = load_client_config()
    parsed = _normalize_aliases_spec(cfg.get("project_aliases"))
    _config_shorthand_aliases = parsed
    _config_alias_map = _build_flat_alias_map(parsed)


def reload_config_aliases(config_path: str | Path | None = None) -> dict[str, list[str]]:
    """Reload local ``[project_aliases]`` from config.toml (or an explicit path)."""
    global _config_shorthand_aliases, _config_alias_map
    if config_path is not None:
        path = Path(config_path)
        data: dict[str, Any] = {}
        if path.is_file():
            try:
                try:
                    import tomllib
                except ImportError:
                    import tomli as tomllib  # type: ignore[no-redef]
                with open(path, "rb") as f:
                    data = tomllib.load(f)
            except Exception as e:
                logger.warning("Failed to parse %s: %s", path, e)
        parsed = _normalize_aliases_spec(data.get("project_aliases"))
    else:
        cfg = load_client_config()
        parsed = _normalize_aliases_spec(cfg.get("project_aliases"))
    _config_shorthand_aliases = parsed
    _config_alias_map = _build_flat_alias_map(parsed)
    return dict(parsed)


def register_tenant_aliases(tenant_id: Any, aliases_spec: dict[str, Any] | None) -> None:
    """Register (replace) project aliases for a specific tenant.

    Ensures strict tenant isolation: aliases registered for tenant A are never
    visible when resolving for tenant B.
    """
    tid = str(tenant_id).strip()
    if not tid:
        return
    normalized = _normalize_aliases_spec(aliases_spec or {})
    if not normalized:
        _tenant_shorthand_aliases.pop(tid, None)
        _tenant_alias_registry.pop(tid, None)
        return
    _tenant_shorthand_aliases[tid] = normalized
    _tenant_alias_registry[tid] = _build_flat_alias_map(normalized)


def clear_tenant_aliases(tenant_id: Any | None = None) -> None:
    """Clear cached aliases for one tenant, or all tenants when ``tenant_id`` is None."""
    if tenant_id is None:
        _tenant_shorthand_aliases.clear()
        _tenant_alias_registry.clear()
        return
    tid = str(tenant_id).strip()
    _tenant_shorthand_aliases.pop(tid, None)
    _tenant_alias_registry.pop(tid, None)


def get_effective_shorthand_aliases(tenant_id: Any | None = None) -> dict[str, list[str]]:
    """Return merged shorthand aliases: built-in < local config.toml < tenant settings."""
    _ensure_config_aliases_loaded()
    merged: dict[str, list[str]] = {k: list(v) for k, v in _BUILTIN_SHORTHAND_ALIASES.items()}
    for canonical, aliases in (_config_shorthand_aliases or {}).items():
        merged[canonical] = list(dict.fromkeys([*merged.get(canonical, []), *aliases]))
    if tenant_id is not None:
        tid = str(tenant_id).strip()
        for canonical, aliases in _tenant_shorthand_aliases.get(tid, {}).items():
            merged[canonical] = list(dict.fromkeys([*merged.get(canonical, []), *aliases]))
    return merged


def register_aliases(canonical: str, aliases: list[str]) -> None:
    """Register project aliases (called at server startup from .tm.toml)."""
    for alias in aliases:
        _alias_registry[alias] = canonical


def resolve_alias(project: str, tenant_id: Any | None = None) -> str:
    """Resolve a project name through tenant > global (.tm.toml) > local config.toml registries.

    When ``tenant_id`` is provided, only that tenant's alias map is consulted
    for tenant-scoped entries (never leaking aliases from other tenants).
    """
    if not project:
        return project
    stripped = project.strip()
    if stripped == "*" or stripped.lower() == "all":
        return stripped
    if not is_valid_project_name(stripped):
        return ""
    proj_lower = stripped.lower()
    proj_norm = canonicalize_project_name(stripped)

    # 1. Tenant-scoped alias table (highest priority, strictly isolated)
    if tenant_id is not None:
        tid = str(tenant_id).strip()
        tenant_map = _tenant_alias_registry.get(tid)
        if tenant_map:
            for key in (project, proj_lower, proj_norm):
                if key in tenant_map:
                    return tenant_map[key]

    # 2. Global registry (.tm.toml via register_aliases)
    for key in (project, proj_lower, proj_norm):
        if key in _alias_registry:
            return _alias_registry[key]

    # 3. Client-local ~/.config/tm/config.toml [project_aliases]
    _ensure_config_aliases_loaded()
    if _config_alias_map:
        for key in (project, proj_lower, proj_norm):
            if key in _config_alias_map:
                return _config_alias_map[key]

    return project


# ---------------------------------------------------------------------------
# .tm.toml reader
# ---------------------------------------------------------------------------


def read_tm_toml(directory: str | Path) -> dict[str, Any] | None:
    """Read .tm.toml from the given directory.

    Returns dict with keys: name, aliases (if present).
    Returns None if file does not exist or is invalid.
    """
    tm_path = Path(directory) / ".tm.toml"
    if not tm_path.is_file():
        return None

    try:
        # Use tomllib (Python 3.11+) or fallback to tomli
        try:
            import tomllib
        except ImportError:
            try:
                import tomli as tomllib  # type: ignore[no-redef]
            except ImportError:
                logger.warning(
                    ".tm.toml found at %s but no TOML parser available. Install tomli for Python < 3.11.",
                    tm_path,
                )
                return None

        with open(tm_path, "rb") as f:
            data = tomllib.load(f)

        project = data.get("project", {})
        if not isinstance(project, dict) or "name" not in project:
            logger.warning(".tm.toml at %s has no [project].name", tm_path)
            return None

        result: dict[str, Any] = {"name": str(project["name"])}
        aliases = project.get("aliases")
        if isinstance(aliases, list):
            result["aliases"] = [str(a) for a in aliases]
        return result

    except Exception as e:
        logger.warning("Failed to parse .tm.toml at %s: %s", tm_path, e)
        return None


# ---------------------------------------------------------------------------
# Git repo detection
# ---------------------------------------------------------------------------


def _run_git(args: list[str], cwd: str) -> str | None:
    """Run a git subcommand and return stripped stdout on success, else None."""
    try:
        result = subprocess.run(
            ["git", *args],
            capture_output=True,
            text=True,
            cwd=cwd,
            timeout=3,
        )
        if result.returncode == 0:
            out = result.stdout.strip()
            if out:
                return out
    except (FileNotFoundError, subprocess.TimeoutExpired, OSError):
        pass
    return None


def _repo_name_from_remote_url(url: str) -> str | None:
    """Extract repository basename from a git remote URL or path.

    Examples:
      "https://github.com/org/my-repo.git"                -> "my-repo"
      "git@git.example.com:org/mobile/mobile-sdk-ios.git" -> "mobile-sdk-ios"
      "ssh://git@host:2222/org/repo/"                     -> "repo"
    """
    cleaned = (url or "").strip().rstrip("/\\")
    if not cleaned:
        return None
    # Handle SCP-style syntax (git@host:org/repo.git) by splitting on both / and :
    last_sep = max(cleaned.rfind("/"), cleaned.rfind("\\"), cleaned.rfind(":"))
    name = cleaned[last_sep + 1 :] if last_sep >= 0 else cleaned
    if name.endswith(".git"):
        name = name[:-4]
    return name or None


def _resolve_git_common_dir(cwd: str) -> Path | None:
    """Return resolved absolute path to git common dir (compatible with older git)."""
    out = _run_git(["rev-parse", "--path-format=absolute", "--git-common-dir"], cwd)
    if out and not out.startswith("--"):
        return Path(out).resolve()

    # Fallback for older git (< 2.31) without --path-format=absolute
    rel = _run_git(["rev-parse", "--git-common-dir"], cwd)
    if not rel:
        return None
    p = Path(rel)
    if not p.is_absolute():
        p = Path(cwd) / p
    return p.resolve()


def _git_repo_name(cwd: str) -> str | None:
    """Get canonical git main repository basename from cwd.

    Resolution order:
      1. ``git rev-parse --path-format=absolute --git-common-dir`` (with fallback
         for older git): when common dir ends with ``.git``, return its parent
         directory name so Git Worktrees resolve to the main repository name.
      2. ``git remote get-url origin`` (for bare repos, submodules, or custom
         gitdir layouts), falling back to bare ``<repo>.git`` dir basename.
      3. ``git rev-parse --show-toplevel`` basename as final fallback.

    Returns None if *cwd* is not inside a git repository.
    """
    common_dir = _resolve_git_common_dir(cwd)
    if common_dir is not None:
        if common_dir.name == ".git" and common_dir.parent.name:
            return common_dir.parent.name

        # Bare repo / submodule / non-standard gitdir: try origin remote URL first
        remote_url = _run_git(["remote", "get-url", "origin"], cwd)
        if remote_url:
            remote_name = _repo_name_from_remote_url(remote_url)
            if remote_name:
                return remote_name

        # Bare repo without origin remote (e.g. /path/to/my-repo.git)
        if common_dir.name.endswith(".git") and len(common_dir.name) > 4:
            return common_dir.name[:-4]

    # Final fallback: --show-toplevel
    toplevel = _run_git(["rev-parse", "--show-toplevel"], cwd)
    if toplevel:
        return os.path.basename(toplevel)
    return None


def canonicalize_project_name(name: str) -> str:
    """Canonical project slug: path-aware, case/separator normalized.

    Rules (single source of truth for every write path):
      1. Path-like input → take the last segment (git/dir basename),
         so "mobile-platform/mobile-sdk-android" → "mobile-sdk-android".
      2. Lowercase.
      3. Collapse any run of separators ( - . space / \\ ) into "_".
      4. Strip leading/trailing underscores.

    Examples:
      "mobile-sdk-android"                     → "mobile_sdk_android"
      "mobile-platform/mobile-sdk-android" → "mobile_sdk_android"
      "MySampleApp"                          → "mysampleapp"
    """
    import re

    value = (name or "").strip()
    if not value:
        return ""
    if value == "*":
        return "*"
    if value.lower() == "all":
        return "all"
    if not is_valid_project_name(value):
        return ""
    # 1. basename for path-like names
    for sep in ("/", "\\"):
        if sep in value:
            value = value.rsplit(sep, 1)[-1]
    # 2-4. lowercase, collapse separators, strip
    value = value.lower()
    value = re.sub(r"[-.\s]+", "_", value)
    value = re.sub(r"_+", "_", value).strip("_")
    if not value or not _VALID_CANONICAL_PROJECT_RE.match(value):
        return ""
    return value


def _normalize(name: str) -> str:
    """Backward-compatible alias for :func:`canonicalize_project_name`."""
    return canonicalize_project_name(name)


def normalize_project_name(name: str) -> str:
    """Alias for :func:`canonicalize_project_name`."""
    return canonicalize_project_name(name)


def sanitize_project_name(project: str | None, *, fallback: str = "default") -> str:
    """Normalize *project* and fall back to *fallback* if empty, invalid, or a >=24-char hex hash."""
    if not project or not isinstance(project, str):
        return fallback
    stripped = project.strip()
    if not stripped:
        return fallback
    if stripped == "*":
        return "*"
    if stripped.lower() == "all":
        return "all"
    if not is_valid_project_name(stripped):
        return fallback
    resolved = resolve_alias(stripped)
    if resolved and is_valid_project_name(resolved):
        norm = canonicalize_project_name(resolved)
        if norm:
            return norm
    norm = canonicalize_project_name(stripped)
    return norm or fallback


# ---------------------------------------------------------------------------
# Core inference
# ---------------------------------------------------------------------------


def infer_project_name(cwd: str | None = None) -> str:
    """Infer project name from directory, zero-config.

    Priority:
      1. .tm.toml [project].name
      2. Git repo basename (normalized)
      3. Directory basename (normalized)

    Returns a non-empty string. Falls back to "default" if all methods fail.
    """
    cwd = cwd or os.getcwd()

    # 1. .tm.toml
    tm_config = read_tm_toml(cwd)
    if tm_config and tm_config.get("name"):
        norm = _normalize(tm_config["name"])
        if norm:
            return norm

    # 2. Git repo name
    git_name = _git_repo_name(cwd)
    if git_name:
        norm = _normalize(git_name)
        if norm:
            return norm

    # 3. Directory basename
    dir_name = os.path.basename(os.path.abspath(cwd))
    if dir_name:
        norm = _normalize(dir_name)
        if norm:
            return norm

    # Last resort
    return "default"


def resolve_project(cwd: str | None = None) -> str:
    """Resolve project name for *cwd* (alias for :func:`infer_project_name`)."""
    return infer_project_name(cwd)


def _prompt_matches_keyword(prompt_lower: str, keyword: str) -> bool:
    """Check if *keyword* appears in *prompt_lower* with ASCII identifier boundaries."""
    kw = (keyword or "").strip().lower()
    if len(kw) < 2:
        return False
    pattern = rf"(?<![a-z0-9_-]){re.escape(kw)}(?![a-z0-9_-])"
    return bool(re.search(pattern, prompt_lower))


_WORKTREE_SUFFIX_TOKENS = frozenset(
    {
        "wt",
        "worktree",
        "feature",
        "feat",
        "fix",
        "bugfix",
        "hotfix",
        "opt",
        "tmp",
        "temp",
        "test",
        "review",
        "exp",
        "release",
    }
)


def match_file_to_candidate_root(
    file_path: str,
    candidate_roots: list[str],
) -> str | None:
    """Match a target file path to one of *candidate_roots*, including external Git worktrees.

    Safety rules against false positives (e.g. ``sdk`` vs ``sdk-proto``, ``mobile`` vs
    ``mobile-sdk-ios``, or leaf filenames like ``agent-common-notes.md``):
      1. Direct root containment (longest root path wins).
      2. Exact directory ancestor segment ``/<repo_basename>/`` (longest basename wins).
      3. External worktree directory segment ``/<repo_basename>-<suffix>/`` ONLY on
         directory ancestors (never leaf file names with extensions unless the path
         itself is an existing directory):
           - If the ancestor directory exists on disk:
             * ``.git`` is a directory -> standalone main repo, NEVER match as a worktree;
             * ``.git`` is a file -> verify ``gitdir: .../<main>/.git/worktrees/...`` points
               to a main repository whose basename matches ``repo_basename``.
           - If the ancestor directory does not exist on disk (e.g. synthetic test paths
             or cleaned ``/tmp`` worktrees), require ``<suffix>`` to contain a digit
             (e.g. ``559``, ``559-opt2``, ``wt1``) or start with an explicit worktree token
             (``wt``, ``worktree``, ``feature``, ``opt``, ``fix``, etc.), preventing
             ``sdk-proto`` or ``mobile-sdk-ios`` from matching ``sdk`` or ``mobile``.
    """
    raw_tf = (file_path or "").strip()
    if not raw_tf or not candidate_roots:
        return None

    clean_roots = [r.strip().rstrip("/") for r in candidate_roots if r and r.strip()]
    if not clean_roots:
        return None

    roots_by_path_len = sorted(clean_roots, key=len, reverse=True)
    roots_by_name_len = sorted(clean_roots, key=lambda r: len(Path(r).name), reverse=True)

    tf_clean = raw_tf.rstrip("/")
    tf_path = Path(tf_clean)
    tf_norm = str(tf_path)

    # 1. Direct containment
    for root in roots_by_path_len:
        root_norm = str(Path(root))
        if (
            tf_clean == root
            or tf_clean.startswith(root + "/")
            or tf_norm == root_norm
            or tf_norm.startswith(root_norm.rstrip("/") + "/")
        ):
            return root

    # 2. Exact directory ancestor segment /<repo_basename>/
    # Exclude leaf file name unless raw_tf ended with '/' or is an existing directory.
    is_dir_target = raw_tf.endswith("/") or tf_path.is_dir()
    dir_target_str = tf_clean + "/" if is_dir_target else str(tf_path.parent).rstrip("/") + "/"
    for root in roots_by_name_len:
        bname = Path(root).name
        if bname and f"/{bname}/" in dir_target_str:
            return root

    # 3. External worktree directory segment /<repo_basename>-<suffix>/
    ancestor_target = tf_path if is_dir_target else tf_path.parent
    ancestors: list[Path] = []
    cur = ancestor_target
    while True:
        if cur.name and cur.name not in (".", "/"):
            ancestors.append(cur)
        if cur.parent == cur:
            break
        cur = cur.parent

    for anc in ancestors:
        seg = anc.name
        seg_lower = seg.lower()
        for root in roots_by_name_len:
            bname = Path(root).name
            if len(bname) < 3:
                continue
            prefix = bname.lower() + "-"
            if not seg_lower.startswith(prefix):
                continue
            suffix = seg[len(prefix) :]
            if not suffix:
                continue

            if anc.is_absolute() and anc.exists():
                dot_git = anc / ".git"
                if dot_git.is_dir():
                    # Standalone repository (e.g. sdk-proto/.git/) — never treat as worktree of xsdk
                    continue
                if dot_git.is_file():
                    try:
                        first_line = dot_git.read_text(encoding="utf-8", errors="replace").splitlines()[0].strip()
                        if first_line.startswith("gitdir:"):
                            gitdir_raw = first_line[len("gitdir:") :].strip()
                            gitdir_path = Path(gitdir_raw)
                            if not gitdir_path.is_absolute():
                                gitdir_path = (anc / gitdir_path).resolve()
                            # Expect .../<main-repo>/.git/worktrees/<wt-name>
                            if (
                                gitdir_path.parent.name == "worktrees"
                                and gitdir_path.parent.parent.name == ".git"
                            ):
                                owner_repo = gitdir_path.parent.parent.parent.name
                                if owner_repo.lower() == bname.lower():
                                    return root
                            continue
                    except Exception:
                        continue
                # Existing ordinary directory without .git file: require explicit worktree suffix shape
            first_tok = re.split(r"[-_.]", suffix.lower(), maxsplit=1)[0]
            if any(ch.isdigit() for ch in suffix) or first_tok in _WORKTREE_SUFFIX_TOKENS:
                return root

    return None


def resolve_multi_root_project(
    workspace_roots: list[str] | None = None,
    prompt: str = "",
    target_files: list[str] | None = None,
    sticky_project: str = "",
    config_project: str = "",
    tenant_id: Any | None = None,
) -> tuple[str, bool]:
    """Resolve active project across multi-root workspaces.

    Returns ``(resolved_project, is_explicit)`` where ``is_explicit`` is ``True``
    if resolved via ``config_project``, single ``workspace_roots``,
    ``target_files``, or ``prompt`` explicit match, and ``False`` if resolved
    via ``sticky_project`` or multi-root fallback ``workspace_roots[0]``.
    """
    # 1. Explicit config_project override
    if config_project and config_project != "default":
        norm_cfg = normalize_project_name(config_project)
        if norm_cfg and norm_cfg != "default":
            return (norm_cfg, True)

    # 2. Candidate roots (non-empty)
    candidate_roots = [r.strip() for r in (workspace_roots or []) if r and r.strip()]

    # 3. Check target_files against candidate roots (including verified external worktrees)
    if target_files and candidate_roots:
        for tf in target_files:
            matched_root = match_file_to_candidate_root(tf, candidate_roots)
            if matched_root:
                return (resolve_project(cwd=matched_root), True)

    # 4. Check prompt (if non-empty)
    if prompt and prompt.strip():
        prompt_lower = prompt.lower()

        # 4a. Direct root path or /{root_name}/ mention in prompt
        for root in candidate_roots:
            root_name = Path(root).name
            if (root and root.lower() in prompt_lower) or (
                root_name and f"/{root_name.lower()}/" in prompt_lower
            ):
                return (resolve_project(cwd=root), True)

        # 4b. Keyword/alias match for candidate roots
        shorthand_aliases = get_effective_shorthand_aliases(tenant_id=tenant_id)
        for root in candidate_roots:
            proj = resolve_project(cwd=root)
            raw_basename = Path(root).name.lower()
            basename = normalize_project_name(Path(root).name)
            proj_hyphen = proj.replace("_", "-")
            basename_hyphen = basename.replace("_", "-")

            keywords: list[str] = [
                proj,
                basename,
                proj_hyphen,
                basename_hyphen,
                raw_basename,
            ]
            for lookup_key in (proj, basename, proj_hyphen, basename_hyphen, raw_basename):
                keywords.extend(shorthand_aliases.get(lookup_key, []))
            keywords.extend(
                alias
                for alias, canonical in _aliases.items()
                if canonical in (proj, basename, proj_hyphen, basename_hyphen)
                or normalize_project_name(canonical) in (proj, basename)
            )

            seen: set[str] = set()
            for kw in keywords:
                kw_lower = kw.lower()
                if len(kw_lower) < 2 or kw_lower in seen:
                    continue
                seen.add(kw_lower)
                if _prompt_matches_keyword(prompt_lower, kw_lower):
                    return (proj, True)

        # 4c. Shorthand or registered alias match even when workspace_roots is empty / unmatched
        for canonical, aliases in shorthand_aliases.items():
            for kw in [canonical, *aliases]:
                if len(kw) >= 2 and _prompt_matches_keyword(prompt_lower, kw):
                    return (normalize_project_name(canonical), True)
        for alias, canonical in _aliases.items():
            for kw in (alias, canonical):
                if len(kw) >= 2 and _prompt_matches_keyword(prompt_lower, kw):
                    return (normalize_project_name(canonical), True)

    # 5. Single candidate root
    if len(candidate_roots) == 1:
        return (resolve_project(cwd=candidate_roots[0]), True)

    # 6. Sticky session project
    if sticky_project and sticky_project != "default":
        norm_sticky = normalize_project_name(sticky_project)
        if norm_sticky and norm_sticky != "default":
            return (norm_sticky, False)

    # 7. Multi-root fallback to first root
    if candidate_roots:
        return (resolve_project(cwd=candidate_roots[0]), False)

    # 8. Final fallback
    return (resolve_project(), False)


def infer_project_with_aliases(cwd: str | None = None) -> dict[str, Any]:
    """Infer project name + aliases from directory.

    Returns:
      {"name": "team_doc", "aliases": ["team_memory"]}
    """
    cwd = cwd or os.getcwd()
    name = infer_project_name(cwd)

    aliases: list[str] = []
    tm_config = read_tm_toml(cwd)
    if tm_config and tm_config.get("aliases"):
        aliases = tm_config["aliases"]

    return {"name": name, "aliases": aliases}


# ---------------------------------------------------------------------------
# Client config (~/.config/tm/config.toml)
# ---------------------------------------------------------------------------

_CLIENT_CONFIG_PATH = Path.home() / ".config" / "tm" / "config.toml"


def load_client_config() -> dict[str, Any]:
    """Load client configuration from ~/.config/tm/config.toml.

    Returns dict with sections: server, llm, conversation, wiki, project_aliases.
    Returns empty dict if file does not exist or is unreadable.
    """
    try:
        if not _CLIENT_CONFIG_PATH.is_file():
            return {}
        try:
            import tomllib
        except ImportError:
            try:
                import tomli as tomllib  # type: ignore[no-redef]
            except ImportError:
                logger.debug("No TOML parser available for %s", _CLIENT_CONFIG_PATH)
                return {}

        with open(_CLIENT_CONFIG_PATH, "rb") as f:
            return tomllib.load(f)
    except Exception as e:
        logger.warning("Failed to parse %s: %s", _CLIENT_CONFIG_PATH, e)
        return {}


def find_project_root(start: str | None = None) -> str:
    """Walk up from start to find project root (contains .git or pyproject.toml)."""
    current = Path(start or os.getcwd())
    for parent in [current] + list(current.parents):
        if (parent / ".git").exists() or (parent / "pyproject.toml").exists():
            return str(parent)
    return str(current)


def load_dotenv_if_exists(start: str | None = None) -> None:
    """Load .env from project root if it exists.

    Walks up from *start* (or cwd) to find the project root, then loads
    .env if present.  Safe to call multiple times — dotenv skips already-set
    variables by default (override=False).
    """
    root = find_project_root(start)
    env_path = os.path.join(root, ".env")
    if os.path.isfile(env_path):
        try:
            from dotenv import load_dotenv as _load_dotenv

            _load_dotenv(env_path)
        except ImportError:
            pass


def get_server_url() -> str:
    """Get TM server URL from config or env."""
    from team_memory.client_config import get_server_url as _get_url

    return _get_url()


def get_api_key() -> str:
    """Get TM API key from env > config."""
    from team_memory.client_config import get_api_key as _get_key

    return _get_key()
