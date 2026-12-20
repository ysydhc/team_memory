"""tm-cli -- command-line interface for Team Memory (PEP 562 lazy package exports)."""

from __future__ import annotations

import importlib
import os
from typing import Any

_LAZY_EXPORTS: dict[str, tuple[str, str | None]] = {
    "httpx": ("httpx", None),
    # team_memory.cli.commands.admin
    "_parse_since_to_days": ("team_memory.cli.commands.admin", "_parse_since_to_days"),
    "cmd_cleanup_orphan_drafts": ("team_memory.cli.commands.admin", "cmd_cleanup_orphan_drafts"),
    "cmd_dream": ("team_memory.cli.commands.admin", "cmd_dream"),
    "cmd_metrics_show": ("team_memory.cli.commands.admin", "cmd_metrics_show"),
    "cmd_metrics_summary": ("team_memory.cli.commands.admin", "cmd_metrics_summary"),
    "cmd_queue_clear": ("team_memory.cli.commands.admin", "cmd_queue_clear"),
    "cmd_queue_list": ("team_memory.cli.commands.admin", "cmd_queue_list"),
    "cmd_queue_retry": ("team_memory.cli.commands.admin", "cmd_queue_retry"),
    "cmd_queue_stats": ("team_memory.cli.commands.admin", "cmd_queue_stats"),
    "cmd_status": ("team_memory.cli.commands.admin", "cmd_status"),
    # team_memory.cli.commands.config_project
    "_detect_project_name": ("team_memory.cli.commands.config_project", "_detect_project_name"),
    "_test_connection": ("team_memory.cli.commands.config_project", "_test_connection"),
    "cmd_config_check": ("team_memory.cli.commands.config_project", "cmd_config_check"),
    "cmd_config_init": ("team_memory.cli.commands.config_project", "cmd_config_init"),
    "cmd_config_set": ("team_memory.cli.commands.config_project", "cmd_config_set"),
    "cmd_config_show": ("team_memory.cli.commands.config_project", "cmd_config_show"),
    "cmd_project_init": ("team_memory.cli.commands.config_project", "cmd_project_init"),
    "cmd_project_list": ("team_memory.cli.commands.config_project", "cmd_project_list"),
    "cmd_project_show": ("team_memory.cli.commands.config_project", "cmd_project_show"),
    # team_memory.cli.commands.daemon
    "_ensure_postgres_backend": ("team_memory.cli.commands.daemon", "_ensure_postgres_backend"),
    "_ensure_unified_api_key": ("team_memory.cli.commands.daemon", "_ensure_unified_api_key"),
    "_ensure_web_service_up": ("team_memory.cli.commands.daemon", "_ensure_web_service_up"),
    "_resolve_alembic_paths": ("team_memory.cli.commands.daemon", "_resolve_alembic_paths"),
    "_resolve_runtime_workdir": ("team_memory.cli.commands.daemon", "_resolve_runtime_workdir"),
    "_set_env_db_mode": ("team_memory.cli.commands.daemon", "_set_env_db_mode"),
    "cmd_daemon_install": ("team_memory.cli.commands.daemon", "cmd_daemon_install"),
    "cmd_daemon_start": ("team_memory.cli.commands.daemon", "cmd_daemon_start"),
    "cmd_daemon_status": ("team_memory.cli.commands.daemon", "cmd_daemon_status"),
    "cmd_daemon_stop": ("team_memory.cli.commands.daemon", "cmd_daemon_stop"),
    "cmd_daemon_uninstall": ("team_memory.cli.commands.daemon", "cmd_daemon_uninstall"),
    "cmd_server_down": ("team_memory.cli.commands.daemon", "cmd_server_down"),
    "cmd_server_migrate": ("team_memory.cli.commands.daemon", "cmd_server_migrate"),
    "cmd_server_up": ("team_memory.cli.commands.daemon", "cmd_server_up"),
    "run_db_migrations": ("team_memory.cli.commands.daemon", "run_db_migrations"),
    # team_memory.cli.commands.eval
    "cmd_eval": ("team_memory.cli.commands.eval", "cmd_eval"),
    "cmd_ops_digest": ("team_memory.cli.commands.eval", "cmd_ops_digest"),
    "cmd_verify_staleness": ("team_memory.cli.commands.eval", "cmd_verify_staleness"),
    # team_memory.cli.commands.memory
    "cmd_archive": ("team_memory.cli.commands.memory", "cmd_archive"),
    "cmd_context": ("team_memory.cli.commands.memory", "cmd_context"),
    "cmd_feedback": ("team_memory.cli.commands.memory", "cmd_feedback"),
    "cmd_get_archive": ("team_memory.cli.commands.memory", "cmd_get_archive"),
    "cmd_import": ("team_memory.cli.commands.memory", "cmd_import"),
    "cmd_recall": ("team_memory.cli.commands.memory", "cmd_recall"),
    "cmd_save": ("team_memory.cli.commands.memory", "cmd_save"),
    "cmd_upload": ("team_memory.cli.commands.memory", "cmd_upload"),
    # team_memory.cli.commands.setup_check_uninstall
    "_check_antigravity": ("team_memory.cli.commands.setup_check_uninstall", "_check_antigravity"),
    "_check_claude": ("team_memory.cli.commands.setup_check_uninstall", "_check_claude"),
    "_check_cursor": ("team_memory.cli.commands.setup_check_uninstall", "_check_cursor"),
    "_check_hermes": ("team_memory.cli.commands.setup_check_uninstall", "_check_hermes"),
    "_check_platform": ("team_memory.cli.commands.setup_check_uninstall", "_check_platform"),
    "_hook_ok": ("team_memory.cli.commands.setup_check_uninstall", "_hook_ok"),
    "_uninstall_antigravity": ("team_memory.cli.commands.setup_check_uninstall", "_uninstall_antigravity"),
    "_uninstall_claude_code": ("team_memory.cli.commands.setup_check_uninstall", "_uninstall_claude_code"),
    "_uninstall_cursor": ("team_memory.cli.commands.setup_check_uninstall", "_uninstall_cursor"),
    "_uninstall_hermes": ("team_memory.cli.commands.setup_check_uninstall", "_uninstall_hermes"),
    "_uninstall_platform": ("team_memory.cli.commands.setup_check_uninstall", "_uninstall_platform"),
    # team_memory.cli.commands.setup_mcp
    "ALL_SETUP_PLATFORMS": ("team_memory.cli.commands.setup_mcp", "ALL_SETUP_PLATFORMS"),
    "_build_mcp_server_entry": ("team_memory.cli.commands.setup_mcp", "_build_mcp_server_entry"),
    "_check_mcp_for_platform": ("team_memory.cli.commands.setup_mcp", "_check_mcp_for_platform"),
    "_resolve_effective_scope": ("team_memory.cli.commands.setup_mcp", "_resolve_effective_scope"),
    "_resolve_mcp_config_path": ("team_memory.cli.commands.setup_mcp", "_resolve_mcp_config_path"),
    "_setup_mcp_for_platform": ("team_memory.cli.commands.setup_mcp", "_setup_mcp_for_platform"),
    "_setup_wizard": ("team_memory.cli.commands.setup_mcp", "_setup_wizard"),
    "_uninstall_mcp_for_platform": ("team_memory.cli.commands.setup_mcp", "_uninstall_mcp_for_platform"),
    "cmd_setup": ("team_memory.cli.commands.setup_mcp", "cmd_setup"),
    # team_memory.cli.commands.setup_platforms
    "_setup_antigravity": ("team_memory.cli.commands.setup_platforms", "_setup_antigravity"),
    "_setup_claude_code": ("team_memory.cli.commands.setup_platforms", "_setup_claude_code"),
    "_setup_cursor": ("team_memory.cli.commands.setup_platforms", "_setup_cursor"),
    "_setup_hermes": ("team_memory.cli.commands.setup_platforms", "_setup_hermes"),
    "_setup_platform": ("team_memory.cli.commands.setup_platforms", "_setup_platform"),
    # team_memory.cli.entrypoint
    "build_parser": ("team_memory.cli.entrypoint", "build_parser"),
    "main": ("team_memory.cli.entrypoint", "main"),
    # team_memory.cli.http_client
    "_get_api_key": ("team_memory.cli.http_client", "_get_api_key"),
    "_get_base_url": ("team_memory.cli.http_client", "_get_base_url"),
    "_get_mcp_json": ("team_memory.cli.http_client", "_get_mcp_json"),
    "_get_project": ("team_memory.cli.http_client", "_get_project"),
    "_get_queue_db_path": ("team_memory.cli.http_client", "_get_queue_db_path"),
    "_get_repo_root": ("team_memory.cli.http_client", "_get_repo_root"),
    "_headers": ("team_memory.cli.http_client", "_headers"),
    "_load_dotenv": ("team_memory.cli.http_client", "_load_dotenv"),
    "_post_mcp_json": ("team_memory.cli.http_client", "_post_mcp_json"),
    "_print_response_json": ("team_memory.cli.http_client", "_print_response_json"),
}

_ORIGINAL_ATTRS: dict[str, Any] = {}


def _bootstrap_dotenv() -> None:
    """Preserve original module-level `.env` loading without eager heavy imports."""
    def _has_env(start: str) -> bool:
        cur = os.path.abspath(start)
        while True:
            if os.path.isfile(os.path.join(cur, ".env")):
                return True
            parent = os.path.dirname(cur)
            if parent == cur:
                return False
            cur = parent

    try:
        cwd = os.getcwd()
    except OSError:
        cwd = ""
    if not ((cwd and _has_env(cwd)) or _has_env(os.path.dirname(__file__))):
        return
    try:
        from dotenv import load_dotenv

        load_dotenv(verbose=False)
    except ImportError:
        pass


_bootstrap_dotenv()


def __getattr__(name: str) -> Any:
    target = _LAZY_EXPORTS.get(name)
    if target is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module_name, attr_name = target
    mod = importlib.import_module(module_name)
    val = mod if attr_name is None else getattr(mod, attr_name)
    _ORIGINAL_ATTRS.setdefault(name, val)
    return val


def __dir__() -> list[str]:
    return sorted(set(globals().keys()) | set(__all__))


__all__ = [
    "ALL_SETUP_PLATFORMS",
    "_build_mcp_server_entry",
    "_check_antigravity",
    "_check_claude",
    "_check_cursor",
    "_check_hermes",
    "_check_mcp_for_platform",
    "_check_platform",
    "_detect_project_name",
    "_ensure_postgres_backend",
    "_ensure_unified_api_key",
    "_ensure_web_service_up",
    "_get_api_key",
    "_get_base_url",
    "_get_mcp_json",
    "_get_project",
    "_get_queue_db_path",
    "_get_repo_root",
    "_headers",
    "_hook_ok",
    "_load_dotenv",
    "_parse_since_to_days",
    "_post_mcp_json",
    "_print_response_json",
    "_resolve_alembic_paths",
    "_resolve_effective_scope",
    "_resolve_mcp_config_path",
    "_resolve_runtime_workdir",
    "_set_env_db_mode",
    "_setup_antigravity",
    "_setup_claude_code",
    "_setup_cursor",
    "_setup_hermes",
    "_setup_mcp_for_platform",
    "_setup_platform",
    "_setup_wizard",
    "_test_connection",
    "_uninstall_antigravity",
    "_uninstall_claude_code",
    "_uninstall_cursor",
    "_uninstall_hermes",
    "_uninstall_mcp_for_platform",
    "_uninstall_platform",
    "build_parser",
    "cmd_archive",
    "cmd_cleanup_orphan_drafts",
    "cmd_config_check",
    "cmd_config_init",
    "cmd_config_set",
    "cmd_config_show",
    "cmd_context",
    "cmd_daemon_install",
    "cmd_daemon_start",
    "cmd_daemon_status",
    "cmd_daemon_stop",
    "cmd_daemon_uninstall",
    "cmd_dream",
    "cmd_eval",
    "cmd_feedback",
    "cmd_get_archive",
    "cmd_import",
    "cmd_metrics_show",
    "cmd_metrics_summary",
    "cmd_ops_digest",
    "cmd_project_init",
    "cmd_project_list",
    "cmd_project_show",
    "cmd_queue_clear",
    "cmd_queue_list",
    "cmd_queue_retry",
    "cmd_queue_stats",
    "cmd_recall",
    "cmd_save",
    "cmd_server_down",
    "cmd_server_migrate",
    "cmd_server_up",
    "cmd_setup",
    "cmd_status",
    "cmd_upload",
    "cmd_verify_staleness",
    "httpx",
    "main",
    "run_db_migrations",
]
