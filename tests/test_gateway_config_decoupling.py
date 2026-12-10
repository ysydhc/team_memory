"""Unit tests for LLM gateway URL decoupling and ${VAR:-default} YAML interpolation."""

from __future__ import annotations

from pathlib import Path

import pytest

from team_memory.client_config import ClientConfig
from team_memory.config.llm import (
    PUBLIC_DEFAULT_LLM_BASE_URL,
    EntityExtractionConfig,
    resolve_default_llm_base_url,
)
from team_memory.config.settings import _resolve_env_vars
from team_memory.daemon.integration.intent_gate import IntentGate
from team_memory.daemon.quality.faithfulness_judge import FaithfulnessJudge
from team_memory.daemon.runtime.config import load_config


def _clear_gateway_env(monkeypatch: pytest.MonkeyPatch) -> None:
    for key in (
        "GATEWAY_BASE_URL",
        "TM_LLM_BASE_URL",
        "TEAM_MEMORY_LLM__BASE_URL",
        "OPENAI_BASE_URL",
        "FAITHFULNESS_LLM_BASE_URL",
        "INTENT_GATE_LLM_BASE_URL",
        "ARENA_LLM_BASE_URL",
        "ARCHIVE_JUDGE_LLM_BASE_URL",
    ):
        monkeypatch.delenv(key, raising=False)


def test_public_fallback_when_env_unset(monkeypatch: pytest.MonkeyPatch) -> None:
    _clear_gateway_env(monkeypatch)
    assert resolve_default_llm_base_url() == PUBLIC_DEFAULT_LLM_BASE_URL
    assert EntityExtractionConfig().base_url == PUBLIC_DEFAULT_LLM_BASE_URL


def test_gateway_env_priority_chain(monkeypatch: pytest.MonkeyPatch) -> None:
    _clear_gateway_env(monkeypatch)
    monkeypatch.setenv("GATEWAY_BASE_URL", "https://custom-gw.internal/v1")
    assert resolve_default_llm_base_url() == "https://custom-gw.internal/v1"
    assert FaithfulnessJudge()._base_url == "https://custom-gw.internal/v1"
    assert IntentGate()._base_url == "https://custom-gw.internal/v1"

    monkeypatch.setenv("FAITHFULNESS_LLM_BASE_URL", "https://judge-gw.internal/v1/")
    assert FaithfulnessJudge()._base_url == "https://judge-gw.internal/v1"


def test_yaml_env_var_default_syntax(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    _clear_gateway_env(monkeypatch)
    assert (
        _resolve_env_vars("${GATEWAY_BASE_URL:-https://api.openai.com/v1}")
        == "https://api.openai.com/v1"
    )

    monkeypatch.setenv("GATEWAY_BASE_URL", "https://override.example.com/v1")
    assert (
        _resolve_env_vars("${GATEWAY_BASE_URL:-https://api.openai.com/v1}")
        == "https://override.example.com/v1"
    )

    daemon_yaml = tmp_path / "config.yaml"
    daemon_yaml.write_text(
        'refinement:\n  base_url: "${GATEWAY_BASE_URL:-https://api.openai.com/v1}"\n',
        encoding="utf-8",
    )
    cfg = load_config(str(daemon_yaml))
    assert cfg.refinement.base_url == "https://override.example.com/v1"


def test_client_config_honors_gateway_base_url(monkeypatch: pytest.MonkeyPatch) -> None:
    _clear_gateway_env(monkeypatch)
    monkeypatch.setattr("team_memory.client_config._read_config_toml", lambda: {})
    monkeypatch.setattr("team_memory.client_config._load_dotenv", lambda: None)

    cfg_default = ClientConfig.load()
    assert cfg_default.llm.base_url == PUBLIC_DEFAULT_LLM_BASE_URL

    monkeypatch.setenv("GATEWAY_BASE_URL", "https://corp-gateway.example.com/v1")
    cfg_override, sources = ClientConfig.load_with_sources()
    assert cfg_override.llm.base_url == "https://corp-gateway.example.com/v1"
    assert sources["llm.base_url"] == "env: GATEWAY_BASE_URL"
