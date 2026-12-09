"""Tests for MCP server lazy initialization, stdio lifecycle guard, and memory trimming."""

from __future__ import annotations

import subprocess
import sys


def test_server_import_skips_heavy_bootstrap_and_jieba():
    """Importing team_memory.server must not eagerly import bootstrap or jieba."""
    code = (
        "import sys; sys.path.insert(0, 'src'); "
        "import team_memory.server; "
        "assert 'team_memory.bootstrap' not in sys.modules, 'bootstrap imported eagerly'; "
        "assert 'jieba' not in sys.modules, 'jieba imported eagerly'"
    )
    res = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert res.returncode == 0, res.stderr


def test_should_exit_stdio_conditions():
    from team_memory.server import _should_exit_stdio

    # Normal active state
    assert (
        _should_exit_stdio(
            initial_ppid=1234,
            now=100.0,
            last_activity=90.0,
            idle_timeout_sec=14400.0,
            stdin_closed=False,
            current_ppid=1234,
        )
        is None
    )

    # Stdin closed
    assert (
        _should_exit_stdio(
            initial_ppid=1234,
            now=100.0,
            last_activity=99.0,
            idle_timeout_sec=14400.0,
            stdin_closed=True,
            current_ppid=1234,
        )
        == "stdin_closed"
    )

    # Parent died (reparented to PID 1 or different PPID)
    assert (
        _should_exit_stdio(
            initial_ppid=1234,
            now=100.0,
            last_activity=99.0,
            idle_timeout_sec=14400.0,
            stdin_closed=False,
            current_ppid=1,
        )
        == "parent_exited(initial=1234,current=1)"
    )

    # Idle timeout exceeded
    assert (
        _should_exit_stdio(
            initial_ppid=1234,
            now=15000.0,
            last_activity=100.0,
            idle_timeout_sec=14400.0,
            stdin_closed=False,
            current_ppid=1234,
        )
        == "idle_timeout(14400s)"
    )

    # Idle timeout disabled (0)
    assert (
        _should_exit_stdio(
            initial_ppid=1234,
            now=999999.0,
            last_activity=0.0,
            idle_timeout_sec=0.0,
            stdin_closed=False,
            current_ppid=1234,
        )
        is None
    )


def test_trim_memory_returns_non_negative_int():
    from team_memory.utils.memory_trim import trim_memory

    collected = trim_memory()
    assert isinstance(collected, int)
    assert collected >= 0
