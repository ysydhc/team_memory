"""Unit tests for the rule-based query noise classifier.

The classifier must be CONSERVATIVE: flag obvious noise, never flag a genuine
(even if short) retrieval query. False positives hide real searches, which is
worse than letting a noise row slip into stats.
"""

from __future__ import annotations

import pytest

from team_memory.daemon.refinement.query_noise import NoiseReason, classify_noise_rule


@pytest.mark.unit
class TestFlaggedAsNoise:
    """Inputs that SHOULD be flagged as rule-level noise."""

    @pytest.mark.parametrize(
        "prompt",
        [
            "",
            "   ",
            "Kill test 1",
            "kill test",
            "Pub kill 2",
            "pub kill 3",
            "/memory_save foo",
            "/feature-design-doc",
            "好的",
            "可以",
            "ok",
            "yes",
            "继续",
            "下一步",
            "出错了,重试",
            "重试",
            "1. 先做A;2. 再做B",
            "1、改配置 2、跑测试",
            "1) clean 2) rebuild",
            "/compact",
            "/more_work",
            "为什么会加这个？",
            "一句话告诉我跌了多少",
            "做哪个需求的时候引入",
            "其他的问题没有解决呢，现在看一下",
            "剩下的问题呢？",
            "全部执行",
            "[genui] Your last reply has ```ui blocks the user sees as errors:",
            "你是 Agent Observatory 的执行轨迹分析员，请分析以下增量对话窗口：",
            "【PASEO-HUB-v1 | 5f92133a | 仅覆盖下文所有通知与退出路径】",
        ],
    )
    def test_is_noise(self, prompt):
        assert classify_noise_rule(prompt) is NoiseReason.RULE


@pytest.mark.unit
class TestNotFlagged:
    """Genuine retrieval queries that must NOT be flagged (defer to LLM)."""

    @pytest.mark.parametrize(
        "prompt",
        [
            "之前怎么解决的",
            "如何配置 BannerAdLoader",
            "uiautomator dump 为什么有两个",
            "现在这个mcp的执行速度怎么样?",
            "我们先把问题搞清楚,为什么会有两个uiautomator dump?",
            "how to configure the retry handler?",
            "XAdRemoteClickHandler 的逻辑",
            "实现一下广告验证的自动化",
            # Looks like a confirmation but is long enough to carry intent
            "可以,但我想先了解之前的失败原因和排查方法",
            # A single numbered item is an instruction, not multi-step noise
            "1. 请帮我分析召回质量下降的原因",
            # Domain-specific short queries must never be swallowed by deictic short-circuit
            "开屏曝光为什么跌了",
            "激励视频倒计时怎么改",
            # Discussing Agent Observatory as a user topic must NOT be treated as automated observer noise
            "帮我在 team_doc 屏蔽「Agent Observatory」系统提示词并清理脏草稿",
        ],
    )
    def test_not_noise(self, prompt):
        assert classify_noise_rule(prompt) is None


@pytest.mark.unit
class TestEdgeCases:
    def test_confirmation_with_trailing_space(self):
        assert classify_noise_rule("  好的  ") is NoiseReason.RULE

    def test_long_confirmation_not_flagged(self):
        # >12 chars: even if it starts like a confirmation, defer to LLM
        assert classify_noise_rule("可以的话请帮我把这个问题彻底排查一遍谢谢") is None

    def test_kill_test_case_insensitive(self):
        assert classify_noise_rule("KILL TEST 5") is NoiseReason.RULE
        assert classify_noise_rule("[工作区锁定: /tmp/wt (feat)] 请修复") is NoiseReason.RULE
        assert classify_noise_rule("============================= test session starts ==========") is NoiseReason.RULE
        assert classify_noise_rule("fast-syntax-check failed on /Users/a/b.m\n" + "x" * 310) is NoiseReason.RULE

    def test_interactive_hook_fast_timeout_budget(self):
        from team_memory.hooks.core.daemon_http import _default_hook_timeout

        assert _default_hook_timeout("before_prompt") <= 2.5
        assert _default_hook_timeout("session_start") <= 2.5
        assert _default_hook_timeout("after_response") >= 8.0

    def test_shared_utils_reexport_and_layer_boundary(self):
        import subprocess
        import sys
        from pathlib import Path

        from team_memory.utils.query_noise import classify_noise_rule as utils_classify

        assert utils_classify is classify_noise_rule
        repo_root = Path(__file__).resolve().parents[1]
        proc = subprocess.run(
            [sys.executable, str(repo_root / "scripts" / "harness_import_check.py"), "--root", str(repo_root)],
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, proc.stdout + proc.stderr

    def test_automated_observer_blocked_across_read_and_draft_save(self):
        from team_memory.services.memory.ops.save import _validate_draft_payload
        from team_memory.utils.query_noise import is_automated_observer_prompt

        assert is_automated_observer_prompt("你是 Agent Observatory 的执行轨迹分析员\n请输出 JSON") is True
        assert is_automated_observer_prompt("<USER_REQUEST>\n你是 Agent Observatory 的执行轨迹分析员\n</USER_REQUEST>") is True
        assert is_automated_observer_prompt("帮我在 team_doc 屏蔽「Agent Observatory」系统提示词") is False
        err = _validate_draft_payload("你是 Agent Observatory 的执行轨迹分析员", '{"summary": "window ok"}')
        assert err is not None and "automated observer" in err
