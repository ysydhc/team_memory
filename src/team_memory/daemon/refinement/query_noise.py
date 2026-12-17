"""Rule-based noise classification for retrieval queries.

A "noise" query is a user utterance that has no real retrieval intent and
therefore should not count as a search when computing hit-rate / use-rate /
faithfulness. Examples: test commands ("Kill test 1"), confirmations ("好的"),
multi-step instructions ("1.xxx 2.xxx"), and short chit-chat.

These are PURE functions with no I/O so they can be unit-tested in isolation
and run with zero cost before any LLM fallback.

Design principle: be CONSERVATIVE. Only flag high-confidence noise. A false
negative (real query slips through) merely keeps a row in the stats; a false
positive (real query wrongly dropped) hides a genuine retrieval, which is
worse. When in doubt, return None and let the LLM gate decide.
"""

from __future__ import annotations

import re
from enum import Enum


class NoiseReason(str, Enum):
    RULE = "rule"
    LLM = "llm"


# Slash commands and confirmation words that never need retrieval.
_COMMAND_PREFIXES = (
    "/memory_archive",
    "/memory_save",
    "/memory_feedback",
    "/brainstorming",
    "/review",
    "/init",
    "/help",
    "/clear",
    "/loop",
    "/simplify",
    "/security-review",
    "/feature-design-doc",
)

# Short standalone confirmations / fillers (matched only when prompt is short).
_TRIVIAL_PATTERNS = re.compile(
    r"^(ok|okay|好|好的|可以|行|确定|确认|是的|对|对的|继续|嗯+|"
    r"continue|yes|no|不|不是|不用|got it|done|next|下一步|"
    r"出错了[,，]?重试|重试|retry|算了|等等|稍等|"
    r"(好|好的|可以|行|没问题)[,，、\s]*(开始|继续|执行|开始优化|开始执行|开始修改|继续修改|继续优化|按这个来|动手吧)?|"
    r"进入\s*phase\s*\d+)[!！。.]*$",
    re.IGNORECASE,
)

# System-level retrieval queries (agent framework, not user intent).
_SYSTEM_PROMPT_PREFIXES = (
    "review the conversation above and consider",
    "review the conversation above and update",
    "review the conversation and consider",
    "review the conversation and update",
    "the current conversation does not require",
    "you can only call memory and skill management",
    "protected skills (do not edit these):",
    "nothing to save",
    "[工作区锁定:",
    "============================= test session starts",
    "fast-syntax-check failed on ",
    "当前所有工具调用均被",
    "ios clang syntax check failed",
    "traceback (most recent call last):",
    "diff --git ",
)

_PYTEST_HEADER_RE = re.compile(r"^={3,}\s*test session starts\b", re.IGNORECASE)

# Meta-session retrospective questions (not knowledge-base retrieval).
_META_SESSION_RE = re.compile(
    r"^(本会话|当前会话|这次会话|本次会话)(做了什么|还有哪些|还要哪些|有哪些|未完成|完成了什么|工作总结|总结)",
)

# Bare project names / ticket-only tokens with no real query intent.
_BARE_PROJECT_OR_TICKET_RE = re.compile(
    r"^(?:[a-z][a-z0-9_-]{1,30}|[a-z][a-z0-9_-]{1,20}-\d{2,6}(?:\s+[a-z][a-z0-9_-]{1,30})?)$",
    re.IGNORECASE,
)

# High-signal engineering / technical identifiers that must NOT be killed by LLM IntentGate.
_TECH_SIGNAL_RE = re.compile(
    r"(?:"
    r"\b(?:iOS|Android|SDK|API|MCP|SQL|RPC|HTTP|HTTPS|JSON|YAML|Protobuf|OpenRTB|MRAID|VAST|RRF|FTS|HNSW|LLM|OOM|ANR|Crash|dSYM|ProGuard|R8|Gradle|Xcode|CocoaPods|SPM|Redis|PostgreSQL|pgvector|Docker|Alembic|Pydantic|FastAPI|Daemon|Janitor|AutoDream|Reranker|Embedding)\b"
    r"|\b[A-Z][a-z]+[A-Z][A-Za-z0-9_]*\b"  # CamelCase e.g. SampleAdSDK, FeatureFlagManager
    r"|\b[a-z][a-z0-9]*_[a-z0-9_]+\b"  # snake_case e.g. search_logs, is_noise
    r"|\b[A-Za-z0-9_-]+\.(?:py|go|kt|java|m|mm|h|swift|ts|tsx|js|yaml|yml|json|proto|sql|sh)\b"
    r")",
    re.IGNORECASE,
)


def has_technical_retrieval_signal(prompt: str) -> bool:
    """Return True if prompt contains concrete technical identifiers worth preserving."""
    stripped = (prompt or "").strip()
    if not stripped or len(stripped) < 8 or len(stripped) > 400:
        return False
    if classify_noise_rule(stripped) is not None:
        return False
    return bool(_TECH_SIGNAL_RE.search(stripped))

# Synthetic test-harness commands seen polluting the logs:
#   "Kill test 1", "Pub kill 2", "Kill test", "pub kill 3"
_TEST_COMMAND_PATTERN = re.compile(
    r"^(kill\s+test|pub\s+kill|kill\s+pub|test\s+kill)(\s+\d+)?$",
    re.IGNORECASE,
)

# Numbered multi-step instruction: starts with "1." / "1、" / "1)" and contains
# a second step marker. These are directives to the agent, not retrieval queries.
_NUMBERED_STEPS = re.compile(r"^\s*1\s*[.、)）]\s*\S")
_SECOND_STEP = re.compile(r"[;；]\s*\d\s*[.、)）]|\b2\s*[.、)）]\s*\S")

# Short-query threshold (chars): below this a query needs an identifier to
# survive, matching the historical stats predicate (char_length < 12).
_SHORT_QUERY_MAX = 12


def classify_noise_rule(prompt: str) -> NoiseReason | None:
    """Return NoiseReason.RULE if the prompt is high-confidence noise, else None.

    Returning None means "rules can't decide" — defer to the LLM intent gate.
    """
    stripped = (prompt or "").strip()
    if not stripped:
        # Empty prompt: not a retrieval; safe to flag.
        return NoiseReason.RULE

    lowered = stripped.lower()

    # 1. Slash commands.
    if any(lowered.startswith(prefix) for prefix in _COMMAND_PREFIXES):
        return NoiseReason.RULE

    # 1b. System-level prompts (agent framework, not user retrieval).
    if any(lowered.startswith(p) for p in _SYSTEM_PROMPT_PREFIXES):
        return NoiseReason.RULE

    if _PYTEST_HEADER_RE.match(stripped):
        return NoiseReason.RULE

    # 1c. Meta-session retrospective questions (not KB retrieval).
    if len(stripped) <= 60 and _META_SESSION_RE.match(stripped):
        return NoiseReason.RULE

    # 1d. Bare project name or ticket ID with no natural-language query.
    if _BARE_PROJECT_OR_TICKET_RE.match(stripped) and ("_" in stripped or "-" in stripped):
        return NoiseReason.RULE

    # 2. Synthetic test commands (Kill test N / Pub kill N).
    if _TEST_COMMAND_PATTERN.match(stripped):
        return NoiseReason.RULE

    # 3. Numbered multi-step instructions (directive to agent, not a query).
    if _NUMBERED_STEPS.match(stripped) and _SECOND_STEP.search(stripped):
        return NoiseReason.RULE

    # 4. Short confirmations / fillers.
    if len(stripped) <= _SHORT_QUERY_MAX and _TRIVIAL_PATTERNS.match(stripped):
        return NoiseReason.RULE

    # 5. Long raw prompts / CLI build-test logs (>300 chars with log/prompt markers, or >500 chars).
    if len(stripped) > 500 or (
        len(stripped) > 300
        and any(m in stripped for m in ("\n", "工作目录:", "Traceback", "fast-syntax-check", "test session starts"))
    ):
        return NoiseReason.RULE

    return None
