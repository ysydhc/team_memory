"""Rule-based noise classification for retrieval queries.

A "noise" query is a user utterance that has no real retrieval intent and
therefore should not count as a search when computing hit-rate / use-rate /
faithfulness. Examples: test commands ("Kill test 1"), confirmations ("好的"),
multi-step instructions ("1.xxx 2.xxx"), and short chit-chat.

These are PURE functions with no I/O so they can be shared safely across
hooks/, services/, and daemon/ without cross-layer coupling, unit-tested in
isolation, and run with zero cost before any LLM fallback.
"""

from __future__ import annotations

import json
import re
from enum import Enum


class NoiseReason(str, Enum):
    RULE = "rule"
    LLM = "llm"


# Slash commands and confirmation words that never need retrieval.
_COMMAND_PREFIXES = (
    "/memory_archive",
    "/memory-archive",
    "/memory_experience",
    "/memory-experience",
    "/memory_save",
    "/memory_feedback",
    "/more_work",
    "/more-work",
    "/brainstorming",
    "/review",
    "/init",
    "/help",
    "/clear",
    "/compact",
    "/goal",
    "/plan",
    "/boost",
    "/learn",
    "/swarm",
    "/schedule",
    "/grill-me",
    "/teamwork",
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

# Automated background observer / bridge / helper prompts that must neither recall nor pollute drafts.
_AUTOMATED_OBSERVER_PREFIXES = (
    "你是 agent observatory 的执行轨迹分析员",
    "you are an agent observatory trajectory analyst",
    "generate a concise, specific task title",
    "【paseo-hub-v",
    "[paseo-hub-v",
    "观测台分析 ·",
    "【巡检归档】",
    "执行 teammemory 每日工作日巡检",
    "执行日常自动化研发驾驶舱晨报",
)

SYSTEM_HELPER_PROJECTS = frozenset({"title_helper", "title-helper"})

_LEADING_WRAPPER_TAG_RE = re.compile(
    r"^(?:\s*</?(?:USER_REQUEST|SYSTEM_MESSAGE|ADDITIONAL_METADATA)\b[^>]*>\s*)+",
    re.IGNORECASE,
)

# System-level retrieval queries (agent framework, not user intent).
_SYSTEM_PROMPT_PREFIXES = (
    *_AUTOMATED_OBSERVER_PREFIXES,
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
    "sdk-fast-check failed",
    "codex-review 返回退出码",
    "当前所有工具调用均被",
    "ios clang syntax check failed",
    "traceback (most recent call last):",
    "diff --git ",
    "<context_summary>",
    "[genui] your last reply has",
    "上一次回复未通过报告校验",
)

_PYTEST_HEADER_RE = re.compile(r"^={3,}\s*test session starts\b", re.IGNORECASE)

# Negative unit-test sentinel identifiers that occasionally leak into recall/search_logs.
_TEST_SENTINEL_RE = re.compile(
    r"(?:(?<![a-z0-9_-])adx--559(?![a-z0-9_-])"
    r"|(?<![a-z0-9_])nonexistent_symbol_xyz(?![a-z0-9_])"
    r"|(?<![a-z0-9_-])adx-sdk-999999(?![a-z0-9_-]))",
    re.IGNORECASE,
)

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
    r"\b(?:iOS|Android|SDK|API|MCP|SQL|RPC|HTTP|HTTPS|JSON|YAML|Protobuf|OpenRTB|MRAID|VAST|RRF|FTS|HNSW|LLM|OOM|ANR|Crash|dSYM|ProGuard|R8|Gradle|Xcode|CocoaPods|SPM|Redis|PostgreSQL|pgvector|Docker|Alembic|Pydantic|FastAPI|Daemon|Janitor|AutoDream|Reranker|Embedding|Worktree|Hook|Hooks|Paseo|Orca|iCode|iCafe|iPipe)\b"
    r"|\b[A-Z][a-z]+[A-Z][A-Za-z0-9_]*\b"  # CamelCase e.g. SampleAdSDK, FeatureFlagManager
    r"|\b[a-z][a-z0-9]*_[a-z0-9_]+\b"  # snake_case e.g. search_logs, is_noise
    r"|\b[A-Za-z0-9_-]+\.(?:py|go|kt|java|m|mm|h|swift|ts|tsx|js|yaml|yml|json|proto|sql|sh)\b"
    r"|(?:排查|报错|崩溃|闪退|卡顿|死锁|超时|弱网|缓存|真机|覆盖率|云控|埋点|竞价|上报|归因|聚合|混淆|门禁|发版|合入|构建|编译|回放|抓包|漏斗|去重|召回|向量|检索|经验库|工作流|插件|提交记录)"
    r")",
    re.IGNORECASE,
)


_CODE_FENCE_START_RE = re.compile(r"^```(?:json)?\s*", re.IGNORECASE)
_CODE_FENCE_END_RE = re.compile(r"\s*```$")
_JSON_TITLE_KEY_RE = re.compile(r'"title"\s*:\s*"')
_JSON_BRANCH_KEY_RE = re.compile(r'"branch"\s*:\s*"')


def _is_workspace_metadata_json(text: str | None) -> bool:
    """Return True if *text* is an auxiliary workspace title+branch JSON payload."""
    if not text:
        return False
    cleaned = _LEADING_WRAPPER_TAG_RE.sub("", str(text).strip())
    for tag in ("<USER_REQUEST>", "</USER_REQUEST>", "<user_request>", "</user_request>"):
        cleaned = cleaned.replace(tag, "")
    cleaned = cleaned.strip()
    if not cleaned:
        return False
    cleaned = _CODE_FENCE_START_RE.sub("", cleaned)
    cleaned = _CODE_FENCE_END_RE.sub("", cleaned).strip()
    if not cleaned.startswith("{"):
        return False

    try:
        parsed = json.loads(cleaned)
    except Exception:
        parsed = None

    if isinstance(parsed, dict):
        return (
            len(parsed) <= 6
            and isinstance(parsed.get("title"), str)
            and isinstance(parsed.get("branch"), str)
        )

    # Handle truncated query previews (e.g. search_logs truncated mid-JSON).
    return (
        len(cleaned) <= 600
        and bool(_JSON_TITLE_KEY_RE.search(cleaned))
        and bool(_JSON_BRANCH_KEY_RE.search(cleaned))
    )


def is_automated_observer_prompt(text: str | None) -> bool:
    """Return True if *text* starts with a known background observer / hub / helper system prompt."""
    if _is_workspace_metadata_json(text):
        return True
    cleaned = _LEADING_WRAPPER_TAG_RE.sub("", str(text or "").strip())
    for tag in ("<USER_REQUEST>", "</USER_REQUEST>", "<user_request>", "</user_request>"):
        cleaned = cleaned.replace(tag, "")
    cleaned = cleaned.lstrip("#*`> \t\r\n").lower()
    if not cleaned:
        return False
    return any(cleaned.startswith(p) for p in _AUTOMATED_OBSERVER_PREFIXES)


def is_system_helper_session(
    prompt: str | None = None,
    *,
    project: str | None = None,
) -> bool:
    """Return True if the session/prompt belongs to an internal auxiliary agent helper."""
    if project:
        proj_clean = str(project).strip().lower()
        if proj_clean in SYSTEM_HELPER_PROJECTS or proj_clean.replace("-", "_") in SYSTEM_HELPER_PROJECTS:
            return True
    return is_automated_observer_prompt(prompt)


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

# Guard words that indicate historical recall intent or concrete domain entities;
# if any of these appear (or any ASCII identifier >=2 chars), never treat as pure deictic noise.
_RECALL_OR_DOMAIN_GUARD_RE = re.compile(
    r"(?:[A-Za-z]{2,}"
    r"|之前|上次|以前|历史|经验|排查|原因|根因|架构|设计"
    r"|广告|开屏|激励|插屏|信息流|横幅|归因|曝光|点击|转化|填充|竞价|预算|漏斗|埋点"
    r"|崩溃|闪退|卡顿|内存|协议|实验|词表|云控|沙盒|模拟器|真机|证书|签名|混淆"
    r"|构建|编译|流水线|卡片|排期|周报|权限|缓存|超时|重试|队列|状态机"
    r"|数据库|索引|向量|召回|归档|钩子|技能|工作树|分支)"
)

# High-confidence context-only deictic follow-ups / directives (<= 32 chars, zero domain/ASCII entities).
_DEICTIC_FOLLOWUP_RE = re.compile(
    r"^(?:"
    r"(?:为什么会?|怎么会?)(?:加|写|有|改|删|多|少|留)了?(?:这个|那个|这些|这一行|这段|这块)"
    r"|(?:一句话|简单|直接)?(?:告诉我|说一下|讲讲)?(?:跌了|涨了|少了|多了|慢了|快了|差了|省了)多少"
    r"|(?:这是|是)?(?:做|在)?哪个需求(?:的时候|里)?引入的?"
    r"|(?:其他|剩下|其余)的?问题.*(?:没解决|没改|还没|呢|看一下|看看)"
    r"|(?:全部执行|都执行|按第?[一二三123]个方案来?|选方案[一二三123]|现在看一下|帮我看一下)"
    r")[?？!！。.\s]*$"
)


_WORKTREE_PATH_RE = re.compile(
    r"(?:[A-Za-z0-9_./~-]*/)?Work/worktrees/[^\s\"'`,;)\]]+",
)
_EPHEMERAL_TMP_PATH_RE = re.compile(
    r"(?:/private/var/folders/[^\s\"'`,;)\]]+"
    r"|/var/folders/[^\s\"'`,;)\]]+"
    r"|/private/tmp/[^\s\"'`,;)\]]+"
    r"|(?<![A-Za-z0-9_.-])/tmp/[^\s\"'`,;)\]]+)",
)


def normalize_ephemeral_paths_in_query(query: str) -> str:
    """Normalize ephemeral temp/worktree paths in retrieval queries for cache & dedup reuse.

    Replaces dynamic per-run paths such as ``/private/var/folders/...``, ``/tmp/...``,
    and ``.../Work/worktrees/...`` with stable ``<TMP_PATH>`` / ``<WORKTREE>`` tokens.
    """
    if not query or not isinstance(query, str):
        return query or ""
    normalized = _WORKTREE_PATH_RE.sub("<WORKTREE>", query)
    normalized = _EPHEMERAL_TMP_PATH_RE.sub("<TMP_PATH>", normalized)
    return normalized


def classify_noise_rule(prompt: str) -> NoiseReason | None:
    """Return NoiseReason.RULE if the prompt is high-confidence noise, else None.

    Returning None means "rules can't decide" — defer to the LLM intent gate.
    """
    stripped = (prompt or "").strip()
    if not stripped:
        return NoiseReason.RULE

    lowered = stripped.lower()

    # 1. Slash commands.
    if any(lowered.startswith(prefix) for prefix in _COMMAND_PREFIXES):
        return NoiseReason.RULE

    # 1b. System-level prompts & internal auxiliary helper prompts (agent framework, not user retrieval).
    if any(lowered.startswith(p) for p in _SYSTEM_PROMPT_PREFIXES) or is_automated_observer_prompt(stripped):
        return NoiseReason.RULE

    if _PYTEST_HEADER_RE.match(stripped):
        return NoiseReason.RULE

    if _TEST_SENTINEL_RE.search(stripped):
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

    # 4b. Context-dependent deictic short follow-ups with zero domain/technical entities.
    if (
        len(stripped) <= 32
        and not _RECALL_OR_DOMAIN_GUARD_RE.search(stripped)
        and _DEICTIC_FOLLOWUP_RE.match(stripped)
    ):
        return NoiseReason.RULE

    # 5. Long raw prompts / CLI build-test logs (>300 chars with log/prompt markers, or >500 chars).
    if len(stripped) > 500 or (
        len(stripped) > 300
        and any(m in stripped for m in ("\n", "工作目录:", "Traceback", "fast-syntax-check", "test session starts"))
    ):
        return NoiseReason.RULE

    return None
