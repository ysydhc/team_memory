"""Shared constants, prompts, persistence, and locking helpers for AutoDream."""

from __future__ import annotations

import fcntl
import json
import logging
import os
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from team_memory.daemon.integration.tm_sink import _daemon_context as _default_daemon_context

logger = logging.getLogger("daemon.auto_dream")

# Default cache directory and state files
_CACHE_DIR = Path(os.path.expanduser("~/.cache/tm-pipeline"))
_LAST_DREAM_FILE = _CACHE_DIR / "last_dream.txt"
_LAST_DREAM_STATS_FILE = _CACHE_DIR / "last_dream_stats.json"
_LOCK_FILE = _CACHE_DIR / "auto_dream.lock"

_CONSOLIDATE_SYSTEM_PROMPT = """\
You are AutoDream, an offline semantic memory consolidation engine for a software engineering knowledge base.
Given a cluster of related technical experiences (each with id, title, problem, solution, tags, created_at,
quality_tier, is_pinned, epistemic_tier, staleness_status, evidence_anchors, recall_count, used_count),
choose ONE action:

1. "MERGE": Experiences are near-duplicates or complementary facets of the SAME stable solution/fact.
   - Rewrite into ONE compact, high-signal experience (DO NOT concatenate with "---" or repeat boilerplate).
   - Temporal normalization: convert relative time phrases ("yesterday", "last week", "recently", "today",
     "昨天", "上周", "最近", "今天") into absolute dates (YYYY-MM-DD) anchored to each item's created_at.
   - Choose `primary_id` (MUST prefer is_pinned=true, quality_tier="Gold", or fresh epistemic_tier="verified";
     otherwise highest quality/adoption). Put remaining IDs in `secondary_ids`.
2. "SUPERSEDE": Experiences conflict or a newer/fresh experience replaces an older or `possibly_stale` approach
   (e.g., library migration, changed config, fixed misconception, updated API, deleted/refactored anchored files).
   - Pay special attention to items marked `staleness_status="possibly_stale"`: prioritize verifying whether a newer
     `fresh` experience in the cluster supersedes them.
   - Choose `winner_id` (the accurate/current experience) and `superseded_ids` (obsolete/contradicted ones;
     NEVER supersede an item with is_pinned=true, quality_tier="Gold", or fresh epistemic_tier="verified").
3. "KEEP_BOTH": Experiences apply to different scopes, constraints, or distinct problems — keep untouched.

Respond with ONLY valid JSON matching this schema:
{
  "action": "MERGE" | "SUPERSEDE" | "KEEP_BOTH",
  "reason": "concise explanation",
  "primary_id": "<id, required for MERGE>",
  "secondary_ids": ["<id>", ...],
  "merged": {
    "title": "<concise title>",
    "problem": "<distilled problem>",
    "solution": "<distilled, non-redundant solution with absolute dates>",
    "tags": ["tag1", "tag2"]
  },
  "winner_id": "<id, required for SUPERSEDE>",
  "superseded_ids": ["<id>", ...]
}"""

_DISTILL_SYSTEM_PROMPT = """\
You are AutoDream's knowledge distiller. Synthesize the given cluster of related experiences
from the same project into a concise, actionable Project Playbook.
Rules:
- Only distill if the cluster forms a coherent reusable operational/architectural theme;
  otherwise set should_distill=false.
- Focus on invariants, recommended workflow, pitfalls to avoid, and verified commands/configs.
- Convert relative dates to YYYY-MM-DD based on created_at.
- Keep the solution strictly concise (under 1200 tokens, bullet points, zero fluff).
- Respond with ONLY valid JSON:
{
  "should_distill": true | false,
  "reason": "brief explanation",
  "title": "[Playbook] <project>: <topic>",
  "problem": "<when to consult this playbook>",
  "solution": "<compact structured markdown playbook>",
  "tags": ["playbook", "auto-dream", ...]
}"""

_PERSONA_CONSOLIDATE_SYSTEM_PROMPT = """\
你是 TeamMemory AutoDream 的个人画像聚类压缩与冲突调和引擎。
输入是一组语义相近、同主题或存在潜在冲突的用户偏好记录
（可能跨 coding/debugging/research/writing/general），请你做出决策：
1. "MERGE"：
   - 同义/互补：多条记录表达同一核心习惯或互补侧面，合并提炼为 1 条高密度、去业务名词的独立准则；
   - 规则冲突：若多条记录在行为要求上互相打架（如一条要求“免打扰不提问”，
     另一条要求“主动提问对齐”），禁止保留矛盾，必须按触发场景进行**条件化合并**
     （例如“需求边界模糊时主动提问对齐，方案探索与自主自审阶段免打扰不中断”）。
   - 合并后中文 <= 72 字，禁止用分号堆砌超过 2 个子句。
2. "KEEP_SEPARATE"：若各条记录实际上针对完全独立的不同维度且互不冲突，保持不合并。

只输出合法 JSON：
{
  "action": "MERGE" | "KEEP_SEPARATE",
  "reason": "简短原因",
  "merged_content": "<合并后的单句高密度原则，<=72字>",
  "persona": "coding" | "debugging" | "research" | "writing" | "general"
}"""

_PERSONA_RECONCILE_SYSTEM_PROMPT = """\
你是 TeamMemory AutoDream 的个人画像全局一致性审计器（Conflict & Residual Dedup Auditor）。
输入是同一用户当前保留的全部 static 个人偏好列表（含 id、persona、priority、content）。
请全局扫描并仅找出**确凿无疑**的以下两类问题（宁缺毋滥，每次最多输出 6 组）：
1. "conflict"（直接互相矛盾/打架的规则对）：例如一条要求“过程中免打扰不提问”，
   另一条要求“鼓励主动频繁提问”；必须按不同触发场景做**条件化合并**（<= 72 字）。
2. "duplicate"（跨 persona 漏网的高度同义重复对）：例如两条在不同 persona 下反复强调
   同一条铁律（如都在说“改完代码必须实测验证，严禁未经验证交付”）；合并为 1 条高密度准则（<= 72 字）。

硬约束：
- 每条记录 id 在全部组中最多只能出现一次；
- `primary_id` 必须优先选择列表中 priority 更高或更核心的 id，`secondary_ids` 放被吸收的其余 id；
- 若不存在确凿冲突或明显重复，必须返回空数组 `{"merges": []}`，严禁强行凑数。

只输出合法 JSON：
{
  "merges": [
    {
      "kind": "conflict" | "duplicate",
      "primary_id": "<保留主记录id>",
      "secondary_ids": ["<被合并id>"],
      "merged_content": "<条件化或高密度合并后的准则，<=72字>",
      "persona": "coding" | "debugging" | "research" | "writing" | "general",
      "reason": "简短原因"
    }
  ]
}"""

_COUNTERBALANCE_SYSTEM_PROMPT = """\
你是 TeamMemory 的副驾制衡（Copilot Counterbalance）设计器。
给定用户的核心高频工程偏好（static memories），识别这些强惯性在极端情况下可能引发的“过冲风险”
（如：追求彻底重构导致改动爆炸半径过大、偏好自动化封装导致黑盒难排障、追求重型实测导致预研过慢、
偏好高密图表导致简单问答过度复杂化）。
请提炼 3~4 条低频高价值的「反向制衡护栏（counterbalance）」，每条 <= 72 字，
格式为「当出现 <具体过冲苗头> 时，主动提醒 <温和、可执行的最小收敛动作>」，严禁空洞说教。

只输出合法 JSON：
{
  "watchouts": [
    {
      "content": "当单次改动跨越多个模块或出现顺手大重构苗头时，主动提醒拆分为可独立回滚的最小闭环",
      "persona": "coding",
      "priority": 80,
      "context_hint": "重构 架构 大改 跨模块 边界"
    }
  ]
}"""


def _pkg():
    return sys.modules.get("team_memory.daemon.integration.auto_dream")


def _get_daemon_context():
    fn = getattr(_pkg(), "_daemon_context", _default_daemon_context)
    return fn()


def _get_last_dream_file() -> Path:
    return getattr(_pkg(), "_LAST_DREAM_FILE", _LAST_DREAM_FILE)


def _get_last_dream_stats_file() -> Path:
    return getattr(_pkg(), "_LAST_DREAM_STATS_FILE", _LAST_DREAM_STATS_FILE)


def _get_lock_file() -> Path:
    return getattr(_pkg(), "_LOCK_FILE", _LOCK_FILE)


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


def _parse_dt(val: Any) -> datetime | None:
    """Safely parse datetime or ISO string into a timezone-aware UTC datetime."""
    if val is None:
        return None
    if isinstance(val, datetime):
        return val if val.tzinfo is not None else val.replace(tzinfo=timezone.utc)
    if isinstance(val, str):
        text = val.strip()
        if not text:
            return None
        try:
            dt = datetime.fromisoformat(text.replace("Z", "+00:00"))
            return dt if dt.tzinfo is not None else dt.replace(tzinfo=timezone.utc)
        except ValueError:
            return None
    return None


def _estimate_tokens(text: str) -> int:
    """Rough cross-lingual token estimator (CJK ~1.2 tok/char, ASCII ~0.28 tok/char)."""
    if not text:
        return 0
    cjk = sum(1 for ch in text if "\u4e00" <= ch <= "\u9fff")
    other = len(text) - cjk
    return max(1, int(cjk * 1.2 + other * 0.28))


def _truncate_to_tokens(text: str, max_tokens: int) -> str:
    """Truncate text so its estimated token count does not exceed max_tokens."""
    if not text or max_tokens <= 0 or _estimate_tokens(text) <= max_tokens:
        return text
    # Binary-shrink by line or char boundary
    ratio = max_tokens / max(1, _estimate_tokens(text))
    target_len = max(100, int(len(text) * ratio * 0.92))
    truncated = text[:target_len].rstrip()
    if "\n" in truncated:
        truncated = truncated.rsplit("\n", 1)[0].rstrip()
    return f"{truncated}\n\n_(truncated to <= {max_tokens} tokens)_"


def _is_protected(exp: dict[str, Any]) -> bool:
    """Return True if an experience must not be auto-overwritten or superseded."""
    if exp.get("is_pinned"):
        return True
    tier = str(exp.get("quality_tier") or "")
    if tier == "Gold":
        return True
    epistemic = str(exp.get("epistemic_tier") or "auto_extract").lower()
    staleness = str(exp.get("staleness_status") or "fresh").lower()
    return epistemic == "verified" and staleness == "fresh"


def _read_last_dream() -> datetime | None:
    """Read last dream timestamp from file. Returns None if never run."""
    target = _get_last_dream_file()
    try:
        if target.exists():
            text = target.read_text().strip()
            if text:
                return _parse_dt(text)
    except Exception:
        logger.debug("Failed to read last_dream file", exc_info=True)
    return None


def _write_last_dream(ts: datetime) -> None:
    """Persist last dream timestamp atomically."""
    target = _get_last_dream_file()
    try:
        target.parent.mkdir(parents=True, exist_ok=True)
        tmp = target.with_suffix(".tmp")
        tmp.write_text(ts.isoformat())
        tmp.replace(target)
    except Exception:
        logger.warning("Failed to write last_dream file", exc_info=True)


def read_last_dream_stats() -> dict[str, Any] | None:
    """Read last persisted AutoDream audit summary from JSON file."""
    target = _get_last_dream_stats_file()
    try:
        if target.exists():
            raw = target.read_text(encoding="utf-8").strip()
            if raw:
                data = json.loads(raw)
                if isinstance(data, dict):
                    return data
    except Exception:
        logger.debug("Failed to read last_dream_stats file", exc_info=True)
    return None


def _write_last_dream_stats(stats: dict[str, Any]) -> None:
    """Persist AutoDream audit summary atomically."""
    target = _get_last_dream_stats_file()
    try:
        target.parent.mkdir(parents=True, exist_ok=True)
        tmp = target.with_suffix(".tmp")
        tmp.write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")
        tmp.replace(target)
    except Exception:
        logger.warning("Failed to write last_dream_stats file", exc_info=True)


class _NonBlockingFileLock:
    """Cross-process non-blocking file lock using fcntl.flock."""

    def __init__(self, lock_path: Path) -> None:
        self._lock_path = lock_path
        self._fd: int | None = None
        self.acquired: bool = False

    def __enter__(self) -> bool:
        try:
            self._lock_path.parent.mkdir(parents=True, exist_ok=True)
            self._fd = os.open(str(self._lock_path), os.O_CREAT | os.O_RDWR, 0o600)
            fcntl.flock(self._fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            self.acquired = True
            return True
        except BlockingIOError:
            self.acquired = False
            if self._fd is not None:
                os.close(self._fd)
                self._fd = None
            return False
        except OSError:
            logger.debug("File lock unavailable for %s, proceeding with in-process lock", self._lock_path)
            self.acquired = True
            return True

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        if self._fd is not None:
            try:
                fcntl.flock(self._fd, fcntl.LOCK_UN)
            except OSError:
                pass
            try:
                os.close(self._fd)
            except OSError:
                pass
            self._fd = None
