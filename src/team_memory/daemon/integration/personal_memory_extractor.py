"""Personal memory extractor — extracts user preferences, 30d dynamic focus, and watchouts.

Triggered at convergence and session_end. Reads user messages from
ConversationBuffer, calls LLM to extract personal facts, gates admission
(blocking one-off UI/page tweaks and downgrading platform-specific items to project scope),
and writes them to personal_memories via PersonalMemoryService.
"""

from __future__ import annotations

import json
import logging
from typing import Any

import httpx

from team_memory.daemon.integration.intent_classifier import classify_persona
from team_memory.daemon.runtime.config import DaemonConfig, RefinementSettings
from team_memory.services.memory.personal_memory import classify_memory_admission

logger = logging.getLogger("tm_daemon.personal_memory")

_VALID_PERSONAS = frozenset({"coding", "writing", "research", "debugging", "general"})
_VALID_PROFILE_KINDS = frozenset({"static", "dynamic", "counterbalance"})


def _is_ephemeral_task_memory(content: str) -> bool:
    """Return True if content looks like a one-off feature/UI/bug instruction rather than a durable trait."""
    action, _scope, _proj, _reason = classify_memory_admission(content, strict=True)
    return action == "drop"


_EXTRACT_PROMPT = """\
你是一个对话分析助手。从下面的用户发言中提取个人工程画像，分为三类 `profile_kind`：
1. `static`（长期偏好）：跨项目、长期稳定的技术偏好、工作方法论、工程纪律与沟通表达习惯。
2. `dynamic`（近 30 天阶段重心）：用户近期持续攻坚的技术专题、多工程并发节奏或阶段关注焦点（附简短 `context_hint`）。
3. `counterbalance`（副驾反向制衡，克制提取）：仅当用户在对话中明确反思/纠偏自身惯性
   （如“提醒我别顺手大重构”“避免过度封装黑盒化”）时提取，写成「当出现 X 倾向时，主动提醒 Y」的护栏。

严格过滤铁律（必须遵守）:
- 【严禁一次性细节】：严禁提取单次任务、单个具体页面、局部控件或临时调试样式指令
  （如："设置绿色背景/红色热区"、"管理设置页面支持滑动"、"灵动岛提示"、"下拉菜单"、
  "302跳转"、"高德与滴滴"、"卡片遮挡"、"设置为24px" 等一律不得提取！）。
- 【严禁把端侧/单一工程细节标为 global】：若某习惯仅适用于特定平台或单一工程
  （如 iOS PrivacyInfo、Android Logcat/Proguard、Alembic/pgvector），`scope` 必须设为 `"project"`。
- 【不与工程公共规范重叠】：严禁把团队 `AGENTS.md` / 公共编码规范写成个人画像。
- 如果某条发言体现了通用工程态度，必须剥离具体业务名词，抽象为跨项目通用的高密度单句准则（<= 70 字）。
- 若没有高置信度的持久习惯或阶段重心，返回空数组 `"memories": []`。

每条记忆必须标注:
- `profile_kind`: `"static"` | `"dynamic"` | `"counterbalance"`
- `scope`: `"global"`（纯跨项目通用） | `"project"`（当前工程专属）
- `persona`: `"coding"` | `"writing"` | `"research"` | `"debugging"` | `"general"`
- `priority` (50-85 整数): 75-85 核心习惯/重要护栏；55-70 常规偏好或阶段重心

输出 JSON 格式:
```json
{{
  "memories": [
    {{
      "category": "habit", "profile_kind": "static", "scope": "global",
      "persona": "coding", "priority": 78, "content": "跨项目长期习惯"
    }},
    {{
      "category": "context", "profile_kind": "dynamic", "scope": "global",
      "persona": "research", "priority": 68, "context_hint": "近期重心",
      "content": "近期聚焦检索信噪比与记忆治理优化"
    }}
  ]
}}
```

用户发言:
{user_messages}
"""


class PersonalMemoryExtractor:
    """Extracts personal facts from user messages and saves to TM."""

    def __init__(self, config: DaemonConfig) -> None:
        self._config = config
        self._llm: RefinementSettings = config.refinement
        self._user = config.tm.user
        self.last_call_succeeded: bool = True

    async def extract_and_save(
        self,
        session_id: str,
        user_messages: list[dict[str, Any]],
        *,
        project: str | None = None,
    ) -> int:
        """Extract personal memories from user messages and save them."""
        if not user_messages:
            return 0

        texts = [m.get("content", "") for m in user_messages if m.get("content")]
        if not texts:
            return 0

        combined = "\n---\n".join(texts)
        if len(combined) < 50:
            logger.debug("User messages too short (%d chars), skipping extraction", len(combined))
            return 0

        self.last_call_succeeded = True
        try:
            memories = await self._call_llm(combined)
        except Exception:
            self.last_call_succeeded = False
            logger.exception("Failed to extract personal memories for session=%s", session_id)
            return 0

        if not memories:
            return 0

        saved = 0
        for mem in memories:
            category = str(mem.get("category") or "preference").strip()
            content = str(mem.get("content") or "").strip()
            if not content:
                continue

            raw_pk = str(mem.get("profile_kind") or "").strip().lower()
            if raw_pk in _VALID_PROFILE_KINDS:
                profile_kind = raw_pk
            elif category in ("context", "dynamic"):
                profile_kind = "dynamic"
            elif category == "counterbalance":
                profile_kind = "counterbalance"
            else:
                profile_kind = "static"

            raw_scope = str(mem.get("scope") or "global").strip().lower()
            clean_project = (project or "").strip() or None

            action, resolved_scope, mem_project, reason = classify_memory_admission(
                content,
                scope=raw_scope,
                project=clean_project,
                profile_kind=profile_kind,
                strict=True,
            )
            if action == "drop":
                logger.debug("Filtered extracted memory (%s): %s", reason, content[:60])
                continue

            persona = str(mem.get("persona") or "").strip()
            if persona not in _VALID_PERSONAS:
                persona = classify_persona(content)

            raw_pri = mem.get("priority", 60)
            try:
                priority = max(50, min(85, int(raw_pri)))
            except (TypeError, ValueError):
                priority = 60

            context_hint = str(mem.get("context_hint") or "").strip() or None

            try:
                save_kwargs: dict[str, Any] = {"persona": persona, "priority": priority}
                if resolved_scope == "project" and mem_project:
                    save_kwargs["scope"] = resolved_scope
                    save_kwargs["project"] = mem_project
                if profile_kind != "static":
                    save_kwargs["profile_kind"] = profile_kind
                if context_hint:
                    save_kwargs["context_hint"] = context_hint
                try:
                    await self._save_memory(category, content, **save_kwargs)
                except TypeError:
                    await self._save_memory(category, content, persona=persona)
                saved += 1
            except Exception:
                logger.warning("Failed to save personal memory: %s", content[:50], exc_info=True)

        if saved:
            logger.info(
                "[PROFILE] Extracted %d personal memories from session=%s (user=%s, project=%s)",
                saved,
                session_id[:8],
                self._user,
                project or "global",
            )
        return saved

    async def _call_llm(self, user_text: str) -> list[dict[str, Any]]:
        """Call LLM to extract personal facts."""
        prompt = _EXTRACT_PROMPT.format(user_messages=user_text[:3000])

        payload = {
            "model": self._llm.model,
            "messages": [
                {
                    "role": "system",
                    "content": "You are a personal information extractor. Output valid JSON only.",
                },
                {"role": "user", "content": prompt},
            ],
            "temperature": 0.1,
            "max_tokens": 1000,
        }

        headers = {"Content-Type": "application/json"}
        if self._llm.api_key_env:
            import os

            api_key = os.environ.get(self._llm.api_key_env, "")
            if api_key:
                headers["Authorization"] = f"Bearer {api_key}"
                headers["x-api-key"] = api_key

        async with httpx.AsyncClient(timeout=30) as client:
            resp = await client.post(
                f"{self._llm.base_url}/chat/completions",
                json=payload,
                headers=headers,
            )
            resp.raise_for_status()
            data = resp.json()

        content = data["choices"][0]["message"]["content"].strip()
        if content.startswith("```"):
            lines = content.split("\n")
            content = "\n".join(lines[1:-1] if lines[-1].startswith("```") else lines[1:])

        parsed = json.loads(content)
        return parsed.get("memories", [])

    async def _save_memory(
        self,
        category: str,
        content: str,
        *,
        persona: str = "general",
        priority: int = 60,
        scope: str = "global",
        project: str | None = None,
        profile_kind: str | None = None,
        context_hint: str | None = None,
    ) -> None:
        """Save a personal memory to the TM database via PersonalMemoryService."""
        from team_memory.bootstrap import get_context
        from team_memory.services.memory.personal_memory import PersonalMemoryService

        ctx = get_context()
        svc = PersonalMemoryService(
            embedding_provider=ctx.embedding,
            db_url=ctx.db_url,
        )

        if profile_kind in _VALID_PROFILE_KINDS:
            eff_pk = profile_kind
        elif category in ("context", "dynamic"):
            eff_pk = "dynamic"
        elif category == "counterbalance":
            eff_pk = "counterbalance"
        else:
            eff_pk = "static"

        eff_scope = "project" if (scope == "project" and project) else "global"
        eff_project = project if eff_scope == "project" else None

        await svc.write(
            user_id=self._user,
            content=content,
            scope=eff_scope,
            project=eff_project,
            profile_kind=eff_pk,
            context_hint=context_hint or category,
            persona=persona,
            priority=priority,
            auto_extract=True,
        )
