"""Human-centric knowledge digest source exporter.

Deterministically aggregates TeamMemory experiences, graph entities, search blind-spots,
and existing mastered checkpoints into a structured JSON package for Agent-driven
knowledge synthesis into human-readable learning repositories (e.g. ad_learning).
"""

from __future__ import annotations

import json
import logging
import re
import sqlite3
from collections import Counter, defaultdict
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import yaml
from sqlalchemy import text as sa_text

from team_memory.storage.database import get_session

logger = logging.getLogger("team_memory.knowledge_digest")

_CHECKED_ITEM_RE = re.compile(r"^\s*-\s*\[[xX]\]\s*(.+?)\s*$")
_NOISE_QUERY_PREFIXES = (
    "`[工作区锁定:",
    "[工作区锁定:",
    "# Role",
    "工作目录:",
)

_HIGH_VALUE_CLI_PREFIXES = {
    "git",
    "adb",
    "xcrun",
    "xcodebuild",
    "pod",
    "kubectl",
    "ssh",
    "lsof",
    "launchctl",
    "brew",
    "docker",
    "go",
    "gradlew",
    "./gradlew",
    "pytest",
    "tm-cli",
    "make",
    "psql",
    "sqlite3",
    "curl",
    "rg",
    "ag",
    "grep",
    "find",
    "tar",
    "rsync",
    "security",
    "codesign",
}

_BASIC_QUESTION_MARKERS = (
    "是什么",
    "什么区别",
    "什么作用",
    "什么意思",
    "为什么",
    "原理",
    "怎么用",
    "怎么查",
    "怎么看",
    "区别",
    "如何理解",
    "干嘛的",
    "用来干什么",
    "怎么填",
    "怎么配",
)

_BASIC_QUESTION_EXCLUDE_PREFIXES = (
    "# ",
    "工作目录:",
    "审计 ",
    "> **",
    "{",
    '"',
    "```",
    "/grill-me",
)

_SECRET_MASK_RE = re.compile(
    r"(?i)(token|password|passwd|secret|apikey|api_key|bearer)\s*[:=]\s*\S+"
)


def _norm_slug(value: str) -> str:
    return value.strip().lower().replace("-", "_")


def load_topics_config(topics_file: Path) -> dict[str, Any]:
    """Load declarative topics.yaml configuration."""
    if not topics_file.exists():
        raise FileNotFoundError(f"Topics config not found: {topics_file}")
    with topics_file.open("r", encoding="utf-8") as fh:
        data = yaml.safe_load(fh) or {}
    if not isinstance(data, dict):
        raise ValueError(f"Invalid topics.yaml structure in {topics_file}")
    return data


def load_state(state_file: Path) -> dict[str, Any]:
    """Load incremental watermark state from .state.json."""
    if not state_file.exists():
        return {
            "last_run_at": None,
            "processed_exp_ids": [],
            "emerging_candidates": [],
        }
    try:
        with state_file.open("r", encoding="utf-8") as fh:
            data = json.load(fh)
        return data if isinstance(data, dict) else {}
    except Exception as exc:
        logger.warning("Failed to load state file %s: %s", state_file, exc)
        return {"last_run_at": None, "processed_exp_ids": []}


def parse_mastered_items(topics_dir: Path) -> dict[str, list[str]]:
    """Scan existing topic markdown files for '- [x]' mastered checkboxes."""
    mastered: dict[str, list[str]] = {}
    if not topics_dir.exists():
        return mastered
    for md_file in sorted(topics_dir.glob("*.md")):
        slug = md_file.stem
        items: list[str] = []
        try:
            for line in md_file.read_text(encoding="utf-8").splitlines():
                m = _CHECKED_ITEM_RE.match(line)
                if m:
                    items.append(m.group(1).strip())
        except Exception as exc:
            logger.warning("Failed reading %s for mastered items: %s", md_file, exc)
        if items:
            mastered[slug] = items
    return mastered


def compute_human_worthiness_score(exp: dict[str, Any]) -> float:
    """Compute a deterministic 0.0..1.0 human-worthiness score for an experience."""
    score = 0.25  # baseline for active published experience

    source = (exp.get("source") or "").lower()
    if source in ("auto_dream", "distilled", "manual", "mcp", "cli"):
        score += 0.20
    elif source == "auto_extract":
        score += 0.10

    used_count = int(exp.get("used_count") or 0)
    recall_count = int(exp.get("recall_count") or 0)
    if used_count > 0:
        score += min(0.25, 0.10 + used_count * 0.03)
    elif recall_count >= 5:
        score += 0.08

    quality_score = float(exp.get("quality_score") or 50.0)
    score += min(0.15, max(0.0, (quality_score / 100.0) * 0.15))

    entity_count = len(exp.get("entities") or [])
    if entity_count > 0:
        score += min(0.10, entity_count * 0.02)

    if exp.get("is_pinned"):
        score += 0.15

    neg = int(exp.get("negative_feedback_count") or 0)
    if neg > 0:
        score -= min(0.30, neg * 0.15)

    return round(max(0.0, min(1.0, score)), 3)


def _matches_exclude(title: str, exclude_patterns: list[str]) -> bool:
    lower_title = title.lower()
    for pat in exclude_patterns:
        if pat and pat.lower() in lower_title:
            return True
    return False


def route_experience_to_topics(
    exp: dict[str, Any],
    topics: list[dict[str, Any]],
    max_topics_per_exp: int = 2,
) -> list[tuple[str, float]]:
    """Route an experience to matching custom topics via project, keyword, tag, and entity signals."""
    exp_project = _norm_slug(exp.get("project") or "")
    title_l = (exp.get("title") or "").lower()
    desc_l = (exp.get("description") or "").lower()
    sol_l = (exp.get("solution") or "").lower()
    tags_l = [str(t).lower() for t in (exp.get("tags") or [])]
    entities_l = [str(e).lower() for e in (exp.get("entities") or [])]

    scored: list[tuple[str, float]] = []
    for topic in topics:
        slug = topic["slug"]
        topic_projects = {_norm_slug(p) for p in (topic.get("projects") or [])}
        keywords = [str(k).lower() for k in (topic.get("keywords") or []) if k]

        score = 0.0
        project_hit = bool(exp_project and exp_project in topic_projects)
        if project_hit:
            score += 1.5

        kw_hits = 0
        for kw in keywords:
            hit = False
            if kw in title_l:
                score += 1.8
                hit = True
            if any(kw in t for t in tags_l):
                score += 1.5
                hit = True
            if any(kw in e for e in entities_l):
                score += 1.2
                hit = True
            if not hit and (kw in desc_l or kw in sol_l):
                score += 0.6
                hit = True
            if hit:
                kw_hits += 1

        # Qualification rule:
        # - project match + >=1 keyword hit, OR
        # - cross-project strong keyword match (>=2 distinct keywords and score >= 2.5)
        if (project_hit and kw_hits >= 1) or (kw_hits >= 2 and score >= 2.5):
            scored.append((slug, round(score, 2)))

    scored.sort(key=lambda item: item[1], reverse=True)
    return scored[:max_topics_per_exp]


def build_emerging_pool(
    unassigned: list[dict[str, Any]],
    min_cluster_size: int = 3,
    max_clusters: int = 8,
) -> list[dict[str, Any]]:
    """Group unassigned experiences by dominant tag/entity to surface emerging topic candidates."""
    buckets: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for exp in unassigned:
        tags = [str(t).strip().lower() for t in (exp.get("tags") or []) if str(t).strip()]
        entities = [str(e).strip().lower() for e in (exp.get("entities") or []) if str(e).strip()]
        # Prefer first non-project tag, else first entity, else project
        proj = _norm_slug(exp.get("project") or "general")
        key = None
        for t in tags:
            if _norm_slug(t) != proj and len(t) >= 2:
                key = t
                break
        if not key and entities:
            key = entities[0]
        if not key:
            key = proj
        buckets[key].append(exp)

    clusters: list[dict[str, Any]] = []
    for key, items in buckets.items():
        if len(items) < min_cluster_size:
            continue
        items_sorted = sorted(items, key=lambda x: x["worthiness_score"], reverse=True)
        projects = sorted({str(x.get("project") or "") for x in items if x.get("project")})
        clusters.append(
            {
                "candidate_theme": key,
                "count": len(items),
                "projects": projects,
                "avg_worthiness": round(
                    sum(x["worthiness_score"] for x in items) / len(items), 3
                ),
                "sample_experiences": [
                    {
                        "id": x["id"],
                        "title": x["title"],
                        "project": x["project"],
                        "worthiness_score": x["worthiness_score"],
                    }
                    for x in items_sorted[:5]
                ],
            }
        )

    clusters.sort(key=lambda c: (c["count"], c["avg_worthiness"]), reverse=True)
    return clusters[:max_clusters]


def _truncate(text: str | None, max_chars: int) -> str:
    if not text:
        return ""
    s = text.strip()
    if len(s) <= max_chars:
        return s
    return s[: max_chars - 3].rstrip() + "..."


def _is_noise_query(query: str, known_projects: set[str]) -> bool:
    q = (query or "").strip()
    if len(q) < 4:
        return True
    if _norm_slug(q) in known_projects:
        return True
    for prefix in _NOISE_QUERY_PREFIXES:
        if q.startswith(prefix):
            return True
    return False


def _mask_secrets(cmd: str) -> str:
    return _SECRET_MASK_RE.sub(r"\1=***", cmd)


def extract_cli_signature(segment: str) -> tuple[str, str] | None:
    """Extract normalized (signature, cleaned_command) from a shell command segment."""
    seg = segment.strip()
    if not seg or "\n" in seg or len(seg) > 200:
        return None
    # Strip leading env var assignments like FOO=bar
    parts = seg.split()
    while parts and "=" in parts[0] and not parts[0].startswith("-"):
        parts.pop(0)
    if not parts:
        return None
    head = parts[0]
    base_head = Path(head).name if "/" in head and head != "./gradlew" else head
    if base_head not in _HIGH_VALUE_CLI_PREFIXES and head not in _HIGH_VALUE_CLI_PREFIXES:
        return None
    cmd_key = head if head == "./gradlew" else base_head
    sub = ""
    if len(parts) > 1 and re.fullmatch(r"[a-zA-Z][a-zA-Z0-9_:-]{0,24}", parts[1]):
        sub = parts[1]
    # Skip overly trivial git status / git add .
    if cmd_key == "git" and sub in ("status", "add"):
        return None
    sig = f"{cmd_key} {sub}".strip() if sub else cmd_key
    return sig, _mask_secrets(" ".join(parts))


def collect_drafts_insights(
    drafts_db_path: Path | None = None,
    *,
    since_dt: datetime | None = None,
    max_commands: int = 25,
    max_questions: int = 30,
) -> dict[str, Any]:
    """Mine local drafts.db for frequent high-value CLI commands and basic user questions."""
    db_path = drafts_db_path or (Path.home() / ".cache" / "tm-pipeline" / "drafts.db")
    result: dict[str, Any] = {
        "drafts_db": str(db_path),
        "frequent_commands": [],
        "basic_questions": [],
    }
    if not db_path.exists():
        return result

    since_str = since_dt.strftime("%Y-%m-%d %H:%M:%S") if since_dt else None
    try:
        conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
        conn.row_factory = sqlite3.Row
    except Exception as exc:
        logger.warning("Cannot open drafts.db at %s: %s", db_path, exc)
        return result

    try:
        # 1. Frequent high-value CLI commands from tool_observations
        cmd_sql = (
            "SELECT command_summary FROM tool_observations "
            "WHERE tool_name = 'run_command' AND succeeded = 1 AND command_summary != ''"
        )
        cmd_params: list[Any] = []
        if since_str:
            cmd_sql += " AND created_at >= ?"
            cmd_params.append(since_str)
        cmd_sql += " ORDER BY created_at DESC LIMIT 4000"

        sig_counts: Counter[str] = Counter()
        sig_examples: dict[str, list[str]] = defaultdict(list)
        for row in conn.execute(cmd_sql, cmd_params):
            raw = str(row["command_summary"] or "")
            for seg in re.split(r"\s*&&\s*|\s*;\s*", raw):
                extracted = extract_cli_signature(seg)
                if not extracted:
                    continue
                sig, clean_cmd = extracted
                sig_counts[sig] += 1
                if clean_cmd not in sig_examples[sig] and len(sig_examples[sig]) < 3:
                    sig_examples[sig].append(clean_cmd)

        result["frequent_commands"] = [
            {
                "signature": sig,
                "count": cnt,
                "examples": sig_examples[sig],
            }
            for sig, cnt in sig_counts.most_common(max_commands)
            if cnt >= 2
        ]

        # 2. Concise basic/conceptual user questions from messages
        msg_sql = (
            "SELECT m.content, m.created_at, COALESCE(s.project, 'default') AS project "
            "FROM messages m LEFT JOIN sessions s ON s.id = m.session_id "
            "WHERE m.role = 'user'"
        )
        msg_params: list[Any] = []
        if since_str:
            msg_sql += " AND m.created_at >= ?"
            msg_params.append(since_str)
        msg_sql += " ORDER BY m.created_at DESC LIMIT 1200"

        seen_q: set[str] = set()
        questions: list[dict[str, Any]] = []
        for row in conn.execute(msg_sql, msg_params):
            text = str(row["content"] or "").strip()
            if not (10 <= len(text) <= 220):
                continue
            if any(text.startswith(p) for p in _BASIC_QUESTION_EXCLUDE_PREFIXES):
                continue
            if not any(m in text for m in _BASIC_QUESTION_MARKERS):
                continue
            norm_q = re.sub(r"\s+", " ", text)
            if norm_q in seen_q:
                continue
            seen_q.add(norm_q)
            questions.append(
                {
                    "question": norm_q,
                    "project": str(row["project"] or "default"),
                    "created_at": str(row["created_at"] or ""),
                }
            )
            if len(questions) >= max_questions:
                break
        result["basic_questions"] = questions
    except Exception as exc:
        logger.warning("Failed mining drafts.db insights: %s", exc)
    finally:
        conn.close()

    return result


async def collect_digest_source(
    db_url: str,
    topics_file: Path,
    *,
    mode: str = "incremental",
    since: str | None = None,
    topic_filter: str | None = None,
    blind_spot_days: int | None = None,
    max_per_topic: int | None = None,
    max_chars: int = 1200,
) -> dict[str, Any]:
    """Query PostgreSQL and build the structured JSON source package for knowledge distillation."""
    config = load_topics_config(topics_file)
    output_dir = Path(config.get("output_dir") or topics_file.parent)
    state_file = output_dir / ".state.json"
    state = load_state(state_file)

    topics_cfg: list[dict[str, Any]] = config.get("topics") or []
    if topic_filter:
        topics_cfg = [t for t in topics_cfg if t.get("slug") == topic_filter]
        if not topics_cfg:
            raise ValueError(f"Topic slug '{topic_filter}' not found in {topics_file}")

    filter_cfg = config.get("filter") or {}
    min_signal = float(filter_cfg.get("min_signal_score", 0.35))
    exclude_patterns = list(filter_cfg.get("exclude_patterns") or [])
    emerging_cfg = config.get("emerging_pool") or {}
    emerging_enabled = bool(emerging_cfg.get("enabled", True)) and not topic_filter
    min_cluster_size = int(emerging_cfg.get("min_cluster_size", 3))

    # Determine watermark cutoff
    since_dt: datetime | None = None
    if mode == "incremental":
        raw_since = since or state.get("last_run_at")
        if raw_since:
            since_dt = datetime.fromisoformat(str(raw_since).replace("Z", "+00:00"))
        else:
            since_dt = datetime.now(timezone.utc) - timedelta(days=7)
    elif since:
        since_dt = datetime.fromisoformat(str(since).replace("Z", "+00:00"))

    if blind_spot_days is None:
        blind_spot_days = 30 if mode == "full" else 7
    if max_per_topic is None:
        max_per_topic = 40 if mode in ("full", "topic") else 25

    mastered_map = parse_mastered_items(output_dir / "topics")

    experiences: list[dict[str, Any]] = []
    blind_spots: dict[str, Any] = {
        "window_days": blind_spot_days,
        "repeated_queries": [],
        "miss_queries": [],
        "project_friction": [],
    }
    known_projects: set[str] = set()

    async with get_session(db_url) as session:
        # 1. Fetch experiences
        where_clauses = [
            "e.is_deleted = FALSE",
            "e.superseded_by_id IS NULL",
            "COALESCE(e.exp_status, 'published') != 'archived'",
        ]
        params: dict[str, Any] = {}
        if since_dt is not None:
            where_clauses.append("e.updated_at > :since_dt")
            params["since_dt"] = since_dt

        exp_sql = f"""
            SELECT
                e.id::text AS id,
                e.title,
                e.description,
                e.solution,
                e.tags,
                e.project,
                e.source,
                e.experience_type,
                e.exp_status,
                e.quality_score,
                e.recall_count,
                e.used_count,
                e.negative_feedback_count,
                e.is_pinned,
                e.created_at,
                e.updated_at
            FROM experiences e
            WHERE {' AND '.join(where_clauses)}
            ORDER BY e.updated_at DESC
        """
        rows = (await session.execute(sa_text(exp_sql), params)).mappings().all()

        # 2. Fetch entity associations for retrieved experiences
        exp_ids = [r["id"] for r in rows]
        entities_by_exp: dict[str, list[str]] = defaultdict(list)
        if exp_ids:
            ent_sql = """
                SELECT ee.experience_id::text AS exp_id, ent.name
                FROM experience_entities ee
                JOIN entities ent ON ent.id = ee.entity_id
                WHERE ee.experience_id::text = ANY(:exp_ids)
            """
            ent_rows = (
                await session.execute(sa_text(ent_sql), {"exp_ids": exp_ids})
            ).mappings().all()
            for er in ent_rows:
                entities_by_exp[er["exp_id"]].append(er["name"])

        for r in rows:
            proj = str(r["project"] or "default")
            known_projects.add(_norm_slug(proj))
            title = str(r["title"] or "")
            if _matches_exclude(title, exclude_patterns):
                continue
            item = {
                "id": r["id"],
                "short_id": r["id"][:8],
                "title": title,
                "project": proj,
                "tags": list(r["tags"] or []),
                "entities": entities_by_exp.get(r["id"], [])[:12],
                "source": str(r["source"] or ""),
                "experience_type": str(r["experience_type"] or "general"),
                "quality_score": float(r["quality_score"] or 0.0),
                "recall_count": int(r["recall_count"] or 0),
                "used_count": int(r["used_count"] or 0),
                "negative_feedback_count": int(r["negative_feedback_count"] or 0),
                "is_pinned": bool(r["is_pinned"]),
                "created_at": r["created_at"].isoformat() if r["created_at"] else None,
                "updated_at": r["updated_at"].isoformat() if r["updated_at"] else None,
                "description": _truncate(r["description"], max_chars),
                "solution": _truncate(r["solution"], max_chars),
            }
            item["worthiness_score"] = compute_human_worthiness_score(item)
            if item["worthiness_score"] < min_signal:
                continue
            experiences.append(item)

        # 3. Collect blind-spot statistics from search_logs
        bs_since = datetime.now(timezone.utc) - timedelta(days=blind_spot_days)
        sl_sql = """
            SELECT
                query,
                project,
                was_used,
                CASE
                    WHEN result_ids IS NOT NULL AND json_typeof(result_ids) = 'array'
                    THEN json_array_length(result_ids)
                    ELSE 0
                END AS hit_count,
                is_noise
            FROM search_logs
            WHERE created_at >= :bs_since
              AND COALESCE(is_noise, FALSE) = FALSE
        """
        sl_rows = (
            await session.execute(sa_text(sl_sql), {"bs_since": bs_since})
        ).mappings().all()

        query_stats: dict[str, dict[str, Any]] = {}
        miss_counter: Counter[str] = Counter()
        proj_stats: dict[str, dict[str, int]] = defaultdict(
            lambda: {"total": 0, "hits": 0, "used": 0}
        )

        for sr in sl_rows:
            q_raw = str(sr["query"] or "").strip()
            proj = str(sr["project"] or "default")
            known_projects.add(_norm_slug(proj))
            proj_stats[proj]["total"] += 1
            hit_c = int(sr["hit_count"] or 0)
            if hit_c > 0:
                proj_stats[proj]["hits"] += 1
            if sr["was_used"]:
                proj_stats[proj]["used"] += 1

            if _is_noise_query(q_raw, known_projects):
                continue

            q_key = q_raw[:120]
            if hit_c == 0:
                miss_counter[q_key] += 1

            st = query_stats.setdefault(
                q_key, {"query": q_key, "project": proj, "count": 0, "used": 0, "hits": 0}
            )
            st["count"] += 1
            if hit_c > 0:
                st["hits"] += 1
            if sr["was_used"]:
                st["used"] += 1

        repeated = [
            v for v in query_stats.values() if v["count"] >= 2 and v["used"] == 0
        ]
        repeated.sort(key=lambda x: x["count"], reverse=True)
        blind_spots["repeated_queries"] = repeated[:12]
        blind_spots["miss_queries"] = [
            {"query": q, "count": c} for q, c in miss_counter.most_common(12)
        ]

        friction = []
        for proj, ps in proj_stats.items():
            if ps["total"] >= 10:
                use_rate = round(ps["used"] / ps["hits"], 3) if ps["hits"] > 0 else 0.0
                friction.append(
                    {
                        "project": proj,
                        "total_searches": ps["total"],
                        "hits": ps["hits"],
                        "used": ps["used"],
                        "use_rate": use_rate,
                    }
                )
        friction.sort(key=lambda x: (-x["total_searches"], x["use_rate"]))
        blind_spots["project_friction"] = friction[:10]

    # 4. Route experiences to custom topics & emerging pool
    by_topic: dict[str, dict[str, Any]] = {}
    for t in topics_cfg:
        slug = t["slug"]
        by_topic[slug] = {
            "slug": slug,
            "name": t.get("name", slug),
            "style": t.get("style", "architecture_map"),
            "description": t.get("description", ""),
            "mastered_items": mastered_map.get(slug, []),
            "total_matched": 0,
            "experiences": [],
        }

    unassigned: list[dict[str, Any]] = []
    for exp in experiences:
        matches = route_experience_to_topics(exp, topics_cfg)
        if not matches:
            unassigned.append(exp)
            continue
        for slug, route_score in matches:
            entry = dict(exp)
            entry["route_score"] = route_score
            by_topic[slug]["experiences"].append(entry)

    for slug, tdata in by_topic.items():
        exps = tdata["experiences"]
        exps.sort(
            key=lambda x: (x["worthiness_score"], x["route_score"]),
            reverse=True,
        )
        tdata["total_matched"] = len(exps)
        tdata["experiences"] = exps[:max_per_topic]

    emerging_pool = (
        build_emerging_pool(unassigned, min_cluster_size=min_cluster_size)
        if emerging_enabled
        else []
    )
    practical_gaps = collect_drafts_insights(since_dt=since_dt)

    now_iso = datetime.now(timezone.utc).isoformat()
    return {
        "meta": {
            "generated_at": now_iso,
            "mode": mode,
            "since": since_dt.isoformat() if since_dt else None,
            "topics_file": str(topics_file),
            "output_dir": str(output_dir),
            "topic_filter": topic_filter,
        },
        "stats_summary": {
            "total_candidates_scanned": len(experiences),
            "routed_by_topic": {
                slug: tdata["total_matched"] for slug, tdata in by_topic.items()
            },
            "unassigned_count": len(unassigned),
            "emerging_cluster_count": len(emerging_pool),
            "frequent_command_patterns": len(practical_gaps.get("frequent_commands") or []),
            "basic_questions_mined": len(practical_gaps.get("basic_questions") or []),
        },
        "by_topic": by_topic,
        "emerging_pool": emerging_pool,
        "blind_spots": blind_spots,
        "practical_gaps": practical_gaps,
    }
