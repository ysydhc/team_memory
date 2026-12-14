"""Phase 3b (Personal Memory Consolidation, Counterbalance & Dynamic Synthesis) for AutoDreamWorker."""

from __future__ import annotations

import json
import logging
import math
from collections import Counter, defaultdict
from datetime import timedelta
from typing import Any

from team_memory.daemon.integration.auto_dream.state import (
    _COUNTERBALANCE_SYSTEM_PROMPT,
    _PERSONA_CONSOLIDATE_SYSTEM_PROMPT,
    _PERSONA_RECONCILE_SYSTEM_PROMPT,
    _get_daemon_context,
    _parse_dt,
    _utcnow,
)
from team_memory.services.memory.personal_memory import (
    VALID_PERSONAS,
    PersonalMemoryService,
    classify_memory_admission,
    compute_effective_priority,
    substantive_lexical_jaccard,
)

logger = logging.getLogger("daemon.auto_dream")


def _cosine_sim(a: Any, b: Any) -> float:
    if a is None or b is None:
        return 0.0
    try:
        va = [float(x) for x in a]
        vb = [float(x) for x in b]
    except (TypeError, ValueError):
        return 0.0
    if not va or len(va) != len(vb):
        return 0.0
    dot = sum(x * y for x, y in zip(va, vb))
    na = math.sqrt(sum(x * x for x in va))
    nb = math.sqrt(sum(y * y for y in vb))
    if na == 0.0 or nb == 0.0:
        return 0.0
    return dot / (na * nb)


class AutoDreamPersonaMixin:
    """Mixin implementing cross-persona clustering, counterbalance watchouts, and 30d dynamic focus."""

    def _get_persona_service(self) -> PersonalMemoryService | None:
        """Obtain PersonalMemoryService from real daemon context; return None in mocked unit contexts."""
        try:
            ctx = _get_daemon_context()
        except Exception:
            return None
        db_url = getattr(ctx, "db_url", None)
        embedding = getattr(ctx, "embedding", None)
        if not isinstance(db_url, str) or not db_url.strip() or embedding is None:
            return None
        return PersonalMemoryService(embedding_provider=embedding, db_url=db_url)

    async def _phase_consolidate_personas(
        self,
        *,
        dry_run: bool = False,
        project: str | None = None,
        model: str | None = None,
    ) -> dict[str, Any]:
        """Cluster-dedup personal memories, prune one-off noise, and refresh watchouts/dynamic focus."""
        res: dict[str, Any] = {
            "total_before": 0,
            "total_after_est": 0,
            "ephemeral_dropped": 0,
            "scope_downgraded": 0,
            "clusters": 0,
            "merged": 0,
            "conflicts_reconciled": 0,
            "residual_merged": 0,
            "counterbalance_synthesized": 0,
            "dynamic_synthesized": 0,
            "input_tokens": 0,
            "output_tokens": 0,
            "errors": 0,
            "plan": [],
        }

        if not getattr(self._cfg, "persona_consolidate_enabled", True):
            return res

        # Skip global persona consolidation when running project-filtered experience dream
        if project is not None:
            return res

        pms = self._get_persona_service()
        if pms is None:
            return res

        try:
            all_rows = await pms.list_all_for_consolidation()
        except Exception:
            logger.debug("AutoDream persona consolidation skipped (DB unavailable)", exc_info=True)
            return res

        res["total_before"] = len(all_rows)
        if not all_rows:
            return res

        now_dt = _utcnow()
        merge_thr = float(getattr(self._cfg, "persona_merge_threshold", 0.72) or 0.72)
        cb_cap = int(getattr(self._cfg, "persona_counterbalance_cap", 5) or 5)

        delete_ids: list[str] = []
        updates: list[dict[str, Any]] = []
        upserts: list[dict[str, Any]] = []

        survivors_static: list[tuple[dict[str, Any], str, str | None]] = []
        existing_cb_by_user: dict[str, list[dict[str, Any]]] = defaultdict(list)
        existing_dyn_by_user: dict[str, list[dict[str, Any]]] = defaultdict(list)
        canonical_user_map: dict[str, str] = {}

        # Step 1: Admission gating & scope normalization (strict per-user isolation)
        for row in all_rows:
            rid = str(row.get("id") or "")
            uid = str(row.get("user_id") or "admin")
            uid_key = f"{row.get('tenant_id') or 'default'}:{uid}"
            canonical_user_map.setdefault(uid_key, uid)
            pk = str(row.get("profile_kind") or "static")
            content = str(row.get("content") or "").strip()

            if pk == "counterbalance":
                existing_cb_by_user[uid_key].append(row)
                continue
            if pk == "dynamic":
                hit_dt = _parse_dt(row.get("last_hit_at") or row.get("updated_at") or row.get("created_at"))
                if hit_dt and (now_dt - hit_dt).total_seconds() > 30 * 86400:
                    delete_ids.append(rid)
                    res["ephemeral_dropped"] += 1
                    res["plan"].append(
                        {"action": "EXPIRE_DYNAMIC", "id": rid, "content": content[:80]}
                    )
                else:
                    existing_dyn_by_user[uid_key].append(row)
                continue

            action, new_scope, new_proj, reason = classify_memory_admission(
                content,
                scope=str(row.get("scope") or "global"),
                project=row.get("project"),
                profile_kind="static",
                strict=True,
            )
            if action == "drop":
                delete_ids.append(rid)
                res["ephemeral_dropped"] += 1
                res["plan"].append(
                    {"action": "DROP_EPHEMERAL", "id": rid, "reason": reason, "content": content[:80]}
                )
                continue
            if action == "downgrade_project":
                res["scope_downgraded"] += 1
            survivors_static.append((row, new_scope, new_proj))

        # Step 2: Cross-persona semantic clustering strictly within (tenant_id, user_id, scope, project)
        buckets: dict[tuple[str, str, str, str], list[dict[str, Any]]] = defaultdict(list)
        for row, new_scope, new_proj in survivors_static:
            tid = str(row.get("tenant_id") or "default")
            uid = str(row.get("user_id") or "admin")
            uid_key = f"{tid}:{uid}"
            rc = dict(row)
            rc["_target_scope"] = new_scope
            rc["_target_project"] = new_proj
            buckets[(tid, uid_key, new_scope, new_proj or "")].append(rc)

        kept_static_by_user: dict[str, list[dict[str, Any]]] = defaultdict(list)

        for (_tid, uid_key, sc, proj_str), items in buckets.items():
            target_proj = proj_str or None
            items.sort(
                key=lambda x: (
                    compute_effective_priority(
                        int(x.get("priority") or 50),
                        "static",
                        x.get("last_hit_at") or x.get("updated_at") or x.get("created_at"),
                        int(x.get("evidence_count") or 1),
                        now=now_dt,
                    ),
                    len(str(x.get("content") or "")),
                ),
                reverse=True,
            )

            clusters: list[list[dict[str, Any]]] = []
            for cand in items:
                cand_text = str(cand.get("content") or "").strip()
                cand_emb = cand.get("embedding")
                matched_cluster: list[dict[str, Any]] | None = None
                for cl in clusters:
                    if len(cl) >= 8:
                        continue
                    best_sim = 0.0
                    best_jacc = 0.0
                    exact_hit = False
                    cand_norm = " ".join(cand_text.lower().split())
                    for member in cl:
                        m_text = str(member.get("content") or "").strip()
                        if cand_norm == " ".join(m_text.lower().split()):
                            exact_hit = True
                            break
                        sim = _cosine_sim(member.get("embedding"), cand_emb)
                        if sim > best_sim:
                            best_sim = sim
                        if sim >= 0.65:
                            jacc = substantive_lexical_jaccard(cand_text, m_text)
                            if jacc > best_jacc:
                                best_jacc = jacc
                    if exact_hit or best_sim >= merge_thr or (best_sim >= 0.65 and best_jacc >= 0.35):
                        matched_cluster = cl
                        break
                if matched_cluster is not None:
                    matched_cluster.append(cand)
                else:
                    clusters.append([cand])

            for cl in clusters:
                prim = cl[0]
                prim_id = str(prim["id"])
                if len(cl) == 1:
                    if prim.get("scope") != sc or prim.get("project") != target_proj:
                        updates.append(
                            {
                                "id": prim_id,
                                "scope": sc,
                                "project": target_proj,
                            }
                        )
                    kept_static_by_user[uid_key].append(prim)
                    continue

                res["clusters"] += 1
                merged_text = str(prim.get("content") or "").strip()
                merged_persona = str(prim.get("persona") or "general")
                should_merge = True

                cluster_payload = [
                    {
                        "id": str(m.get("id")),
                        "persona": m.get("persona", "general"),
                        "priority": m.get("priority", 50),
                        "content": str(m.get("content") or "")[:180],
                    }
                    for m in cl
                ]
                try:
                    decision, in_tok, out_tok = await self._call_llm_json(
                        _PERSONA_CONSOLIDATE_SYSTEM_PROMPT,
                        json.dumps(cluster_payload, ensure_ascii=False, indent=2),
                        model_override=model,
                    )
                    res["input_tokens"] += in_tok
                    res["output_tokens"] += out_tok
                    if str(decision.get("action") or "").upper() == "KEEP_SEPARATE":
                        should_merge = False
                    else:
                        cand_merged = str(decision.get("merged_content") or "").strip()
                        if cand_merged:
                            merged_text = cand_merged[:120]
                        cand_persona = str(decision.get("persona") or "").strip()
                        if cand_persona in VALID_PERSONAS:
                            merged_persona = cand_persona
                except Exception as exc:
                    logger.debug("Persona cluster LLM fallback to deterministic primary: %s", exc)

                if not should_merge:
                    for m in cl:
                        if m.get("scope") != sc or m.get("project") != target_proj:
                            updates.append({"id": str(m["id"]), "scope": sc, "project": target_proj})
                        kept_static_by_user[uid_key].append(m)
                    continue

                sec_ids = [str(m["id"]) for m in cl[1:]]
                total_ev = sum(max(1, int(m.get("evidence_count") or 1)) for m in cl)
                max_pri = max(int(m.get("priority") or 50) for m in cl)
                new_pri = min(95, max(max_pri, 65) + min(8, len(sec_ids) * 2))
                hit_dts = [
                    dt
                    for m in cl
                    if (dt := _parse_dt(m.get("last_hit_at") or m.get("updated_at") or m.get("created_at")))
                    is not None
                ]
                latest_hit = max(hit_dts) if hit_dts else now_dt

                updates.append(
                    {
                        "id": prim_id,
                        "content": merged_text,
                        "scope": sc,
                        "project": target_proj,
                        "persona": merged_persona,
                        "priority": new_pri,
                        "evidence_count": total_ev,
                        "last_hit_at": latest_hit,
                        "secondary_ids": sec_ids,
                        "recompute_embedding": merged_text != str(prim.get("content") or "").strip(),
                    }
                )
                delete_ids.extend(sec_ids)
                res["merged"] += len(sec_ids)
                res["plan"].append(
                    {
                        "action": "MERGE_PERSONA",
                        "primary_id": prim_id,
                        "secondary_ids": sec_ids,
                        "merged_content": merged_text,
                        "evidence_count": total_ev,
                        "scope": sc,
                        "project": target_proj,
                    }
                )
                updated_prim = dict(prim)
                updated_prim.update(
                    {
                        "content": merged_text,
                        "priority": new_pri,
                        "evidence_count": total_ev,
                        "persona": merged_persona,
                    }
                )
                kept_static_by_user[uid_key].append(updated_prim)

        # Step 2.5: Global Conflict Reconciliation & Cross-Persona Residual Dedup (strict per-user, per-scope)
        for uid_key, static_items in list(kept_static_by_user.items()):
            scope_groups: dict[tuple[str, str | None], list[dict[str, Any]]] = defaultdict(list)
            for item in static_items:
                sc_val = str(item.get("_target_scope") or item.get("scope") or "global")
                pr_val = item.get("_target_project") if "_target_project" in item else item.get("project")
                scope_groups[(sc_val, pr_val)].append(item)

            absorbed_ids: set[str] = set()
            updated_map: dict[str, dict[str, Any]] = {}

            for (sc_val, pr_val), group_items in scope_groups.items():
                if len(group_items) < 6:
                    continue
                id_to_item = {str(x["id"]): x for x in group_items}
                audit_payload = [
                    {
                        "id": str(x["id"]),
                        "persona": str(x.get("persona") or "general"),
                        "priority": int(x.get("priority") or 50),
                        "content": str(x.get("content") or "")[:140],
                    }
                    for x in group_items
                ]
                try:
                    audit_res, in_tok, out_tok = await self._call_llm_json(
                        _PERSONA_RECONCILE_SYSTEM_PROMPT,
                        json.dumps(audit_payload, ensure_ascii=False, indent=2),
                        model_override=model,
                    )
                    res["input_tokens"] += in_tok
                    res["output_tokens"] += out_tok
                    raw_merges = audit_res.get("merges") or []
                    if not isinstance(raw_merges, list):
                        continue

                    used_in_audit: set[str] = set()
                    for mg in raw_merges[:6]:
                        if not isinstance(mg, dict):
                            continue
                        prim_id = str(mg.get("primary_id") or "").strip()
                        raw_secs = mg.get("secondary_ids") or []
                        if not isinstance(raw_secs, list) or prim_id not in id_to_item or prim_id in used_in_audit:
                            continue
                        sec_ids = [
                            str(sid).strip()
                            for sid in raw_secs
                            if str(sid).strip() in id_to_item
                            and str(sid).strip() != prim_id
                            and str(sid).strip() not in used_in_audit
                        ]
                        sec_ids = list(dict.fromkeys(sec_ids))
                        if not sec_ids:
                            continue
                        merged_text = str(mg.get("merged_content") or "").strip()
                        if not merged_text:
                            continue

                        used_in_audit.add(prim_id)
                        used_in_audit.update(sec_ids)
                        absorbed_ids.update(sec_ids)

                        prim_item = id_to_item[prim_id]
                        members = [prim_item] + [id_to_item[sid] for sid in sec_ids]
                        total_ev = sum(max(1, int(m.get("evidence_count") or 1)) for m in members)
                        max_pri = max(int(m.get("priority") or 50) for m in members)
                        new_pri = min(95, max(max_pri, 65) + min(4, len(sec_ids) * 2))
                        hit_dts = [
                            dt
                            for m in members
                            if (dt := _parse_dt(m.get("last_hit_at") or m.get("updated_at") or m.get("created_at")))
                            is not None
                        ]
                        latest_hit = max(hit_dts) if hit_dts else now_dt
                        cand_persona = str(mg.get("persona") or "").strip()
                        fallback_persona = str(prim_item.get("persona") or "general")
                        merged_persona = cand_persona if cand_persona in VALID_PERSONAS else fallback_persona
                        merge_kind = str(mg.get("kind") or "duplicate").lower()
                        action_tag = "RECONCILE_CONFLICT" if merge_kind == "conflict" else "RECONCILE_DUPLICATE"

                        # Replace any earlier Step 2 update for the same primary_id to avoid double-updating
                        prev_sec: list[str] = []
                        kept_updates: list[dict[str, Any]] = []
                        for u in updates:
                            if str(u.get("id")) == prim_id:
                                prev_sec.extend(u.get("secondary_ids") or [])
                            else:
                                kept_updates.append(u)
                        updates[:] = kept_updates
                        updates.append(
                            {
                                "id": prim_id,
                                "content": merged_text[:120],
                                "scope": sc_val,
                                "project": pr_val,
                                "persona": merged_persona,
                                "priority": new_pri,
                                "evidence_count": total_ev,
                                "last_hit_at": latest_hit,
                                "secondary_ids": list(dict.fromkeys(prev_sec + sec_ids)),
                                "recompute_embedding": True,
                            }
                        )
                        delete_ids.extend(sec_ids)
                        res["merged"] += len(sec_ids)
                        if merge_kind == "conflict":
                            res["conflicts_reconciled"] += 1
                        else:
                            res["residual_merged"] += len(sec_ids)
                        res["plan"].append(
                            {
                                "action": action_tag,
                                "primary_id": prim_id,
                                "secondary_ids": sec_ids,
                                "merged_content": merged_text[:120],
                                "evidence_count": total_ev,
                                "reason": str(mg.get("reason") or ""),
                                "scope": sc_val,
                                "project": pr_val,
                            }
                        )
                        new_prim = dict(prim_item)
                        new_prim.update(
                            {
                                "content": merged_text[:120],
                                "priority": new_pri,
                                "evidence_count": total_ev,
                                "persona": merged_persona,
                            }
                        )
                        updated_map[prim_id] = new_prim
                except Exception as exc:
                    logger.debug("Persona global reconciliation skipped: %s", exc)

            if absorbed_ids or updated_map:
                kept_static_by_user[uid_key] = [
                    updated_map.get(str(x["id"]), x)
                    for x in static_items
                    if str(x["id"]) not in absorbed_ids
                ]

        # Step 3: Counterbalance Watchouts Synthesis (when user has < 3 watchouts and >= 5 static habits)
        for uid_key, static_items in kept_static_by_user.items():
            cur_cb = existing_cb_by_user.get(uid_key, [])
            if len(cur_cb) >= 3 or len(static_items) < 5:
                continue
            target_user = canonical_user_map.get(uid_key, "admin")
            top_habits = sorted(
                static_items,
                key=lambda x: (int(x.get("evidence_count") or 1), int(x.get("priority") or 50)),
                reverse=True,
            )[:12]
            habits_prompt = json.dumps(
                [{"persona": h.get("persona"), "content": h.get("content")} for h in top_habits],
                ensure_ascii=False,
                indent=2,
            )
            try:
                cb_resp, in_tok, out_tok = await self._call_llm_json(
                    _COUNTERBALANCE_SYSTEM_PROMPT,
                    f"用户高频工程习惯：\n{habits_prompt}",
                    model_override=model,
                )
                res["input_tokens"] += in_tok
                res["output_tokens"] += out_tok
                watchouts = cb_resp.get("watchouts") or []
                needed = max(0, min(4, cb_cap - len(cur_cb)))
                for w in watchouts[:needed]:
                    w_text = str(w.get("content") or "").strip()
                    if not w_text:
                        continue
                    w_persona = str(w.get("persona") or "general")
                    if w_persona not in VALID_PERSONAS:
                        w_persona = "general"
                    upserts.append(
                        {
                            "user_id": target_user,
                            "content": w_text[:120],
                            "scope": "global",
                            "project": None,
                            "profile_kind": "counterbalance",
                            "persona": w_persona,
                            "priority": max(72, min(85, int(w.get("priority") or 80))),
                            "context_hint": str(w.get("context_hint") or "watchout guardrail")[:200],
                        }
                    )
                    res["counterbalance_synthesized"] += 1
                    res["plan"].append(
                        {"action": "SYNTHESIZE_COUNTERBALANCE", "content": w_text[:100]}
                    )
            except Exception as exc:
                logger.debug("Counterbalance synthesis skipped: %s", exc)

        # Step 4: Rolling 30-day Dynamic Focus Synthesis (from recent active experiences)
        try:
            ctx = _get_daemon_context()
            if hasattr(ctx, "service") and hasattr(ctx.service, "list_published"):
                recent_30d = await ctx.service.list_published(
                    since=now_dt - timedelta(days=30),
                    limit=60,
                    active_only=True,
                )
                if isinstance(recent_30d, list) and len(recent_30d) >= 4:
                    local_mode = (
                        getattr(getattr(self._daemon_config, "tm", None), "mode", "local")
                        == "local"
                    )
                    daemon_user = getattr(
                        getattr(self._daemon_config, "tm", None), "user", "admin"
                    )
                    for uid_key in kept_static_by_user:
                        if len(existing_dyn_by_user.get(uid_key, [])) >= 2:
                            continue
                        target_user = canonical_user_map.get(uid_key, "admin")
                        user_exps = [
                            e
                            for e in recent_30d
                            if str(e.get("created_by") or "") == target_user
                            or (local_mode and target_user == daemon_user)
                        ]
                        if len(user_exps) < 3:
                            continue
                        proj_counts = Counter(
                            str(e.get("project") or "default")
                            for e in user_exps
                            if e.get("project")
                        )
                        tag_counts = Counter(
                            str(t)
                            for e in user_exps
                            for t in (e.get("tags") or [])
                            if isinstance(t, str)
                            and t not in ("session_archive", "auto-dream", "playbook")
                        )
                        top_projs = [f"{p}({c})" for p, c in proj_counts.most_common(3)]
                        top_tags = [t for t, _c in tag_counts.most_common(5)]
                        if top_projs:
                            dyn_text = (
                                f"近 30 天研发重心集中于 {', '.join(top_projs)}，"
                                f"高频主题涵盖 {', '.join(top_tags[:4]) or '核心架构与质量治理'}"
                            )
                            upserts.append(
                                {
                                    "user_id": target_user,
                                    "content": dyn_text[:120],
                                    "scope": "global",
                                    "project": None,
                                    "profile_kind": "dynamic",
                                    "persona": "general",
                                    "priority": 72,
                                    "context_hint": " ".join(top_tags[:5]) or "30d rolling focus",
                                }
                            )
                            res["dynamic_synthesized"] += 1
                            res["plan"].append(
                                {"action": "SYNTHESIZE_DYNAMIC_30D", "content": dyn_text}
                            )
        except Exception:
            logger.debug("Dynamic 30d horizon synthesis skipped", exc_info=True)

        res["total_after_est"] = (
            res["total_before"]
            - len(set(delete_ids))
            + res["counterbalance_synthesized"]
            + res["dynamic_synthesized"]
        )

        if not dry_run and (updates or delete_ids or upserts):
            try:
                await pms.apply_consolidation_plan(
                    updates=updates,
                    delete_ids=list(dict.fromkeys(delete_ids)),
                    upserts=upserts,
                )
            except Exception:
                logger.warning("Failed to apply AutoDream persona consolidation plan", exc_info=True)
                res["errors"] += 1

        return res
