"""Pure scoring and fusion algorithms for the search pipeline.

These are stateless functions that take search results + configuration
parameters and return modified results. No DB access or async needed.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from team_memory.services.search.search_pipeline import SearchResultItem

_TECH_ID_RE = re.compile(
    r"(?:`([^`]{2,40})`"
    r"|\b[a-zA-Z][a-zA-Z0-9_]*(?:\.[a-zA-Z][a-zA-Z0-9_]*)+\b"
    r"|\b[a-zA-Z][a-zA-Z0-9]*(?:[-_][a-zA-Z0-9]+)+\b"
    r"|\b[A-Z][a-z]+[A-Z][A-Za-z0-9]*\b"
    r"|\b[a-z]+[A-Z][A-Za-z0-9]*\b"
    r"|\b[A-Z]{2,}[0-9]+[A-Za-z0-9]*\b"
    r"|\b[A-Z]{3,}\b)"
)


def rrf_fuse(
    vector_results: list[SearchResultItem],
    fts_results: list[SearchResultItem],
    limit: int,
    *,
    rrf_k: int = 60,
    vector_weight: float = 0.7,
    fts_weight: float = 0.3,
) -> list[SearchResultItem]:
    """Merge vector and FTS results using Reciprocal Rank Fusion.

    RRF formula: score = sum(weight / (rank + k)) for each source.
    The constant k=60 is empirically optimal (Cormack et al., 2009).
    """
    score_map: dict[str, dict] = {}

    for rank, item in enumerate(vector_results):
        exp_id = item.data.get("id") or item.data.get("group_id", "")
        rrf_contribution = vector_weight / (rank + rrf_k)
        if exp_id not in score_map:
            score_map[exp_id] = {
                "rrf_score": 0.0,
                "item": item,
                "similarity": item.similarity,
            }
        score_map[exp_id]["rrf_score"] += rrf_contribution
        if item.similarity > score_map[exp_id]["similarity"]:
            score_map[exp_id]["item"] = item
            score_map[exp_id]["similarity"] = item.similarity

    for rank, item in enumerate(fts_results):
        exp_id = item.data.get("id") or item.data.get("group_id", "")
        rrf_contribution = fts_weight / (rank + rrf_k)
        if exp_id not in score_map:
            score_map[exp_id] = {
                "rrf_score": 0.0,
                "item": item,
                "similarity": item.similarity,
            }
        score_map[exp_id]["rrf_score"] += rrf_contribution

    fused = []
    for _exp_id, data in score_map.items():
        item = data["item"]
        item.similarity = data["similarity"]
        item.rrf_score = data["rrf_score"]
        item.score = data["rrf_score"]
        item.source_type = "hybrid"
        fused.append(item)

    fused.sort(key=lambda x: x.score, reverse=True)
    return fused[:limit]


def rrf_fuse3(
    vector_results: list[SearchResultItem],
    fts_results: list[SearchResultItem],
    topic_results: list[SearchResultItem],
    limit: int,
    *,
    rrf_k: int = 60,
    vector_weight: float = 0.7,
    fts_weight: float = 0.3,
) -> list[SearchResultItem]:
    """Merge vector + FTS + topic results using 3-way RRF.

    Topic results get a lower weight since they are a supplementary signal.
    """
    t_weight = vector_weight * 0.15  # Topic is supplementary, low weight

    score_map: dict[str, dict] = {}

    for rank, item in enumerate(vector_results):
        exp_id = item.data.get("id") or item.data.get("group_id", "")
        sim_val = float(item.similarity or 0.0)
        sim_bonus = (2.20 * max(0.0, sim_val - 0.5)) / rrf_k
        rrf_contribution = vector_weight / (rank + rrf_k) + sim_bonus
        if exp_id not in score_map:
            score_map[exp_id] = {
                "rrf_score": 0.0,
                "item": item,
                "similarity": item.similarity,
            }
        score_map[exp_id]["rrf_score"] += rrf_contribution
        if item.similarity > score_map[exp_id]["similarity"]:
            score_map[exp_id]["item"] = item
            score_map[exp_id]["similarity"] = item.similarity

    for rank, item in enumerate(fts_results):
        exp_id = item.data.get("id") or item.data.get("group_id", "")
        fts_r = float(getattr(item, "fts_rank", 0.0) or item.data.get("fts_rank", 0.0) or 0.0)
        fts_scale = min(1.0, 2.5 * fts_r) if fts_r > 0 else 1.0
        rrf_contribution = (fts_weight * fts_scale) / (rank + rrf_k)
        if exp_id not in score_map:
            score_map[exp_id] = {
                "rrf_score": 0.0,
                "item": item,
                "similarity": item.similarity,
            }
        score_map[exp_id]["rrf_score"] += rrf_contribution

    for rank, item in enumerate(topic_results):
        exp_id = item.data.get("id") or item.data.get("group_id", "")
        if exp_id not in score_map:
            rrf_contribution = t_weight / (rank + rrf_k)
            score_map[exp_id] = {
                "rrf_score": 0.0,
                "item": item,
                "similarity": item.similarity,
            }
        else:
            rrf_contribution = (0.05 * t_weight) / (rank + rrf_k)
        score_map[exp_id]["rrf_score"] += rrf_contribution

    fused = []
    for _exp_id, data in score_map.items():
        item = data["item"]
        item.similarity = data["similarity"]
        item.rrf_score = data["rrf_score"]
        item.score = data["rrf_score"]
        item.source_type = "hybrid"
        fused.append(item)

    fused.sort(key=lambda x: x.score, reverse=True)
    return fused[:limit]


@dataclass(frozen=True)
class RankProfile:
    """Query-intent-specific ranking weights for the unified retrieval funnel."""

    name: str
    vector_weight: float = 0.70
    fts_weight: float = 0.30
    graph_weight: float = 0.35
    graph_only_factor: float = 0.25
    graph_confirm_factor: float = 0.08
    recency_boost: float = 0.0


RANK_PROFILES: dict[str, RankProfile] = {
    "exact_identifier": RankProfile(
        name="exact_identifier",
        vector_weight=0.55,
        fts_weight=0.45,
        graph_weight=0.18,
        graph_only_factor=0.12,
        graph_confirm_factor=0.06,
        recency_boost=0.0,
    ),
    "semantic_qa": RankProfile(
        name="semantic_qa",
        vector_weight=0.78,
        fts_weight=0.22,
        graph_weight=0.12,
        graph_only_factor=0.10,
        graph_confirm_factor=0.03,
        recency_boost=0.0,
    ),
    "multihop_arch": RankProfile(
        name="multihop_arch",
        vector_weight=0.65,
        fts_weight=0.25,
        graph_weight=0.48,
        graph_only_factor=0.35,
        graph_confirm_factor=0.14,
        recency_boost=0.0,
    ),
    "recency_release": RankProfile(
        name="recency_release",
        vector_weight=0.66,
        fts_weight=0.34,
        graph_weight=0.22,
        graph_only_factor=0.16,
        graph_confirm_factor=0.06,
        recency_boost=0.12,
    ),
}


def resolve_rank_profile(query: str, intent_type: str | None = None) -> RankProfile:
    """Resolve the RankProfile for a query using explicit intent_type or rule classifier."""
    if intent_type and intent_type in RANK_PROFILES:
        return RANK_PROFILES[intent_type]
    from team_memory.services.infra.intent_router import classify_rank_intent

    resolved = classify_rank_intent(query)
    return RANK_PROFILES.get(resolved, RANK_PROFILES["semantic_qa"])


def _parse_ts(raw_ts: object) -> datetime | None:
    if isinstance(raw_ts, datetime):
        return raw_ts if raw_ts.tzinfo else raw_ts.replace(tzinfo=timezone.utc)
    if isinstance(raw_ts, str) and raw_ts.strip():
        try:
            s = raw_ts.strip()
            if s.endswith("Z"):
                s = s[:-1] + "+00:00"
            dt = datetime.fromisoformat(s)
            return dt if dt.tzinfo else dt.replace(tzinfo=timezone.utc)
        except ValueError:
            return None
    return None


def apply_recency_boost(
    candidates: list[SearchResultItem],
    weight: float = 0.10,
    half_life_days: float = 30.0,
) -> list[SearchResultItem]:
    """Gently boost fresher experiences for recency/release-oriented queries."""
    if not candidates or weight <= 0.0:
        return candidates
    now = datetime.now(timezone.utc)
    decay_lambda = math.log(2.0) / max(1.0, half_life_days)
    for item in candidates:
        raw_ts = item.data.get("updated_at") or item.data.get("created_at")
        dt = _parse_ts(raw_ts)
        if dt is None:
            continue
        age_days = max(0.0, (now - dt).total_seconds() / 86400.0)
        freshness = math.exp(-decay_lambda * age_days)
        cur = float(item.score or 0.0)
        if cur > 0.0:
            item.score = cur * (1.0 + weight * freshness)
    candidates.sort(key=lambda x: x.score, reverse=True)
    return candidates


def rrf_fuse4(
    vector_results: list[SearchResultItem],
    fts_results: list[SearchResultItem],
    topic_results: list[SearchResultItem],
    graph_results: list[SearchResultItem],
    limit: int,
    *,
    rrf_k: int = 60,
    vector_weight: float = 0.7,
    fts_weight: float = 0.3,
    graph_weight: float | None = None,
    graph_only_factor: float = 0.08,
    graph_confirm_factor: float = 0.15,
) -> list[SearchResultItem]:
    """Merge vector + FTS + topic + entity-graph results using 4-way RRF.

    Graph results receive RRF rank contribution plus a direct specificity bonus
    proportional to their PPR graph_score, enabling independent multi-hop recall
    even when lexical/vector overlap is zero.
    """
    t_weight = vector_weight * 0.15
    g_weight = graph_weight if graph_weight is not None else (vector_weight * 0.6)

    score_map: dict[str, dict] = {}

    for rank, item in enumerate(vector_results):
        exp_id = item.data.get("id") or item.data.get("group_id", "")
        sim_val = float(item.similarity or 0.0)
        sim_bonus = (2.20 * max(0.0, sim_val - 0.5)) / rrf_k
        rrf_contribution = vector_weight / (rank + rrf_k) + sim_bonus
        if exp_id not in score_map:
            score_map[exp_id] = {
                "rrf_score": 0.0,
                "item": item,
                "similarity": item.similarity,
            }
        score_map[exp_id]["rrf_score"] += rrf_contribution
        if item.similarity > score_map[exp_id]["similarity"]:
            score_map[exp_id]["item"] = item
            score_map[exp_id]["similarity"] = item.similarity

    for rank, item in enumerate(fts_results):
        exp_id = item.data.get("id") or item.data.get("group_id", "")
        fts_r = float(getattr(item, "fts_rank", 0.0) or item.data.get("fts_rank", 0.0) or 0.0)
        fts_scale = min(1.0, 2.5 * fts_r) if fts_r > 0 else 1.0
        rrf_contribution = (fts_weight * fts_scale) / (rank + rrf_k)
        if exp_id not in score_map:
            score_map[exp_id] = {
                "rrf_score": 0.0,
                "item": item,
                "similarity": item.similarity,
            }
        score_map[exp_id]["rrf_score"] += rrf_contribution

    for rank, item in enumerate(topic_results):
        exp_id = item.data.get("id") or item.data.get("group_id", "")
        if exp_id not in score_map:
            rrf_contribution = t_weight / (rank + rrf_k)
            score_map[exp_id] = {
                "rrf_score": 0.0,
                "item": item,
                "similarity": item.similarity,
            }
        else:
            rrf_contribution = (0.05 * t_weight) / (rank + rrf_k)
        score_map[exp_id]["rrf_score"] += rrf_contribution

    hybrid_count = len(score_map)
    for rank, item in enumerate(graph_results):
        exp_id = item.data.get("id") or item.data.get("group_id", "")
        g_score = float(item.data.get("graph_score", 0.0) or 0.0)
        g_factor = min(1.0, max(0.0, g_score))
        if exp_id not in score_map:
            # Sparse-hit backfill only: when Hybrid (Vector+FTS+Topic) already produced
            # enough candidates, do not inject unconfirmed graph-only neighbors that
            # can displace exact/semantic Top-K hits.
            if hybrid_count >= limit:
                continue
            rrf_contribution = (graph_only_factor * g_weight * g_factor) / (rank + rrf_k)
            score_map[exp_id] = {
                "rrf_score": 0.0,
                "item": item,
                "similarity": item.similarity,
            }
        else:
            # Double-confirmed by Vector/FTS + Graph: positive tie-breaker boost.
            score_map[exp_id]["item"].data["graph_score"] = round(g_score, 4)
            rrf_contribution = (graph_confirm_factor * g_weight * g_factor) / (rank + rrf_k)
        score_map[exp_id]["rrf_score"] += rrf_contribution
        if item.similarity > score_map[exp_id]["similarity"]:
            score_map[exp_id]["similarity"] = item.similarity

    fused = []
    for _exp_id, data in score_map.items():
        item = data["item"]
        item.similarity = data["similarity"]
        item.rrf_score = data["rrf_score"]
        item.score = data["rrf_score"]
        item.source_type = "hybrid"
        fused.append(item)

    fused.sort(key=lambda x: x.score, reverse=True)
    return fused[:limit]


def apply_exact_match_boost(
    candidates: list[SearchResultItem],
    query: str,
) -> list[SearchResultItem]:
    """Boost score when query or extracted technical identifiers match title/content."""
    if not query or not query.strip():
        return candidates
    q = query.strip()
    q_lower = q.lower()
    exact_boost = 0.4
    contains_boost = 0.15

    tech_tokens: list[str] = []
    seen_tokens: set[str] = set()
    for m in _TECH_ID_RE.finditer(q):
        tok = (m.group(1) or m.group(0)).strip().lower()
        if len(tok) >= 3 and tok not in seen_tokens:
            seen_tokens.add(tok)
            tech_tokens.append(tok)

    for item in candidates:
        data = item.data
        titles_to_check: list[str] = []
        if data.get("title"):
            titles_to_check.append(data["title"])
        for child in data.get("children", []):
            if child.get("title"):
                titles_to_check.append(child["title"])

        match_type = ""
        for t in titles_to_check:
            t_stripped = (t or "").strip()
            if not t_stripped:
                continue
            if q == t_stripped:
                match_type = "exact"
                break
            if q_lower in t_stripped.lower():
                match_type = "contains"
                break

        old_score = float(item.score or 0.0)
        if match_type:
            data["exact_title_match"] = match_type
            if 0.0 < old_score < 0.1:
                mult = 1.55 if match_type == "exact" else 1.30
                item.score = old_score * mult
            else:
                boost = exact_boost if match_type == "exact" else contains_boost
                item.score = old_score + boost
        else:
            data["exact_title_match"] = ""

        if tech_tokens:
            tags_str = " ".join(str(t) for t in (data.get("tags") or []))
            title_blob = f"{' '.join(titles_to_check)} {tags_str}".lower()
            body_blob = f"{data.get('description') or ''} {data.get('solution') or ''}".lower()
            matched_weight = 0.0
            for tok in tech_tokens:
                if tok in title_blob:
                    matched_weight += 1.0
                elif tok in body_blob:
                    matched_weight += 0.65
            if matched_weight > 0:
                id_ratio = min(1.0, matched_weight / len(tech_tokens))
                data["identifier_match_score"] = round(id_ratio, 3)
                cur_score = float(item.score or 0.0)
                if 0.0 < cur_score < 0.1:
                    item.score = cur_score * (1.0 + 0.40 * id_ratio)
                else:
                    item.score = cur_score + 0.15 * id_ratio
        else:
            cjk_runs = re.findall(r"[\u4e00-\u9fff]{2,}", q)
            cjk_bigrams: set[str] = set()
            for run in cjk_runs:
                for i in range(len(run) - 1):
                    cjk_bigrams.add(run[i : i + 2])
            if len(cjk_bigrams) >= 3:
                tags_str = " ".join(str(t) for t in (data.get("tags") or []))
                title_blob = f"{' '.join(titles_to_check)} {tags_str}"
                hit_bg = sum(1 for bg in cjk_bigrams if bg in title_blob)
                if hit_bg >= 2:
                    bg_ratio = min(1.0, hit_bg / max(4, len(cjk_bigrams) * 0.5))
                    cur_score = float(item.score or 0.0)
                    if 0.0 < cur_score < 0.1:
                        item.score = cur_score * (1.0 + 0.25 * bg_ratio)
                    else:
                        item.score = cur_score + 0.08 * bg_ratio

    candidates.sort(key=lambda x: x.score, reverse=True)
    return candidates


IMPLICIT_FEEDBACK_WEIGHT = 0.5


def compute_bayesian_utility_rate(
    recall_count: int,
    used_count: int | float,
    negative_feedback_count: int | float = 0,
    alpha0: float = 1.0,
    beta0: float = 4.0,
    *,
    implicit_positive_count: int = 0,
    implicit_negative_count: int = 0,
    implicit_weight: float = IMPLICIT_FEEDBACK_WEIGHT,
) -> float:
    """Compute Bayesian-smoothed utility rate from recall, adoption, and explicit/implicit feedback."""
    eff_used = max(0.0, float(used_count)) + implicit_weight * max(0, int(implicit_positive_count))
    eff_neg = max(0.0, float(negative_feedback_count)) + implicit_weight * max(0, int(implicit_negative_count))
    return (alpha0 + eff_used) / (alpha0 + beta0 + max(0, recall_count) + 3.0 * eff_neg)


def apply_popularity_boost(
    candidates: list[SearchResultItem],
    *,
    popularity_recall_weight: float = 0.02,
    popularity_used_weight: float = 0.1,
    popularity_decay_lambda: float = 0.05,
    popularity_age_floor_ratio: float = 0.3,
    popularity_scale: float = 0.3,
    implicit_feedback_weight: float = IMPLICIT_FEEDBACK_WEIGHT,
) -> list[SearchResultItem]:
    """Boost score based on recall_count, explicit/implicit adoption & feedback with time decay.

    Explicit feedback (used_count / negative_feedback_count) has weight 1.0;
    implicit judge feedback (implicit_positive_count / implicit_negative_count)
    has weight 0.5 by default so it smoothly guides ranking without overpowering
    explicit human ratings.
    """
    alpha = popularity_recall_weight
    beta = popularity_used_weight
    lam = popularity_decay_lambda
    floor_ratio = popularity_age_floor_ratio
    gamma = popularity_scale

    now = datetime.now(timezone.utc)

    for item in candidates:
        data = item.data
        recall_count = int(data.get("recall_count", 0) or 0)
        used_count = int(data.get("used_count", 0) or 0)
        neg_count = int(data.get("negative_feedback_count", 0) or 0)
        imp_pos = int(data.get("implicit_positive_count", 0) or 0)
        imp_neg = int(data.get("implicit_negative_count", 0) or 0)

        eff_used = float(used_count) + implicit_feedback_weight * float(imp_pos)
        eff_neg = float(neg_count) + implicit_feedback_weight * float(imp_neg)

        if recall_count == 0 and eff_used == 0.0 and eff_neg == 0.0:
            # No popularity signal — skip computation
            data["popularity_boost"] = 1.0
            data["utility_rate"] = round(compute_bayesian_utility_rate(0, 0, 0), 4)
            continue

        utility_rate = compute_bayesian_utility_rate(recall_count, eff_used, eff_neg)
        recall_dampener = min(1.0, utility_rate / 0.2) if eff_used == 0.0 else 1.0
        effective_alpha = alpha * recall_dampener
        effective_beta = beta * (1.0 + 3.0 * utility_rate)

        is_protected = bool(data.get("is_pinned")) or str(data.get("epistemic_tier") or "").lower() == "verified"

        # Popularity with log compression and negative feedback penalty
        popularity = math.log(1.0 + effective_alpha * recall_count + effective_beta * eff_used)
        neg_penalty = 0.0 if is_protected else math.log(1.0 + 0.4 * eff_neg)

        # Time decay with age floor
        # raw_age is based on updated_at (most recent activity)
        age_days = 0.0
        updated_raw = data.get("updated_at")
        if updated_raw:
            try:
                if isinstance(updated_raw, str):
                    ts = datetime.fromisoformat(updated_raw)
                elif isinstance(updated_raw, datetime):
                    ts = updated_raw
                else:
                    ts = None
                if ts:
                    if ts.tzinfo is None:
                        ts = ts.replace(tzinfo=timezone.utc)
                    age_days = (now - ts).total_seconds() / 86400
            except (ValueError, TypeError):
                pass

        # Apply age floor: effective_age = max(raw_age, created_age * ratio)
        created_age = 0.0
        created_raw = data.get("created_at")
        if created_raw:
            try:
                if isinstance(created_raw, str):
                    cts = datetime.fromisoformat(created_raw)
                elif isinstance(created_raw, datetime):
                    cts = created_raw
                else:
                    cts = None
                if cts:
                    if cts.tzinfo is None:
                        cts = cts.replace(tzinfo=timezone.utc)
                    created_age = (now - cts).total_seconds() / 86400
            except (ValueError, TypeError):
                pass
        floor_age = created_age * floor_ratio
        effective_age = max(age_days, floor_age)

        decay = math.exp(-lam * effective_age)
        if is_protected:
            boost = max(0.5, 1.0 + popularity * decay * gamma)
        else:
            # Decay positive popularity with age, but keep negative feedback penalty
            # age-invariant, strictly monotonic in eff_neg, and scaled by gamma.
            neg_term = neg_penalty
            if eff_neg > eff_used:
                neg_term += 0.25 * min(3.0, eff_neg - eff_used)
            boost = max(0.5, 1.0 + (popularity * decay - neg_term) * gamma)
        if 0.0 < float(item.score or 0.0) < 0.1 and eff_used == 0.0 and eff_neg == 0.0:
            # Passive recall without verified adoption acts only as a gentle tie-breaker in RRF scale
            boost = min(1.005, boost)

        # High-recall zero-adoption CTR penalty: demote "black-hole" cards recalled >=50 times
        # with 0 explicit/implicit adoptions so they stop crowding out useful Top-5 results.
        if not is_protected and eff_used == 0.0 and recall_count >= 50:
            zero_use_penalty = min(0.55, 0.15 * math.log(1.0 + (recall_count - 40) / 20.0))
            boost = max(0.45, boost * (1.0 - zero_use_penalty))

        item.score = float(item.score) * boost
        data["popularity_boost"] = round(boost, 4)
        data["utility_rate"] = round(utility_rate, 4)

    candidates.sort(key=lambda x: x.score, reverse=True)
    return candidates


def apply_adaptive_filter(
    candidates: list[SearchResultItem],
    *,
    min_confidence_ratio: float = 0.6,
    score_gap_threshold: float = 0.15,
    adaptive_min_keep: int = 3,
) -> list[SearchResultItem]:
    """Apply adaptive score filtering using similarity scores.

    Two strategies:
    1. Dynamic threshold: filter results below min_confidence_ratio * top-1.
    2. Elbow detection: cut when score gap exceeds threshold.
    """
    if not candidates:
        return candidates

    has_similarity = any(c.similarity > 0 for c in candidates)
    is_hybrid = any(getattr(c, "rrf_score", 0.0) > 0 for c in candidates)
    top_raw_score = float(candidates[0].score or 1.0)
    top_sim = (
        max((c.similarity for c in candidates if c.similarity > 0), default=1.0)
        if has_similarity
        else top_raw_score
    )

    def _score(item: SearchResultItem) -> float:
        if not has_similarity:
            return float(item.score)
        if item.similarity > 0:
            return float(item.similarity)
        if top_raw_score > 0:
            return min(top_sim, (float(item.score) / top_raw_score) * top_sim)
        return 0.0

    threshold = top_sim * min_confidence_ratio
    min_keep = adaptive_min_keep

    filtered = [candidates[0]]

    for i in range(1, len(candidates)):
        curr = candidates[i]
        curr_s = _score(curr)

        if curr.data.get("exact_title_match") or curr.data.get("identifier_match_score"):
            filtered.append(curr)
            continue

        if is_hybrid:
            # In hybrid RRF mode, candidates are ordered by fused RRF score rather than
            # cosine similarity, so similarity is non-monotonic across ranks. Skip only
            # individual items below threshold instead of breaking early.
            raw_ratio = (float(curr.score) / top_raw_score) if top_raw_score > 0 else 0.0
            if curr_s < threshold and raw_ratio < min_confidence_ratio:
                continue
            filtered.append(curr)
            continue

        if curr_s < threshold:
            break

        prev_s = _score(candidates[i - 1])
        if (
            len(filtered) >= min_keep
            and prev_s > curr_s
            and (prev_s - curr_s) / prev_s > score_gap_threshold
        ):
            break

        filtered.append(curr)

    return filtered


def label_confidence(
    candidates: list[SearchResultItem],
) -> list[SearchResultItem]:
    """Label each result with a confidence level based on its score.

    - high: >= 80% of top score
    - medium: >= 50% of top score
    - low: < 50% of top score
    """
    if not candidates:
        return candidates

    top_score = candidates[0].score if candidates[0].score > 0 else 1.0

    for item in candidates:
        ratio = item.score / top_score if top_score > 0 else 0
        if ratio >= 0.8:
            item.confidence = "high"
        elif ratio >= 0.5:
            item.confidence = "medium"
        else:
            item.confidence = "low"

    return candidates


EPISTEMIC_WEIGHTS: dict[str, float] = {
    "verified": 1.04,
    "tool_grounded": 1.02,
    "auto_extract": 1.00,
}

STALENESS_WEIGHTS: dict[str, float] = {
    "fresh": 1.00,
    "possibly_stale": 0.90,
    "stale": 0.78,
}

STALE_WARNING_TEXT = "关联代码文件已变动，采纳前请核实当前源码"


def apply_epistemic_and_staleness_adjustment(
    candidates: list[SearchResultItem],
) -> list[SearchResultItem]:
    """Calibrate ranking scores using epistemic_tier and staleness_status (0ms pure memory).

    Applied AFTER adaptive filtering so gentle tie-breaking boosts/penalties never
    trigger false truncation or drop stale items before their stale_warning is shown.
    """
    if not candidates:
        return candidates

    for item in candidates:
        data = item.data
        tier = str(data.get("epistemic_tier") or "auto_extract").lower()
        staleness = str(data.get("staleness_status") or "fresh").lower()

        w_ep = EPISTEMIC_WEIGHTS.get(tier, 1.00)
        w_st = STALENESS_WEIGHTS.get(staleness, 1.00)
        factor = w_ep * w_st

        if factor != 1.0 and float(item.score or 0.0) > 0.0:
            item.score = float(item.score) * factor
        data["epistemic_staleness_factor"] = round(factor, 4)

    candidates.sort(key=lambda x: x.score, reverse=True)
    return candidates


def detect_low_confidence(
    candidates: list[SearchResultItem],
    *,
    sim_threshold: float = 0.58,
    fts_threshold: float = 0.1,
) -> bool:
    """Multi-signal CRAG low-confidence gate (0ms).

    Returns True only when top candidate lacks strong vector similarity,
    lacks strong FTS rank, and has neither exact title nor identifier match.
    """
    if not candidates:
        return False

    top = candidates[0]
    data = top.data if isinstance(top.data, dict) else {}
    if data.get("exact_title_match") or float(data.get("identifier_match_score") or 0.0) > 0.0:
        return False

    top_sim = max(float(getattr(top, "similarity", 0.0) or 0.0), float(data.get("similarity", 0.0) or 0.0))
    top_fts = max(float(getattr(top, "fts_rank", 0.0) or 0.0), float(data.get("fts_rank", 0.0) or 0.0))

    if top_sim >= sim_threshold or top_fts >= fts_threshold:
        return False

    return True
