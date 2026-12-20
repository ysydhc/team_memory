"""Backward-compatible re-exports for rule-based query noise classification.

Canonical stateless implementation lives in ``team_memory.utils.query_noise``
so ``hooks/`` and ``services/`` can import it without violating layer boundaries.
"""

from __future__ import annotations

from team_memory.utils.query_noise import (
    _BARE_PROJECT_OR_TICKET_RE,
    _COMMAND_PREFIXES,
    _DEICTIC_FOLLOWUP_RE,
    _META_SESSION_RE,
    _NUMBERED_STEPS,
    _PYTEST_HEADER_RE,
    _RECALL_OR_DOMAIN_GUARD_RE,
    _SECOND_STEP,
    _SHORT_QUERY_MAX,
    _SYSTEM_PROMPT_PREFIXES,
    _TECH_SIGNAL_RE,
    _TEST_COMMAND_PATTERN,
    _TRIVIAL_PATTERNS,
    SYSTEM_HELPER_PROJECTS,
    NoiseReason,
    classify_noise_rule,
    has_technical_retrieval_signal,
    is_automated_observer_prompt,
    is_system_helper_session,
)

__all__ = [
    "SYSTEM_HELPER_PROJECTS",
    "NoiseReason",
    "classify_noise_rule",
    "has_technical_retrieval_signal",
    "is_automated_observer_prompt",
    "is_system_helper_session",
    "_BARE_PROJECT_OR_TICKET_RE",
    "_COMMAND_PREFIXES",
    "_DEICTIC_FOLLOWUP_RE",
    "_META_SESSION_RE",
    "_NUMBERED_STEPS",
    "_PYTEST_HEADER_RE",
    "_RECALL_OR_DOMAIN_GUARD_RE",
    "_SECOND_STEP",
    "_SHORT_QUERY_MAX",
    "_SYSTEM_PROMPT_PREFIXES",
    "_TECH_SIGNAL_RE",
    "_TEST_COMMAND_PATTERN",
    "_TRIVIAL_PATTERNS",
]
