"""Outbound secret and private-key firewall for external LLM / Decisions calls.

Strictly blocks accidental egress of private keys, bearer/JWT tokens, and raw
API credentials before any HTTP payload leaves the process.
"""

from __future__ import annotations

import base64
import binascii
import re
from pathlib import Path
from typing import Any


class SecretEgressForbiddenError(RuntimeError):
    """Raised when an outbound LLM/Decisions payload contains forbidden credentials."""

    def __init__(self, findings: list[str], *, caller: str = "llm") -> None:
        self.findings = list(findings)
        self.caller = caller
        summary = ", ".join(self.findings[:5])
        super().__init__(f"[{caller}] Outbound secret/private-key egress forbidden: {summary}")


_PRIVATE_KEY_RE = re.compile(
    r"(?:-{5}BEGIN (?:[A-Z0-9 _-]{1,32} )?PRIVATE KEY-{5}"
    r"|-{5}BEGIN PGP PRIVATE KEY BLOCK-{5}"
    r"|PuTTY-User-Key-File-[0-9]+:)",
    re.IGNORECASE,
)

_RAW_TOKEN_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("private_key_block", _PRIVATE_KEY_RE),
    ("aws_access_key", re.compile(r"\b(?:AKIA|ASIA)[0-9A-Z]{16}\b")),
    ("google_api_key", re.compile(r"\bAIza[0-9A-Za-z_-]{35}\b")),
    ("github_pat", re.compile(r"\b(?:gh[pousr]_[A-Za-z0-9_]{24,}|github_pat_[A-Za-z0-9_]{22,})\b")),
    ("slack_token", re.compile(r"\bxox[baprs]-[0-9A-Za-z-]{20,}\b")),
    (
        "jwt_or_ugate_token",
        re.compile(r"\beyJ[A-Za-z0-9_-]{10,}\.eyJ[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}\b"),
    ),
)

_SK_KEY_RE = re.compile(r"\bsk-(?:proj-|ant-|live-)?[A-Za-z0-9_-]{20,}\b")
_SAFE_PLACEHOLDER_SK_RE = re.compile(
    r"^sk-(?:test|mock|dummy|fake|example|placeholder|your|xxx+|000+)[A-Za-z0-9_-]*$",
    re.IGNORECASE,
)

_AUTH_HEADER_RE = re.compile(
    r"""(?i)\bauthorization["']?\s*[:=]\s*["']?(?:bearer|basic)\s+([^\s"',;}{()<>]{12,})"""
)
_STANDALONE_BEARER_RE = re.compile(r"""(?i)\bbearer\s+([A-Za-z0-9._~+/-]{16,}=*)""")

_QUOTED_ASSIGNED_SECRET_RE = re.compile(
    r"""(?i)["']?\b(?:[a-z0-9]+[_-])*(private[_-]?key|secret[_-]?key|client[_-]?secret|ugate[_-]?token"""
    r"""|access[_-]?token|auth[_-]?token|bearer[_-]?token|refresh[_-]?token|api[_-]?key|password|passwd)"""
    r"""\b["']?\s*[:=]\s*(?:"((?:\\.|[^"\\\r\n]){12,})"|'((?:\\.|[^'\\\r\n]){12,})')"""
)

_UNQUOTED_ASSIGNED_SECRET_RE = re.compile(
    r"(?i)[\"']?\b(?:[a-z0-9]+[_-])*(private[_-]?key|secret[_-]?key|client[_-]?secret|ugate[_-]?token"
    r"|access[_-]?token|auth[_-]?token|bearer[_-]?token|refresh[_-]?token|api[_-]?key|password|passwd)"
    r"\b[\"']?[ \t]*[:=][ \t]*(?:\r?\n[ \t]+)?(?![\"'])([^\s\"',;}{()#]{12,})"
)

_SENSITIVE_KEY_NAME_RE = re.compile(
    r"(?i)^(?:[a-z0-9]+[_-])*(private[_-]?key|secret[_-]?key|client[_-]?secret|ugate[_-]?token"
    r"|access[_-]?token|auth[_-]?token|bearer[_-]?token|refresh[_-]?token|api[_-]?key|password|passwd)$"
)

_CODE_IDENT_VALUE_RE = re.compile(
    r"^(?:"
    r"[a-z_][a-z0-9_]*(?:\.[a-z_][a-z0-9_]*)+"
    r"|(?:resolved|default|fallback|candidate|effective|configured|override|custom)_[a-z_]+"
    r"|[a-z_]+_(?:key|token|secret|password|passwd|var|val|value|env|cfg|config|arg|param)"
    r"|(?:[A-Z0-9]+_)+(?:KEY|TOKEN|SECRET|PASSWORD|PASSWD|ENV)"
    r")$"
)

_SAFE_VALUE_PREFIXES = (
    "${",
    "$",
    "<",
    "your_",
    "your-",
    "example",
    "placeholder",
    "dummy",
    "mock",
    "fake",
    "test_",
    "test-",
    "none",
    "null",
    "redacted",
    "changeme",
    "xxxx",
    "****",
)

_FORBIDDEN_FILE_SUFFIXES = frozenset(
    {
        ".pem",
        ".key",
        ".p12",
        ".pfx",
        ".keystore",
        ".jks",
        ".kdbx",
        ".ovpn",
    }
)

_FORBIDDEN_FILE_NAMES = frozenset(
    {
        ".env",
        ".env.local",
        ".env.production",
        ".env.development",
        "scripts.env",
        "ruliu.env",
        "id_rsa",
        "id_ed25519",
        "id_ecdsa",
        "id_dsa",
        ".netrc",
        ".npmrc",
        ".pypirc",
        "credentials.json",
    }
)


def _is_placeholder_secret(value: str, *, is_quoted: bool = True) -> bool:
    v = value.strip().strip("\"'")
    low = v.lower()
    if not v or len(set(low)) <= 2:
        return True
    if low.startswith(_SAFE_VALUE_PREFIXES):
        return True
    if not is_quoted and _CODE_IDENT_VALUE_RE.match(v):
        return True
    if "/" in v and not any(ch.isdigit() for ch in v) and all(c.isalnum() or c in "/._-" for c in v):
        # Plain file/module path without high-entropy token digits or punctuation
        return True
    return False


def scan_text_secrets(text: str) -> list[str]:
    """Scan a text string and return deduplicated secret category labels (never raw values)."""
    if not text:
        return []
    hits: list[str] = []

    for label, pattern in _RAW_TOKEN_PATTERNS:
        if pattern.search(text):
            hits.append(label)

    for match in _SK_KEY_RE.finditer(text):
        candidate = match.group(0)
        if not _SAFE_PLACEHOLDER_SK_RE.match(candidate):
            hits.append("sk_api_key")
            break

    for match in _AUTH_HEADER_RE.finditer(text):
        token_val = match.group(1)
        if not _is_placeholder_secret(token_val, is_quoted=True):
            hits.append("bearer_token")
            break

    if "bearer_token" not in hits:
        for match in _STANDALONE_BEARER_RE.finditer(text):
            full_prefix = match.group(0).split(None, 1)[0]
            token_val = match.group(1)
            # Avoid matching lowercase English prose "bearer responsibilities" while catching
            # capitalized `Bearer <opaque>` or any mixed-case/numeric/symbol token.
            if token_val.isalpha() and token_val.islower() and full_prefix != "Bearer":
                continue
            if not _is_placeholder_secret(token_val, is_quoted=True):
                hits.append("bearer_token")
                break

    for match in _QUOTED_ASSIGNED_SECRET_RE.finditer(text):
        key_name = match.group(1).lower()
        secret_val = match.group(2) if match.group(2) is not None else (match.group(3) or "")
        if not _is_placeholder_secret(secret_val, is_quoted=True):
            hits.append(f"assigned_{key_name}")
            break

    for match in _UNQUOTED_ASSIGNED_SECRET_RE.finditer(text):
        key_name = match.group(1).lower()
        secret_val = match.group(2)
        if not _is_placeholder_secret(secret_val, is_quoted=False):
            hits.append(f"assigned_{key_name}")
            break

    return list(dict.fromkeys(hits))


def _verified_binary_media_magic_len(mime_type: str, raw: bytes) -> int:
    """Return magic header length (>0) only when mime_type and bytes match binary media."""
    mime_low = mime_type.strip().lower().split(";", 1)[0].strip()
    if not mime_low.startswith(("image/", "audio/", "video/")):
        return 0
    if mime_low == "image/png" and raw.startswith(b"\x89PNG\r\n\x1a\n"):
        return 8
    if mime_low in ("image/jpeg", "image/jpg") and raw.startswith(b"\xff\xd8\xff"):
        return 3
    if mime_low == "image/gif" and raw.startswith((b"GIF87a", b"GIF89a")):
        return 6
    if mime_low == "image/webp" and len(raw) >= 12 and raw[:4] == b"RIFF" and raw[8:12] == b"WEBP":
        return 12
    if (
        mime_low in ("video/mp4", "video/quicktime", "audio/mp4", "audio/m4a")
        and len(raw) >= 12
        and raw[4:8] in (b"ftyp", b"moov", b"mdat", b"wide", b"free")
    ):
        return 8
    if mime_low == "video/webm" and raw.startswith(b"\x1a\x45\xdf\xa3"):
        return 4
    if mime_low in ("audio/wav", "audio/x-wav") and len(raw) >= 12 and raw[:4] == b"RIFF" and raw[8:12] == b"WAVE":
        return 12
    if mime_low in ("audio/mpeg", "audio/mp3"):
        if raw.startswith(b"ID3"):
            return 3
        if len(raw) >= 2 and raw[0] == 0xFF and (raw[1] & 0xE0) == 0xE0:
            return 2
    if mime_low == "audio/ogg" and raw.startswith(b"OggS"):
        return 4
    return 0


def scan_egress_secrets(payload: Any) -> list[str]:
    """Recursively scan nested str/dict/list payloads without mutating input."""
    findings: list[str] = []

    def _walk(node: Any) -> None:
        if node is None:
            return
        if isinstance(node, str):
            for item in scan_text_secrets(node):
                if item not in findings:
                    findings.append(item)
            return
        if isinstance(node, dict):
            for k, v in node.items():
                if k == "data" and isinstance(node.get("mime_type"), str) and isinstance(v, str):
                    try:
                        raw_media = base64.b64decode(v, validate=True)
                    except (binascii.Error, ValueError):
                        raw_media = None
                    if raw_media is not None:
                        magic_len = _verified_binary_media_magic_len(node["mime_type"], raw_media)
                        decoded_body = (
                            raw_media[:magic_len].decode("utf-8", errors="replace")
                            + "\n"
                            + raw_media[magic_len:].decode("utf-8", errors="replace")
                        )
                        _walk(decoded_body)
                        if magic_len > 0:
                            _walk(k)
                            continue
                if isinstance(k, str):
                    m_key = _SENSITIVE_KEY_NAME_RE.match(k.strip())
                    if (
                        m_key
                        and isinstance(v, str)
                        and len(v.strip()) >= 12
                        and not _is_placeholder_secret(v, is_quoted=True)
                    ):
                        label = f"assigned_{m_key.group(1).lower()}"
                        if label not in findings:
                            findings.append(label)
                _walk(k)
                _walk(v)
            return
        if isinstance(node, (list, tuple, set)):
            for elem in node:
                _walk(elem)

    _walk(payload)
    return findings


def assert_egress_safe(payload: Any, *, caller: str = "llm") -> None:
    """Raise SecretEgressForbiddenError if payload contains any forbidden credential."""
    findings = scan_egress_secrets(payload)
    if findings:
        raise SecretEgressForbiddenError(findings, caller=caller)


def _check_single_path_forbidden(p: Path, *, caller: str) -> None:
    name_low = p.name.lower()
    if name_low.endswith((".example", ".sample", ".template")):
        return
    part_names = {part.lower() for part in p.parts}
    if ".ssh" in part_names or ".gnupg" in part_names:
        raise SecretEgressForbiddenError([f"forbidden_dir:{p.name}"], caller=caller)
    if (
        name_low in _FORBIDDEN_FILE_NAMES
        or p.suffix.lower() in _FORBIDDEN_FILE_SUFFIXES
        or name_low.startswith(".eac_ugate_token")
        or (name_low.startswith(".env.") and not name_low.endswith((".example", ".sample")))
        or ("service-account" in name_low and name_low.endswith(".json"))
    ):
        raise SecretEgressForbiddenError([f"forbidden_file:{p.name}"], caller=caller)


def assert_file_path_egress_safe(file_path: str | Path, *, caller: str = "llm") -> None:
    """Block sensitive credential/key files (including symlink targets) from outbound calls."""
    raw_path = Path(file_path).expanduser()
    _check_single_path_forbidden(raw_path, caller=caller)
    try:
        resolved = raw_path.resolve(strict=False)
    except OSError:
        resolved = raw_path
    if resolved != raw_path:
        _check_single_path_forbidden(resolved, caller=caller)
