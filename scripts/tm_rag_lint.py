#!/usr/bin/env python3
"""Deterministic 0ms RAG preflight validator for memory-experience & memory-archive.

Mirrors the exact extraction and mutation rules in:
- team_memory.services.memory.evidence_anchors
- team_memory.services.memory.mutation_resolver
- team_memory.services.archive.archive (EMBEDDING_CONTENT_BUDGET = 2400)

Exit codes:
  0 — valid (warnings, if any, are non-blocking diagnostics)
  1 — blocking contract violation (fix before calling memory_save / tm-cli)
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

EMBEDDING_CONTENT_BUDGET = 2400

_KNOWN_CODE_EXTS = frozenset({
    "py", "pyi", "go", "rs", "java", "kt", "kts", "scala",
    "c", "h", "cc", "cpp", "hpp", "m", "mm", "swift",
    "js", "jsx", "mjs", "cjs", "ts", "tsx", "vue", "svelte",
    "rb", "php", "cs", "fs", "lua", "zig", "dart", "ex", "exs",
    "sh", "bash", "zsh", "fish", "ps1", "sql", "proto", "graphql", "gql",
    "yaml", "yml", "toml", "json", "ini", "cfg", "conf", "env",
    "tf", "hcl", "dockerfile", "mk", "cmake", "gradle",
    "html", "css", "scss", "md", "rst",
})
_ROOT_BUILD_FILES = frozenset({
    "Makefile", "Dockerfile", "Jenkinsfile", "Procfile", "Vagrantfile",
    "pyproject.toml", "Cargo.toml", "go.mod", "go.sum", "package.json",
    "tsconfig.json", "pom.xml", "build.gradle", "build.gradle.kts",
    "CMakeLists.txt", "setup.py", "setup.cfg", "alembic.ini",
})
_SLASH_PATH_RE = re.compile(
    r"(?<![A-Za-z0-9_:/.-])"
    r"(?:\./|\.\./)?"
    r"(?:[A-Za-z0-9_.-]+/)+[A-Za-z0-9_.-]+\.([A-Za-z0-9]{1,12})"
    r"(?![A-Za-z0-9_.-])"
)
_BARE_FILE_RE = re.compile(
    r"(?<![A-Za-z0-9_:/.-])([A-Za-z0-9_-]{2,64})\.([A-Za-z0-9]{1,10})(?![A-Za-z0-9_/.-])"
)
_BACKTICK_SPAN_RE = re.compile(r"`([^`\n]{2,96})`")
_SYMBOL_TOKEN_RE = re.compile(
    r"^(?:[A-Za-z_][A-Za-z0-9_]*\.[A-Za-z_][A-Za-z0-9_.]*|"
    r"[A-Za-z_][A-Za-z0-9_]*(?:_[A-Za-z0-9]+)+|"
    r"[a-z]+[A-Z][A-Za-z0-9]*|"
    r"[A-Z][a-z0-9]+[A-Z][A-Za-z0-9]*)"
    r"(?:\(\))?$"
)
_COMMIT_SHA_RE = re.compile(
    r"(?:commit[\s:#]+|@)([0-9a-f]{7,40})\b",
    re.IGNORECASE,
)
_STRONG_SUPERSEDE_MARKERS = (
    "deprecated", "obsolete", "replaced by", "superseded", "no longer",
    "upgrade to", "migrated from", "废弃", "弃用", "不再使用", "已过时", "替代", "升级为",
)
_KEY_VAL_RE = re.compile(r"\b([a-zA-Z_][a-zA-Z0-9_.-]{1,40})\s*(?:=|:)\s*([^\s,;，；\n]{1,48})")
_TOOL_GROUNDED_RE = re.compile(
    r"(?:\b(?:pytest|go\s+test|cargo\s+test|npm\s+test|pnpm\s+test|vitest|jest|ruff|mypy)\b[^\n]{0,80}\b(?:pass(?:ed)?|ok|0\s+errors?)\b)"
    r"|(?:\bexit[\s_-]*code\s*[:=]?\s*0\b)"
    r"|(?:\b\d+\s+passed\b)"
    r"|(?:测试通过|单测通过|编译通过|验证通过|退出码\s*0)",
    re.IGNORECASE,
)
_NEGATIVE_KNOWLEDGE_RE = re.compile(
    r"(?:已证伪|反模式|禁止|切勿|严禁|禁忌|误区|踩坑|不适用|边界|failed\s+attempt|anti-pattern|do\s+not)",
    re.IGNORECASE,
)


def extract_anchors(text: str) -> tuple[dict[str, object], list[str]]:
    """Return (anchors_dict, bare_filenames_without_slash)."""
    files: list[str] = []
    seen_files: set[str] = set()
    for m in _SLASH_PATH_RE.finditer(text):
        raw = m.group(0)
        ext = m.group(1).lower()
        if ext not in _KNOWN_CODE_EXTS:
            continue
        norm = raw[2:] if raw.startswith("./") else raw
        if "://" in norm or "..." in norm or norm.startswith("path/to/"):
            continue
        if norm not in seen_files:
            seen_files.add(norm)
            files.append(norm)
    for root_f in _ROOT_BUILD_FILES:
        if re.search(rf"(?<![A-Za-z0-9_/.-]){re.escape(root_f)}(?![A-Za-z0-9_/.-])", text):
            if root_f not in seen_files:
                seen_files.add(root_f)
                files.append(root_f)

    bare_files: list[str] = []
    for m in _BARE_FILE_RE.finditer(text):
        full = m.group(0)
        ext = m.group(2).lower()
        if full in _ROOT_BUILD_FILES or ext not in _KNOWN_CODE_EXTS:
            continue
        # Skip version numbers like v1.2 or Python 3.13 or domain names
        if m.group(1).isdigit() or ext in ("com", "cn", "io", "org", "net"):
            continue
        # Check if part of an already-matched slash path
        if any(full in fp for fp in seen_files):
            continue
        if full not in bare_files:
            bare_files.append(full)

    symbols: list[str] = []
    seen_syms: set[str] = set()
    for m in _BACKTICK_SPAN_RE.finditer(text):
        cand = m.group(1).strip()
        if "/" in cand or " " in cand:
            continue
        clean = cand[:-2] if cand.endswith("()") else cand
        if _SYMBOL_TOKEN_RE.match(cand) and len(clean) >= 3 and clean not in seen_syms:
            seen_syms.add(clean)
            symbols.append(clean)

    sha_match = _COMMIT_SHA_RE.search(text)
    anchors: dict[str, object] = {}
    if files:
        anchors["file_paths"] = files[:16]
    if symbols:
        anchors["symbols"] = symbols[:16]
    if sha_match:
        anchors["commit_sha"] = sha_match.group(1).lower()
    return anchors, bare_files[:8]


def _check_project_name(project: str, errors: list[str]) -> None:
    p = (project or "").strip()
    if not p:
        errors.append("Missing --project (must be canonical main repo name, never empty).")
        return
    if "/" in p or "-wt-" in p or p.endswith("-feature") or p.startswith("worktree"):
        errors.append(
            f"Invalid --project '{p}': looks like a path or temporary Git worktree; "
            "use canonical repo name (e.g. mobile-sdk-android, mobile-sdk-ios, backend-api, team_doc)."
        )


def lint_experience(args: argparse.Namespace) -> tuple[list[str], list[str], dict[str, object]]:
    errors: list[str] = []
    warnings: list[str] = []

    _check_project_name(args.project, errors)
    title = (args.title or "").strip()
    problem = (args.problem or "").strip()
    solution = (args.solution or "").strip()
    evidence = (args.evidence or "").strip()

    if len(title) < 6 or len(title) > 120:
        errors.append("Title must be between 6 and 120 chars (<Module> + <Core Pitfall/Decision>).")
    if len(problem) < 15:
        errors.append("Problem is too short (<15 chars); include query-mirroring symptom/error signature.")
    if len(solution) < 25:
        errors.append("Solution is too short (<25 chars); include root cause, verified fix, and code anchors.")
    if "path/to/" in f"{problem}\n{solution}":
        errors.append("Placeholder 'path/to/' detected; use real repository-relative paths containing '/'.")

    combined = "\n".join(x for x in (title, problem, solution, evidence) if x)
    anchors, bare_files = extract_anchors(combined)

    if not anchors.get("file_paths") and not anchors.get("symbols"):
        warnings.append(
            "Zero code anchors extracted! Add relative file paths with '/' (e.g. src/pkg/mod.py) "
            "or backticked symbols (e.g. `ClassName.method`) so staleness & hybrid FTS grounding work."
        )
    if bare_files:
        warnings.append(
            f"Bare filenames without '/' ignored by evidence_anchors: {', '.join(bare_files)}. "
            "Prefix with parent directory (e.g. src/.../file.py)."
        )

    if not _NEGATIVE_KNOWLEDGE_RE.search(solution):
        warnings.append(
            "Solution lacks explicit negative knowledge / boundary marker "
            "(e.g. '已证伪/禁止：...' or '适用边界：...'). Adding failed attempts prevents repeat agent loops."
        )

    tier = args.epistemic_tier or ""
    has_tool_signal = bool(evidence) or bool(_TOOL_GROUNDED_RE.search(combined))
    if tier in ("tool_grounded", "verified") and not has_tool_signal:
        errors.append(
            f"--epistemic-tier={tier} requires --evidence '<cmd -> N passed, exit code 0>' "
            "or explicit test-pass output in solution."
        )
    inferred_tier = tier or ("tool_grounded" if has_tool_signal else "auto_extract")

    if args.outdated_ids:
        lower_sol = f"{title}\n{solution}".lower()
        has_marker = any(m in lower_sol for m in _STRONG_SUPERSEDE_MARKERS) or bool(
            _KEY_VAL_RE.search(solution)
        )
        if not has_marker:
            errors.append(
                "--outdated-ids provided, but title/solution lacks strong SUPERSEDE markers "
                "(替代 / 已过时 / 废弃 / 不再使用 / superseded / replaced by / key=new_val) "
                "required by MutationResolver."
            )

    meta = {
        "mode": "experience",
        "inferred_epistemic_tier": inferred_tier,
        "extracted_anchors": anchors,
        "ignored_bare_files": bare_files,
    }
    return errors, warnings, meta


def _read_text_or_file(inline: str | None, file_path: str | None, label: str, errors: list[str]) -> str:
    if file_path:
        p = Path(file_path)
        if not p.is_file():
            errors.append(f"{label} file does not exist: {file_path}")
            return ""
        return p.read_text(encoding="utf-8").strip()
    return (inline or "").strip()


def lint_archive(args: argparse.Namespace) -> tuple[list[str], list[str], dict[str, object]]:
    errors: list[str] = []
    warnings: list[str] = []

    _check_project_name(args.project, errors)
    title = (args.title or "").strip()
    val_sum = (args.value_summary or "").strip()
    overview = _read_text_or_file(args.overview, args.overview_file, "overview", errors)
    solution_doc = _read_text_or_file(args.solution_doc, args.solution_file, "solution_doc", errors)

    if not title or len(title) > 100:
        errors.append("Archive --title must be non-empty and <= 100 chars.")
    if not val_sum or len(val_sum) > 200:
        errors.append("Archive --value-summary must be non-empty and <= 200 chars.")
    if len(overview) < 80:
        errors.append("Archive L1 overview is missing or < 80 chars (required for progressive disclosure).")
    if len(solution_doc) < 120:
        errors.append("Archive L2 solution_doc is missing or < 120 chars.")

    anchors, bare_files = extract_anchors(f"{overview}\n{solution_doc}")
    if not anchors.get("file_paths") and not anchors.get("symbols"):
        warnings.append(
            "Zero code anchors extracted across overview + solution_doc. Include repo-relative "
            "paths with '/' and backticked symbols so Archive contextual anchor hoisting activates."
        )
    if bare_files:
        warnings.append(
            f"Bare filenames without '/' will not be hoisted as file anchors: {', '.join(bare_files)}."
        )

    if len(overview) > EMBEDDING_CONTENT_BUDGET:
        warnings.append(
            f"Overview length ({len(overview)} chars) exceeds EMBEDDING_CONTENT_BUDGET "
            f"({EMBEDDING_CONTENT_BUDGET}); keep L1 overview concise (~600-1800 chars) so "
            "key conclusions and solution_doc head both fit in the vector budget."
        )

    has_sections = sum(
        1 for kw in ("决策", "结论", "指标", "边界", "适用", "背景", "Decision", "Boundary")
        if kw in overview
    )
    if has_sections < 2 and not args.linked_experience_ids:
        warnings.append(
            "Overview has few structured section cues and no --linked-experience-ids; "
            "completeness judge may keep status='draft' (invisible to non-creator recall)."
        )

    meta = {
        "mode": "archive",
        "overview_chars": len(overview),
        "solution_doc_chars": len(solution_doc),
        "embedding_budget": EMBEDDING_CONTENT_BUDGET,
        "hoisted_anchors": anchors,
        "ignored_bare_files": bare_files,
    }
    return errors, warnings, meta


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="tm_rag_lint.py",
        description="0ms RAG contract & code-anchor preflight checker for TeamMemory skills.",
    )
    sub = parser.add_subparsers(dest="subcmd", required=True)

    p_exp = sub.add_parser("experience", help="Validate atomic Experience before memory_save / tm-cli save")
    p_exp.add_argument("--title", required=True)
    p_exp.add_argument("--problem", required=True)
    p_exp.add_argument("--solution", required=True)
    p_exp.add_argument("--project", required=True)
    p_exp.add_argument("--tags", default="")
    p_exp.add_argument("--epistemic-tier", choices=("verified", "tool_grounded", "auto_extract"))
    p_exp.add_argument("--evidence", default="")
    p_exp.add_argument("--helpful-ids", default="")
    p_exp.add_argument("--outdated-ids", default="")
    p_exp.add_argument("--json", action="store_true", help="Output structured JSON report")

    p_arch = sub.add_parser("archive", help="Validate L0/L1/L2 Archive before tm-cli archive")
    p_arch.add_argument("--title", required=True)
    p_arch.add_argument("--value-summary", required=True)
    p_arch.add_argument("--overview", default="")
    p_arch.add_argument("--overview-file", default="")
    p_arch.add_argument("--solution-doc", default="")
    p_arch.add_argument("--solution-file", default="")
    p_arch.add_argument("--project", required=True)
    p_arch.add_argument("--tags", default="")
    p_arch.add_argument("--linked-experience-ids", default="")
    p_arch.add_argument("--scope-ref", default="")
    p_arch.add_argument("--json", action="store_true", help="Output structured JSON report")
    return parser


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()
    if args.subcmd == "experience":
        errors, warnings, meta = lint_experience(args)
    else:
        errors, warnings, meta = lint_archive(args)

    report = {"ok": len(errors) == 0, "errors": errors, "warnings": warnings, **meta}
    if args.json:
        print(json.dumps(report, ensure_ascii=False, indent=2))
    else:
        status = "PASS" if report["ok"] else "FAIL"
        print(f"[tm-rag-lint:{meta['mode']}] {status}")
        if meta.get("extracted_anchors") or meta.get("hoisted_anchors"):
            anc = meta.get("extracted_anchors") or meta.get("hoisted_anchors")
            print(f"  anchors: {json.dumps(anc, ensure_ascii=False)}")
        if "inferred_epistemic_tier" in meta:
            print(f"  epistemic_tier: {meta['inferred_epistemic_tier']}")
        for w in warnings:
            print(f"  WARN: {w}")
        for e in errors:
            print(f"  ERROR: {e}", file=sys.stderr)
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
