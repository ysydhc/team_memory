#!/usr/bin/env bash
# Load repo-root .env then start TeamMemory MCP (stdio). Keeps secrets out of mcp.json.
# Usage: from repo root, or set MCP cwd to repo root and command to this script.
set -euo pipefail

_CALLER_CWD="$PWD"
REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$REPO_ROOT" || exit 1
export TM_CALLER_CWD="$_CALLER_CWD"

ENV_FILE="$REPO_ROOT/.env"
if [ ! -f "$ENV_FILE" ]; then
  echo "run_mcp_with_dotenv: missing $ENV_FILE" >&2
  echo "  Copy example/env.team-memory.example to .env and set at least TEAM_MEMORY_API_KEY and TEAM_MEMORY_PROJECT." >&2
  exit 1
fi

_CALLER_TM_PROJECT="${TEAM_MEMORY_PROJECT:-}"
_CALLER_TM_API_KEY="${TEAM_MEMORY_API_KEY:-}"
_CALLER_TM_REMOTE_MODE="${TM_REMOTE_MODE:-}"
_CALLER_TM_SERVER_URL="${TM_SERVER_URL:-}"

set -a
# shellcheck disable=SC1090
. "$ENV_FILE"
set +a

if [ -n "$_CALLER_TM_PROJECT" ]; then
  export TEAM_MEMORY_PROJECT="$_CALLER_TM_PROJECT"
fi
if [ -n "$_CALLER_TM_API_KEY" ]; then
  export TEAM_MEMORY_API_KEY="$_CALLER_TM_API_KEY"
fi
if [ -n "$_CALLER_TM_REMOTE_MODE" ]; then
  export TM_REMOTE_MODE="$_CALLER_TM_REMOTE_MODE"
fi
if [ -n "$_CALLER_TM_SERVER_URL" ]; then
  export TM_SERVER_URL="$_CALLER_TM_SERVER_URL"
fi

# Prefer ultra-lightweight Rust stdio-to-HTTP proxy (~2.6MB RSS) when remote mode is active
if [ "${TM_USE_PYTHON_MCP:-0}" != "1" ]; then
  _IS_REMOTE=0
  if [ "${TM_REMOTE_MODE:-}" = "1" ] || [ -n "${TEAM_MEMORY_REMOTE_URL:-}" ]; then
    _IS_REMOTE=1
  elif [ -n "${TM_SERVER_URL:-}" ]; then
    case "${TM_SERVER_URL}" in
      http://localhost*|http://127.0.0.1*|http://0.0.0.0*|http://\[::1\]*) ;;
      *) _IS_REMOTE=1 ;;
    esac
  fi
  if [ "$_IS_REMOTE" = "1" ]; then
    for _CAND in "${TM_MCP_STDIO_BIN:-}" "$HOME/.local/bin/tm-mcp-stdio" "$REPO_ROOT/adapters/tm-mcp-stdio/target/release/tm-mcp-stdio"; do
      if [ -n "$_CAND" ] && [ -x "$_CAND" ]; then
        exec "$_CAND"
      fi
    done
  fi
fi

export PYTHONPATH="${REPO_ROOT}/src${PYTHONPATH:+:$PYTHONPATH}"

PYTHON="${PYTHON:-$REPO_ROOT/.venv/bin/python}"
if [ ! -f "$PYTHON" ]; then
  if command -v python3 >/dev/null 2>&1; then
    PYTHON="$(command -v python3)"
    echo "run_mcp_with_dotenv: warning: using PATH python3 (not .venv): $PYTHON" >&2
  else
    echo "run_mcp_with_dotenv: no interpreter at $REPO_ROOT/.venv/bin/python and no python3 on PATH" >&2
    exit 1
  fi
fi

exec "$PYTHON" -m team_memory.server
