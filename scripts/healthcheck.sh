#!/bin/bash
# team_memory 一键健康检查
# Usage: ./scripts/healthcheck.sh [web_port]
#
# Checks all team_memory components and reports their status.
# Embedding provider/base_url/model are read from load_settings (same as app).
# Exit code 0 = all critical services OK, non-zero = at least one FAIL.

PORT="${1:-9111}"
WEB_URL="http://localhost:${PORT}"
FAILURES=0

# Resolve project root (directory containing config.*.yaml)
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"

if [ -f "${ROOT_DIR}/.env" ]; then
    set -a
    # shellcheck disable=SC1090
    . "${ROOT_DIR}/.env"
    set +a
fi

# Determine Python interpreter (prefer PYTHON from .env, then repo .venv, then conda env, fallback to python3)
# 确定解释器路径（优先 .env PYTHON / 仓库 .venv，回退 conda / python3）
_TM_PYTHON="${PYTHON:-}"
if [ -z "${_TM_PYTHON}" ] || [ ! -x "${_TM_PYTHON}" ]; then
    if [ -x "${ROOT_DIR}/.venv/bin/python" ]; then
        _TM_PYTHON="${ROOT_DIR}/.venv/bin/python"
    elif [ -n "${CONDA_PREFIX:-}" ] && [ -x "${CONDA_PREFIX}/bin/python" ]; then
        _TM_PYTHON="${CONDA_PREFIX}/bin/python"
    elif [ -x "${HOME}/miniconda3/envs/team_memory/bin/python" ]; then
        _TM_PYTHON="${HOME}/miniconda3/envs/team_memory/bin/python"
    else
        _TM_PYTHON="python3"
    fi
fi

# Load embedding provider/base_url/model and DB port from config
# 从配置加载 embedding provider / base_url / 模型及数据库端口
EMB_PROVIDER=""
EMB_BASE_URL=""
EMB_MODEL=""
EMB_API_KEY=""
PG_PORT="5432"
if [ -f "${ROOT_DIR}/config.development.yaml" ] || [ -f "${ROOT_DIR}/config.production.yaml" ]; then
    EMB_VALUES=$(cd "${ROOT_DIR}" && PYTHONPATH=src "${_TM_PYTHON}" -c "
from urllib.parse import urlparse
from team_memory.config import load_settings
s = load_settings()
e = s.embedding
db_port = urlparse(s.database.url.replace('+asyncpg', '')).port or 5432
print(f'{e.provider}|{e.openai.base_url}|{e.openai.model}|{e.openai.dimension}|{e.openai.resolved_api_key}|{db_port}')
" 2>/dev/null)
    if [ -n "$EMB_VALUES" ]; then
        EMB_PROVIDER=$(echo "$EMB_VALUES" | cut -d'|' -f1)
        EMB_BASE_URL=$(echo "$EMB_VALUES" | cut -d'|' -f2)
        EMB_MODEL=$(echo "$EMB_VALUES" | cut -d'|' -f3)
        EMB_DIM=$(echo "$EMB_VALUES" | cut -d'|' -f4)
        EMB_API_KEY=$(echo "$EMB_VALUES" | cut -d'|' -f5)
        PG_PORT=$(echo "$EMB_VALUES" | cut -d'|' -f6)
    fi
fi
# Fall back to old YAML parsing if Python method failed
if [ -z "$EMB_PROVIDER" ] && [ -f "${ROOT_DIR}/config.development.yaml" ] || [ -f "${ROOT_DIR}/config.production.yaml" ]; then
  CONFIG_OUT=$(cd "${ROOT_DIR}" && PYTHONPATH=src "${_TM_PYTHON}" -c "
try:
    from team_memory.config import load_settings
    s = load_settings()
    provider = getattr(s.embedding, 'provider', None) or 'ollama'
    print(provider)
    if provider == 'ollama' and getattr(s.embedding, 'ollama', None):
        print((s.embedding.ollama.base_url or 'http://localhost:11434').rstrip('/'))
        print(s.embedding.ollama.model or 'nomic-embed-text:latest')
        print('')
    elif provider == 'openai' and getattr(s.embedding, 'openai', None):
        print((s.embedding.openai.base_url or 'https://api.openai.com/v1').rstrip('/'))
        print(s.embedding.openai.model or 'text-embedding-3-small')
        print(s.embedding.openai.resolved_api_key or '')
    elif provider == 'generic' and getattr(s.embedding, 'generic', None):
        print((s.embedding.generic.base_url or '').rstrip('/'))
        print(s.embedding.generic.model or '')
        print(s.embedding.generic.api_key or '')
    else:
        print('http://localhost:11434')
        print('nomic-embed-text:latest')
        print('')
    if getattr(s, 'llm', None) and getattr(s.llm, 'model', None):
        print(s.llm.model)
except Exception:
    pass
" 2>/dev/null)
  if [ -n "$CONFIG_OUT" ]; then
    EMB_PROVIDER=$(echo "$CONFIG_OUT" | sed -n '1p')
    EMB_BASE_URL=$(echo "$CONFIG_OUT" | sed -n '2p')
    EMB_MODEL=$(echo "$CONFIG_OUT" | sed -n '3p')
    EMB_API_KEY=$(echo "$CONFIG_OUT" | sed -n '4p')
    OLLAMA_LLM_MODEL_CONFIG=$(echo "$CONFIG_OUT" | sed -n '5p')
    [ -z "$EMB_PROVIDER" ] && EMB_PROVIDER="ollama"
    [ -z "$EMB_BASE_URL" ] && EMB_BASE_URL="http://localhost:11434"
    [ -z "$EMB_MODEL" ] && EMB_MODEL="nomic-embed-text:latest"
  fi
fi

echo "===== team_memory Health Check ====="
echo ""

# 1. PostgreSQL
printf "  %-22s" "PostgreSQL (:${PG_PORT:-5432}):"
PG_ISREADY_BIN="$(command -v pg_isready 2>/dev/null || echo /opt/homebrew/opt/postgresql@16/bin/pg_isready)"
if [ -x "$PG_ISREADY_BIN" ]; then
    if "$PG_ISREADY_BIN" -h localhost -p "${PG_PORT:-5432}" -U developer -q 2>/dev/null; then
        if [ "${PG_PORT:-5432}" = "5432" ]; then
            echo "OK (native Homebrew PostgreSQL)"
        else
            echo "OK (docker PostgreSQL)"
        fi
    else
        echo "FAIL  (run: make mode-native  OR  make mode-docker)"
        FAILURES=$((FAILURES + 1))
    fi
else
    # pg_isready not installed, try psql or docker
    if docker compose exec -T postgres pg_isready -U developer -q 2>/dev/null; then
        echo "OK (via docker)"
    else
        echo "FAIL  (run: make mode-native  OR  make mode-docker)"
        FAILURES=$((FAILURES + 1))
    fi
fi

# 2. Embedding provider/model health
printf "  %-22s" "Embedding:"
if [ "${EMB_PROVIDER}" = "ollama" ]; then
    if curl -sf --max-time 3 "${EMB_BASE_URL}/api/tags" >/dev/null 2>&1; then
        EMB_MODEL_BASE="${EMB_MODEL%%:*}"
        if curl -sf --max-time 3 "${EMB_BASE_URL}/api/tags" | grep -q "\"name\":\"${EMB_MODEL_BASE}"; then
            echo "OK (provider: ollama, model: ${EMB_MODEL})"
        else
            echo "WARN  (provider: ollama up, but model '${EMB_MODEL}' not pulled)"
            echo "                        Fix: ollama pull ${EMB_MODEL}"
        fi
    else
        echo "FAIL  (provider: ollama unreachable at ${EMB_BASE_URL})"
        FAILURES=$((FAILURES + 1))
    fi
else
    EMBED_URL="${EMB_BASE_URL%/}/embeddings"
    EMBED_PAYLOAD=$("${_TM_PYTHON}" -c 'import json,sys; print(json.dumps({"model": sys.argv[1], "input": "ping", "encoding_format": "float"}))' "${EMB_MODEL}" 2>/dev/null || printf '{"model":"%s","input":"ping","encoding_format":"float"}' "${EMB_MODEL}")
    EMBED_BODY_FILE="$(mktemp /tmp/tm-health-emb.XXXXXX 2>/dev/null || echo /tmp/tm-health-emb.$$)"
    if [ -n "${EMB_API_KEY}" ]; then
        EMBED_HTTP_CODE=$(curl -sS --max-time 6 -o "${EMBED_BODY_FILE}" -w '%{http_code}' \
            -X POST "${EMBED_URL}" \
            -H "Content-Type: application/json" \
            -H "Authorization: Bearer ${EMB_API_KEY}" \
            -d "${EMBED_PAYLOAD}" 2>/dev/null || echo "000")
    else
        EMBED_HTTP_CODE=$(curl -sS --max-time 6 -o "${EMBED_BODY_FILE}" -w '%{http_code}' \
            -X POST "${EMBED_URL}" \
            -H "Content-Type: application/json" \
            -d "${EMBED_PAYLOAD}" 2>/dev/null || echo "000")
    fi

    if [ "${EMBED_HTTP_CODE}" = "200" ]; then
        EMBED_VALID=$("${_TM_PYTHON}" -c '
import json, sys
try:
    with open(sys.argv[1], encoding="utf-8", errors="replace") as f:
        d = json.load(f)
    data = d.get("data")
    vec = data[0].get("embedding") if isinstance(data, list) and data and isinstance(data[0], dict) else None
    if isinstance(vec, list) and len(vec) > 0:
        print("OK:" + str(len(vec)))
    else:
        print("INVALID")
except Exception:
    print("INVALID")
' "${EMBED_BODY_FILE}" 2>/dev/null || echo "INVALID")
        case "${EMBED_VALID}" in
            OK:*)
                EMBED_DIMS="${EMBED_VALID#OK:}"
                echo "OK (provider: ${EMB_PROVIDER}, model: ${EMB_MODEL}, dim: ${EMBED_DIMS}, probe: POST /embeddings)"
                ;;
            *)
                echo "FAIL  (provider: ${EMB_PROVIDER}, HTTP 200 but invalid embedding payload from ${EMBED_URL})"
                FAILURES=$((FAILURES + 1))
                ;;
        esac
    elif [ "${EMBED_HTTP_CODE}" = "401" ] || [ "${EMBED_HTTP_CODE}" = "403" ]; then
        echo "FAIL  (provider: ${EMB_PROVIDER}, HTTP ${EMBED_HTTP_CODE} Unauthorized at ${EMBED_URL} — check API key in .env)"
        FAILURES=$((FAILURES + 1))
    else
        EMBED_ERR=$(head -c 120 "${EMBED_BODY_FILE}" 2>/dev/null | tr '\n' ' ')
        echo "FAIL  (provider: ${EMB_PROVIDER}, HTTP ${EMBED_HTTP_CODE} at ${EMBED_URL}${EMBED_ERR:+: ${EMBED_ERR}})"
        FAILURES=$((FAILURES + 1))
    fi
    rm -f "${EMBED_BODY_FILE}"
fi

# 3. Redis (optional)
printf "  %-22s" "Redis (optional):"
if command -v redis-cli >/dev/null 2>&1; then
    if redis-cli ping >/dev/null 2>&1; then
        echo "OK"
    else
        echo "SKIP  (not running; cache falls back to memory)"
    fi
else
    if docker compose exec -T redis redis-cli ping >/dev/null 2>&1; then
        echo "OK (via docker)"
    else
        echo "SKIP  (not running; cache falls back to memory)"
    fi
fi

# Worker Health (via Daemon /status)
printf "  %-22s" "Worker (daemon):"
WORKER_CHECK=$(curl -sf --max-time 3 "http://localhost:${DAEMON_PORT:-3901}/status" 2>/dev/null)
if [ $? -eq 0 ]; then
    WOK=$(echo "$WORKER_CHECK" | "${_TM_PYTHON}" -c \
        "import sys,json; d=json.load(sys.stdin); rw=d.get('refinement_worker',{}); print('OK' if rw.get('healthy') else 'UNHEALTHY')" \
        2>/dev/null || echo "OK")
    WFAILS=$(echo "$WORKER_CHECK" | "${_TM_PYTHON}" -c \
        "import sys,json; d=json.load(sys.stdin); rw=d.get('refinement_worker',{}); print(rw.get('fail_count','?'))" \
        2>/dev/null || echo "?")
    echo "${WOK}  (fail_count=${WFAILS})"
else
    echo "FAIL  (daemon not responding on port ${DAEMON_PORT:-3901})"
    FAILURES=$((FAILURES + 1))
fi

# Quality & Maintenance (AutoDream + Janitor via Daemon /status)
printf "  %-22s" "AutoDream & Janitor:"
if [ -n "$WORKER_CHECK" ]; then
    MAINT_STATUS=$(echo "$WORKER_CHECK" | "${_TM_PYTHON}" -c "
import sys, json
try:
    d = json.load(sys.stdin)
    m = d.get('maintenance', {})
    ad = m.get('auto_dream_running', False)
    jn = m.get('janitor_running', False)
    last_j = m.get('last_janitor_at', '') or ''
    last_d = m.get('last_dream_at', '') or ''
    ds = m.get('last_dream_stats') or {}
    dream_detail = ''
    if isinstance(ds, dict) and ds:
        dream_detail = (
            f\", dream_out: cand={ds.get('candidates',0)}/clus={ds.get('clusters',0)}/\"
            f\"merge={ds.get('merged',0)}/sup={ds.get('superseded',0)}/\"
            f\"distill={ds.get('distilled',0)}/err={ds.get('errors',0)}\"
        )
    if ad and jn:
        status_tag = 'WARN' if (isinstance(ds, dict) and ds.get('success') is False) else 'OK'
        print(
            f'{status_tag}  (AutoDream: running, last_dream: {last_d[:19] if last_d else \"never\"}{dream_detail}; '
            f'Janitor: running, last_run: {last_j[:19] if last_j else \"none\"})'
        )
    elif not ad and not jn:
        print('WARN  (AutoDream & Janitor stopped)')
    else:
        print(f'WARN  (AutoDream: {ad}, Janitor: {jn}, last_dream: {last_d[:19] if last_d else \"never\"})')
except Exception:
    print('SKIP')
" 2>/dev/null || echo "UNKNOWN")
    echo "$MAINT_STATUS"
else
    echo "SKIP  (daemon down)"
fi

# 5. Web Service
printf "  %-22s" "Web (port ${PORT}):"
HEALTH_RESP=$(curl -sf --max-time 8 "${WEB_URL}/health" 2>/dev/null)
if [ $? -eq 0 ]; then
    STATUS=$(echo "$HEALTH_RESP" | "${_TM_PYTHON}" -c "
import sys, json
d = json.loads(sys.stdin.read())
st = d.get('status', 'ok')
eh = (d.get('checks') or {}).get('embedding_health') or {}
eh_st = eh.get('status')
if eh_st in ('degraded', 'down'):
    err = eh.get('error', '')
    print(f'{st} (WARN: web embedding_health={eh_st}' + (f': {err}' if err else '') + ')')
else:
    print(st)
" 2>/dev/null)
    echo "${STATUS:-OK}"
else
    echo "FAIL  (run: python -m team_memory.web.app)"
    FAILURES=$((FAILURES + 1))
fi

# 5. Ollama LLM model (optional, only when embedding provider is ollama)
printf "  %-22s" "LLM model (optional):"
LLM_MODEL="${TEAM_MEMORY_LLM_MODEL:-${OLLAMA_LLM_MODEL_CONFIG:-}}"
if [ "${EMB_PROVIDER}" = "ollama" ] && [ -n "$LLM_MODEL" ]; then
    LLM_MODEL_BASE="${LLM_MODEL%%:*}"
    if curl -sf --max-time 3 "${EMB_BASE_URL}/api/tags" | grep -q "\"name\":\"${LLM_MODEL_BASE}"; then
        echo "OK (model: ${LLM_MODEL})"
    else
        echo "WARN  (model '${LLM_MODEL}' not found)"
    fi
else
    echo "SKIP  (not using ollama embedding provider)"
fi

# 6. Dashboard /stats (if Web returned health JSON)
if [ -n "$HEALTH_RESP" ]; then
    DASH=$(echo "$HEALTH_RESP" | "${_TM_PYTHON}" -c "
import sys, json
try:
    d = json.load(sys.stdin)
    c = d.get('checks', {}).get('dashboard_stats', {})
    if c.get('status') == 'down':
        print('FAIL')
        print(c.get('error', 'unknown'))
        print(c.get('ops_hint', ''))
    else:
        print('OK')
except Exception:
    print('SKIP')
" 2>/dev/null)
    if [ -n "$DASH" ]; then
        printf "  %-22s" "Dashboard /stats:"
        echo "$DASH" | head -1
        if echo "$DASH" | tail -n +2 | grep -q .; then
            echo "$DASH" | tail -n +2 | sed 's/^/                        /'
            echo ""
            echo "  → 若 Web 仪表盘报「加载仪表盘失败」请按上面 ops_hint 排查（如：执行 alembic upgrade head、检查 config 中 database.url）。"
        fi
    fi
fi

# 7. Backup Freshness (<=48h)
printf "  %-22s" "Backup (<=48h):"
BACKUP_DIR="${TEAM_MEMORY_BACKUP_DIR:-${ROOT_DIR}/backups}"
BACKUP_STATUS=$("${_TM_PYTHON}" - "$BACKUP_DIR" <<'PY' 2>/dev/null || echo "WARN  (unable to inspect backup directory)"
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

backup_dir = Path(sys.argv[1])
latest_file = backup_dir / "LATEST"
now = datetime.now(timezone.utc)

dt = None
dump_path = None

if latest_file.is_file():
    try:
        meta = json.loads(latest_file.read_text(encoding="utf-8"))
        raw_ts = meta.get("created_at_utc")
        if raw_ts:
            s = raw_ts[:-1] + "+00:00" if raw_ts.endswith("Z") else raw_ts
            dt = datetime.fromisoformat(s).astimezone(timezone.utc)
        rel = meta.get("pg_dump")
        if rel:
            cand = backup_dir / rel
            if cand.is_file():
                dump_path = cand
    except Exception:
        pass

if dump_path is None and backup_dir.is_dir():
    candidates = sorted(
        list((backup_dir / "daily").glob("team_memory_*.dump"))
        + list(backup_dir.glob("team_memory_*.dump"))
        + list(backup_dir.glob("team_memory_*.sql.gz")),
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )
    if candidates:
        dump_path = candidates[0]
        dt = datetime.fromtimestamp(dump_path.stat().st_mtime, tz=timezone.utc)

if dump_path is None or dt is None:
    print("WARN  (no backup found; run: make backup)")
    sys.exit(0)

age_h = max(0.0, (now - dt).total_seconds() / 3600.0)
size_mb = dump_path.stat().st_size / (1024 * 1024)
if age_h > 48.0:
    print(f"WARN  (latest backup is {age_h:.1f}h old > 48h: {dump_path.name}; run: make backup)")
else:
    print(f"OK ({age_h:.1f}h ago, {size_mb:.1f}MB, {dump_path.name})")
PY
)
echo "$BACKUP_STATUS"

echo ""
echo "================================="
if [ "$FAILURES" -gt 0 ]; then
    echo "Result: ${FAILURES} critical service(s) FAILED"
    exit 1
else
    echo "Result: All critical services OK"
    exit 0
fi
