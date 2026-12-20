# tm-mcp-stdio

Ultra-lightweight (~445 KB) single-binary Rust MCP `stdio-to-HTTP` thin proxy for TeamMemory.

Replaces the ~108 MB Python `FastMCP` stdio wrapper when running in remote/daemon mode (`TM_REMOTE_MODE=1` or non-localhost `TM_SERVER_URL`), reducing per-session resident memory to **~2.6 MB (-97.6%)** and cold-start MCP handshake (`initialize` + `tools/list`) from **~1.2s to ~7ms (166x)**.

## Modes

1. **`tm-rest` (default)**: Answers `initialize` and `tools/list` in memory (`<1ms`), forwards all 9 `memory_*` tool calls over HTTP/1.1 Keep-Alive (`TCP_NODELAY`) to `/api/v1/mcp/*`, preserves structured 4xx/5xx error payloads, infers project names/aliases, and enforces output token budgets.
2. **`streamable-http` (`--mode streamable-http` or `MCP_PROXY_MODE=http`)**: Generic standard MCP Streamable HTTP bridge (`/mcp`) with `Mcp-Session-Id` header tracking and SSE (`text/event-stream`) support.

## Build & Install

```bash
make mcp-proxy-install
# Installs binary to ~/.local/bin/tm-mcp-stdio
```

When installed, `scripts/run_mcp_with_dotenv.sh` automatically dispatches to `tm-mcp-stdio` whenever remote mode is active (`TM_REMOTE_MODE=1`), or falls back to `python -m team_memory.server` (override via `TM_USE_PYTHON_MCP=1`).
