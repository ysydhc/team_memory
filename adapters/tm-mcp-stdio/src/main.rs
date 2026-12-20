mod config;
mod http;
mod schemas;

use config::{Config, ProxyMode};
use http::{url_encode_component, HttpClient};
use schemas::{guard_output, tools_list_result, INSTRUCTIONS};
use serde_json::{json, Map, Value};
use std::env;
use std::io::{self, BufRead, BufReader, Write};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;
use std::thread;
use std::time::{Duration, Instant};

#[cfg(unix)]
extern "C" {
    fn getppid() -> i32;
}

#[cfg(unix)]
fn current_ppid() -> i32 {
    unsafe { getppid() }
}

#[cfg(not(unix))]
fn current_ppid() -> i32 {
    0
}

#[derive(Clone, Copy)]
enum WireFraming {
    Newline,
    ContentLength,
}

fn main() {
    let cli_args: Vec<String> = env::args().skip(1).collect();
    if cli_args.iter().any(|a| a == "--version" || a == "-V") {
        println!("tm-mcp-stdio 0.1.0");
        return;
    }
    let cfg = Config::load(&cli_args);
    let start_instant = Instant::now();
    let last_activity = Arc::new(AtomicU64::new(0));

    spawn_lifecycle_guard(
        cfg.idle_timeout_sec,
        cfg.watchdog_interval_sec,
        start_instant,
        Arc::clone(&last_activity),
    );

    let mut client = HttpClient::new(&cfg.server_url, cfg.api_key.clone(), 60);
    let tools_cached = tools_list_result();

    let stdin = io::stdin();
    let mut reader = BufReader::with_capacity(64 * 1024, stdin.lock());
    let stdout = io::stdout();
    let mut writer = io::BufWriter::with_capacity(64 * 1024, stdout.lock());

    while let Some((raw_msg, framing)) = read_jsonrpc_message(&mut reader) {
        last_activity.store(start_instant.elapsed().as_secs(), Ordering::Relaxed);

        if cfg.mode == ProxyMode::StreamableHttp {
            handle_streamable_http(&cfg, &mut client, &raw_msg, framing, &mut writer);
            continue;
        }

        let parsed: Value = match serde_json::from_slice(&raw_msg) {
            Ok(v) => v,
            Err(e) => {
                let err = json!({
                    "jsonrpc": "2.0",
                    "id": null,
                    "error": { "code": -32700, "message": format!("Parse error: {}", e) }
                });
                let _ = write_jsonrpc_message(&mut writer, &err, framing);
                continue;
            }
        };

        // Notifications have no "id" -> no response per JSON-RPC 2.0
        let Some(req_id) = parsed.get("id").cloned() else {
            continue;
        };

        let method = parsed.get("method").and_then(|v| v.as_str()).unwrap_or("");
        let params = parsed.get("params");

        let response = match method {
            "initialize" => {
                let proto = params
                    .and_then(|p| p.get("protocolVersion"))
                    .and_then(|v| v.as_str())
                    .unwrap_or("2024-11-05");
                json!({
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "result": {
                        "protocolVersion": proto,
                        "capabilities": { "tools": { "listChanged": false } },
                        "serverInfo": { "name": "team_memory", "version": "0.4.7-rust" },
                        "instructions": INSTRUCTIONS
                    }
                })
            }
            "ping" => json!({ "jsonrpc": "2.0", "id": req_id, "result": {} }),
            "tools/list" => json!({ "jsonrpc": "2.0", "id": req_id, "result": tools_cached }),
            "resources/list" => json!({ "jsonrpc": "2.0", "id": req_id, "result": { "resources": [] } }),
            "resources/templates/list" => {
                json!({ "jsonrpc": "2.0", "id": req_id, "result": { "resourceTemplates": [] } })
            }
            "prompts/list" => json!({ "jsonrpc": "2.0", "id": req_id, "result": { "prompts": [] } }),
            "tools/call" => dispatch_tm_tool(&cfg, &mut client, req_id, params),
            _ => json!({
                "jsonrpc": "2.0",
                "id": req_id,
                "error": { "code": -32601, "message": format!("Method not found: {}", method) }
            }),
        };

        if write_jsonrpc_message(&mut writer, &response, framing).is_err() {
            break;
        }
    }
}

fn dispatch_tm_tool(
    cfg: &Config,
    client: &mut HttpClient,
    req_id: Value,
    params: Option<&Value>,
) -> Value {
    if cfg.api_key.is_empty() {
        return tool_call_error(
            req_id,
            "No authenticated user. Set TEAM_MEMORY_API_KEY env var or server.api_key in ~/.config/tm/config.toml.",
        );
    }

    let tool_name = params
        .and_then(|p| p.get("name"))
        .and_then(|v| v.as_str())
        .unwrap_or("");
    let mut args: Map<String, Value> = params
        .and_then(|p| p.get("arguments"))
        .and_then(|v| v.as_object())
        .cloned()
        .unwrap_or_default();

    // Strip null entries so FastAPI defaults apply cleanly (matching RemoteTMClient `if x is not None`)
    args.retain(|_, v| !v.is_null());

    // Inject resolved project on project-aware tools
    let uses_project = matches!(
        tool_name,
        "memory_save"
            | "memory_recall"
            | "memory_context"
            | "memory_get_archive"
            | "memory_archive_upsert"
            | "memory_draft_save"
            | "memory_submit_response"
    );
    if uses_project {
        let explicit = args.get("project").and_then(|v| v.as_str());
        if let Some(proj) = cfg.resolve_project(explicit) {
            args.insert("project".to_string(), Value::String(proj));
        }
    }

    let http_res = match tool_name {
        "memory_get_archive" => {
            let Some(aid) = args.get("archive_id").and_then(|v| v.as_str()).filter(|s| !s.is_empty()) else {
                return tool_call_error(req_id, "Missing required parameter: archive_id");
            };
            let mut path = format!("/api/v1/mcp/archive/{}", url_encode_component(aid));
            if let Some(p) = args.get("project").and_then(|v| v.as_str()) {
                path.push_str(&format!("?project={}", url_encode_component(p)));
            }
            client.request("GET", &path, None, false)
        }
        "memory_save" => post_json(client, "/api/v1/mcp/save", &args),
        "memory_recall" => post_json(client, "/api/v1/mcp/recall", &args),
        "memory_context" => post_json(client, "/api/v1/mcp/context", &args),
        "memory_archive_upsert" => post_json(client, "/api/v1/mcp/archive-upsert", &args),
        "memory_feedback" => post_json(client, "/api/v1/mcp/feedback", &args),
        "memory_draft_save" => post_json(client, "/api/v1/mcp/draft-save", &args),
        "memory_draft_publish" => post_json(client, "/api/v1/mcp/draft-publish", &args),
        "memory_submit_response" => post_json(client, "/api/v1/mcp/submit-response", &args),
        _ => return tool_call_error(req_id, &format!("Unknown tool: {}", tool_name)),
    };

    match http_res {
        Ok(resp) => {
            if resp.status >= 400 {
                // Mirror RemoteTMClient._unwrap_or_raise: pass through structured {"error": true} dicts
                if let Ok(val) = serde_json::from_slice::<Value>(&resp.body) {
                    if val.get("error").and_then(|b| b.as_bool()) == Some(true) {
                        let guarded = guard_output(&resp.body, cfg.max_output_tokens, cfg.truncate_solution_at);
                        return tool_call_ok(req_id, guarded);
                    }
                }
                let body_txt = String::from_utf8_lossy(&resp.body);
                return tool_call_error(
                    req_id,
                    &format!("Remote TeamMemory HTTP {}: {}", resp.status, body_txt.trim()),
                );
            }
            let mut body_bytes = resp.body;
            if tool_name == "memory_submit_response" {
                if let Ok(mut v) = serde_json::from_slice::<Value>(&body_bytes) {
                    if v.get("status").and_then(|s| s.as_str()) == Some("buffered")
                        && v.get("buffer_id").is_some()
                    {
                        if let Some(obj) = v.as_object_mut() {
                            obj.insert(
                                "message".to_string(),
                                Value::String("Response submitted for faithfulness evaluation.".to_string()),
                            );
                            if let Ok(updated) = serde_json::to_vec(&v) {
                                body_bytes = updated;
                            }
                        }
                    }
                }
            }
            let guarded = guard_output(&body_bytes, cfg.max_output_tokens, cfg.truncate_solution_at);
            tool_call_ok(req_id, guarded)
        }
        Err(err) => tool_call_error(req_id, &err),
    }
}

fn post_json(
    client: &mut HttpClient,
    path: &str,
    args: &Map<String, Value>,
) -> Result<http::HttpResponse, String> {
    let payload = serde_json::to_vec(args).map_err(|e| e.to_string())?;
    client.request("POST", path, Some(&payload), false)
}

fn tool_call_ok(req_id: Value, text: String) -> Value {
    json!({
        "jsonrpc": "2.0",
        "id": req_id,
        "result": {
            "content": [{ "type": "text", "text": text }],
            "isError": false
        }
    })
}

fn tool_call_error(req_id: Value, msg: &str) -> Value {
    json!({
        "jsonrpc": "2.0",
        "id": req_id,
        "result": {
            "content": [{ "type": "text", "text": msg }],
            "isError": true
        }
    })
}

fn handle_streamable_http<W: Write>(
    cfg: &Config,
    client: &mut HttpClient,
    raw_msg: &[u8],
    framing: WireFraming,
    writer: &mut W,
) {
    let endpoint = if cfg.server_url.ends_with("/mcp") { "" } else { "/mcp" };
    match client.request("POST", endpoint, Some(raw_msg), true) {
        Ok(resp) => {
            if resp.status == 202 || resp.body.is_empty() {
                return;
            }
            if resp.content_type.contains("text/event-stream") {
                let text = String::from_utf8_lossy(&resp.body);
                for line in text.lines() {
                    if let Some(data) = line.strip_prefix("data:") {
                        let d = data.trim();
                        if !d.is_empty() {
                            if let Ok(v) = serde_json::from_str::<Value>(d) {
                                let _ = write_jsonrpc_message(writer, &v, framing);
                            }
                        }
                    }
                }
            } else if let Ok(v) = serde_json::from_slice::<Value>(&resp.body) {
                let _ = write_jsonrpc_message(writer, &v, framing);
            }
        }
        Err(e) => {
            if let Ok(parsed) = serde_json::from_slice::<Value>(raw_msg) {
                if let Some(id) = parsed.get("id") {
                    let err = json!({
                        "jsonrpc": "2.0",
                        "id": id,
                        "error": { "code": -32603, "message": e }
                    });
                    let _ = write_jsonrpc_message(writer, &err, framing);
                }
            }
        }
    }
}

fn read_jsonrpc_message<R: BufRead>(reader: &mut R) -> Option<(Vec<u8>, WireFraming)> {
    loop {
        let mut line = String::new();
        let n = reader.read_line(&mut line).ok()?;
        if n == 0 {
            return None;
        }
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        if trimmed.len() >= 15 && trimmed[..15].eq_ignore_ascii_case("content-length:") {
            let mut content_len = trimmed[15..].trim().parse::<usize>().ok()?;
            loop {
                let mut hdr = String::new();
                let hn = reader.read_line(&mut hdr).ok()?;
                if hn == 0 || hdr == "\r\n" || hdr == "\n" {
                    break;
                }
                if hdr.len() >= 15 && hdr[..15].eq_ignore_ascii_case("content-length:") {
                    if let Ok(cl) = hdr[15..].trim().parse::<usize>() {
                        content_len = cl;
                    }
                }
            }
            let mut buf = vec![0u8; content_len];
            reader.read_exact(&mut buf).ok()?;
            return Some((buf, WireFraming::ContentLength));
        }
        return Some((trimmed.as_bytes().to_vec(), WireFraming::Newline));
    }
}

fn write_jsonrpc_message<W: Write>(
    writer: &mut W,
    msg: &Value,
    framing: WireFraming,
) -> io::Result<()> {
    let bytes = serde_json::to_vec(msg)?;
    match framing {
        WireFraming::Newline => {
            writer.write_all(&bytes)?;
            writer.write_all(b"\n")?;
        }
        WireFraming::ContentLength => {
            write!(writer, "Content-Length: {}\r\n\r\n", bytes.len())?;
            writer.write_all(&bytes)?;
        }
    }
    writer.flush()
}

fn spawn_lifecycle_guard(
    idle_timeout_sec: u64,
    interval_sec: u64,
    start: Instant,
    last_activity: Arc<AtomicU64>,
) {
    let initial_ppid = current_ppid();
    thread::Builder::new()
        .name("tm-mcp-guard".to_string())
        .spawn(move || loop {
            thread::sleep(Duration::from_secs(interval_sec));
            let cur_ppid = current_ppid();
            if initial_ppid > 0 && (cur_ppid == 1 || cur_ppid != initial_ppid) {
                std::process::exit(0);
            }
            if idle_timeout_sec > 0 {
                let now_s = start.elapsed().as_secs();
                let last_s = last_activity.load(Ordering::Relaxed);
                if now_s.saturating_sub(last_s) >= idle_timeout_sec {
                    std::process::exit(0);
                }
            }
        })
        .ok();
}
