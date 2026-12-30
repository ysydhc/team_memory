mod http;
mod mcp_callback;
mod noise;
mod transcript;

use std::fs;
use std::io::{self, Read, Write};
use std::path::Path;

use serde_json::{json, Value};

use crate::http::{post_hook, post_hook_fire_and_forget, HttpError};
use crate::mcp_callback::{extract_result_ids, is_get_tool, is_recall_tool, send_mcp_callback};
use crate::noise::{clean_antigravity_user_input, is_automated_observer_prompt, is_noise_prompt};
use crate::transcript::{
    inspect_antigravity_turn_state, parse_codex_transcript_summary,
    read_last_assistant_from_transcript, resolve_antigravity_transcript_path,
    resolve_codex_transcript_path,
};

const VERSION: &str = "0.1.0";

fn print_json(val: &Value) {
    let mut stdout = io::stdout().lock();
    let _ = serde_json::to_writer(&mut stdout, val);
    let _ = stdout.write_all(b"\n");
    let _ = stdout.flush();
}

fn print_empty() {
    let mut stdout = io::stdout().lock();
    let _ = stdout.write_all(b"{}\n");
    let _ = stdout.flush();
}

fn print_additional_context(text: &str) {
    if text.is_empty() {
        print_empty();
    } else {
        print_json(&json!({ "additionalContext": text }));
    }
}

fn print_agy_system_message(text: &str) {
    if text.is_empty() {
        print_empty();
    } else {
        print_json(&json!({ "injectSteps": [{ "systemMessage": { "systemMessage": text } }] }));
    }
}

fn print_agy_stop() {
    print_json(&json!({ "decision": "allow" }));
}

fn read_stdin_json() -> Option<Value> {
    let mut raw = String::new();
    if io::stdin().read_to_string(&mut raw).is_err() {
        return None;
    }
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return None;
    }
    serde_json::from_str::<Value>(trimmed).ok()
}

fn get_str<'a>(obj: &'a Value, keys: &[&str]) -> &'a str {
    for k in keys {
        if let Some(s) = obj.get(*k).and_then(Value::as_str) {
            if !s.is_empty() {
                return s;
            }
        }
    }
    ""
}

fn extract_workspaces(input: &Value, prepend_single: bool) -> Vec<String> {
    let mut roots = Vec::new();
    for key in ["workspace_roots", "workspacePaths"] {
        match input.get(key) {
            Some(Value::Array(arr)) => {
                for item in arr {
                    if let Some(s) = item.as_str() {
                        let t = s.trim();
                        if !t.is_empty() && !roots.iter().any(|r| r == t) {
                            roots.push(t.to_string());
                        }
                    }
                }
            }
            Some(Value::String(s)) => {
                let t = s.trim();
                if !t.is_empty() && !roots.iter().any(|r| r == t) {
                    roots.push(t.to_string());
                }
            }
            _ => {}
        }
    }

    let single = if prepend_single {
        get_str(input, &["cwd", "workspace", "workingDirectory"]).trim()
    } else {
        get_str(input, &["workspace", "cwd", "workingDirectory"]).trim()
    };
    if !single.is_empty() && !roots.iter().any(|r| r == single) {
        if prepend_single {
            roots.insert(0, single.to_string());
        } else {
            roots.push(single.to_string());
        }
    }
    roots
}

fn truncate_chars(s: &str, max_chars: usize) -> String {
    s.chars().take(max_chars).collect()
}

fn format_session_start_context(result: &Value, agy_header: bool) -> Option<String> {
    if let Some(top_l0) = result.get("l0_manifest").and_then(Value::as_str) {
        let trimmed = top_l0.trim();
        if !trimmed.is_empty() {
            return Some(trimmed.to_string());
        }
    }
    if let Some(add_ctx) = result.get("additional_context") {
        if let Some(s) = add_ctx.as_str() {
            let trimmed = s.trim();
            return if trimmed.is_empty() {
                None
            } else {
                Some(trimmed.to_string())
            };
        }
        if let Some(obj) = add_ctx.as_object() {
            if let Some(l0) = obj.get("l0_manifest").and_then(Value::as_str) {
                let trimmed = l0.trim();
                if !trimmed.is_empty() {
                    return Some(trimmed.to_string());
                }
            }
            let mut parts = Vec::new();
            if let Some(Value::Array(exps)) = obj.get("relevant_experiences") {
                for exp in exps.iter().take(5) {
                    if let Value::Object(eo) = exp {
                        let exp_id = eo
                            .get("id")
                            .and_then(Value::as_str)
                            .unwrap_or("")
                            .chars()
                            .take(8)
                            .collect::<String>();
                        let title = eo
                            .get("title")
                            .and_then(Value::as_str)
                            .unwrap_or("Untitled");
                        if exp_id.is_empty() {
                            parts.push(title.to_string());
                        } else {
                            parts.push(format!("[tm://exp/{}] {}", exp_id, title));
                        }
                    }
                }
            }
            if let Some(Value::Object(profile)) = obj.get("profile") {
                if let Some(st) = profile.get("static") {
                    if st.as_array().map(|a| !a.is_empty()).unwrap_or(false) {
                        parts.push(format!("Static context: {}", st));
                    }
                }
                if !agy_header {
                    if let Some(dy) = profile.get("dynamic") {
                        if dy.as_array().map(|a| !a.is_empty()).unwrap_or(false) {
                            parts.push(format!("Dynamic context: {}", dy));
                        }
                    }
                }
            }
            if !parts.is_empty() {
                let proj = result.get("project").and_then(Value::as_str).unwrap_or("?");
                if agy_header {
                    return Some(format!("[TM L0 Manifest | project={}]\n{}", proj, parts.join("\n")));
                } else {
                    return Some(format!("TM context project={}\n{}", proj, parts.join("\n")));
                }
            }
        }
    }
    None
}

fn format_l1_context(result: &Value) -> Option<String> {
    let l1 = result
        .get("l1_context")
        .or_else(|| result.get("context"))
        .and_then(Value::as_str)
        .unwrap_or("")
        .trim();
    if !l1.is_empty() {
        return Some(l1.to_string());
    }
    if let Some(Value::Array(results)) = result.get("results") {
        if !results.is_empty() {
            let mut parts = Vec::new();
            for r in results.iter().take(3) {
                if let Some(summary) = r.get("l1_summary").and_then(Value::as_str) {
                    if !summary.is_empty() {
                        parts.push(summary.to_string());
                        continue;
                    }
                }
                let exp_id = r
                    .get("id")
                    .and_then(Value::as_str)
                    .unwrap_or("")
                    .chars()
                    .take(8)
                    .collect::<String>();
                let uri = if exp_id.is_empty() {
                    "tm://exp".to_string()
                } else {
                    format!("tm://exp/{}", exp_id)
                };
                let title = r.get("title").and_then(Value::as_str).unwrap_or("Untitled");
                let body = get_str(r, &["summary", "solution", "description", "problem", "content"]);
                let cleaned = body.split_whitespace().collect::<Vec<_>>().join(" ");
                let cleaned = truncate_chars(&cleaned, 180);
                if cleaned.is_empty() {
                    parts.push(format!("- [{}] {}", uri, title));
                } else {
                    parts.push(format!("- [{}] {}: {}", uri, title, cleaned));
                }
            }
            return Some(format!("[TM L1 Context]\n{}", parts.join("\n")));
        }
    }
    None
}

fn fnv1a_hex(s: &str) -> String {
    let mut hash: u64 = 0xcbf29ce484222325;
    for b in s.bytes() {
        hash ^= b as u64;
        hash = hash.wrapping_mul(0x100000001b3);
    }
    format!("{:016x}", hash)
}

fn already_processed_agy_turn(conversation_id: &str, key: &str) -> bool {
    if conversation_id.is_empty() || key.is_empty() {
        return false;
    }
    let safe_id: String = conversation_id
        .chars()
        .filter(|c| c.is_ascii_alphanumeric() || *c == '-' || *c == '_')
        .take(64)
        .collect();
    let state_path = std::env::temp_dir().join(format!("tm-agy-preinv-{}.txt", safe_id));
    let digest = fnv1a_hex(key);
    if let Ok(existing) = fs::read_to_string(&state_path) {
        if existing.trim() == digest {
            return true;
        }
    }
    let _ = fs::write(&state_path, digest);
    false
}

fn handle_claude(event: &str) {
    let Some(input) = read_stdin_json() else {
        if event != "session-start" {
            print_empty();
        }
        return;
    };
    let session_id = get_str(&input, &["session_id", "conversation_id"]);
    let workspace = get_str(&input, &["cwd", "workspace", "workingDirectory"]);
    match event {
        "session-start" => {
            if workspace.is_empty() {
                print_empty();
                return;
            }
            let payload = json!({
                "workspace_roots": [workspace],
                "conversation_id": session_id,
            });
            if let Ok(resp) = post_hook("session_start", &payload) {
                if let Ok(val) = serde_json::from_str::<Value>(&resp.body) {
                    if let Some(ctx) = format_session_start_context(&val, false) {
                        print_additional_context(&ctx);
                        return;
                    }
                }
            }
            print_empty();
        }
        "user-prompt-submit" | "before-prompt" => {
            let prompt = get_str(&input, &["prompt"]);
            if is_automated_observer_prompt(prompt) {
                print_empty();
                return;
            }
            let payload = json!({
                "prompt": prompt,
                "workspace_roots": if workspace.is_empty() { json!([]) } else { json!([workspace]) },
                "conversation_id": session_id,
            });
            if let Ok(resp) = post_hook("before_prompt", &payload) {
                if let Ok(val) = serde_json::from_str::<Value>(&resp.body) {
                    if let Some(ctx) = format_l1_context(&val) {
                        print_additional_context(&ctx);
                        return;
                    }
                }
            }
            print_empty();
        }
        "stop" | "after-response" => {
            if let Some(Value::Array(transcript)) = input.get("transcript") {
                for msg in transcript {
                    if msg.get("role").and_then(Value::as_str) == Some("user") {
                        let content = msg.get("content").and_then(Value::as_str).unwrap_or("");
                        if is_automated_observer_prompt(content) {
                            print_empty();
                            return;
                        }
                        break;
                    }
                }
            }
            let mut response_text = get_str(&input, &["last_assistant_message", "response_text"]).to_string();
            if response_text.is_empty() {
                if let Some(Value::Array(transcript)) = input.get("transcript") {
                    for msg in transcript.iter().rev() {
                        if msg.get("role").and_then(Value::as_str) == Some("assistant") {
                            response_text = msg.get("content").and_then(Value::as_str).unwrap_or("").to_string();
                            break;
                        }
                    }
                }
            }
            if response_text.is_empty() {
                let tp = get_str(&input, &["transcript_path"]);
                if !tp.is_empty() {
                    response_text = read_last_assistant_from_transcript(tp);
                }
            }
            if !response_text.is_empty() {
                let payload = json!({
                    "conversation_id": session_id,
                    "response_text": response_text,
                    "workspace_roots": if workspace.is_empty() { json!([]) } else { json!([workspace]) },
                });
                post_hook_fire_and_forget("after_response", &payload, 10_000);
            }
            print_empty();
        }
        "post-tool-use" | "after-mcp" => {
            let tool_name = get_str(&input, &["tool_name"]);
            let tool_use_id = get_str(&input, &["tool_use_id"]);
            let tool_response = input.get("tool_response").unwrap_or(&Value::Null);
            if is_recall_tool(tool_name, None) {
                let (search_log_id, result_ids) = extract_result_ids(tool_response);
                send_mcp_callback(session_id, tool_use_id, &search_log_id, tool_name, &result_ids);
                print_empty();
                return;
            }
            if matches!(tool_name, "Bash" | "Edit" | "Write" | "MultiEdit") && !session_id.is_empty() {
                let tool_input = input.get("tool_input").filter(|v| v.is_object());
                let command = tool_input.map(|ti| get_str(ti, &["command"])).unwrap_or("");
                let target_file = tool_input.map(|ti| get_str(ti, &["file_path", "path"])).unwrap_or("");
                let resp_str = value_as_string(tool_response);
                let lowered = resp_str.to_ascii_lowercase();
                let succeeded = !(lowered.contains("error:") || lowered.contains("traceback") || lowered.contains("exit code: 1"));
                let exit_code = if tool_name == "Bash" {
                    json!(if succeeded { 0 } else { 1 })
                } else {
                    Value::Null
                };
                let payload = json!({
                    "conversation_id": session_id,
                    "tool_name": tool_name,
                    "command": truncate_chars(command, 500),
                    "target_file": truncate_chars(target_file, 500),
                    "exit_code": exit_code,
                    "succeeded": succeeded,
                    "error_excerpt": if succeeded { String::new() } else { truncate_chars(&resp_str, 500) },
                    "source_platform": "claude",
                });
                post_hook_fire_and_forget("tool_observation", &payload, 10_000);
            }
            print_empty();
        }
        _ => print_empty(),
    }
}

fn handle_cursor(event: &str) {
    let Some(input) = read_stdin_json() else {
        if matches!(event, "post-tool-use" | "after-mcp") {
            print_empty();
        } else {
            print_json(&json!({ "action": "error", "message": "invalid input" }));
        }
        return;
    };
    match event {
        "session-start" => match post_hook("session_start", &input) {
            Ok(resp) => {
                let mut stdout = io::stdout().lock();
                let _ = stdout.write_all(resp.body.as_bytes());
                let _ = stdout.write_all(b"\n");
                let _ = stdout.flush();
            }
            Err(HttpError::Connect(_)) => {
                print_json(&json!({ "action": "ok", "message": "daemon not running" }));
            }
            Err(HttpError::Other(msg)) => {
                print_json(&json!({ "action": "error", "message": msg }));
            }
        },
        "user-prompt-submit" | "before-prompt" => match post_hook("before_prompt", &input) {
            Ok(resp) => {
                if let Ok(val) = serde_json::from_str::<Value>(&resp.body) {
                    let context = val.get("context").and_then(Value::as_str).unwrap_or("");
                    if !context.is_empty() {
                        print_json(&json!({ "action": "ok", "context": context }));
                        return;
                    }
                }
                let mut stdout = io::stdout().lock();
                let _ = stdout.write_all(resp.body.as_bytes());
                let _ = stdout.write_all(b"\n");
                let _ = stdout.flush();
            }
            Err(HttpError::Connect(_)) => {
                print_json(&json!({ "action": "ok", "message": "daemon not running" }));
            }
            Err(HttpError::Other(msg)) => {
                print_json(&json!({ "action": "error", "message": msg }));
            }
        },
        "stop" | "after-response" => {
            let mut response_text = get_str(&input, &["response_text", "agent_response", "content", "response"]).to_string();
            if response_text.is_empty() {
                let tp = get_str(&input, &["transcript_path"]);
                if !tp.is_empty() {
                    response_text = read_last_assistant_from_transcript(tp);
                }
            }
            if response_text.is_empty() {
                print_json(&json!({ "action": "ok", "message": "no response to process" }));
                return;
            }
            let conversation_id = get_str(&input, &["conversation_id", "session_id"]);
            let mut roots = extract_workspaces(&input, true);
            if roots.is_empty() {
                if let Ok(cwd) = std::env::current_dir() {
                    roots.push(cwd.to_string_lossy().into_owned());
                }
            }
            let payload = json!({
                "conversation_id": conversation_id,
                "response_text": response_text,
                "workspace_roots": roots,
                "model": get_str(&input, &["model"]),
            });
            match post_hook("after_response", &payload) {
                Ok(resp) => {
                    let mut stdout = io::stdout().lock();
                    let _ = stdout.write_all(resp.body.as_bytes());
                    let _ = stdout.write_all(b"\n");
                    let _ = stdout.flush();
                }
                Err(HttpError::Connect(_)) => {
                    print_json(&json!({ "action": "ok", "message": "daemon not running" }));
                }
                Err(HttpError::Other(msg)) => {
                    print_json(&json!({ "action": "error", "message": msg }));
                }
            }
        }
        "post-tool-use" | "after-mcp" => {
            let tool_name = get_str(&input, &["tool_name"]);
            if is_recall_tool(tool_name, None) {
                let session_id = get_str(&input, &["conversation_id"]);
                let tool_use_id = get_str(&input, &["tool_use_id"]);
                let tool_output = input.get("tool_output").unwrap_or(&Value::Null);
                let (search_log_id, result_ids) = extract_result_ids(tool_output);
                send_mcp_callback(session_id, tool_use_id, &search_log_id, tool_name, &result_ids);
            }
            print_empty();
        }
        _ => print_empty(),
    }
}

fn handle_codex(event: &str) {
    let Some(input) = read_stdin_json() else {
        print_empty();
        return;
    };
    let session_id = get_str(&input, &["session_id", "thread_id", "conversation_id"]);
    let workspace_roots = extract_workspaces(&input, true);
    match event {
        "session-start" => {
            if workspace_roots.is_empty() {
                print_empty();
                return;
            }
            let payload = json!({
                "workspace_roots": workspace_roots,
                "conversation_id": session_id,
                "source_platform": "codex",
            });
            if let Ok(resp) = post_hook("session_start", &payload) {
                if let Ok(val) = serde_json::from_str::<Value>(&resp.body) {
                    if let Some(ctx) = format_session_start_context(&val, false) {
                        print_additional_context(&ctx);
                        return;
                    }
                }
            }
            print_empty();
        }
        "user-prompt-submit" | "before-prompt" => {
            let prompt = get_str(&input, &["prompt", "user_prompt"]);
            let payload = json!({
                "prompt": prompt,
                "workspace_roots": workspace_roots,
                "conversation_id": session_id,
                "source_platform": "codex",
            });
            if let Ok(resp) = post_hook("before_prompt", &payload) {
                if let Ok(val) = serde_json::from_str::<Value>(&resp.body) {
                    if let Some(ctx) = format_l1_context(&val) {
                        print_additional_context(&ctx);
                        return;
                    }
                }
            }
            print_empty();
        }
        "stop" | "after-response" => {
            let mut response_text = get_str(&input, &["last_assistant_message", "last_agent_message", "response_text"]).to_string();
            let mut last_user = get_str(&input, &["prompt"]).to_string();
            let mut roots = workspace_roots;
            let tp = resolve_codex_transcript_path(get_str(&input, &["transcript_path", "transcriptPath"]), session_id);
            if !tp.is_empty() && (response_text.is_empty() || last_user.is_empty() || roots.is_empty()) {
                let (tu, ta, tw) = parse_codex_transcript_summary(&tp);
                if response_text.is_empty() {
                    response_text = ta;
                }
                if last_user.is_empty() {
                    last_user = tu;
                }
                if roots.is_empty() {
                    roots = tw;
                }
            }
            if !response_text.is_empty() {
                let mut payload = json!({
                    "conversation_id": session_id,
                    "response_text": response_text,
                    "workspace_roots": roots,
                    "recent_tools": input.get("recent_tools").cloned().unwrap_or_else(|| json!([])),
                    "source_platform": "codex",
                });
                if !last_user.is_empty() {
                    payload["user_prompt"] = json!(last_user);
                    payload["prompt"] = json!(last_user);
                }
                post_hook_fire_and_forget("after_response", &payload, 10_000);
            }
            print_empty();
        }
        "post-tool-use" | "after-mcp" => {
            let tool_name = get_str(&input, &["tool_name", "name"]);
            let tool_use_id = get_str(&input, &["tool_use_id", "call_id"]);
            let tool_response = input.get("tool_response").or_else(|| input.get("output")).unwrap_or(&Value::Null);
            if is_recall_tool(tool_name, None) {
                let (search_log_id, result_ids) = extract_result_ids(tool_response);
                send_mcp_callback(session_id, tool_use_id, &search_log_id, tool_name, &result_ids);
                print_empty();
                return;
            }
            let is_coding = matches!(tool_name, "shell" | "shell_command" | "exec_command" | "apply_patch" | "Bash" | "Edit" | "Write");
            if is_coding && !session_id.is_empty() {
                let tool_input = input.get("tool_input").or_else(|| input.get("arguments")).filter(|v| v.is_object());
                let command = match tool_input.and_then(|ti| ti.get("cmd").or_else(|| ti.get("command"))) {
                    Some(Value::Array(arr)) => arr.iter().filter_map(Value::as_str).collect::<Vec<_>>().join(" "),
                    Some(Value::String(s)) => s.clone(),
                    _ => String::new(),
                };
                let target_file = tool_input.map(|ti| get_str(ti, &["file_path", "path", "workdir"])).unwrap_or("");
                let resp_str = value_as_string(tool_response);
                let lowered = resp_str.to_ascii_lowercase();
                let succeeded = !(lowered.contains("error:") || lowered.contains("traceback") || lowered.contains("exit code: 1"));
                let is_shell = matches!(tool_name, "shell" | "shell_command" | "exec_command" | "Bash");
                let exit_code = if is_shell {
                    json!(if succeeded { 0 } else { 1 })
                } else {
                    Value::Null
                };
                let payload = json!({
                    "conversation_id": session_id,
                    "tool_name": tool_name,
                    "command": truncate_chars(&command, 500),
                    "target_file": truncate_chars(target_file, 500),
                    "exit_code": exit_code,
                    "succeeded": succeeded,
                    "error_excerpt": if succeeded { String::new() } else { truncate_chars(&resp_str, 500) },
                    "source_platform": "codex",
                });
                post_hook_fire_and_forget("tool_observation", &payload, 10_000);
            }
            print_empty();
        }
        _ => print_empty(),
    }
}

fn handle_agy(event: &str) {
    let Some(input) = read_stdin_json() else {
        if matches!(event, "stop" | "after-response") {
            print_agy_stop();
        } else {
            print_empty();
        }
        return;
    };
    let conversation_id = get_str(&input, &["conversationId", "conversation_id"]);
    let raw_prompt = get_str(&input, &["lastUserInput", "last_user_input", "prompt", "user_prompt"]);
    let mut prompt = clean_antigravity_user_input(raw_prompt);
    let transcript_path = resolve_antigravity_transcript_path(
        get_str(&input, &["transcriptPath", "transcript_path"]),
        conversation_id,
    );
    let workspace_roots = extract_workspaces(&input, false);

    match event {
        "session-start" => {
            if prompt.is_empty() && !transcript_path.is_empty() {
                let (has_asst, _idx, tp_prompt) = inspect_antigravity_turn_state(&transcript_path);
                if !has_asst {
                    prompt = tp_prompt;
                }
            }
            if is_automated_observer_prompt(&prompt) {
                print_empty();
                return;
            }
            if workspace_roots.is_empty() {
                print_empty();
                return;
            }
            let mut payload = json!({
                "workspace_roots": workspace_roots,
                "conversation_id": conversation_id,
                "source_platform": "antigravity",
            });
            if !prompt.is_empty() {
                payload["prompt"] = json!(prompt);
            }
            if let Ok(resp) = post_hook("session_start", &payload) {
                if let Ok(val) = serde_json::from_str::<Value>(&resp.body) {
                    if let Some(ctx) = format_session_start_context(&val, true) {
                        print_agy_system_message(&ctx);
                        return;
                    }
                }
            }
            print_empty();
        }
        "pre-invocation" | "user-prompt-submit" | "before-prompt" => {
            let invocation_num = input
                .get("invocationNum")
                .or_else(|| input.get("invocation_num"))
                .and_then(Value::as_i64);
            // AGY fires PreInvocation before every model call in a turn; only run L1 recall on invocationNum == 0.
            if let Some(n) = invocation_num {
                if n > 0 {
                    print_empty();
                    return;
                }
            }

            let has_transcript = !transcript_path.is_empty() && Path::new(&transcript_path).is_file();
            let mut last_user_step_idx = -1_i64;
            let mut tail_prompt = String::new();
            if invocation_num.is_none() && has_transcript {
                let (has_asst, idx, tp) = inspect_antigravity_turn_state(&transcript_path);
                if has_asst {
                    print_empty();
                    return;
                }
                last_user_step_idx = idx;
                tail_prompt = tp;
            } else if prompt.is_empty() && has_transcript {
                let (_has_asst, idx, tp) = inspect_antigravity_turn_state(&transcript_path);
                last_user_step_idx = idx;
                tail_prompt = tp;
            }
            if prompt.is_empty() {
                prompt = tail_prompt;
            }
            if prompt.is_empty() || is_automated_observer_prompt(&prompt) || is_noise_prompt(&prompt) {
                print_empty();
                return;
            }
            let dedup_key = if let Some(init_steps) = input.get("initialNumSteps").and_then(Value::as_i64) {
                format!("init:{}:{}", init_steps, prompt)
            } else if last_user_step_idx >= 0 {
                format!("{}:{}", last_user_step_idx, prompt)
            } else {
                prompt.clone()
            };
            if already_processed_agy_turn(conversation_id, &dedup_key) {
                print_empty();
                return;
            }
            let payload = json!({
                "conversation_id": conversation_id,
                "prompt": prompt,
                "workspace_roots": workspace_roots,
                "source_platform": "antigravity",
            });
            if let Ok(resp) = post_hook("before_prompt", &payload) {
                if let Ok(val) = serde_json::from_str::<Value>(&resp.body) {
                    let l1 = val
                        .get("l1_context")
                        .or_else(|| val.get("context"))
                        .and_then(Value::as_str)
                        .unwrap_or("");
                    if !l1.is_empty() {
                        print_agy_system_message(l1);
                        return;
                    }
                }
            }
            print_empty();
        }
        "post-tool-use" | "after-mcp" => {
            let tool_call = input.get("toolCall");
            let tool_name = tool_call
                .and_then(|tc| tc.get("name"))
                .and_then(Value::as_str)
                .filter(|s| !s.is_empty())
                .unwrap_or_else(|| get_str(&input, &["tool_name"]));
            let tool_args = tool_call
                .and_then(|tc| tc.get("args"))
                .or_else(|| input.get("tool_input"));
            let error_text = get_str(&input, &["error"]);
            let step_idx = input.get("stepIdx").and_then(Value::as_i64).unwrap_or(0);

            if let Some(eid) = is_get_tool(tool_name, tool_args) {
                if !conversation_id.is_empty() && error_text.is_empty() {
                    let payload = json!({
                        "conversation_id": conversation_id,
                        "workspace_roots": workspace_roots,
                        "step_index": step_idx,
                        "tool_name": "memory_get",
                        "experience_id": eid,
                        "command_summary": format!("memory_get {}", eid),
                        "succeeded": true,
                        "source_platform": "antigravity",
                    });
                    post_hook_fire_and_forget("tool_observation", &payload, 10_000);
                }
                print_empty();
                return;
            }

            if is_recall_tool(tool_name, tool_args) {
                let tool_response = input.get("tool_response").unwrap_or(&Value::Null);
                let (search_log_id, result_ids) = extract_result_ids(tool_response);
                let eff_tool = if tool_name == "call_mcp_tool" {
                    tool_args
                        .map(|a| get_str(a, &["ToolName", "tool_name"]))
                        .filter(|s| !s.is_empty())
                        .unwrap_or(tool_name)
                } else {
                    tool_name
                };
                let tool_use_id = if let Some(id) = input.get("tool_use_id").and_then(Value::as_str) {
                    id.to_string()
                } else {
                    step_idx.to_string()
                };
                send_mcp_callback(conversation_id, &tool_use_id, &search_log_id, eff_tool, &result_ids);
                print_empty();
                return;
            }

            let is_coding = matches!(
                tool_name,
                "run_command"
                    | "edit_file"
                    | "write_file"
                    | "multi_replace_file_content"
                    | "replace_file_content"
                    | "Bash"
                    | "Edit"
                    | "Write"
            );
            if is_coding && !conversation_id.is_empty() {
                let cmd = tool_args
                    .map(|a| get_str(a, &["CommandLine", "command", "cmd"]))
                    .unwrap_or("");
                let mut target_files = Vec::new();
                if let Some(a) = tool_args {
                    for k in ["Path", "TargetFile", "file_path", "path"] {
                        if let Some(s) = a.get(k).and_then(Value::as_str) {
                            if !s.is_empty() {
                                target_files.push(s.to_string());
                            }
                        }
                    }
                }
                let exit_code = match input.get("exit_code").and_then(Value::as_i64) {
                    Some(c) => json!(c),
                    None if !error_text.is_empty() => json!(1),
                    None if !cmd.is_empty() => json!(0),
                    None => Value::Null,
                };
                let succeeded = error_text.is_empty() && (exit_code.is_null() || exit_code == json!(0));
                let payload = json!({
                    "conversation_id": conversation_id,
                    "workspace_roots": workspace_roots,
                    "step_index": step_idx,
                    "tool_name": tool_name,
                    "command_summary": truncate_chars(cmd, 300),
                    "target_files": target_files,
                    "exit_code": exit_code,
                    "error_excerpt": truncate_chars(error_text, 500),
                    "succeeded": succeeded,
                    "source_platform": "antigravity",
                });
                post_hook_fire_and_forget("tool_observation", &payload, 10_000);
            }
            print_empty();
        }
        "stop" | "after-response" => {
            let mut response_text = get_str(&input, &["response_text", "last_assistant_message"]).to_string();
            if response_text.is_empty() && !transcript_path.is_empty() {
                response_text = read_last_assistant_from_transcript(&transcript_path);
            }
            if !response_text.is_empty() {
                let mut payload = json!({
                    "conversation_id": conversation_id,
                    "prompt": if !prompt.is_empty() { &prompt } else { &response_text },
                    "response_text": response_text,
                    "workspace_roots": workspace_roots,
                    "recent_tools": input.get("recent_tools").cloned().unwrap_or_else(|| json!([])),
                    "source_platform": "antigravity",
                    "termination_reason": get_str(&input, &["terminationReason"]),
                    "fully_idle": input.get("fullyIdle").or_else(|| input.get("fully_idle")).and_then(Value::as_bool).unwrap_or(false),
                });
                if !prompt.is_empty() {
                    payload["user_prompt"] = json!(prompt);
                }
                let _ = post_hook("after_response", &payload);
            }
            print_agy_stop();
        }
        _ => print_empty(),
    }
}

fn handle_dsh(event: &str) {
    let Some(input) = read_stdin_json() else {
        print_empty();
        return;
    };
    let session_id = get_str(&input, &["session_id", "sessionId", "conversation_id", "conversationId", "thread_id"]);
    let workspace_roots = extract_workspaces(&input, true);
    match event {
        "session-start" => {
            if workspace_roots.is_empty() {
                print_empty();
                return;
            }
            let payload = json!({
                "workspace_roots": workspace_roots,
                "conversation_id": session_id,
                "source_platform": "dsh",
            });
            if let Ok(resp) = post_hook("session_start", &payload) {
                if let Ok(val) = serde_json::from_str::<Value>(&resp.body) {
                    if let Some(ctx) = format_session_start_context(&val, false) {
                        print_additional_context(&ctx);
                        return;
                    }
                }
            }
            print_empty();
        }
        "user-prompt-submit" | "before-prompt" => {
            let prompt = get_str(&input, &["prompt", "user_prompt", "input", "message"]);
            if prompt.is_empty() || is_automated_observer_prompt(prompt) || is_noise_prompt(prompt) {
                print_empty();
                return;
            }
            let payload = json!({
                "prompt": prompt,
                "workspace_roots": workspace_roots,
                "conversation_id": session_id,
                "source_platform": "dsh",
            });
            if let Ok(resp) = post_hook("before_prompt", &payload) {
                if let Ok(val) = serde_json::from_str::<Value>(&resp.body) {
                    if let Some(ctx) = format_l1_context(&val) {
                        print_additional_context(&ctx);
                        return;
                    }
                }
            }
            print_empty();
        }
        "post-tool-use" | "after-mcp" => {
            let tool_name = get_str(&input, &["tool_name", "toolName", "name"]);
            let tool_args = input.get("tool_input").or_else(|| input.get("args")).or_else(|| input.get("arguments"));
            let tool_response = input.get("tool_response").or_else(|| input.get("tool_output")).or_else(|| input.get("output")).unwrap_or(&Value::Null);
            let tool_use_id = get_str(&input, &["tool_use_id", "call_id", "toolCallId"]);
            if is_recall_tool(tool_name, tool_args) {
                let (search_log_id, result_ids) = extract_result_ids(tool_response);
                send_mcp_callback(session_id, tool_use_id, &search_log_id, tool_name, &result_ids);
            } else if !session_id.is_empty() && !tool_name.is_empty() {
                let resp_str = value_as_string(tool_response);
                let lowered = resp_str.to_ascii_lowercase();
                let error_text = get_str(&input, &["error"]);
                let succeeded = error_text.is_empty() && !(lowered.contains("error:") || lowered.contains("traceback"));
                let payload = json!({
                    "conversation_id": session_id,
                    "workspace_roots": workspace_roots,
                    "tool_name": tool_name,
                    "command": truncate_chars(tool_args.map(|a| get_str(a, &["command", "cmd", "CommandLine"])).unwrap_or(""), 500),
                    "target_file": truncate_chars(tool_args.map(|a| get_str(a, &["file_path", "path", "Path", "TargetFile"])).unwrap_or(""), 500),
                    "succeeded": succeeded,
                    "error_excerpt": if succeeded { String::new() } else { truncate_chars(if error_text.is_empty() { &resp_str } else { error_text }, 500) },
                    "source_platform": "dsh",
                });
                post_hook_fire_and_forget("tool_observation", &payload, 10_000);
            }
            print_empty();
        }
        "stop" | "after-response" => {
            let response_text = get_str(&input, &["last_assistant_message", "response_text", "output", "content"]);
            if !response_text.is_empty() {
                let payload = json!({
                    "conversation_id": session_id,
                    "response_text": response_text,
                    "workspace_roots": workspace_roots,
                    "source_platform": "dsh",
                });
                post_hook_fire_and_forget("after_response", &payload, 10_000);
            }
            print_empty();
        }
        _ => print_empty(),
    }
}

fn value_as_string(v: &Value) -> String {
    match v {
        Value::String(s) => s.clone(),
        Value::Null => String::new(),
        other => other.to_string(),
    }
}

fn print_help() {
    eprintln!(
        "tm-hook {VERSION} - ultra-lightweight TeamMemory CLI hook dispatcher\n\
         Usage:\n\
           tm-hook --platform <claude|codex|cursor|agy|antigravity|dsh> --event <session-start|user-prompt-submit|pre-invocation|before-prompt|post-tool-use|after-mcp|stop|after-response>\n\
           tm-hook --version\n\
           tm-hook --help"
    );
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let mut platform = String::new();
    let mut event = String::new();

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--platform" | "-p" if i + 1 < args.len() => {
                platform = args[i + 1].to_ascii_lowercase();
                i += 2;
            }
            "--event" | "-e" if i + 1 < args.len() => {
                event = args[i + 1].to_ascii_lowercase();
                i += 2;
            }
            "--version" | "-V" => {
                println!("tm-hook {}", VERSION);
                return;
            }
            "--help" | "-h" => {
                print_help();
                return;
            }
            other if other.starts_with("--platform=") => {
                platform = other["--platform=".len()..].to_ascii_lowercase();
                i += 1;
            }
            other if other.starts_with("--event=") => {
                event = other["--event=".len()..].to_ascii_lowercase();
                i += 1;
            }
            _ => {
                i += 1;
            }
        }
    }

    if platform.is_empty() || event.is_empty() {
        print_help();
        std::process::exit(0);
    }

    match platform.as_str() {
        "claude" => handle_claude(&event),
        "codex" => handle_codex(&event),
        "cursor" => handle_cursor(&event),
        "agy" | "antigravity" => handle_agy(&event),
        "dsh" => handle_dsh(&event),
        _ => print_empty(),
    }
}
