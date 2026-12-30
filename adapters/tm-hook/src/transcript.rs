use std::fs::{self, File};
use std::io::{BufRead, BufReader, Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};

use serde_json::Value;

use crate::noise::clean_antigravity_user_input;

const DEFAULT_TAIL_BYTES: u64 = 131_072;

fn home_dir() -> Option<PathBuf> {
    std::env::var_os("HOME").map(PathBuf::from)
}

pub fn resolve_antigravity_transcript_path(transcript_path: &str, conversation_id: &str) -> String {
    if !transcript_path.is_empty() && Path::new(transcript_path).is_file() {
        return transcript_path.to_string();
    }
    let mut conv_id = conversation_id.trim();
    if let Some(stripped) = conv_id.strip_prefix("agy-") {
        conv_id = stripped;
    }
    if !conv_id.is_empty()
        && !conv_id.contains('/')
        && !conv_id.contains('\\')
        && !conv_id.contains("..")
    {
        if let Some(home) = home_dir() {
            for product in ["antigravity", "antigravity-cli", "antigravity-ide"] {
                let candidate = home
                    .join(".gemini")
                    .join(product)
                    .join("brain")
                    .join(conv_id)
                    .join(".system_generated")
                    .join("logs")
                    .join("transcript.jsonl");
                if candidate.is_file() {
                    return candidate.to_string_lossy().into_owned();
                }
            }
        }
    }
    transcript_path.to_string()
}

pub fn resolve_codex_transcript_path(transcript_path: &str, session_id: &str) -> String {
    if !transcript_path.is_empty() && Path::new(transcript_path).is_file() {
        return transcript_path.to_string();
    }
    let mut sid = session_id.trim();
    if let Some(stripped) = sid.strip_prefix("codex-") {
        sid = stripped;
    }
    if sid.is_empty() {
        return transcript_path.to_string();
    }
    if let Some(home) = home_dir() {
        for subdir in ["sessions", "archived_sessions"] {
            let root = home.join(".codex").join(subdir);
            if root.is_dir() {
                if let Some(found) = find_jsonl_matching(&root, sid, 4) {
                    return found.to_string_lossy().into_owned();
                }
            }
        }
    }
    transcript_path.to_string()
}

fn find_jsonl_matching(dir: &Path, needle: &str, max_depth: usize) -> Option<PathBuf> {
    let entries = fs::read_dir(dir).ok()?;
    let mut subdirs = Vec::new();
    let mut matches = Vec::new();
    for entry in entries.flatten() {
        let path = entry.path();
        if path.is_dir() {
            if max_depth > 0 {
                subdirs.push(path);
            }
        } else if let Some(name) = path.file_name().and_then(|n| n.to_str()) {
            if name.ends_with(".jsonl") && name.contains(needle) {
                matches.push(path);
            }
        }
    }
    if !matches.is_empty() {
        matches.sort();
        return matches.pop();
    }
    subdirs.sort();
    for sub in subdirs.into_iter().rev() {
        if let Some(found) = find_jsonl_matching(&sub, needle, max_depth - 1) {
            return Some(found);
        }
    }
    None
}

/// Fast O(1) tail inspection for Antigravity PreInvocation.
/// Returns `(has_assistant_after_last_user, last_user_step_index, last_user_prompt)`.
pub fn inspect_antigravity_turn_state(transcript_path: &str) -> (bool, i64, String) {
    let path = Path::new(transcript_path);
    let Ok(meta) = fs::metadata(path) else {
        return (false, -1, String::new());
    };
    let file_size = meta.len();
    if file_size == 0 {
        return (false, -1, String::new());
    }
    let read_full = file_size <= DEFAULT_TAIL_BYTES;
    let Ok(mut file) = File::open(path) else {
        return (false, -1, String::new());
    };
    if !read_full {
        let _ = file.seek(SeekFrom::Start(file_size - DEFAULT_TAIL_BYTES));
    }
    let mut buf = Vec::new();
    if file.read_to_end(&mut buf).is_err() {
        return (false, -1, String::new());
    }
    let chunk = String::from_utf8_lossy(&buf);
    let trimmed = chunk.strip_suffix('\n').unwrap_or(&chunk);
    let mut lines: Vec<&str> = trimmed.split('\n').collect();
    if !read_full && !lines.is_empty() {
        lines.remove(0);
    }

    for raw_line in lines.into_iter().rev() {
        let line = raw_line.trim_end_matches('\r').trim();
        if line.is_empty() {
            continue;
        }
        let Ok(entry) = serde_json::from_str::<Value>(line) else {
            continue;
        };
        let step_type = entry.get("type").and_then(Value::as_str).unwrap_or("");
        if step_type == "PLANNER_RESPONSE" {
            let content = entry.get("content").and_then(Value::as_str).unwrap_or("").trim();
            let thinking = entry.get("thinking").and_then(Value::as_str).unwrap_or("").trim();
            let has_tools = entry
                .get("tool_calls")
                .and_then(Value::as_array)
                .map(|a| !a.is_empty())
                .unwrap_or(false);
            if !content.is_empty() || !thinking.is_empty() || has_tools {
                return (true, -1, String::new());
            }
        } else if step_type == "USER_INPUT" {
            let raw_content = entry.get("content").and_then(Value::as_str).unwrap_or("");
            let user_text = clean_antigravity_user_input(raw_content);
            if !user_text.is_empty() {
                let eff_idx = entry.get("step_index").and_then(Value::as_i64).unwrap_or(0);
                return (false, eff_idx, user_text);
            }
        }
    }
    (false, -1, String::new())
}

pub fn read_last_assistant_from_transcript(transcript_path: &str) -> String {
    let Ok(file) = File::open(transcript_path) else {
        return String::new();
    };
    let reader = BufReader::new(file);
    let mut last_assistant = String::new();
    let mut last_agy_assistant = String::new();
    let mut last_codex_assistant = String::new();
    let mut last_codex_complete = String::new();

    for line in reader.lines().map_while(Result::ok) {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let Ok(entry) = serde_json::from_str::<Value>(trimmed) else {
            continue;
        };
        if entry.get("role").and_then(Value::as_str) == Some("assistant") {
            if let Some(msg) = entry.get("message") {
                match msg.get("content") {
                    Some(Value::Array(parts)) => {
                        let texts: Vec<&str> = parts
                            .iter()
                            .filter(|p| p.get("type").and_then(Value::as_str) == Some("text"))
                            .filter_map(|p| p.get("text").and_then(Value::as_str))
                            .collect();
                        if !texts.is_empty() {
                            last_assistant = texts.join("\n");
                        }
                    }
                    Some(Value::String(s)) => last_assistant = s.clone(),
                    _ => {}
                }
            } else if let Some(Value::String(s)) = entry.get("content") {
                last_assistant = s.clone();
            }
        } else {
            match entry.get("type").and_then(Value::as_str) {
                Some("PLANNER_RESPONSE") => {
                    if let Some(s) = entry.get("content").and_then(Value::as_str) {
                        if !s.trim().is_empty() {
                            last_agy_assistant = s.trim().to_string();
                        }
                    }
                }
                Some("response_item") => {
                    if let Some(payload) = entry.get("payload") {
                        if payload.get("type").and_then(Value::as_str) == Some("message")
                            && payload
                                .get("role")
                                .and_then(Value::as_str)
                                .map(|r| r.eq_ignore_ascii_case("assistant"))
                                .unwrap_or(false)
                        {
                            let txt = extract_codex_content_text(payload.get("content"));
                            if !txt.is_empty() {
                                last_codex_assistant = txt;
                            }
                        }
                    }
                }
                Some("event_msg") => {
                    if let Some(payload) = entry.get("payload") {
                        if payload.get("type").and_then(Value::as_str) == Some("task_complete") {
                            if let Some(msg) =
                                payload.get("last_agent_message").and_then(Value::as_str)
                            {
                                if !msg.trim().is_empty() {
                                    last_codex_complete = msg.trim().to_string();
                                }
                            }
                        }
                    }
                }
                _ => {}
            }
        }
    }

    if !last_assistant.is_empty() {
        last_assistant
    } else if !last_agy_assistant.is_empty() {
        last_agy_assistant
    } else if !last_codex_assistant.is_empty() {
        last_codex_assistant
    } else {
        last_codex_complete
    }
}

pub fn extract_codex_content_text(content: Option<&Value>) -> String {
    match content {
        Some(Value::String(s)) => s.trim().to_string(),
        Some(Value::Array(items)) => {
            let mut parts = Vec::new();
            for item in items {
                match item {
                    Value::String(s) if !s.trim().is_empty() => parts.push(s.trim().to_string()),
                    Value::Object(map) => {
                        let t = map
                            .get("text")
                            .or_else(|| map.get("output_text"))
                            .or_else(|| map.get("input_text"))
                            .and_then(Value::as_str)
                            .unwrap_or("")
                            .trim();
                        if !t.is_empty() {
                            parts.push(t.to_string());
                        }
                    }
                    _ => {}
                }
            }
            parts.join("\n")
        }
        _ => String::new(),
    }
}

/// Read basic last user/assistant/workspace summary from a Codex rollout JSONL.
pub fn parse_codex_transcript_summary(transcript_path: &str) -> (String, String, Vec<String>) {
    let Ok(file) = File::open(transcript_path) else {
        return (String::new(), String::new(), Vec::new());
    };
    let reader = BufReader::new(file);
    let mut last_user = String::new();
    let mut last_assistant = String::new();
    let mut last_complete = String::new();
    let mut workspaces: Vec<String> = Vec::new();

    let mut add_ws = |v: Option<&Value>| match v {
        Some(Value::String(s)) if !s.trim().is_empty() => {
            let s = s.trim().to_string();
            if !workspaces.contains(&s) {
                workspaces.push(s);
            }
        }
        Some(Value::Array(arr)) => {
            for item in arr {
                if let Some(s) = item.as_str() {
                    let s = s.trim().to_string();
                    if !s.is_empty() && !workspaces.contains(&s) {
                        workspaces.push(s);
                    }
                }
            }
        }
        _ => {}
    };

    for line in reader.lines().map_while(Result::ok) {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let Ok(entry) = serde_json::from_str::<Value>(trimmed) else {
            continue;
        };
        let ev_type = entry.get("type").and_then(Value::as_str).unwrap_or("");
        let Some(payload) = entry.get("payload") else {
            continue;
        };
        match ev_type {
            "session_meta" => {
                add_ws(payload.get("cwd"));
                add_ws(payload.get("runtime_workspace_roots"));
            }
            "turn_context" => {
                add_ws(payload.get("cwd"));
                add_ws(payload.get("workspace_roots"));
            }
            "response_item" => {
                if payload.get("type").and_then(Value::as_str) == Some("message") {
                    let role = payload
                        .get("role")
                        .and_then(Value::as_str)
                        .unwrap_or("")
                        .to_ascii_lowercase();
                    let text = extract_codex_content_text(payload.get("content"));
                    if !text.is_empty() {
                        if role == "user" {
                            last_user = text;
                        } else if role == "assistant" {
                            last_assistant = text;
                        }
                    }
                }
            }
            "event_msg" => {
                if payload.get("type").and_then(Value::as_str) == Some("task_complete") {
                    if let Some(msg) = payload.get("last_agent_message").and_then(Value::as_str) {
                        if !msg.trim().is_empty() {
                            last_complete = msg.trim().to_string();
                        }
                    }
                }
            }
            _ => {}
        }
    }

    let final_asst = if !last_assistant.is_empty() {
        last_assistant
    } else {
        last_complete
    };
    (last_user, final_asst, workspaces)
}
