use serde_json::{json, Value};

use crate::http::post_hook_fire_and_forget;

const RECALL_PATTERNS: &[&str] = &["recall", "memory_recall", "team_memory", "mcp__team_memory"];

pub fn is_recall_tool(tool_name: &str, tool_args: Option<&Value>) -> bool {
    let low = tool_name.to_ascii_lowercase();
    if RECALL_PATTERNS.iter().any(|p| low.contains(p)) {
        return true;
    }
    if tool_name == "call_mcp_tool" {
        if let Some(Value::Object(map)) = tool_args {
            let nested_tool = map
                .get("ToolName")
                .or_else(|| map.get("tool_name"))
                .and_then(Value::as_str)
                .unwrap_or("")
                .to_ascii_lowercase();
            let nested_server = map
                .get("ServerName")
                .or_else(|| map.get("server_name"))
                .and_then(Value::as_str)
                .unwrap_or("")
                .to_ascii_lowercase();
            if nested_tool.contains("recall")
                || (nested_server.contains("team_memory") && nested_tool.contains("recall"))
            {
                return true;
            }
        }
    }
    false
}

pub fn is_get_tool(tool_name: &str, tool_args: Option<&Value>) -> Option<String> {
    let mut eff_tool = tool_name;
    let mut eff_args = tool_args;
    if tool_name == "call_mcp_tool" {
        if let Some(Value::Object(map)) = tool_args {
            if let Some(t) = map
                .get("ToolName")
                .or_else(|| map.get("tool_name"))
                .and_then(Value::as_str)
            {
                eff_tool = t;
            }
            if let Some(inner) = map
                .get("Arguments")
                .or_else(|| map.get("arguments"))
                .or_else(|| map.get("tool_input"))
            {
                eff_args = Some(inner);
            }
        }
    }
    let low = eff_tool.to_ascii_lowercase();
    if low == "memory_get"
        || low == "get_experience"
        || low == "exp_get"
        || low.ends_with(":memory_get")
        || low.ends_with("__memory_get")
    {
        if let Some(Value::Object(map)) = eff_args {
            let eid = map
                .get("experience_id")
                .or_else(|| map.get("id"))
                .or_else(|| map.get("exp_id"))
                .and_then(Value::as_str)
                .unwrap_or("")
                .trim();
            if !eid.is_empty() {
                return Some(eid.to_string());
            }
        }
    }
    None
}

fn find_uuid_after_key(raw: &str) -> Option<String> {
    let key = "\"search_log_id\"";
    let idx = raw.find(key)?;
    let after_key = &raw[idx + key.len()..];
    let colon = after_key.find(':')?;
    let after_colon = after_key[colon + 1..].trim_start();
    let quote_rest = after_colon.strip_prefix('"')?;
    if quote_rest.len() < 36 {
        return None;
    }
    let candidate = &quote_rest[..36];
    if candidate.bytes().all(|b| b.is_ascii_hexdigit() || b == b'-') {
        Some(candidate.to_string())
    } else {
        None
    }
}

fn parse_embedded_recall_json(raw: &str) -> Option<Value> {
    let idx = raw.find("\"search_log_id\"")?;
    let mut search_pos = 0;
    while let Some(rel) = raw[search_pos..idx].find('{') {
        let brace_pos = search_pos + rel;
        let mut stream = serde_json::Deserializer::from_str(&raw[brace_pos..]).into_iter::<Value>();
        if let Some(Ok(val)) = stream.next() {
            if let Some(obj) = val.as_object() {
                if obj
                    .get("search_log_id")
                    .and_then(Value::as_str)
                    .map(|s| !s.is_empty())
                    .unwrap_or(false)
                {
                    return Some(val);
                }
            }
        }
        search_pos = brace_pos + 1;
    }
    None
}

pub fn extract_result_ids(raw_response: &Value) -> (String, Vec<Value>) {
    let parsed_owned: Option<Value> = match raw_response {
        Value::Object(_) => Some(raw_response.clone()),
        Value::String(s) if !s.is_empty() => match serde_json::from_str::<Value>(s) {
            Ok(v) if v.is_object() => Some(v),
            _ => match parse_embedded_recall_json(s) {
                Some(v) => Some(v),
                None => {
                    if let Some(id) = find_uuid_after_key(s) {
                        return (id, Vec::new());
                    }
                    None
                }
            },
        },
        _ => None,
    };

    let Some(Value::Object(obj)) = parsed_owned else {
        return (String::new(), Vec::new());
    };
    let search_log_id = obj
        .get("search_log_id")
        .and_then(Value::as_str)
        .unwrap_or("")
        .to_string();
    let mut result_ids = Vec::new();
    if let Some(Value::Array(results)) = obj.get("results") {
        for r in results.iter().take(10) {
            if let Value::Object(ro) = r {
                let id_val = ro
                    .get("group_id")
                    .or_else(|| ro.get("id"))
                    .and_then(|v| match v {
                        Value::String(s) if !s.is_empty() => Some(s.clone()),
                        Value::Number(n) => Some(n.to_string()),
                        _ => None,
                    });
                if let Some(id) = id_val {
                    let score = ro
                        .get("score")
                        .or_else(|| ro.get("similarity"))
                        .cloned()
                        .unwrap_or_else(|| json!(0));
                    result_ids.push(json!({ "id": id, "score": score }));
                }
            }
        }
    }
    (search_log_id, result_ids)
}

pub fn send_mcp_callback(
    session_id: &str,
    tool_use_id: &str,
    search_log_id: &str,
    tool_name: &str,
    result_ids: &[Value],
) {
    if search_log_id.is_empty() {
        return;
    }
    let payload = json!({
        "session_id": session_id,
        "tool_use_id": tool_use_id,
        "search_log_id": search_log_id,
        "tool_name": tool_name,
        "result_ids": result_ids,
    });
    post_hook_fire_and_forget("mcp_callback", &payload, 5000);
}
