use serde_json::{json, Value};

pub const INSTRUCTIONS: &str = "\
team_memory gives you persistent memory across coding sessions.\n\n\
**3 habits:**\n\
1. Starting a task -> `memory_context` (file_paths / task_description) and use `profile.static` + `profile.dynamic` (string lists) plus `relevant_experiences`.\n\
2. Hit a problem -> `memory_recall`(problem=...) before attempting a fix.\n\
3. `memory_save` when ANY of these happen:\n\
   - You fixed an unexpected error (save problem + solution)\n\
   - You chose between 2+ alternatives (save decision + rationale)\n\
   - User corrected your approach (save the correction as feedback)\n\
   - User provided credentials, config, or access info (save as reference)\n\n\
**Optional:** `memory_recall(..., include_user_profile=True)` attaches the same `profile` object when you only use recall.\n\n\
**Grounding contract (NEVER blindly trust memory):**\n\
- Memory is a clue, NOT absolute ground truth. Current source code and runtime outputs always take precedence over historical memory.\n\
- Check `epistemic_tier`, `staleness_status`, and `stale_warning` on recalled items; verify anchored files before acting.\n\
- If you verify a recalled memory is outdated or wrong, call `memory_feedback(experience_id, rating=1)` or overwrite it via `memory_save`.\n\n\
**Tools:**\n\
- `memory_context`: User profile `{static, dynamic}` + relevant team knowledge\n\
- `memory_recall`: Search team knowledge; optional user profile; use include_archives=True to mix in archives (L0/L1 previews).\n\
- `memory_get_archive`: After recall returns type=archive, fetch full L2 by id.\n\
- `memory_save`: Save team knowledge (or parse long `content`). scope='archive' is removed — use the /archive skill or POST /api/v1/archives.\n\
- `memory_feedback`: Rate a helpful result";

pub fn tools_list_result() -> Value {
    let raw = r#"[
      {"name":"memory_save","description":"Save valuable knowledge: solutions, decisions, patterns, pitfalls. RECOMMENDED: Use Direct Mode by passing `title` + `problem` + `solution` (without `content`) for millisecond-level saving; only pass `content` alone when raw text has not been distilled into structured fields. Call this when you: fix an unexpected error (title=error summary, problem=what failed, solution=what fixed it); choose between alternatives (title=decision, problem=context, solution=chosen option + why); receive user correction on your approach (title=feedback, problem=what you did wrong, solution=correct approach); learn access info like credentials or config (title=reference, problem=what you needed, solution=how to access it). Use scope='personal' for preferences, 'project' for team knowledge. For session archiving, use the /archive skill (not this tool).","inputSchema":{"additionalProperties":false,"properties":{"content":{"anyOf":[{"type":"string"},{"type":"null"}],"default":null},"epistemic_tier":{"anyOf":[{"type":"string"},{"type":"null"}],"default":null},"evidence":{"anyOf":[{"type":"string"},{"type":"null"}],"default":null},"experience_type":{"anyOf":[{"type":"string"},{"type":"null"}],"default":null},"group_key":{"anyOf":[{"type":"string"},{"type":"null"}],"default":null},"helpful_experience_ids":{"anyOf":[{"items":{"type":"string"},"type":"array"},{"type":"null"}],"default":null},"outdated_experience_ids":{"anyOf":[{"items":{"type":"string"},"type":"array"},{"type":"null"}],"default":null},"problem":{"anyOf":[{"type":"string"},{"type":"null"}],"default":null},"project":{"anyOf":[{"type":"string"},{"type":"null"}],"default":null},"scope":{"default":"project","type":"string"},"solution":{"anyOf":[{"type":"string"},{"type":"null"}],"default":null},"tags":{"anyOf":[{"items":{"type":"string"},"type":"array"},{"type":"null"}],"default":null},"title":{"anyOf":[{"type":"string"},{"type":"null"}],"default":null}},"type":"object"}},
      {"name":"memory_recall","description":"Search team knowledge base before solving problems. Call this BEFORE you: debug an error or exception; implement a feature in an unfamiliar area; make a design or architecture decision; work with code you haven't seen before. Provide 'problem' for focused solutions, 'query' for exploratory search, or just 'file_path' for context-based suggestions. With include_archives=True, results may include type=archive (previews only); call memory_get_archive(archive_id) for full L2 text. Grounding & feedback contract: memory is a lead, NOT absolute truth — current source code and runtime outputs always override historical memory. Check epistemic_tier, staleness_status, and stale_warning before acting. After applying a helpful experience, call memory_feedback(experience_id, rating=5); if outdated/misleading, call rating=1 or overwrite via memory_save.","inputSchema":{"additionalProperties":false,"properties":{"adaptive":{"default":false,"type":"boolean"},"file_path":{"anyOf":[{"type":"string"},{"type":"null"}],"default":null},"framework":{"anyOf":[{"type":"string"},{"type":"null"}],"default":null},"include_archives":{"anyOf":[{"type":"boolean"},{"type":"null"}],"default":null},"include_user_profile":{"default":false,"type":"boolean"},"language":{"anyOf":[{"type":"string"},{"type":"null"}],"default":null},"max_results":{"default":10,"type":"integer"},"problem":{"anyOf":[{"type":"string"},{"type":"null"}],"default":null},"project":{"anyOf":[{"type":"string"},{"type":"null"}],"default":null},"query":{"anyOf":[{"type":"string"},{"type":"null"}],"default":null},"tags":{"anyOf":[{"items":{"type":"string"},"type":"array"},{"type":"null"}],"default":null}},"type":"object"}},
      {"name":"memory_context","description":"Get your profile and relevant team knowledge for current work. Call this when: starting a new task or conversation; switching to a different part of the codebase; wanting to understand team conventions for a file or module. Grounding & feedback contract: current code and runtime outputs always override historical memory. If a returned experience helps or is outdated, rate it via memory_feedback(experience_id, rating=5 or 1) or overwrite it via memory_save.","inputSchema":{"additionalProperties":false,"properties":{"file_paths":{"anyOf":[{"items":{"type":"string"},"type":"array"},{"type":"null"}],"default":null},"project":{"anyOf":[{"type":"string"},{"type":"null"}],"default":null},"task_description":{"anyOf":[{"type":"string"},{"type":"null"}],"default":null}},"type":"object"}},
      {"name":"memory_get_archive","description":"Load full archive body (L2) by id: solution_doc, overview, conversation_summary, attachments (with content_snapshot), document_tree_nodes. Use when memory_recall returned type=archive.","inputSchema":{"additionalProperties":false,"properties":{"archive_id":{"type":"string"},"project":{"anyOf":[{"type":"string"},{"type":"null"}],"default":null}},"required":["archive_id"],"type":"object"}},
      {"name":"memory_archive_upsert","description":"Create or update an archive (title + project dedup), same contract as POST /api/v1/archives. Use for L0/L1/L2 text fields only; large files via HTTP POST /api/v1/archives/{archive_id}/attachments/upload or python -m team_memory.cli upload (after you have archive_id). Does not embed file bytes.","inputSchema":{"additionalProperties":false,"properties":{"content_type":{"default":"session_archive","type":"string"},"conversation_summary":{"anyOf":[{"type":"string"},{"type":"null"}],"default":null},"linked_experience_ids":{"anyOf":[{"items":{"type":"string"},"type":"array"},{"type":"null"}],"default":null},"overview":{"anyOf":[{"type":"string"},{"type":"null"}],"default":null},"project":{"anyOf":[{"type":"string"},{"type":"null"}],"default":null},"raw_conversation":{"anyOf":[{"type":"string"},{"type":"null"}],"default":null},"scope":{"default":"session","type":"string"},"scope_ref":{"anyOf":[{"type":"string"},{"type":"null"}],"default":null},"solution_doc":{"type":"string"},"tags":{"anyOf":[{"items":{"type":"string"},"type":"array"},{"type":"null"}],"default":null},"title":{"type":"string"},"value_summary":{"anyOf":[{"type":"string"},{"type":"null"}],"default":null}},"required":["title","solution_doc"],"type":"object"}},
      {"name":"memory_feedback","description":"Rate a knowledge result after using it (1=not helpful, 5=very helpful). Call this when a memory_recall result helped you solve a problem.","inputSchema":{"additionalProperties":false,"properties":{"comment":{"anyOf":[{"type":"string"},{"type":"null"}],"default":null},"experience_id":{"type":"string"},"rating":{"type":"integer"}},"required":["experience_id","rating"],"type":"object"}},
      {"name":"memory_draft_save","description":"Pipeline-only: save a draft memory. source is always 'pipeline', exp_status is always 'draft'.","inputSchema":{"additionalProperties":false,"properties":{"content":{"type":"string"},"conversation_id":{"anyOf":[{"type":"string"},{"type":"null"}],"default":null},"group_key":{"anyOf":[{"type":"string"},{"type":"null"}],"default":null},"project":{"anyOf":[{"type":"string"},{"type":"null"}],"default":null},"tags":{"anyOf":[{"items":{"type":"string"},"type":"array"},{"type":"null"}],"default":null},"title":{"type":"string"}},"required":["title","content"],"type":"object"}},
      {"name":"memory_draft_publish","description":"Pipeline-only: promote a draft to published. Only works on experiences with source='pipeline' and exp_status='draft'.","inputSchema":{"additionalProperties":false,"properties":{"draft_id":{"type":"string"},"refined_content":{"anyOf":[{"type":"string"},{"type":"null"}],"default":null}},"required":["draft_id"],"type":"object"}},
      {"name":"memory_submit_response","description":"Submit your response text after using memory_recall results. This enables faithfulness evaluation — measuring whether your response was based on the retrieved knowledge. Call this AFTER you've used memory_recall results to answer a question.","inputSchema":{"additionalProperties":false,"properties":{"project":{"anyOf":[{"type":"string"},{"type":"null"}],"default":null},"query":{"type":"string"},"response":{"type":"string"},"result_ids":{"anyOf":[{"items":{"type":"string"},"type":"array"},{"type":"null"}],"default":null}},"required":["query","response"],"type":"object"}}
    ]"#;
    let tools: Value = serde_json::from_str(raw).expect("valid embedded tool schemas");
    json!({ "tools": tools })
}

fn estimate_tokens(text: &str) -> usize {
    // Mirrors context_trimmer heuristic: CJK ~0.7 token/char, ASCII ~0.25 token/char
    let mut ascii_bytes = 0usize;
    let mut non_ascii_chars = 0usize;
    for ch in text.chars() {
        if ch.is_ascii() {
            ascii_bytes += 1;
        } else {
            non_ascii_chars += 1;
        }
    }
    (ascii_bytes / 4) + ((non_ascii_chars * 7 + 9) / 10)
}

fn truncate_fields(obj: &mut serde_json::Map<String, Value>, max_chars: usize) -> bool {
    let mut changed = false;
    for field in ["solution", "code_snippets", "description"] {
        if let Some(Value::String(s)) = obj.get_mut(field) {
            if s.chars().count() > max_chars {
                let prefix: String = s.chars().take(max_chars).collect();
                *s = format!("{}... [truncated]", prefix);
                changed = true;
            }
        }
    }
    changed
}

pub fn guard_output(raw_bytes: &[u8], max_tokens: usize, max_solution_chars: usize) -> String {
    let Ok(raw_str) = std::str::from_utf8(raw_bytes) else {
        return String::from_utf8_lossy(raw_bytes).into_owned();
    };
    let Ok(mut data) = serde_json::from_str::<Value>(raw_str) else {
        return raw_str.to_string();
    };
    let Some(root) = data.as_object_mut() else {
        return raw_str.to_string();
    };
    let Some(mut results) = root.get("results").and_then(|v| v.as_array()).cloned() else {
        return raw_str.to_string();
    };
    if results.is_empty() {
        return raw_str.to_string();
    }

    let mut truncated = false;
    if results.len() > 1 {
        let filtered: Vec<Value> = results
            .iter()
            .filter(|r| {
                let c = r.get("confidence").and_then(|v| v.as_str()).unwrap_or("high");
                c == "high" || c == "medium"
            })
            .cloned()
            .collect();
        if !filtered.is_empty() && filtered.len() < results.len() {
            results = filtered;
            truncated = true;
        }
    }

    for item in &mut results {
        if let Some(obj) = item.as_object_mut() {
            if truncate_fields(obj, max_solution_chars) {
                truncated = true;
            }
            if let Some(parent) = obj.get_mut("parent").and_then(|v| v.as_object_mut()) {
                if truncate_fields(parent, max_solution_chars) {
                    truncated = true;
                }
            }
            if let Some(children) = obj.get_mut("children").and_then(|v| v.as_array_mut()) {
                for child in children {
                    if let Some(cobj) = child.as_object_mut() {
                        if truncate_fields(cobj, max_solution_chars) {
                            truncated = true;
                        }
                    }
                }
            }
        }
    }

    if !truncated && estimate_tokens(raw_str) <= max_tokens {
        return raw_str.to_string();
    }
    if truncated {
        root.insert("truncated".to_string(), Value::Bool(true));
    }
    root.insert("results".to_string(), Value::Array(results.clone()));
    let mut output = serde_json::to_string(&data).unwrap_or_else(|_| raw_str.to_string());
    if estimate_tokens(&output) <= max_tokens {
        return output;
    }

    if let Some(r_mut) = data.as_object_mut() {
        r_mut.insert("truncated".to_string(), Value::Bool(true));
    }
    while estimate_tokens(&output) > max_tokens && results.len() > 1 {
        results.pop();
        if let Some(r_mut) = data.as_object_mut() {
            r_mut.insert("results".to_string(), Value::Array(results.clone()));
        }
        output = serde_json::to_string(&data).unwrap_or_else(|_| raw_str.to_string());
    }
    output
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_tools_list_contains_all_nine_tools() {
        let val = tools_list_result();
        let arr = val.get("tools").and_then(|t| t.as_array()).expect("tools array");
        assert_eq!(arr.len(), 9);
    }

    #[test]
    fn test_guard_output_truncates_long_solution_utf8_safely() {
        let long_cjk = "测试经验内容".repeat(40);
        let payload = json!({
            "results": [
                { "id": "1", "confidence": "high", "solution": long_cjk },
                { "id": "2", "confidence": "low", "solution": "drop me" }
            ]
        });
        let raw = serde_json::to_vec(&payload).unwrap();
        let out = guard_output(&raw, 4000, 50);
        let parsed: Value = serde_json::from_str(&out).unwrap();
        assert_eq!(parsed["truncated"], Value::Bool(true));
        let results = parsed["results"].as_array().unwrap();
        assert_eq!(results.len(), 1);
        assert!(results[0]["solution"].as_str().unwrap().ends_with("... [truncated]"));
    }
}
