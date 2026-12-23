use std::collections::HashMap;
use std::env;
use std::fs;
use std::path::{Path, PathBuf};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ProxyMode {
    TmRest,
    StreamableHttp,
}

#[derive(Clone, Debug)]
pub struct Config {
    pub mode: ProxyMode,
    pub server_url: String,
    pub api_key: String,
    pub inferred_project: Option<String>,
    pub aliases: HashMap<String, String>,
    pub max_output_tokens: usize,
    pub truncate_solution_at: usize,
    pub idle_timeout_sec: u64,
    pub watchdog_interval_sec: u64,
}

impl Config {
    pub fn load(cli_args: &[String]) -> Self {
        let caller_cwd = env::var("TM_CALLER_CWD")
            .ok()
            .filter(|s| !s.trim().is_empty())
            .map(PathBuf::from);
        let cwd = caller_cwd
            .or_else(|| env::current_dir().ok())
            .unwrap_or_else(|| PathBuf::from("."));
        let exe_repo_root = env::current_dir()
            .ok()
            .and_then(|d| find_project_root(&d));
        let mut dotenv_vars = HashMap::new();
        if let Some(home) = home_dir() {
            load_dotenv_file(&home.join(".config/tm/.env"), &mut dotenv_vars);
        }
        if let Some(ref repo_root) = exe_repo_root {
            load_dotenv_file(&repo_root.join(".env"), &mut dotenv_vars);
        }
        load_dotenv_file(&cwd.join(".env"), &mut dotenv_vars);
        if let Some(root) = find_project_root(&cwd) {
            load_dotenv_file(&root.join(".env"), &mut dotenv_vars);
        }

        let get_var = |key: &str| -> Option<String> {
            env::var(key)
                .ok()
                .filter(|v| !v.trim().is_empty())
                .or_else(|| dotenv_vars.get(key).cloned().filter(|v| !v.trim().is_empty()))
        };

        let mut cfg_url = String::new();
        let mut cfg_api_key = String::new();
        let mut aliases = builtin_aliases();

        if let Some(home) = home_dir() {
            parse_tm_config_toml(
                &home.join(".config/tm/config.toml"),
                &mut cfg_url,
                &mut cfg_api_key,
                &mut aliases,
            );
        }

        let mut mode = match get_var("MCP_PROXY_MODE").as_deref() {
            Some("http") | Some("streamable-http") => ProxyMode::StreamableHttp,
            _ => ProxyMode::TmRest,
        };
        let mut cli_url: Option<String> = None;
        let mut i = 0;
        while i < cli_args.len() {
            match cli_args[i].as_str() {
                "--mode" if i + 1 < cli_args.len() => {
                    if matches!(cli_args[i + 1].as_str(), "http" | "streamable-http") {
                        mode = ProxyMode::StreamableHttp;
                    }
                    i += 1;
                }
                "--url" if i + 1 < cli_args.len() => {
                    cli_url = Some(cli_args[i + 1].clone());
                    i += 1;
                }
                _ => {}
            }
            i += 1;
        }

        let raw_url = cli_url
            .or_else(|| get_var("TM_SERVER_URL"))
            .or_else(|| get_var("TEAM_MEMORY_REMOTE_URL"))
            .or_else(|| if cfg_url.is_empty() { None } else { Some(cfg_url) })
            .unwrap_or_else(|| "http://127.0.0.1:9111".to_string());

        let api_key = get_var("TEAM_MEMORY_API_KEY")
            .unwrap_or(cfg_api_key)
            .trim()
            .to_string();

        let inferred_project = get_var("TEAM_MEMORY_PROJECT")
            .filter(|v| is_valid_project_input(v))
            .or_else(|| infer_project(&cwd, &mut aliases));

        let idle_timeout_sec = get_var("TM_MCP_IDLE_TIMEOUT_SEC")
            .and_then(|s| s.parse::<f64>().ok())
            .map(|v| if v < 0.0 { 0 } else { v as u64 })
            .unwrap_or(14400);
        let watchdog_interval_sec = get_var("TM_MCP_WATCHDOG_INTERVAL_SEC")
            .and_then(|s| s.parse::<f64>().ok())
            .map(|v| v.max(1.0) as u64)
            .unwrap_or(30);

        Self {
            mode,
            server_url: raw_url.trim_end_matches('/').to_string(),
            api_key,
            inferred_project,
            aliases,
            max_output_tokens: 4000,
            truncate_solution_at: 6250,
            idle_timeout_sec,
            watchdog_interval_sec,
        }
    }

    pub fn resolve_project(&self, input: Option<&str>) -> Option<String> {
        let raw = match input.map(str::trim).filter(|s| !s.is_empty()) {
            Some(s) if s == "*" || s.eq_ignore_ascii_case("all") => return Some(s.to_string()),
            Some(s) if !is_valid_project_input(s) => return self.inferred_project.clone(),
            Some(s) => s.to_string(),
            None => return self.inferred_project.clone(),
        };
        let lower = raw.to_ascii_lowercase();
        let norm = canonicalize_name(&raw);
        for key in [&raw, &lower, &norm] {
            if !key.is_empty() {
                if let Some(mapped) = self.aliases.get(key.as_str()) {
                    if is_valid_project_input(mapped) {
                        return Some(mapped.clone());
                    }
                }
            }
        }
        if !norm.is_empty() {
            Some(norm)
        } else {
            self.inferred_project.clone()
        }
    }
}

fn home_dir() -> Option<PathBuf> {
    env::var_os("HOME").map(PathBuf::from)
}

fn find_project_root(start: &Path) -> Option<PathBuf> {
    let mut cur = Some(start);
    while let Some(dir) = cur {
        if dir.join(".tm.toml").is_file() || dir.join(".git").exists() || dir.join("pyproject.toml").is_file() {
            return Some(dir.to_path_buf());
        }
        cur = dir.parent();
    }
    None
}

fn load_dotenv_file(path: &Path, out: &mut HashMap<String, String>) {
    let Ok(text) = fs::read_to_string(path) else { return };
    for line in text.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') {
            continue;
        }
        let body = trimmed.strip_prefix("export ").unwrap_or(trimmed);
        if let Some((k, v)) = body.split_once('=') {
            let key = k.trim();
            let mut val = v.trim();
            if (val.starts_with('"') && val.ends_with('"')) || (val.starts_with('\'') && val.ends_with('\'')) {
                val = &val[1..val.len() - 1];
            }
            if !key.is_empty() {
                out.insert(key.to_string(), val.to_string());
            }
        }
    }
}

fn builtin_aliases() -> HashMap<String, String> {
    let mut m = HashMap::new();
    for a in ["tm", "team_memory", "team-memory", "team_doc", "tm-cli", "tm-daemon"] {
        m.insert(a.to_string(), "team_memory".to_string());
    }
    m
}

fn is_generic_or_hash_project(leaf: &str) -> bool {
    let low = leaf.trim().to_ascii_lowercase();
    if low.is_empty() {
        return true;
    }
    if low.len() >= 24 && low.chars().all(|c| c.is_ascii_hexdigit()) {
        return true;
    }
    if matches!(low.as_str(), "home" | "users" | "yeshouyou") {
        return true;
    }
    if let Ok(user) = env::var("USER") {
        let u = user.trim().to_ascii_lowercase();
        if !u.is_empty() && u != "default" && u != "root" && low == u {
            return true;
        }
    }
    if let Some(home) = home_dir() {
        let parent_is_home_root = home
            .parent()
            .and_then(|p| p.file_name())
            .and_then(|n| n.to_str())
            .map(|s| s.eq_ignore_ascii_case("users") || s.eq_ignore_ascii_case("home"))
            .unwrap_or(false);
        if parent_is_home_root {
            if let Some(hname) = home.file_name().and_then(|n| n.to_str()) {
                if low == hname.to_ascii_lowercase() {
                    return true;
                }
            }
        }
    }
    false
}

pub fn is_valid_project_input(name: &str) -> bool {
    let t = name.trim();
    if t.is_empty() {
        return false;
    }
    if t == "*" || t.eq_ignore_ascii_case("all") {
        return true;
    }
    let leaf = t.rsplit(['/', '\\']).next().unwrap_or(t).trim();
    let Some(first) = leaf.chars().next() else {
        return false;
    };
    if !(first.is_ascii_alphanumeric() || first == '_') {
        return false;
    }
    if leaf.chars().any(|c| {
        matches!(
            c,
            '[' | ']' | '{' | '}' | '(' | ')' | '=' | '<' | '>' | '|' | ';' | ',' | '\'' | '"' | '`'
        )
    }) {
        return false;
    }
    !is_generic_or_hash_project(leaf)
}

pub fn canonicalize_name(name: &str) -> String {
    let mut out = String::with_capacity(name.len() + 4);
    let chars: Vec<char> = name.trim().chars().collect();
    for (idx, &ch) in chars.iter().enumerate() {
        if ch == '-' || ch == '.' || ch == ' ' || ch == '/' || ch == '\\' {
            if !out.ends_with('_') && !out.is_empty() {
                out.push('_');
            }
        } else if ch.is_ascii_uppercase() {
            if idx > 0 {
                let prev = chars[idx - 1];
                let next_lower = chars.get(idx + 1).map(|c| c.is_ascii_lowercase()).unwrap_or(false);
                if (prev.is_ascii_lowercase() || prev.is_ascii_digit())
                    || (prev.is_ascii_uppercase() && next_lower)
                {
                    if !out.ends_with('_') && !out.is_empty() {
                        out.push('_');
                    }
                }
            }
            out.push(ch.to_ascii_lowercase());
        } else if ch.is_ascii_alphanumeric() || ch == '_' {
            out.push(ch.to_ascii_lowercase());
        }
    }
    out.trim_matches('_').to_string()
}

fn strip_toml_comment(line: &str) -> &str {
    let mut in_double = false;
    let mut in_single = false;
    let mut escaped = false;
    for (idx, ch) in line.char_indices() {
        if in_double {
            if escaped {
                escaped = false;
            } else if ch == '\\' {
                escaped = true;
            } else if ch == '"' {
                in_double = false;
            }
        } else if in_single {
            if ch == '\'' {
                in_single = false;
            }
        } else {
            match ch {
                '"' => in_double = true,
                '\'' => in_single = true,
                '#' => return &line[..idx],
                _ => {}
            }
        }
    }
    line
}

fn array_bracket_balance(s: &str) -> i32 {
    let mut in_double = false;
    let mut in_single = false;
    let mut escaped = false;
    let mut depth = 0i32;
    for ch in s.chars() {
        if in_double {
            if escaped {
                escaped = false;
            } else if ch == '\\' {
                escaped = true;
            } else if ch == '"' {
                in_double = false;
            }
        } else if in_single {
            if ch == '\'' {
                in_single = false;
            }
        } else {
            match ch {
                '"' => in_double = true,
                '\'' => in_single = true,
                '[' => depth += 1,
                ']' => depth -= 1,
                _ => {}
            }
        }
    }
    depth
}

fn split_key_value(line: &str) -> Option<(&str, &str)> {
    let mut in_double = false;
    let mut in_single = false;
    let mut escaped = false;
    for (idx, ch) in line.char_indices() {
        if in_double {
            if escaped {
                escaped = false;
            } else if ch == '\\' {
                escaped = true;
            } else if ch == '"' {
                in_double = false;
            }
        } else if in_single {
            if ch == '\'' {
                in_single = false;
            }
        } else {
            match ch {
                '"' => in_double = true,
                '\'' => in_single = true,
                '=' => return Some((line[..idx].trim(), line[idx + 1..].trim())),
                _ => {}
            }
        }
    }
    None
}

fn parse_toml_string_array(val: &str) -> Vec<String> {
    let trimmed = val.trim();
    if !(trimmed.starts_with('[') && trimmed.ends_with(']') && trimmed.len() >= 2) {
        return Vec::new();
    }
    let inner = &trimmed[1..trimmed.len() - 1];
    let mut items = Vec::new();
    let mut start = 0usize;
    let mut in_double = false;
    let mut in_single = false;
    let mut escaped = false;

    for (idx, ch) in inner.char_indices() {
        if in_double {
            if escaped {
                escaped = false;
            } else if ch == '\\' {
                escaped = true;
            } else if ch == '"' {
                in_double = false;
            }
        } else if in_single {
            if ch == '\'' {
                in_single = false;
            }
        } else {
            match ch {
                '"' => in_double = true,
                '\'' => in_single = true,
                ',' => {
                    let item = unquote(inner[start..idx].trim());
                    if !item.is_empty() {
                        items.push(item);
                    }
                    start = idx + 1;
                }
                _ => {}
            }
        }
    }
    let tail = unquote(inner[start..].trim());
    if !tail.is_empty() {
        items.push(tail);
    }
    items
}

fn parse_toml_entries(text: &str) -> Vec<(String, String, String)> {
    let mut section = String::new();
    let mut entries = Vec::new();
    let mut pending: Option<(String, String, String)> = None;

    for raw_line in text.lines() {
        let line = strip_toml_comment(raw_line).trim();
        if line.is_empty() {
            continue;
        }
        if let Some((sec, key, mut acc)) = pending.take() {
            acc.push(' ');
            acc.push_str(line);
            if array_bracket_balance(&acc) <= 0 {
                entries.push((sec, key, acc));
            } else {
                pending = Some((sec, key, acc));
            }
            continue;
        }
        if line.starts_with('[') && line.ends_with(']') && split_key_value(line).is_none() {
            section = line.trim_matches(|c| c == '[' || c == ']').trim().to_string();
            continue;
        }
        let Some((raw_k, raw_v)) = split_key_value(line) else {
            continue;
        };
        let key = unquote(raw_k);
        if key.is_empty() {
            continue;
        }
        if raw_v.starts_with('[') {
            if array_bracket_balance(raw_v) > 0 {
                pending = Some((section.clone(), key, raw_v.to_string()));
            } else {
                entries.push((section.clone(), key, raw_v.to_string()));
            }
        } else {
            entries.push((section.clone(), key, raw_v.to_string()));
        }
    }
    entries
}

fn parse_tm_config_toml(
    path: &Path,
    url_out: &mut String,
    key_out: &mut String,
    aliases: &mut HashMap<String, String>,
) {
    let Ok(text) = fs::read_to_string(path) else { return };
    parse_tm_config_toml_str(&text, url_out, key_out, aliases);
}

fn parse_tm_config_toml_str(
    text: &str,
    url_out: &mut String,
    key_out: &mut String,
    aliases: &mut HashMap<String, String>,
) {
    for (section, key, val) in parse_toml_entries(text) {
        if section == "server" {
            if key == "url" && url_out.is_empty() {
                *url_out = unquote(&val);
            } else if key == "api_key" && key_out.is_empty() {
                *key_out = unquote(&val);
            }
        } else if section == "project_aliases" {
            if val.starts_with('[') {
                let canon = canonicalize_name(&key);
                if !canon.is_empty() && val.ends_with(']') {
                    for a in parse_toml_string_array(&val) {
                        if !a.is_empty() && is_valid_project_input(&a) {
                            aliases.insert(a.to_ascii_lowercase(), canon.clone());
                            let a_canon = canonicalize_name(&a);
                            if !a_canon.is_empty() {
                                aliases.insert(a_canon, canon.clone());
                            }
                        }
                    }
                }
            } else {
                let unquoted = unquote(&val);
                if is_valid_project_input(&unquoted) && is_valid_project_input(&key) {
                    let canon = canonicalize_name(&unquoted);
                    if !canon.is_empty() && !key.is_empty() {
                        aliases.insert(key.to_ascii_lowercase(), canon.clone());
                        let k_canon = canonicalize_name(&key);
                        if !k_canon.is_empty() {
                            aliases.insert(k_canon, canon);
                        }
                    }
                }
            }
        }
    }
}

fn parse_dot_tm_toml_str(text: &str) -> (Option<String>, Vec<String>) {
    let mut name_found: Option<String> = None;
    let mut local_aliases: Vec<String> = Vec::new();
    for (section, k, v) in parse_toml_entries(text) {
        if section == "project" {
            if k == "name" {
                let raw = unquote(&v);
                if is_valid_project_input(&raw) {
                    let n = canonicalize_name(&raw);
                    if !n.is_empty() {
                        name_found = Some(n);
                    }
                }
            } else if k == "aliases" && v.starts_with('[') && v.ends_with(']') {
                for a in parse_toml_string_array(&v) {
                    if !a.is_empty() && is_valid_project_input(&a) {
                        local_aliases.push(a);
                    }
                }
            }
        }
    }
    (name_found, local_aliases)
}

fn infer_project(cwd: &Path, aliases: &mut HashMap<String, String>) -> Option<String> {
    let root = find_project_root(cwd).unwrap_or_else(|| cwd.to_path_buf());
    let tm_toml = root.join(".tm.toml");
    if let Ok(text) = fs::read_to_string(&tm_toml) {
        let (name_found, local_aliases) = parse_dot_tm_toml_str(&text);
        if let Some(canon) = name_found {
            for a in local_aliases {
                aliases.insert(a.to_ascii_lowercase(), canon.clone());
                let a_canon = canonicalize_name(&a);
                if !a_canon.is_empty() {
                    aliases.insert(a_canon, canon.clone());
                }
            }
            return Some(canon);
        }
    }
    let base = root.file_name()?.to_str()?;
    if !is_valid_project_input(base) {
        return None;
    }
    let canon = canonicalize_name(base);
    if canon.is_empty() { None } else { Some(canon) }
}

fn unquote(s: &str) -> String {
    let t = s.trim();
    if t.len() >= 2 && t.starts_with('"') && t.ends_with('"') {
        let inner = &t[1..t.len() - 1];
        let mut out = String::with_capacity(inner.len());
        let mut chars = inner.chars();
        while let Some(ch) = chars.next() {
            if ch == '\\' {
                if let Some(nxt) = chars.next() {
                    match nxt {
                        'n' => out.push('\n'),
                        'r' => out.push('\r'),
                        't' => out.push('\t'),
                        '"' => out.push('"'),
                        '\\' => out.push('\\'),
                        other => {
                            out.push('\\');
                            out.push(other);
                        }
                    }
                }
            } else {
                out.push(ch);
            }
        }
        out
    } else if t.len() >= 2 && t.starts_with('\'') && t.ends_with('\'') {
        t[1..t.len() - 1].to_string()
    } else {
        t.to_string()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_canonicalize_name() {
        assert_eq!(canonicalize_name("team-memory"), "team_memory");
        assert_eq!(canonicalize_name("PhonePilotMCP"), "phone_pilot_mcp");
        assert_eq!(canonicalize_name("my.service-v2"), "my_service_v2");
        assert_eq!(canonicalize_name("["), "");
        assert_eq!(canonicalize_name("[]"), "");
    }

    #[test]
    fn test_resolve_project_aliases_and_wildcards() {
        let cfg = Config {
            mode: ProxyMode::TmRest,
            server_url: "http://127.0.0.1:9111".to_string(),
            api_key: "k".to_string(),
            inferred_project: Some("sample_repo".to_string()),
            aliases: builtin_aliases(),
            max_output_tokens: 4000,
            truncate_solution_at: 6250,
            idle_timeout_sec: 3600,
            watchdog_interval_sec: 30,
        };
        assert_eq!(cfg.resolve_project(None).as_deref(), Some("sample_repo"));
        assert_eq!(cfg.resolve_project(Some("team_doc")).as_deref(), Some("team_memory"));
        assert_eq!(cfg.resolve_project(Some("*")).as_deref(), Some("*"));
        assert_eq!(cfg.resolve_project(Some("My-App")).as_deref(), Some("my_app"));
        assert_eq!(cfg.resolve_project(Some("[")).as_deref(), Some("sample_repo"));
        assert_eq!(cfg.resolve_project(Some("[]")).as_deref(), Some("sample_repo"));
        assert_eq!(
            cfg.resolve_project(Some("46ae3e8b90d5fe0643b283e8722c9306")).as_deref(),
            Some("sample_repo")
        );
        assert_eq!(cfg.resolve_project(Some("home")).as_deref(), Some("sample_repo"));
        assert_eq!(cfg.resolve_project(Some("yeshouyou")).as_deref(), Some("sample_repo"));
        assert!(!is_valid_project_input("46ae3e8b90d5fe0643b283e8722c9306"));
        assert!(!is_valid_project_input("home"));
        assert!(!is_valid_project_input("users"));
        assert!(!is_valid_project_input("yeshouyou"));
        assert!(is_valid_project_input("agent_common"));
    }

    #[test]
    fn test_parse_multiline_toml_arrays_comments_and_quotes() {
        let toml_src = r#"
[server]
url = "http://localhost:9111#main" # inline comment after hash-bearing URL
api_key = 'secret#key=1' # single-quoted key with # and =

[project_aliases]
tool_runner = [
    "tr", # short alias
    "tool_runner",
    "tool-runner",
]
mobile-sdk-android = [
    "mobile-sdk-android",
    "mobile_sdk_android",
    "mobile_android",
]
"quoted-sdk" = ["q-sdk", 'q_sdk']
legacy_alias = "core-backend" # scalar alias syntax
unclosed_broken = [
    "orphan_item"
"#;
        let mut url = String::new();
        let mut key = String::new();
        let mut aliases = builtin_aliases();
        parse_tm_config_toml_str(toml_src, &mut url, &mut key, &mut aliases);

        assert_eq!(url, "http://localhost:9111#main");
        assert_eq!(key, "secret#key=1");
        assert_eq!(aliases.get("tr").map(String::as_str), Some("tool_runner"));
        assert_eq!(aliases.get("tool-runner").map(String::as_str), Some("tool_runner"));
        assert_eq!(
            aliases.get("mobile-sdk-android").map(String::as_str),
            Some("mobile_sdk_android")
        );
        assert_eq!(
            aliases.get("mobile_android").map(String::as_str),
            Some("mobile_sdk_android")
        );
        assert_eq!(aliases.get("q-sdk").map(String::as_str), Some("quoted_sdk"));
        assert_eq!(aliases.get("q_sdk").map(String::as_str), Some("quoted_sdk"));
        assert_eq!(
            aliases.get("legacy_alias").map(String::as_str),
            Some("core_backend")
        );
        // Must NEVER map any key to "["
        assert!(!aliases.values().any(|v| v == "["));
        assert!(!aliases.contains_key("unclosed_broken"));
    }

    #[test]
    fn test_parse_dot_tm_toml_multiline_aliases() {
        let dot_tm = r#"
[project]
name = "sample-hub" # main repo slug
aliases = [
    "old-hub", # legacy repo name
    "sample_hub_v1",
]
"#;
        let (name, aliases) = parse_dot_tm_toml_str(dot_tm);
        assert_eq!(name.as_deref(), Some("sample_hub"));
        assert_eq!(aliases, vec!["old-hub".to_string(), "sample_hub_v1".to_string()]);
    }
}
