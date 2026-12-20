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
            Some(s) => s.to_string(),
            None => return self.inferred_project.clone(),
        };
        let lower = raw.to_ascii_lowercase();
        let norm = canonicalize_name(&raw);
        for key in [&raw, &lower, &norm] {
            if let Some(mapped) = self.aliases.get(key.as_str()) {
                return Some(mapped.clone());
            }
        }
        if !norm.is_empty() {
            Some(norm)
        } else {
            Some(raw)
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

pub fn canonicalize_name(name: &str) -> String {
    let mut out = String::with_capacity(name.len() + 4);
    let chars: Vec<char> = name.trim().chars().collect();
    for (idx, &ch) in chars.iter().enumerate() {
        if ch == '-' || ch == '.' || ch == ' ' || ch == '/' {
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
        } else {
            out.push(ch.to_ascii_lowercase());
        }
    }
    out.trim_matches('_').to_string()
}

fn parse_tm_config_toml(
    path: &Path,
    url_out: &mut String,
    key_out: &mut String,
    aliases: &mut HashMap<String, String>,
) {
    let Ok(text) = fs::read_to_string(path) else { return };
    let mut section = String::new();
    for raw_line in text.lines() {
        let line = raw_line.split('#').next().unwrap_or("").trim();
        if line.is_empty() {
            continue;
        }
        if line.starts_with('[') && line.ends_with(']') {
            section = line[1..line.len() - 1].trim().to_string();
            continue;
        }
        let Some((k, v)) = line.split_once('=') else { continue };
        let key = unquote(k.trim());
        let val = v.trim();
        if section == "server" {
            if key == "url" && url_out.is_empty() {
                *url_out = unquote(val);
            } else if key == "api_key" && key_out.is_empty() {
                *key_out = unquote(val);
            }
        } else if section == "project_aliases" {
            if val.starts_with('[') && val.ends_with(']') {
                let canon = canonicalize_name(&key);
                for item in val[1..val.len() - 1].split(',') {
                    let a = unquote(item.trim());
                    if !a.is_empty() && !canon.is_empty() {
                        aliases.insert(a.to_ascii_lowercase(), canon.clone());
                        aliases.insert(canonicalize_name(&a), canon.clone());
                    }
                }
            } else {
                let canon = canonicalize_name(&unquote(val));
                if !canon.is_empty() && !key.is_empty() {
                    aliases.insert(key.to_ascii_lowercase(), canon.clone());
                    aliases.insert(canonicalize_name(&key), canon);
                }
            }
        }
    }
}

fn infer_project(cwd: &Path, aliases: &mut HashMap<String, String>) -> Option<String> {
    let root = find_project_root(cwd).unwrap_or_else(|| cwd.to_path_buf());
    let tm_toml = root.join(".tm.toml");
    if let Ok(text) = fs::read_to_string(&tm_toml) {
        let mut section = "";
        let mut name_found: Option<String> = None;
        let mut local_aliases: Vec<String> = Vec::new();
        for raw_line in text.lines() {
            let line = raw_line.split('#').next().unwrap_or("").trim();
            if line.starts_with('[') && line.ends_with(']') {
                section = &line[1..line.len() - 1];
                continue;
            }
            if section.trim() == "project" {
                if let Some((k, v)) = line.split_once('=') {
                    let k = k.trim();
                    let v = v.trim();
                    if k == "name" {
                        let n = canonicalize_name(&unquote(v));
                        if !n.is_empty() {
                            name_found = Some(n);
                        }
                    } else if k == "aliases" && v.starts_with('[') && v.ends_with(']') {
                        for item in v[1..v.len() - 1].split(',') {
                            let a = unquote(item.trim());
                            if !a.is_empty() {
                                local_aliases.push(a);
                            }
                        }
                    }
                }
            }
        }
        if let Some(canon) = name_found {
            for a in local_aliases {
                aliases.insert(a.to_ascii_lowercase(), canon.clone());
                aliases.insert(canonicalize_name(&a), canon.clone());
            }
            return Some(canon);
        }
    }
    let base = root.file_name()?.to_str()?;
    let canon = canonicalize_name(base);
    if canon.is_empty() { None } else { Some(canon) }
}

fn unquote(s: &str) -> String {
    let t = s.trim();
    if (t.starts_with('"') && t.ends_with('"')) || (t.starts_with('\'') && t.ends_with('\'')) {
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
    }
}
