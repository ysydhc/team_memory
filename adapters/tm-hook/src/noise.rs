const AUTOMATED_OBSERVER_PREFIXES: &[&str] = &[
    "你是 agent observatory 的执行轨迹分析员",
    "you are an agent observatory trajectory analyst",
    "generate a concise, specific task title",
    "【paseo-hub-v1 |",
    "[paseo-hub-v1 |",
];

const COMMAND_PREFIXES: &[&str] = &[
    "/memory_archive",
    "/memory-archive",
    "/memory_experience",
    "/memory-experience",
    "/memory_save",
    "/memory_feedback",
    "/more_work",
    "/more-work",
    "/brainstorming",
    "/review",
    "/init",
    "/help",
    "/clear",
    "/compact",
    "/goal",
    "/plan",
    "/boost",
    "/learn",
    "/swarm",
    "/schedule",
    "/grill-me",
    "/teamwork",
    "/loop",
    "/simplify",
    "/security-review",
    "/feature-design-doc",
    "/reset",
    "/restart",
    "/exit",
    "/quit",
];

const SYSTEM_PROMPT_PREFIXES: &[&str] = &[
    "review the conversation above and update the skill library",
    "review the conversation above and consider saving to memory",
    "review the conversation above and consider",
    "review the conversation above and update",
    "review the conversation and consider",
    "review the conversation and update",
    "the current conversation does not require",
    "you can only call memory and skill management",
    "protected skills (do not edit these):",
    "nothing to save",
    "[note: model was just switched",
    "[工作区锁定:",
    "comments on artifact uri:",
    "the following is the codex agent history",
    "the following is a summary of the conversation history",
    "<context_summary>",
    "[genui] your last reply has",
    "auth token:",
    "eyj0exaioijkv1qilcjalgc",
    "traceback (most recent call last):",
    "fast-syntax-check failed on ",
    "diff --git ",
    "当前所有工具调用均被",
    "ios clang syntax check failed",
    "============================= test session starts",
];

const CONFIRMATION_WORDS: &[&str] = &[
    "好", "好的", "好的继续", "继续", "继续吧", "继续下一个", "下一个", "接着来",
    "可以", "行", "行吧", "行了", "可以继续", "没问题", "收到", "好的收到", "收到好的",
    "好的好的", "确认", "同意", "明白", "明白了", "知道", "知道了", "了解",
    "开始", "开始吧", "干吧", "执行", "pass", "ok", "okay", "yes", "y", "no",
    "go", "proceed", "continue", "next", "done", "ack", "k", "确定", "是的", "对", "对的",
    "不", "不是", "不用", "gotit", "下一步", "重试", "retry", "算了", "等等", "稍等",
];

const SHELL_STARTS: &[&str] = &[
    "cd ", "git ", "make ", "docker ", "npm ", "pnpm ", "yarn ",
    "cargo ", "python ", "pytest ", "brew ", "curl ", "ssh ", "ls ", "cat ",
];

const QUESTION_MARKERS: &[&str] = &["?", "？", "为什么", "怎么", "如何", "怎样", "请问"];

pub fn strip_leading_wrapper_tags(text: &str) -> &str {
    let mut s = text.trim();
    loop {
        let lower = s.to_ascii_lowercase();
        let mut matched = false;
        for tag in ["<user_request", "</user_request", "<system_message", "</system_message", "<additional_metadata", "</additional_metadata"] {
            if lower.starts_with(tag) {
                if let Some(gt) = s.find('>') {
                    s = s[gt + 1..].trim_start();
                    matched = true;
                    break;
                }
            }
        }
        if !matched {
            break;
        }
    }
    s
}

pub fn clean_antigravity_user_input(raw: &str) -> String {
    if raw.is_empty() {
        return String::new();
    }
    if let Some(start) = raw.find("<USER_REQUEST>") {
        let after = &raw[start + "<USER_REQUEST>".len()..];
        if let Some(end) = after.find("</USER_REQUEST>") {
            let extracted = after[..end].trim();
            if !extracted.is_empty() {
                return extracted.to_string();
            }
        }
    }
    let mut s = raw.to_string();
    for tag in ["ADDITIONAL_METADATA", "CONTEXT_SUMMARY"] {
        let open = format!("<{}>", tag);
        let close = format!("</{}>", tag);
        while let Some(a) = s.find(&open) {
            if let Some(b_rel) = s[a..].find(&close) {
                let b = a + b_rel + close.len();
                s.replace_range(a..b, "");
            } else {
                s.truncate(a);
                break;
            }
        }
        let open_prefix = format!("<{}", tag);
        if let Some(a) = s.find(&open_prefix) {
            s.truncate(a);
        }
    }
    s.trim().to_string()
}

pub fn is_automated_observer_prompt(text: &str) -> bool {
    let mut s = strip_leading_wrapper_tags(text).to_string();
    for tag in ["<USER_REQUEST>", "</USER_REQUEST>", "<user_request>", "</user_request>"] {
        s = s.replace(tag, "");
    }
    let cleaned = s
        .trim_start_matches(|c: char| matches!(c, '#' | '*' | '`' | '>' | ' ' | '\t' | '\r' | '\n'))
        .to_lowercase();
    if cleaned.is_empty() {
        return false;
    }
    AUTOMATED_OBSERVER_PREFIXES
        .iter()
        .any(|p| cleaned.starts_with(p))
}

fn is_bare_project_or_ticket(s: &str) -> bool {
    if !(s.contains('_') || s.contains('-')) {
        return false;
    }
    let parts: Vec<&str> = s.split_whitespace().collect();
    if parts.is_empty() || parts.len() > 2 {
        return false;
    }
    parts.iter().all(|part| {
        let mut chars = part.chars();
        match chars.next() {
            Some(c) if c.is_ascii_alphabetic() => {}
            _ => return false,
        }
        part.len() >= 2
            && part.len() <= 38
            && part
                .chars()
                .all(|c| c.is_ascii_alphanumeric() || c == '_' || c == '-')
    })
}

fn is_pytest_session_header(s: &str) -> bool {
    let trimmed = s.trim_start_matches('=');
    let eq_count = s.len() - trimmed.len();
    eq_count >= 3 && trimmed.trim_start().to_ascii_lowercase().starts_with("test session starts")
}

fn is_meta_session_query(s: &str) -> bool {
    if s.chars().count() > 60 {
        return false;
    }
    let prefixes = ["本会话", "当前会话", "这次会话", "本次会话"];
    let suffixes = ["做了什么", "还有哪些", "还要哪些", "有哪些", "未完成", "完成了什么", "工作总结", "总结"];
    for p in prefixes {
        if let Some(rest) = s.strip_prefix(p) {
            if suffixes.iter().any(|suf| rest.starts_with(suf)) {
                return true;
            }
        }
    }
    false
}

pub fn is_noise_prompt(prompt: &str) -> bool {
    if prompt.is_empty() {
        return true;
    }
    let mut cleaned = prompt.to_string();
    for tag in ["<USER_REQUEST>", "</USER_REQUEST>", "<user_request>", "</user_request>"] {
        cleaned = cleaned.replace(tag, "");
    }
    let cleaned = cleaned.trim();
    if cleaned.is_empty() || cleaned.chars().count() <= 3 {
        return true;
    }

    let norm: String = cleaned
        .chars()
        .filter(|c| {
            !c.is_whitespace()
                && !matches!(
                    c,
                    '.' | ',' | '!' | '?' | ';' | ':' | '，' | '。' | '！' | '？' | '；' | '：'
                        | '、' | '~' | '_' | '`' | '-' | '(' | ')' | '[' | ']'
                )
        })
        .flat_map(|c| c.to_lowercase())
        .collect();
    if norm.is_empty() || CONFIRMATION_WORDS.contains(&norm.as_str()) {
        return true;
    }

    let lower = cleaned.to_lowercase();
    if COMMAND_PREFIXES.iter().any(|p| lower.starts_with(p)) {
        return true;
    }
    if SYSTEM_PROMPT_PREFIXES.iter().any(|p| lower.starts_with(p))
        || is_automated_observer_prompt(cleaned)
    {
        return true;
    }
    if is_pytest_session_header(cleaned) || is_meta_session_query(cleaned) {
        return true;
    }
    if is_bare_project_or_ticket(cleaned) {
        return true;
    }

    // Pure single path / URL token
    if !cleaned.contains(' ')
        && cleaned.len() < 300
        && (cleaned.starts_with('/') || cleaned.starts_with("file://"))
    {
        return true;
    }

    if SHELL_STARTS.iter().any(|p| cleaned.starts_with(p))
        && !QUESTION_MARKERS.iter().any(|q| cleaned.contains(q))
    {
        return true;
    }

    // Very long raw log / prompt dumps
    let char_len = cleaned.chars().count();
    if char_len > 500
        || (char_len > 300
            && (cleaned.contains('\n')
                || cleaned.contains("工作目录:")
                || cleaned.contains("Traceback")
                || cleaned.contains("fast-syntax-check")
                || cleaned.contains("test session starts")))
    {
        return true;
    }

    false
}
