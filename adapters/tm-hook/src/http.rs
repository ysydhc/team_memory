use std::io::{BufRead, BufReader, Read, Write};
use std::net::{TcpStream, ToSocketAddrs};
use std::process::Command;
use std::time::Duration;

#[derive(Debug)]
pub enum HttpError {
    Connect(String),
    Other(String),
}

pub struct HttpResponse {
    pub status: u16,
    pub body: String,
}

pub fn daemon_base_url() -> String {
    std::env::var("TM_DAEMON_URL")
        .ok()
        .map(|s| s.trim().trim_end_matches('/').to_string())
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| "http://127.0.0.1:3901".to_string())
}

pub fn default_hook_timeout_ms(hook_name: &str) -> u64 {
    let is_interactive = matches!(hook_name, "before_prompt" | "session_start");
    let (env_key, default_secs) = if is_interactive {
        ("TM_HOOK_INTERACTIVE_TIMEOUT", 4.0_f64)
    } else {
        ("TM_HOOK_ASYNC_TIMEOUT", 10.0_f64)
    };
    let secs = std::env::var(env_key)
        .ok()
        .and_then(|s| s.trim().parse::<f64>().ok())
        .filter(|v| *v > 0.05 && v.is_finite())
        .unwrap_or(default_secs);
    (secs * 1000.0).round() as u64
}

pub fn post_hook(hook_name: &str, payload: &serde_json::Value) -> Result<HttpResponse, HttpError> {
    let timeout = Duration::from_millis(default_hook_timeout_ms(hook_name));
    post_hook_with_timeout(hook_name, payload, timeout)
}

pub fn post_hook_fire_and_forget(hook_name: &str, payload: &serde_json::Value, timeout_ms: u64) {
    let _ = post_hook_with_timeout(hook_name, payload, Duration::from_millis(timeout_ms));
}

pub fn post_hook_with_timeout(
    hook_name: &str,
    payload: &serde_json::Value,
    timeout: Duration,
) -> Result<HttpResponse, HttpError> {
    let base_url = daemon_base_url();
    let path = if hook_name.starts_with('/') {
        hook_name.to_string()
    } else {
        format!("/hooks/{}", hook_name)
    };
    let body_bytes = serde_json::to_vec(payload).map_err(|e| HttpError::Other(e.to_string()))?;

    let (scheme, rest) = if let Some(r) = base_url.strip_prefix("https://") {
        ("https", r)
    } else if let Some(r) = base_url.strip_prefix("http://") {
        ("http", r)
    } else {
        ("http", base_url.as_str())
    };
    let (authority, base_path) = match rest.find('/') {
        Some(idx) => (&rest[..idx], rest[idx..].trim_end_matches('/')),
        None => (rest, ""),
    };
    let default_port = if scheme == "https" { 443 } else { 80 };
    let (host, port) = parse_host_port(authority, default_port);
    let full_path = format!("{}{}", base_path, path);

    if scheme == "https" {
        return post_via_curl(&format!("{}{}", base_url, path), &body_bytes, timeout);
    }

    let addr_str = format!("{}:{}", host, port);
    let mut addrs: Vec<_> = addr_str
        .to_socket_addrs()
        .map_err(|e| HttpError::Connect(e.to_string()))?
        .collect();
    if addrs.is_empty() {
        return Err(HttpError::Connect(format!("no address for {}", addr_str)));
    }
    if host.eq_ignore_ascii_case("localhost") {
        addrs.sort_by_key(|a| if a.is_ipv4() { 0 } else { 1 });
    }

    // Fast connect timeout so offline daemon never stalls interactive hooks
    let connect_timeout = timeout.min(Duration::from_millis(800));
    let mut connected = None;
    let mut last_err = String::new();
    for addr in addrs {
        match TcpStream::connect_timeout(&addr, connect_timeout) {
            Ok(s) => {
                connected = Some(s);
                break;
            }
            Err(e) => last_err = e.to_string(),
        }
    }
    let stream = connected.ok_or(HttpError::Connect(last_err))?;
    let _ = stream.set_nodelay(true);
    let _ = stream.set_read_timeout(Some(timeout));
    let _ = stream.set_write_timeout(Some(timeout));

    let host_hdr = if port == 80 {
        host.clone()
    } else {
        format!("{}:{}", host, port)
    };

    let mut req = String::with_capacity(256);
    req.push_str(&format!("POST {} HTTP/1.1\r\n", full_path));
    req.push_str(&format!("Host: {}\r\n", host_hdr));
    req.push_str("Connection: close\r\n");
    req.push_str("User-Agent: tm-hook/0.1.0\r\n");
    req.push_str("Accept: application/json\r\n");
    req.push_str("Content-Type: application/json\r\n");
    req.push_str(&format!("Content-Length: {}\r\n\r\n", body_bytes.len()));

    let mut writer = stream
        .try_clone()
        .map_err(|e| HttpError::Other(e.to_string()))?;
    writer
        .write_all(req.as_bytes())
        .and_then(|_| writer.write_all(&body_bytes))
        .and_then(|_| writer.flush())
        .map_err(|e| HttpError::Other(e.to_string()))?;
    drop(writer);

    let mut reader = BufReader::with_capacity(8 * 1024, stream);
    let mut status_line = String::new();
    let n = reader
        .read_line(&mut status_line)
        .map_err(|e| HttpError::Other(e.to_string()))?;
    if n == 0 {
        return Err(HttpError::Other("empty HTTP response".to_string()));
    }
    let status = status_line
        .split_whitespace()
        .nth(1)
        .and_then(|s| s.parse::<u16>().ok())
        .unwrap_or(0);

    let mut content_len: Option<usize> = None;
    let mut chunked = false;
    loop {
        let mut line = String::new();
        let bytes = reader
            .read_line(&mut line)
            .map_err(|e| HttpError::Other(e.to_string()))?;
        if bytes == 0 || line == "\r\n" || line == "\n" {
            break;
        }
        if let Some((k, v)) = line.split_once(':') {
            let kl = k.trim().to_ascii_lowercase();
            let val = v.trim();
            if kl == "content-length" {
                content_len = val.parse::<usize>().ok();
            } else if kl == "transfer-encoding" && val.to_ascii_lowercase().contains("chunked") {
                chunked = true;
            }
        }
    }

    let body_vec = if status == 204 || status == 304 {
        Vec::new()
    } else if chunked {
        read_chunked_body(&mut reader)?
    } else if let Some(len) = content_len {
        let mut buf = vec![0u8; len];
        reader
            .read_exact(&mut buf)
            .map_err(|e| HttpError::Other(e.to_string()))?;
        buf
    } else {
        let mut buf = Vec::new();
        reader
            .read_to_end(&mut buf)
            .map_err(|e| HttpError::Other(e.to_string()))?;
        buf
    };

    Ok(HttpResponse {
        status,
        body: String::from_utf8_lossy(&body_vec).into_owned(),
    })
}

fn post_via_curl(url: &str, body: &[u8], timeout: Duration) -> Result<HttpResponse, HttpError> {
    let max_time = format!("{:.2}", timeout.as_secs_f64().max(0.2));
    let mut cmd = Command::new("/usr/bin/curl");
    cmd.args([
        "-sS",
        "-X",
        "POST",
        "--max-time",
        &max_time,
        "-H",
        "Accept: application/json",
        "-H",
        "Content-Type: application/json",
        "--data-binary",
        "@-",
        "-w",
        "\n__HTTP_STATUS__:%{http_code}",
        url,
    ]);
    let mut child = cmd
        .stdin(std::process::Stdio::piped())
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::piped())
        .spawn()
        .map_err(|e| HttpError::Other(e.to_string()))?;
    if let Some(mut stdin) = child.stdin.take() {
        let _ = stdin.write_all(body);
    }
    let out = child
        .wait_with_output()
        .map_err(|e| HttpError::Other(e.to_string()))?;
    if !out.status.success() {
        return Err(HttpError::Connect(
            String::from_utf8_lossy(&out.stderr).trim().to_string(),
        ));
    }
    let marker = b"\n__HTTP_STATUS__:";
    if let Some(pos) = out.stdout.windows(marker.len()).rposition(|w| w == marker) {
        let status = String::from_utf8_lossy(&out.stdout[pos + marker.len()..])
            .trim()
            .parse::<u16>()
            .unwrap_or(200);
        return Ok(HttpResponse {
            status,
            body: String::from_utf8_lossy(&out.stdout[..pos]).into_owned(),
        });
    }
    Ok(HttpResponse {
        status: 200,
        body: String::from_utf8_lossy(&out.stdout).into_owned(),
    })
}

fn read_chunked_body<R: BufRead>(reader: &mut R) -> Result<Vec<u8>, HttpError> {
    let mut out = Vec::new();
    loop {
        let mut size_line = String::new();
        reader
            .read_line(&mut size_line)
            .map_err(|e| HttpError::Other(e.to_string()))?;
        let hex_part = size_line.split(';').next().unwrap_or("").trim();
        let size = usize::from_str_radix(hex_part, 16)
            .map_err(|_| HttpError::Other(format!("invalid chunk size: {}", hex_part)))?;
        if size == 0 {
            let mut trailer = String::new();
            let _ = reader.read_line(&mut trailer);
            break;
        }
        let cur = out.len();
        out.resize(cur + size, 0);
        reader
            .read_exact(&mut out[cur..])
            .map_err(|e| HttpError::Other(e.to_string()))?;
        let mut crlf = [0u8; 2];
        reader
            .read_exact(&mut crlf)
            .map_err(|e| HttpError::Other(e.to_string()))?;
    }
    Ok(out)
}

fn parse_host_port(authority: &str, default_port: u16) -> (String, u16) {
    if authority.starts_with('[') {
        if let Some(end) = authority.find(']') {
            let host = &authority[1..end];
            let port = authority[end + 1..]
                .strip_prefix(':')
                .and_then(|p| p.parse::<u16>().ok())
                .unwrap_or(default_port);
            return (host.to_string(), port);
        }
    }
    if let Some((h, p)) = authority.rsplit_once(':') {
        if let Ok(port) = p.parse::<u16>() {
            return (h.to_string(), port);
        }
    }
    (authority.to_string(), default_port)
}
