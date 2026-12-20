use std::io::{BufRead, BufReader, Read, Write};
use std::net::{TcpStream, ToSocketAddrs};
use std::process::Command;
use std::time::Duration;

pub struct HttpResponse {
    pub status: u16,
    pub content_type: String,
    pub body: Vec<u8>,
}

pub struct HttpClient {
    scheme: String,
    host: String,
    port: u16,
    base_path: String,
    api_key: String,
    timeout: Duration,
    conn: Option<BufReader<TcpStream>>,
    pub mcp_session_id: Option<String>,
}

impl HttpClient {
    pub fn new(base_url: &str, api_key: String, timeout_secs: u64) -> Self {
        let (scheme, rest) = if let Some(r) = base_url.strip_prefix("https://") {
            ("https".to_string(), r)
        } else if let Some(r) = base_url.strip_prefix("http://") {
            ("http".to_string(), r)
        } else {
            ("http".to_string(), base_url)
        };
        let (authority, path_part) = match rest.find('/') {
            Some(idx) => (&rest[..idx], &rest[idx..]),
            None => (rest, ""),
        };
        let default_port = if scheme == "https" { 443 } else { 80 };
        let (host, port) = parse_host_port(authority, default_port);
        Self {
            scheme,
            host,
            port,
            base_path: path_part.trim_end_matches('/').to_string(),
            api_key,
            timeout: Duration::from_secs(timeout_secs),
            conn: None,
            mcp_session_id: None,
        }
    }

    pub fn request(
        &mut self,
        method: &str,
        path_and_query: &str,
        body: Option<&[u8]>,
        accept_sse: bool,
    ) -> Result<HttpResponse, String> {
        let full_path = if path_and_query.is_empty() {
            if self.base_path.is_empty() {
                "/".to_string()
            } else {
                self.base_path.clone()
            }
        } else if path_and_query.starts_with('/') {
            format!("{}{}", self.base_path, path_and_query)
        } else {
            format!("{}/{}", self.base_path, path_and_query)
        };

        if self.scheme == "https" {
            return self.request_via_curl(method, &full_path, body, accept_sse);
        }

        // First attempt on cached keep-alive socket (if any); retry once on stale socket EOF/reset
        if self.conn.is_some() {
            match self.send_once(method, &full_path, body, accept_sse) {
                Ok(resp) => return Ok(resp),
                Err(_) => {
                    self.conn = None;
                }
            }
        }
        self.send_once(method, &full_path, body, accept_sse)
    }

    fn ensure_connected(&mut self) -> Result<(), String> {
        if self.conn.is_some() {
            return Ok(());
        }
        let addr_str = format!("{}:{}", self.host, self.port);
        let mut addrs: Vec<_> = addr_str
            .to_socket_addrs()
            .map_err(|e| format!("DNS/addr error for {}: {}", addr_str, e))?
            .collect();
        if addrs.is_empty() {
            return Err(format!("No socket address resolved for {}", addr_str));
        }
        // Prefer IPv4 first on localhost to avoid wasted [::1] SYN->RST when service binds 127.0.0.1
        if self.host.eq_ignore_ascii_case("localhost") {
            addrs.sort_by_key(|a| if a.is_ipv4() { 0 } else { 1 });
        }
        let mut last_err = String::new();
        let mut connected = None;
        for addr in addrs {
            match TcpStream::connect_timeout(&addr, Duration::from_secs(5)) {
                Ok(s) => {
                    connected = Some(s);
                    break;
                }
                Err(e) => last_err = format!("Connect failed to {}: {}", addr, e),
            }
        }
        let stream = connected.ok_or(last_err)?;
        let _ = stream.set_nodelay(true);
        let _ = stream.set_read_timeout(Some(self.timeout));
        let _ = stream.set_write_timeout(Some(self.timeout));
        self.conn = Some(BufReader::with_capacity(16 * 1024, stream));
        Ok(())
    }

    fn send_once(
        &mut self,
        method: &str,
        full_path: &str,
        body: Option<&[u8]>,
        accept_sse: bool,
    ) -> Result<HttpResponse, String> {
        self.ensure_connected()?;
        let payload = body.unwrap_or(&[]);
        let host_hdr = if (self.scheme == "http" && self.port == 80)
            || (self.scheme == "https" && self.port == 443)
        {
            self.host.clone()
        } else {
            format!("{}:{}", self.host, self.port)
        };

        let mut req = String::with_capacity(384);
        req.push_str(&format!("{} {} HTTP/1.1\r\n", method, full_path));
        req.push_str(&format!("Host: {}\r\n", host_hdr));
        req.push_str("Connection: keep-alive\r\n");
        req.push_str("User-Agent: tm-mcp-stdio/0.1.0\r\n");
        if accept_sse {
            req.push_str("Accept: application/json, text/event-stream\r\n");
        } else {
            req.push_str("Accept: application/json\r\n");
        }
        if !self.api_key.is_empty() {
            req.push_str(&format!("Authorization: Bearer {}\r\n", self.api_key));
        }
        if let Some(ref sid) = self.mcp_session_id {
            req.push_str(&format!("Mcp-Session-Id: {}\r\n", sid));
        }
        if body.is_some() {
            req.push_str("Content-Type: application/json\r\n");
            req.push_str(&format!("Content-Length: {}\r\n", payload.len()));
        } else {
            req.push_str("Content-Length: 0\r\n");
        }
        req.push_str("\r\n");

        {
            let reader = self.conn.as_mut().unwrap();
            let stream = reader.get_mut();
            stream
                .write_all(req.as_bytes())
                .and_then(|_| {
                    if !payload.is_empty() {
                        stream.write_all(payload)
                    } else {
                        Ok(())
                    }
                })
                .and_then(|_| stream.flush())
                .map_err(|e| format!("HTTP write failed: {}", e))?;
        }

        let reader = self.conn.as_mut().unwrap();
        let mut status_line = String::new();
        let n = reader
            .read_line(&mut status_line)
            .map_err(|e| format!("HTTP status read failed: {}", e))?;
        if n == 0 {
            self.conn = None;
            return Err("Server closed keep-alive connection".to_string());
        }

        let status = status_line
            .split_whitespace()
            .nth(1)
            .and_then(|s| s.parse::<u16>().ok())
            .ok_or_else(|| format!("Malformed HTTP status: {}", status_line.trim()))?;

        let mut content_len: Option<usize> = None;
        let mut chunked = false;
        let mut close_conn = false;
        let mut content_type = String::new();
        let mut resp_session_id: Option<String> = None;

        loop {
            let mut line = String::new();
            let bytes = reader
                .read_line(&mut line)
                .map_err(|e| format!("Header read failed: {}", e))?;
            if bytes == 0 || line == "\r\n" || line == "\n" {
                break;
            }
            if let Some((k, v)) = line.split_once(':') {
                let k_low = k.trim().to_ascii_lowercase();
                let val = v.trim();
                match k_low.as_str() {
                    "content-length" => content_len = val.parse::<usize>().ok(),
                    "transfer-encoding" if val.to_ascii_lowercase().contains("chunked") => {
                        chunked = true;
                    }
                    "connection" if val.to_ascii_lowercase().contains("close") => {
                        close_conn = true;
                    }
                    "content-type" => content_type = val.to_ascii_lowercase(),
                    "mcp-session-id" => resp_session_id = Some(val.to_string()),
                    _ => {}
                }
            }
        }

        if let Some(ref sid) = resp_session_id {
            self.mcp_session_id = Some(sid.clone());
        }

        let resp_body = if status == 204 || status == 304 || method == "HEAD" {
            Vec::new()
        } else if chunked {
            read_chunked_body(reader)?
        } else if let Some(len) = content_len {
            let mut buf = vec![0u8; len];
            reader
                .read_exact(&mut buf)
                .map_err(|e| format!("Body read_exact failed: {}", e))?;
            buf
        } else {
            let mut buf = Vec::new();
            reader
                .read_to_end(&mut buf)
                .map_err(|e| format!("Body read_to_end failed: {}", e))?;
            close_conn = true;
            buf
        };

        if close_conn {
            self.conn = None;
        }

        Ok(HttpResponse {
            status,
            content_type,
            body: resp_body,
        })
    }

    fn request_via_curl(
        &mut self,
        method: &str,
        full_path: &str,
        body: Option<&[u8]>,
        accept_sse: bool,
    ) -> Result<HttpResponse, String> {
        let url = format!("{}://{}:{}{}", self.scheme, self.host, self.port, full_path);
        let mut cmd = Command::new("/usr/bin/curl");
        cmd.args(["-sS", "-X", method, "-w", "\n__HTTP_STATUS__:%{http_code}"]);
        cmd.args(["-H", if accept_sse { "Accept: application/json, text/event-stream" } else { "Accept: application/json" }]);
        if !self.api_key.is_empty() {
            cmd.args(["-H", &format!("Authorization: Bearer {}", self.api_key)]);
        }
        if body.is_some() {
            cmd.args(["-H", "Content-Type: application/json", "--data-binary", "@-"]);
        }
        cmd.arg(&url);
        let mut child = cmd
            .stdin(std::process::Stdio::piped())
            .stdout(std::process::Stdio::piped())
            .stderr(std::process::Stdio::piped())
            .spawn()
            .map_err(|e| format!("Failed to spawn curl: {}", e))?;
        if let Some(payload) = body {
            if let Some(mut stdin) = child.stdin.take() {
                let _ = stdin.write_all(payload);
            }
        }
        let out = child.wait_with_output().map_err(|e| format!("curl wait error: {}", e))?;
        if !out.status.success() {
            return Err(format!("curl failed: {}", String::from_utf8_lossy(&out.stderr).trim()));
        }
        let marker = b"\n__HTTP_STATUS__:";
        if let Some(pos) = out.stdout.windows(marker.len()).rposition(|w| w == marker) {
            let status_str = String::from_utf8_lossy(&out.stdout[pos + marker.len()..]);
            let status = status_str.trim().parse::<u16>().unwrap_or(200);
            return Ok(HttpResponse {
                status,
                content_type: "application/json".to_string(),
                body: out.stdout[..pos].to_vec(),
            });
        }
        Ok(HttpResponse {
            status: 200,
            content_type: "application/json".to_string(),
            body: out.stdout,
        })
    }
}

fn read_chunked_body<R: BufRead>(reader: &mut R) -> Result<Vec<u8>, String> {
    let mut out = Vec::new();
    loop {
        let mut size_line = String::new();
        reader
            .read_line(&mut size_line)
            .map_err(|e| format!("Chunk size read error: {}", e))?;
        let hex_part = size_line.split(';').next().unwrap_or("").trim();
        let size = usize::from_str_radix(hex_part, 16)
            .map_err(|_| format!("Invalid chunk size: {}", hex_part))?;
        if size == 0 {
            let mut trailer = String::new();
            let _ = reader.read_line(&mut trailer);
            break;
        }
        let cur = out.len();
        out.resize(cur + size, 0);
        reader
            .read_exact(&mut out[cur..])
            .map_err(|e| format!("Chunk payload read error: {}", e))?;
        let mut crlf = [0u8; 2];
        reader
            .read_exact(&mut crlf)
            .map_err(|e| format!("Chunk CRLF read error: {}", e))?;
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

pub fn url_encode_component(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for b in s.bytes() {
        match b {
            b'A'..=b'Z' | b'a'..=b'z' | b'0'..=b'9' | b'-' | b'_' | b'.' | b'~' => {
                out.push(b as char);
            }
            _ => out.push_str(&format!("%{:02X}", b)),
        }
    }
    out
}
