//! Secure, ultra-low-latency network transport:
//! - Hard `--local-only` loopback firewall (physically refuses any non-loopback host/IP)
//! - Post-quantum hybrid TLS (`rustls` + `rustls-graviola`, `X25519MLKEM768` offered first)
//! - Persistent HTTP/1.1 Keep-Alive connection pool (0 ms TCP/TLS overhead on turns 2..N)
//! - Streaming Server-Sent Events (`post_json_sse`) for real-time token & action pipelining.

use rustls::pki_types::ServerName;
use rustls::{ClientConfig, ClientConnection, NamedGroup, RootCertStore, StreamOwned};
use std::io::{ErrorKind, Read, Write};
use std::net::{IpAddr, TcpStream, ToSocketAddrs};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::{Duration, Instant};

const OFFERED_GROUPS: [NamedGroup; 4] = [
    NamedGroup::X25519MLKEM768,
    NamedGroup::X25519,
    NamedGroup::secp256r1,
    NamedGroup::secp384r1,
];

fn cpu_ok() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        std::arch::is_x86_feature_detected!("aes")
            && std::arch::is_x86_feature_detected!("pclmulqdq")
            && std::arch::is_x86_feature_detected!("bmi1")
            && std::arch::is_x86_feature_detected!("adx")
            && std::arch::is_x86_feature_detected!("avx")
            && std::arch::is_x86_feature_detected!("avx2")
    }
    #[cfg(target_arch = "aarch64")]
    {
        std::arch::is_aarch64_feature_detected!("neon")
            && std::arch::is_aarch64_feature_detected!("aes")
            && std::arch::is_aarch64_feature_detected!("pmull")
            && std::arch::is_aarch64_feature_detected!("sha2")
    }
    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
    {
        false
    }
}

fn system_roots() -> Result<Arc<RootCertStore>, String> {
    static ROOTS: OnceLock<Result<Arc<RootCertStore>, String>> = OnceLock::new();
    ROOTS
        .get_or_init(|| {
            let found = rustls_native_certs::load_native_certs();
            let mut store = RootCertStore::empty();
            let (added, _) = store.add_parsable_certificates(found.certs);
            if added == 0 {
                Err("no trusted root certificates on this machine".into())
            } else {
                Ok(Arc::new(store))
            }
        })
        .clone()
}

/// Build a rustls client config offering X25519MLKEM768 hybrid post-quantum key exchange first.
pub fn pq_tls_config() -> Result<Arc<ClientConfig>, String> {
    static CFG: OnceLock<Result<Arc<ClientConfig>, String>> = OnceLock::new();
    CFG.get_or_init(|| {
        if !cpu_ok() {
            return Err("CPU lacks required instructions for post-quantum TLS".into());
        }
        let roots = system_roots()?;
        let mut p = rustls_graviola::default_provider();
        p.kx_groups.retain(|g| OFFERED_GROUPS.contains(&g.name()));
        p.kx_groups.sort_by_key(|g| {
            OFFERED_GROUPS
                .iter()
                .position(|n| *n == g.name())
                .unwrap_or(usize::MAX)
        });
        let cfg = ClientConfig::builder_with_provider(Arc::new(p))
            .with_protocol_versions(rustls::ALL_VERSIONS)
            .map_err(|e| e.to_string())?
            .with_root_certificates(roots)
            .with_no_client_auth();
        Ok(Arc::new(cfg))
    })
    .clone()
}

/// Parsed URL components for `http://` or `https://`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ParsedUrl {
    pub scheme: String,
    pub tls: bool,
    pub host: String,
    pub port: u16,
    pub path_and_query: String,
}

impl ParsedUrl {
    pub fn host_key(&self) -> String {
        format!("{}:{}:{}", self.tls, self.host, self.port)
    }

    pub fn host_header(&self) -> String {
        if (self.tls && self.port == 443) || (!self.tls && self.port == 80) {
            self.host.clone()
        } else {
            format!("{}:{}", self.host, self.port)
        }
    }
}

/// Returns true only when `host` is a strict local loopback host (`localhost`, `127.0.0.1`, `::1`).
pub fn is_loopback_host(host: &str) -> bool {
    let h = host.trim().trim_start_matches('[').trim_end_matches(']');
    if h.eq_ignore_ascii_case("localhost") {
        return true;
    }
    h.parse::<IpAddr>().is_ok_and(|ip| ip.is_loopback())
}

pub fn parse_url(url: &str) -> Result<ParsedUrl, String> {
    let (scheme, rest) = url
        .split_once("://")
        .ok_or_else(|| format!("missing scheme in URL: {url}"))?;
    let scheme = scheme.to_ascii_lowercase();
    let (tls, default_port) = match scheme.as_str() {
        "https" => (true, 443),
        "http" => (false, 80),
        other => return Err(format!("unsupported URL scheme {other:?}")),
    };
    let (authority, path_and_query) = match rest.find('/') {
        Some(i) => (&rest[..i], rest[i..].to_string()),
        None => (rest, "/".to_string()),
    };
    let (host, port) = if authority.starts_with('[') {
        if let Some((h, p)) = authority.rsplit_once("]:") {
            let port = p.parse::<u16>().map_err(|_| format!("invalid port {p}"))?;
            (format!("{h}]"), port)
        } else {
            (authority.to_string(), default_port)
        }
    } else if let Some((h, p)) = authority.rsplit_once(':') {
        let port = p.parse::<u16>().map_err(|_| format!("invalid port {p}"))?;
        (h.to_string(), port)
    } else {
        (authority.to_string(), default_port)
    };
    if host.is_empty() {
        return Err("empty host in URL".into());
    }
    Ok(ParsedUrl {
        scheme,
        tls,
        host,
        port,
        path_and_query,
    })
}

fn check_local_policy(url: &ParsedUrl, local_only: bool) -> Result<(), String> {
    if local_only && !is_loopback_host(&url.host) {
        return Err(format!(
            "blocked by --local-only: {} is not a loopback address",
            url.host
        ));
    }
    Ok(())
}

fn connect_tcp(host: &str, port: u16, timeout: Duration, local_only: bool) -> Result<TcpStream, String> {
    let clean = host.trim_start_matches('[').trim_end_matches(']');
    let addrs: Vec<_> = (clean, port)
        .to_socket_addrs()
        .map_err(|e| format!("DNS lookup for {host}:{port}: {e}"))?
        .collect();
    if addrs.is_empty() {
        return Err(format!("no addresses resolved for {host}:{port}"));
    }
    let mut last_err = None;
    for addr in addrs {
        // Re-check resolved IP against loopback so DNS rebinding cannot bypass --local-only.
        if local_only && !addr.ip().is_loopback() {
            return Err(format!(
                "blocked by --local-only: {host} resolved to non-loopback {}",
                addr.ip()
            ));
        }
        match TcpStream::connect_timeout(&addr, timeout) {
            Ok(sock) => {
                let _ = sock.set_nodelay(true);
                return Ok(sock);
            }
            Err(e) => last_err = Some(e),
        }
    }
    Err(format!(
        "connect {host}:{port}: {}",
        last_err.map(|e| e.to_string()).unwrap_or_default()
    ))
}

enum Transport {
    Plain(TcpStream),
    Tls(Box<StreamOwned<ClientConnection, TcpStream>>),
}

impl Transport {
    fn set_read_timeout(&self, dur: Option<Duration>) -> std::io::Result<()> {
        match self {
            Self::Plain(s) => s.set_read_timeout(dur),
            Self::Tls(s) => s.sock.set_read_timeout(dur),
        }
    }

    fn set_write_timeout(&self, dur: Option<Duration>) -> std::io::Result<()> {
        match self {
            Self::Plain(s) => s.set_write_timeout(dur),
            Self::Tls(s) => s.sock.set_write_timeout(dur),
        }
    }
}

impl Read for Transport {
    fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
        match self {
            Self::Plain(s) => s.read(buf),
            Self::Tls(s) => s.read(buf),
        }
    }
}

impl Write for Transport {
    fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
        match self {
            Self::Plain(s) => s.write(buf),
            Self::Tls(s) => s.write(buf),
        }
    }
    fn flush(&mut self) -> std::io::Result<()> {
        match self {
            Self::Plain(s) => s.flush(),
            Self::Tls(s) => s.flush(),
        }
    }
}

fn connect_transport(url: &ParsedUrl, timeout: Duration, local_only: bool) -> Result<Transport, String> {
    check_local_policy(url, local_only)?;
    let sock = connect_tcp(&url.host, url.port, timeout, local_only)?;
    let _ = sock.set_read_timeout(Some(timeout));
    let _ = sock.set_write_timeout(Some(timeout));
    if url.tls {
        let cfg = pq_tls_config()?;
        let server_name = ServerName::try_from(url.host.clone())
            .map_err(|_| format!("invalid TLS server name {}", url.host))?;
        let conn = ClientConnection::new(cfg, server_name).map_err(|e| format!("TLS init: {e}"))?;
        let mut stream = StreamOwned::new(conn, sock);
        while stream.conn.is_handshaking() {
            stream
                .conn
                .complete_io(&mut stream.sock)
                .map_err(|e| format!("TLS handshake with {}: {e}", url.host))?;
        }
        Ok(Transport::Tls(Box::new(stream)))
    } else {
        Ok(Transport::Plain(sock))
    }
}

struct PooledConn {
    key: String,
    transport: Transport,
    last_used: Instant,
}

/// Reuses an open TCP/PQ-TLS socket across consecutive HTTP/1.1 requests to the same host.
pub struct HttpClient {
    local_only: bool,
    conn: Mutex<Option<PooledConn>>,
}

impl HttpClient {
    pub fn new(local_only: bool) -> Self {
        Self {
            local_only,
            conn: Mutex::new(None),
        }
    }

    pub fn get(&self, url_str: &str, headers: &[(&str, &str)], timeout: Duration) -> Result<(u16, String), String> {
        self.request("GET", url_str, headers, None, timeout)
    }

    pub fn post_json(
        &self,
        url_str: &str,
        headers: &[(&str, &str)],
        body: &str,
        timeout: Duration,
    ) -> Result<(u16, String), String> {
        self.request("POST", url_str, headers, Some(body), timeout)
    }

    /// POST JSON and stream Server-Sent Events (`data: ...` lines) incrementally via `on_data`.
    /// Falls back cleanly to returning `(status, body)` when the server replies with non-SSE JSON.
    pub fn post_json_sse(
        &self,
        url_str: &str,
        headers: &[(&str, &str)],
        body: &str,
        timeout: Duration,
        on_data: &mut dyn FnMut(&str),
    ) -> Result<(u16, Option<String>), String> {
        let url = parse_url(url_str)?;
        check_local_policy(&url, self.local_only)?;
        let key = url.host_key();
        self.post_json_sse_inner(&url, &key, headers, body, timeout, on_data)
    }

    fn take_pooled(&self, key: &str) -> Option<Transport> {
        self.conn.lock().ok().and_then(|mut slot| {
            let keep = slot
                .as_ref()
                .is_some_and(|c| c.key == key && c.last_used.elapsed() < Duration::from_secs(45));
            if keep {
                slot.take().map(|p| p.transport)
            } else {
                None
            }
        })
    }

    fn store_pooled(&self, key: String, transport: Transport) {
        if let Ok(mut slot) = self.conn.lock() {
            *slot = Some(PooledConn {
                key,
                transport,
                last_used: Instant::now(),
            });
        }
    }

    fn post_json_sse_inner(
        &self,
        url: &ParsedUrl,
        key: &str,
        headers: &[(&str, &str)],
        body: &str,
        timeout: Duration,
        on_data: &mut dyn FnMut(&str),
    ) -> Result<(u16, Option<String>), String> {
        if let Some(mut pooled) = self.take_pooled(key) {
            let _ = pooled.set_read_timeout(Some(timeout));
            let _ = pooled.set_write_timeout(Some(timeout));
            if let Ok((status, full_body, keep_alive)) =
                send_and_stream_sse(&mut pooled, url, headers, body, on_data)
            {
                if keep_alive {
                    self.store_pooled(key.to_string(), pooled);
                }
                return Ok((status, full_body));
            }
        }
        let mut transport = connect_transport(url, timeout, self.local_only)?;
        let (status, full_body, keep_alive) =
            send_and_stream_sse(&mut transport, url, headers, body, on_data)?;
        if keep_alive {
            self.store_pooled(key.to_string(), transport);
        }
        Ok((status, full_body))
    }

    fn request(
        &self,
        method: &str,
        url_str: &str,
        headers: &[(&str, &str)],
        body: Option<&str>,
        timeout: Duration,
    ) -> Result<(u16, String), String> {
        let url = parse_url(url_str)?;
        check_local_policy(&url, self.local_only)?;
        let key = url.host_key();

        if let Some(mut pooled) = self.take_pooled(&key) {
            let _ = pooled.set_read_timeout(Some(timeout));
            let _ = pooled.set_write_timeout(Some(timeout));
            if let Ok((status, text, keep_alive)) =
                send_and_read_http(&mut pooled, method, &url, headers, body)
            {
                if keep_alive {
                    self.store_pooled(key, pooled);
                }
                return Ok((status, text));
            }
        }

        let mut transport = connect_transport(&url, timeout, self.local_only)?;
        let (status, text, keep_alive) =
            send_and_read_http(&mut transport, method, &url, headers, body)?;
        if keep_alive {
            self.store_pooled(key, transport);
        }
        Ok((status, text))
    }
}

fn write_http_request(
    transport: &mut Transport,
    method: &str,
    url: &ParsedUrl,
    headers: &[(&str, &str)],
    body: Option<&str>,
) -> Result<(), String> {
    let mut req = format!(
        "{method} {} HTTP/1.1\r\n\
         Host: {}\r\n\
         Connection: keep-alive\r\n",
        url.path_and_query,
        url.host_header()
    );
    if let Some(b) = body {
        req.push_str(&format!(
            "Content-Type: application/json\r\nContent-Length: {}\r\n",
            b.len()
        ));
    }
    for (k, v) in headers {
        req.push_str(&format!("{k}: {v}\r\n"));
    }
    req.push_str("\r\n");
    transport
        .write_all(req.as_bytes())
        .map_err(|e| format!("HTTP write: {e}"))?;
    if let Some(b) = body {
        transport
            .write_all(b.as_bytes())
            .map_err(|e| format!("HTTP body write: {e}"))?;
    }
    transport.flush().map_err(|e| format!("HTTP flush: {e}"))
}

struct ParsedHeaders {
    status: u16,
    content_len: Option<usize>,
    chunked: bool,
    server_closes: bool,
    is_sse: bool,
}

fn parse_headers(head: &str) -> Result<ParsedHeaders, String> {
    let status = head
        .lines()
        .next()
        .and_then(|l| l.split_whitespace().nth(1))
        .and_then(|c| c.parse::<u16>().ok())
        .ok_or_else(|| format!("malformed HTTP status line: {head}"))?;
    let mut content_len = None;
    let mut chunked = false;
    let mut server_closes = false;
    let mut is_sse = false;
    for line in head.lines().skip(1) {
        if let Some((k, v)) = line.split_once(':') {
            let kl = k.trim().to_ascii_lowercase();
            let vl = v.trim().to_ascii_lowercase();
            if kl == "content-length" {
                content_len = vl.parse().ok();
            } else if kl == "transfer-encoding" && vl.contains("chunked") {
                chunked = true;
            } else if kl == "connection" && vl.contains("close") {
                server_closes = true;
            } else if kl == "content-type" && vl.contains("text/event-stream") {
                is_sse = true;
            }
        }
    }
    Ok(ParsedHeaders {
        status,
        content_len,
        chunked,
        server_closes,
        is_sse,
    })
}

fn send_and_read_http(
    transport: &mut Transport,
    method: &str,
    url: &ParsedUrl,
    headers: &[(&str, &str)],
    body: Option<&str>,
) -> Result<(u16, String, bool), String> {
    write_http_request(transport, method, url, headers, body)?;
    let (head, buf) = read_http_headers(transport)?;
    let ph = parse_headers(&head)?;
    let (body_bytes, closes) = read_full_body(transport, buf, &ph)?;
    Ok((
        ph.status,
        String::from_utf8_lossy(&body_bytes).into_owned(),
        !closes,
    ))
}

fn read_full_body(
    transport: &mut Transport,
    mut buf: Vec<u8>,
    ph: &ParsedHeaders,
) -> Result<(Vec<u8>, bool), String> {
    let mut server_closes = ph.server_closes;
    let body_bytes = if let Some(cl) = ph.content_len {
        let mut tmp = [0u8; 16384];
        while buf.len() < cl {
            let n = transport
                .read(&mut tmp)
                .map_err(|e| format!("HTTP read: {e}"))?;
            if n == 0 {
                return Err("connection closed before Content-Length".into());
            }
            buf.extend_from_slice(&tmp[..n]);
        }
        buf.truncate(cl);
        buf
    } else if ph.chunked {
        read_chunked_stream(transport, buf)?
    } else {
        server_closes = true;
        let mut tmp = [0u8; 16384];
        loop {
            match transport.read(&mut tmp) {
                Ok(0) => break,
                Ok(n) => buf.extend_from_slice(&tmp[..n]),
                Err(e) if e.kind() == ErrorKind::UnexpectedEof => break,
                Err(e) => return Err(format!("HTTP body read: {e}")),
            }
        }
        buf
    };
    Ok((body_bytes, server_closes))
}

fn send_and_stream_sse(
    transport: &mut Transport,
    url: &ParsedUrl,
    headers: &[(&str, &str)],
    body: &str,
    on_data: &mut dyn FnMut(&str),
) -> Result<(u16, Option<String>, bool), String> {
    write_http_request(transport, "POST", url, headers, Some(body))?;
    let (head, mut buf) = read_http_headers(transport)?;
    let ph = parse_headers(&head)?;

    if !(200..300).contains(&ph.status) || !ph.is_sse {
        let (bytes, closes) = read_full_body(transport, buf, &ph)?;
        return Ok((
            ph.status,
            Some(String::from_utf8_lossy(&bytes).into_owned()),
            !closes,
        ));
    }

    let mut line_buf = Vec::with_capacity(4096);
    let mut emit_chunk = |chunk: &[u8]| {
        line_buf.extend_from_slice(chunk);
        while let Some(pos) = line_buf.iter().position(|&b| b == b'\n') {
            let line = String::from_utf8_lossy(&line_buf[..pos]).trim_end_matches('\r').to_string();
            line_buf.drain(..=pos);
            if let Some(payload) = line.strip_prefix("data:") {
                let p = payload.trim();
                if !p.is_empty() && p != "[DONE]" {
                    on_data(p);
                }
            }
        }
    };

    if ph.chunked {
        let mut tmp = [0u8; 4096];
        loop {
            while !buf.windows(2).any(|w| w == b"\r\n") {
                let n = transport.read(&mut tmp).map_err(|e| format!("SSE chunk hdr: {e}"))?;
                if n == 0 {
                    return Ok((ph.status, None, false));
                }
                buf.extend_from_slice(&tmp[..n]);
            }
            let pos = buf.windows(2).position(|w| w == b"\r\n").unwrap();
            let size_str = std::str::from_utf8(&buf[..pos])
                .map_err(|_| "bad SSE chunk size")?
                .split(';')
                .next()
                .unwrap_or("")
                .trim();
            let size = usize::from_str_radix(size_str, 16)
                .map_err(|_| format!("bad SSE hex {size_str:?}"))?;
            buf.drain(..pos + 2);
            if size == 0 {
                while buf.len() < 2 {
                    let n = transport.read(&mut tmp).unwrap_or(0);
                    if n == 0 {
                        break;
                    }
                    buf.extend_from_slice(&tmp[..n]);
                }
                return Ok((ph.status, None, !ph.server_closes));
            }
            while buf.len() < size + 2 {
                let n = transport.read(&mut tmp).map_err(|e| format!("SSE chunk body: {e}"))?;
                if n == 0 {
                    return Ok((ph.status, None, false));
                }
                buf.extend_from_slice(&tmp[..n]);
            }
            emit_chunk(&buf[..size]);
            buf.drain(..size + 2);
        }
    } else {
        emit_chunk(&buf);
        let mut tmp = [0u8; 4096];
        loop {
            match transport.read(&mut tmp) {
                Ok(0) => break,
                Ok(n) => emit_chunk(&tmp[..n]),
                Err(e) if e.kind() == ErrorKind::UnexpectedEof => break,
                Err(e) => return Err(format!("SSE read: {e}")),
            }
        }
        Ok((ph.status, None, false))
    }
}

fn read_chunked_stream(transport: &mut Transport, mut buf: Vec<u8>) -> Result<Vec<u8>, String> {
    let mut out = Vec::new();
    let mut tmp = [0u8; 16384];
    loop {
        while !buf.windows(2).any(|w| w == b"\r\n") {
            let n = transport
                .read(&mut tmp)
                .map_err(|e| format!("chunk header read: {e}"))?;
            if n == 0 {
                return Err("EOF reading chunk size".into());
            }
            buf.extend_from_slice(&tmp[..n]);
        }
        let pos = buf.windows(2).position(|w| w == b"\r\n").unwrap();
        let size_str = std::str::from_utf8(&buf[..pos])
            .map_err(|_| "invalid chunk size")?
            .split(';')
            .next()
            .unwrap_or("")
            .trim();
        let size = usize::from_str_radix(size_str, 16)
            .map_err(|_| format!("bad chunk hex {size_str:?}"))?;
        buf.drain(..pos + 2);
        if size == 0 {
            while buf.len() < 2 {
                let n = transport.read(&mut tmp).unwrap_or(0);
                if n == 0 {
                    break;
                }
                buf.extend_from_slice(&tmp[..n]);
            }
            return Ok(out);
        }
        while buf.len() < size + 2 {
            let n = transport
                .read(&mut tmp)
                .map_err(|e| format!("chunk body read: {e}"))?;
            if n == 0 {
                return Err("EOF reading chunk body".into());
            }
            buf.extend_from_slice(&tmp[..n]);
        }
        out.extend_from_slice(&buf[..size]);
        buf.drain(..size + 2);
    }
}

fn read_http_headers(stream: &mut Transport) -> Result<(String, Vec<u8>), String> {
    let mut buf = Vec::with_capacity(4096);
    let mut tmp = [0u8; 2048];
    loop {
        if let Some(end) = buf.windows(4).position(|w| w == b"\r\n\r\n") {
            let head = String::from_utf8_lossy(&buf[..end]).into_owned();
            let rest = buf[end + 4..].to_vec();
            return Ok((head, rest));
        }
        if buf.len() > 64 * 1024 {
            return Err("HTTP response headers exceeded 64 KB".into());
        }
        let n = stream
            .read(&mut tmp)
            .map_err(|e| format!("reading HTTP response: {e}"))?;
        if n == 0 {
            return Err("connection closed during HTTP response headers".into());
        }
        buf.extend_from_slice(&tmp[..n]);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn local_only_policy_blocks_remote_hosts() {
        assert!(is_loopback_host("127.0.0.1"));
        assert!(is_loopback_host("localhost"));
        assert!(is_loopback_host("[::1]"));
        assert!(!is_loopback_host("api.openai.com"));
        assert!(!is_loopback_host("192.168.1.50"));

        let remote = parse_url("https://api.openai.com/v1/chat/completions").unwrap();
        assert!(check_local_policy(&remote, true).is_err());
        assert!(check_local_policy(&remote, false).is_ok());

        let local = parse_url("http://127.0.0.1:11434/v1/chat/completions").unwrap();
        assert!(check_local_policy(&local, true).is_ok());
    }
}
