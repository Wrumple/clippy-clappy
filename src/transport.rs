//! Secure, ultra-low-latency network transport:
//! - Hard `--local-only` loopback firewall (physically refuses any non-loopback host/IP)
//! - Post-quantum hybrid TLS (`rustls` + `rustls-graviola`, `X25519MLKEM768` offered first)
//! - Persistent HTTP/1.1 Keep-Alive connection pool (0 ms TCP/TLS overhead on turns 2..N)
//! - Hardened RFC 9112 framing (CRLF/control rejection, chunk overflow + trailer draining,
//!   0-byte-only pooled retry so mid-stream SSE never duplicates).

use rustls::pki_types::ServerName;
use rustls::{ClientConfig, ClientConnection, NamedGroup, RootCertStore, StreamOwned};
use std::io::{ErrorKind, Read, Write};
use std::net::{IpAddr, TcpStream, ToSocketAddrs};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::{Duration, Instant};

const MAX_RESPONSE_BODY_BYTES: usize = 32 * 1024 * 1024;
const MAX_CHUNK_LINE_BYTES: usize = 8 * 1024;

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

fn has_ctl_or_space(s: &str) -> bool {
    s.bytes().any(|b| b <= 0x20 || b == 0x7F)
}

fn has_header_ctl(s: &str) -> bool {
    s.bytes().any(|b| b < 0x20 && b != b'\t' || b == 0x7F)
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

/// Returns true only when `host` is a strict local loopback host (`localhost`, `127.0.0.1`, `::1`)
/// with no leading/trailing whitespace or control bytes.
pub fn is_loopback_host(host: &str) -> bool {
    if host.is_empty() || has_ctl_or_space(host) {
        return false;
    }
    let h = if host.starts_with('[') && host.ends_with(']') {
        &host[1..host.len() - 1]
    } else if host.contains('[') || host.contains(']') {
        return false;
    } else {
        host
    };
    if h.eq_ignore_ascii_case("localhost") {
        return true;
    }
    h.parse::<IpAddr>().is_ok_and(|ip| ip.is_loopback())
}

pub fn parse_url(url: &str) -> Result<ParsedUrl, String> {
    if has_ctl_or_space(url) {
        return Err("URL contains control characters or whitespace".into());
    }
    if url.contains('#') {
        return Err("URL fragment '#' is not permitted in HTTP request target".into());
    }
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
    if authority.contains('@') {
        return Err("userinfo '@' is not permitted in URL authority".into());
    }
    let (host, port) = if authority.starts_with('[') {
        if let Some((h, p)) = authority.rsplit_once("]:") {
            let port = p.parse::<u16>().map_err(|_| format!("invalid port {p}"))?;
            (format!("{h}]"), port)
        } else if authority.ends_with(']') {
            (authority.to_string(), default_port)
        } else {
            return Err("unclosed IPv6 bracket in URL host".into());
        }
    } else if let Some((h, p)) = authority.rsplit_once(':') {
        let port = p.parse::<u16>().map_err(|_| format!("invalid port {p}"))?;
        (h.to_string(), port)
    } else {
        (authority.to_string(), default_port)
    };
    if host.is_empty() || host == "[]" {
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
        let sni = url.host.trim_start_matches('[').trim_end_matches(']');
        let server_name = ServerName::try_from(sni.to_string())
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
    /// Only retries a stale pooled socket if 0 response bytes were received (never duplicates tokens).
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

        if let Some(mut pooled) = self.take_pooled(&key) {
            let _ = pooled.set_read_timeout(Some(timeout));
            let _ = pooled.set_write_timeout(Some(timeout));
            match send_and_stream_sse(&mut pooled, &url, headers, body, on_data) {
                Ok((status, full_body, keep_alive)) => {
                    if keep_alive {
                        self.store_pooled(key, pooled);
                    }
                    return Ok((status, full_body));
                }
                Err(HttpErr::BeforeResponse(_)) => {
                    // Stale idle keep-alive socket dropped before any bytes arrived: safe to reconnect.
                }
                Err(HttpErr::AfterResponse(e)) => return Err(e),
            }
        }
        let mut transport = connect_transport(&url, timeout, self.local_only)?;
        match send_and_stream_sse(&mut transport, &url, headers, body, on_data) {
            Ok((status, full_body, keep_alive)) => {
                if keep_alive {
                    self.store_pooled(key, transport);
                }
                Ok((status, full_body))
            }
            Err(HttpErr::BeforeResponse(e)) | Err(HttpErr::AfterResponse(e)) => Err(e),
        }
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
            match send_and_read_http(&mut pooled, method, &url, headers, body) {
                Ok((status, text, keep_alive)) => {
                    if keep_alive {
                        self.store_pooled(key, pooled);
                    }
                    return Ok((status, text));
                }
                Err(HttpErr::BeforeResponse(_)) => {}
                Err(HttpErr::AfterResponse(e)) => return Err(e),
            }
        }

        let mut transport = connect_transport(&url, timeout, self.local_only)?;
        match send_and_read_http(&mut transport, method, &url, headers, body) {
            Ok((status, text, keep_alive)) => {
                if keep_alive {
                    self.store_pooled(key, transport);
                }
                Ok((status, text))
            }
            Err(HttpErr::BeforeResponse(e)) | Err(HttpErr::AfterResponse(e)) => Err(e),
        }
    }
}

enum HttpErr {
    BeforeResponse(String),
    AfterResponse(String),
}

fn validate_headers(headers: &[(&str, &str)]) -> Result<(), String> {
    for (k, v) in headers {
        if k.is_empty() || has_ctl_or_space(k) || k.contains(':') {
            return Err(format!("invalid HTTP header name {k:?}"));
        }
        if has_header_ctl(v) {
            return Err(format!("invalid control character in HTTP header {k:?}"));
        }
    }
    Ok(())
}

fn write_http_request(
    transport: &mut Transport,
    method: &str,
    url: &ParsedUrl,
    headers: &[(&str, &str)],
    body: Option<&str>,
) -> Result<(), String> {
    if has_ctl_or_space(&url.path_and_query) || has_ctl_or_space(&url.host_header()) {
        return Err("HTTP request line contains invalid control/space characters".into());
    }
    validate_headers(headers)?;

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

fn read_final_headers(transport: &mut Transport) -> Result<(ParsedHeaders, Vec<u8>), HttpErr> {
    let mut leftover = Vec::new();
    let mut saw_any_byte = false;
    for _ in 0..8 {
        let (head, rest, bytes_read) = read_http_headers(transport, leftover).map_err(|(e, any)| {
            if saw_any_byte || any {
                HttpErr::AfterResponse(e)
            } else {
                HttpErr::BeforeResponse(e)
            }
        })?;
        saw_any_byte |= bytes_read;
        let ph = parse_headers(&head).map_err(HttpErr::AfterResponse)?;
        if (100..200).contains(&ph.status) && ph.status != 101 {
            leftover = rest;
            continue;
        }
        return Ok((ph, rest));
    }
    Err(HttpErr::AfterResponse("too many 1xx interim HTTP responses".into()))
}

fn send_and_read_http(
    transport: &mut Transport,
    method: &str,
    url: &ParsedUrl,
    headers: &[(&str, &str)],
    body: Option<&str>,
) -> Result<(u16, String, bool), HttpErr> {
    write_http_request(transport, method, url, headers, body).map_err(HttpErr::BeforeResponse)?;
    let (ph, buf) = read_final_headers(transport)?;
    let (body_bytes, closes) =
        read_full_body(transport, buf, &ph).map_err(HttpErr::AfterResponse)?;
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
    if ph.status == 204 || ph.status == 304 {
        return Ok((Vec::new(), ph.server_closes || !buf.is_empty()));
    }
    let mut server_closes = ph.server_closes;
    // RFC 9112 §6.3: Transfer-Encoding takes precedence over Content-Length.
    let body_bytes = if ph.chunked {
        let (out, clean) = read_chunked_stream(transport, buf)?;
        if !clean {
            server_closes = true;
        }
        out
    } else if let Some(cl) = ph.content_len {
        if cl > MAX_RESPONSE_BODY_BYTES {
            return Err(format!("HTTP Content-Length {cl} exceeds 32 MiB limit"));
        }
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
        if buf.len() > cl {
            // Unexpected trailing bytes after Content-Length: do not reuse this socket.
            server_closes = true;
            buf.truncate(cl);
        }
        buf
    } else {
        server_closes = true;
        let mut tmp = [0u8; 16384];
        loop {
            match transport.read(&mut tmp) {
                Ok(0) => break,
                Ok(n) => {
                    if buf.len().saturating_add(n) > MAX_RESPONSE_BODY_BYTES {
                        return Err("HTTP response body exceeded 32 MiB limit".into());
                    }
                    buf.extend_from_slice(&tmp[..n]);
                }
                Err(e) if e.kind() == ErrorKind::UnexpectedEof => break,
                Err(e) => return Err(format!("HTTP body read: {e}")),
            }
        }
        buf
    };
    Ok((body_bytes, server_closes))
}

fn emit_sse_line(line: &str, on_data: &mut dyn FnMut(&str)) {
    let trimmed = line.trim_end_matches('\r');
    if let Some(payload) = trimmed.strip_prefix("data:") {
        let p = payload.trim();
        if !p.is_empty() && p != "[DONE]" {
            on_data(p);
        }
    }
}

fn send_and_stream_sse(
    transport: &mut Transport,
    url: &ParsedUrl,
    headers: &[(&str, &str)],
    body: &str,
    on_data: &mut dyn FnMut(&str),
) -> Result<(u16, Option<String>, bool), HttpErr> {
    write_http_request(transport, "POST", url, headers, Some(body))
        .map_err(HttpErr::BeforeResponse)?;
    let (ph, mut buf) = read_final_headers(transport)?;

    if !(200..300).contains(&ph.status) || !ph.is_sse {
        let (bytes, closes) =
            read_full_body(transport, buf, &ph).map_err(HttpErr::AfterResponse)?;
        return Ok((
            ph.status,
            Some(String::from_utf8_lossy(&bytes).into_owned()),
            !closes,
        ));
    }

    let mut line_buf = Vec::with_capacity(4096);
    let mut push_sse = |chunk: &[u8]| {
        line_buf.extend_from_slice(chunk);
        while let Some(pos) = line_buf.iter().position(|&b| b == b'\n') {
            let line = String::from_utf8_lossy(&line_buf[..pos]).into_owned();
            line_buf.drain(..=pos);
            emit_sse_line(&line, on_data);
        }
    };

    if ph.chunked {
        let mut tmp = [0u8; 4096];
        let mut total = 0usize;
        loop {
            while !buf.windows(2).any(|w| w == b"\r\n") {
                if buf.len() > MAX_CHUNK_LINE_BYTES {
                    return Err(HttpErr::AfterResponse("SSE chunk header too long".into()));
                }
                let n = transport
                    .read(&mut tmp)
                    .map_err(|e| HttpErr::AfterResponse(format!("SSE chunk hdr: {e}")))?;
                if n == 0 {
                    if !line_buf.is_empty() {
                        let line = String::from_utf8_lossy(&line_buf).into_owned();
                        emit_sse_line(&line, on_data);
                    }
                    return Ok((ph.status, None, false));
                }
                buf.extend_from_slice(&tmp[..n]);
            }
            let pos = buf.windows(2).position(|w| w == b"\r\n").unwrap();
            let size_str = std::str::from_utf8(&buf[..pos])
                .map_err(|_| HttpErr::AfterResponse("bad SSE chunk size".into()))?
                .split(';')
                .next()
                .unwrap_or("")
                .trim();
            let size = usize::from_str_radix(size_str, 16)
                .map_err(|_| HttpErr::AfterResponse(format!("bad SSE hex {size_str:?}")))?;
            buf.drain(..pos + 2);
            if size == 0 {
                if !line_buf.is_empty() {
                    let line = String::from_utf8_lossy(&line_buf).into_owned();
                    emit_sse_line(&line, on_data);
                }
                let clean = drain_chunk_trailers(transport, &mut buf)
                    .map_err(HttpErr::AfterResponse)?;
                return Ok((ph.status, None, !ph.server_closes && clean));
            }
            let need = size
                .checked_add(2)
                .filter(|&n| total.saturating_add(n) <= MAX_RESPONSE_BODY_BYTES)
                .ok_or_else(|| HttpErr::AfterResponse("SSE chunk size overflow/limit".into()))?;
            total += size;
            while buf.len() < need {
                let n = transport
                    .read(&mut tmp)
                    .map_err(|e| HttpErr::AfterResponse(format!("SSE chunk body: {e}")))?;
                if n == 0 {
                    if !line_buf.is_empty() {
                        let line = String::from_utf8_lossy(&line_buf).into_owned();
                        emit_sse_line(&line, on_data);
                    }
                    return Ok((ph.status, None, false));
                }
                buf.extend_from_slice(&tmp[..n]);
            }
            if &buf[size..size + 2] != b"\r\n" {
                return Err(HttpErr::AfterResponse("malformed SSE chunk terminator".into()));
            }
            push_sse(&buf[..size]);
            buf.drain(..need);
        }
    } else if let Some(cl) = ph.content_len {
        if cl > MAX_RESPONSE_BODY_BYTES {
            return Err(HttpErr::AfterResponse("SSE Content-Length exceeds 32 MiB".into()));
        }
        let mut remaining = cl;
        let first = buf.len().min(remaining);
        push_sse(&buf[..first]);
        let had_extra = buf.len() > remaining;
        remaining -= first;
        let mut tmp = [0u8; 4096];
        while remaining > 0 {
            let want = tmp.len().min(remaining);
            match transport.read(&mut tmp[..want]) {
                Ok(0) => {
                    if !line_buf.is_empty() {
                        let line = String::from_utf8_lossy(&line_buf).into_owned();
                        emit_sse_line(&line, on_data);
                    }
                    return Ok((ph.status, None, false));
                }
                Ok(n) => {
                    push_sse(&tmp[..n]);
                    remaining -= n;
                }
                Err(e) => return Err(HttpErr::AfterResponse(format!("SSE read: {e}"))),
            }
        }
        if !line_buf.is_empty() {
            let line = String::from_utf8_lossy(&line_buf).into_owned();
            emit_sse_line(&line, on_data);
        }
        Ok((ph.status, None, !ph.server_closes && !had_extra))
    } else {
        push_sse(&buf);
        let mut tmp = [0u8; 4096];
        let mut total = buf.len();
        loop {
            match transport.read(&mut tmp) {
                Ok(0) => break,
                Ok(n) => {
                    total = total.saturating_add(n);
                    if total > MAX_RESPONSE_BODY_BYTES {
                        return Err(HttpErr::AfterResponse("SSE stream exceeded 32 MiB".into()));
                    }
                    push_sse(&tmp[..n]);
                }
                Err(e) if e.kind() == ErrorKind::UnexpectedEof => break,
                Err(e) => return Err(HttpErr::AfterResponse(format!("SSE read: {e}"))),
            }
        }
        if !line_buf.is_empty() {
            let line = String::from_utf8_lossy(&line_buf).into_owned();
            emit_sse_line(&line, on_data);
        }
        Ok((ph.status, None, false))
    }
}

/// Drain RFC 9112 chunk trailers after the `0\r\n` final chunk. Returns `true` only if the
/// stream ended cleanly on the exact terminating `\r\n` with zero stray bytes left unread.
fn drain_chunk_trailers(transport: &mut Transport, buf: &mut Vec<u8>) -> Result<bool, String> {
    let mut tmp = [0u8; 1024];
    loop {
        if buf.starts_with(b"\r\n") {
            buf.drain(..2);
            return Ok(buf.is_empty());
        }
        if let Some(pos) = buf.windows(4).position(|w| w == b"\r\n\r\n") {
            buf.drain(..pos + 4);
            return Ok(buf.is_empty());
        }
        if buf.len() > MAX_CHUNK_LINE_BYTES {
            return Err("chunk trailers exceeded 8 KB".into());
        }
        let n = transport
            .read(&mut tmp)
            .map_err(|e| format!("chunk trailer read: {e}"))?;
        if n == 0 {
            return Ok(false);
        }
        buf.extend_from_slice(&tmp[..n]);
    }
}

fn read_chunked_stream(transport: &mut Transport, mut buf: Vec<u8>) -> Result<(Vec<u8>, bool), String> {
    let mut out = Vec::new();
    let mut tmp = [0u8; 16384];
    loop {
        while !buf.windows(2).any(|w| w == b"\r\n") {
            if buf.len() > MAX_CHUNK_LINE_BYTES {
                return Err("chunk header line exceeded 8 KB".into());
            }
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
            let clean = drain_chunk_trailers(transport, &mut buf)?;
            return Ok((out, clean));
        }
        let need = size
            .checked_add(2)
            .filter(|_| out.len().saturating_add(size) <= MAX_RESPONSE_BODY_BYTES)
            .ok_or("chunk size overflow or response exceeded 32 MiB limit")?;
        while buf.len() < need {
            let n = transport
                .read(&mut tmp)
                .map_err(|e| format!("chunk body read: {e}"))?;
            if n == 0 {
                return Err("EOF reading chunk body".into());
            }
            buf.extend_from_slice(&tmp[..n]);
        }
        if &buf[size..size + 2] != b"\r\n" {
            return Err("malformed chunk body CRLF terminator".into());
        }
        out.extend_from_slice(&buf[..size]);
        buf.drain(..need);
    }
}

fn read_http_headers(
    stream: &mut Transport,
    mut buf: Vec<u8>,
) -> Result<(String, Vec<u8>, bool), (String, bool)> {
    let mut tmp = [0u8; 2048];
    let mut read_any = !buf.is_empty();
    loop {
        if let Some(end) = buf.windows(4).position(|w| w == b"\r\n\r\n") {
            let head = String::from_utf8_lossy(&buf[..end]).into_owned();
            let rest = buf[end + 4..].to_vec();
            return Ok((head, rest, read_any));
        }
        if buf.len() > 64 * 1024 {
            return Err(("HTTP response headers exceeded 64 KB".into(), read_any));
        }
        let n = stream
            .read(&mut tmp)
            .map_err(|e| (format!("reading HTTP response: {e}"), read_any))?;
        if n == 0 {
            return Err(("connection closed during HTTP response headers".into(), read_any));
        }
        read_any = true;
        buf.extend_from_slice(&tmp[..n]);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::net::TcpListener;

    #[test]
    fn local_only_policy_blocks_remote_hosts_and_crlf_injection() {
        assert!(is_loopback_host("127.0.0.1"));
        assert!(is_loopback_host("localhost"));
        assert!(is_loopback_host("[::1]"));
        assert!(!is_loopback_host("localhost\r\n"));
        assert!(!is_loopback_host(" localhost "));
        assert!(!is_loopback_host("api.openai.com"));
        assert!(!is_loopback_host("192.168.1.50"));

        let remote = parse_url("https://api.openai.com/v1/chat/completions").unwrap();
        assert!(check_local_policy(&remote, true).is_err());
        assert!(check_local_policy(&remote, false).is_ok());

        let local = parse_url("http://127.0.0.1:11434/v1/chat/completions").unwrap();
        assert!(check_local_policy(&local, true).is_ok());

        // C2 regression: CRLF / space / userinfo / fragment must all be rejected.
        assert!(parse_url("http://localhost:8080/v1 HTTP/1.1\r\nHost: evil").is_err());
        assert!(parse_url("http://localhost:8080/v1\r\nX-Inject: 1").is_err());
        assert!(parse_url("http://user@localhost:8080/v1").is_err());
        assert!(parse_url("http://localhost:8080/v1#frag").is_err());
        assert!(validate_headers(&[("Authorization", "Bearer abc\r\nEvil: 1")]).is_err());
    }

    #[test]
    fn chunked_overflow_rejected_and_sse_no_midstream_duplicate() {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let srv = std::thread::spawn(move || {
            // Request 1: malicious chunk size fffffffffffffffe must return Err, not panic.
            let (mut s1, _) = listener.accept().unwrap();
            let mut b = [0u8; 1024];
            let _ = s1.read(&mut b);
            let _ = s1.write_all(
                b"HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\nConnection: close\r\n\r\nfffffffffffffffe\r\n",
            );
            drop(s1);

            // Request 2: SSE without trailing newline on last data line + Content-Length.
            let (mut s2, _) = listener.accept().unwrap();
            let mut req = Vec::new();
            while let Ok(n) = s2.read(&mut b) {
                if n == 0 {
                    break;
                }
                req.extend_from_slice(&b[..n]);
                if let Some(pos) = req.windows(4).position(|w| w == b"\r\n\r\n")
                    && req.len() >= pos + 4 + 2
                {
                    break;
                }
            }
            let body = b"data: {\"a\":1}\n\ndata: {\"b\":2}";
            let resp = format!(
                "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nContent-Length: {}\r\nConnection: keep-alive\r\n\r\n",
                body.len()
            );
            let _ = s2.write_all(resp.as_bytes());
            let _ = s2.write_all(body);
            let _ = s2.flush();
            let _ = s2.shutdown(std::net::Shutdown::Write);
        });

        let client = HttpClient::new(true);
        let url = format!("http://{addr}/v1");
        let err = client.get(&url, &[], Duration::from_secs(2)).unwrap_err();
        assert!(err.contains("overflow") || err.contains("limit"));

        let mut events = Vec::new();
        let (st, full) = client
            .post_json_sse(&url, &[], "{}", Duration::from_secs(2), &mut |p| {
                events.push(p.to_string());
            })
            .unwrap();
        assert_eq!(st, 200);
        assert!(full.is_none());
        assert_eq!(events, vec![r#"{"a":1}"#, r#"{"b":2}"#]);
        srv.join().unwrap();
    }
}
