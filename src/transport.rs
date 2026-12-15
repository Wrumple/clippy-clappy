//! Secure, ultra-low-latency network transport:
//! - Hard `--local-only` loopback firewall (physically refuses any non-loopback host/IP)
//! - Post-quantum hybrid TLS (`rustls` + `rustls-graviola`, `X25519MLKEM768` offered first)
//! - Persistent HTTP/1.1 Keep-Alive connection pool (0 ms TCP/TLS overhead on turns 2..N!)
//! - Full-duplex RFC 6455 WebSocket client for real-time audio+video streaming.

use base64::Engine;
use rustls::pki_types::ServerName;
use rustls::{ClientConfig, ClientConnection, NamedGroup, RootCertStore, StreamOwned};
use std::collections::VecDeque;
use std::io::{ErrorKind, Read, Write};
use std::net::{IpAddr, TcpStream, ToSocketAddrs};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, OnceLock, mpsc};
use std::thread::JoinHandle;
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

/// Parsed URL components for `http://`, `https://`, `ws://`, or `wss://`.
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
        "https" | "wss" => (true, 443),
        "http" | "ws" => (false, 80),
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

    fn shutdown(&self) {
        let sock = match self {
            Self::Plain(s) => s,
            Self::Tls(s) => &s.sock,
        };
        let _ = sock.shutdown(std::net::Shutdown::Both);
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

// ---------------------------------------------------------------------------------------------
// Persistent HTTP/1.1 Keep-Alive client (0 ms TCP+TLS overhead on turns 2..N)
// ---------------------------------------------------------------------------------------------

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

        // Try reusing an existing warm keep-alive socket first (if < 45s old).
        let reused = self.conn.lock().ok().and_then(|mut slot| {
            let keep = slot
                .as_ref()
                .is_some_and(|c| c.key == key && c.last_used.elapsed() < Duration::from_secs(45));
            if keep { slot.take() } else { None }
        });

        if let Some(mut pooled) = reused {
            let _ = pooled.transport.set_read_timeout(Some(timeout));
            let _ = pooled.transport.set_write_timeout(Some(timeout));
            if let Ok((status, text, keep_alive)) =
                send_and_read_http(&mut pooled.transport, method, &url, headers, body)
            {
                if keep_alive && let Ok(mut slot) = self.conn.lock() {
                    pooled.last_used = Instant::now();
                    *slot = Some(pooled);
                }
                return Ok((status, text));
            }
            // Stale keep-alive socket dropped by server: transparently reconnect once.
        }

        let mut transport = connect_transport(&url, timeout, self.local_only)?;
        let (status, text, keep_alive) =
            send_and_read_http(&mut transport, method, &url, headers, body)?;
        if keep_alive && let Ok(mut slot) = self.conn.lock() {
            *slot = Some(PooledConn {
                key,
                transport,
                last_used: Instant::now(),
            });
        }
        Ok((status, text))
    }
}

fn send_and_read_http(
    transport: &mut Transport,
    method: &str,
    url: &ParsedUrl,
    headers: &[(&str, &str)],
    body: Option<&str>,
) -> Result<(u16, String, bool), String> {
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
    transport.flush().map_err(|e| format!("HTTP flush: {e}"))?;

    let (head, mut buf) = read_http_headers(transport)?;
    let status = head
        .lines()
        .next()
        .and_then(|l| l.split_whitespace().nth(1))
        .and_then(|c| c.parse::<u16>().ok())
        .ok_or_else(|| format!("malformed HTTP status line: {head}"))?;

    let mut content_len: Option<usize> = None;
    let mut chunked = false;
    let mut server_closes = false;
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
            }
        }
    }

    let body_bytes = if let Some(cl) = content_len {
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
    } else if chunked {
        read_chunked_stream(transport, buf)?
    } else {
        // Read until EOF (not keep-alive).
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

    Ok((
        status,
        String::from_utf8_lossy(&body_bytes).into_owned(),
        !server_closes,
    ))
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
            // Consume trailing CRLF after final 0-chunk so keep-alive stream stays aligned.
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

// ---------------------------------------------------------------------------------------------
// Pure RFC 3174 SHA-1 (for RFC 6455 Sec-WebSocket-Accept verification)
// ---------------------------------------------------------------------------------------------

pub fn sha1(data: &[u8]) -> [u8; 20] {
    let mut h: [u32; 5] = [
        0x6745_2301,
        0xEFCD_AB89,
        0x98BA_DCFE,
        0x1032_5476,
        0xC3D2_E1F0,
    ];
    let bit_len = (data.len() as u64) * 8;
    let mut msg = data.to_vec();
    msg.push(0x80);
    while (msg.len() % 64) != 56 {
        msg.push(0);
    }
    msg.extend_from_slice(&bit_len.to_be_bytes());

    let mut w = [0u32; 80];
    for chunk in msg.as_chunks::<64>().0 {
        for i in 0..16 {
            w[i] = u32::from_be_bytes([
                chunk[i * 4],
                chunk[i * 4 + 1],
                chunk[i * 4 + 2],
                chunk[i * 4 + 3],
            ]);
        }
        for i in 16..80 {
            w[i] = (w[i - 3] ^ w[i - 8] ^ w[i - 14] ^ w[i - 16]).rotate_left(1);
        }
        let (mut a, mut b, mut c, mut d, mut e) = (h[0], h[1], h[2], h[3], h[4]);
        for (i, &wi) in w.iter().enumerate() {
            let (f, k) = match i {
                0..=19 => ((b & c) | ((!b) & d), 0x5A82_7999u32),
                20..=39 => (b ^ c ^ d, 0x6ED9_EBA1u32),
                40..=59 => ((b & c) | (b & d) | (c & d), 0x8F1B_BCDC),
                _ => (b ^ c ^ d, 0xCA62_C1D6),
            };
            let temp = a
                .rotate_left(5)
                .wrapping_add(f)
                .wrapping_add(e)
                .wrapping_add(k)
                .wrapping_add(wi);
            e = d;
            d = c;
            c = b.rotate_left(30);
            b = a;
            a = temp;
        }
        h[0] = h[0].wrapping_add(a);
        h[1] = h[1].wrapping_add(b);
        h[2] = h[2].wrapping_add(c);
        h[3] = h[3].wrapping_add(d);
        h[4] = h[4].wrapping_add(e);
    }
    let mut out = [0u8; 20];
    for (i, v) in h.iter().enumerate() {
        out[i * 4..i * 4 + 4].copy_from_slice(&v.to_be_bytes());
    }
    out
}

pub fn ws_accept_key(client_key: &str) -> String {
    const GUID: &str = "258EAFA5-E914-47DA-95CA-C5AB0DC85B11";
    let mut input = String::with_capacity(client_key.len() + GUID.len());
    input.push_str(client_key.trim());
    input.push_str(GUID);
    base64::engine::general_purpose::STANDARD.encode(sha1(input.as_bytes()))
}

// ---------------------------------------------------------------------------------------------
// RFC 6455 Full-Duplex WebSocket Client
// ---------------------------------------------------------------------------------------------

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum WsMessage {
    Text(String),
    Binary(Vec<u8>),
    Closed(Option<String>),
}

pub fn encode_client_frame(opcode: u8, payload: &[u8]) -> Vec<u8> {
    let mut mask = [0u8; 4];
    let _ = getrandom::fill(&mut mask);
    encode_client_frame_with_mask(opcode, payload, mask)
}

fn encode_client_frame_with_mask(opcode: u8, payload: &[u8], mask: [u8; 4]) -> Vec<u8> {
    let len = payload.len();
    let mut out = Vec::with_capacity(14 + len);
    out.push(0x80 | (opcode & 0x0F));
    if len < 126 {
        out.push(0x80 | (len as u8));
    } else if len <= 0xFFFF {
        out.push(0x80 | 126);
        out.extend_from_slice(&(len as u16).to_be_bytes());
    } else {
        out.push(0x80 | 127);
        out.extend_from_slice(&(len as u64).to_be_bytes());
    }
    out.extend_from_slice(&mask);
    for (i, &b) in payload.iter().enumerate() {
        out.push(b ^ mask[i & 3]);
    }
    out
}

struct RawFrame {
    fin: bool,
    opcode: u8,
    payload: Vec<u8>,
}

fn try_decode_frame(buf: &mut Vec<u8>) -> Result<Option<RawFrame>, String> {
    if buf.len() < 2 {
        return Ok(None);
    }
    let b0 = buf[0];
    let b1 = buf[1];
    let fin = (b0 & 0x80) != 0;
    let opcode = b0 & 0x0F;
    let masked = (b1 & 0x80) != 0;
    let mut pos = 2usize;
    let len: usize = match b1 & 0x7F {
        n @ 0..=125 => n as usize,
        126 => {
            if buf.len() < pos + 2 {
                return Ok(None);
            }
            let n = u16::from_be_bytes([buf[pos], buf[pos + 1]]) as usize;
            pos += 2;
            n
        }
        127 => {
            if buf.len() < pos + 8 {
                return Ok(None);
            }
            let n = u64::from_be_bytes(buf[pos..pos + 8].try_into().unwrap()) as usize;
            pos += 8;
            if n > 32 * 1024 * 1024 {
                return Err(format!("WebSocket frame too large ({n} bytes)"));
            }
            n
        }
        _ => unreachable!(),
    };
    let mask = if masked {
        if buf.len() < pos + 4 {
            return Ok(None);
        }
        let m = [buf[pos], buf[pos + 1], buf[pos + 2], buf[pos + 3]];
        pos += 4;
        Some(m)
    } else {
        None
    };
    if buf.len() < pos + len {
        return Ok(None);
    }
    let mut payload = buf[pos..pos + len].to_vec();
    buf.drain(..pos + len);
    if let Some(m) = mask {
        for (i, b) in payload.iter_mut().enumerate() {
            *b ^= m[i & 3];
        }
    }
    Ok(Some(RawFrame {
        fin,
        opcode,
        payload,
    }))
}

pub struct WsClient {
    out_tx: mpsc::SyncSender<Vec<u8>>,
    in_rx: mpsc::Receiver<WsMessage>,
    stop: Arc<AtomicBool>,
    thread: Option<JoinHandle<()>>,
}

#[derive(Clone)]
pub struct WsSender {
    out_tx: mpsc::SyncSender<Vec<u8>>,
}

impl WsSender {
    pub fn send_text(&self, text: &str) -> Result<(), String> {
        let frame = encode_client_frame(0x1, text.as_bytes());
        self.out_tx
            .send(frame)
            .map_err(|_| "WebSocket connection closed".to_string())
    }

    pub fn try_send_text(&self, text: &str) -> Result<(), String> {
        let frame = encode_client_frame(0x1, text.as_bytes());
        match self.out_tx.try_send(frame) {
            Ok(()) => Ok(()),
            Err(mpsc::TrySendError::Full(_)) => Err("outbound queue full".into()),
            Err(mpsc::TrySendError::Disconnected(_)) => Err("WebSocket connection closed".into()),
        }
    }
}

impl WsClient {
    pub fn connect(
        url_str: &str,
        extra_headers: &[(&str, &str)],
        local_only: bool,
    ) -> Result<Self, String> {
        let url = parse_url(url_str)?;
        let mut transport = connect_transport(&url, Duration::from_secs(15), local_only)?;

        let mut key_bytes = [0u8; 16];
        getrandom::fill(&mut key_bytes).map_err(|e| format!("rng: {e}"))?;
        let key = base64::engine::general_purpose::STANDARD.encode(key_bytes);
        let expected_accept = ws_accept_key(&key);

        let mut req = format!(
            "GET {} HTTP/1.1\r\n\
             Host: {}\r\n\
             Upgrade: websocket\r\n\
             Connection: Upgrade\r\n\
             Sec-WebSocket-Key: {key}\r\n\
             Sec-WebSocket-Version: 13\r\n",
            url.path_and_query,
            url.host_header()
        );
        for (k, v) in extra_headers {
            req.push_str(&format!("{k}: {v}\r\n"));
        }
        req.push_str("\r\n");
        transport
            .write_all(req.as_bytes())
            .and_then(|()| transport.flush())
            .map_err(|e| format!("WebSocket upgrade write: {e}"))?;

        let (head, leftover) = read_http_headers(&mut transport)?;
        let status_line = head.lines().next().unwrap_or_default();
        if !status_line.contains(" 101 ") {
            return Err(format!("WebSocket handshake rejected: {status_line}"));
        }
        let accept_ok = head.lines().skip(1).any(|line| {
            let Some((k, v)) = line.split_once(':') else {
                return false;
            };
            k.trim().eq_ignore_ascii_case("sec-websocket-accept") && v.trim() == expected_accept
        });
        if !accept_ok {
            return Err("WebSocket Sec-WebSocket-Accept mismatch".into());
        }

        let _ = transport.set_read_timeout(Some(Duration::from_millis(8)));
        let _ = transport.set_write_timeout(Some(Duration::from_secs(10)));

        let (out_tx, out_rx) = mpsc::sync_channel::<Vec<u8>>(128);
        let (in_tx, in_rx) = mpsc::channel::<WsMessage>();
        let stop = Arc::new(AtomicBool::new(false));
        let stop2 = stop.clone();

        let thread = std::thread::Builder::new()
            .name("clappy-ws".into())
            .spawn(move || ws_io_loop(transport, leftover, out_rx, in_tx, stop2))
            .map_err(|e| format!("ws thread: {e}"))?;

        Ok(Self {
            out_tx,
            in_rx,
            stop,
            thread: Some(thread),
        })
    }

    pub fn sender(&self) -> WsSender {
        WsSender {
            out_tx: self.out_tx.clone(),
        }
    }

    pub fn recv_timeout(&self, timeout: Duration) -> Result<WsMessage, mpsc::RecvTimeoutError> {
        self.in_rx.recv_timeout(timeout)
    }

    pub fn close(&mut self) {
        self.stop.store(true, Ordering::Release);
        if let Some(t) = self.thread.take() {
            let _ = t.join();
        }
    }
}

impl Drop for WsClient {
    fn drop(&mut self) {
        self.close();
    }
}

fn ws_io_loop(
    mut transport: Transport,
    mut read_buf: Vec<u8>,
    out_rx: mpsc::Receiver<Vec<u8>>,
    in_tx: mpsc::Sender<WsMessage>,
    stop: Arc<AtomicBool>,
) {
    let mut pending_out: VecDeque<Vec<u8>> = VecDeque::new();
    let mut frag_opcode: Option<u8> = None;
    let mut frag_buf: Vec<u8> = Vec::new();
    let mut tmp = [0u8; 16384];

    let close_reason: Option<String> = loop {
        if stop.load(Ordering::Acquire) {
            let _ = transport.write_all(&encode_client_frame(0x8, &1000u16.to_be_bytes()));
            let _ = transport.flush();
            break None;
        }
        while let Ok(frame) = out_rx.try_recv() {
            pending_out.push_back(frame);
        }
        while let Some(frame) = pending_out.pop_front() {
            if transport
                .write_all(&frame)
                .and_then(|()| transport.flush())
                .is_err()
            {
                break;
            }
        }
        let mut closed = None;
        loop {
            match try_decode_frame(&mut read_buf) {
                Ok(Some(f)) => match f.opcode {
                    0x9 => pending_out.push_back(encode_client_frame(0xA, &f.payload)),
                    0xA => {}
                    0x8 => {
                        let reason = if f.payload.len() >= 2 {
                            let code = u16::from_be_bytes([f.payload[0], f.payload[1]]);
                            let msg = String::from_utf8_lossy(&f.payload[2..]);
                            Some(format!("code {code}: {msg}"))
                        } else {
                            Some("server closed".into())
                        };
                        closed = Some(reason);
                        break;
                    }
                    0x1 | 0x2 => {
                        if f.fin {
                            let msg = if f.opcode == 0x1 {
                                WsMessage::Text(String::from_utf8_lossy(&f.payload).into_owned())
                            } else {
                                WsMessage::Binary(f.payload)
                            };
                            if in_tx.send(msg).is_err() {
                                closed = Some(None);
                                break;
                            }
                        } else {
                            frag_opcode = Some(f.opcode);
                            frag_buf = f.payload;
                        }
                    }
                    0x0 => {
                        frag_buf.extend_from_slice(&f.payload);
                        if f.fin
                            && let Some(op) = frag_opcode.take()
                        {
                            let data = std::mem::take(&mut frag_buf);
                            let msg = if op == 0x1 {
                                WsMessage::Text(String::from_utf8_lossy(&data).into_owned())
                            } else {
                                WsMessage::Binary(data)
                            };
                            if in_tx.send(msg).is_err() {
                                closed = Some(None);
                                break;
                            }
                        }
                    }
                    _ => {}
                },
                Ok(None) => break,
                Err(e) => {
                    closed = Some(Some(e));
                    break;
                }
            }
        }
        if let Some(reason) = closed {
            break reason;
        }
        match transport.read(&mut tmp) {
            Ok(0) => break Some("EOF from server".into()),
            Ok(n) => read_buf.extend_from_slice(&tmp[..n]),
            Err(e) if matches!(e.kind(), ErrorKind::WouldBlock | ErrorKind::TimedOut) => {}
            Err(e) => break Some(format!("read error: {e}")),
        }
    };

    transport.shutdown();
    let _ = in_tx.send(WsMessage::Closed(close_reason));
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rfc6455_accept_vector_matches() {
        assert_eq!(
            ws_accept_key("dGhlIHNhbXBsZSBub25jZQ=="),
            "s3pPLMBiTxaQ9kYGzzhZRbK+xOo="
        );
    }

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

    #[test]
    fn frame_encode_decode_roundtrip() {
        let f = encode_client_frame_with_mask(0x1, b"clippy clappy", [3, 7, 11, 13]);
        let mut buf = f;
        let dec = try_decode_frame(&mut buf).unwrap().unwrap();
        assert!(dec.fin);
        assert_eq!(dec.opcode, 0x1);
        assert_eq!(dec.payload, b"clippy clappy");
        assert!(buf.is_empty());
    }
}
