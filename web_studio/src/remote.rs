use crate::config::AppConfig;
use crate::engine::{GpuInfo, ModelInventory, detect_local_gpus, normalize_gpu_key};
use crate::http::HttpRequest;
use crate::json::{self, JsonValue};
use crate::store::{AssetMeta, CutRecord, KeyframeEntry, ProjectData, ProjectStore, TakeAssets, TakeRecord};
use std::collections::{BTreeMap, HashMap};
use std::fs::{self, File};
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{TcpStream, ToSocketAddrs};
use std::path::{Path, PathBuf};
use std::time::Duration;

// ============================================================================
// Virtual Queue / Remote Node Configuration Store
// ============================================================================

#[derive(Debug, Clone)]
pub struct RemoteNodeConfig {
    pub id: String,
    pub name: String,
    pub url: String,
    pub token: String,
    pub enabled: bool,
    pub gpu_pci_bus: Option<String>, // optional filter: pin to one remote GPU PCI bus
}

impl RemoteNodeConfig {
    pub fn to_storage_json(&self) -> JsonValue {
        let mut m = JsonValue::obj();
        m.insert("id".into(), JsonValue::Str(self.id.clone()));
        m.insert("name".into(), JsonValue::Str(self.name.clone()));
        m.insert("url".into(), JsonValue::Str(self.url.clone()));
        m.insert("token".into(), JsonValue::Str(self.token.clone()));
        m.insert("enabled".into(), JsonValue::Bool(self.enabled));
        m.insert(
            "gpu_pci_bus".into(),
            self.gpu_pci_bus
                .clone()
                .map(JsonValue::Str)
                .unwrap_or(JsonValue::Null),
        );
        JsonValue::from_obj(m)
    }

    pub fn to_public_json(&self) -> JsonValue {
        let mut m = JsonValue::obj();
        m.insert("id".into(), JsonValue::Str(self.id.clone()));
        m.insert("name".into(), JsonValue::Str(self.name.clone()));
        m.insert("url".into(), JsonValue::Str(self.url.clone()));
        m.insert("has_token".into(), JsonValue::Bool(!self.token.trim().is_empty()));
        m.insert("enabled".into(), JsonValue::Bool(self.enabled));
        m.insert(
            "gpu_pci_bus".into(),
            self.gpu_pci_bus
                .clone()
                .map(JsonValue::Str)
                .unwrap_or(JsonValue::Null),
        );
        JsonValue::from_obj(m)
    }

    pub fn from_json(v: &JsonValue) -> Option<Self> {
        let id = sanitize_node_id(v.get_str("id")?).ok()?;
        let url = normalize_node_url(v.get_str("url")?).ok()?;
        let name = v
            .get_str("name")
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .unwrap_or(&id)
            .to_string();
        let token = v.get_str("token").unwrap_or("").trim().to_string();
        let enabled = v.get_bool("enabled").unwrap_or(true);
        let gpu_pci_bus = v
            .get_str("gpu_pci_bus")
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(|s| s.to_ascii_uppercase());
        Some(Self {
            id,
            name,
            url,
            token,
            enabled,
            gpu_pci_bus,
        })
    }
}

pub fn sanitize_node_id(raw: &str) -> Result<String, String> {
    let trimmed = raw.trim().to_ascii_lowercase();
    if trimmed.is_empty() || trimmed.len() > 48 {
        return Err("Virtual queue id must be 1..48 characters (a-z, 0-9, '-', '_').".to_string());
    }
    if !trimmed
        .chars()
        .all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || c == '-' || c == '_')
    {
        return Err("Virtual queue id may only contain lowercase letters, digits, '-' and '_'.".to_string());
    }
    if trimmed == "local" || trimmed == "auto" {
        return Err(format!("Virtual queue id '{}' is reserved.", trimmed));
    }
    Ok(trimmed)
}

pub fn normalize_node_url(raw: &str) -> Result<String, String> {
    let t = raw.trim().trim_end_matches('/');
    if t.is_empty() {
        return Err("URL is required (e.g. http://192.168.1.50:7860).".to_string());
    }
    let with_scheme = if t.starts_with("http://") || t.starts_with("https://") {
        t.to_string()
    } else {
        format!("http://{}", t)
    };
    if with_scheme.starts_with("https://") {
        return Err("Only plain http:// LAN/localhost URLs are supported for virtual queues.".to_string());
    }
    let _ = parse_http_url(&with_scheme)?;
    Ok(with_scheme)
}

pub fn parse_remote_gpu_key(bus: &str) -> Option<(String, String)> {
    let trimmed = bus.trim();
    let (node, rbus) = trimmed.split_once('@')?;
    let n = node.trim().to_ascii_lowercase();
    let b = rbus.trim().to_ascii_uppercase();
    if n.is_empty() || b.is_empty() {
        return None;
    }
    Some((n, b))
}

pub fn make_virtual_gpu_bus(node_id: &str, remote_pci_bus: &str) -> String {
    format!(
        "{}@{}",
        node_id.trim().to_ascii_lowercase(),
        remote_pci_bus.trim().to_ascii_uppercase()
    )
}

fn nodes_file_path(cfg: &AppConfig) -> PathBuf {
    cfg.data_dir.join("remote_nodes.json")
}

/// Parse optional `.env` H3RUST_REMOTE_NODES format:
///   id|http://host:port|token|gpu_pci_bus,id2|http://host2:port
fn parse_env_nodes(raw: &str) -> Vec<RemoteNodeConfig> {
    let mut out = Vec::new();
    for entry in raw.split([',', ';']) {
        let e = entry.trim();
        if e.is_empty() {
            continue;
        }
        let parts: Vec<&str> = e.split('|').map(str::trim).collect();
        if parts.len() < 2 {
            continue;
        }
        let Ok(id) = sanitize_node_id(parts[0]) else {
            continue;
        };
        let Ok(url) = normalize_node_url(parts[1]) else {
            continue;
        };
        let token = parts.get(2).copied().unwrap_or("").to_string();
        let gpu_pci_bus = parts
            .get(3)
            .copied()
            .filter(|s| !s.is_empty())
            .map(|s| s.to_ascii_uppercase());
        out.push(RemoteNodeConfig {
            name: id.clone(),
            id,
            url,
            token,
            enabled: true,
            gpu_pci_bus,
        });
    }
    out
}

pub fn load_remote_nodes(cfg: &AppConfig) -> Vec<RemoteNodeConfig> {
    let mut by_id: BTreeMap<String, RemoteNodeConfig> = BTreeMap::new();
    for n in parse_env_nodes(&cfg.remote_nodes_env) {
        by_id.insert(n.id.clone(), n);
    }
    let p = nodes_file_path(cfg);
    if let Ok(raw) = fs::read_to_string(&p) {
        if let Ok(v) = json::parse_json(&raw) {
            if let Some(arr) = v.get("nodes").and_then(JsonValue::as_array) {
                for item in arr {
                    if let Some(n) = RemoteNodeConfig::from_json(item) {
                        by_id.insert(n.id.clone(), n);
                    }
                }
            }
        }
    }
    by_id.into_values().collect()
}

pub fn save_remote_nodes(cfg: &AppConfig, nodes: &[RemoteNodeConfig]) -> Result<(), String> {
    fs::create_dir_all(&cfg.data_dir).map_err(|e| format!("mkdir data_dir: {}", e))?;
    let mut m = JsonValue::obj();
    m.insert(
        "nodes".into(),
        JsonValue::Array(nodes.iter().map(RemoteNodeConfig::to_storage_json).collect()),
    );
    let p = nodes_file_path(cfg);
    fs::write(&p, JsonValue::from_obj(m).to_pretty_string())
        .map_err(|e| format!("save remote_nodes.json: {}", e))
}

pub fn find_remote_node(cfg: &AppConfig, node_id: &str) -> Option<RemoteNodeConfig> {
    let want = node_id.trim().to_ascii_lowercase();
    load_remote_nodes(cfg)
        .into_iter()
        .find(|n| n.id == want)
}

pub fn upsert_remote_node(
    cfg: &AppConfig,
    id_raw: &str,
    name_raw: Option<&str>,
    url_raw: &str,
    token_raw: Option<&str>,
    gpu_pci_bus_raw: Option<&str>,
    enabled: Option<bool>,
) -> Result<RemoteNodeConfig, String> {
    let id = sanitize_node_id(id_raw)?;
    let url = normalize_node_url(url_raw)?;
    let mut nodes = load_remote_nodes(cfg);
    let existing = nodes.iter().find(|n| n.id == id).cloned();

    let name = name_raw
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(ToString::to_string)
        .or_else(|| existing.as_ref().map(|e| e.name.clone()))
        .unwrap_or_else(|| id.clone());
    let token = match token_raw {
        Some(t) => t.trim().to_string(),
        None => existing.as_ref().map(|e| e.token.clone()).unwrap_or_default(),
    };
    let gpu_pci_bus = match gpu_pci_bus_raw {
        Some(s) if s.trim().is_empty() => None,
        Some(s) => Some(s.trim().to_ascii_uppercase()),
        None => existing.as_ref().and_then(|e| e.gpu_pci_bus.clone()),
    };
    let en = enabled
        .or_else(|| existing.as_ref().map(|e| e.enabled))
        .unwrap_or(true);

    let cfg_item = RemoteNodeConfig {
        id: id.clone(),
        name,
        url,
        token,
        enabled: en,
        gpu_pci_bus,
    };

    if let Some(slot) = nodes.iter_mut().find(|n| n.id == id) {
        *slot = cfg_item.clone();
    } else {
        nodes.push(cfg_item.clone());
    }
    save_remote_nodes(cfg, &nodes)?;
    Ok(cfg_item)
}

pub fn delete_remote_node(cfg: &AppConfig, node_id: &str) -> Result<bool, String> {
    let want = sanitize_node_id(node_id)?;
    let mut nodes = load_remote_nodes(cfg);
    let before = nodes.len();
    nodes.retain(|n| n.id != want);
    if nodes.len() == before {
        return Ok(false);
    }
    save_remote_nodes(cfg, &nodes)?;
    Ok(true)
}

// ============================================================================
// Pure-Rust Zero-Dep HTTP/1.1 Client (supports JSON, streaming PUT & GET)
// ============================================================================

#[derive(Debug, Clone)]
struct ParsedUrl {
    host: String,
    port: u16,
    path_and_query: String,
}

fn parse_http_url(url: &str) -> Result<ParsedUrl, String> {
    let rest = url
        .strip_prefix("http://")
        .ok_or_else(|| format!("Unsupported URL scheme (expected http://): {}", url))?;
    let (host_port, path) = match rest.find('/') {
        Some(idx) => (&rest[..idx], &rest[idx..]),
        None => (rest, "/"),
    };
    if host_port.is_empty() {
        return Err(format!("Missing host in URL: {}", url));
    }
    // Support IPv6 [::1]:7860 and IPv4/hostname host:port
    let (host, port) = if host_port.starts_with('[') {
        let rb = host_port
            .find(']')
            .ok_or_else(|| format!("Invalid IPv6 host in URL: {}", url))?;
        let h = &host_port[1..rb];
        let rem = &host_port[rb + 1..];
        let p = if let Some(ps) = rem.strip_prefix(':') {
            ps.parse::<u16>().map_err(|_| format!("Invalid port in URL: {}", url))?
        } else {
            80
        };
        (h.to_string(), p)
    } else if let Some((h, ps)) = host_port.rsplit_once(':') {
        let p = ps.parse::<u16>().map_err(|_| format!("Invalid port in URL: {}", url))?;
        (h.to_string(), p)
    } else {
        (host_port.to_string(), 80)
    };
    if host.is_empty() {
        return Err(format!("Empty host in URL: {}", url));
    }
    Ok(ParsedUrl {
        host,
        port,
        path_and_query: path.to_string(),
    })
}

fn connect_with_timeout(host: &str, port: u16, connect_timeout: Duration, io_timeout: Duration) -> Result<TcpStream, String> {
    let addrs: Vec<_> = (host, port)
        .to_socket_addrs()
        .map_err(|e| format!("DNS/address resolve {}:{}: {}", host, port, e))?
        .collect();
    if addrs.is_empty() {
        return Err(format!("No socket addresses for {}:{}", host, port));
    }
    let mut last_err = String::new();
    for addr in addrs {
        match TcpStream::connect_timeout(&addr, connect_timeout) {
            Ok(s) => {
                let _ = s.set_read_timeout(Some(io_timeout));
                let _ = s.set_write_timeout(Some(io_timeout));
                let _ = s.set_nodelay(true);
                return Ok(s);
            }
            Err(e) => last_err = e.to_string(),
        }
    }
    Err(format!("Connect {}:{} failed: {}", host, port, last_err))
}

struct HttpRespHead {
    status: u16,
    headers: HashMap<String, String>,
}

fn read_http_head<R: BufRead>(reader: &mut R) -> Result<HttpRespHead, String> {
    let mut status_line = String::new();
    let n = reader
        .read_line(&mut status_line)
        .map_err(|e| format!("read HTTP status: {}", e))?;
    if n == 0 {
        return Err("Remote server closed connection before response".to_string());
    }
    let parts: Vec<&str> = status_line.trim().split_whitespace().collect();
    let status = parts
        .get(1)
        .and_then(|s| s.parse::<u16>().ok())
        .ok_or_else(|| format!("Malformed HTTP status line: {}", status_line.trim()))?;
    let mut headers = HashMap::new();
    loop {
        let mut line = String::new();
        let r = reader
            .read_line(&mut line)
            .map_err(|e| format!("read HTTP headers: {}", e))?;
        if r == 0 {
            break;
        }
        let trimmed = line.trim_end_matches(['\r', '\n']);
        if trimmed.is_empty() {
            break;
        }
        if let Some((k, v)) = trimmed.split_once(':') {
            headers.insert(k.trim().to_ascii_lowercase(), v.trim().to_string());
        }
    }
    Ok(HttpRespHead { status, headers })
}

fn read_http_body_to_writer<R: BufRead, W: Write>(
    reader: &mut R,
    head: &HttpRespHead,
    writer: &mut W,
) -> Result<u64, String> {
    let is_chunked = head
        .headers
        .get("transfer-encoding")
        .is_some_and(|v| v.to_ascii_lowercase().contains("chunked"));
    let mut buf = vec![0u8; 64 * 1024];
    let mut total: u64 = 0;

    if is_chunked {
        loop {
            let mut size_line = String::new();
            let n = reader
                .read_line(&mut size_line)
                .map_err(|e| format!("read chunk size: {}", e))?;
            if n == 0 {
                break;
            }
            let hex = size_line.trim().split(';').next().unwrap_or("").trim();
            if hex.is_empty() {
                continue;
            }
            let mut rem = u64::from_str_radix(hex, 16)
                .map_err(|_| format!("invalid chunk size: {}", hex))?;
            if rem == 0 {
                let mut tr = String::new();
                loop {
                    tr.clear();
                    let tn = reader.read_line(&mut tr).unwrap_or(0);
                    if tn == 0 || tr.trim().is_empty() {
                        break;
                    }
                }
                break;
            }
            while rem > 0 {
                let to_read = (rem as usize).min(buf.len());
                reader
                    .read_exact(&mut buf[..to_read])
                    .map_err(|e| format!("read chunk data: {}", e))?;
                writer
                    .write_all(&buf[..to_read])
                    .map_err(|e| format!("write response data: {}", e))?;
                rem -= to_read as u64;
                total += to_read as u64;
            }
            let mut crlf = [0u8; 2];
            let _ = reader.read_exact(&mut crlf);
        }
    } else if let Some(cl_str) = head.headers.get("content-length") {
        let mut rem = cl_str.parse::<u64>().unwrap_or(0);
        while rem > 0 {
            let to_read = (rem as usize).min(buf.len());
            reader
                .read_exact(&mut buf[..to_read])
                .map_err(|e| format!("read response body: {}", e))?;
            writer
                .write_all(&buf[..to_read])
                .map_err(|e| format!("write response data: {}", e))?;
            rem -= to_read as u64;
            total += to_read as u64;
        }
    } else {
        loop {
            let n = reader
                .read(&mut buf)
                .map_err(|e| format!("read response stream: {}", e))?;
            if n == 0 {
                break;
            }
            writer
                .write_all(&buf[..n])
                .map_err(|e| format!("write response data: {}", e))?;
            total += n as u64;
        }
    }
    writer.flush().map_err(|e| format!("flush response: {}", e))?;
    Ok(total)
}

fn format_host_header(u: &ParsedUrl) -> String {
    if u.host.contains(':') {
        format!("[{}]:{}", u.host, u.port)
    } else {
        format!("{}:{}", u.host, u.port)
    }
}

pub fn http_request_json(
    method: &str,
    full_url: &str,
    token: &str,
    body_json: Option<&JsonValue>,
    connect_timeout: Duration,
    io_timeout: Duration,
) -> Result<(u16, JsonValue), String> {
    let u = parse_http_url(full_url)?;
    let mut stream = connect_with_timeout(&u.host, u.port, connect_timeout, io_timeout)?;
    let body_bytes = body_json
        .map(|v| v.to_json_string().into_bytes())
        .unwrap_or_default();

    let mut req = format!(
        "{} {} HTTP/1.1\r\nHost: {}\r\nConnection: close\r\nUser-Agent: h3rust-studio-cluster\r\n",
        method,
        u.path_and_query,
        format_host_header(&u)
    );
    if !token.trim().is_empty() {
        req.push_str(&format!("X-H3-Remote-Token: {}\r\n", token.trim()));
    }
    if body_json.is_some() {
        req.push_str("Content-Type: application/json; charset=utf-8\r\n");
    }
    req.push_str(&format!("Content-Length: {}\r\n\r\n", body_bytes.len()));

    stream
        .write_all(req.as_bytes())
        .map_err(|e| format!("write HTTP request header: {}", e))?;
    if !body_bytes.is_empty() {
        stream
            .write_all(&body_bytes)
            .map_err(|e| format!("write HTTP request body: {}", e))?;
    }
    stream.flush().map_err(|e| format!("flush HTTP request: {}", e))?;

    let mut reader = BufReader::new(stream);
    let head = read_http_head(&mut reader)?;
    let mut resp_bytes = Vec::new();
    read_http_body_to_writer(&mut reader, &head, &mut resp_bytes)?;
    let text = String::from_utf8_lossy(&resp_bytes);
    let parsed = json::parse_json(&text).unwrap_or_else(|_| {
        let mut m = JsonValue::obj();
        m.insert("raw".into(), JsonValue::Str(text.chars().take(500).collect()));
        JsonValue::from_obj(m)
    });
    Ok((head.status, parsed))
}

pub fn http_upload_file(
    full_url: &str,
    token: &str,
    file_path: &Path,
    connect_timeout: Duration,
    io_timeout: Duration,
) -> Result<(u16, JsonValue), String> {
    let u = parse_http_url(full_url)?;
    let meta = fs::metadata(file_path).map_err(|e| format!("stat {}: {}", file_path.display(), e))?;
    let file_len = meta.len();
    let mut f = File::open(file_path).map_err(|e| format!("open {}: {}", file_path.display(), e))?;
    let mut stream = connect_with_timeout(&u.host, u.port, connect_timeout, io_timeout)?;

    let mut req = format!(
        "PUT {} HTTP/1.1\r\nHost: {}\r\nConnection: close\r\nUser-Agent: h3rust-studio-cluster\r\nContent-Type: application/octet-stream\r\n",
        u.path_and_query,
        format_host_header(&u)
    );
    if !token.trim().is_empty() {
        req.push_str(&format!("X-H3-Remote-Token: {}\r\n", token.trim()));
    }
    req.push_str(&format!("Content-Length: {}\r\n\r\n", file_len));
    stream
        .write_all(req.as_bytes())
        .map_err(|e| format!("write upload header: {}", e))?;

    let mut buf = vec![0u8; 64 * 1024];
    loop {
        let n = f.read(&mut buf).map_err(|e| format!("read upload file: {}", e))?;
        if n == 0 {
            break;
        }
        stream
            .write_all(&buf[..n])
            .map_err(|e| format!("stream upload bytes: {}", e))?;
    }
    stream.flush().map_err(|e| format!("flush upload: {}", e))?;

    let mut reader = BufReader::new(stream);
    let head = read_http_head(&mut reader)?;
    let mut resp_bytes = Vec::new();
    read_http_body_to_writer(&mut reader, &head, &mut resp_bytes)?;
    let text = String::from_utf8_lossy(&resp_bytes);
    let parsed = json::parse_json(&text).unwrap_or_else(|_| JsonValue::Null);
    Ok((head.status, parsed))
}

pub fn http_download_file(
    full_url: &str,
    token: &str,
    dest_path: &Path,
    connect_timeout: Duration,
    io_timeout: Duration,
) -> Result<u16, String> {
    let u = parse_http_url(full_url)?;
    let mut stream = connect_with_timeout(&u.host, u.port, connect_timeout, io_timeout)?;
    let mut req = format!(
        "GET {} HTTP/1.1\r\nHost: {}\r\nConnection: close\r\nUser-Agent: h3rust-studio-cluster\r\n",
        u.path_and_query,
        format_host_header(&u)
    );
    if !token.trim().is_empty() {
        req.push_str(&format!("X-H3-Remote-Token: {}\r\n", token.trim()));
    }
    req.push_str("\r\n");
    stream
        .write_all(req.as_bytes())
        .map_err(|e| format!("write download header: {}", e))?;
    stream.flush().map_err(|e| format!("flush download header: {}", e))?;

    let mut reader = BufReader::new(stream);
    let head = read_http_head(&mut reader)?;
    if head.status != 200 {
        return Ok(head.status);
    }
    if let Some(parent) = dest_path.parent() {
        let _ = fs::create_dir_all(parent);
    }
    let tmp_path = dest_path.with_extension("part");
    let res = (|| -> Result<(), String> {
        let mut out = File::create(&tmp_path)
            .map_err(|e| format!("create {}: {}", tmp_path.display(), e))?;
        read_http_body_to_writer(&mut reader, &head, &mut out)?;
        Ok(())
    })();
    if let Err(e) = res {
        let _ = fs::remove_file(&tmp_path);
        return Err(e);
    }
    if dest_path.exists() {
        let _ = fs::remove_file(dest_path);
    }
    fs::rename(&tmp_path, dest_path)
        .map_err(|e| format!("rename {} -> {}: {}", tmp_path.display(), dest_path.display(), e))?;
    Ok(200)
}

// ============================================================================
// High-Level Client Calls (Main Studio -> Remote Studio)
// ============================================================================

#[derive(Debug, Clone)]
pub struct NodeProbeResult {
    pub node: RemoteNodeConfig,
    pub online: bool,
    pub error: Option<String>,
    pub gpus: Vec<GpuInfo>,
}

impl NodeProbeResult {
    pub fn to_json(&self) -> JsonValue {
        let mut m = match self.node.to_public_json() {
            JsonValue::Object(obj) => obj,
            _ => JsonValue::obj(),
        };
        m.insert("online".into(), JsonValue::Bool(self.online));
        m.insert(
            "error".into(),
            self.error.clone().map(JsonValue::Str).unwrap_or(JsonValue::Null),
        );
        m.insert(
            "gpus".into(),
            JsonValue::Array(self.gpus.iter().map(GpuInfo::to_json).collect()),
        );
        JsonValue::from_obj(m)
    }
}

pub fn probe_remote_node(node: &RemoteNodeConfig, timeout_ms: u64) -> NodeProbeResult {
    let url = format!("{}/api/remote/info", node.url.trim_end_matches('/'));
    let ct = Duration::from_millis(timeout_ms.clamp(300, 10_000));
    let rt = Duration::from_millis((timeout_ms * 2).clamp(1000, 15_000));

    match http_request_json("GET", &url, &node.token, None, ct, rt) {
        Ok((200, val)) => {
            let mut gpus = Vec::new();
            if let Some(arr) = val.get("gpus").and_then(JsonValue::as_array) {
                for g in arr {
                    let rbus = g.get_str("pci_bus").unwrap_or("").trim().to_ascii_uppercase();
                    if rbus.is_empty() {
                        continue;
                    }
                    if let Some(ref pinned) = node.gpu_pci_bus {
                        if !rbus.eq_ignore_ascii_case(pinned) {
                            continue;
                        }
                    }
                    gpus.push(GpuInfo {
                        device_id: g.get_i64("device_id").unwrap_or(0) as i32,
                        name: g.get_str("name").unwrap_or("Remote GPU").to_string(),
                        pci_bus: make_virtual_gpu_bus(&node.id, &rbus),
                        sm: g.get_str("sm").unwrap_or("").to_string(),
                        free_gib: g.get_f64("free_gib").unwrap_or(0.0),
                        total_gib: g.get_f64("total_gib").unwrap_or(0.0),
                        util_pct: g.get_u64("util_pct").map(|u| u as u32),
                        remote_node_id: Some(node.id.clone()),
                        remote_node_name: Some(node.name.clone()),
                        remote_pci_bus: Some(rbus),
                        online: true,
                    });
                }
            }
            NodeProbeResult {
                node: node.clone(),
                online: true,
                error: None,
                gpus,
            }
        }
        Ok((code, val)) => {
            let msg = val
                .get_str("error")
                .map(ToString::to_string)
                .unwrap_or_else(|| format!("HTTP {}", code));
            NodeProbeResult {
                node: node.clone(),
                online: false,
                error: Some(msg),
                gpus: Vec::new(),
            }
        }
        Err(e) => NodeProbeResult {
            node: node.clone(),
            online: false,
            error: Some(e),
            gpus: Vec::new(),
        },
    }
}

pub fn probe_all_remote_nodes(cfg: &AppConfig, include_disabled: bool, timeout_ms: u64) -> Vec<NodeProbeResult> {
    let nodes: Vec<RemoteNodeConfig> = load_remote_nodes(cfg)
        .into_iter()
        .filter(|n| include_disabled || n.enabled)
        .collect();
    if nodes.is_empty() {
        return Vec::new();
    }
    let mut handles = Vec::with_capacity(nodes.len());
    for n in nodes {
        handles.push(std::thread::spawn(move || {
            if !n.enabled {
                NodeProbeResult {
                    node: n,
                    online: false,
                    error: Some("disabled".to_string()),
                    gpus: Vec::new(),
                }
            } else {
                probe_remote_node(&n, timeout_ms)
            }
        }));
    }
    handles
        .into_iter()
        .filter_map(|h| h.join().ok())
        .collect()
}

pub fn remote_preview_plan(
    node: &RemoteNodeConfig,
    payload: &JsonValue,
) -> Result<JsonValue, String> {
    let url = format!("{}/api/remote/preview-plan", node.url.trim_end_matches('/'));
    let (status, val) = http_request_json(
        "POST",
        &url,
        &node.token,
        Some(payload),
        Duration::from_secs(3),
        Duration::from_secs(10),
    )?;
    if status == 200 {
        Ok(val)
    } else {
        Err(val
            .get_str("error")
            .unwrap_or("remote preview-plan failed")
            .to_string())
    }
}

pub fn remote_unload_worker(
    node: &RemoteNodeConfig,
    remote_pci_bus: Option<&str>,
) -> Result<(bool, Vec<String>), String> {
    let url = format!("{}/api/remote/worker/unload", node.url.trim_end_matches('/'));
    let mut body = JsonValue::obj();
    if let Some(b) = remote_pci_bus.filter(|s| !s.trim().is_empty()) {
        body.insert("gpu_pci_bus".into(), JsonValue::Str(b.trim().to_ascii_uppercase()));
    }
    let (status, val) = http_request_json(
        "POST",
        &url,
        &node.token,
        Some(&JsonValue::from_obj(body)),
        Duration::from_secs(3),
        Duration::from_secs(20),
    )?;
    if status != 200 {
        return Err(val
            .get_str("error")
            .unwrap_or("remote unload failed")
            .to_string());
    }
    let unloaded = val.get_bool("unloaded").unwrap_or(false);
    let gpus = val
        .get("unloaded_gpus")
        .and_then(JsonValue::as_array)
        .map(|arr| {
            arr.iter()
                .filter_map(JsonValue::as_str)
                .map(|b| make_virtual_gpu_bus(&node.id, b))
                .collect()
        })
        .unwrap_or_default();
    Ok((unloaded, gpus))
}

// ============================================================================
// Logical Remote Dispatch Spec (Main -> Remote)
// ============================================================================

#[derive(Debug, Clone)]
pub struct RemoteAssetRef {
    pub id: String,
    pub ext: String,
    pub local_path: PathBuf,
}

#[derive(Debug, Clone)]
pub struct RemoteDispatchSpec {
    pub node: RemoteNodeConfig,
    pub remote_pci_bus: String,
    pub gpu_name: String,
    pub rdna4_fast_mode: bool,
    pub take_snapshot: TakeRecord,
    pub prompt_file: PathBuf,
    pub assets_meta: Vec<RemoteAssetRef>,
}

impl RemoteDispatchSpec {
    pub fn build_assets_json(&self) -> JsonValue {
        let ext_of = |aid: &str| -> String {
            self.assets_meta
                .iter()
                .find(|a| a.id == aid)
                .map(|a| a.ext.clone())
                .unwrap_or_else(|| "bin".to_string())
        };
        let mk = |aid: &str| -> JsonValue {
            let mut m = JsonValue::obj();
            m.insert("id".into(), JsonValue::Str(aid.to_string()));
            m.insert("ext".into(), JsonValue::Str(ext_of(aid)));
            JsonValue::from_obj(m)
        };
        let a = &self.take_snapshot.assets;
        let mut obj = JsonValue::obj();
        obj.insert(
            "first_key".into(),
            a.first_key.as_deref().map(mk).unwrap_or(JsonValue::Null),
        );
        obj.insert(
            "last_key".into(),
            a.last_key.as_deref().map(mk).unwrap_or(JsonValue::Null),
        );
        obj.insert(
            "keys".into(),
            JsonValue::Array(
                a.keys
                    .iter()
                    .map(|k| {
                        let mut km = JsonValue::obj();
                        km.insert("id".into(), JsonValue::Str(k.asset.clone()));
                        km.insert("ext".into(), JsonValue::Str(ext_of(&k.asset)));
                        km.insert("frame_idx".into(), JsonValue::Number(k.frame_idx as f64));
                        km.insert("strength".into(), JsonValue::Number(k.strength));
                        JsonValue::from_obj(km)
                    })
                    .collect(),
            ),
        );
        obj.insert(
            "ref_images".into(),
            JsonValue::Array(a.ref_images.iter().map(|s| mk(s)).collect()),
        );
        obj.insert(
            "ref_videos".into(),
            JsonValue::Array(a.ref_videos.iter().map(|s| mk(s)).collect()),
        );
        obj.insert(
            "ref_audios".into(),
            JsonValue::Array(a.ref_audios.iter().map(|s| mk(s)).collect()),
        );
        obj.insert(
            "audio".into(),
            a.audio.as_deref().map(mk).unwrap_or(JsonValue::Null),
        );
        JsonValue::from_obj(obj)
    }

    pub fn build_spec_json(&self, combined_prompt: &str, neg_prompt: &str, keep_model: bool) -> JsonValue {
        let t = &self.take_snapshot;
        let mut m = JsonValue::obj();
        m.insert("gpu_pci_bus".into(), JsonValue::Str(self.remote_pci_bus.clone()));
        m.insert("gpu_name".into(), JsonValue::Str(self.gpu_name.clone()));
        m.insert("keep_model".into(), JsonValue::Bool(keep_model));
        m.insert("rdna4_fast_mode".into(), JsonValue::Bool(self.rdna4_fast_mode));
        m.insert("width".into(), JsonValue::Number(t.width as f64));
        m.insert("height".into(), JsonValue::Number(t.height as f64));
        m.insert("frames".into(), JsonValue::Number(t.frames as f64));
        m.insert("aligned_frames".into(), JsonValue::Number(t.aligned_frames as f64));
        m.insert("duration_mode".into(), JsonValue::Str(t.duration_mode.clone()));
        m.insert("duration_sec".into(), JsonValue::Number(t.duration_sec));
        m.insert("fps".into(), JsonValue::Number(t.fps as f64));
        m.insert("seed".into(), JsonValue::Number(t.seed as f64));
        m.insert("cfg".into(), JsonValue::Number(t.cfg));
        m.insert("param_mode".into(), JsonValue::Str(t.param_mode.clone()));
        m.insert("priority".into(), JsonValue::Str(t.priority.clone()));
        m.insert("audio_mode".into(), JsonValue::Str(t.audio_mode.clone()));
        m.insert("manual_params".into(), t.manual_params.clone());
        m.insert("combined_prompt".into(), JsonValue::Str(combined_prompt.to_string()));
        m.insert("negative_prompt".into(), JsonValue::Str(neg_prompt.to_string()));
        m.insert("assets".into(), self.build_assets_json());
        JsonValue::from_obj(m)
    }
}

pub fn collect_take_asset_refs(
    proj: &ProjectData,
    store: &ProjectStore,
    assets: &TakeAssets,
) -> Vec<RemoteAssetRef> {
    let mut ids = Vec::new();
    if let Some(ref id) = assets.first_key {
        ids.push(id.clone());
    }
    if let Some(ref id) = assets.last_key {
        ids.push(id.clone());
    }
    for k in &assets.keys {
        ids.push(k.asset.clone());
    }
    for id in &assets.ref_images {
        ids.push(id.clone());
    }
    for id in &assets.ref_videos {
        ids.push(id.clone());
    }
    for id in &assets.ref_audios {
        ids.push(id.clone());
    }
    if let Some(ref id) = assets.audio {
        ids.push(id.clone());
    }
    ids.sort();
    ids.dedup();

    let mut out = Vec::new();
    for id in ids {
        if let Ok((path, meta)) = store.asset_file_path(proj, &id) {
            if path.is_file() {
                out.push(RemoteAssetRef {
                    id: meta.id,
                    ext: meta.ext,
                    local_path: path,
                });
            }
        }
    }
    out
}

// ============================================================================
// Inbound Remote Server Configuration (Remote Studio side: /api/remote/*)
// ============================================================================

#[derive(Debug, Clone)]
pub struct RemoteServerConfig {
    pub allow_remote: bool,
    pub require_token: bool,
    pub token: String,
}

impl RemoteServerConfig {
    fn config_path(cfg: &AppConfig) -> PathBuf {
        cfg.data_dir.join("remote_server.json")
    }

    pub fn load(cfg: &AppConfig) -> Self {
        let mut sc = Self {
            allow_remote: cfg.remote_allow,
            require_token: !cfg.remote_token.trim().is_empty(),
            token: cfg.remote_token.trim().to_string(),
        };
        let p = Self::config_path(cfg);
        if let Ok(raw) = fs::read_to_string(&p) {
            if let Ok(v) = json::parse_json(&raw) {
                if let Some(a) = v.get_bool("allow_remote") {
                    sc.allow_remote = a;
                }
                if let Some(rt) = v.get_bool("require_token") {
                    sc.require_token = rt;
                }
                if let Some(tok) = v.get_str("token") {
                    sc.token = tok.trim().to_string();
                }
            }
        }
        sc
    }

    pub fn save(&self, cfg: &AppConfig) -> Result<(), String> {
        fs::create_dir_all(&cfg.data_dir).map_err(|e| format!("mkdir data_dir: {}", e))?;
        let mut m = JsonValue::obj();
        m.insert("allow_remote".into(), JsonValue::Bool(self.allow_remote));
        m.insert("require_token".into(), JsonValue::Bool(self.require_token));
        m.insert("token".into(), JsonValue::Str(self.token.clone()));
        fs::write(Self::config_path(cfg), JsonValue::from_obj(m).to_pretty_string())
            .map_err(|e| format!("save remote_server.json: {}", e))
    }

    pub fn to_public_json(&self) -> JsonValue {
        let mut m = JsonValue::obj();
        m.insert("allow_remote".into(), JsonValue::Bool(self.allow_remote));
        m.insert("require_token".into(), JsonValue::Bool(self.require_token));
        m.insert("has_token".into(), JsonValue::Bool(!self.token.trim().is_empty()));
        JsonValue::from_obj(m)
    }
}

pub fn check_remote_auth(req: &HttpRequest, cfg: &AppConfig) -> Result<(), (u16, String)> {
    let sc = RemoteServerConfig::load(cfg);
    if !sc.allow_remote {
        return Err((403, "Remote execution is disabled on this Studio instance.".to_string()));
    }
    let expected = sc.token.trim();
    if !sc.require_token || expected.is_empty() {
        return Ok(());
    }
    let provided = req
        .headers
        .get("x-h3-remote-token")
        .map(String::as_str)
        .or_else(|| {
            req.headers
                .get("authorization")
                .and_then(|v| v.strip_prefix("Bearer ").or_else(|| v.strip_prefix("bearer ")))
        })
        .unwrap_or("")
        .trim();
    if provided != expected {
        return Err((401, "Invalid or missing remote authentication token.".to_string()));
    }
    Ok(())
}

pub fn remote_cache_assets_dir(cfg: &AppConfig) -> PathBuf {
    cfg.data_dir.join("remote_cache").join("assets")
}

pub fn remote_jobs_dir(cfg: &AppConfig) -> PathBuf {
    cfg.data_dir.join("remote_jobs")
}

pub fn sanitize_sha256_id(s: &str) -> Result<String, String> {
    let clean = s.trim().to_ascii_lowercase();
    if clean.is_empty() || clean.len() > 128 || !clean.chars().all(|c| c.is_ascii_alphanumeric() || c == '_' || c == '-') {
        return Err("Invalid asset id".to_string());
    }
    Ok(clean)
}

pub fn sanitize_asset_ext(raw: &str) -> String {
    let clean: String = raw
        .trim()
        .trim_start_matches('.')
        .to_ascii_lowercase()
        .chars()
        .filter(|c| c.is_ascii_alphanumeric())
        .take(8)
        .collect();
    if clean.is_empty() {
        "bin".to_string()
    } else {
        clean
    }
}

pub fn remote_cached_asset_path(cfg: &AppConfig, sha_id: &str, ext: &str) -> Result<PathBuf, String> {
    let id = sanitize_sha256_id(sha_id)?;
    let ex = sanitize_asset_ext(ext);
    Ok(remote_cache_assets_dir(cfg).join(format!("{}.{}", id, ex)))
}

/// Build a synthetic ProjectData + TakeRecord backed by `studio_data/remote_cache/assets/`
/// so Remote Studio can call the exact same `resolve_generation_plan()`!
pub fn build_remote_synthetic_plan_inputs(
    cfg: &AppConfig,
    body: &JsonValue,
    take_id: &str,
) -> Result<(ProjectData, ProjectStore, TakeRecord, String), String> {
    let cache_proj_id = "_remote_cache";
    let cache_root = cfg.data_dir.join("remote_cache");
    let cache_assets = cache_root.join("assets");
    let _ = fs::create_dir_all(&cache_assets);

    // ProjectStore resolves `<data_dir>/projects/<pid>/assets/<file>` -> so for synthetic
    // resolution we create a tiny ProjectStore rooted at `remote_cache` where `projects/_remote_cache/assets`
    // maps cleanly, OR simpler: put remote cached assets inside `remote_cache/projects/_remote_cache/assets`!
    // Wait: let's keep `remote_cache_assets_dir(cfg)` = `data_dir/remote_cache/projects/_remote_cache/assets`
    //? No! We can just construct `ProjectStore` with `remote_cache` and let `remote_cache_assets_dir` point
    // to `data_dir/remote_cache/projects/_remote_cache/assets` so `store.asset_path("_remote_cache", meta)` matches 100%!
    let _ = cache_proj_id;
    let _ = cache_assets;

    let synth_store = ProjectStore::new(&cache_root)?;
    let synth_assets_dir = cache_root
        .join("projects")
        .join(cache_proj_id)
        .join("assets");
    let _ = fs::create_dir_all(&synth_assets_dir);

    let mut asset_map: BTreeMap<String, AssetMeta> = BTreeMap::new();
    let mut register_asset = |v: &JsonValue| -> Option<String> {
        let id = sanitize_sha256_id(v.get_str("id")?).ok()?;
        let ext = sanitize_asset_ext(v.get_str("ext").unwrap_or("bin"));
        // Copy or link from remote_cache/assets into projects/_remote_cache/assets if needed
        let flat_path = remote_cache_assets_dir(cfg).join(format!("{}.{}", id, ext));
        let proj_path = synth_assets_dir.join(format!("{}.{}", id, ext));
        if !proj_path.is_file() && flat_path.is_file() {
            let _ = fs::hard_link(&flat_path, &proj_path)
                .or_else(|_| fs::copy(&flat_path, &proj_path).map(|_| ()));
        }
        asset_map.insert(
            id.clone(),
            AssetMeta {
                id: id.clone(),
                kind: "remote".to_string(),
                orig_name: format!("{}.{}", id, ext),
                ext,
                size: fs::metadata(&proj_path).map(|m| m.len()).unwrap_or(0),
                created_at: 0,
                prompt: String::new(),
                negative_prompt: String::new(),
            },
        );
        Some(id)
    };

    let mut take_assets = TakeAssets::default();
    if let Some(av) = body.get("assets") {
        if let Some(fk) = av.get("first_key") {
            take_assets.first_key = register_asset(fk);
        }
        if let Some(lk) = av.get("last_key") {
            take_assets.last_key = register_asset(lk);
        }
        if let Some(arr) = av.get("keys").and_then(JsonValue::as_array) {
            for k in arr {
                if let Some(aid) = register_asset(k) {
                    take_assets.keys.push(KeyframeEntry {
                        asset: aid,
                        frame_idx: k.get_u64("frame_idx").unwrap_or(0) as usize,
                        strength: k.get_f64("strength").unwrap_or(1.0),
                    });
                }
            }
        }
        if let Some(arr) = av.get("ref_images").and_then(JsonValue::as_array) {
            for item in arr {
                if let Some(aid) = register_asset(item) {
                    take_assets.ref_images.push(aid);
                }
            }
        }
        if let Some(arr) = av.get("ref_videos").and_then(JsonValue::as_array) {
            for item in arr {
                if let Some(aid) = register_asset(item) {
                    take_assets.ref_videos.push(aid);
                }
            }
        }
        if let Some(arr) = av.get("ref_audios").and_then(JsonValue::as_array) {
            for item in arr {
                if let Some(aid) = register_asset(item) {
                    take_assets.ref_audios.push(aid);
                }
            }
        }
        if let Some(au) = av.get("audio") {
            take_assets.audio = register_asset(au);
        }
    }

    let fps = (body.get_u64("fps").unwrap_or(24) as usize).clamp(8, 60);
    let width = (body.get_u64("width").unwrap_or(1280) as usize).clamp(256, 1920);
    let height = (body.get_u64("height").unwrap_or(704) as usize).clamp(256, 1920);
    let frames = body.get_u64("frames").unwrap_or(120) as usize;
    let aligned_frames = body
        .get_u64("aligned_frames")
        .map(|n| n as usize)
        .unwrap_or_else(|| crate::engine::align_h3_frames(frames));
    let combined_prompt = body.get_str("combined_prompt").unwrap_or("").to_string();
    let neg_prompt = body.get_str("negative_prompt").unwrap_or("").to_string();

    // Resolve actual GPU name from local GPUs so RDNA4 gating works accurately on Remote!
    let req_bus = body
        .get_str("gpu_pci_bus")
        .unwrap_or("")
        .trim()
        .to_ascii_uppercase();
    let local_gpus = detect_local_gpus(cfg);
    let gpu_name = local_gpus
        .iter()
        .find(|g| g.pci_bus.eq_ignore_ascii_case(&req_bus))
        .map(|g| g.name.clone())
        .or_else(|| body.get_str("gpu_name").map(ToString::to_string))
        .unwrap_or_default();

    let take = TakeRecord {
        id: take_id.to_string(),
        job_id: None,
        cut_id: "remote".to_string(),
        cut_number: 0,
        cut_name: "Remote Job".to_string(),
        created_at: crate::store::now_unix_secs(),
        status: "running".to_string(),
        width,
        height,
        duration_mode: body.get_str("duration_mode").unwrap_or("frames").to_string(),
        frames,
        aligned_frames,
        duration_sec: body
            .get_f64("duration_sec")
            .unwrap_or(aligned_frames as f64 / fps.max(1) as f64),
        fps,
        seed: body.get_u64("seed").unwrap_or(42),
        cfg: body.get_f64("cfg").unwrap_or(1.0),
        system_prompt_id: String::new(),
        system_prompt: String::new(),
        prompt: combined_prompt.clone(),
        negative_prompt: neg_prompt,
        enhanced_prompt: None,
        enhanced_negative_prompt: None,
        auto_enhance: Some(false),
        enhance_style: None,
        param_mode: body.get_str("param_mode").unwrap_or("auto").to_string(),
        priority: body.get_str("priority").unwrap_or("balanced").to_string(),
        audio_mode: body.get_str("audio_mode").unwrap_or("auto").to_string(),
        manual_params: body
            .get("manual_params")
            .cloned()
            .unwrap_or_else(|| JsonValue::from_obj(JsonValue::obj())),
        gpu_pci_bus: req_bus,
        gpu_name,
        assets: take_assets,
        link_source: None,
        last_key_link_source: None,
        resolved_model: String::new(),
        resolved_lora: String::new(),
        resolved_args: Vec::new(),
        elapsed_sec: 0.0,
        error: None,
        video_preview: None,
        video_master: None,
        audio_wav: None,
        thumb: None,
    };

    let proj = ProjectData {
        id: cache_proj_id.to_string(),
        name: "Remote Cache".to_string(),
        work_title: String::new(),
        comment: String::new(),
        script: String::new(),
        script_history: Vec::new(),
        previz_history: Vec::new(),
        revision: 1,
        created_at: 0,
        updated_at: 0,
        default_width: width,
        default_height: height,
        default_fps: fps,
        render_width: None,
        render_height: None,
        render_fps: None,
        last_selected_cut_id: None,
        sequence_edit: crate::store::SequenceEditConfig::default(),
        cuts: vec![CutRecord::new("remote".to_string(), 0, "Remote".to_string(), 0)],
        deleted_cuts: Vec::new(),
        assets: asset_map,
        takes: Vec::new(),
        renders: Vec::new(),
    };

    Ok((proj, synth_store, take, combined_prompt))
}

pub fn build_remote_info_json(cfg: &AppConfig, jobs: &crate::engine::JobManager) -> JsonValue {
    let gpus = detect_local_gpus(cfg);
    let inv = ModelInventory::scan(cfg);
    let mut m = JsonValue::obj();
    m.insert("ok".into(), JsonValue::Bool(true));
    m.insert("h3rust_ok".into(), JsonValue::Bool(cfg.h3rust_exe.is_file()));
    m.insert(
        "gpus".into(),
        JsonValue::Array(
            gpus.iter()
                .map(|g| {
                    let mut gm = match g.to_json() {
                        JsonValue::Object(o) => o,
                        _ => JsonValue::obj(),
                    };
                    let key = normalize_gpu_key(&g.pci_bus);
                    gm.insert(
                        "has_active_jobs".into(),
                        JsonValue::Bool(jobs.has_active_jobs_on_gpu(&key)),
                    );
                    gm.insert("worker".into(), jobs.worker_status_for_gpu_json(&key));
                    JsonValue::from_obj(gm)
                })
                .collect(),
        ),
    );
    m.insert("workers".into(), jobs.workers_status_json());
    m.insert("models".into(), inv.to_json());
    JsonValue::from_obj(m)
}

pub fn cleanup_stale_remote_jobs(cfg: &AppConfig) {
    let dir = remote_jobs_dir(cfg);
    if let Ok(entries) = fs::read_dir(&dir) {
        for e in entries.flatten() {
            let p = e.path();
            if p.is_dir() {
                let _ = fs::remove_dir_all(&p);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn node_id_and_url_validation() {
        assert_eq!(sanitize_node_id("PC-5070Ti").unwrap(), "pc-5070ti");
        assert!(sanitize_node_id("local").is_err());
        assert!(sanitize_node_id("bad@id").is_err());
        assert_eq!(
            normalize_node_url("192.168.1.50:7860/").unwrap(),
            "http://192.168.1.50:7860"
        );
        assert_eq!(
            parse_remote_gpu_key("pc-5070ti@01"),
            Some(("pc-5070ti".to_string(), "01".to_string()))
        );
        assert_eq!(parse_remote_gpu_key("03"), None);
    }
}
