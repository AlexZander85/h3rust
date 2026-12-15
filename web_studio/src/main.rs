mod config;
mod engine;
mod enhancer;
mod http;
mod json;
mod mcp;
mod media;
mod remote;
mod sha256;
mod store;
mod zip_io;

use config::AppConfig;
use engine::{JobManager, JobMeta, ModelInventory, PendingEnhance, align_h3_frames, detect_gpus, resolve_generation_plan, system_prompt_presets_json};
use enhancer::{EnhanceContext, EnhancerConfig};
use http::{HttpRequest, read_request_with_spool_dir, send_bytes, send_error, send_file, send_json};
use json::JsonValue;
use std::collections::{BTreeMap, HashSet};
use std::fs;
use std::io::Write;
use std::net::{TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::thread;
use store::{CutLinkSource, CutRecord, ProjectData, ProjectStore, SfxFileEntry, TakeAssets, TakeRecord, append_revision_line, encode_dialogue_param, format_unix_iso, make_unique_id, now_unix_secs, sanitize_id};

const INDEX_HTML: &str = include_str!("../web/index.html");
const STYLE_CSS: &str = include_str!("../web/style.css");
const I18N_JS: &str = include_str!("../web/i18n.js");
const APP_JS: &str = include_str!("../web/app.js");

pub(crate) struct AppState {
    pub cfg: Arc<AppConfig>,
    pub store: Arc<Mutex<ProjectStore>>,
    pub jobs: Arc<JobManager>,
    pub mcp: Arc<mcp::McpState>,
}

fn main() {
    let cfg = Arc::new(AppConfig::load());
    let addr = format!("{}:{}", cfg.host, cfg.port);
    // Bind the listening socket BEFORE touching studio_data / remote_jobs so a duplicate launch
    // fails fast on port conflict without interrupting or wiping an active Studio instance (A06).
    let listener = TcpListener::bind(&addr).unwrap_or_else(|e| {
        eprintln!("[ERROR] Failed to bind {}: {}", addr, e);
        std::process::exit(1);
    });
    let store = ProjectStore::new(&cfg.data_dir).unwrap_or_else(|e| {
        eprintln!("[ERROR] Failed to initialize studio_data: {}", e);
        std::process::exit(1);
    });
    let recovered = store.recover_stale_takes();
    if recovered > 0 {
        println!("[Startup] Recovered {} interrupted running/queued take(s) -> cancelled", recovered);
    }
    remote::cleanup_stale_remote_jobs(&cfg);
    let state = Arc::new(AppState {
        cfg: Arc::clone(&cfg),
        store: Arc::new(Mutex::new(store)),
        jobs: JobManager::new(),
        mcp: Arc::new(mcp::McpState::new()),
    });

    println!("============================================================================");
    println!("  h3rust Web Studio Server");
    println!("  URL        : http://{}:{}", cfg.host, cfg.port);
    println!("  MCP URL    : http://{}:{}/mcp", cfg.host, cfg.port);
    println!(
        "  h3rust.exe : {} ({})",
        cfg.h3rust_exe.display(),
        if cfg.h3rust_exe.is_file() { "OK" } else { "NOT FOUND" }
    );
    println!("  ffmpeg     : {}", cfg.ffmpeg_exe.display());
    println!(
        "  models_dir : {}",
        cfg.models_dir
            .as_ref()
            .map(|p| p.display().to_string())
            .unwrap_or_else(|| "(auto-detect)".to_string())
    );
    println!("  data_dir   : {}", cfg.data_dir.display());
    if let Some(ref ef) = cfg.env_file_used {
        println!("  .env       : {}", ef.display());
    }
    println!("============================================================================");

    for conn in listener.incoming() {
        let Ok(stream) = conn else { continue };
        let st = Arc::clone(&state);
        thread::spawn(move || handle_client(stream, st));
    }
}

fn serve_web_asset(stream: &mut TcpStream, cfg: &AppConfig, file: &str, mime: &str, embedded: &str) {
    // Allow live override if `web/<file>` sits next to the executable
    let override_path = cfg.exe_dir.join("web").join(file);
    if override_path.is_file() {
        if let Ok(bytes) = fs::read(&override_path) {
            send_bytes(stream, 200, "OK", mime, &bytes);
            return;
        }
    }
    send_bytes(stream, 200, "OK", mime, embedded.as_bytes());
}

struct TempFileGuard(Option<PathBuf>);
impl Drop for TempFileGuard {
    fn drop(&mut self) {
        if let Some(p) = self.0.take() {
            let _ = fs::remove_file(p);
        }
    }
}

fn handle_client(mut stream: TcpStream, state: Arc<AppState>) {
    let req = match read_request_with_spool_dir(&mut stream, Some(&state.cfg.data_dir)) {
        Ok(r) => r,
        Err(_) => return,
    };
    let _tmp_guard = TempFileGuard(req.body_file.clone());

    // Streamable HTTP MCP endpoint (/mcp)
    if req.path == "/mcp" || req.path == "/mcp/" {
        mcp::handle_mcp_request(&mut stream, &req, &state);
        return;
    }

    // Static Web Studio UI
    if req.method == "GET" {
        match req.path.as_str() {
            "/" | "/index.html" => {
                serve_web_asset(&mut stream, &state.cfg, "index.html", "text/html; charset=utf-8", INDEX_HTML);
                return;
            }
            "/style.css" => {
                serve_web_asset(&mut stream, &state.cfg, "style.css", "text/css; charset=utf-8", STYLE_CSS);
                return;
            }
            "/i18n.js" => {
                serve_web_asset(&mut stream, &state.cfg, "i18n.js", "application/javascript; charset=utf-8", I18N_JS);
                return;
            }
            "/app.js" => {
                serve_web_asset(&mut stream, &state.cfg, "app.js", "application/javascript; charset=utf-8", APP_JS);
                return;
            }
            _ => {}
        }
    }

    let segs: Vec<&str> = req
        .path
        .trim_matches('/')
        .split('/')
        .filter(|s| !s.is_empty())
        .collect();

    if segs.first().copied() != Some("api") {
        send_error(&mut stream, 404, "not found");
        return;
    }

    match (req.method.as_str(), segs.as_slice()) {
        ("GET", ["api", "system"]) => handle_system(&mut stream, &state),
        ("GET", ["api", "enhancer", "config"]) => {
            let ecfg = EnhancerConfig::load(&state.cfg);
            send_json(&mut stream, 200, &ecfg.to_public_json());
        }
        ("POST", ["api", "enhancer", "config"]) => handle_save_enhancer_config(&mut stream, &req, &state),
        ("POST", ["api", "enhancer", "probe"]) => handle_probe_enhancer(&mut stream, &req, &state),
        ("GET", ["api", "gpus"]) => {
            let gpus = detect_gpus(&state.cfg);
            let mut m = JsonValue::obj();
            m.insert("gpus".into(), JsonValue::Array(gpus.iter().map(|g| g.to_json()).collect()));
            m.insert("worker".into(), state.jobs.worker_status_json());
            m.insert("workers".into(), state.jobs.workers_status_json());
            send_json(&mut stream, 200, &JsonValue::from_obj(m));
        }
        ("GET", ["api", "worker", "status"]) => {
            let mut m = JsonValue::obj();
            m.insert("worker".into(), state.jobs.worker_status_json());
            m.insert("workers".into(), state.jobs.workers_status_json());
            if let Some(bus) = req.query.get("gpu_pci_bus").filter(|s| !s.trim().is_empty()) {
                m.insert("gpu_worker".into(), state.jobs.worker_status_for_gpu_json(bus));
            }
            send_json(&mut stream, 200, &JsonValue::from_obj(m));
        }
        ("POST", ["api", "worker", "unload"]) => {
            let body = parse_body_json(&req).ok();
            let target_gpu = body
                .as_ref()
                .and_then(|b| b.get_str("gpu_pci_bus"))
                .filter(|s| !s.trim().is_empty());
            match state.jobs.unload_worker(&state.cfg, target_gpu) {
                Ok((unloaded, unloaded_gpus)) => {
                    let gpus = detect_gpus(&state.cfg);
                    let was_gpu = unloaded_gpus.first().cloned();
                    let mut m = JsonValue::obj();
                    m.insert("ok".into(), JsonValue::Bool(true));
                    m.insert("unloaded".into(), JsonValue::Bool(unloaded));
                    m.insert(
                        "was_gpu".into(),
                        was_gpu.map(JsonValue::Str).unwrap_or(JsonValue::Null),
                    );
                    m.insert(
                        "unloaded_gpus".into(),
                        JsonValue::Array(unloaded_gpus.into_iter().map(JsonValue::Str).collect()),
                    );
                    m.insert("worker".into(), state.jobs.worker_status_json());
                    m.insert("workers".into(), state.jobs.workers_status_json());
                    m.insert("gpus".into(), JsonValue::Array(gpus.iter().map(|g| g.to_json()).collect()));
                    m.insert("queue".into(), state.jobs.queue_snapshot_json());
                    send_json(&mut stream, 200, &JsonValue::from_obj(m));
                }
                Err(e) => send_error(&mut stream, 409, &e),
            }
        }
        ("GET", ["api", "projects"]) => handle_list_projects(&mut stream, &state),
        ("POST", ["api", "projects"]) => handle_create_project(&mut stream, &req, &state),
        ("GET", ["api", "projects", pid]) => handle_get_project(&mut stream, pid, &state),
        ("GET", ["api", "projects", pid, "review-summary"]) => handle_get_review_summary(&mut stream, pid, &req, &state),
        ("GET", ["api", "projects", pid, "backup-info"]) => handle_backup_info(&mut stream, pid, &state),
        ("GET", ["api", "projects", pid, "backup"]) => handle_backup_project(&mut stream, pid, &req, &state),
        ("POST", ["api", "projects", pid, "restore"]) => handle_restore_project(&mut stream, pid, &req, &state),
        ("PATCH", ["api", "projects", pid]) => handle_update_project(&mut stream, pid, &req, &state),
        ("DELETE", ["api", "projects", pid]) => handle_delete_project(&mut stream, pid, &state),
        ("POST", ["api", "projects", pid, "cuts"]) => handle_create_cut(&mut stream, pid, &req, &state),
        ("PATCH", ["api", "projects", pid, "cuts", cid]) => handle_update_cut(&mut stream, pid, cid, &req, &state),
        ("DELETE", ["api", "projects", pid, "cuts", cid]) => handle_delete_cut(&mut stream, pid, cid, &state),
        ("POST", ["api", "projects", pid, "assets"]) => handle_upload_asset(&mut stream, pid, &req, &state),
        ("GET", ["api", "projects", pid, "assets", aid]) => handle_get_asset(&mut stream, pid, aid, &req, &state),
        ("PATCH", ["api", "projects", pid, "assets", aid]) => handle_update_asset(&mut stream, pid, aid, &req, &state),
        ("GET", ["api", "projects", pid, "outputs", fname]) => handle_get_project_file(&mut stream, pid, "outputs", fname, &req, &state),
        ("GET", ["api", "projects", pid, "renders", fname]) => handle_get_project_file(&mut stream, pid, "renders", fname, &req, &state),
        ("POST", ["api", "projects", pid, "preview-plan"]) => handle_preview_plan(&mut stream, pid, &req, &state),
        ("POST", ["api", "projects", pid, "enhance-prompt"]) => handle_enhance_prompt(&mut stream, pid, &req, &state),
        ("POST", ["api", "projects", pid, "generate"]) => handle_generate(&mut stream, pid, &req, &state),
        ("POST", ["api", "projects", pid, "takes", "upload"]) => handle_upload_take_video(&mut stream, pid, &req, &state),
        ("POST", ["api", "projects", pid, "takes", "delete"]) => handle_delete_takes(&mut stream, pid, &req, &state),
        ("POST", ["api", "projects", pid, "extract-frame"]) => handle_extract_frame(&mut stream, pid, &req, &state),
        ("GET", ["api", "projects", pid, "sequence-edit"]) => handle_get_sequence_edit(&mut stream, pid, &state),
        ("PUT", ["api", "projects", pid, "sequence-edit"]) => handle_put_sequence_edit(&mut stream, pid, &req, &state),
        ("POST", ["api", "projects", pid, "render-sequence"]) => handle_render_sequence(&mut stream, pid, &req, &state),
        ("DELETE", ["api", "projects", pid, "renders", rid]) => handle_delete_render(&mut stream, pid, rid, &state),
        ("GET", ["api", "queue"]) => {
            send_json(&mut stream, 200, &state.jobs.queue_snapshot_json());
        }
        ("POST", ["api", "queue", "clear"]) => {
            let body = if req.body.is_empty() {
                JsonValue::from_obj(JsonValue::obj())
            } else {
                match parse_body_json(&req) {
                    Ok(b) => b,
                    Err(e) => {
                        send_error(&mut stream, 400, &format!("invalid JSON body: {}", e));
                        return;
                    }
                }
            };
            let target_gpu = body
                .get_str("gpu_pci_bus")
                .map(str::trim)
                .filter(|s| !s.is_empty());
            let clear_all = body.get_bool("all").unwrap_or(false);
            if target_gpu.is_none() && !clear_all {
                send_error(
                    &mut stream,
                    400,
                    "Specify gpu_pci_bus or set all=true to clear all waiting queues",
                );
                return;
            }
            let cleared = state.jobs.cancel_all_queued(&state.store, target_gpu);
            let mut m = JsonValue::obj();
            m.insert("ok".into(), JsonValue::Bool(true));
            m.insert("cleared".into(), JsonValue::Number(cleared as f64));
            m.insert("queue".into(), state.jobs.queue_snapshot_json());
            send_json(&mut stream, 200, &JsonValue::from_obj(m));
        }
        ("GET", ["api", "jobs"]) => {
            let mut m = JsonValue::obj();
            m.insert("jobs".into(), state.jobs.list_jobs_json());
            m.insert("queue".into(), state.jobs.queue_snapshot_json());
            send_json(&mut stream, 200, &JsonValue::from_obj(m));
        }
        ("GET", ["api", "jobs", jid]) => {
            if let Some(j) = state.jobs.get_job_json(jid) {
                send_json(&mut stream, 200, &j);
            } else {
                let persisted = {
                    let st = state.store.lock().unwrap();
                    st.find_take_by_job_id(jid)
                };
                if let Some((proj_id, take, resolved_by)) = persisted {
                    let mut jm = JsonValue::obj();
                    jm.insert(
                        "job_id".into(),
                        take.job_id.map(JsonValue::Str).unwrap_or(JsonValue::Null),
                    );
                    jm.insert("resolved_by".into(), JsonValue::Str(resolved_by.to_string()));
                    jm.insert("project_id".into(), JsonValue::Str(proj_id));
                    jm.insert("take_id".into(), JsonValue::Str(take.id));
                    jm.insert("cut_id".into(), JsonValue::Str(take.cut_id));
                    jm.insert("cut_number".into(), JsonValue::Number(take.cut_number as f64));
                    jm.insert("status".into(), JsonValue::Str(take.status));
                    jm.insert("created_at".into(), JsonValue::Number(take.created_at as f64));
                    jm.insert("elapsed_sec".into(), JsonValue::Number(take.elapsed_sec));
                    if let Some(err) = take.error {
                        jm.insert("error".into(), JsonValue::Str(err));
                    }
                    jm.insert("recovered_after_restart".into(), JsonValue::Bool(true));
                    send_json(&mut stream, 200, &JsonValue::from_obj(jm));
                } else {
                    send_error(&mut stream, 404, "job not found");
                }
            }
        }
        ("POST", ["api", "jobs", jid, "cancel"]) => match state.jobs.cancel_job(jid, &state.store) {
            Ok(immediate) => {
                let mut m = JsonValue::obj();
                m.insert("ok".into(), JsonValue::Bool(true));
                m.insert("immediate".into(), JsonValue::Bool(immediate));
                m.insert("queue".into(), state.jobs.queue_snapshot_json());
                send_json(&mut stream, 200, &JsonValue::from_obj(m));
            }
            Err(e) => send_error(&mut stream, 404, &e),
        },
        // Virtual Queue / Remote Node management API (Main Studio)
        ("GET", ["api", "remote-nodes"]) => handle_list_remote_nodes(&mut stream, &req, &state),
        ("POST", ["api", "remote-nodes"]) => handle_upsert_remote_node(&mut stream, &req, &state),
        ("DELETE", ["api", "remote-nodes", nid]) => handle_delete_remote_node(&mut stream, nid, &state),
        ("POST", ["api", "remote-nodes", nid, "probe"]) => handle_probe_remote_node(&mut stream, nid, &state),
        ("GET", ["api", "remote-server-config"]) => {
            let sc = remote::RemoteServerConfig::load(&state.cfg);
            send_json(&mut stream, 200, &sc.to_public_json());
        }
        ("POST", ["api", "remote-server-config"]) => handle_save_remote_server_config(&mut stream, &req, &state),
        // Inbound Remote Execution API (Remote Studio worker endpoints)
        ("GET", ["api", "remote", "info"]) => handle_remote_info(&mut stream, &req, &state),
        ("POST", ["api", "remote", "preview-plan"]) => handle_remote_preview_plan(&mut stream, &req, &state),
        ("POST", ["api", "remote", "assets", "check"]) => handle_remote_assets_check(&mut stream, &req, &state),
        ("PUT", ["api", "remote", "assets", sha]) => handle_remote_asset_upload(&mut stream, sha, &req, &state),
        ("POST", ["api", "remote", "jobs"]) => handle_remote_submit_job(&mut stream, &req, &state),
        ("GET", ["api", "remote", "jobs", rjid]) => handle_remote_get_job(&mut stream, rjid, &req, &state),
        ("POST", ["api", "remote", "jobs", rjid, "cancel"]) => handle_remote_cancel_job(&mut stream, rjid, &req, &state),
        ("GET", ["api", "remote", "jobs", rjid, "outputs", kind]) => handle_remote_get_output(&mut stream, rjid, kind, &req, &state),
        ("DELETE", ["api", "remote", "jobs", rjid]) => handle_remote_delete_job(&mut stream, rjid, &req, &state),
        ("POST", ["api", "remote", "worker", "unload"]) => handle_remote_unload_worker(&mut stream, &req, &state),
        _ => send_error(&mut stream, 404, "unknown api endpoint"),
    }
}

fn parse_body_json(req: &HttpRequest) -> Result<JsonValue, String> {
    let s = std::str::from_utf8(&req.body).map_err(|_| "invalid utf8 body".to_string())?;
    json::parse_json(s)
}

fn handle_system(stream: &mut TcpStream, state: &AppState) {
    let gpus = detect_gpus(&state.cfg);
    let inv = ModelInventory::scan(&state.cfg);
    let mut m = JsonValue::obj();
    m.insert("host".into(), JsonValue::Str(state.cfg.host.clone()));
    m.insert("port".into(), JsonValue::Number(state.cfg.port as f64));
    m.insert(
        "h3rust_exe".into(),
        JsonValue::Str(state.cfg.h3rust_exe.to_string_lossy().to_string()),
    );
    m.insert("h3rust_found".into(), JsonValue::Bool(state.cfg.h3rust_exe.is_file()));
    m.insert(
        "ffmpeg_exe".into(),
        JsonValue::Str(state.cfg.ffmpeg_exe.to_string_lossy().to_string()),
    );
    m.insert(
        "data_dir".into(),
        JsonValue::Str(state.cfg.data_dir.to_string_lossy().to_string()),
    );
    m.insert(
        "cond_cache_dir".into(),
        JsonValue::Str(state.cfg.cond_cache_dir.to_string_lossy().to_string()),
    );
    m.insert(
        "env_file".into(),
        state
            .cfg
            .env_file_used
            .as_ref()
            .map(|p| JsonValue::Str(p.to_string_lossy().to_string()))
            .unwrap_or(JsonValue::Null),
    );
    m.insert("gpus".into(), JsonValue::Array(gpus.iter().map(|g| g.to_json()).collect()));
    m.insert(
        "remote_nodes".into(),
        JsonValue::Array(
            remote::load_remote_nodes(&state.cfg)
                .iter()
                .map(remote::RemoteNodeConfig::to_public_json)
                .collect(),
        ),
    );
    m.insert("models".into(), inv.to_json());
    m.insert("system_prompts".into(), system_prompt_presets_json());
    m.insert("enhancer".into(), EnhancerConfig::load(&state.cfg).to_public_json());
    m.insert("worker".into(), state.jobs.worker_status_json());
    m.insert("workers".into(), state.jobs.workers_status_json());
    m.insert("queue".into(), state.jobs.queue_snapshot_json());
    m.insert(
        "running_job_id".into(),
        state
            .jobs
            .has_running_job()
            .map(JsonValue::Str)
            .unwrap_or(JsonValue::Null),
    );
    send_json(stream, 200, &JsonValue::from_obj(m));
}

fn handle_list_projects(stream: &mut TcpStream, state: &AppState) {
    let st = state.store.lock().unwrap();
    let mut projects = match st.list_projects() {
        Ok(p) => p,
        Err(e) => {
            send_error(stream, 500, &e);
            return;
        }
    };
    if projects.is_empty() {
        if let Ok(def) = st.create_project("デフォルトプロジェクト", 1280, 704, 24) {
            projects.push(def);
        }
    }
    let mut m = JsonValue::obj();
    m.insert(
        "projects".into(),
        JsonValue::Array(projects.iter().map(|p| p.summary_json()).collect()),
    );
    send_json(stream, 200, &JsonValue::from_obj(m));
}

fn handle_create_project(stream: &mut TcpStream, req: &HttpRequest, state: &AppState) {
    let body = match parse_body_json(req) {
        Ok(b) => b,
        Err(e) => {
            send_error(stream, 400, &e);
            return;
        }
    };
    let name = body.get_str("name").unwrap_or("新規プロジェクト");
    let width = body.get_u64("default_width").unwrap_or(1280) as usize;
    let height = body.get_u64("default_height").unwrap_or(704) as usize;
    let fps = body.get_u64("default_fps").unwrap_or(24) as usize;
    let st = state.store.lock().unwrap();
    match st.create_project(name, width, height, fps) {
        Ok(p) => send_json(stream, 201, &p.to_json()),
        Err(e) => send_error(stream, 500, &e),
    }
}

fn handle_get_project(stream: &mut TcpStream, pid: &str, state: &AppState) {
    let st = state.store.lock().unwrap();
    match st.load_project(pid) {
        Ok(mut p) => {
            p.cuts.sort_by_key(|c| c.number);
            // Strictly read-only: GET must never mutate active_take_id or save_project (A01).
            send_json(stream, 200, &p.to_json());
        }
        Err(e) => send_error(stream, 404, &e),
    }
}

fn check_rest_concurrency(
    body: &JsonValue,
    current_revision: u64,
    current_updated_at: u64,
) -> Option<(u16, JsonValue)> {
    if let Some(rev_v) = body.get("expected_revision").filter(|v| !v.is_null()) {
        let Some(exp_rev) = rev_v.as_u64().filter(|&r| r >= 1) else {
            let mut em = JsonValue::obj();
            em.insert(
                "error".into(),
                JsonValue::Str("expected_revision must be a positive integer".to_string()),
            );
            return Some((400, JsonValue::from_obj(em)));
        };
        if exp_rev != current_revision {
            let mut cm = JsonValue::obj();
            cm.insert("error".into(), JsonValue::Str("conflict".to_string()));
            cm.insert("expected_revision".into(), JsonValue::Number(exp_rev as f64));
            cm.insert("current_revision".into(), JsonValue::Number(current_revision as f64));
            cm.insert("current_updated_at".into(), JsonValue::Str(format_unix_iso(current_updated_at)));
            return Some((409, JsonValue::from_obj(cm)));
        }
    }
    if let Some(exp_v) = body.get("expected_updated_at").filter(|v| !v.is_null()) {
        let Some(exp) = store::parse_timestamp_value(exp_v) else {
            let mut em = JsonValue::obj();
            em.insert("error".into(), JsonValue::Str("invalid_timestamp".to_string()));
            return Some((400, JsonValue::from_obj(em)));
        };
        if exp != current_updated_at {
            let mut cm = JsonValue::obj();
            cm.insert("error".into(), JsonValue::Str("conflict".to_string()));
            cm.insert("current_revision".into(), JsonValue::Number(current_revision as f64));
            cm.insert("current_updated_at".into(), JsonValue::Str(format_unix_iso(current_updated_at)));
            return Some((409, JsonValue::from_obj(cm)));
        }
    }
    None
}

fn handle_update_project(stream: &mut TcpStream, pid: &str, req: &HttpRequest, state: &AppState) {
    let body = match parse_body_json(req) {
        Ok(b) => b,
        Err(e) => {
            send_error(stream, 400, &e);
            return;
        }
    };
    let st = state.store.lock().unwrap();
    let mut proj = match st.load_project(pid) {
        Ok(p) => p,
        Err(e) => {
            send_error(stream, 404, &e);
            return;
        }
    };
    if let Some((code, err_j)) = check_rest_concurrency(&body, proj.revision, proj.updated_at) {
        send_json(stream, code, &err_j);
        return;
    }
    if let Some(name) = body.get_str("name") {
        let trimmed = name.trim();
        if !trimmed.is_empty() {
            proj.name = trimmed.to_string();
        }
    }
    if let Some(wt) = body.get_str("work_title") {
        proj.work_title = wt.trim().to_string();
    }
    if let Some(cm) = body.get_str("comment") {
        proj.comment = cm.to_string();
    }
    if let Some(sc) = body.get_str("script") {
        proj.script = sc.to_string();
    }
    let now_proj = now_unix_secs();
    if let Some(sh_v) = body.get("script_history") {
        proj.script_history = store::HistoryEntry::parse_array(sh_v);
    }
    if let Some(add_sh) = body.get_str("append_script_history") {
        let trimmed = add_sh.trim();
        if !trimmed.is_empty() {
            proj.script_history
                .push(store::HistoryEntry::new(trimmed.to_string(), now_proj));
        }
    }
    if let Some(rm_id) = body.get_str("remove_script_history_id") {
        proj.script_history.retain(|e| e.id != rm_id);
    }
    if let Some(ph_v) = body.get("previz_history") {
        proj.previz_history = store::HistoryEntry::parse_array(ph_v);
    }
    if let Some(add_ph) = body.get_str("append_previz_history") {
        let trimmed = add_ph.trim();
        if !trimmed.is_empty() {
            proj.previz_history
                .push(store::HistoryEntry::new(trimmed.to_string(), now_proj));
        }
    }
    if let Some(rm_id) = body.get_str("remove_previz_history_id") {
        proj.previz_history.retain(|e| e.id != rm_id);
    }
    let has_explicit_dw = body.get_u64("default_width").is_some();
    let has_explicit_dh = body.get_u64("default_height").is_some();
    let has_explicit_df = body.get_u64("default_fps").is_some();
    if let Some(v) = body.get("render_width") {
        if v.is_null() {
            proj.render_width = None;
        } else if let Some(w) = v.as_u64() {
            if w >= 64 {
                let rw = store::normalize_render_dim(w as usize);
                proj.render_width = Some(rw);
                if !has_explicit_dw {
                    proj.default_width = store::align_cut_default_dim(rw);
                }
            }
        }
    }
    if let Some(v) = body.get("render_height") {
        if v.is_null() {
            proj.render_height = None;
        } else if let Some(h) = v.as_u64() {
            if h >= 64 {
                let rh = store::normalize_render_dim(h as usize);
                proj.render_height = Some(rh);
                if !has_explicit_dh {
                    proj.default_height = store::align_cut_default_dim(rh);
                }
            }
        }
    }
    if let Some(v) = body.get("render_fps") {
        if v.is_null() {
            proj.render_fps = None;
        } else if let Some(f) = v.as_u64() {
            if f >= 1 && f <= 120 {
                let rf = f as usize;
                proj.render_fps = Some(rf);
                if !has_explicit_df {
                    proj.default_fps = rf.clamp(8, 60);
                }
            }
        }
    }
    if let Some(w) = body.get_u64("default_width") {
        if w >= 64 {
            proj.default_width = store::align_cut_default_dim(w as usize);
        }
    }
    if let Some(h) = body.get_u64("default_height") {
        if h >= 64 {
            proj.default_height = store::align_cut_default_dim(h as usize);
        }
    }
    if let Some(f) = body.get_u64("default_fps") {
        if f >= 1 && f <= 120 {
            proj.default_fps = (f as usize).clamp(8, 60);
        }
    }
    if let Some(sel_v) = body.get("last_selected_cut_id") {
        proj.last_selected_cut_id = sel_v.as_str().filter(|s| !s.is_empty()).map(String::from);
    }
    let updated_at = now_unix_secs();
    proj.touch_project(updated_at);
    if let Err(e) = st.save_project(&proj) {
        send_error(stream, 500, &e);
        return;
    }
    let mut m = JsonValue::obj();
    m.insert("ok".into(), JsonValue::Bool(true));
    m.insert("id".into(), JsonValue::Str(proj.id.clone()));
    m.insert("revision".into(), JsonValue::Number(proj.revision as f64));
    m.insert("name".into(), JsonValue::Str(proj.name.clone()));
    m.insert("work_title".into(), JsonValue::Str(proj.work_title.clone()));
    m.insert("comment".into(), JsonValue::Str(proj.comment.clone()));
    m.insert("script".into(), JsonValue::Str(proj.script.clone()));
    m.insert(
        "script_history".into(),
        JsonValue::Array(proj.script_history.iter().map(store::HistoryEntry::to_json).collect()),
    );
    m.insert(
        "previz_history".into(),
        JsonValue::Array(proj.previz_history.iter().map(store::HistoryEntry::to_json).collect()),
    );
    m.insert("created_at".into(), JsonValue::Number(proj.created_at as f64));
    m.insert("updated_at".into(), JsonValue::Number(updated_at as f64));
    m.insert("default_width".into(), JsonValue::Number(proj.default_width as f64));
    m.insert("default_height".into(), JsonValue::Number(proj.default_height as f64));
    m.insert("default_fps".into(), JsonValue::Number(proj.default_fps as f64));
    m.insert(
        "render_width".into(),
        proj.render_width
            .map(|v| JsonValue::Number(v as f64))
            .unwrap_or(JsonValue::Null),
    );
    m.insert(
        "render_height".into(),
        proj.render_height
            .map(|v| JsonValue::Number(v as f64))
            .unwrap_or(JsonValue::Null),
    );
    m.insert(
        "render_fps".into(),
        proj.render_fps
            .map(|v| JsonValue::Number(v as f64))
            .unwrap_or(JsonValue::Null),
    );
    m.insert(
        "last_selected_cut_id".into(),
        proj.last_selected_cut_id
            .clone()
            .map(JsonValue::Str)
            .unwrap_or(JsonValue::Null),
    );
    send_json(stream, 200, &JsonValue::from_obj(m));
}

pub(crate) fn build_review_summary_json(
    proj: &ProjectData,
    include_script: bool,
    include_script_history: bool,
    include_previz_history: bool,
    include_cuts: bool,
    only_with_entries: bool,
    cut_filter: &str, // "all" | "review_notes" | "revision_history"
) -> JsonValue {
    let mut sorted_cuts = proj.cuts.clone();
    sorted_cuts.sort_by_key(|c| c.number);

    let cuts_with_revisions = sorted_cuts
        .iter()
        .filter(|c| !c.revision_history.trim().is_empty())
        .count();
    let cuts_with_review_notes = sorted_cuts
        .iter()
        .filter(|c| !c.review_notes.trim().is_empty())
        .count();

    let mut m = JsonValue::obj();
    m.insert("project_id".into(), JsonValue::Str(proj.id.clone()));
    m.insert("name".into(), JsonValue::Str(proj.name.clone()));
    m.insert("work_title".into(), JsonValue::Str(proj.work_title.clone()));
    m.insert("created_at".into(), JsonValue::Str(format_unix_iso(proj.created_at)));
    m.insert("updated_at".into(), JsonValue::Str(format_unix_iso(proj.updated_at)));

    let mut stats = JsonValue::obj();
    stats.insert("total_cuts".into(), JsonValue::Number(sorted_cuts.len() as f64));
    stats.insert("cuts_with_revisions".into(), JsonValue::Number(cuts_with_revisions as f64));
    stats.insert("cuts_with_review_notes".into(), JsonValue::Number(cuts_with_review_notes as f64));
    stats.insert("script_history_count".into(), JsonValue::Number(proj.script_history.len() as f64));
    stats.insert("previz_history_count".into(), JsonValue::Number(proj.previz_history.len() as f64));
    m.insert("stats".into(), JsonValue::from_obj(stats));

    if include_script {
        m.insert("script".into(), JsonValue::Str(proj.script.clone()));
    }
    let map_hist = |list: &[store::HistoryEntry]| -> JsonValue {
        JsonValue::Array(
            list.iter()
                .map(|e| {
                    let mut em = JsonValue::obj();
                    em.insert("id".into(), JsonValue::Str(e.id.clone()));
                    em.insert("created_at".into(), JsonValue::Number(e.created_at as f64));
                    em.insert("created_at_iso".into(), JsonValue::Str(format_unix_iso(e.created_at)));
                    em.insert("content".into(), JsonValue::Str(e.content.clone()));
                    JsonValue::from_obj(em)
                })
                .collect(),
        )
    };
    if include_script_history {
        m.insert("script_history".into(), map_hist(&proj.script_history));
    }
    if include_previz_history {
        m.insert("previz_history".into(), map_hist(&proj.previz_history));
    }
    if include_cuts {
        let mut cuts_arr = Vec::new();
        for c in &sorted_cuts {
            let has_rev = !c.revision_history.trim().is_empty();
            let has_rn = !c.review_notes.trim().is_empty();
            let keep = match cut_filter {
                "review_notes" => has_rn,
                "revision_history" => has_rev,
                _ => !only_with_entries || has_rev || has_rn,
            };
            if !keep {
                continue;
            }
            let mut cm = JsonValue::obj();
            cm.insert("cut_id".into(), JsonValue::Str(c.id.clone()));
            cm.insert("number".into(), JsonValue::Number(c.number as f64));
            cm.insert("name".into(), JsonValue::Str(c.name.clone()));
            cm.insert("scene_number".into(), JsonValue::Str(c.scene_number.clone()));
            cm.insert("scene_name".into(), JsonValue::Str(c.scene_name.clone()));
            cm.insert("adopted".into(), JsonValue::Bool(c.adopted));
            cm.insert("revision_history".into(), JsonValue::Str(c.revision_history.clone()));
            cm.insert("review_notes".into(), JsonValue::Str(c.review_notes.clone()));
            cm.insert("updated_at".into(), JsonValue::Str(format_unix_iso(c.updated_at)));
            cuts_arr.push(JsonValue::from_obj(cm));
        }
        m.insert("cuts".into(), JsonValue::Array(cuts_arr));
    }
    JsonValue::from_obj(m)
}

pub(crate) fn build_review_summary_markdown(
    proj: &ProjectData,
    include_script: bool,
    include_script_history: bool,
    include_previz_history: bool,
    include_cuts: bool,
    only_with_entries: bool,
    cut_filter: &str,
) -> String {
    let mut out = String::new();
    out.push_str(&format!("# {} — 履歴・指摘事項まとめ\n\n", proj.name));
    if !proj.work_title.trim().is_empty() {
        out.push_str(&format!("- **作品名**: {}\n", proj.work_title.trim()));
    }
    out.push_str(&format!("- **作成日時**: {}\n", format_unix_iso(proj.created_at)));
    out.push_str(&format!("- **最終更新**: {}\n\n", format_unix_iso(proj.updated_at)));

    if include_script && !proj.script.trim().is_empty() {
        out.push_str("## プロジェクト脚本\n\n");
        out.push_str(proj.script.trim());
        out.push_str("\n\n");
    }
    if include_script_history {
        out.push_str("## 脚本更新歴\n\n");
        if proj.script_history.is_empty() {
            out.push_str("_（記録なし）_\n\n");
        } else {
            for (i, e) in proj.script_history.iter().enumerate() {
                out.push_str(&format!("### {}. [{}]\n\n{}\n\n", i + 1, format_unix_iso(e.created_at), e.content.trim()));
            }
        }
    }
    if include_previz_history {
        out.push_str("## プリビズ更新歴\n\n");
        if proj.previz_history.is_empty() {
            out.push_str("_（記録なし）_\n\n");
        } else {
            for (i, e) in proj.previz_history.iter().enumerate() {
                out.push_str(&format!("### {}. [{}]\n\n{}\n\n", i + 1, format_unix_iso(e.created_at), e.content.trim()));
            }
        }
    }
    if include_cuts {
        out.push_str("## カット別 修正内容歴・指摘事項歴\n\n");
        let mut sorted_cuts = proj.cuts.clone();
        sorted_cuts.sort_by_key(|c| c.number);
        let mut count = 0usize;
        for c in &sorted_cuts {
            let has_rev = !c.revision_history.trim().is_empty();
            let has_rn = !c.review_notes.trim().is_empty();
            let keep = match cut_filter {
                "review_notes" => has_rn,
                "revision_history" => has_rev,
                _ => !only_with_entries || has_rev || has_rn,
            };
            if !keep {
                continue;
            }
            count += 1;
            let scene_part = if !c.scene_number.trim().is_empty() || !c.scene_name.trim().is_empty() {
                format!(" [Scene {} {}]", c.scene_number.trim(), c.scene_name.trim())
            } else {
                String::new()
            };
            let adopt_part = if c.adopted { "" } else { " (不採用)" };
            out.push_str(&format!("### Cut {} — {}{}{}\n\n", c.number, c.name, scene_part, adopt_part));
            if has_rn {
                out.push_str("#### 指摘事項（取り直し理由・リテイク記録）\n\n");
                out.push_str(c.review_notes.trim());
                out.push_str("\n\n");
            }
            if has_rev {
                out.push_str("#### 修正内容歴\n\n");
                out.push_str(c.revision_history.trim());
                out.push_str("\n\n");
            }
            if !has_rn && !has_rev {
                out.push_str("_（指摘事項・修正内容歴なし）_\n\n");
            }
        }
        if count == 0 {
            out.push_str("_（該当するカットなし）_\n\n");
        }
    }
    out
}

fn handle_get_review_summary(stream: &mut TcpStream, pid: &str, req: &HttpRequest, state: &AppState) {
    let st = state.store.lock().unwrap();
    let proj = match st.load_project(pid) {
        Ok(p) => p,
        Err(e) => {
            send_error(stream, 404, &e);
            return;
        }
    };
    let only_with_entries = req
        .query
        .get("only_with_entries")
        .map(|v| v == "1" || v == "true")
        .unwrap_or(false);
    let include_script = req
        .query
        .get("include_script")
        .map(|v| v == "1" || v == "true")
        .unwrap_or(true);
    let cut_filter = req
        .query
        .get("cut_filter")
        .map(|s| s.as_str())
        .unwrap_or("all");
    let fmt = req
        .query
        .get("format")
        .map(|s| s.as_str())
        .unwrap_or("json");
    let download = req
        .query
        .get("download")
        .map(|v| v == "1" || v == "true")
        .unwrap_or(false);

    if fmt.eq_ignore_ascii_case("markdown") || fmt.eq_ignore_ascii_case("md") {
        let md = build_review_summary_markdown(
            &proj,
            include_script,
            true,
            true,
            true,
            only_with_entries,
            cut_filter,
        );
        let safe_name = sanitize_backup_file_stem(&proj.name, "project");
        let cd = format!("attachment; filename=\"{}_review_summary.md\"", safe_name);
        if download {
            http::send_bytes_with_headers(
                stream,
                200,
                "OK",
                "text/markdown; charset=utf-8",
                &[("Content-Disposition", &cd)],
                md.as_bytes(),
            );
        } else {
            http::send_bytes(stream, 200, "OK", "text/markdown; charset=utf-8", md.as_bytes());
        }
        return;
    }

    let jv = build_review_summary_json(
        &proj,
        include_script,
        true,
        true,
        true,
        only_with_entries,
        cut_filter,
    );
    if download {
        let safe_name = sanitize_backup_file_stem(&proj.name, "project");
        let cd = format!("attachment; filename=\"{}_review_summary.json\"", safe_name);
        let bytes = jv.to_pretty_string().into_bytes();
        http::send_bytes_with_headers(
            stream,
            200,
            "OK",
            "application/json; charset=utf-8",
            &[("Content-Disposition", &cd)],
            &bytes,
        );
    } else {
        send_json(stream, 200, &jv);
    }
}

fn handle_delete_project(stream: &mut TcpStream, pid: &str, state: &AppState) {
    if state.jobs.has_active_jobs_for_project(pid) {
        send_error(
            stream,
            409,
            "実行中またはキュー待機中のジョブがあるプロジェクトは削除できません。先にジョブをキャンセルしてください。",
        );
        return;
    }
    let st = state.store.lock().unwrap();
    match st.delete_project(pid) {
        Ok(()) => {
            let mut m = JsonValue::obj();
            m.insert("ok".into(), JsonValue::Bool(true));
            send_json(stream, 200, &JsonValue::from_obj(m));
        }
        Err(e) => send_error(stream, 400, &e),
    }
}

fn handle_create_cut(stream: &mut TcpStream, pid: &str, req: &HttpRequest, state: &AppState) {
    let body = match parse_body_json(req) {
        Ok(b) => b,
        Err(e) => {
            send_error(stream, 400, &e);
            return;
        }
    };
    let st = state.store.lock().unwrap();
    let mut proj = match st.load_project(pid) {
        Ok(p) => p,
        Err(e) => {
            send_error(stream, 404, &e);
            return;
        }
    };
    let next_num = proj.cuts.iter().map(|c| c.number).max().map(|m| m + 1).unwrap_or(0);
    let number = body.get_i64("number").map(|n| n as i32).unwrap_or(next_num);
    let name = body
        .get_str("name")
        .filter(|s| !s.trim().is_empty())
        .map(|s| s.trim().to_string())
        .unwrap_or_else(|| format!("Cut {}", number));
    let link_source = body.get("link_source").and_then(CutLinkSource::from_json);
    let settings = body.get("settings").and_then(|s| match s {
        JsonValue::Object(_) => Some(s.clone()),
        _ => None,
    });
    let now = now_unix_secs();
    let mut cut = CutRecord::new(make_unique_id("cut"), number, name, now);
    cut.scene_number = body.get_str("scene_number").unwrap_or("").trim().to_string();
    cut.scene_name = body.get_str("scene_name").unwrap_or("").trim().to_string();
    cut.script = body.get_str("script").unwrap_or("").to_string();
    cut.dialogue = body
        .get("dialogue")
        .and_then(|v| encode_dialogue_param(v).ok())
        .unwrap_or_default();
    cut.sound_effects = body.get_str("sound_effects").unwrap_or("").to_string();
    cut.sfx_files = body.get("sfx_files").map(SfxFileEntry::parse_array).unwrap_or_default();
    cut.revision_history = body.get_str("revision_history").unwrap_or("").to_string();
    cut.comment = body.get_str("comment").unwrap_or("").to_string();
    cut.adopted = body.get_bool("adopted").unwrap_or(true);
    cut.link_source = link_source;
    cut.settings = settings;
    cut.revision = proj.touch_project(now);
    proj.last_selected_cut_id = Some(cut.id.clone());
    proj.cuts.push(cut.clone());
    proj.cuts.sort_by_key(|c| c.number);
    if let Err(e) = st.save_project(&proj) {
        send_error(stream, 500, &e);
        return;
    }
    send_json(stream, 201, &cut.to_json());
}

fn handle_update_cut(stream: &mut TcpStream, pid: &str, cid: &str, req: &HttpRequest, state: &AppState) {
    let body = match parse_body_json(req) {
        Ok(b) => b,
        Err(e) => {
            send_error(stream, 400, &e);
            return;
        }
    };
    let st = state.store.lock().unwrap();
    let mut proj = match st.load_project(pid) {
        Ok(p) => p,
        Err(e) => {
            send_error(stream, 404, &e);
            return;
        }
    };
    let Some(cidx) = proj.cuts.iter().position(|c| c.id == cid) else {
        send_error(stream, 404, "cut not found");
        return;
    };
    if let Some((code, err_j)) =
        check_rest_concurrency(&body, proj.cuts[cidx].revision, proj.cuts[cidx].updated_at)
    {
        send_json(stream, code, &err_j);
        return;
    }
    let cut = &mut proj.cuts[cidx];
    if let Some(nv) = body.get("number").filter(|v| !v.is_null()) {
        let Some(n) = nv.as_i64().filter(|&x| x >= i32::MIN as i64 && x <= i32::MAX as i64) else {
            send_error(stream, 400, "number must be an integer");
            return;
        };
        cut.number = n as i32;
    }
    if let Some(name) = body.get_str("name") {
        cut.name = if name.trim().is_empty() {
            format!("Cut {}", cut.number)
        } else {
            name.trim().to_string()
        };
    }
    if let Some(sn) = body.get_str("scene_number") {
        cut.scene_number = sn.trim().to_string();
    }
    if let Some(sname) = body.get_str("scene_name") {
        cut.scene_name = sname.trim().to_string();
    }
    if let Some(sc) = body.get_str("script") {
        cut.script = sc.to_string();
    }
    if let Some(dl_v) = body.get("dialogue") {
        match encode_dialogue_param(dl_v) {
            Ok(encoded) => cut.dialogue = encoded,
            Err(e) => {
                send_error(stream, 400, &e);
                return;
            }
        }
    }
    if let Some(sfx) = body.get_str("sound_effects") {
        cut.sound_effects = sfx.to_string();
    }
    if let Some(sf_v) = body.get("sfx_files") {
        cut.sfx_files = SfxFileEntry::parse_array(sf_v);
    }
    if let Some(rh) = body.get_str("revision_history") {
        cut.revision_history = rh.to_string();
    }
    if let Some(rn) = body.get_str("review_notes") {
        cut.review_notes = rn.to_string();
    }
    if let Some(cm) = body.get_str("comment") {
        cut.comment = cm.to_string();
    }
    if let Some(ad) = body.get_bool("adopted") {
        cut.adopted = ad;
    }
    let now = now_unix_secs();
    if let Some(rev) = body.get_str("append_revision") {
        cut.revision_history = append_revision_line(&cut.revision_history, rev, now);
    }
    if let Some(rn_add) = body.get_str("append_review_note") {
        cut.review_notes = append_revision_line(&cut.review_notes, rn_add, now);
    }
    if let Some(aid_v) = body.get("active_take_id") {
        let next_aid = aid_v
            .as_str()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(String::from);
        if let Some(ref aid) = next_aid {
            let cut_id_check = proj.cuts[cidx].id.clone();
            let valid_take = proj
                .takes
                .iter()
                .any(|t| t.id == *aid && t.cut_id == cut_id_check && t.status == "done");
            if !valid_take {
                send_error(
                    stream,
                    400,
                    &format!(
                        "active_take_id '{}' はこのカットに属する完了済みテイクではありません",
                        aid
                    ),
                );
                return;
            }
        }
        proj.cuts[cidx].active_take_id = next_aid;
    }
    let cut = &mut proj.cuts[cidx];
    if let Some(ls_v) = body.get("link_source") {
        cut.link_source = CutLinkSource::from_json(ls_v);
    }
    if let Some(settings_v) = body.get("settings") {
        cut.settings = match settings_v {
            JsonValue::Object(_) => Some(settings_v.clone()),
            _ => None,
        };
    }
    proj.touch_cut(cidx, now);
    let updated = proj.cuts[cidx].clone();
    if body.get_bool("select").unwrap_or(false) {
        proj.last_selected_cut_id = Some(updated.id.clone());
    }
    // Keep take cut_number / cut_name synchronized when a cut is renumbered or renamed
    for t in &mut proj.takes {
        if t.cut_id == updated.id {
            t.cut_number = updated.number;
            t.cut_name = updated.name.clone();
        }
    }
    proj.cuts.sort_by_key(|c| c.number);
    if let Err(e) = st.save_project(&proj) {
        send_error(stream, 500, &e);
        return;
    }
    send_json(stream, 200, &updated.to_json());
}

fn handle_delete_cut(stream: &mut TcpStream, pid: &str, cid: &str, state: &AppState) {
    let st = state.store.lock().unwrap();
    let mut proj = match st.load_project(pid) {
        Ok(p) => p,
        Err(e) => {
            send_error(stream, 404, &e);
            return;
        }
    };
    if let Some(pos) = proj.cuts.iter().position(|c| c.id == cid) {
        let removed = proj.cuts.remove(pos);
        proj.sequence_edit.cut_edits.remove(cid);
        proj.record_deleted_cut(removed.id, removed.number, now_unix_secs());
    } else {
        proj.sequence_edit.cut_edits.remove(cid);
    }
    if let Err(e) = st.save_project(&proj) {
        send_error(stream, 500, &e);
        return;
    }
    let mut m = JsonValue::obj();
    m.insert("ok".into(), JsonValue::Bool(true));
    send_json(stream, 200, &JsonValue::from_obj(m));
}

fn handle_upload_asset(stream: &mut TcpStream, pid: &str, req: &HttpRequest, state: &AppState) {
    if req.body.is_empty() {
        send_error(stream, 400, "empty upload body");
        return;
    }
    let orig_name = req
        .headers
        .get("x-filename")
        .map(|s| http::percent_decode(s))
        .filter(|s| !s.trim().is_empty())
        .unwrap_or_else(|| "upload.bin".to_string());
    let kind = req
        .headers
        .get("x-kind")
        .map(|s| s.as_str())
        .unwrap_or("ref_image");

    let st = state.store.lock().unwrap();
    let mut proj = match st.load_project(pid) {
        Ok(p) => p,
        Err(e) => {
            send_error(stream, 404, &e);
            return;
        }
    };
    match st.store_asset(&mut proj, kind, &orig_name, &req.body) {
        Ok((meta, deduplicated)) => {
            let mut m = JsonValue::obj();
            m.insert("asset".into(), meta.to_json());
            m.insert("deduplicated".into(), JsonValue::Bool(deduplicated));
            send_json(stream, 201, &JsonValue::from_obj(m));
        }
        Err(e) => send_error(stream, 500, &e),
    }
}

fn handle_update_asset(stream: &mut TcpStream, pid: &str, aid: &str, req: &HttpRequest, state: &AppState) {
    let body = match parse_body_json(req) {
        Ok(b) => b,
        Err(e) => {
            send_error(stream, 400, &e);
            return;
        }
    };
    let st = state.store.lock().unwrap();
    let mut proj = match st.load_project(pid) {
        Ok(p) => p,
        Err(e) => {
            send_error(stream, 404, &e);
            return;
        }
    };
    let Some(meta) = proj.assets.get_mut(aid) else {
        send_error(stream, 404, "asset not found");
        return;
    };
    if let Some(p) = body.get_str("prompt") {
        meta.prompt = p.to_string();
    }
    if let Some(np) = body.get_str("negative_prompt") {
        meta.negative_prompt = np.to_string();
    }
    let updated = meta.to_json();
    if let Err(e) = st.save_project(&proj) {
        send_error(stream, 500, &e);
        return;
    }
    send_json(stream, 200, &updated);
}

fn handle_get_asset(stream: &mut TcpStream, pid: &str, aid: &str, req: &HttpRequest, state: &AppState) {
    let (path, meta) = {
        let st = state.store.lock().unwrap();
        let proj = match st.load_project(pid) {
            Ok(p) => p,
            Err(e) => {
                send_error(stream, 404, &e);
                return;
            }
        };
        match st.asset_file_path(&proj, aid) {
            Ok(x) => x,
            Err(e) => {
                send_error(stream, 404, &e);
                return;
            }
        }
    };
    let dl = req.query.get("download").map(|v| v == "1" || v == "true").unwrap_or(false);
    let range = req.headers.get("range").map(|s| s.as_str());
    send_file(stream, &path, range, if dl { Some(&meta.orig_name) } else { None });
}

fn handle_get_project_file(
    stream: &mut TcpStream,
    pid: &str,
    subdir: &str,
    fname: &str,
    req: &HttpRequest,
    state: &AppState,
) {
    // Reject path traversal
    if fname.contains('/') || fname.contains('\\') || fname.contains("..") {
        send_error(stream, 400, "invalid filename");
        return;
    }
    let path = {
        let st = state.store.lock().unwrap();
        let pdir = match st.project_dir(pid) {
            Ok(d) => d,
            Err(e) => {
                send_error(stream, 400, &e);
                return;
            }
        };
        pdir.join(subdir).join(fname)
    };
    if !path.is_file() {
        send_error(stream, 404, "file not found");
        return;
    }
    let dl = req.query.get("download").map(|v| v == "1" || v == "true").unwrap_or(false);
    let dl_name = req.query.get("name").map(|s| s.as_str()).unwrap_or(fname);
    let range = req.headers.get("range").map(|s| s.as_str());
    send_file(stream, &path, range, if dl { Some(dl_name) } else { None });
}

pub(crate) fn build_take_from_body(body: &JsonValue, cut: &CutRecord) -> TakeRecord {
    let fps = (body.get_u64("fps").unwrap_or(24) as usize).clamp(8, 60);
    let mp_ref = body.get("manual_params").cloned().unwrap_or_else(|| JsonValue::from_obj(JsonValue::obj()));
    let max_frames = engine::max_frames_for_manual_params(&mp_ref);
    let max_sec = if max_frames > engine::MAX_STANDARD_FRAMES { 66.0 } else { 20.0 };
    let duration_mode = body.get_str("duration_mode").unwrap_or("frames").to_string();
    let (raw_frames, duration_sec) = if duration_mode == "seconds" {
        let sec = body.get_f64("duration_sec").unwrap_or(5.0).clamp(0.2, max_sec);
        let rf = (sec * fps as f64).round().max(5.0) as usize;
        (rf, sec)
    } else {
        let rf = (body.get_u64("frames").unwrap_or(124) as usize).clamp(5, max_frames);
        (rf, rf as f64 / fps as f64)
    };
    let aligned_frames = align_h3_frames(raw_frames).min(max_frames);
    let width = ((body.get_u64("width").unwrap_or(1280) as usize) / 32 * 32).clamp(256, 1920);
    let height = ((body.get_u64("height").unwrap_or(704) as usize) / 32 * 32).clamp(256, 1920);

    let seed = body.get_u64("seed").unwrap_or_else(|| {
        (now_unix_secs().wrapping_mul(1103515245).wrapping_add(12345)) % 2_147_483_647
    });
    let cfg_val = body.get_f64("cfg").unwrap_or(1.0).clamp(1.0, 15.0);

    TakeRecord {
        id: make_unique_id("take"),
        job_id: None,
        cut_id: cut.id.clone(),
        cut_number: cut.number,
        cut_name: cut.name.clone(),
        created_at: now_unix_secs(),
        elapsed_sec: 0.0,
        status: "running".to_string(),
        error: None,
        gpu_pci_bus: body.get_str("gpu_pci_bus").unwrap_or("").to_string(),
        gpu_name: body.get_str("gpu_name").unwrap_or("").to_string(),
        width,
        height,
        frames: raw_frames,
        aligned_frames,
        fps,
        duration_mode,
        duration_sec: (duration_sec * 100.0).round() / 100.0,
        seed,
        cfg: cfg_val,
        system_prompt_id: body.get_str("system_prompt_id").unwrap_or("none").to_string(),
        system_prompt: body.get_str("system_prompt").unwrap_or("").to_string(),
        prompt: body.get_str("prompt").unwrap_or("").to_string(),
        enhanced_prompt: body
            .get_str("enhanced_prompt")
            .filter(|s| !s.trim().is_empty())
            .map(String::from),
        negative_prompt: body.get_str("negative_prompt").unwrap_or("").to_string(),
        enhanced_negative_prompt: body
            .get_str("enhanced_negative_prompt")
            .filter(|s| !s.trim().is_empty())
            .map(String::from),
        auto_enhance: body.get_bool("auto_enhance"),
        enhance_style: body
            .get_str("enhance_style")
            .filter(|s| !s.trim().is_empty())
            .map(String::from),
        param_mode: body.get_str("param_mode").unwrap_or("auto").to_string(),
        priority: body.get_str("priority").unwrap_or("speed").to_string(),
        manual_params: body
            .get("manual_params")
            .cloned()
            .unwrap_or_else(|| JsonValue::Object(BTreeMap::new())),
        audio_mode: body.get_str("audio_mode").unwrap_or("auto").to_string(),
        resolved_model: String::new(),
        resolved_lora: String::new(),
        resolved_args: Vec::new(),
        assets: body.get("assets").map(TakeAssets::from_json).unwrap_or_default(),
        link_source: body.get("link_source").and_then(CutLinkSource::from_json),
        last_key_link_source: body
            .get("last_key_link_source")
            .and_then(CutLinkSource::from_json),
        video_preview: None,
        video_master: None,
        audio_wav: None,
        thumb: None,
    }
}

fn handle_preview_plan(stream: &mut TcpStream, pid: &str, req: &HttpRequest, state: &AppState) {
    let body = match parse_body_json(req) {
        Ok(b) => b,
        Err(e) => {
            send_error(stream, 400, &e);
            return;
        }
    };
    let inv = ModelInventory::scan(&state.cfg);
    let st = state.store.lock().unwrap();
    let proj = match st.load_project(pid) {
        Ok(p) => p,
        Err(e) => {
            send_error(stream, 404, &e);
            return;
        }
    };
    let dummy_cut = CutRecord::new(
        "preview".into(),
        body.get_i64("cut_number").unwrap_or(0) as i32,
        body.get_str("cut_name").unwrap_or("Cut 0").to_string(),
        0,
    );
    let take = build_take_from_body(&body, &dummy_cut);
    let rdna4_fast_mode = body.get_bool("rdna4_fast_mode").unwrap_or(false);

    if let Some((node_id, remote_bus)) = remote::parse_remote_gpu_key(&take.gpu_pci_bus) {
        let Some(node) = remote::find_remote_node(&state.cfg, &node_id) else {
            send_error(stream, 404, &format!("仮想キュー '{}' が見つかりません", node_id));
            return;
        };
        let assets_meta = remote::collect_take_asset_refs(&proj, &st, &take.assets);
        let rspec = remote::RemoteDispatchSpec {
            node: node.clone(),
            remote_pci_bus: remote_bus,
            gpu_name: take.gpu_name.clone(),
            rdna4_fast_mode,
            take_snapshot: take.clone(),
            prompt_file: PathBuf::from("prompt.txt"),
            assets_meta,
        };
        let payload = rspec.build_spec_json(&take.prompt, &take.negative_prompt, false);
        match remote::remote_preview_plan(&node, &payload) {
            Ok(mut val) => {
                if let JsonValue::Object(ref mut obj) = val {
                    if let Some(s) = obj.get("summary").and_then(JsonValue::as_str).map(ToString::to_string) {
                        obj.insert("summary".into(), JsonValue::Str(format!("[{}] {}", node.name, s)));
                    }
                }
                send_json(stream, 200, &val);
            }
            Err(e) => send_error(stream, 502, &format!("仮想キュー ({}) プラン取得失敗: {}", node.name, e)),
        }
        return;
    }

    let plan = match resolve_generation_plan(
        &state.cfg,
        &inv,
        &proj,
        &st,
        &take,
        Path::new("prompt.txt"),
        Path::new("output"),
        Path::new("cancel.flag"),
        rdna4_fast_mode,
    ) {
        Ok(p) => p,
        Err(e) => {
            send_error(stream, 400, &e);
            return;
        }
    };
    let mut m = JsonValue::obj();
    m.insert("model".into(), JsonValue::Str(plan.model));
    m.insert("lora".into(), JsonValue::Str(plan.lora));
    m.insert("fl2va_mode".into(), JsonValue::Bool(plan.fl2va_mode));
    m.insert("aligned_frames".into(), JsonValue::Number(take.aligned_frames as f64));
    m.insert(
        "aligned_sec".into(),
        JsonValue::Number(((take.aligned_frames as f64 / take.fps as f64) * 100.0).round() / 100.0),
    );
    m.insert("summary".into(), JsonValue::Str(plan.summary));
    m.insert("manual_params".into(), plan.manual_params);
    m.insert(
        "warning".into(),
        plan.warning.map(JsonValue::Str).unwrap_or(JsonValue::Null),
    );
    m.insert(
        "args".into(),
        JsonValue::Array(plan.args.into_iter().map(JsonValue::Str).collect()),
    );
    send_json(stream, 200, &JsonValue::from_obj(m));
}

pub(crate) struct UploadedTakeResult {
    pub take: TakeRecord,
    pub cut: CutRecord,
    pub project_revision: u64,
    pub adopted: bool,
}

pub(crate) fn create_uploaded_take_for_cut(
    state: &AppState,
    pid: &str,
    cut_id_opt: Option<&str>,
    cut_number_opt: Option<i32>,
    src_video_path: &Path,
    orig_filename: &str,
    adopt: bool,
    note_opt: Option<&str>,
    expected_revision: Option<u64>,
) -> Result<UploadedTakeResult, (u16, String)> {
    // 1. Validate project, resolve cut strictly, check expected_revision, and obtain outputs_dir
    let (resolved_cut_id, cut_number, cut_name, out_dir, take_id) = {
        let st = state.store.lock().unwrap();
        let proj = st.load_project(pid).map_err(|e| (404u16, e))?;
        let cut = match (cut_id_opt.filter(|s| !s.trim().is_empty()), cut_number_opt) {
            (Some(cid), Some(cnum)) => {
                let by_id = proj.cuts.iter().find(|c| c.id == cid);
                let by_num = proj.cuts.iter().find(|c| c.number == cnum);
                match (by_id, by_num) {
                    (Some(a), Some(b)) if a.id != b.id => {
                        return Err((
                            400,
                            format!(
                                "Ambiguous cut selector: cut_id='{}' (cut #{}) conflicts with cut_number={}",
                                cid, a.number, cnum
                            ),
                        ));
                    }
                    (Some(a), _) => a.clone(),
                    (None, _) => return Err((404, format!("Cut not found: {}", cid))),
                }
            }
            (Some(cid), None) => proj
                .cuts
                .iter()
                .find(|c| c.id == cid)
                .cloned()
                .ok_or_else(|| (404, format!("Cut not found: {}", cid)))?,
            (None, Some(cnum)) => proj
                .cuts
                .iter()
                .find(|c| c.number == cnum)
                .cloned()
                .ok_or_else(|| (404, format!("Cut #{} not found", cnum)))?,
            (None, None) => {
                let target_id = proj.last_selected_cut_id.as_deref();
                target_id
                    .and_then(|cid| proj.cuts.iter().find(|c| c.id == cid))
                    .or_else(|| proj.cuts.first())
                    .cloned()
                    .ok_or_else(|| (400, "No cut available in project".to_string()))?
            }
        };
        if let Some(exp) = expected_revision {
            if cut.revision != exp {
                return Err((
                    409,
                    format!(
                        "conflict: cut revision changed (expected {}, current {})",
                        exp, cut.revision
                    ),
                ));
            }
        }
        let odir = st.outputs_dir(pid).map_err(|e| (500u16, e))?;
        (cut.id, cut.number, cut.name, odir, make_unique_id("take"))
    };

    // 2. Ingest video outside store lock (ffprobe + preview remux/transcode + thumbnail)
    let ext = Path::new(orig_filename)
        .extension()
        .and_then(|s| s.to_str())
        .unwrap_or("mp4");
    let ingested = media::ingest_uploaded_take_video(
        &state.cfg,
        src_video_path,
        &out_dir,
        &take_id,
        ext,
    )
    .map_err(|e| (400u16, e))?;

    let fps_usize = ingested.probe.fps.round().clamp(1.0, 120.0) as usize;
    let frames_usize = if ingested.probe.nb_frames > 0 {
        ingested.probe.nb_frames as usize
    } else {
        (ingested.probe.duration_sec * ingested.probe.fps).round().max(1.0) as usize
    };
    let label_note = note_opt
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .unwrap_or(orig_filename);

    // 3. Persist TakeRecord & optionally adopt on cut under store lock
    let st = state.store.lock().unwrap();
    let mut proj = st.load_project(pid).map_err(|e| (404u16, e))?;
    let Some(cidx) = proj.cuts.iter().position(|c| c.id == resolved_cut_id) else {
        return Err((404, "Target cut was deleted during upload".to_string()));
    };
    if let Some(exp) = expected_revision {
        if proj.cuts[cidx].revision != exp {
            return Err((
                409,
                format!(
                    "conflict: cut revision changed (expected {}, current {})",
                    exp, proj.cuts[cidx].revision
                ),
            ));
        }
    }

    let now = now_unix_secs();
    let mut mp = JsonValue::obj();
    mp.insert("source".into(), JsonValue::Str("uploaded".to_string()));
    mp.insert("orig_filename".into(), JsonValue::Str(orig_filename.to_string()));
    let take = TakeRecord {
        id: take_id.clone(),
        job_id: None,
        cut_id: resolved_cut_id.clone(),
        cut_number,
        cut_name: cut_name.clone(),
        created_at: now,
        elapsed_sec: 0.0,
        status: "done".to_string(),
        error: None,
        gpu_pci_bus: String::new(),
        gpu_name: "外部アップロード".to_string(),
        width: ingested.probe.width,
        height: ingested.probe.height,
        frames: frames_usize,
        aligned_frames: frames_usize,
        fps: fps_usize,
        duration_mode: "seconds".to_string(),
        duration_sec: (ingested.probe.duration_sec * 100.0).round() / 100.0,
        seed: 0,
        cfg: 1.0,
        system_prompt_id: "none".to_string(),
        system_prompt: String::new(),
        prompt: label_note.to_string(),
        enhanced_prompt: None,
        negative_prompt: String::new(),
        enhanced_negative_prompt: None,
        auto_enhance: Some(false),
        enhance_style: None,
        param_mode: "uploaded".to_string(),
        priority: "uploaded".to_string(),
        manual_params: JsonValue::from_obj(mp),
        audio_mode: if ingested.probe.has_audio { "lock".to_string() } else { "auto".to_string() },
        resolved_model: "uploaded".to_string(),
        resolved_lora: orig_filename.to_string(),
        resolved_args: Vec::new(),
        assets: TakeAssets::default(),
        link_source: None,
        last_key_link_source: None,
        video_preview: Some(ingested.preview_name),
        video_master: Some(ingested.master_name),
        audio_wav: None,
        thumb: ingested.thumb_name,
    };

    proj.takes.push(take.clone());
    if adopt {
        // Only update the cut's selected take; do not implicitly alter cut-level sequence adoption (A01).
        proj.cuts[cidx].active_take_id = Some(take_id.clone());
    }
    proj.touch_cut(cidx, now);
    proj.last_selected_cut_id = Some(resolved_cut_id);
    let cut_out = proj.cuts[cidx].clone();
    let proj_rev = proj.revision;
    st.save_project(&proj).map_err(|e| (500u16, e))?;

    Ok(UploadedTakeResult {
        take,
        cut: cut_out,
        project_revision: proj_rev,
        adopted: adopt,
    })
}

fn handle_upload_take_video(stream: &mut TcpStream, pid: &str, req: &HttpRequest, state: &AppState) {
    let orig_name = req
        .headers
        .get("x-filename")
        .map(|s| http::percent_decode(s))
        .filter(|s| !s.trim().is_empty())
        .unwrap_or_else(|| "corrected_video.mp4".to_string());
    let cut_id = req.query.get("cut_id").map(|s| s.as_str()).filter(|s| !s.trim().is_empty());
    let cut_number = req
        .query
        .get("cut_number")
        .and_then(|s| s.trim().parse::<i32>().ok());
    let adopt = parse_query_bool(req, "adopt", true);
    let note = req
        .query
        .get("note")
        .map(|s| s.as_str())
        .filter(|s| !s.trim().is_empty());
    let expected_rev = req
        .headers
        .get("x-expected-revision")
        .and_then(|s| s.trim().parse::<u64>().ok());

    let mut fallback_tmp: Option<PathBuf> = None;
    let src_path = if let Some(ref bf) = req.body_file {
        bf.clone()
    } else if !req.body.is_empty() {
        let tp = std::env::temp_dir().join(format!("{}.upload", make_unique_id("upvid")));
        if let Err(e) = fs::write(&tp, &req.body) {
            send_error(stream, 500, &format!("write temp upload: {}", e));
            return;
        }
        fallback_tmp = Some(tp.clone());
        tp
    } else {
        send_error(stream, 400, "動画ファイルが送信されていません");
        return;
    };

    let res = create_uploaded_take_for_cut(
        state,
        pid,
        cut_id,
        cut_number,
        &src_path,
        &orig_name,
        adopt,
        note,
        expected_rev,
    );
    if let Some(tp) = fallback_tmp {
        let _ = fs::remove_file(tp);
    }
    match res {
        Ok(up) => {
            let mut m = JsonValue::obj();
            m.insert("ok".into(), JsonValue::Bool(true));
            m.insert("take".into(), up.take.to_json());
            m.insert("cut".into(), up.cut.to_json());
            m.insert("adopted".into(), JsonValue::Bool(up.adopted));
            m.insert("project_revision".into(), JsonValue::Number(up.project_revision as f64));
            send_json(stream, 201, &JsonValue::from_obj(m));
        }
        Err((code, msg)) => send_error(stream, code, &msg),
    }
}

pub(crate) fn submit_generation_job(
    state: &AppState,
    pid: &str,
    body: &JsonValue,
) -> Result<(String, String, String, bool, usize, String, Option<String>), (u16, String)> {
    let raw_gpu_req = body.get_str("gpu_pci_bus").unwrap_or("");
    let norm_gpu_req = engine::normalize_gpu_key(raw_gpu_req);
    let resolved_gpu_bus = if norm_gpu_req == "auto" {
        let local_gpus = engine::detect_local_gpus(&state.cfg);
        state
            .jobs
            .resolve_best_local_gpu(&local_gpus)
            .unwrap_or_default()
    } else {
        norm_gpu_req
    };
    let will_queue = state.jobs.has_active_jobs_on_gpu(&resolved_gpu_bus);

    let inv = ModelInventory::scan(&state.cfg);
    let (take, plan, out_prefix, cancel_file, pending_enhance, remote_spec, project_name, initial_active_take_id) = {
        let st = state.store.lock().unwrap();
        let mut proj = st.load_project(pid).map_err(|e| (404, e))?;

        // Resolve or create target cut (defaults to Cut number 0 if not specified!)
        let cut_id_req = body.get_str("cut_id").filter(|s| !s.is_empty());
        let cut_num_req = body.get_i64("cut_number").map(|n| n as i32);
        let cut_name_req = body.get_str("cut_name").map(|s| s.trim().to_string());

        let cut_idx = if let Some(cid) = cut_id_req {
            proj.cuts.iter().position(|c| c.id == cid)
        } else if let Some(cn) = cut_num_req {
            proj.cuts.iter().position(|c| c.number == cn)
        } else {
            proj.cuts.iter().position(|c| c.number == 0)
        };

        let cut = if let Some(idx) = cut_idx {
            if let Some(cn) = cut_num_req {
                proj.cuts[idx].number = cn;
            }
            if let Some(ref cname) = cut_name_req {
                if !cname.is_empty() {
                    proj.cuts[idx].name = cname.clone();
                }
            }
            if let Some(ls_v) = body.get("link_source") {
                proj.cuts[idx].link_source = CutLinkSource::from_json(ls_v);
            }
            proj.cuts[idx].clone()
        } else {
            let num = cut_num_req.unwrap_or(0);
            let name = cut_name_req
                .filter(|s| !s.is_empty())
                .unwrap_or_else(|| format!("Cut {}", num));
            let now = now_unix_secs();
            let mut c = CutRecord::new(make_unique_id("cut"), num, name, now);
            c.link_source = body.get("link_source").and_then(CutLinkSource::from_json);
            proj.cuts.push(c.clone());
            c
        };

        let mut take = build_take_from_body(body, &cut);
        if !resolved_gpu_bus.is_empty() {
            take.gpu_pci_bus = resolved_gpu_bus.clone();
        }

        let auto_enhance = body.get_bool("auto_enhance").unwrap_or(false);
        let enhance_style = body.get_str("enhance_style").unwrap_or("h3_enhance").to_string();
        let need_llm_enhance = auto_enhance
            && !take.prompt.trim().is_empty()
            && take.enhanced_prompt.is_none();
        let pending_enhance_ctx = if need_llm_enhance {
            let ecfg = EnhancerConfig::load(&state.cfg);
            let vision_images = if ecfg.send_vision {
                load_vision_images_for_enhance(&st, &proj, &take.assets)
            } else {
                Vec::new()
            };
            let ectx = EnhanceContext {
                prompt: take.prompt.clone(),
                system_prompt: take.system_prompt.clone(),
                negative_prompt: take.negative_prompt.clone(),
                style: enhance_style.clone(),
                duration_sec: take.aligned_frames as f64 / take.fps.max(1) as f64,
                fps: take.fps,
                has_first_key: take.assets.first_key.is_some()
                    || take.assets.keys.iter().any(|k| k.frame_idx == 0),
                has_last_key: take.assets.last_key.is_some()
                    || take
                        .assets
                        .keys
                        .iter()
                        .any(|k| k.frame_idx + 1 == take.aligned_frames),
                ref_image_count: take.assets.ref_images.len(),
                ref_video_count: take.assets.ref_videos.len(),
                has_audio: take.assets.audio.is_some(),
                is_silence: take.audio_mode == "silence",
                vision_images,
            };
            Some((ecfg, ectx))
        } else {
            None
        };

        // Persist the submitted Generation Settings on the Cut
        {
            let mut sm = JsonValue::obj();
            sm.insert("width".into(), JsonValue::Number(take.width as f64));
            sm.insert("height".into(), JsonValue::Number(take.height as f64));
            if let Some(rp) = body.get_str("res_preset") {
                sm.insert("res_preset".into(), JsonValue::Str(rp.to_string()));
            }
            sm.insert("duration_mode".into(), JsonValue::Str(take.duration_mode.clone()));
            sm.insert("frames".into(), JsonValue::Number(take.frames as f64));
            sm.insert("duration_sec".into(), JsonValue::Number(take.duration_sec));
            sm.insert("fps".into(), JsonValue::Number(take.fps as f64));
            sm.insert("seed".into(), JsonValue::Number(take.seed as f64));
            sm.insert("cfg".into(), JsonValue::Number(take.cfg));
            sm.insert("system_prompt_id".into(), JsonValue::Str(take.system_prompt_id.clone()));
            sm.insert("system_prompt".into(), JsonValue::Str(take.system_prompt.clone()));
            sm.insert("prompt".into(), JsonValue::Str(take.prompt.clone()));
            sm.insert("negative_prompt".into(), JsonValue::Str(take.negative_prompt.clone()));
            sm.insert("auto_enhance".into(), JsonValue::Bool(auto_enhance));
            sm.insert("enhance_style".into(), JsonValue::Str(enhance_style.clone()));
            sm.insert(
                "enhanced_prompt".into(),
                take.enhanced_prompt.clone().map(JsonValue::Str).unwrap_or(JsonValue::Null),
            );
            sm.insert(
                "enhanced_negative_prompt".into(),
                take.enhanced_negative_prompt
                    .clone()
                    .map(JsonValue::Str)
                    .unwrap_or(JsonValue::Null),
            );
            if let Some(esk) = body.get_str("enhanced_source_key").filter(|s| !s.is_empty()) {
                sm.insert("enhanced_source_key".into(), JsonValue::Str(esk.to_string()));
            }
            sm.insert("param_mode".into(), JsonValue::Str(take.param_mode.clone()));
            sm.insert("priority".into(), JsonValue::Str(take.priority.clone()));
            sm.insert("audio_mode".into(), JsonValue::Str(take.audio_mode.clone()));
            sm.insert("manual_params".into(), take.manual_params.clone());
            // Keep all attached cut materials (including unchecked ones) on cut.settings,
            // while TakeRecord.assets records strictly the enabled materials used for generation.
            let persisted_assets = body
                .get("cut_assets")
                .map(TakeAssets::from_json)
                .map(|a| a.to_json())
                .unwrap_or_else(|| take.assets.to_json());
            sm.insert("assets".into(), persisted_assets);
            if let Some(dm) = body.get("disabled_materials") {
                if matches!(dm, JsonValue::Object(_)) {
                    sm.insert("disabled_materials".into(), dm.clone());
                }
            }
            sm.insert(
                "link_source".into(),
                take.link_source
                    .as_ref()
                    .map(CutLinkSource::to_json)
                    .unwrap_or(JsonValue::Null),
            );
            if let Some(lk) = body.get("last_key_link_source") {
                sm.insert("last_key_link_source".into(), lk.clone());
            }
            if let Some(target_cut) = proj.cuts.iter_mut().find(|c| c.id == cut.id) {
                target_cut.settings = Some(JsonValue::from_obj(sm));
                target_cut.link_source = take.link_source.clone();
            }
            proj.last_selected_cut_id = Some(cut.id.clone());
        }

        let odir = st.outputs_dir(&proj.id).map_err(|e| (500, e))?;
        let _ = fs::create_dir_all(&odir);

        let eff_prompt = take.enhanced_prompt.as_deref().unwrap_or(&take.prompt);
        let combined_prompt = match (take.system_prompt.trim().is_empty(), eff_prompt.trim().is_empty()) {
            (true, _) => eff_prompt.to_string(),
            (false, true) => take.system_prompt.clone(),
            (false, false) => format!("{}\n\n{}", take.system_prompt.trim(), eff_prompt.trim()),
        };
        let prompt_file = odir.join(format!("{}_prompt.txt", take.id));
        fs::write(&prompt_file, combined_prompt.as_bytes())
            .map_err(|e| (500, format!("write prompt file: {}", e)))?;
        let out_prefix = odir.join(&take.id);
        let cancel_file = odir.join(format!("{}.cancel", take.id));

        let rdna4_fast_mode = body.get_bool("rdna4_fast_mode").unwrap_or(false);
        let (plan, remote_spec) = if let Some((node_id, remote_bus)) = remote::parse_remote_gpu_key(&take.gpu_pci_bus) {
            let node = remote::find_remote_node(&state.cfg, &node_id)
                .ok_or_else(|| (404u16, format!("仮想キュー '{}' が見つかりません", node_id)))?;
            if !node.enabled {
                return Err((400, format!("仮想キュー '{}' は無効化されています", node.name)));
            }
            let assets_meta = remote::collect_take_asset_refs(&proj, &st, &take.assets);
            let rspec = remote::RemoteDispatchSpec {
                node: node.clone(),
                remote_pci_bus: remote_bus,
                gpu_name: take.gpu_name.clone(),
                rdna4_fast_mode,
                take_snapshot: take.clone(),
                prompt_file: prompt_file.clone(),
                assets_meta,
            };
            let neg_for_preview = take
                .enhanced_negative_prompt
                .as_deref()
                .unwrap_or(&take.negative_prompt);
            let preview_payload = rspec.build_spec_json(&combined_prompt, neg_for_preview, false);
            let rval = remote::remote_preview_plan(&node, &preview_payload)
                .map_err(|e| (502u16, format!("仮想キュー ({}) に接続できません: {}", node.name, e)))?;
            let model = rval.get_str("model").unwrap_or("ref2va").to_string();
            let lora = rval.get_str("lora").unwrap_or("").to_string();
            let fl2va_mode = rval.get_bool("fl2va_mode").unwrap_or(false);
            let summary = format!(
                "[{}] {}",
                node.name,
                rval.get_str("summary").unwrap_or("リモート生成")
            );
            let warning = rval.get_str("warning").map(ToString::to_string);
            let manual_params = rval
                .get("manual_params")
                .cloned()
                .unwrap_or_else(|| JsonValue::from_obj(JsonValue::obj()));
            let rplan = engine::ResolvedPlan {
                args: Vec::new(),
                model,
                lora,
                fl2va_mode,
                summary,
                warning,
                manual_params,
            };
            (rplan, Some(rspec))
        } else {
            let p = resolve_generation_plan(
                &state.cfg,
                &inv,
                &proj,
                &st,
                &take,
                &prompt_file,
                &out_prefix,
                &cancel_file,
                rdna4_fast_mode,
            )
            .map_err(|e| (400, e))?;
            (p, None)
        };

        take.status = if will_queue {
            "queued".to_string()
        } else {
            "running".to_string()
        };
        take.resolved_model = plan.model.clone();
        take.resolved_lora = plan.lora.clone();
        take.resolved_args = plan.args.clone();
        proj.takes.push(take.clone());
        proj.cuts.sort_by_key(|c| c.number);
        st.save_project(&proj).map_err(|e| (500, e))?;
        let pending_enhance = pending_enhance_ctx.map(|(ecfg, ectx)| PendingEnhance {
            ecfg,
            ectx,
            prompt_file,
            take_snapshot: take.clone(),
        });
        let init_active = cut.active_take_id.clone();
        (take, plan, out_prefix, cancel_file, pending_enhance, remote_spec, proj.name.clone(), init_active)
    };

    let keep_model = body.get_bool("keep_model").unwrap_or(false);
    let raw_prompt_one_line: String = take
        .prompt
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ");
    let prompt_preview: String = if raw_prompt_one_line.chars().count() > 96 {
        let mut s: String = raw_prompt_one_line.chars().take(95).collect();
        s.push('…');
        s
    } else {
        raw_prompt_one_line
    };
    let gpu_label = if take.gpu_pci_bus.is_empty() {
        "auto".to_string()
    } else {
        format!("PCI {}", take.gpu_pci_bus)
    };
    let specs = format!(
        "{}×{} · {}f@{}fps · seed {} · CFG {:.1} · {}",
        take.width, take.height, take.aligned_frames, take.fps, take.seed, take.cfg, gpu_label
    );
    let meta = JobMeta {
        project_name,
        cut_id: take.cut_id.clone(),
        cut_number: take.cut_number,
        cut_name: take.cut_name.clone(),
        prompt_preview,
        summary: plan.summary.clone(),
        specs,
        gpu_pci_bus: take.gpu_pci_bus.clone(),
        model_label: plan.model.clone(),
        initial_active_take_id,
    };
    match state.jobs.enqueue_generation(
        Arc::clone(&state.cfg),
        Arc::clone(&state.store),
        pid.to_string(),
        take.id.clone(),
        meta,
        plan.args.clone(),
        out_prefix,
        cancel_file,
        keep_model,
        pending_enhance,
        remote_spec,
    ) {
        Ok((job_id, queued, queue_position)) => Ok((
            job_id,
            take.id,
            take.cut_id,
            queued,
            queue_position,
            plan.summary,
            plan.warning,
        )),
        Err(e) => {
            let st = state.store.lock().unwrap();
            if let Ok(mut proj) = st.load_project(pid) {
                if let Some(t) = proj.takes.iter_mut().find(|x| x.id == take.id) {
                    t.status = "failed".to_string();
                    t.error = Some(e.clone());
                }
                let _ = st.save_project(&proj);
            }
            Err((500, e))
        }
    }
}

fn handle_generate(stream: &mut TcpStream, pid: &str, req: &HttpRequest, state: &AppState) {
    let body = match parse_body_json(req) {
        Ok(b) => b,
        Err(e) => {
            send_error(stream, 400, &e);
            return;
        }
    };
    match submit_generation_job(state, pid, &body) {
        Ok((job_id, take_id, _cut_id, queued, queue_position, summary, warning)) => {
            let take_json = {
                let st = state.store.lock().unwrap();
                st.load_project(pid)
                    .ok()
                    .and_then(|p| p.takes.into_iter().find(|t| t.id == take_id))
                    .map(|t| t.to_json())
                    .unwrap_or(JsonValue::Null)
            };
            let mut m = JsonValue::obj();
            m.insert("job_id".into(), JsonValue::Str(job_id));
            m.insert("queued".into(), JsonValue::Bool(queued));
            m.insert("queue_position".into(), JsonValue::Number(queue_position as f64));
            m.insert("queue".into(), state.jobs.queue_snapshot_json());
            m.insert("take".into(), take_json);
            m.insert("summary".into(), JsonValue::Str(summary));
            m.insert(
                "warning".into(),
                warning.map(JsonValue::Str).unwrap_or(JsonValue::Null),
            );
            send_json(stream, 201, &JsonValue::from_obj(m));
        }
        Err((status, e)) => send_error(stream, status, &e),
    }
}

fn handle_delete_takes(stream: &mut TcpStream, pid: &str, req: &HttpRequest, state: &AppState) {
    let body = match parse_body_json(req) {
        Ok(b) => b,
        Err(e) => {
            send_error(stream, 400, &e);
            return;
        }
    };
    let ids: Vec<String> = body
        .get("take_ids")
        .and_then(JsonValue::as_array)
        .map(|a| a.iter().filter_map(JsonValue::as_str).map(String::from).collect())
        .unwrap_or_default();
    let st = state.store.lock().unwrap();
    let mut proj = match st.load_project(pid) {
        Ok(p) => p,
        Err(e) => {
            send_error(stream, 404, &e);
            return;
        }
    };
    let live_active = state.jobs.active_take_ids();
    match st.delete_takes(&mut proj, &ids, &live_active) {
        Ok((deleted, skipped_protected)) => {
            let mut m = JsonValue::obj();
            m.insert("deleted".into(), JsonValue::Number(deleted as f64));
            m.insert(
                "skipped_protected".into(),
                JsonValue::Number(skipped_protected as f64),
            );
            send_json(stream, 200, &JsonValue::from_obj(m));
        }
        Err(e) => send_error(stream, 400, &e),
    }
}

fn handle_extract_frame(stream: &mut TcpStream, pid: &str, req: &HttpRequest, state: &AppState) {
    let body = match parse_body_json(req) {
        Ok(b) => b,
        Err(e) => {
            send_error(stream, 400, &e);
            return;
        }
    };
    let take_id = match body.get_str("take_id") {
        Some(t) => t.to_string(),
        None => {
            send_error(stream, 400, "missing take_id");
            return;
        }
    };
    let mode = body.get_str("mode").unwrap_or("last").to_string();
    let time_sec = body.get_f64("time_sec");
    let frame_idx = body.get_u64("frame_idx");

    let (src_video, source_cut_id, source_cut_number) = {
        let st = state.store.lock().unwrap();
        let proj = match st.load_project(pid) {
            Ok(p) => p,
            Err(e) => {
                send_error(stream, 404, &e);
                return;
            }
        };
        let Some(take) = proj.takes.iter().find(|t| t.id == take_id) else {
            send_error(stream, 404, "take not found");
            return;
        };
        let odir = match st.outputs_dir(&proj.id) {
            Ok(d) => d,
            Err(e) => {
                send_error(stream, 500, &e);
                return;
            }
        };
        let vpath = take
            .video_master
            .as_ref()
            .map(|n| odir.join(n))
            .filter(|p| p.is_file())
            .or_else(|| take.video_preview.as_ref().map(|n| odir.join(n)).filter(|p| p.is_file()));
        let Some(vp) = vpath else {
            send_error(stream, 404, "take video file not found");
            return;
        };
        (vp, take.cut_id.clone(), take.cut_number)
    };

    let extracted = match media::extract_frame_png(&state.cfg, &src_video, &mode, time_sec, frame_idx) {
        Ok(x) => x,
        Err(e) => {
            send_error(stream, 500, &e);
            return;
        }
    };

    let orig_name = if mode == "first" {
        format!("cut{}_first.png", source_cut_number)
    } else if extracted.is_last_frame {
        format!("cut{}_last.png", source_cut_number)
    } else {
        format!("cut{}_{:.2}s.png", source_cut_number, extracted.point_sec)
    };

    let st = state.store.lock().unwrap();
    let mut proj = match st.load_project(pid) {
        Ok(p) => p,
        Err(e) => {
            send_error(stream, 404, &e);
            return;
        }
    };
    let (asset, _) = match st.store_asset(&mut proj, "extracted_frame", &orig_name, &extracted.png_bytes) {
        Ok(a) => a,
        Err(e) => {
            send_error(stream, 500, &e);
            return;
        }
    };

    let link = CutLinkSource {
        source_cut_id,
        source_cut_number,
        source_take_id: take_id,
        point_sec: extracted.point_sec,
        point_frame: extracted.point_frame,
        is_last_frame: extracted.is_last_frame,
    };

    let mut m = JsonValue::obj();
    m.insert("asset".into(), asset.to_json());
    m.insert("link_source".into(), link.to_json());
    m.insert("total_duration_sec".into(), JsonValue::Number(extracted.total_duration_sec));
    send_json(stream, 200, &JsonValue::from_obj(m));
}

fn handle_get_sequence_edit(stream: &mut TcpStream, pid: &str, state: &AppState) {
    let proj = {
        let st = state.store.lock().unwrap();
        match st.load_project(pid) {
            Ok(p) => p,
            Err(e) => {
                send_error(stream, 404, &e);
                return;
            }
        }
    };
    let store_ro = match ProjectStore::new(&state.cfg.data_dir) {
        Ok(s) => s,
        Err(e) => {
            send_error(stream, 500, &e);
            return;
        }
    };
    match media::build_sequence_edit_overview(&state.cfg, &store_ro, &proj) {
        Ok(v) => send_json(stream, 200, &v),
        Err(e) => send_error(stream, 500, &e),
    }
}

fn handle_put_sequence_edit(stream: &mut TcpStream, pid: &str, req: &HttpRequest, state: &AppState) {
    let body = match parse_body_json(req) {
        Ok(b) => b,
        Err(e) => {
            send_error(stream, 400, &e);
            return;
        }
    };
    let st = state.store.lock().unwrap();
    let mut proj = match st.load_project(pid) {
        Ok(p) => p,
        Err(e) => {
            send_error(stream, 404, &e);
            return;
        }
    };
    if let Some((code, err_j)) = check_rest_concurrency(&body, proj.revision, proj.updated_at) {
        send_json(stream, code, &err_j);
        return;
    }

    if let Some(ce_v) = body.get("cut_edits") {
        let mut new_edits = std::collections::BTreeMap::new();
        match ce_v {
            JsonValue::Object(map) => {
                for (k, ev) in map {
                    if let Some(ce) = store::CutSequenceEdit::from_json(ev, Some(k)) {
                        if let (Some(ts), Some(te)) = (ce.trim_start_sec, ce.trim_end_sec) {
                            if te <= ts + 0.05 {
                                send_error(
                                    stream,
                                    400,
                                    &format!("終了時間({:.2}秒)は開始時間({:.2}秒)より大きくしてください", te, ts),
                                );
                                return;
                            }
                        }
                        if !ce.is_default() {
                            new_edits.insert(ce.cut_id.clone(), ce);
                        }
                    }
                }
            }
            JsonValue::Array(arr) => {
                for ev in arr {
                    if let Some(ce) = store::CutSequenceEdit::from_json(ev, None) {
                        if let (Some(ts), Some(te)) = (ce.trim_start_sec, ce.trim_end_sec) {
                            if te <= ts + 0.05 {
                                send_error(
                                    stream,
                                    400,
                                    &format!("終了時間({:.2}秒)は開始時間({:.2}秒)より大きくしてください", te, ts),
                                );
                                return;
                            }
                        }
                        if !ce.is_default() {
                            new_edits.insert(ce.cut_id.clone(), ce);
                        }
                    }
                }
            }
            _ => {}
        }
        proj.sequence_edit.cut_edits = new_edits;
    }

    if let Some(ins_arr) = body.get("inserts").and_then(JsonValue::as_array) {
        let mut new_inserts = Vec::with_capacity(ins_arr.len());
        for iv in ins_arr {
            let Some(mut ins) = store::SequenceInsertClip::from_json(iv) else {
                send_error(stream, 400, "無効な外部動画クリップ項目が含まれています (asset_id が必要)");
                return;
            };
            if !proj.assets.contains_key(&ins.asset_id) {
                send_error(stream, 400, &format!("アセットが見つかりません: {}", ins.asset_id));
                return;
            }
            if let (Some(ts), Some(te)) = (ins.trim_start_sec, ins.trim_end_sec) {
                if te <= ts + 0.05 {
                    send_error(
                        stream,
                        400,
                        &format!(
                            "外部動画「{}」の終了時間({:.2}秒)は開始時間({:.2}秒)より大きくしてください",
                            ins.name, te, ts
                        ),
                    );
                    return;
                }
            }
            // Keep after_cut_number synced when after_cut_id matches a cut
            if ins.position == "after_cut" {
                if let Some(ref cid) = ins.after_cut_id {
                    if let Some(c) = proj.cuts.iter().find(|c| c.id == *cid) {
                        ins.after_cut_number = Some(c.number);
                    }
                } else if let Some(cn) = ins.after_cut_number {
                    if let Some(c) = proj.cuts.iter().find(|c| c.number == cn) {
                        ins.after_cut_id = Some(c.id.clone());
                    }
                }
            } else {
                ins.after_cut_id = None;
                ins.after_cut_number = None;
            }
            new_inserts.push(ins);
        }
        proj.sequence_edit.inserts = new_inserts;
    }

    proj.touch_project(now_unix_secs());
    if let Err(e) = st.save_project(&proj) {
        send_error(stream, 500, &e);
        return;
    }
    drop(st);
    let store_ro = match ProjectStore::new(&state.cfg.data_dir) {
        Ok(s) => s,
        Err(e) => {
            send_error(stream, 500, &e);
            return;
        }
    };
    match media::build_sequence_edit_overview(&state.cfg, &store_ro, &proj) {
        Ok(v) => send_json(stream, 200, &v),
        Err(e) => send_error(stream, 500, &e),
    }
}

fn handle_render_sequence(stream: &mut TcpStream, pid: &str, req: &HttpRequest, state: &AppState) {
    let body = match parse_body_json(req) {
        Ok(b) => b,
        Err(e) => {
            send_error(stream, 400, &e);
            return;
        }
    };
    let start_cut = body.get_i64("start_cut").unwrap_or(0) as i32;
    let end_cut = body.get_i64("end_cut").unwrap_or(9999) as i32;
    let name = body.get_str("name").unwrap_or("");
    let mut opts = media::RenderSequenceOptions::default();
    if let Some(inc) = body.get_bool("include_inserts") {
        opts.include_inserts = inc;
    }
    if let Some(au) = body.get_bool("allow_unshot") {
        opts.allow_unshot = au;
    }
    if let Some(w) = body.get_u64("width") {
        if w >= 64 {
            opts.width_override = Some(w as usize);
        }
    }
    if let Some(h) = body.get_u64("height") {
        if h >= 64 {
            opts.height_override = Some(h as usize);
        }
    }
    if let Some(f) = body.get_u64("fps") {
        if f >= 1 && f <= 120 {
            opts.fps_override = Some(f as usize);
        }
    }
    if let Some(obj) = body.get("out_overrides").and_then(JsonValue::as_object) {
        for (k, v) in obj {
            if let Some(sec) = v.as_f64() {
                if sec > 0.05 {
                    opts.out_overrides.insert(k.clone(), sec);
                }
            }
        }
    }

    // A14: Run FFmpeg/ffprobe without holding state.store mutex so concurrent GPU jobs are never blocked
    match media::render_cut_sequence_unlocked(
        &state.cfg,
        &state.store,
        pid,
        start_cut,
        end_cut,
        name,
        &opts,
    ) {
        Ok(rec) => {
            let mut m = JsonValue::obj();
            m.insert("render".into(), rec.to_json());
            send_json(stream, 201, &JsonValue::from_obj(m));
        }
        Err(e) => {
            let code = if e.contains("project not found") { 404 } else { 400 };
            send_error(stream, code, &e);
        }
    }
}

fn handle_delete_render(stream: &mut TcpStream, pid: &str, rid: &str, state: &AppState) {
    if sanitize_id(rid).is_err() {
        send_error(stream, 400, "invalid render id");
        return;
    }
    let st = state.store.lock().unwrap();
    let mut proj = match st.load_project(pid) {
        Ok(p) => p,
        Err(e) => {
            send_error(stream, 404, &e);
            return;
        }
    };
    let rdir = match st.renders_dir(&proj.id) {
        Ok(d) => d,
        Err(e) => {
            send_error(stream, 500, &e);
            return;
        }
    };
    let mut files_to_remove: Vec<PathBuf> = Vec::new();
    proj.renders.retain(|r| {
        if r.id == rid {
            files_to_remove.push(rdir.join(&r.file_name));
            false
        } else {
            true
        }
    });
    if !files_to_remove.is_empty() {
        proj.touch_project(now_unix_secs());
    }
    if let Err(e) = st.save_project(&proj) {
        send_error(stream, 500, &e);
        return;
    }
    for p in files_to_remove {
        if p.is_file() {
            if let Err(e) = fs::remove_file(&p) {
                eprintln!("[WARN] Failed to delete render file {}: {}", p.display(), e);
            }
        }
    }
    let mut m = JsonValue::obj();
    m.insert("ok".into(), JsonValue::Bool(true));
    send_json(stream, 200, &JsonValue::from_obj(m));
}

pub(crate) fn load_vision_images_for_enhance(
    st: &ProjectStore,
    proj: &store::ProjectData,
    assets: &TakeAssets,
) -> Vec<(String, Vec<u8>, String)> {
    // Collect all attached keyframes and reference images (up to 4 unique images, max 8 MiB each)
    let mut candidates: Vec<(String, &str)> = Vec::new();
    if let Some(ref aid) = assets.first_key {
        candidates.push(("Start Keyframe".to_string(), aid.as_str()));
    }
    if let Some(ref aid) = assets.last_key {
        candidates.push(("End Keyframe".to_string(), aid.as_str()));
    }
    for k in &assets.keys {
        candidates.push((format!("Keyframe f{}", k.frame_idx), k.asset.as_str()));
    }
    for (idx, aid) in assets.ref_images.iter().enumerate() {
        candidates.push((format!("<Picture {}>", idx + 1), aid.as_str()));
    }

    // Deduplicate identical asset IDs while combining their role labels
    let mut ordered: Vec<(String, String)> = Vec::new();
    for (role, aid) in candidates {
        if let Some(entry) = ordered.iter_mut().find(|(id, _)| id == aid) {
            entry.1.push_str(" / ");
            entry.1.push_str(&role);
        } else if ordered.len() < 4 {
            ordered.push((aid.to_string(), role));
        }
    }

    let mut out = Vec::new();
    for (aid, role) in ordered {
        let Ok((path, meta)) = st.asset_file_path(proj, &aid) else {
            continue;
        };
        let Ok(bytes) = fs::read(&path) else {
            continue;
        };
        if bytes.len() > 8 * 1024 * 1024 {
            continue;
        }
        let mime = store::mime_from_ext(&meta.ext).to_string();
        out.push((role, bytes, mime));
    }
    out
}

fn build_enhancer_cfg_override(base: &EnhancerConfig, body: &JsonValue) -> EnhancerConfig {
    let mut c = base.clone();
    if let Some(b) = body.get_bool("enabled_by_default") {
        c.enabled_by_default = b;
    }
    if let Some(s) = body.get_str("provider").filter(|s| !s.is_empty()) {
        c.provider = s.to_string();
    }
    if let Some(s) = body.get_str("api_url") {
        c.api_url = s.trim().to_string();
    }
    if let Some(s) = body.get_str("model") {
        c.model = s.trim().to_string();
    }
    if let Some(s) = body.get_str("api_key") {
        if !s.trim().is_empty() {
            c.api_key = s.trim().to_string();
        }
    }
    if body.get_bool("clear_api_key").unwrap_or(false) {
        c.api_key.clear();
    }
    if let Some(b) = body.get_bool("send_vision") {
        c.send_vision = b;
    }
    if let Some(b) = body.get_bool("enable_thinking") {
        c.enable_thinking = b;
    }
    if let Some(mt) = body.get_f64("max_tokens") {
        if mt >= 1.0 {
            c.max_tokens = (mt.round() as u32).clamp(128, 16384);
        }
    }
    if let Some(ts) = body.get_f64("timeout_sec") {
        if ts >= 1.0 {
            c.timeout_sec = (ts.round() as u32).clamp(10, 1800);
        }
    }
    if let Some(t) = body.get_f64("temperature") {
        c.temperature = t.clamp(0.0, 1.5);
    }
    if let Some(val) = body.get("top_p") {
        if matches!(val, JsonValue::Null) {
            c.top_p = None;
        } else if let Some(p) = val.as_f64() {
            c.top_p = if p > 0.0 { Some(p.clamp(0.01, 1.0)) } else { None };
        }
    }
    if let Some(val) = body.get("top_k") {
        if matches!(val, JsonValue::Null) {
            c.top_k = None;
        } else if let Some(k) = val.as_f64() {
            c.top_k = if k >= 1.0 {
                Some((k.round() as u32).clamp(1, 1000))
            } else {
                None
            };
        }
    }
    if let Some(s) = body.get_str("default_style").filter(|s| !s.is_empty()) {
        c.default_style = s.to_string();
    }
    if let Some(obj) = body.get("custom_system_prompts").and_then(JsonValue::as_object) {
        c.custom_system_prompts.clear();
        for (k, v) in obj {
            if let Some(txt) = v.as_str() {
                let def = enhancer::default_system_prompt_for(k);
                if !txt.trim().is_empty() && txt.trim() != def.trim() {
                    c.custom_system_prompts.insert(k.clone(), txt.to_string());
                }
            }
        }
    }
    c
}

fn handle_save_enhancer_config(stream: &mut TcpStream, req: &HttpRequest, state: &AppState) {
    let body = match parse_body_json(req) {
        Ok(b) => b,
        Err(e) => {
            send_error(stream, 400, &e);
            return;
        }
    };
    let current = EnhancerConfig::load(&state.cfg);
    let mut next = build_enhancer_cfg_override(&current, &body);
    next.configured = true;
    if let Err(e) = next.save(&state.cfg) {
        send_error(stream, 500, &e);
        return;
    }
    send_json(stream, 200, &next.to_public_json());
}

fn handle_probe_enhancer(stream: &mut TcpStream, req: &HttpRequest, state: &AppState) {
    let body = parse_body_json(req).unwrap_or_else(|_| JsonValue::Object(BTreeMap::new()));
    let current = EnhancerConfig::load(&state.cfg);
    let probe_cfg = build_enhancer_cfg_override(&current, &body);
    match enhancer::probe_models(&probe_cfg) {
        Ok(models) => {
            let mut m = JsonValue::obj();
            m.insert("ok".into(), JsonValue::Bool(true));
            m.insert(
                "models".into(),
                JsonValue::Array(models.into_iter().map(JsonValue::Str).collect()),
            );
            send_json(stream, 200, &JsonValue::from_obj(m));
        }
        Err(e) => send_error(stream, 400, &e),
    }
}

fn handle_enhance_prompt(stream: &mut TcpStream, pid: &str, req: &HttpRequest, state: &AppState) {
    let body = match parse_body_json(req) {
        Ok(b) => b,
        Err(e) => {
            send_error(stream, 400, &e);
            return;
        }
    };
    let ecfg = EnhancerConfig::load(&state.cfg);
    let assets = body.get("assets").map(TakeAssets::from_json).unwrap_or_default();
    let fps = (body.get_u64("fps").unwrap_or(24) as usize).clamp(8, 60);
    let duration_mode = body.get_str("duration_mode").unwrap_or("frames");
    let raw_frames = if duration_mode == "seconds" {
        (body.get_f64("duration_sec").unwrap_or(5.0) * fps as f64).round().max(5.0) as usize
    } else {
        body.get_u64("frames").unwrap_or(124) as usize
    };
    let max_f = body
        .get("manual_params")
        .map(engine::max_frames_for_manual_params)
        .unwrap_or(engine::MAX_STANDARD_FRAMES);
    let aligned_frames = align_h3_frames(raw_frames).min(max_f);

    let vision_images = if ecfg.send_vision {
        let st = state.store.lock().unwrap();
        st.load_project(pid)
            .ok()
            .map(|proj| load_vision_images_for_enhance(&st, &proj, &assets))
            .unwrap_or_default()
    } else {
        Vec::new()
    };

    let ectx = EnhanceContext {
        prompt: body.get_str("prompt").unwrap_or("").to_string(),
        system_prompt: body.get_str("system_prompt").unwrap_or("").to_string(),
        negative_prompt: body.get_str("negative_prompt").unwrap_or("").to_string(),
        style: body.get_str("enhance_style").unwrap_or("h3_enhance").to_string(),
        duration_sec: aligned_frames as f64 / fps.max(1) as f64,
        fps,
        has_first_key: assets.first_key.is_some()
            || assets.keys.iter().any(|k| k.frame_idx == 0),
        has_last_key: assets.last_key.is_some()
            || assets.keys.iter().any(|k| k.frame_idx + 1 == aligned_frames),
        ref_image_count: assets.ref_images.len(),
        ref_video_count: assets.ref_videos.len(),
        has_audio: assets.audio.is_some(),
        is_silence: body.get_str("audio_mode").unwrap_or("auto") == "silence",
        vision_images,
    };

    match enhancer::enhance_prompt(&ecfg, &ectx) {
        Ok(res) => {
            let mut m = JsonValue::obj();
            m.insert("enhanced_prompt".into(), JsonValue::Str(res.enhanced_prompt));
            m.insert(
                "enhanced_negative".into(),
                res.enhanced_negative.map(JsonValue::Str).unwrap_or(JsonValue::Null),
            );
            m.insert("model_used".into(), JsonValue::Str(res.model_used));
            send_json(stream, 200, &JsonValue::from_obj(m));
        }
        Err(e) => send_error(stream, 400, &e),
    }
}

// ---------------------------------------------------------------------------
// Project Backup (ZIP64 streaming) & Restore (atomic replace)
// ---------------------------------------------------------------------------

pub(crate) struct BackupPlanSummary {
    pub project_name: String,
    pub file_name: String,
    pub file_count: usize,
    pub estimated_size_bytes: u64,
}

fn sanitize_backup_file_stem(name: &str, fallback: &str) -> String {
    let cleaned: String = name
        .trim()
        .chars()
        .map(|c| match c {
            '/' | '\\' | ':' | '*' | '?' | '"' | '<' | '>' | '|' | '\r' | '\n' | '\t' => '_',
            _ => c,
        })
        .take(64)
        .collect();
    let trimmed = cleaned.trim_matches(['.', ' ', '_']);
    if trimmed.is_empty() {
        fallback.to_string()
    } else {
        trimmed.to_string()
    }
}

pub(crate) fn collect_cut_referenced_asset_ids(proj: &ProjectData) -> HashSet<String> {
    let mut ids = HashSet::new();
    for c in &proj.cuts {
        if let Some(ref settings) = c.settings {
            if let Some(assets_v) = settings.get("assets") {
                TakeAssets::from_json(assets_v).collect_ids(&mut ids);
            }
        }
        for sfx in &c.sfx_files {
            if !sfx.asset.is_empty() {
                ids.insert(sfx.asset.clone());
            }
        }
    }
    for ins in &proj.sequence_edit.inserts {
        if !ins.asset_id.is_empty() {
            ids.insert(ins.asset_id.clone());
        }
    }
    ids
}

fn build_filtered_project_for_backup(
    proj: &ProjectData,
    include_history: bool,
    include_renders: bool,
) -> (ProjectData, Vec<(String, PathBuf)>, u64) {
    let mut out = proj.clone();
    if !include_history {
        out.takes.clear();
        for c in &mut out.cuts {
            c.active_take_id = None;
            c.link_source = None;
            if let Some(JsonValue::Object(ref mut sm)) = c.settings {
                sm.insert("link_source".into(), JsonValue::Null);
                sm.insert("last_key_link_source".into(), JsonValue::Null);
            }
        }
        let keep_ids = collect_cut_referenced_asset_ids(&out);
        out.assets.retain(|id, _| keep_ids.contains(id));
    }
    if !include_renders {
        out.renders.clear();
    }
    (out, Vec::new(), 0)
}

pub(crate) fn plan_project_backup_files(
    st: &ProjectStore,
    proj: &ProjectData,
    include_history: bool,
    include_renders: bool,
) -> Result<(Vec<u8>, Vec<(String, PathBuf, u64)>, BackupPlanSummary), String> {
    let (mut filtered, _, _) = build_filtered_project_for_backup(proj, include_history, include_renders);

    let adir = st.assets_dir(&proj.id)?;
    let odir = st.outputs_dir(&proj.id)?;
    let rdir = st.renders_dir(&proj.id)?;

    // Drop render metadata whose MP4 file is missing on disk so restored JSON stays consistent (A07).
    if include_renders {
        filtered.renders.retain(|r| rdir.join(&r.file_name).is_file());
    }
    let proj_json_bytes = filtered.to_json().to_pretty_string().into_bytes();

    let mut files: Vec<(String, PathBuf, u64)> = Vec::new();
    let mut seen: HashSet<String> = HashSet::new();

    // 1. Assets
    for meta in filtered.assets.values() {
        let fname = meta.file_name();
        let p = adir.join(&fname);
        if let Ok(md) = fs::metadata(&p) {
            if md.is_file() {
                let rel = format!("assets/{}", fname);
                if seen.insert(rel.clone()) {
                    files.push((rel, p, md.len()));
                }
            }
        }
    }

    // 2. Outputs (when include_history)
    if include_history {
        if let Ok(rd) = fs::read_dir(&odir) {
            let mut out_entries: Vec<(String, PathBuf, u64)> = Vec::new();
            for entry in rd.flatten() {
                let p = entry.path();
                if let Ok(md) = fs::metadata(&p) {
                    if md.is_file() {
                        if let Some(fname) = p.file_name().and_then(|n| n.to_str()) {
                            if fname.ends_with(".cancel") {
                                continue;
                            }
                            let rel = format!("outputs/{}", fname);
                            if seen.insert(rel.clone()) {
                                out_entries.push((rel, p, md.len()));
                            }
                        }
                    }
                }
            }
            out_entries.sort_by(|a, b| a.0.cmp(&b.0));
            files.extend(out_entries);
        }
    }

    // 3. Renders (when include_renders)
    if include_renders {
        for r in &filtered.renders {
            let p = rdir.join(&r.file_name);
            if let Ok(md) = fs::metadata(&p) {
                if md.is_file() {
                    let rel = format!("renders/{}", r.file_name);
                    if seen.insert(rel.clone()) {
                        files.push((rel, p, md.len()));
                    }
                }
            }
        }
    }

    // Exact Store ZIP64 size estimate (zero disk content hashing)
    let mut total_payload = proj_json_bytes.len() as u64;
    let mut header_overhead = 30u64 + "project.json".len() as u64 + 46 + "project.json".len() as u64;
    for (rel, _, sz) in &files {
        total_payload += *sz;
        header_overhead += 30 + rel.len() as u64 + 46 + rel.len() as u64 + 28;
    }
    let estimated_size_bytes = total_payload + header_overhead + 98;
    let stem = sanitize_backup_file_stem(&proj.name, &proj.id);
    let suffix = match (include_history, include_renders) {
        (true, true) => "full",
        (true, false) => "with_history",
        (false, true) => "settings_and_renders",
        (false, false) => "settings_only",
    };
    let file_name = format!("h3rust_backup_{}_{}.zip", stem, suffix);
    let summary = BackupPlanSummary {
        project_name: proj.name.clone(),
        file_name,
        file_count: files.len() + 1,
        estimated_size_bytes,
    };
    Ok((proj_json_bytes, files, summary))
}

pub(crate) fn build_prepared_backup_entries(
    proj_json_bytes: Vec<u8>,
    files: Vec<(String, PathBuf, u64)>,
) -> Result<Vec<zip_io::PreparedZipEntry>, String> {
    let mut entries = Vec::with_capacity(files.len() + 1);
    entries.push(zip_io::PreparedZipEntry::from_bytes("project.json", proj_json_bytes));
    for (rel, path, _) in files {
        entries.push(zip_io::PreparedZipEntry::from_file(rel, path)?);
    }
    Ok(entries)
}

fn dir_files_stats(dir: &Path, skip_cancel: bool) -> (usize, u64) {
    let mut count = 0usize;
    let mut total = 0u64;
    if let Ok(rd) = fs::read_dir(dir) {
        for entry in rd.flatten() {
            let p = entry.path();
            if skip_cancel {
                if let Some(n) = p.file_name().and_then(|x| x.to_str()) {
                    if n.ends_with(".cancel") {
                        continue;
                    }
                }
            }
            if let Ok(md) = fs::metadata(&p) {
                if md.is_file() {
                    count += 1;
                    total += md.len();
                }
            }
        }
    }
    (count, total)
}

fn handle_backup_info(stream: &mut TcpStream, pid: &str, state: &AppState) {
    let (proj, adir, odir, rdir) = {
        let st = state.store.lock().unwrap();
        let proj = match st.load_project(pid) {
            Ok(p) => p,
            Err(e) => {
                send_error(stream, 404, &e);
                return;
            }
        };
        let adir = match st.assets_dir(&proj.id) {
            Ok(d) => d,
            Err(e) => {
                send_error(stream, 500, &e);
                return;
            }
        };
        let odir = match st.outputs_dir(&proj.id) {
            Ok(d) => d,
            Err(e) => {
                send_error(stream, 500, &e);
                return;
            }
        };
        let rdir = match st.renders_dir(&proj.id) {
            Ok(d) => d,
            Err(e) => {
                send_error(stream, 500, &e);
                return;
            }
        };
        (proj, adir, odir, rdir)
    };

    let cut_asset_ids = collect_cut_referenced_asset_ids(&proj);
    let mut cut_assets_count = 0usize;
    let mut cut_assets_bytes = 0u64;
    let mut all_assets_count = 0usize;
    let mut all_assets_bytes = 0u64;
    for (id, meta) in &proj.assets {
        if let Ok(md) = fs::metadata(adir.join(meta.file_name())) {
            if md.is_file() {
                all_assets_count += 1;
                all_assets_bytes += md.len();
                if cut_asset_ids.contains(id) {
                    cut_assets_count += 1;
                    cut_assets_bytes += md.len();
                }
            }
        }
    }
    let (outputs_count, outputs_bytes) = dir_files_stats(&odir, true);
    let (renders_count, renders_bytes) = dir_files_stats(&rdir, false);
    let has_active_jobs = state.jobs.has_active_jobs_for_project(&proj.id);

    let mut m = JsonValue::obj();
    m.insert("project_id".into(), JsonValue::Str(proj.id));
    m.insert("project_name".into(), JsonValue::Str(proj.name));
    m.insert("cut_count".into(), JsonValue::Number(proj.cuts.len() as f64));
    m.insert("take_count".into(), JsonValue::Number(proj.takes.len() as f64));
    m.insert("render_count".into(), JsonValue::Number(proj.renders.len() as f64));
    m.insert("cut_assets_count".into(), JsonValue::Number(cut_assets_count as f64));
    m.insert("cut_assets_bytes".into(), JsonValue::Number(cut_assets_bytes as f64));
    m.insert("all_assets_count".into(), JsonValue::Number(all_assets_count as f64));
    m.insert("all_assets_bytes".into(), JsonValue::Number(all_assets_bytes as f64));
    m.insert("outputs_count".into(), JsonValue::Number(outputs_count as f64));
    m.insert("outputs_bytes".into(), JsonValue::Number(outputs_bytes as f64));
    m.insert("renders_count".into(), JsonValue::Number(renders_count as f64));
    m.insert("renders_bytes".into(), JsonValue::Number(renders_bytes as f64));
    m.insert("has_active_jobs".into(), JsonValue::Bool(has_active_jobs));
    send_json(stream, 200, &JsonValue::from_obj(m));
}

fn parse_query_bool(req: &HttpRequest, key: &str, default: bool) -> bool {
    match req.query.get(key).map(|s| s.trim().to_ascii_lowercase()) {
        Some(ref v) if v == "1" || v == "true" || v == "yes" || v == "on" => true,
        Some(ref v) if v == "0" || v == "false" || v == "no" || v == "off" => false,
        _ => default,
    }
}

fn handle_backup_project(stream: &mut TcpStream, pid: &str, req: &HttpRequest, state: &AppState) {
    let include_history = parse_query_bool(req, "include_history", true);
    let include_renders = parse_query_bool(req, "include_renders", false);

    let (proj_json_bytes, files, summary) = {
        let st = state.store.lock().unwrap();
        let proj = match st.load_project(pid) {
            Ok(p) => p,
            Err(e) => {
                send_error(stream, 404, &e);
                return;
            }
        };
        match plan_project_backup_files(&st, &proj, include_history, include_renders) {
            Ok(x) => x,
            Err(e) => {
                send_error(stream, 500, &e);
                return;
            }
        }
    };

    let entries = match build_prepared_backup_entries(proj_json_bytes, files) {
        Ok(e) => e,
        Err(e) => {
            send_error(stream, 500, &e);
            return;
        }
    };

    let total_size = zip_io::compute_zip64_store_size(&entries);
    let ascii_fallback: String = summary
        .file_name
        .chars()
        .map(|c| if c.is_ascii_alphanumeric() || matches!(c, '.' | '_' | '-') { c } else { '_' })
        .collect();
    let encoded_name = http::percent_encode_rfc5987(&summary.file_name);
    let hdr = format!(
        "HTTP/1.1 200 OK\r\nContent-Type: application/zip\r\nContent-Length: {}\r\nContent-Disposition: attachment; filename=\"{}\"; filename*=UTF-8''{}\r\nCache-Control: no-store\r\nConnection: close\r\n\r\n",
        total_size, ascii_fallback, encoded_name
    );
    if stream.write_all(hdr.as_bytes()).is_err() {
        return;
    }
    let _ = zip_io::write_zip64_store(&entries, stream);
}

fn handle_restore_project(stream: &mut TcpStream, pid: &str, req: &HttpRequest, state: &AppState) {
    if sanitize_id(pid).is_err() {
        send_error(stream, 400, "invalid project id");
        return;
    }
    if state.jobs.has_active_jobs_for_project(pid) {
        send_error(
            stream,
            409,
            "このプロジェクトに実行中または待機中の動画生成ジョブがあるためリストアできません（完了またはキャンセル後に実行してください）",
        );
        return;
    }
    let Some(ref zip_path) = req.body_file else {
        send_error(stream, 400, "バックアップ ZIP ファイルが送信されていません");
        return;
    };
    if fs::metadata(zip_path).map(|m| m.len()).unwrap_or(0) < 22 {
        send_error(stream, 400, "有効な ZIP ファイルではありません");
        return;
    }

    let name_mode = req
        .query
        .get("name_mode")
        .map(|s| s.trim().to_ascii_lowercase())
        .unwrap_or_else(|| "keep".to_string());

    // Confirm target project exists & remember its current name
    let (target_dir, current_name, root_dir) = {
        let st = state.store.lock().unwrap();
        let cur_proj = match st.load_project(pid) {
            Ok(p) => p,
            Err(e) => {
                send_error(stream, 404, &e);
                return;
            }
        };
        let pdir = match st.project_dir(pid) {
            Ok(d) => d,
            Err(e) => {
                send_error(stream, 400, &e);
                return;
            }
        };
        (pdir, cur_proj.name, st.root_dir.clone())
    };

    let stage_dir = root_dir.join(format!("_restore_stage_{}", make_unique_id("stg")));
    struct DirCleanupGuard(Option<PathBuf>);
    impl Drop for DirCleanupGuard {
        fn drop(&mut self) {
            if let Some(d) = self.0.take() {
                let _ = fs::remove_dir_all(d);
            }
        }
    }
    let mut stage_guard = DirCleanupGuard(Some(stage_dir.clone()));

    let (extracted_files, extracted_bytes) = match zip_io::extract_project_zip(zip_path, &stage_dir) {
        Ok(x) => x,
        Err(e) => {
            send_error(stream, 400, &e);
            return;
        }
    };

    // Parse & validate project.json inside staged directory
    let staged_json_path = stage_dir.join("project.json");
    let raw_json = match fs::read_to_string(&staged_json_path) {
        Ok(s) => s,
        Err(e) => {
            send_error(stream, 400, &format!("project.json 読み込み失敗: {}", e));
            return;
        }
    };
    let parsed_val = match json::parse_json(&raw_json) {
        Ok(v) => v,
        Err(e) => {
            send_error(stream, 400, &format!("project.json が不正です: {}", e));
            return;
        }
    };
    let Some(mut restored) = ProjectData::from_json(&parsed_val) else {
        send_error(stream, 400, "project.json のデータ構造が不正です");
        return;
    };

    let backup_project_name = restored.name.clone();
    restored.id = pid.to_string();
    restored.updated_at = now_unix_secs();
    if name_mode != "backup" {
        restored.name = current_name;
    }
    // Normalize any in-flight take states from backup snapshot
    for t in &mut restored.takes {
        if t.status == "running" || t.status == "queued" {
            t.status = "cancelled".to_string();
            if t.error.is_none() {
                t.error = Some("バックアップ時の未完了ジョブをキャンセル状態へ変換しました".to_string());
            }
        }
    }
    if restored.cuts.is_empty() {
        let cid = make_unique_id("cut");
        restored.last_selected_cut_id = Some(cid.clone());
        let now = now_unix_secs();
        restored.cuts.push(CutRecord::new(cid, 0, "Cut 0".to_string(), now));
    }

    if let Err(e) = fs::write(&staged_json_path, restored.to_json().to_pretty_string()) {
        send_error(stream, 500, &format!("project.json 更新失敗: {}", e));
        return;
    }

    // Atomic directory swap under store lock
    let old_backup_dir = root_dir.join(format!("_restore_old_{}", make_unique_id("old")));
    {
        let _st = state.store.lock().unwrap();
        if state.jobs.has_active_jobs_for_project(pid) {
            send_error(
                stream,
                409,
                "このプロジェクトで動画生成が開始されたためリストアを中止しました",
            );
            return;
        }
        if target_dir.exists() {
            if let Err(e) = fs::rename(&target_dir, &old_backup_dir) {
                send_error(
                    stream,
                    500,
                    &format!("既存プロジェクトの退避に失敗しました（別プロセスがファイルを開いている可能性があります）: {}", e),
                );
                return;
            }
        }
        if let Err(e) = fs::rename(&stage_dir, &target_dir) {
            // Rollback
            if old_backup_dir.exists() {
                let _ = fs::rename(&old_backup_dir, &target_dir);
            }
            send_error(stream, 500, &format!("リストア反映に失敗しました: {}", e));
            return;
        }
        // Stage moved into target_dir successfully; disarm stage cleanup and remove old dir
        stage_guard.0 = None;
    }
    if old_backup_dir.exists() {
        let _ = fs::remove_dir_all(&old_backup_dir);
    }

    let mut m = JsonValue::obj();
    m.insert("ok".into(), JsonValue::Bool(true));
    m.insert("project_id".into(), JsonValue::Str(restored.id));
    m.insert("project_name".into(), JsonValue::Str(restored.name));
    m.insert("backup_project_name".into(), JsonValue::Str(backup_project_name));
    m.insert("cuts".into(), JsonValue::Number(restored.cuts.len() as f64));
    m.insert("takes".into(), JsonValue::Number(restored.takes.len() as f64));
    m.insert("renders".into(), JsonValue::Number(restored.renders.len() as f64));
    m.insert("assets".into(), JsonValue::Number(restored.assets.len() as f64));
    m.insert("extracted_files".into(), JsonValue::Number(extracted_files as f64));
    m.insert("extracted_bytes".into(), JsonValue::Number(extracted_bytes as f64));
    send_json(stream, 200, &JsonValue::from_obj(m));
}

// ============================================================================
// Virtual Queue / Remote Node Management Handlers (Main Studio)
// ============================================================================

fn handle_list_remote_nodes(stream: &mut TcpStream, req: &HttpRequest, state: &AppState) {
    let check = req
        .query
        .get("check")
        .map(|v| !matches!(v.as_str(), "0" | "false"))
        .unwrap_or(true);
    let mut m = JsonValue::obj();
    if check {
        let probes = remote::probe_all_remote_nodes(&state.cfg, true, 1500);
        m.insert(
            "nodes".into(),
            JsonValue::Array(probes.iter().map(remote::NodeProbeResult::to_json).collect()),
        );
    } else {
        let nodes = remote::load_remote_nodes(&state.cfg);
        m.insert(
            "nodes".into(),
            JsonValue::Array(nodes.iter().map(remote::RemoteNodeConfig::to_public_json).collect()),
        );
    }
    send_json(stream, 200, &JsonValue::from_obj(m));
}

fn handle_upsert_remote_node(stream: &mut TcpStream, req: &HttpRequest, state: &AppState) {
    let body = match parse_body_json(req) {
        Ok(b) => b,
        Err(e) => {
            send_error(stream, 400, &e);
            return;
        }
    };
    let Some(id) = body.get_str("id").filter(|s| !s.trim().is_empty()) else {
        send_error(stream, 400, "id is required");
        return;
    };
    let Some(url) = body.get_str("url").filter(|s| !s.trim().is_empty()) else {
        send_error(stream, 400, "url is required");
        return;
    };
    let name = body.get_str("name");
    let no_auth = body.get_bool("no_auth").unwrap_or(false);
    let token = if no_auth {
        Some("")
    } else {
        body.get("token").and_then(|v| match v {
            JsonValue::Null => Some(""),
            JsonValue::Str(s) => Some(s.as_str()),
            _ => None,
        })
    };
    let gpu_pci_bus = body.get("gpu_pci_bus").and_then(|v| match v {
        JsonValue::Null => Some(""),
        JsonValue::Str(s) => Some(s.as_str()),
        _ => None,
    });
    let enabled = body.get_bool("enabled");
    let test_conn = body.get_bool("test_connection").unwrap_or(true);

    let saved = match remote::upsert_remote_node(&state.cfg, id, name, url, token, gpu_pci_bus, enabled) {
        Ok(n) => n,
        Err(e) => {
            send_error(stream, 400, &e);
            return;
        }
    };

    let probe = if test_conn && saved.enabled {
        Some(remote::probe_remote_node(&saved, 2500))
    } else {
        None
    };
    let gpus = detect_gpus(&state.cfg);

    let mut m = JsonValue::obj();
    m.insert("ok".into(), JsonValue::Bool(true));
    m.insert(
        "node".into(),
        probe
            .as_ref()
            .map(remote::NodeProbeResult::to_json)
            .unwrap_or_else(|| saved.to_public_json()),
    );
    m.insert("gpus".into(), JsonValue::Array(gpus.iter().map(|g| g.to_json()).collect()));
    send_json(stream, 200, &JsonValue::from_obj(m));
}

fn handle_delete_remote_node(stream: &mut TcpStream, nid: &str, state: &AppState) {
    if state.jobs.has_active_jobs_for_node(nid) {
        send_error(
            stream,
            409,
            "この仮想キューに実行中または待機中のジョブがあるため削除できません（先にキャンセルしてください）",
        );
        return;
    }
    match remote::delete_remote_node(&state.cfg, nid) {
        Ok(true) => {
            let gpus = detect_gpus(&state.cfg);
            let mut m = JsonValue::obj();
            m.insert("ok".into(), JsonValue::Bool(true));
            m.insert("gpus".into(), JsonValue::Array(gpus.iter().map(|g| g.to_json()).collect()));
            send_json(stream, 200, &JsonValue::from_obj(m));
        }
        Ok(false) => send_error(stream, 404, "virtual queue not found"),
        Err(e) => send_error(stream, 400, &e),
    }
}

fn handle_probe_remote_node(stream: &mut TcpStream, nid: &str, state: &AppState) {
    let Some(node) = remote::find_remote_node(&state.cfg, nid) else {
        send_error(stream, 404, "virtual queue not found");
        return;
    };
    let probe = remote::probe_remote_node(&node, 2500);
    send_json(stream, 200, &probe.to_json());
}

fn handle_save_remote_server_config(stream: &mut TcpStream, req: &HttpRequest, state: &AppState) {
    let body = match parse_body_json(req) {
        Ok(b) => b,
        Err(e) => {
            send_error(stream, 400, &e);
            return;
        }
    };
    let mut sc = remote::RemoteServerConfig::load(&state.cfg);
    if let Some(a) = body.get_bool("allow_remote") {
        sc.allow_remote = a;
    }
    if let Some(rt) = body.get_bool("require_token") {
        sc.require_token = rt;
    }
    if body.get_bool("no_auth").unwrap_or(false) {
        sc.require_token = false;
        sc.token.clear();
    } else if let Some(v) = body.get("token") {
        match v {
            JsonValue::Null => sc.token.clear(),
            JsonValue::Str(s) => sc.token = s.trim().to_string(),
            _ => {}
        }
    }
    if sc.require_token && sc.token.trim().is_empty() {
        send_error(stream, 400, "トークン認証を有効にする場合はトークンを入力してください");
        return;
    }
    if let Err(e) = sc.save(&state.cfg) {
        send_error(stream, 500, &e);
        return;
    }
    let mut m = match sc.to_public_json() {
        JsonValue::Object(obj) => obj,
        _ => JsonValue::obj(),
    };
    m.insert("ok".into(), JsonValue::Bool(true));
    send_json(stream, 200, &JsonValue::from_obj(m));
}

// ============================================================================
// Inbound Remote Execution Handlers (Remote Studio worker endpoints)
// ============================================================================

fn handle_remote_info(stream: &mut TcpStream, req: &HttpRequest, state: &AppState) {
    if let Err((code, msg)) = remote::check_remote_auth(req, &state.cfg) {
        send_error(stream, code, &msg);
        return;
    }
    let val = remote::build_remote_info_json(&state.cfg, &state.jobs);
    send_json(stream, 200, &val);
}

fn handle_remote_preview_plan(stream: &mut TcpStream, req: &HttpRequest, state: &AppState) {
    if let Err((code, msg)) = remote::check_remote_auth(req, &state.cfg) {
        send_error(stream, code, &msg);
        return;
    }
    let body = match parse_body_json(req) {
        Ok(b) => b,
        Err(e) => {
            send_error(stream, 400, &e);
            return;
        }
    };
    let (proj, synth_store, take, _) = match remote::build_remote_synthetic_plan_inputs(&state.cfg, &body, "rpreview") {
        Ok(x) => x,
        Err(e) => {
            send_error(stream, 400, &e);
            return;
        }
    };
    let inv = ModelInventory::scan(&state.cfg);
    let rdna4_fast_mode = body.get_bool("rdna4_fast_mode").unwrap_or(false);
    let plan = match resolve_generation_plan(
        &state.cfg,
        &inv,
        &proj,
        &synth_store,
        &take,
        Path::new("prompt.txt"),
        Path::new("output"),
        Path::new("cancel.flag"),
        rdna4_fast_mode,
    ) {
        Ok(p) => p,
        Err(e) => {
            send_error(stream, 400, &e);
            return;
        }
    };
    let mut m = JsonValue::obj();
    m.insert("model".into(), JsonValue::Str(plan.model));
    m.insert("lora".into(), JsonValue::Str(plan.lora));
    m.insert("fl2va_mode".into(), JsonValue::Bool(plan.fl2va_mode));
    m.insert("aligned_frames".into(), JsonValue::Number(take.aligned_frames as f64));
    m.insert(
        "aligned_sec".into(),
        JsonValue::Number(((take.aligned_frames as f64 / take.fps.max(1) as f64) * 100.0).round() / 100.0),
    );
    m.insert("summary".into(), JsonValue::Str(plan.summary));
    m.insert("manual_params".into(), plan.manual_params);
    m.insert(
        "warning".into(),
        plan.warning.map(JsonValue::Str).unwrap_or(JsonValue::Null),
    );
    m.insert(
        "args".into(),
        JsonValue::Array(plan.args.into_iter().map(JsonValue::Str).collect()),
    );
    send_json(stream, 200, &JsonValue::from_obj(m));
}

fn handle_remote_assets_check(stream: &mut TcpStream, req: &HttpRequest, state: &AppState) {
    if let Err((code, msg)) = remote::check_remote_auth(req, &state.cfg) {
        send_error(stream, code, &msg);
        return;
    }
    let body = match parse_body_json(req) {
        Ok(b) => b,
        Err(e) => {
            send_error(stream, 400, &e);
            return;
        }
    };
    let mut missing = Vec::new();
    if let Some(arr) = body.get("assets").and_then(JsonValue::as_array) {
        for item in arr {
            let Some(id) = item.get_str("id") else { continue };
            let ext = item.get_str("ext").unwrap_or("bin");
            if let Ok(path) = remote::remote_cached_asset_path(&state.cfg, id, ext) {
                if !path.is_file() {
                    missing.push(JsonValue::Str(id.to_string()));
                }
            }
        }
    }
    let mut m = JsonValue::obj();
    m.insert("missing".into(), JsonValue::Array(missing));
    send_json(stream, 200, &JsonValue::from_obj(m));
}

fn handle_remote_asset_upload(stream: &mut TcpStream, sha: &str, req: &HttpRequest, state: &AppState) {
    if let Err((code, msg)) = remote::check_remote_auth(req, &state.cfg) {
        send_error(stream, code, &msg);
        return;
    }
    let ext = req.query.get("ext").map(String::as_str).unwrap_or("bin");
    let dst = match remote::remote_cached_asset_path(&state.cfg, sha, ext) {
        Ok(p) => p,
        Err(e) => {
            send_error(stream, 400, &e);
            return;
        }
    };
    if let Some(parent) = dst.parent() {
        let _ = fs::create_dir_all(parent);
    }
    if let Some(ref tmp_file) = req.body_file {
        if dst.exists() {
            let _ = fs::remove_file(&dst);
        }
        if fs::rename(tmp_file, &dst).is_err() {
            if let Err(e) = fs::copy(tmp_file, &dst) {
                send_error(stream, 500, &format!("store remote asset failed: {}", e));
                return;
            }
        }
    } else if let Err(e) = fs::write(&dst, &req.body) {
        send_error(stream, 500, &format!("write remote asset failed: {}", e));
        return;
    }
    let size = fs::metadata(&dst).map(|m| m.len()).unwrap_or(0);
    let mut m = JsonValue::obj();
    m.insert("ok".into(), JsonValue::Bool(true));
    m.insert("size".into(), JsonValue::Number(size as f64));
    send_json(stream, 200, &JsonValue::from_obj(m));
}

fn handle_remote_submit_job(stream: &mut TcpStream, req: &HttpRequest, state: &AppState) {
    if let Err((code, msg)) = remote::check_remote_auth(req, &state.cfg) {
        send_error(stream, code, &msg);
        return;
    }
    let body = match parse_body_json(req) {
        Ok(b) => b,
        Err(e) => {
            send_error(stream, 400, &e);
            return;
        }
    };
    let take_id = make_unique_id("rtake");
    let (proj, synth_store, take, combined_prompt) =
        match remote::build_remote_synthetic_plan_inputs(&state.cfg, &body, &take_id) {
            Ok(x) => x,
            Err(e) => {
                send_error(stream, 400, &e);
                return;
            }
        };

    // Ensure all referenced remote assets exist in cache
    for (aid, am) in &proj.assets {
        if let Ok((p, _)) = synth_store.asset_file_path(&proj, aid) {
            if !p.is_file() {
                send_error(stream, 400, &format!("Missing cached remote asset: {}.{}", am.id, am.ext));
                return;
            }
        }
    }

    let job_dir = remote::remote_jobs_dir(&state.cfg).join(&take_id);
    if let Err(e) = fs::create_dir_all(&job_dir) {
        send_error(stream, 500, &format!("mkdir remote job dir: {}", e));
        return;
    }
    let prompt_file = job_dir.join("prompt.txt");
    if let Err(e) = fs::write(&prompt_file, combined_prompt.as_bytes()) {
        send_error(stream, 500, &format!("write remote prompt: {}", e));
        return;
    }
    let out_prefix = job_dir.join(&take_id);
    let cancel_file = job_dir.join("cancel.flag");

    let inv = ModelInventory::scan(&state.cfg);
    let rdna4_fast_mode = body.get_bool("rdna4_fast_mode").unwrap_or(false);
    let plan = match resolve_generation_plan(
        &state.cfg,
        &inv,
        &proj,
        &synth_store,
        &take,
        &prompt_file,
        &out_prefix,
        &cancel_file,
        rdna4_fast_mode,
    ) {
        Ok(p) => p,
        Err(e) => {
            let _ = fs::remove_dir_all(&job_dir);
            send_error(stream, 400, &e);
            return;
        }
    };

    let keep_model = body.get_bool("keep_model").unwrap_or(false);
    let meta = JobMeta {
        project_name: "Remote".to_string(),
        cut_id: "remote".to_string(),
        cut_number: 0,
        cut_name: "Remote Request".to_string(),
        prompt_preview: combined_prompt.chars().take(80).collect(),
        summary: plan.summary.clone(),
        specs: format!(
            "{}×{} · {}f@{}fps · PCI {}",
            take.width, take.height, take.aligned_frames, take.fps, take.gpu_pci_bus
        ),
        gpu_pci_bus: take.gpu_pci_bus.clone(),
        model_label: plan.model.clone(),
        initial_active_take_id: None,
    };

    match state.jobs.enqueue_generation(
        Arc::clone(&state.cfg),
        Arc::clone(&state.store),
        "__remote__".to_string(),
        take_id,
        meta,
        plan.args,
        out_prefix,
        cancel_file,
        keep_model,
        None,
        None,
    ) {
        Ok((job_id, queued, queue_position)) => {
            let mut m = JsonValue::obj();
            m.insert("ok".into(), JsonValue::Bool(true));
            m.insert("job_id".into(), JsonValue::Str(job_id));
            m.insert("queued".into(), JsonValue::Bool(queued));
            m.insert("queue_position".into(), JsonValue::Number(queue_position as f64));
            m.insert("summary".into(), JsonValue::Str(plan.summary));
            m.insert("model".into(), JsonValue::Str(plan.model));
            m.insert("lora".into(), JsonValue::Str(plan.lora));
            send_json(stream, 200, &JsonValue::from_obj(m));
        }
        Err(e) => {
            let _ = fs::remove_dir_all(&job_dir);
            send_error(stream, 500, &e);
        }
    }
}

fn handle_remote_get_job(stream: &mut TcpStream, rjid: &str, req: &HttpRequest, state: &AppState) {
    if let Err((code, msg)) = remote::check_remote_auth(req, &state.cfg) {
        send_error(stream, code, &msg);
        return;
    }
    let Some(take_id) = state.jobs.get_job_take_id(rjid) else {
        send_error(stream, 404, "remote job not found");
        return;
    };
    let log_offset = req
        .query
        .get("log_offset")
        .and_then(|s| s.parse::<usize>().ok())
        .unwrap_or(0);
    let job_dir = remote::remote_jobs_dir(&state.cfg).join(&take_id);
    if let Some(val) = state.jobs.get_remote_job_status_json(rjid, log_offset, &job_dir) {
        send_json(stream, 200, &val);
    } else {
        send_error(stream, 404, "remote job not found");
    }
}

fn handle_remote_cancel_job(stream: &mut TcpStream, rjid: &str, req: &HttpRequest, state: &AppState) {
    if let Err((code, msg)) = remote::check_remote_auth(req, &state.cfg) {
        send_error(stream, code, &msg);
        return;
    }
    match state.jobs.cancel_job(rjid, &state.store) {
        Ok(immediate) => {
            let mut m = JsonValue::obj();
            m.insert("ok".into(), JsonValue::Bool(true));
            m.insert("immediate".into(), JsonValue::Bool(immediate));
            send_json(stream, 200, &JsonValue::from_obj(m));
        }
        Err(e) => send_error(stream, 404, &e),
    }
}

fn handle_remote_get_output(
    stream: &mut TcpStream,
    rjid: &str,
    kind: &str,
    req: &HttpRequest,
    state: &AppState,
) {
    if let Err((code, msg)) = remote::check_remote_auth(req, &state.cfg) {
        send_error(stream, code, &msg);
        return;
    }
    let Some(take_id) = state.jobs.get_job_take_id(rjid) else {
        send_error(stream, 404, "remote job not found");
        return;
    };
    let fname = match kind {
        "preview" => format!("{}_preview_8bit420.mp4", take_id),
        "master" => format!("{}_master_10bit444.mp4", take_id),
        "wav" => format!("{}.wav", take_id),
        _ => {
            send_error(stream, 400, "invalid output kind");
            return;
        }
    };
    let path = remote::remote_jobs_dir(&state.cfg).join(&take_id).join(&fname);
    if !path.is_file() {
        send_error(stream, 404, "output file not found");
        return;
    }
    send_file(stream, &path, req.headers.get("range").map(String::as_str), None);
}

fn handle_remote_delete_job(stream: &mut TcpStream, rjid: &str, req: &HttpRequest, state: &AppState) {
    if let Err((code, msg)) = remote::check_remote_auth(req, &state.cfg) {
        send_error(stream, code, &msg);
        return;
    }
    if let Some(take_id) = state.jobs.get_job_take_id(rjid) {
        let job_dir = remote::remote_jobs_dir(&state.cfg).join(&take_id);
        let _ = fs::remove_dir_all(&job_dir);
    }
    let mut m = JsonValue::obj();
    m.insert("ok".into(), JsonValue::Bool(true));
    send_json(stream, 200, &JsonValue::from_obj(m));
}

fn handle_remote_unload_worker(stream: &mut TcpStream, req: &HttpRequest, state: &AppState) {
    if let Err((code, msg)) = remote::check_remote_auth(req, &state.cfg) {
        send_error(stream, code, &msg);
        return;
    }
    let body = parse_body_json(req).ok();
    let target_gpu = body
        .as_ref()
        .and_then(|b| b.get_str("gpu_pci_bus"))
        .filter(|s| !s.trim().is_empty());
    match state.jobs.unload_worker(&state.cfg, target_gpu) {
        Ok((unloaded, unloaded_gpus)) => {
            let mut m = JsonValue::obj();
            m.insert("ok".into(), JsonValue::Bool(true));
            m.insert("unloaded".into(), JsonValue::Bool(unloaded));
            m.insert(
                "unloaded_gpus".into(),
                JsonValue::Array(unloaded_gpus.into_iter().map(JsonValue::Str).collect()),
            );
            send_json(stream, 200, &JsonValue::from_obj(m));
        }
        Err(e) => send_error(stream, 409, &e),
    }
}
