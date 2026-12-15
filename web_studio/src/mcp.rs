use crate::engine::{
    ModelInventory, align_h3_frames, detect_gpus, normalize_gpu_key, resolve_generation_plan,
    system_prompt_presets_json,
};
use crate::enhancer::{self, EnhanceContext, EnhancerConfig};
use crate::http::{
    HttpRequest, SseStream, send_empty_with_headers, send_json_with_headers,
};
use crate::json::{self, JsonValue};
use crate::media;
use crate::store::{
    CutLinkSource, CutRecord, KeyframeEntry, ProjectData, ProjectStore, SfxFileEntry, TakeAssets,
    TakeRecord, append_revision_line, dialogue_json_value, encode_dialogue_param, format_unix_iso,
    make_unique_id, mime_from_ext, now_unix_secs, sanitize_id,
};
use crate::zip_io;
use crate::{
    AppState, build_prepared_backup_entries, build_take_from_body, load_vision_images_for_enhance,
    plan_project_backup_files, submit_generation_job,
};
use std::collections::{BTreeMap, HashMap, HashSet};
use std::fs;
use std::net::TcpStream;
use std::path::{Path, PathBuf};
use std::sync::Mutex;
use std::thread;
use std::time::{Duration, Instant};

const MCP_PROTOCOL_VERSION: &str = "2025-03-26";
const MAX_INLINE_BASE64_BYTES: u64 = 10 * 1024 * 1024; // 10 MiB safety cap

const MCP_INSTRUCTIONS: &str = "\
h3rust Studio MCP Server — Video & audio generation workflow.\n\
Standard workflow:\n\
1. Runtime: call list_gpus and configure_runtime to choose gpu_pci_bus, keep_model, and optional rdna4_fast_mode (AMD RDNA4 GPUs). \
To add or manage remote Studio virtual queues, call list_virtual_queues, register_virtual_queue, or remove_virtual_queue. \
To verify prompt enhancement availability, call get_enhancer_status.\n\
2. Project & Cut: call list_projects / create_project / select_project / project_details (including script, script_history, previz_history, render size/FPS) / project_review_summary (unified review notes & revision histories), then list_cuts / create_cut / select_cut / update_cut / cut_details (including review_notes) / delete_cut.\n\
3. Settings & Materials: call list_presets if needed, then configure_cut (resolution, duration, prompts, auto_enhance, auto/manual parameters) \
and set_cut_materials (first_key including extract_prev_cut_last, last_key including extract_next_cut_first, keys for arbitrary 0-based frame_idx keyframes matching ComfyUI MiniMaxH3AddGuide, ref_images, ref_videos, audio).\n\
4. Generation & Queue: call generate_video with mode='queue' (enqueues to the target GPU's FIFO queue) or mode='sync' (waits for completion with progress updates). \
Each GPU runs its own independent queue concurrently. Use get_queue to inspect running, queued, and completed jobs, and cancel_generation to cancel jobs.\n\
5. Model Memory Control: when keep_model=false, GPU memory is released after each generation. \
When keep_model=true, the model stays loaded until you explicitly set keep_model=false or unload_now=true in configure_runtime. \
A GPU cannot be unloaded while it has running or queued jobs; cancel that GPU's queue first.\n\
6. History & Downloads: call list_takes to inspect parameters and outputs, select_take to adopt a take for sequence rendering (pass restore_settings=true only when you explicitly want to overwrite the cut's saved settings with the take's historical parameters; GPU selection is preserved), \
delete_takes to remove non-protected takes, and download_media to save videos, keyframes, reference images/videos, audio, or sequence renders to a local path or get HTTP download URLs.\n\
7. Sequence Editing & Rendering: configure project output size/FPS via project_details (also sets cut defaults), \
edit per-cut start/end trims, pad/crop fit_mode, and external opening/interlude/ending videos via sequence_edit, \
then call render_sequence with start_cut and end_cut to concatenate adopted cuts and enabled inserts into one video, \
and list_renders / download_media / delete_render to manage results.";

#[derive(Debug, Clone)]
pub struct McpSession {
    pub selected_gpu_pci_bus: Option<String>,
    pub keep_model_by_gpu: HashMap<String, bool>,
    pub default_keep_model: bool,
    pub rdna4_fast_mode_by_gpu: HashMap<String, bool>,
    pub default_rdna4_fast_mode: bool,
    pub selected_project_id: Option<String>,
    pub selected_cut_id: Option<String>,
}

impl McpSession {
    fn new() -> Self {
        Self {
            selected_gpu_pci_bus: None,
            keep_model_by_gpu: HashMap::new(),
            default_keep_model: false,
            rdna4_fast_mode_by_gpu: HashMap::new(),
            default_rdna4_fast_mode: false,
            selected_project_id: None,
            selected_cut_id: None,
        }
    }

    fn keep_model_for(&self, gpu_key: &str) -> bool {
        self.keep_model_by_gpu
            .get(gpu_key)
            .copied()
            .unwrap_or(self.default_keep_model)
    }

    fn rdna4_fast_mode_for(&self, gpu_key: &str) -> bool {
        self.rdna4_fast_mode_by_gpu
            .get(gpu_key)
            .copied()
            .unwrap_or(self.default_rdna4_fast_mode)
    }
}

pub struct McpState {
    sessions: Mutex<HashMap<String, McpSession>>,
    default_session: Mutex<McpSession>,
}

impl McpState {
    pub fn new() -> Self {
        Self {
            sessions: Mutex::new(HashMap::new()),
            default_session: Mutex::new(McpSession::new()),
        }
    }

    fn create_session(&self) -> String {
        let sid = make_unique_id("mcp");
        let mut map = self.sessions.lock().unwrap();
        map.insert(sid.clone(), McpSession::new());
        sid
    }

    fn has_session(&self, sid: &str) -> bool {
        if sid == "default" {
            return true;
        }
        self.sessions.lock().unwrap().contains_key(sid)
    }

    fn remove_session(&self, sid: &str) -> bool {
        self.sessions.lock().unwrap().remove(sid).is_some()
    }

    fn get_session_clone(&self, sid: Option<&str>) -> McpSession {
        if let Some(id) = sid {
            if let Some(s) = self.sessions.lock().unwrap().get(id) {
                return s.clone();
            }
        }
        self.default_session.lock().unwrap().clone()
    }

    fn update_session<F: FnOnce(&mut McpSession)>(&self, sid: Option<&str>, f: F) -> McpSession {
        if let Some(id) = sid {
            let mut map = self.sessions.lock().unwrap();
            if let Some(s) = map.get_mut(id) {
                f(s);
                return s.clone();
            }
        }
        let mut def = self.default_session.lock().unwrap();
        f(&mut def);
        def.clone()
    }
}

fn cors_headers<'a>(session_id: Option<&'a str>) -> Vec<(&'a str, &'a str)> {
    let mut h = vec![
        ("Access-Control-Allow-Origin", "*"),
        ("Access-Control-Allow-Methods", "GET, POST, DELETE, OPTIONS"),
        (
            "Access-Control-Allow-Headers",
            "Content-Type, Accept, Mcp-Session-Id, MCP-Protocol-Version",
        ),
        ("Access-Control-Expose-Headers", "Mcp-Session-Id"),
    ];
    if let Some(sid) = session_id {
        h.push(("Mcp-Session-Id", sid));
    }
    h
}

fn jsonrpc_ok(id: JsonValue, result: JsonValue) -> JsonValue {
    let mut m = JsonValue::obj();
    m.insert("jsonrpc".into(), JsonValue::Str("2.0".to_string()));
    m.insert("id".into(), id);
    m.insert("result".into(), result);
    JsonValue::from_obj(m)
}

fn jsonrpc_err(id: JsonValue, code: i64, message: &str) -> JsonValue {
    let mut em = JsonValue::obj();
    em.insert("code".into(), JsonValue::Number(code as f64));
    em.insert("message".into(), JsonValue::Str(message.to_string()));
    let mut m = JsonValue::obj();
    m.insert("jsonrpc".into(), JsonValue::Str("2.0".to_string()));
    m.insert("id".into(), id);
    m.insert("error".into(), JsonValue::from_obj(em));
    JsonValue::from_obj(m)
}

fn tool_result(payload: JsonValue, is_error: bool) -> JsonValue {
    let text = payload.to_json_string();
    let mut item = JsonValue::obj();
    item.insert("type".into(), JsonValue::Str("text".to_string()));
    item.insert("text".into(), JsonValue::Str(text));

    let mut m = JsonValue::obj();
    m.insert("content".into(), JsonValue::Array(vec![JsonValue::from_obj(item)]));
    m.insert("isError".into(), JsonValue::Bool(is_error));
    JsonValue::from_obj(m)
}

const PROJECT_DETAILS_FIELDS: &[&str] = &[
    "id",
    "name",
    "work_title",
    "comment",
    "script",
    "script_history",
    "previz_history",
    "has_script",
    "script_history_count",
    "previz_history_count",
    "render_width",
    "render_height",
    "render_fps",
    "default_width",
    "default_height",
    "default_fps",
    "revision",
    "created_at",
    "updated_at",
];

const CUT_DETAILS_FIELDS: &[&str] = &[
    "id",
    "number",
    "name",
    "scene_number",
    "scene_name",
    "script",
    "dialogue",
    "sound_effects",
    "sfx_files",
    "revision_history",
    "review_notes",
    "comment",
    "adopted",
    "revision",
    "created_at",
    "updated_at",
];

const LIST_CUTS_FIELDS: &[&str] = &[
    "id",
    "number",
    "name",
    "scene_number",
    "scene_name",
    "script",
    "dialogue",
    "sound_effects",
    "sfx_files",
    "revision_history",
    "review_notes",
    "comment",
    "adopted",
    "active_take_id",
    "completed_take_count",
    "has_review_notes",
    "selected",
    "settings",
    "link_source",
    "revision",
    "created_at",
    "updated_at",
];

const LIST_TAKES_FIELDS: &[&str] = &[
    "id",
    "job_id",
    "cut_id",
    "cut_number",
    "cut_name",
    "status",
    "is_adopted",
    "created_at",
    "elapsed_sec",
    "error",
    "gpu_pci_bus",
    "gpu_name",
    "width",
    "height",
    "frames",
    "aligned_frames",
    "fps",
    "duration_mode",
    "duration_sec",
    "seed",
    "cfg",
    "system_prompt_id",
    "system_prompt",
    "prompt",
    "enhanced_prompt",
    "negative_prompt",
    "enhanced_negative_prompt",
    "auto_enhance",
    "enhance_style",
    "param_mode",
    "priority",
    "manual_params",
    "audio_mode",
    "resolved_model",
    "resolved_lora",
    "resolved_args",
    "assets",
    "link_source",
    "last_key_link_source",
    "video_preview",
    "video_master",
    "audio_wav",
    "thumb",
    "download_urls",
    "materials_detail",
];

fn validate_requested_fields(
    fields: &[String],
    allowed: &[&str],
    hint: Option<&str>,
) -> Result<(), JsonValue> {
    let unknown: Vec<JsonValue> = fields
        .iter()
        .filter(|f| !allowed.contains(&f.as_str()))
        .map(|f| JsonValue::Str(f.clone()))
        .collect();
    if unknown.is_empty() {
        return Ok(());
    }
    let mut m = JsonValue::obj();
    m.insert("error".into(), JsonValue::Str("unknown_fields".to_string()));
    m.insert("unknown_fields".into(), JsonValue::Array(unknown));
    m.insert(
        "allowed_fields".into(),
        JsonValue::Array(allowed.iter().map(|s| JsonValue::Str((*s).to_string())).collect()),
    );
    if let Some(h) = hint {
        m.insert("hint".into(), JsonValue::Str(h.to_string()));
    }
    Err(tool_result(JsonValue::from_obj(m), true))
}

fn check_optimistic_concurrency(
    args: &JsonValue,
    target: &str,
    id: &str,
    current_revision: u64,
    current_updated_at: u64,
) -> Result<(), JsonValue> {
    if let Some(rev_v) = args.get("expected_revision").filter(|v| !v.is_null()) {
        let Some(expected_rev) = rev_v.as_u64().filter(|&r| r >= 1) else {
            return Err(tool_err("expected_revision must be a positive integer"));
        };
        if expected_rev != current_revision {
            let mut m = JsonValue::obj();
            m.insert("error".into(), JsonValue::Str("conflict".to_string()));
            m.insert("target".into(), JsonValue::Str(target.to_string()));
            m.insert("id".into(), JsonValue::Str(id.to_string()));
            m.insert("expected_revision".into(), JsonValue::Number(expected_rev as f64));
            m.insert("current_revision".into(), JsonValue::Number(current_revision as f64));
            m.insert(
                "current_updated_at".into(),
                JsonValue::Str(format_unix_iso(current_updated_at)),
            );
            return Err(tool_result(JsonValue::from_obj(m), true));
        }
    }
    if let Some(v) = args.get("expected_updated_at").filter(|v| !v.is_null()) {
        let Some(expected) = crate::store::parse_timestamp_value(v) else {
            let mut m = JsonValue::obj();
            m.insert("error".into(), JsonValue::Str("invalid_timestamp".to_string()));
            m.insert("parameter".into(), JsonValue::Str("expected_updated_at".to_string()));
            m.insert(
                "message".into(),
                JsonValue::Str(
                    "expected_updated_at must be a Unix timestamp (integer) or ISO-8601 UTC string".to_string(),
                ),
            );
            return Err(tool_result(JsonValue::from_obj(m), true));
        };
        if expected != current_updated_at {
            let mut m = JsonValue::obj();
            m.insert("error".into(), JsonValue::Str("conflict".to_string()));
            m.insert("target".into(), JsonValue::Str(target.to_string()));
            m.insert("id".into(), JsonValue::Str(id.to_string()));
            m.insert("current_revision".into(), JsonValue::Number(current_revision as f64));
            m.insert(
                "expected_updated_at".into(),
                JsonValue::Str(format_unix_iso(expected)),
            );
            m.insert(
                "current_updated_at".into(),
                JsonValue::Str(format_unix_iso(current_updated_at)),
            );
            return Err(tool_result(JsonValue::from_obj(m), true));
        }
    }
    Ok(())
}

fn tool_err(msg: impl Into<String>) -> JsonValue {
    let mut m = JsonValue::obj();
    m.insert("error".into(), JsonValue::Str(msg.into()));
    tool_result(JsonValue::from_obj(m), true)
}

fn base_http_url(state: &AppState) -> String {
    let host = if state.cfg.host == "0.0.0.0" {
        "127.0.0.1"
    } else {
        state.cfg.host.as_str()
    };
    format!("http://{}:{}", host, state.cfg.port)
}

pub fn handle_mcp_request(stream: &mut TcpStream, req: &HttpRequest, state: &AppState) {
    let req_sid = req
        .headers
        .get("mcp-session-id")
        .map(|s| s.trim())
        .filter(|s| !s.is_empty());

    match req.method.as_str() {
        "OPTIONS" => {
            let hdrs = cors_headers(req_sid);
            send_empty_with_headers(stream, 204, "No Content", &hdrs);
            return;
        }
        "DELETE" => {
            if let Some(sid) = req_sid {
                state.mcp.remove_session(sid);
            }
            let hdrs = cors_headers(None);
            send_empty_with_headers(stream, 204, "No Content", &hdrs);
            return;
        }
        "GET" => {
            let accepts_sse = req
                .headers
                .get("accept")
                .is_some_and(|a| a.to_ascii_lowercase().contains("text/event-stream"));
            if !accepts_sse {
                let mut info = JsonValue::obj();
                info.insert("name".into(), JsonValue::Str("h3rust-studio".to_string()));
                info.insert("protocol".into(), JsonValue::Str(MCP_PROTOCOL_VERSION.to_string()));
                info.insert("endpoint".into(), JsonValue::Str(format!("{}/mcp", base_http_url(state))));
                let hdrs = cors_headers(req_sid);
                send_json_with_headers(stream, 200, &JsonValue::from_obj(info), &hdrs);
                return;
            }
            let hdrs = cors_headers(req_sid);
            let Ok(mut sse) = SseStream::begin(stream, &hdrs) else {
                return;
            };
            if sse.send_comment("connected").is_err() {
                return;
            }
            let mut last_ping = Instant::now();
            loop {
                thread::sleep(Duration::from_millis(500));
                if let Some(sid) = req_sid {
                    if !state.mcp.has_session(sid) {
                        break;
                    }
                }
                if last_ping.elapsed() >= Duration::from_secs(15) {
                    if sse.send_comment("ping").is_err() {
                        break;
                    }
                    last_ping = Instant::now();
                }
            }
            sse.finish();
            return;
        }
        "POST" => {}
        _ => {
            let hdrs = cors_headers(req_sid);
            send_empty_with_headers(stream, 405, "Method Not Allowed", &hdrs);
            return;
        }
    }

    let body_str = match std::str::from_utf8(&req.body) {
        Ok(s) => s,
        Err(_) => {
            let hdrs = cors_headers(req_sid);
            send_json_with_headers(
                stream,
                400,
                &jsonrpc_err(JsonValue::Null, -32700, "Invalid UTF-8 request body"),
                &hdrs,
            );
            return;
        }
    };
    let rpc = match json::parse_json(body_str) {
        Ok(v) => v,
        Err(e) => {
            let hdrs = cors_headers(req_sid);
            send_json_with_headers(
                stream,
                400,
                &jsonrpc_err(JsonValue::Null, -32700, &format!("Parse error: {}", e)),
                &hdrs,
            );
            return;
        }
    };

    let method = match rpc.get_str("method") {
        Some(m) => m.to_string(),
        None => {
            let hdrs = cors_headers(req_sid);
            send_json_with_headers(
                stream,
                400,
                &jsonrpc_err(JsonValue::Null, -32600, "Missing JSON-RPC method"),
                &hdrs,
            );
            return;
        }
    };

    let id_opt = rpc.get("id").cloned();
    // Notification (no id) -> 202 Accepted
    let Some(id) = id_opt else {
        let hdrs = cors_headers(req_sid);
        send_empty_with_headers(stream, 202, "Accepted", &hdrs);
        return;
    };

    let params = rpc
        .get("params")
        .cloned()
        .unwrap_or_else(|| JsonValue::Object(BTreeMap::new()));
    let accepts_sse = req
        .headers
        .get("accept")
        .is_some_and(|a| a.to_ascii_lowercase().contains("text/event-stream"));

    // Determine/allocate session ID
    let mut active_sid: Option<String> = req_sid.map(String::from);
    if method == "initialize" {
        let sid = state.mcp.create_session();
        active_sid = Some(sid);
    }

    let sid_ref = active_sid.as_deref();
    let hdrs = cors_headers(sid_ref);

    // Special streaming path: tools/call with sync generation over SSE
    if method == "tools/call" && accepts_sse {
        let tool_name = params.get_str("name").unwrap_or("");
        let args = params
            .get("arguments")
            .cloned()
            .unwrap_or_else(|| JsonValue::Object(BTreeMap::new()));
        let progress_token = params
            .get("_meta")
            .and_then(|m| m.get("progressToken"))
            .cloned();

        let Ok(mut sse) = SseStream::begin(stream, &hdrs) else {
            return;
        };
        let resp = if tool_name == "generate_video" && args.get_str("mode").unwrap_or("queue") == "sync" {
            let res = tool_generate_video_inner(
                state,
                sid_ref,
                &args,
                Some((&mut sse, progress_token.as_ref())),
            );
            jsonrpc_ok(id, res)
        } else {
            let res = dispatch_tool(state, sid_ref, tool_name, &args);
            jsonrpc_ok(id, res)
        };
        let _ = sse.send_event(Some("message"), &resp.to_json_string());
        sse.finish();
        return;
    }

    let response = match method.as_str() {
        "initialize" => {
            let client_ver = params
                .get_str("protocolVersion")
                .unwrap_or(MCP_PROTOCOL_VERSION);
            let negotiated = match client_ver {
                "2025-06-18" | "2025-03-26" | "2024-11-05" => client_ver,
                _ => MCP_PROTOCOL_VERSION,
            };
            let mut tools_cap = JsonValue::obj();
            tools_cap.insert("listChanged".into(), JsonValue::Bool(false));
            let mut caps = JsonValue::obj();
            caps.insert("tools".into(), JsonValue::from_obj(tools_cap));

            let mut srv = JsonValue::obj();
            srv.insert("name".into(), JsonValue::Str("h3rust-studio".to_string()));
            srv.insert("version".into(), JsonValue::Str("1.0.0".to_string()));

            let mut res = JsonValue::obj();
            res.insert("protocolVersion".into(), JsonValue::Str(negotiated.to_string()));
            res.insert("capabilities".into(), JsonValue::from_obj(caps));
            res.insert("serverInfo".into(), JsonValue::from_obj(srv));
            res.insert("instructions".into(), JsonValue::Str(MCP_INSTRUCTIONS.to_string()));
            jsonrpc_ok(id, JsonValue::from_obj(res))
        }
        "ping" => jsonrpc_ok(id, JsonValue::Object(BTreeMap::new())),
        "tools/list" => {
            let mut res = JsonValue::obj();
            res.insert("tools".into(), tools_manifest());
            jsonrpc_ok(id, JsonValue::from_obj(res))
        }
        "tools/call" => {
            let tool_name = params.get_str("name").unwrap_or("");
            let args = params
                .get("arguments")
                .cloned()
                .unwrap_or_else(|| JsonValue::Object(BTreeMap::new()));
            let res = dispatch_tool(state, sid_ref, tool_name, &args);
            jsonrpc_ok(id, res)
        }
        _ => jsonrpc_err(id, -32601, &format!("Method not found: {}", method)),
    };

    if accepts_sse {
        if let Ok(mut sse) = SseStream::begin(stream, &hdrs) {
            let _ = sse.send_event(Some("message"), &response.to_json_string());
            sse.finish();
        }
    } else {
        send_json_with_headers(stream, 200, &response, &hdrs);
    }
}

fn dispatch_tool(state: &AppState, sid: Option<&str>, name: &str, args: &JsonValue) -> JsonValue {
    match name {
        "list_gpus" => tool_list_gpus(state, sid),
        "configure_runtime" => tool_configure_runtime(state, sid, args),
        "list_virtual_queues" => tool_list_virtual_queues(state, args),
        "register_virtual_queue" => tool_register_virtual_queue(state, args),
        "remove_virtual_queue" => tool_remove_virtual_queue(state, args),
        "get_enhancer_status" => tool_get_enhancer_status(state, args),
        "enhance_prompt" => tool_enhance_prompt(state, sid, args),
        "list_projects" => tool_list_projects(state, sid),
        "create_project" => tool_create_project(state, sid, args),
        "select_project" => tool_select_project(state, sid, args),
        "project_details" => tool_project_details(state, sid, args),
        "project_review_summary" => tool_project_review_summary(state, sid, args),
        "backup_project" => tool_backup_project(state, sid, args),
        "delete_project" => tool_delete_project(state, sid, args),
        "list_cuts" => tool_list_cuts(state, sid, args),
        "create_cut" => tool_create_cut(state, sid, args),
        "select_cut" => tool_select_cut(state, sid, args),
        "update_cut" => tool_update_cut(state, sid, args),
        "cut_details" => tool_cut_details(state, sid, args),
        "delete_cut" => tool_delete_cut(state, sid, args),
        "list_presets" => tool_list_presets(state),
        "configure_cut" => tool_configure_cut(state, sid, args),
        "set_cut_materials" => tool_set_cut_materials(state, sid, args),
        "asset_prompt" => tool_asset_prompt(state, sid, args),
        "generate_video" => tool_generate_video_inner(state, sid, args, None),
        "get_queue" => tool_get_queue(state, args),
        "cancel_generation" => tool_cancel_generation(state, args),
        "list_takes" => tool_list_takes(state, sid, args),
        "select_take" => tool_select_take(state, sid, args),
        "upload_take_video" => tool_upload_take_video(state, sid, args),
        "delete_takes" => tool_delete_takes(state, sid, args),
        "download_media" => tool_download_media(state, sid, args),
        "sequence_edit" => tool_sequence_edit(state, sid, args),
        "render_sequence" => tool_render_sequence(state, sid, args),
        "list_renders" => tool_list_renders(state, sid, args),
        "delete_render" => tool_delete_render(state, sid, args),
        _ => tool_err(format!("Unknown tool: {}", name)),
    }
}

// ---------------------------------------------------------------------------
// Resolution helpers (active project, cut, GPU, settings)
// ---------------------------------------------------------------------------

/// A12: Mutating/destructive/generation MCP tools require explicit `project_id` so omitting it
/// can never silently act on another project via shared default session or recency fallback.
fn require_project_id(args: &JsonValue) -> Result<String, String> {
    args.get_str("project_id")
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(String::from)
        .ok_or_else(|| {
            "project_id is required for mutating/generation operations (pass explicit project_id from list_projects)".to_string()
        })
}

fn resolve_project_id(state: &AppState, sid: Option<&str>, args: &JsonValue) -> Result<String, String> {
    if let Some(pid) = args.get_str("project_id").filter(|s| !s.trim().is_empty()) {
        return Ok(pid.trim().to_string());
    }
    let sess = state.mcp.get_session_clone(sid);
    if let Some(pid) = sess.selected_project_id {
        return Ok(pid);
    }
    let st = state.store.lock().unwrap();
    let list = st.list_projects()?;
    if let Some(first) = list.first() {
        let pid = first.id.clone();
        drop(st);
        state.mcp.update_session(sid, |s| {
            s.selected_project_id = Some(pid.clone());
        });
        return Ok(pid);
    }
    Err("No project exists. Create one with create_project first.".to_string())
}

fn opt_strict_i32(args: &JsonValue, key: &str) -> Result<Option<i32>, String> {
    let Some(v) = args.get(key) else {
        return Ok(None);
    };
    if v.is_null() {
        return Ok(None);
    }
    match v.as_i64() {
        Some(n) if n >= i32::MIN as i64 && n <= i32::MAX as i64 => Ok(Some(n as i32)),
        _ => Err(format!("{} must be an integer", key)),
    }
}

fn opt_strict_u64(args: &JsonValue, key: &str) -> Result<Option<u64>, String> {
    let Some(v) = args.get(key) else {
        return Ok(None);
    };
    if v.is_null() {
        return Ok(None);
    }
    match v.as_u64() {
        Some(n) => Ok(Some(n)),
        None => Err(format!("{} must be a non-negative integer", key)),
    }
}

fn opt_strict_i32_list(args: &JsonValue, key: &str) -> Result<Option<Vec<i32>>, String> {
    let Some(v) = args.get(key) else {
        return Ok(None);
    };
    if v.is_null() {
        return Ok(None);
    }
    let Some(arr) = v.as_array() else {
        return Err(format!("{} must be an array of integers", key));
    };
    let mut out = Vec::with_capacity(arr.len());
    for (idx, item) in arr.iter().enumerate() {
        match item.as_i64() {
            Some(n) if n >= i32::MIN as i64 && n <= i32::MAX as i64 => out.push(n as i32),
            _ => return Err(format!("{}[{}] must be an integer", key, idx)),
        }
    }
    Ok(Some(out))
}

fn resolve_cut_index(proj: &ProjectData, sess: &McpSession, args: &JsonValue) -> Result<usize, String> {
    let cid_opt = match args.get("cut_id") {
        None | Some(JsonValue::Null) => None,
        Some(v) => match v.as_str().map(str::trim).filter(|s| !s.is_empty()) {
            Some(s) => Some(s),
            None => return Err("cut_id must be a non-empty string".to_string()),
        },
    };
    let cnum_opt = opt_strict_i32(args, "cut_number")?;
    if let (Some(cid), Some(cnum)) = (cid_opt, cnum_opt) {
        let Some(idx) = proj.cuts.iter().position(|c| c.id == cid) else {
            return Err(format!("Cut not found: {}", cid));
        };
        if proj.cuts[idx].number != cnum {
            return Err(format!(
                "Ambiguous cut selector: cut_id '{}' refers to Cut #{}, which conflicts with cut_number={}",
                cid, proj.cuts[idx].number, cnum
            ));
        }
        return Ok(idx);
    }
    if let Some(cid) = cid_opt {
        return proj
            .cuts
            .iter()
            .position(|c| c.id == cid)
            .ok_or_else(|| format!("Cut not found: {}", cid));
    }
    if let Some(n) = cnum_opt {
        return proj
            .cuts
            .iter()
            .position(|c| c.number == n)
            .ok_or_else(|| format!("Cut #{} not found", n));
    }
    if let Some(ref cid) = sess.selected_cut_id {
        if let Some(idx) = proj.cuts.iter().position(|c| &c.id == cid) {
            return Ok(idx);
        }
    }
    if let Some(ref cid) = proj.last_selected_cut_id {
        if let Some(idx) = proj.cuts.iter().position(|c| &c.id == cid) {
            return Ok(idx);
        }
    }
    if !proj.cuts.is_empty() {
        return Ok(0);
    }
    Err("No cut exists in this project. Create one with create_cut first.".to_string())
}

fn default_cut_settings_json(proj: &ProjectData) -> BTreeMap<String, JsonValue> {
    let mut mp = JsonValue::obj();
    mp.insert("model".into(), JsonValue::Str("auto".into()));
    mp.insert("lora".into(), JsonValue::Str("auto".into()));
    mp.insert("lora_strength".into(), JsonValue::Number(1.0));
    mp.insert("lora_mode".into(), JsonValue::Str("comfy".into()));
    mp.insert("preset".into(), JsonValue::Str("express3".into()));
    mp.insert("steps".into(), JsonValue::Number(4.0));
    mp.insert("sampler".into(), JsonValue::Str("euler".into()));
    mp.insert("scheduler".into(), JsonValue::Str("simple".into()));
    mp.insert("attn".into(), JsonValue::Str("dense-fp8-hq".into()));
    mp.insert("previz_scale".into(), JsonValue::Number(0.5));
    mp.insert("offload_layers".into(), JsonValue::Number(-1.0));
    mp.insert("sigmas".into(), JsonValue::Str(String::new()));
    mp.insert("video_vae_int8".into(), JsonValue::Bool(true));
    mp.insert("fl2va_mode".into(), JsonValue::Bool(false));

    let mut m = JsonValue::obj();
    m.insert("width".into(), JsonValue::Number(proj.default_width as f64));
    m.insert("height".into(), JsonValue::Number(proj.default_height as f64));
    m.insert(
        "res_preset".into(),
        JsonValue::Str(format!("{}x{}", proj.default_width, proj.default_height)),
    );
    m.insert("duration_mode".into(), JsonValue::Str("frames".into()));
    m.insert("frames".into(), JsonValue::Number(124.0));
    m.insert(
        "duration_sec".into(),
        JsonValue::Number(((124.0 / proj.default_fps.max(1) as f64) * 100.0).round() / 100.0),
    );
    m.insert("fps".into(), JsonValue::Number(proj.default_fps as f64));
    m.insert("seed".into(), JsonValue::Number(3101.0));
    m.insert("cfg".into(), JsonValue::Number(1.0));
    m.insert("system_prompt_id".into(), JsonValue::Str("none".into()));
    m.insert("system_prompt".into(), JsonValue::Str(String::new()));
    m.insert("prompt".into(), JsonValue::Str(String::new()));
    m.insert("negative_prompt".into(), JsonValue::Str(String::new()));
    m.insert("auto_enhance".into(), JsonValue::Bool(false));
    m.insert("enhance_style".into(), JsonValue::Str("h3_enhance".into()));
    m.insert("enhanced_prompt".into(), JsonValue::Null);
    m.insert("enhanced_negative_prompt".into(), JsonValue::Null);
    m.insert("param_mode".into(), JsonValue::Str("auto".into()));
    m.insert("priority".into(), JsonValue::Str("speed".into()));
    m.insert("audio_mode".into(), JsonValue::Str("auto".into()));
    m.insert("manual_params".into(), JsonValue::from_obj(mp));
    m.insert("assets".into(), TakeAssets::default().to_json());
    m.insert("link_source".into(), JsonValue::Null);
    m.insert("last_key_link_source".into(), JsonValue::Null);
    m
}

fn cut_settings_map(proj: &ProjectData, cut: &CutRecord) -> BTreeMap<String, JsonValue> {
    let mut base = default_cut_settings_json(proj);
    if let Some(JsonValue::Object(ref existing)) = cut.settings {
        for (k, v) in existing {
            base.insert(k.clone(), v.clone());
        }
    }
    base
}

fn settings_from_take_json(take: &TakeRecord) -> JsonValue {
    let mut sm = JsonValue::obj();
    sm.insert("width".into(), JsonValue::Number(take.width as f64));
    sm.insert("height".into(), JsonValue::Number(take.height as f64));
    sm.insert(
        "res_preset".into(),
        JsonValue::Str(format!("{}x{}", take.width, take.height)),
    );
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
    sm.insert(
        "auto_enhance".into(),
        JsonValue::Bool(take.auto_enhance.unwrap_or(take.enhanced_prompt.is_some())),
    );
    sm.insert(
        "enhance_style".into(),
        JsonValue::Str(
            take.enhance_style
                .clone()
                .unwrap_or_else(|| "h3_enhance".to_string()),
        ),
    );
    sm.insert(
        "enhanced_prompt".into(),
        take.enhanced_prompt
            .clone()
            .map(JsonValue::Str)
            .unwrap_or(JsonValue::Null),
    );
    sm.insert(
        "enhanced_negative_prompt".into(),
        take.enhanced_negative_prompt
            .clone()
            .map(JsonValue::Str)
            .unwrap_or(JsonValue::Null),
    );
    sm.insert("param_mode".into(), JsonValue::Str(take.param_mode.clone()));
    sm.insert("priority".into(), JsonValue::Str(take.priority.clone()));
    sm.insert("audio_mode".into(), JsonValue::Str(take.audio_mode.clone()));
    sm.insert("manual_params".into(), take.manual_params.clone());
    sm.insert("assets".into(), take.assets.to_json());
    sm.insert(
        "link_source".into(),
        take.link_source
            .as_ref()
            .map(CutLinkSource::to_json)
            .unwrap_or(JsonValue::Null),
    );
    sm.insert(
        "last_key_link_source".into(),
        take.last_key_link_source
            .as_ref()
            .map(CutLinkSource::to_json)
            .unwrap_or(JsonValue::Null),
    );
    JsonValue::from_obj(sm)
}

fn system_prompt_text_by_id(id: &str) -> Option<String> {
    if let JsonValue::Array(arr) = system_prompt_presets_json() {
        for item in arr {
            if item.get_str("id") == Some(id) {
                return item.get_str("text").map(String::from);
            }
        }
    }
    None
}

fn filter_disabled_assets(assets: &TakeAssets, disabled: Option<&JsonValue>) -> TakeAssets {
    let Some(dm) = disabled.filter(|v| matches!(v, JsonValue::Object(_))) else {
        return assets.clone();
    };
    let mut out = assets.clone();
    if dm.get_bool("first_key").unwrap_or(false) {
        out.first_key = None;
    }
    if dm.get_bool("last_key").unwrap_or(false) {
        out.last_key = None;
    }
    if let Some(arr) = dm.get("keys").and_then(JsonValue::as_array) {
        let dis: std::collections::HashSet<usize> = arr
            .iter()
            .filter_map(JsonValue::as_i64)
            .filter(|&n| n >= 0)
            .map(|n| n as usize)
            .collect();
        if !dis.is_empty() {
            out.keys.retain(|k| !dis.contains(&k.frame_idx));
        }
    }
    if let Some(arr) = dm.get("ref_images").and_then(JsonValue::as_array) {
        let dis: std::collections::HashSet<usize> = arr
            .iter()
            .filter_map(JsonValue::as_i64)
            .filter(|&n| n >= 0)
            .map(|n| n as usize)
            .collect();
        if !dis.is_empty() {
            out.ref_images = out
                .ref_images
                .into_iter()
                .enumerate()
                .filter(|(i, _)| !dis.contains(i))
                .map(|(_, v)| v)
                .collect();
        }
    }
    if let Some(arr) = dm.get("ref_videos").and_then(JsonValue::as_array) {
        let dis: std::collections::HashSet<usize> = arr
            .iter()
            .filter_map(JsonValue::as_i64)
            .filter(|&n| n >= 0)
            .map(|n| n as usize)
            .collect();
        if !dis.is_empty() {
            out.ref_videos = out
                .ref_videos
                .into_iter()
                .enumerate()
                .filter(|(i, _)| !dis.contains(i))
                .map(|(_, v)| v)
                .collect();
        }
    }
    out
}

fn preview_plan_for_settings(
    state: &AppState,
    st: &ProjectStore,
    proj: &ProjectData,
    cut: &CutRecord,
    settings: &JsonValue,
) -> Option<JsonValue> {
    let inv = ModelInventory::scan(&state.cfg);
    let mut take = build_take_from_body(settings, cut);
    if let Some(dm) = settings.get("disabled_materials") {
        take.assets = filter_disabled_assets(&take.assets, Some(dm));
    }
    let plan = resolve_generation_plan(
        &state.cfg,
        &inv,
        proj,
        st,
        &take,
        Path::new("prompt.txt"),
        Path::new("output"),
        Path::new("cancel.flag"),
        settings.get_bool("rdna4_fast_mode").unwrap_or(false),
    )
    .ok()?;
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
    Some(JsonValue::from_obj(m))
}

fn resolve_active_gpu(state: &AppState, sess: &McpSession, explicit: Option<&str>) -> (String, String) {
    let gpus = detect_gpus(&state.cfg);
    let chosen = explicit
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(normalize_gpu_key)
        .filter(|k| k != "auto")
        .or_else(|| {
            sess.selected_gpu_pci_bus
                .clone()
                .map(|k| normalize_gpu_key(&k))
                .filter(|k| k != "auto")
        })
        .or_else(|| state.jobs.resolve_best_local_gpu(&gpus))
        .unwrap_or_default();
    let name = gpus
        .iter()
        .find(|g| normalize_gpu_key(&g.pci_bus) == chosen)
        .map(|g| g.name.clone())
        .unwrap_or_default();
    (chosen, name)
}

fn summarize_take_json(proj: &ProjectData, take: &TakeRecord) -> JsonValue {
    let is_adopted = proj
        .cuts
        .iter()
        .any(|c| c.id == take.cut_id && c.active_take_id.as_deref() == Some(take.id.as_str()));
    let mut m = JsonValue::obj();
    m.insert("id".into(), JsonValue::Str(take.id.clone()));
    if let Some(ref jid) = take.job_id {
        if !jid.is_empty() {
            m.insert("job_id".into(), JsonValue::Str(jid.clone()));
        }
    }
    m.insert("cut_id".into(), JsonValue::Str(take.cut_id.clone()));
    m.insert("cut_number".into(), JsonValue::Number(take.cut_number as f64));
    m.insert("status".into(), JsonValue::Str(take.status.clone()));
    m.insert("is_adopted".into(), JsonValue::Bool(is_adopted));
    m.insert("created_at".into(), JsonValue::Str(format_unix_iso(take.created_at)));
    m.insert("elapsed_sec".into(), JsonValue::Number((take.elapsed_sec * 100.0).round() / 100.0));
    m.insert("width".into(), JsonValue::Number(take.width as f64));
    m.insert("height".into(), JsonValue::Number(take.height as f64));
    m.insert("aligned_frames".into(), JsonValue::Number(take.aligned_frames as f64));
    m.insert("fps".into(), JsonValue::Number(take.fps as f64));
    m.insert("seed".into(), JsonValue::Number(take.seed as f64));
    if let Some(ref err) = take.error {
        if !err.is_empty() {
            m.insert("error".into(), JsonValue::Str(err.clone()));
        }
    }
    JsonValue::from_obj(m)
}

fn enrich_take_json(base_url: &str, proj: &ProjectData, take: &TakeRecord) -> JsonValue {
    let mut obj = match take.to_json() {
        JsonValue::Object(m) => m,
        _ => JsonValue::obj(),
    };
    let is_adopted = proj
        .cuts
        .iter()
        .any(|c| c.id == take.cut_id && c.active_take_id.as_deref() == Some(take.id.as_str()));
    obj.insert("is_adopted".into(), JsonValue::Bool(is_adopted));
    obj.insert("created_at".into(), JsonValue::Str(format_unix_iso(take.created_at)));

    let mut urls = JsonValue::obj();
    if let Some(ref f) = take.video_preview {
        urls.insert(
            "video_preview".into(),
            JsonValue::Str(format!("{}/api/projects/{}/outputs/{}", base_url, proj.id, f)),
        );
    }
    if let Some(ref f) = take.video_master {
        urls.insert(
            "video_master".into(),
            JsonValue::Str(format!("{}/api/projects/{}/outputs/{}", base_url, proj.id, f)),
        );
    }
    if let Some(ref f) = take.audio_wav {
        urls.insert(
            "audio_wav".into(),
            JsonValue::Str(format!("{}/api/projects/{}/outputs/{}", base_url, proj.id, f)),
        );
    }
    if let Some(ref f) = take.thumb {
        urls.insert(
            "thumb".into(),
            JsonValue::Str(format!("{}/api/projects/{}/outputs/{}", base_url, proj.id, f)),
        );
    }
    obj.insert("download_urls".into(), JsonValue::from_obj(urls));

    // Attach concise material metadata (no duplicate sha256/resolved_frame_idx or asset prompt blobs)
    let mut mat_arr = Vec::new();
    let mut push_mat = |role: &str, aid: &str, extra: Option<(usize, f64)>| {
        if let Some(am) = proj.assets.get(aid) {
            let mut am_j = JsonValue::obj();
            am_j.insert("role".into(), JsonValue::Str(role.to_string()));
            am_j.insert("id".into(), JsonValue::Str(am.id.clone()));
            am_j.insert("orig_name".into(), JsonValue::Str(am.orig_name.clone()));
            if let Some((f_idx, strength)) = extra {
                am_j.insert("frame_idx".into(), JsonValue::Number(f_idx as f64));
                am_j.insert("strength".into(), JsonValue::Number(strength));
            }
            mat_arr.push(JsonValue::from_obj(am_j));
        }
    };
    let last_frame_idx = take.aligned_frames.saturating_sub(1);
    if let Some(ref aid) = take.assets.first_key {
        push_mat("first_key", aid, Some((0, 1.0)));
    }
    if let Some(ref aid) = take.assets.last_key {
        push_mat("last_key", aid, Some((last_frame_idx, 1.0)));
    }
    for k in &take.assets.keys {
        push_mat(&format!("key_f{}", k.frame_idx), &k.asset, Some((k.frame_idx, k.strength)));
    }
    for (i, aid) in take.assets.ref_images.iter().enumerate() {
        push_mat(&format!("ref_image_{}", i + 1), aid, None);
    }
    for (i, aid) in take.assets.ref_videos.iter().enumerate() {
        push_mat(&format!("ref_video_{}", i + 1), aid, None);
    }
    if let Some(ref aid) = take.assets.audio {
        push_mat("audio", aid, None);
    }
    obj.insert("materials_detail".into(), JsonValue::Array(mat_arr));

    JsonValue::from_obj(obj)
}

fn compact_cut_summary_json(
    proj: &ProjectData,
    cut: &CutRecord,
    selected_cut_id: Option<&str>,
    fields_opt: Option<&[String]>,
) -> JsonValue {
    let done_count = proj
        .takes
        .iter()
        .filter(|t| t.cut_id == cut.id && t.status == "done")
        .count();
    let is_selected = selected_cut_id == Some(cut.id.as_str());
    let has_review_notes = !cut.review_notes.trim().is_empty();

    if let Some(fields) = fields_opt {
        let mut m = JsonValue::obj();
        m.insert("id".into(), JsonValue::Str(cut.id.clone()));
        for k in fields {
            match k.as_str() {
                "id" => {}
                "active_take_id" => {
                    m.insert(
                        "active_take_id".into(),
                        cut.active_take_id
                            .clone()
                            .map(JsonValue::Str)
                            .unwrap_or(JsonValue::Null),
                    );
                }
                "completed_take_count" => {
                    m.insert("completed_take_count".into(), JsonValue::Number(done_count as f64));
                }
                "has_review_notes" => {
                    m.insert("has_review_notes".into(), JsonValue::Bool(has_review_notes));
                }
                "selected" => {
                    m.insert("selected".into(), JsonValue::Bool(is_selected));
                }
                "settings" => {
                    m.insert("settings".into(), cut.settings.clone().unwrap_or(JsonValue::Null));
                }
                "link_source" => {
                    m.insert(
                        "link_source".into(),
                        cut.link_source
                            .as_ref()
                            .map(CutLinkSource::to_json)
                            .unwrap_or(JsonValue::Null),
                    );
                }
                other => {
                    if let Some(v) = cut_detail_value(cut, other) {
                        m.insert(k.clone(), v);
                    }
                }
            }
        }
        return JsonValue::from_obj(m);
    }

    let mut m = JsonValue::obj();
    m.insert("id".into(), JsonValue::Str(cut.id.clone()));
    m.insert("number".into(), JsonValue::Number(cut.number as f64));
    m.insert("name".into(), JsonValue::Str(cut.name.clone()));
    if !cut.scene_number.is_empty() {
        m.insert("scene_number".into(), JsonValue::Str(cut.scene_number.clone()));
    }
    if !cut.scene_name.is_empty() {
        m.insert("scene_name".into(), JsonValue::Str(cut.scene_name.clone()));
    }
    m.insert("adopted".into(), JsonValue::Bool(cut.adopted));
    if let Some(ref aid) = cut.active_take_id {
        m.insert("active_take_id".into(), JsonValue::Str(aid.clone()));
    }
    m.insert("completed_take_count".into(), JsonValue::Number(done_count as f64));
    if has_review_notes {
        m.insert("has_review_notes".into(), JsonValue::Bool(true));
    }
    m.insert("revision".into(), JsonValue::Number(cut.revision.max(1) as f64));
    m.insert("updated_at".into(), JsonValue::Str(format_unix_iso(cut.updated_at)));
    if is_selected {
        m.insert("selected".into(), JsonValue::Bool(true));
    }
    JsonValue::from_obj(m)
}

// ---------------------------------------------------------------------------
// Tool implementations
// ---------------------------------------------------------------------------

fn tool_list_gpus(state: &AppState, sid: Option<&str>) -> JsonValue {
    let gpus = detect_gpus(&state.cfg);
    let sess = state.mcp.get_session_clone(sid);
    let (sel_bus, _) = resolve_active_gpu(state, &sess, None);

    let mut gpu_arr = Vec::new();
    for g in &gpus {
        let mut gm = JsonValue::obj();
        let key = normalize_gpu_key(&g.pci_bus);
        gm.insert("device_id".into(), JsonValue::Number(g.device_id as f64));
        gm.insert("pci_bus".into(), JsonValue::Str(g.pci_bus.clone()));
        gm.insert("name".into(), JsonValue::Str(g.name.clone()));
        gm.insert("free_gib".into(), JsonValue::Number(g.free_gib));
        gm.insert("total_gib".into(), JsonValue::Number(g.total_gib));
        gm.insert("selected".into(), JsonValue::Bool(key == normalize_gpu_key(&sel_bus)));
        gm.insert("is_rdna4".into(), JsonValue::Bool(g.is_rdna4()));
        gm.insert("is_remote".into(), JsonValue::Bool(g.is_remote()));
        if let Some(ref nid) = g.remote_node_id {
            gm.insert("virtual_queue_id".into(), JsonValue::Str(nid.clone()));
        }
        if let Some(ref nname) = g.remote_node_name {
            gm.insert("virtual_queue_name".into(), JsonValue::Str(nname.clone()));
        }
        gm.insert("keep_model".into(), JsonValue::Bool(sess.keep_model_for(&key)));
        gm.insert(
            "rdna4_fast_mode".into(),
            JsonValue::Bool(g.is_rdna4() && sess.rdna4_fast_mode_for(&key)),
        );
        gm.insert(
            "has_active_jobs".into(),
            JsonValue::Bool(state.jobs.has_active_jobs_on_gpu(&key)),
        );
        gm.insert("worker".into(), state.jobs.worker_status_for_gpu_json(&key));
        gpu_arr.push(JsonValue::from_obj(gm));
    }

    let mut m = JsonValue::obj();
    m.insert("gpus".into(), JsonValue::Array(gpu_arr));
    m.insert(
        "selected_gpu_pci_bus".into(),
        if sel_bus.is_empty() {
            JsonValue::Null
        } else {
            JsonValue::Str(sel_bus.clone())
        },
    );
    m.insert(
        "keep_model".into(),
        JsonValue::Bool(sess.keep_model_for(&normalize_gpu_key(&sel_bus))),
    );
    let sel_is_rdna4 = gpus
        .iter()
        .find(|g| normalize_gpu_key(&g.pci_bus) == normalize_gpu_key(&sel_bus))
        .map(|g| g.is_rdna4())
        .unwrap_or(false);
    m.insert(
        "rdna4_fast_mode".into(),
        JsonValue::Bool(sel_is_rdna4 && sess.rdna4_fast_mode_for(&normalize_gpu_key(&sel_bus))),
    );
    m.insert("workers".into(), state.jobs.workers_status_json());
    tool_result(JsonValue::from_obj(m), false)
}

fn tool_configure_runtime(state: &AppState, sid: Option<&str>, args: &JsonValue) -> JsonValue {
    let requested_bus = args
        .get_str("gpu_pci_bus")
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(normalize_gpu_key);

    if let Some(ref bus) = requested_bus {
        let gpus = detect_gpus(&state.cfg);
        if !gpus.is_empty() && !gpus.iter().any(|g| normalize_gpu_key(&g.pci_bus) == *bus) {
            return tool_err(format!("Unknown gpu_pci_bus: {}", bus));
        }
        state.mcp.update_session(sid, |s| {
            s.selected_gpu_pci_bus = Some(bus.clone());
        });
    }

    let sess = state.mcp.get_session_clone(sid);
    let (target_bus, target_name) = resolve_active_gpu(state, &sess, requested_bus.as_deref());
    let target_key = normalize_gpu_key(&target_bus);
    let target_is_rdna4 = crate::engine::is_rdna4_gpu_name(&target_name);

    let mut unloaded_gpus: Vec<String> = Vec::new();
    let unload_all = args.get_bool("unload_all").unwrap_or(false);
    let unload_now = args.get_bool("unload_now").unwrap_or(false);

    if let Some(keep) = args.get_bool("keep_model") {
        if !keep {
            if state.jobs.has_active_jobs_on_gpu(&target_key) {
                return tool_err(format!(
                    "Cannot disable keep_model on GPU {} while jobs are running or queued. Cancel that GPU's queue first.",
                    target_key
                ));
            }
            match state.jobs.unload_worker(&state.cfg, Some(&target_key)) {
                Ok((_, gpus)) => unloaded_gpus.extend(gpus),
                Err(e) => return tool_err(e),
            }
        }
        state.mcp.update_session(sid, |s| {
            s.keep_model_by_gpu.insert(target_key.clone(), keep);
            s.default_keep_model = keep;
        });
    }

    if let Some(fast) = args.get_bool("rdna4_fast_mode") {
        if target_is_rdna4 {
            state.mcp.update_session(sid, |s| {
                s.rdna4_fast_mode_by_gpu.insert(target_key.clone(), fast);
                s.default_rdna4_fast_mode = fast;
            });
        }
    }

    if unload_all {
        match state.jobs.unload_worker(&state.cfg, None) {
            Ok((_, gpus)) => unloaded_gpus.extend(gpus),
            Err(e) => return tool_err(e),
        }
    } else if unload_now {
        match state.jobs.unload_worker(&state.cfg, Some(&target_key)) {
            Ok((_, gpus)) => unloaded_gpus.extend(gpus),
            Err(e) => return tool_err(e),
        }
    }

    let updated = state.mcp.get_session_clone(sid);
    let mut m = JsonValue::obj();
    m.insert("ok".into(), JsonValue::Bool(true));
    m.insert(
        "selected_gpu_pci_bus".into(),
        if target_bus.is_empty() {
            JsonValue::Null
        } else {
            JsonValue::Str(target_bus)
        },
    );
    m.insert(
        "keep_model".into(),
        JsonValue::Bool(updated.keep_model_for(&target_key)),
    );
    m.insert(
        "rdna4_fast_mode".into(),
        JsonValue::Bool(target_is_rdna4 && updated.rdna4_fast_mode_for(&target_key)),
    );
    m.insert(
        "unloaded_gpus".into(),
        JsonValue::Array(unloaded_gpus.into_iter().map(JsonValue::Str).collect()),
    );
    m.insert("worker".into(), state.jobs.worker_status_for_gpu_json(&target_key));
    m.insert("workers".into(), state.jobs.workers_status_json());
    tool_result(JsonValue::from_obj(m), false)
}

fn tool_list_virtual_queues(state: &AppState, args: &JsonValue) -> JsonValue {
    let check_conn = args.get_bool("check_connection").unwrap_or(true);
    let mut m = JsonValue::obj();
    if check_conn {
        let probes = crate::remote::probe_all_remote_nodes(&state.cfg, true, 1500);
        m.insert(
            "virtual_queues".into(),
            JsonValue::Array(probes.iter().map(crate::remote::NodeProbeResult::to_json).collect()),
        );
    } else {
        let nodes = crate::remote::load_remote_nodes(&state.cfg);
        m.insert(
            "virtual_queues".into(),
            JsonValue::Array(
                nodes
                    .iter()
                    .map(crate::remote::RemoteNodeConfig::to_public_json)
                    .collect(),
            ),
        );
    }
    tool_result(JsonValue::from_obj(m), false)
}

fn tool_register_virtual_queue(state: &AppState, args: &JsonValue) -> JsonValue {
    let Some(id) = args.get_str("id").filter(|s| !s.trim().is_empty()) else {
        return tool_err("id is required");
    };
    let Some(url) = args.get_str("url").filter(|s| !s.trim().is_empty()) else {
        return tool_err("url is required");
    };
    let name = args.get_str("name");
    let token = args.get("token").and_then(|v| match v {
        JsonValue::Null => Some(""),
        JsonValue::Str(s) => Some(s.as_str()),
        _ => None,
    });
    let gpu_pci_bus = args.get("gpu_pci_bus").and_then(|v| match v {
        JsonValue::Null => Some(""),
        JsonValue::Str(s) => Some(s.as_str()),
        _ => None,
    });
    let enabled = args.get_bool("enabled");
    let test_conn = args.get_bool("test_connection").unwrap_or(true);

    let saved = match crate::remote::upsert_remote_node(
        &state.cfg,
        id,
        name,
        url,
        token,
        gpu_pci_bus,
        enabled,
    ) {
        Ok(n) => n,
        Err(e) => return tool_err(e),
    };

    let mut m = JsonValue::obj();
    m.insert("ok".into(), JsonValue::Bool(true));
    if test_conn && saved.enabled {
        let probe = crate::remote::probe_remote_node(&saved, 2500);
        m.insert("virtual_queue".into(), probe.to_json());
    } else {
        m.insert("virtual_queue".into(), saved.to_public_json());
    }
    tool_result(JsonValue::from_obj(m), false)
}

fn tool_remove_virtual_queue(state: &AppState, args: &JsonValue) -> JsonValue {
    let Some(id) = args.get_str("id").filter(|s| !s.trim().is_empty()) else {
        return tool_err("id is required");
    };
    if state.jobs.has_active_jobs_for_node(id) {
        return tool_err(format!(
            "Cannot remove virtual queue '{}' while jobs are running or queued on it. Cancel those jobs first.",
            id
        ));
    }
    match crate::remote::delete_remote_node(&state.cfg, id) {
        Ok(true) => {
            let mut m = JsonValue::obj();
            m.insert("ok".into(), JsonValue::Bool(true));
            m.insert("removed_id".into(), JsonValue::Str(id.trim().to_ascii_lowercase()));
            tool_result(JsonValue::from_obj(m), false)
        }
        Ok(false) => tool_err(format!("Virtual queue not found: {}", id)),
        Err(e) => tool_err(e),
    }
}

fn tool_get_enhancer_status(state: &AppState, args: &JsonValue) -> JsonValue {
    let check_conn = args.get_bool("check_connection").unwrap_or(true);
    let ecfg = EnhancerConfig::load(&state.cfg);
    let mut m = JsonValue::obj();
    m.insert("configured".into(), JsonValue::Bool(ecfg.configured));
    m.insert("enabled_by_default".into(), JsonValue::Bool(ecfg.enabled_by_default));
    m.insert("provider".into(), JsonValue::Str(ecfg.provider.clone()));
    m.insert("api_url".into(), JsonValue::Str(ecfg.api_url.clone()));
    m.insert("model".into(), JsonValue::Str(ecfg.model.clone()));
    m.insert("default_style".into(), JsonValue::Str(ecfg.default_style.clone()));
    m.insert("send_vision".into(), JsonValue::Bool(ecfg.send_vision));
    m.insert("enable_thinking".into(), JsonValue::Bool(ecfg.enable_thinking));
    m.insert("max_tokens".into(), JsonValue::Number(ecfg.max_tokens as f64));
    m.insert("timeout_sec".into(), JsonValue::Number(ecfg.timeout_sec as f64));

    if !check_conn {
        m.insert("connected".into(), JsonValue::Null);
        m.insert("available_models".into(), JsonValue::Array(Vec::new()));
        m.insert("error".into(), JsonValue::Null);
        return tool_result(JsonValue::from_obj(m), false);
    }

    if !ecfg.configured && ecfg.api_url.trim().is_empty() {
        m.insert("connected".into(), JsonValue::Bool(false));
        m.insert("available_models".into(), JsonValue::Array(Vec::new()));
        m.insert("error".into(), JsonValue::Str("Enhancer is not configured".to_string()));
        return tool_result(JsonValue::from_obj(m), false);
    }

    if (ecfg.provider == "gemini" || ecfg.provider == "anthropic") && ecfg.api_key.trim().is_empty() {
        m.insert("connected".into(), JsonValue::Bool(false));
        m.insert("available_models".into(), JsonValue::Array(Vec::new()));
        m.insert("error".into(), JsonValue::Str("API key is not configured".to_string()));
        return tool_result(JsonValue::from_obj(m), false);
    }

    match enhancer::probe_models(&ecfg) {
        Ok(models) => {
            m.insert("connected".into(), JsonValue::Bool(true));
            m.insert(
                "available_models".into(),
                JsonValue::Array(models.into_iter().map(JsonValue::Str).collect()),
            );
            m.insert("error".into(), JsonValue::Null);
        }
        Err(e) => {
            m.insert("connected".into(), JsonValue::Bool(false));
            m.insert("available_models".into(), JsonValue::Array(Vec::new()));
            m.insert("error".into(), JsonValue::Str(e));
        }
    }
    tool_result(JsonValue::from_obj(m), false)
}

fn tool_enhance_prompt(state: &AppState, sid: Option<&str>, args: &JsonValue) -> JsonValue {
    let ecfg = EnhancerConfig::load(&state.cfg);
    let pid_opt = resolve_project_id(state, sid, args).ok();
    let sess = state.mcp.get_session_clone(sid);

    let (prompt, neg_prompt, sys_prompt, fps, aligned_frames, assets, audio_mode, style, cut_ref) = {
        let mut p_txt = args.get_str("prompt").unwrap_or("").to_string();
        let mut n_txt = args.get_str("negative_prompt").unwrap_or("").to_string();
        let mut s_txt = args.get_str("system_prompt").unwrap_or("").to_string();
        let mut fps_v: usize = 24;
        let mut aligned_v: usize = 124;
        let mut assets_v = TakeAssets::default();
        let mut amode_v = "auto".to_string();
        let mut style_v = args
            .get_str("enhance_style")
            .unwrap_or(&ecfg.default_style)
            .to_string();
        let mut cut_ref: Option<(String, String)> = None;

        if let Some(ref pid) = pid_opt {
            let st = state.store.lock().unwrap();
            if let Ok(proj) = st.load_project(pid) {
                if let Ok(cidx) = resolve_cut_index(&proj, &sess, args) {
                    let cut = &proj.cuts[cidx];
                    let sm = JsonValue::from_obj(cut_settings_map(&proj, cut));
                    if p_txt.is_empty() {
                        p_txt = sm.get_str("prompt").unwrap_or("").to_string();
                    }
                    if n_txt.is_empty() {
                        n_txt = sm.get_str("negative_prompt").unwrap_or("").to_string();
                    }
                    if s_txt.is_empty() {
                        s_txt = sm.get_str("system_prompt").unwrap_or("").to_string();
                    }
                    fps_v = (sm.get_u64("fps").unwrap_or(24) as usize).clamp(8, 60);
                    let dmode = sm.get_str("duration_mode").unwrap_or("frames");
                    let rf = if dmode == "seconds" {
                        (sm.get_f64("duration_sec").unwrap_or(5.0) * fps_v as f64)
                            .round()
                            .max(5.0) as usize
                    } else {
                        sm.get_u64("frames").unwrap_or(124) as usize
                    };
                    let max_f = sm
                        .get("manual_params")
                        .map(crate::engine::max_frames_for_manual_params)
                        .unwrap_or(crate::engine::MAX_STANDARD_FRAMES);
                    aligned_v = align_h3_frames(rf).min(max_f);
                    let raw_assets = sm.get("assets").map(TakeAssets::from_json).unwrap_or_default();
                    assets_v = filter_disabled_assets(&raw_assets, sm.get("disabled_materials"));
                    amode_v = sm.get_str("audio_mode").unwrap_or("auto").to_string();
                    if args.get_str("enhance_style").is_none() {
                        if let Some(st_s) = sm.get_str("enhance_style") {
                            style_v = st_s.to_string();
                        }
                    }
                    cut_ref = Some((pid.clone(), cut.id.clone()));
                }
            }
        }
        (p_txt, n_txt, s_txt, fps_v, aligned_v, assets_v, amode_v, style_v, cut_ref)
    };

    if prompt.trim().is_empty() {
        return tool_err("Prompt is empty.");
    }

    let vision_images = if ecfg.send_vision {
        if let Some((ref pid, _)) = cut_ref {
            let st = state.store.lock().unwrap();
            st.load_project(pid)
                .ok()
                .map(|proj| load_vision_images_for_enhance(&st, &proj, &assets))
                .unwrap_or_default()
        } else {
            Vec::new()
        }
    } else {
        Vec::new()
    };

    let ectx = EnhanceContext {
        prompt,
        system_prompt: sys_prompt,
        negative_prompt: neg_prompt,
        style,
        duration_sec: aligned_frames as f64 / fps.max(1) as f64,
        fps,
        has_first_key: assets.first_key.is_some()
            || assets.keys.iter().any(|k| k.frame_idx == 0),
        has_last_key: assets.last_key.is_some()
            || assets.keys.iter().any(|k| k.frame_idx + 1 == aligned_frames),
        ref_image_count: assets.ref_images.len(),
        ref_video_count: assets.ref_videos.len(),
        has_audio: assets.audio.is_some(),
        is_silence: audio_mode == "silence",
        vision_images,
    };

    match enhancer::enhance_prompt(&ecfg, &ectx) {
        Ok(res) => {
            if args.get_bool("apply_to_cut").unwrap_or(false) {
                if let Some((ref pid, ref cid)) = cut_ref {
                    let st = state.store.lock().unwrap();
                    if let Ok(mut proj) = st.load_project(pid) {
                        if let Some(idx) = proj.cuts.iter().position(|c| &c.id == cid) {
                            let mut sm = cut_settings_map(&proj, &proj.cuts[idx]);
                            sm.insert(
                                "enhanced_prompt".into(),
                                JsonValue::Str(res.enhanced_prompt.clone()),
                            );
                            sm.insert(
                                "enhanced_negative_prompt".into(),
                                res.enhanced_negative
                                    .clone()
                                    .map(JsonValue::Str)
                                    .unwrap_or(JsonValue::Null),
                            );
                            proj.cuts[idx].settings = Some(JsonValue::from_obj(sm));
                            let _ = st.save_project(&proj);
                        }
                    }
                }
            }
            let mut m = JsonValue::obj();
            m.insert("enhanced_prompt".into(), JsonValue::Str(res.enhanced_prompt));
            m.insert(
                "enhanced_negative".into(),
                res.enhanced_negative
                    .map(JsonValue::Str)
                    .unwrap_or(JsonValue::Null),
            );
            m.insert("model_used".into(), JsonValue::Str(res.model_used));
            tool_result(JsonValue::from_obj(m), false)
        }
        Err(e) => tool_err(e),
    }
}

fn tool_list_projects(state: &AppState, sid: Option<&str>) -> JsonValue {
    let sess = state.mcp.get_session_clone(sid);
    let st = state.store.lock().unwrap();
    let list = match st.list_projects() {
        Ok(l) => l,
        Err(e) => return tool_err(e),
    };
    let mut arr = Vec::new();
    for p in list {
        let mut obj = match p.summary_json() {
            JsonValue::Object(x) => x,
            _ => JsonValue::obj(),
        };
        obj.insert(
            "selected".into(),
            JsonValue::Bool(sess.selected_project_id.as_deref() == Some(p.id.as_str())),
        );
        arr.push(JsonValue::from_obj(obj));
    }
    let mut m = JsonValue::obj();
    m.insert("projects".into(), JsonValue::Array(arr));
    m.insert(
        "selected_project_id".into(),
        sess.selected_project_id
            .map(JsonValue::Str)
            .unwrap_or(JsonValue::Null),
    );
    tool_result(JsonValue::from_obj(m), false)
}

fn tool_create_project(state: &AppState, sid: Option<&str>, args: &JsonValue) -> JsonValue {
    let name = args.get_str("name").unwrap_or("New Project").trim().to_string();
    let w = (args.get_u64("default_width").unwrap_or(1280) as usize).clamp(256, 1920);
    let h = (args.get_u64("default_height").unwrap_or(704) as usize).clamp(256, 1920);
    let fps = (args.get_u64("default_fps").unwrap_or(24) as usize).clamp(8, 60);
    let select = args.get_bool("select").unwrap_or(true);

    let proj = {
        let st = state.store.lock().unwrap();
        match st.create_project(&name, w, h, fps) {
            Ok(p) => p,
            Err(e) => return tool_err(e),
        }
    };
    let first_cut = proj.cuts.first().map(|c| c.id.clone());
    if select {
        state.mcp.update_session(sid, |s| {
            s.selected_project_id = Some(proj.id.clone());
            s.selected_cut_id = first_cut.clone();
        });
    }
    let mut m = JsonValue::obj();
    m.insert("project".into(), proj.summary_json());
    m.insert(
        "cuts".into(),
        JsonValue::Array(
            proj.cuts
                .iter()
                .map(|c| compact_cut_summary_json(&proj, c, first_cut.as_deref(), None))
                .collect(),
        ),
    );
    tool_result(JsonValue::from_obj(m), false)
}

fn tool_select_project(state: &AppState, sid: Option<&str>, args: &JsonValue) -> JsonValue {
    let Some(pid) = args.get_str("project_id").filter(|s| !s.trim().is_empty()) else {
        return tool_err("project_id is required");
    };
    let include_cuts = args.get_bool("include_cuts").unwrap_or(true);
    let mut proj = {
        let st = state.store.lock().unwrap();
        match st.load_project(pid) {
            Ok(p) => p,
            Err(e) => return tool_err(e),
        }
    };
    proj.cuts.sort_by_key(|c| c.number);
    let active_cut_id = proj
        .last_selected_cut_id
        .clone()
        .or_else(|| proj.cuts.first().map(|c| c.id.clone()));
    state.mcp.update_session(sid, |s| {
        s.selected_project_id = Some(proj.id.clone());
        s.selected_cut_id = active_cut_id.clone();
    });
    let mut m = JsonValue::obj();
    m.insert("project".into(), proj.summary_json());
    m.insert(
        "selected_cut_id".into(),
        active_cut_id.clone().map(JsonValue::Str).unwrap_or(JsonValue::Null),
    );
    if include_cuts {
        m.insert(
            "cuts".into(),
            JsonValue::Array(
                proj.cuts
                    .iter()
                    .map(|c| compact_cut_summary_json(&proj, c, active_cut_id.as_deref(), None))
                    .collect(),
            ),
        );
    }
    tool_result(JsonValue::from_obj(m), false)
}

fn tool_backup_project(state: &AppState, sid: Option<&str>, args: &JsonValue) -> JsonValue {
    let pid = match resolve_project_id(state, sid, args) {
        Ok(p) => p,
        Err(e) => return tool_err(e),
    };
    let include_history = args.get_bool("include_history").unwrap_or(true);
    let include_renders = args.get_bool("include_renders").unwrap_or(false);
    let save_to = args.get_str("save_to").filter(|s| !s.trim().is_empty());

    let (proj_json_bytes, files, summary) = {
        let st = state.store.lock().unwrap();
        let proj = match st.load_project(&pid) {
            Ok(p) => p,
            Err(e) => return tool_err(e),
        };
        match plan_project_backup_files(&st, &proj, include_history, include_renders) {
            Ok(x) => x,
            Err(e) => return tool_err(e),
        }
    };

    let base_url = base_http_url(state);
    let download_url = format!(
        "{}/api/projects/{}/backup?include_history={}&include_renders={}",
        base_url,
        pid,
        if include_history { 1 } else { 0 },
        if include_renders { 1 } else { 0 }
    );

    let mut saved_path_str: Option<String> = None;
    let mut actual_bytes: Option<u64> = None;
    if let Some(dst_raw) = save_to {
        let dst_p = Path::new(dst_raw);
        let final_dst = if dst_p.is_dir() || dst_raw.ends_with('\\') || dst_raw.ends_with('/') {
            dst_p.join(&summary.file_name)
        } else {
            dst_p.to_path_buf()
        };
        if let Some(parent) = final_dst.parent() {
            if !parent.as_os_str().is_empty() {
                if let Err(e) = fs::create_dir_all(parent) {
                    return tool_err(format!("Failed to create destination dir: {}", e));
                }
            }
        }
        let entries = match build_prepared_backup_entries(proj_json_bytes, files) {
            Ok(e) => e,
            Err(e) => return tool_err(e),
        };
        let mut f = match fs::File::create(&final_dst) {
            Ok(f) => f,
            Err(e) => return tool_err(format!("Failed to create backup zip: {}", e)),
        };
        match zip_io::write_zip64_store(&entries, &mut f) {
            Ok(n) => {
                actual_bytes = Some(n);
                saved_path_str = Some(final_dst.to_string_lossy().to_string());
            }
            Err(e) => {
                let _ = fs::remove_file(&final_dst);
                return tool_err(e);
            }
        }
    }

    let mut m = JsonValue::obj();
    m.insert("project_id".into(), JsonValue::Str(pid));
    m.insert("project_name".into(), JsonValue::Str(summary.project_name));
    m.insert("include_history".into(), JsonValue::Bool(include_history));
    m.insert("include_renders".into(), JsonValue::Bool(include_renders));
    m.insert("file_name".into(), JsonValue::Str(summary.file_name));
    m.insert("file_count".into(), JsonValue::Number(summary.file_count as f64));
    m.insert(
        "estimated_size_bytes".into(),
        JsonValue::Number(actual_bytes.unwrap_or(summary.estimated_size_bytes) as f64),
    );
    m.insert("download_url".into(), JsonValue::Str(download_url));
    if let Some(sp) = saved_path_str {
        m.insert("saved_to".into(), JsonValue::Str(sp));
    }
    tool_result(JsonValue::from_obj(m), false)
}

fn tool_delete_project(state: &AppState, sid: Option<&str>, args: &JsonValue) -> JsonValue {
    let Some(pid) = args.get_str("project_id").filter(|s| !s.trim().is_empty()) else {
        return tool_err("project_id is required");
    };
    if state.jobs.has_active_jobs_for_project(pid) {
        return tool_err(
            "Cannot delete project while jobs are running or queued for it. Cancel active jobs first.",
        );
    }
    let st = state.store.lock().unwrap();
    if let Err(e) = st.delete_project(pid) {
        return tool_err(e);
    }
    drop(st);
    state.mcp.update_session(sid, |s| {
        if s.selected_project_id.as_deref() == Some(pid) {
            s.selected_project_id = None;
            s.selected_cut_id = None;
        }
    });
    let mut m = JsonValue::obj();
    m.insert("ok".into(), JsonValue::Bool(true));
    m.insert("deleted_project_id".into(), JsonValue::Str(pid.to_string()));
    tool_result(JsonValue::from_obj(m), false)
}

fn tool_list_cuts(state: &AppState, sid: Option<&str>, args: &JsonValue) -> JsonValue {
    let pid = match resolve_project_id(state, sid, args) {
        Ok(p) => p,
        Err(e) => return tool_err(e),
    };
    let sess = state.mcp.get_session_clone(sid);
    let st = state.store.lock().unwrap();
    let mut proj = match st.load_project(&pid) {
        Ok(p) => p,
        Err(e) => return tool_err(e),
    };
    proj.cuts.sort_by_key(|c| c.number);

    let filter_scene = args.get_str("scene_number").map(str::trim).filter(|s| !s.is_empty());
    let filter_adopted = args.get_bool("adopted");
    let start_cut = match opt_strict_i32(args, "start_cut") {
        Ok(v) => v,
        Err(e) => return tool_err(e),
    };
    let end_cut = match opt_strict_i32(args, "end_cut") {
        Ok(v) => v,
        Err(e) => return tool_err(e),
    };
    let cut_numbers_vec = match opt_strict_i32_list(args, "cut_numbers") {
        Ok(v) => v,
        Err(e) => return tool_err(e),
    };
    let cut_numbers: Option<HashSet<i32>> = cut_numbers_vec.as_ref().map(|v| v.iter().copied().collect());
    let since_ts = if let Some(v) = args.get("since_updated_at").filter(|v| !v.is_null()) {
        match crate::store::parse_timestamp_value(v) {
            Some(ts) => Some(ts),
            None => {
                let mut em = JsonValue::obj();
                em.insert("error".into(), JsonValue::Str("invalid_timestamp".to_string()));
                em.insert("parameter".into(), JsonValue::Str("since_updated_at".to_string()));
                em.insert(
                    "message".into(),
                    JsonValue::Str(
                        "since_updated_at must be an ISO-8601 UTC string (e.g. 2026-12-12T12:00:00Z) or Unix seconds".to_string(),
                    ),
                );
                return tool_result(JsonValue::from_obj(em), true);
            }
        }
    } else {
        None
    };
    let since_rev = if let Some(v) = args.get("since_revision").filter(|v| !v.is_null()) {
        match v.as_u64() {
            Some(r) => Some(r),
            None => {
                let mut em = JsonValue::obj();
                em.insert("error".into(), JsonValue::Str("invalid_revision".to_string()));
                em.insert("parameter".into(), JsonValue::Str("since_revision".to_string()));
                em.insert(
                    "message".into(),
                    JsonValue::Str("since_revision must be a non-negative integer".to_string()),
                );
                return tool_result(JsonValue::from_obj(em), true);
            }
        }
    } else {
        None
    };
    let req_fields = match parse_requested_fields(args) {
        Ok(f) => f,
        Err(err) => return err,
    };
    if let Some(ref fields) = req_fields {
        if let Err(err) = validate_requested_fields(fields, LIST_CUTS_FIELDS, None) {
            return err;
        }
    }

    let existing_numbers: HashSet<i32> = proj.cuts.iter().map(|c| c.number).collect();
    let missing_cut_numbers: Vec<i32> = cut_numbers_vec
        .as_ref()
        .map(|v| {
            let mut missing: Vec<i32> = v
                .iter()
                .copied()
                .filter(|n| !existing_numbers.contains(n))
                .collect();
            missing.sort_unstable();
            missing.dedup();
            missing
        })
        .unwrap_or_default();

    let mut arr = Vec::new();
    for c in &proj.cuts {
        if let Some(sn) = filter_scene {
            if c.scene_number.trim() != sn {
                continue;
            }
        }
        if let Some(ad) = filter_adopted {
            if c.adopted != ad {
                continue;
            }
        }
        if let Some(lo) = start_cut {
            if c.number < lo {
                continue;
            }
        }
        if let Some(hi) = end_cut {
            if c.number > hi {
                continue;
            }
        }
        if let Some(ref nums) = cut_numbers {
            if !nums.contains(&c.number) {
                continue;
            }
        }
        if let Some(since) = since_ts {
            if c.updated_at <= since {
                continue;
            }
        }
        if let Some(sr) = since_rev {
            if c.revision <= sr {
                continue;
            }
        }
        arr.push(compact_cut_summary_json(
            &proj,
            c,
            sess.selected_cut_id.as_deref(),
            req_fields.as_deref(),
        ));
    }
    let mut m = JsonValue::obj();
    m.insert("project_id".into(), JsonValue::Str(pid));
    m.insert("project_revision".into(), JsonValue::Number(proj.revision.max(1) as f64));
    m.insert(
        "selected_cut_id".into(),
        sess.selected_cut_id
            .map(JsonValue::Str)
            .unwrap_or(JsonValue::Null),
    );
    m.insert("count".into(), JsonValue::Number(arr.len() as f64));
    m.insert("cuts".into(), JsonValue::Array(arr));
    if !missing_cut_numbers.is_empty() {
        m.insert(
            "missing_cut_numbers".into(),
            JsonValue::Array(missing_cut_numbers.into_iter().map(|n| JsonValue::Number(n as f64)).collect()),
        );
    }
    if let Some(sr) = since_rev {
        let deleted: Vec<JsonValue> = proj
            .deleted_cuts
            .iter()
            .filter(|d| d.revision > sr)
            .map(|d| d.to_json())
            .collect();
        if !deleted.is_empty() {
            m.insert("deleted_cuts".into(), JsonValue::Array(deleted));
        }
    }
    tool_result(JsonValue::from_obj(m), false)
}

fn tool_create_cut(state: &AppState, sid: Option<&str>, args: &JsonValue) -> JsonValue {
    let pid = match require_project_id(args) {
        Ok(p) => p,
        Err(e) => return tool_err(e),
    };
    let select = args.get_bool("select").unwrap_or(true);
    let cut = {
        let st = state.store.lock().unwrap();
        let mut proj = match st.load_project(&pid) {
            Ok(p) => p,
            Err(e) => return tool_err(e),
        };
        let next_num = proj.cuts.iter().map(|c| c.number).max().map(|m| m + 1).unwrap_or(0);
        let number = match opt_strict_i32(args, "number") {
            Ok(Some(n)) => n,
            Ok(None) => next_num,
            Err(e) => return tool_err(e),
        };
        let name = args
            .get_str("name")
            .filter(|s| !s.trim().is_empty())
            .map(|s| s.trim().to_string())
            .unwrap_or_else(|| format!("Cut {}", number));
        let now = now_unix_secs();
        let mut cut = CutRecord::new(make_unique_id("cut"), number, name, now);
        if let Some(sn) = args.get_str("scene_number") {
            cut.scene_number = sn.trim().to_string();
        }
        if let Some(sname) = args.get_str("scene_name") {
            cut.scene_name = sname.trim().to_string();
        }
        if let Some(ad) = args.get_bool("adopted") {
            cut.adopted = ad;
        }
        cut.settings = Some(JsonValue::from_obj(default_cut_settings_json(&proj)));
        cut.revision = proj.touch_project(now);
        proj.cuts.push(cut.clone());
        proj.cuts.sort_by_key(|c| c.number);
        if select {
            proj.last_selected_cut_id = Some(cut.id.clone());
        }
        if let Err(e) = st.save_project(&proj) {
            return tool_err(e);
        }
        cut
    };
    if select {
        state.mcp.update_session(sid, |s| {
            s.selected_project_id = Some(pid.clone());
            s.selected_cut_id = Some(cut.id.clone());
        });
    }
    let mut m = JsonValue::obj();
    m.insert("project_id".into(), JsonValue::Str(pid));
    m.insert("cut".into(), cut.to_json());
    tool_result(JsonValue::from_obj(m), false)
}

fn tool_select_cut(state: &AppState, sid: Option<&str>, args: &JsonValue) -> JsonValue {
    let pid = match resolve_project_id(state, sid, args) {
        Ok(p) => p,
        Err(e) => return tool_err(e),
    };
    let sess = state.mcp.get_session_clone(sid);
    let st = state.store.lock().unwrap();
    let mut proj = match st.load_project(&pid) {
        Ok(p) => p,
        Err(e) => return tool_err(e),
    };
    let idx = match resolve_cut_index(&proj, &sess, args) {
        Ok(i) => i,
        Err(e) => return tool_err(e),
    };
    let cut = proj.cuts[idx].clone();
    proj.last_selected_cut_id = Some(cut.id.clone());
    let _ = st.save_project(&proj);
    let sm = JsonValue::from_obj(cut_settings_map(&proj, &cut));
    let plan = preview_plan_for_settings(state, &st, &proj, &cut, &sm);
    let active_take = cut
        .active_take_id
        .as_deref()
        .and_then(|aid| proj.takes.iter().find(|t| t.id == aid))
        .map(|t| summarize_take_json(&proj, t));
    let cut_summary = compact_cut_summary_json(&proj, &cut, Some(&cut.id), None);
    drop(st);

    state.mcp.update_session(sid, |s| {
        s.selected_project_id = Some(pid.clone());
        s.selected_cut_id = Some(cut.id.clone());
    });
    let mut m = JsonValue::obj();
    m.insert("project_id".into(), JsonValue::Str(pid));
    m.insert("cut".into(), cut_summary);
    m.insert("settings".into(), sm);
    m.insert("resolved_plan".into(), plan.unwrap_or(JsonValue::Null));
    m.insert("active_take".into(), active_take.unwrap_or(JsonValue::Null));
    tool_result(JsonValue::from_obj(m), false)
}

fn tool_update_cut(state: &AppState, sid: Option<&str>, args: &JsonValue) -> JsonValue {
    let pid = match require_project_id(args) {
        Ok(p) => p,
        Err(e) => return tool_err(e),
    };
    let sess = state.mcp.get_session_clone(sid);
    let st = state.store.lock().unwrap();
    let mut proj = match st.load_project(&pid) {
        Ok(p) => p,
        Err(e) => return tool_err(e),
    };
    let idx = match resolve_cut_index(&proj, &sess, args) {
        Ok(i) => i,
        Err(e) => return tool_err(e),
    };
    if let Err(conflict) = check_optimistic_concurrency(
        args,
        "cut",
        &proj.cuts[idx].id,
        proj.cuts[idx].revision,
        proj.cuts[idx].updated_at,
    ) {
        return conflict;
    }
    match opt_strict_i32(args, "number") {
        Ok(Some(n)) => proj.cuts[idx].number = n,
        Ok(None) => {}
        Err(e) => return tool_err(e),
    }
    if let Some(name) = args.get_str("name") {
        proj.cuts[idx].name = if name.trim().is_empty() {
            format!("Cut {}", proj.cuts[idx].number)
        } else {
            name.trim().to_string()
        };
    }
    proj.touch_cut(idx, now_unix_secs());
    let updated = proj.cuts[idx].clone();
    for t in &mut proj.takes {
        if t.cut_id == updated.id {
            t.cut_number = updated.number;
            t.cut_name = updated.name.clone();
        }
    }
    proj.cuts.sort_by_key(|c| c.number);
    if let Err(e) = st.save_project(&proj) {
        return tool_err(e);
    }
    let mut m = JsonValue::obj();
    m.insert("project_id".into(), JsonValue::Str(pid));
    m.insert("cut".into(), compact_cut_summary_json(&proj, &updated, sess.selected_cut_id.as_deref(), None));
    tool_result(JsonValue::from_obj(m), false)
}

fn parse_requested_fields(args: &JsonValue) -> Result<Option<Vec<String>>, JsonValue> {
    let Some(v) = args.get("fields") else {
        return Ok(None);
    };
    if v.is_null() {
        return Ok(None);
    }
    let Some(arr) = v.as_array() else {
        let mut em = JsonValue::obj();
        em.insert("error".into(), JsonValue::Str("invalid_fields".to_string()));
        em.insert(
            "message".into(),
            JsonValue::Str("fields must be a non-empty array of field name strings".to_string()),
        );
        return Err(tool_result(JsonValue::from_obj(em), true));
    };
    if arr.is_empty() {
        let mut em = JsonValue::obj();
        em.insert("error".into(), JsonValue::Str("invalid_fields".to_string()));
        em.insert(
            "message".into(),
            JsonValue::Str("fields must not be empty; omit fields to return default keys".to_string()),
        );
        return Err(tool_result(JsonValue::from_obj(em), true));
    }
    let mut fields = Vec::with_capacity(arr.len());
    for (idx, item) in arr.iter().enumerate() {
        let Some(s) = item.as_str().map(str::trim).filter(|s| !s.is_empty()) else {
            let mut em = JsonValue::obj();
            em.insert("error".into(), JsonValue::Str("invalid_fields".to_string()));
            em.insert(
                "message".into(),
                JsonValue::Str(format!("fields[{}] must be a non-empty string", idx)),
            );
            return Err(tool_result(JsonValue::from_obj(em), true));
        };
        fields.push(s.to_string());
    }
    Ok(Some(fields))
}

fn project_detail_value(proj: &ProjectData, key: &str) -> Option<JsonValue> {
    let map_hist = |list: &[crate::store::HistoryEntry]| -> JsonValue {
        JsonValue::Array(
            list.iter()
                .map(|e| {
                    let mut em = JsonValue::obj();
                    em.insert("id".into(), JsonValue::Str(e.id.clone()));
                    em.insert("created_at".into(), JsonValue::Str(format_unix_iso(e.created_at)));
                    em.insert("content".into(), JsonValue::Str(e.content.clone()));
                    JsonValue::from_obj(em)
                })
                .collect(),
        )
    };
    match key {
        "name" => Some(JsonValue::Str(proj.name.clone())),
        "work_title" => Some(JsonValue::Str(proj.work_title.clone())),
        "comment" => Some(JsonValue::Str(proj.comment.clone())),
        "script" => Some(JsonValue::Str(proj.script.clone())),
        "script_history" => Some(map_hist(&proj.script_history)),
        "previz_history" => Some(map_hist(&proj.previz_history)),
        "has_script" => Some(JsonValue::Bool(!proj.script.trim().is_empty())),
        "script_history_count" => Some(JsonValue::Number(proj.script_history.len() as f64)),
        "previz_history_count" => Some(JsonValue::Number(proj.previz_history.len() as f64)),
        "render_width" => Some(
            proj.render_width
                .map(|v| JsonValue::Number(v as f64))
                .unwrap_or(JsonValue::Null),
        ),
        "render_height" => Some(
            proj.render_height
                .map(|v| JsonValue::Number(v as f64))
                .unwrap_or(JsonValue::Null),
        ),
        "render_fps" => Some(
            proj.render_fps
                .map(|v| JsonValue::Number(v as f64))
                .unwrap_or(JsonValue::Null),
        ),
        "default_width" => Some(JsonValue::Number(proj.default_width as f64)),
        "default_height" => Some(JsonValue::Number(proj.default_height as f64)),
        "default_fps" => Some(JsonValue::Number(proj.default_fps as f64)),
        "revision" => Some(JsonValue::Number(proj.revision.max(1) as f64)),
        "created_at" => Some(JsonValue::Str(format_unix_iso(proj.created_at))),
        "updated_at" => Some(JsonValue::Str(format_unix_iso(proj.updated_at))),
        _ => None,
    }
}

fn cut_detail_value(cut: &CutRecord, key: &str) -> Option<JsonValue> {
    match key {
        "number" => Some(JsonValue::Number(cut.number as f64)),
        "name" => Some(JsonValue::Str(cut.name.clone())),
        "scene_number" => Some(JsonValue::Str(cut.scene_number.clone())),
        "scene_name" => Some(JsonValue::Str(cut.scene_name.clone())),
        "script" => Some(JsonValue::Str(cut.script.clone())),
        "dialogue" => Some(dialogue_json_value(&cut.dialogue)),
        "sound_effects" => Some(JsonValue::Str(cut.sound_effects.clone())),
        "sfx_files" => Some(JsonValue::Array(cut.sfx_files.iter().map(SfxFileEntry::to_json).collect())),
        "revision_history" => Some(JsonValue::Str(cut.revision_history.clone())),
        "review_notes" => Some(JsonValue::Str(cut.review_notes.clone())),
        "comment" => Some(JsonValue::Str(cut.comment.clone())),
        "adopted" => Some(JsonValue::Bool(cut.adopted)),
        "revision" => Some(JsonValue::Number(cut.revision.max(1) as f64)),
        "created_at" => Some(JsonValue::Str(format_unix_iso(cut.created_at))),
        "updated_at" => Some(JsonValue::Str(format_unix_iso(cut.updated_at))),
        _ => None,
    }
}

fn tool_project_details(state: &AppState, sid: Option<&str>, args: &JsonValue) -> JsonValue {
    let pid = match resolve_project_id(state, sid, args) {
        Ok(p) => p,
        Err(e) => return tool_err(e),
    };
    let st = state.store.lock().unwrap();
    let mut proj = match st.load_project(&pid) {
        Ok(p) => p,
        Err(e) => return tool_err(e),
    };
    let req_fields = match parse_requested_fields(args) {
        Ok(f) => f,
        Err(err) => return err,
    };
    if let Some(ref fields) = req_fields {
        if let Err(err) = validate_requested_fields(fields, PROJECT_DETAILS_FIELDS, None) {
            return err;
        }
    }
    if let Err(conflict) = check_optimistic_concurrency(args, "project", &proj.id, proj.revision, proj.updated_at) {
        return conflict;
    }
    let mut changed_keys: Vec<&'static str> = Vec::new();
    if let Some(name) = args.get_str("name") {
        let trimmed = name.trim();
        if trimmed.is_empty() {
            return tool_err("name cannot be empty");
        }
        proj.name = trimmed.to_string();
        changed_keys.push("name");
    }
    if let Some(wt) = args.get_str("work_title") {
        proj.work_title = wt.trim().to_string();
        changed_keys.push("work_title");
    }
    if let Some(cm) = args.get_str("comment") {
        proj.comment = cm.to_string();
        changed_keys.push("comment");
    }
    if let Some(sc) = args.get_str("script") {
        proj.script = sc.to_string();
        changed_keys.push("script");
    }
    let now_proj = now_unix_secs();
    if let Some(sh_v) = args.get("script_history") {
        proj.script_history = crate::store::HistoryEntry::parse_array(sh_v);
        changed_keys.push("script_history");
    }
    if let Some(add_sh) = args.get_str("append_script_history") {
        let trimmed = add_sh.trim();
        if !trimmed.is_empty() {
            proj.script_history
                .push(crate::store::HistoryEntry::new(trimmed.to_string(), now_proj));
            if !changed_keys.contains(&"script_history") {
                changed_keys.push("script_history");
            }
        }
    }
    if let Some(rm_id) = args.get_str("remove_script_history_id") {
        proj.script_history.retain(|e| e.id != rm_id);
        if !changed_keys.contains(&"script_history") {
            changed_keys.push("script_history");
        }
    }
    if let Some(ph_v) = args.get("previz_history") {
        proj.previz_history = crate::store::HistoryEntry::parse_array(ph_v);
        changed_keys.push("previz_history");
    }
    if let Some(add_ph) = args.get_str("append_previz_history") {
        let trimmed = add_ph.trim();
        if !trimmed.is_empty() {
            proj.previz_history
                .push(crate::store::HistoryEntry::new(trimmed.to_string(), now_proj));
            if !changed_keys.contains(&"previz_history") {
                changed_keys.push("previz_history");
            }
        }
    }
    if let Some(rm_id) = args.get_str("remove_previz_history_id") {
        proj.previz_history.retain(|e| e.id != rm_id);
        if !changed_keys.contains(&"previz_history") {
            changed_keys.push("previz_history");
        }
    }
    let has_explicit_dw = args.get_u64("default_width").is_some();
    let has_explicit_dh = args.get_u64("default_height").is_some();
    let has_explicit_df = args.get_u64("default_fps").is_some();
    if let Some(v) = args.get("render_width") {
        if v.is_null() {
            proj.render_width = None;
            changed_keys.push("render_width");
        } else if let Some(w) = v.as_u64() {
            if w < 64 || w > 3840 {
                return tool_err("render_width must be between 64 and 3840");
            }
            let rw = crate::store::normalize_render_dim(w as usize);
            proj.render_width = Some(rw);
            changed_keys.push("render_width");
            if !has_explicit_dw {
                proj.default_width = crate::store::align_cut_default_dim(rw);
                changed_keys.push("default_width");
            }
        }
    }
    if let Some(v) = args.get("render_height") {
        if v.is_null() {
            proj.render_height = None;
            changed_keys.push("render_height");
        } else if let Some(h) = v.as_u64() {
            if h < 64 || h > 3840 {
                return tool_err("render_height must be between 64 and 3840");
            }
            let rh = crate::store::normalize_render_dim(h as usize);
            proj.render_height = Some(rh);
            changed_keys.push("render_height");
            if !has_explicit_dh {
                proj.default_height = crate::store::align_cut_default_dim(rh);
                changed_keys.push("default_height");
            }
        }
    }
    if let Some(v) = args.get("render_fps") {
        if v.is_null() {
            proj.render_fps = None;
            changed_keys.push("render_fps");
        } else if let Some(f) = v.as_u64() {
            if f < 1 || f > 120 {
                return tool_err("render_fps must be between 1 and 120");
            }
            let rf = f as usize;
            proj.render_fps = Some(rf);
            changed_keys.push("render_fps");
            if !has_explicit_df {
                proj.default_fps = rf.clamp(8, 60);
                changed_keys.push("default_fps");
            }
        }
    }
    if let Some(w) = args.get_u64("default_width") {
        proj.default_width = crate::store::align_cut_default_dim(w as usize);
        changed_keys.push("default_width");
    }
    if let Some(h) = args.get_u64("default_height") {
        proj.default_height = crate::store::align_cut_default_dim(h as usize);
        changed_keys.push("default_height");
    }
    if let Some(f) = args.get_u64("default_fps") {
        proj.default_fps = (f as usize).clamp(8, 60);
        changed_keys.push("default_fps");
    }
    if !changed_keys.is_empty() {
        if let Err(e) = require_project_id(args) {
            return tool_err(e);
        }
        proj.touch_project(now_unix_secs());
        if let Err(e) = st.save_project(&proj) {
            return tool_err(e);
        }
    }

    let mut out = JsonValue::obj();
    out.insert("id".into(), JsonValue::Str(proj.id.clone()));
    if let Some(req_fields) = req_fields {
        for k in req_fields {
            if k == "id" {
                continue;
            }
            if let Some(v) = project_detail_value(&proj, &k) {
                out.insert(k, v);
            }
        }
    } else if !changed_keys.is_empty() {
        for k in changed_keys {
            if let Some(v) = project_detail_value(&proj, k) {
                out.insert(k.into(), v);
            }
        }
        out.insert("revision".into(), JsonValue::Number(proj.revision.max(1) as f64));
        out.insert("updated_at".into(), JsonValue::Str(format_unix_iso(proj.updated_at)));
    } else {
        for k in [
            "name",
            "work_title",
            "comment",
            "has_script",
            "script_history_count",
            "previz_history_count",
            "render_width",
            "render_height",
            "render_fps",
            "default_width",
            "default_height",
            "default_fps",
            "revision",
            "created_at",
            "updated_at",
        ] {
            if let Some(v) = project_detail_value(&proj, k) {
                out.insert(k.into(), v);
            }
        }
    }
    tool_result(JsonValue::from_obj(out), false)
}

fn tool_project_review_summary(state: &AppState, sid: Option<&str>, args: &JsonValue) -> JsonValue {
    let pid = match resolve_project_id(state, sid, args) {
        Ok(p) => p,
        Err(e) => return tool_err(e),
    };
    let st = state.store.lock().unwrap();
    let proj = match st.load_project(&pid) {
        Ok(p) => p,
        Err(e) => return tool_err(e),
    };
    let req_sections = args.get("sections").and_then(JsonValue::as_array).map(|arr| {
        arr.iter()
            .filter_map(JsonValue::as_str)
            .map(|s| s.trim().to_ascii_lowercase())
            .collect::<Vec<_>>()
    });
    let has_sec = |name: &str, default_val: bool| -> bool {
        match &req_sections {
            Some(list) => list.iter().any(|s| s == name),
            None => default_val,
        }
    };
    let include_script = has_sec("script", false);
    let include_script_history = has_sec("script_history", true);
    let include_previz_history = has_sec("previz_history", true);
    let include_cuts = has_sec("cuts", true);
    let only_with_entries = args.get_bool("only_with_entries").unwrap_or(true);
    let cut_filter = args.get_str("cut_filter").unwrap_or("all");
    let fmt = args.get_str("format").unwrap_or("json");
    let detail = args.get_str("detail").unwrap_or("summary");
    let filter_cut_nums = match opt_strict_i32_list(args, "cut_numbers") {
        Ok(v) => v,
        Err(e) => return tool_err(e),
    };

    if fmt.eq_ignore_ascii_case("markdown") || fmt.eq_ignore_ascii_case("md") {
        let md = crate::build_review_summary_markdown(
            &proj,
            include_script,
            include_script_history,
            include_previz_history,
            include_cuts,
            only_with_entries,
            cut_filter,
        );
        let mut m = JsonValue::obj();
        m.insert("project_id".into(), JsonValue::Str(proj.id.clone()));
        m.insert("project_revision".into(), JsonValue::Number(proj.revision.max(1) as f64));
        m.insert("format".into(), JsonValue::Str("markdown".into()));
        m.insert("markdown".into(), JsonValue::Str(md));
        return tool_result(JsonValue::from_obj(m), false);
    }

    if !detail.eq_ignore_ascii_case("full") && filter_cut_nums.is_none() {
        let mut sorted_cuts = proj.cuts.clone();
        sorted_cuts.sort_by_key(|c| c.number);
        let cut_nums_rn: Vec<JsonValue> = sorted_cuts
            .iter()
            .filter(|c| !c.review_notes.trim().is_empty())
            .map(|c| JsonValue::Number(c.number as f64))
            .collect();
        let cut_nums_rev: Vec<JsonValue> = sorted_cuts
            .iter()
            .filter(|c| !c.revision_history.trim().is_empty())
            .map(|c| JsonValue::Number(c.number as f64))
            .collect();
        let mut stats = JsonValue::obj();
        stats.insert("total_cuts".into(), JsonValue::Number(sorted_cuts.len() as f64));
        stats.insert("cuts_with_revisions".into(), JsonValue::Number(cut_nums_rev.len() as f64));
        stats.insert("cuts_with_review_notes".into(), JsonValue::Number(cut_nums_rn.len() as f64));
        stats.insert("script_history_count".into(), JsonValue::Number(proj.script_history.len() as f64));
        stats.insert("previz_history_count".into(), JsonValue::Number(proj.previz_history.len() as f64));
        let mut m = JsonValue::obj();
        m.insert("project_id".into(), JsonValue::Str(proj.id.clone()));
        m.insert("project_revision".into(), JsonValue::Number(proj.revision.max(1) as f64));
        m.insert("detail".into(), JsonValue::Str("summary".into()));
        m.insert("name".into(), JsonValue::Str(proj.name.clone()));
        m.insert("work_title".into(), JsonValue::Str(proj.work_title.clone()));
        m.insert("updated_at".into(), JsonValue::Str(format_unix_iso(proj.updated_at)));
        m.insert("stats".into(), JsonValue::from_obj(stats));
        if include_script_history {
            m.insert(
                "script_history_entries".into(),
                JsonValue::Array(
                    proj.script_history
                        .iter()
                        .map(|e| {
                            let mut em = JsonValue::obj();
                            em.insert("id".into(), JsonValue::Str(e.id.clone()));
                            em.insert("created_at".into(), JsonValue::Str(format_unix_iso(e.created_at)));
                            JsonValue::from_obj(em)
                        })
                        .collect(),
                ),
            );
        }
        if include_previz_history {
            m.insert(
                "previz_history_entries".into(),
                JsonValue::Array(
                    proj.previz_history
                        .iter()
                        .map(|e| {
                            let mut em = JsonValue::obj();
                            em.insert("id".into(), JsonValue::Str(e.id.clone()));
                            em.insert("created_at".into(), JsonValue::Str(format_unix_iso(e.created_at)));
                            JsonValue::from_obj(em)
                        })
                        .collect(),
                ),
            );
        }
        if include_cuts {
            if cut_filter != "revision_history" {
                m.insert("cut_numbers_with_review_notes".into(), JsonValue::Array(cut_nums_rn));
            }
            if cut_filter != "review_notes" {
                m.insert("cut_numbers_with_revisions".into(), JsonValue::Array(cut_nums_rev));
            }
        }
        return tool_result(JsonValue::from_obj(m), false);
    }

    let mut jv = crate::build_review_summary_json(
        &proj,
        include_script,
        include_script_history,
        include_previz_history,
        include_cuts,
        only_with_entries,
        cut_filter,
    );
    if let JsonValue::Object(ref mut obj) = jv {
        obj.insert("project_revision".into(), JsonValue::Number(proj.revision.max(1) as f64));
        obj.insert("detail".into(), JsonValue::Str("full".into()));
        if let Some(ref nums) = filter_cut_nums {
            let nset: HashSet<i32> = nums.iter().copied().collect();
            if let Some(JsonValue::Array(cuts_arr)) = obj.get_mut("cuts") {
                cuts_arr.retain(|c| c.get_i64("number").is_some_and(|n| nset.contains(&(n as i32))));
            }
        }
    }
    tool_result(jv, false)
}

fn tool_cut_details(state: &AppState, sid: Option<&str>, args: &JsonValue) -> JsonValue {
    let pid = match resolve_project_id(state, sid, args) {
        Ok(p) => p,
        Err(e) => return tool_err(e),
    };
    let sess = state.mcp.get_session_clone(sid);
    let st = state.store.lock().unwrap();
    let mut proj = match st.load_project(&pid) {
        Ok(p) => p,
        Err(e) => return tool_err(e),
    };

    let req_fields = match parse_requested_fields(args) {
        Ok(f) => f,
        Err(err) => return err,
    };
    if let Some(ref fields) = req_fields {
        let needs_list_cuts_hint = fields
            .iter()
            .any(|f| matches!(f.as_str(), "active_take_id" | "completed_take_count" | "has_review_notes" | "selected" | "settings" | "link_source"));
        let hint = if needs_list_cuts_hint {
            Some("active_take_id, completed_take_count, has_review_notes, selected, settings, and link_source are available via list_cuts(fields=[...]).")
        } else {
            None
        };
        if let Err(err) = validate_requested_fields(fields, CUT_DETAILS_FIELDS, hint) {
            return err;
        }
    }

    // Batch read mode: cut_numbers / cut_ids / filter_scene (strictly read-only)
    let has_batch_selector = args.get("cut_numbers").and_then(JsonValue::as_array).is_some()
        || args.get("cut_ids").and_then(JsonValue::as_array).is_some()
        || args.get_str("filter_scene").filter(|s| !s.trim().is_empty()).is_some();
    if has_batch_selector {
        let write_keys = [
            "number",
            "name",
            "scene_number",
            "scene_name",
            "script",
            "dialogue",
            "sound_effects",
            "sfx_files",
            "revision_history",
            "append_revision",
            "review_notes",
            "append_review_note",
            "comment",
            "adopted",
            "expected_updated_at",
            "expected_revision",
        ];
        let present_writes: Vec<JsonValue> = write_keys
            .iter()
            .filter(|k| args.get(k).is_some_and(|v| !v.is_null()))
            .map(|k| JsonValue::Str((*k).to_string()))
            .collect();
        if !present_writes.is_empty() {
            let mut em = JsonValue::obj();
            em.insert("error".into(), JsonValue::Str("batch_read_only".to_string()));
            em.insert("write_fields".into(), JsonValue::Array(present_writes));
            em.insert(
                "message".into(),
                JsonValue::Str(
                    "cut_details batch selectors (cut_numbers, cut_ids, filter_scene) are read-only and cannot be combined with update fields. Use single-cut cut_id or cut_number to update."
                        .to_string(),
                ),
            );
            return tool_result(JsonValue::from_obj(em), true);
        }
        proj.cuts.sort_by_key(|c| c.number);
        let nums_vec = match opt_strict_i32_list(args, "cut_numbers") {
            Ok(v) => v,
            Err(e) => return tool_err(e),
        };
        let nums: Option<HashSet<i32>> = nums_vec.as_ref().map(|v| v.iter().copied().collect());
        let ids_vec: Option<Vec<String>> = match args.get("cut_ids") {
            None | Some(JsonValue::Null) => None,
            Some(v) => {
                let Some(a) = v.as_array() else {
                    return tool_err("cut_ids must be an array of strings");
                };
                let mut out = Vec::with_capacity(a.len());
                for (i, item) in a.iter().enumerate() {
                    let Some(s) = item.as_str().map(str::trim).filter(|s| !s.is_empty()) else {
                        return tool_err(format!("cut_ids[{}] must be a non-empty string", i));
                    };
                    out.push(s.to_string());
                }
                Some(out)
            }
        };
        let ids: Option<HashSet<String>> = ids_vec.as_ref().map(|v| v.iter().cloned().collect());
        let f_scene = args.get_str("filter_scene").map(str::trim).filter(|s| !s.is_empty());

        let existing_numbers: HashSet<i32> = proj.cuts.iter().map(|c| c.number).collect();
        let existing_ids: HashSet<&str> = proj.cuts.iter().map(|c| c.id.as_str()).collect();
        let missing_cut_numbers: Vec<i32> = nums_vec
            .as_ref()
            .map(|v| {
                let mut m: Vec<i32> = v.iter().copied().filter(|n| !existing_numbers.contains(n)).collect();
                m.sort_unstable();
                m.dedup();
                m
            })
            .unwrap_or_default();
        let missing_cut_ids: Vec<String> = ids_vec
            .as_ref()
            .map(|v| {
                let mut seen = HashSet::new();
                v.iter()
                    .filter(|id| !existing_ids.contains(id.as_str()) && seen.insert((*id).clone()))
                    .cloned()
                    .collect()
            })
            .unwrap_or_default();
        let default_keys = [
            "number",
            "name",
            "scene_number",
            "scene_name",
            "script",
            "dialogue",
            "sound_effects",
            "sfx_files",
            "revision_history",
            "review_notes",
            "comment",
            "adopted",
            "revision",
            "created_at",
            "updated_at",
        ];
        let mut arr = Vec::new();
        for c in &proj.cuts {
            if let Some(ref ns) = nums {
                if !ns.contains(&c.number) {
                    continue;
                }
            }
            if let Some(ref iset) = ids {
                if !iset.contains(&c.id) {
                    continue;
                }
            }
            if let Some(sn) = f_scene {
                if c.scene_number.trim() != sn {
                    continue;
                }
            }
            let mut cm = JsonValue::obj();
            cm.insert("id".into(), JsonValue::Str(c.id.clone()));
            cm.insert("number".into(), JsonValue::Number(c.number as f64));
            if let Some(ref fields) = req_fields {
                for k in fields {
                    if k == "id" || k == "number" {
                        continue;
                    }
                    if let Some(v) = cut_detail_value(c, k) {
                        cm.insert(k.clone(), v);
                    }
                }
            } else {
                for k in default_keys {
                    if k == "number" {
                        continue;
                    }
                    if let Some(v) = cut_detail_value(c, k) {
                        cm.insert(k.into(), v);
                    }
                }
            }
            arr.push(JsonValue::from_obj(cm));
        }
        let mut out = JsonValue::obj();
        out.insert("project_id".into(), JsonValue::Str(pid));
        out.insert("project_revision".into(), JsonValue::Number(proj.revision.max(1) as f64));
        out.insert("count".into(), JsonValue::Number(arr.len() as f64));
        out.insert("cuts".into(), JsonValue::Array(arr));
        if !missing_cut_numbers.is_empty() {
            out.insert(
                "missing_cut_numbers".into(),
                JsonValue::Array(missing_cut_numbers.into_iter().map(|n| JsonValue::Number(n as f64)).collect()),
            );
        }
        if !missing_cut_ids.is_empty() {
            out.insert(
                "missing_cut_ids".into(),
                JsonValue::Array(missing_cut_ids.into_iter().map(JsonValue::Str).collect()),
            );
        }
        return tool_result(JsonValue::from_obj(out), false);
    }

    let idx = match resolve_cut_index(&proj, &sess, args) {
        Ok(i) => i,
        Err(e) => return tool_err(e),
    };
    if let Err(conflict) = check_optimistic_concurrency(
        args,
        "cut",
        &proj.cuts[idx].id,
        proj.cuts[idx].revision,
        proj.cuts[idx].updated_at,
    ) {
        return conflict;
    }
    let mut changed_keys: Vec<&'static str> = Vec::new();
    let now = now_unix_secs();
    match opt_strict_i32(args, "number") {
        Ok(Some(n)) => {
            proj.cuts[idx].number = n;
            changed_keys.push("number");
        }
        Ok(None) => {}
        Err(e) => return tool_err(e),
    }
    if let Some(name) = args.get_str("name") {
        proj.cuts[idx].name = if name.trim().is_empty() {
            format!("Cut {}", proj.cuts[idx].number)
        } else {
            name.trim().to_string()
        };
        changed_keys.push("name");
    }
    if let Some(sn) = args.get_str("scene_number") {
        proj.cuts[idx].scene_number = sn.trim().to_string();
        changed_keys.push("scene_number");
    }
    if let Some(sname) = args.get_str("scene_name") {
        proj.cuts[idx].scene_name = sname.trim().to_string();
        changed_keys.push("scene_name");
    }
    if let Some(sc) = args.get_str("script") {
        proj.cuts[idx].script = sc.to_string();
        changed_keys.push("script");
    }
    if let Some(dl_v) = args.get("dialogue") {
        match encode_dialogue_param(dl_v) {
            Ok(encoded) => {
                proj.cuts[idx].dialogue = encoded;
                changed_keys.push("dialogue");
            }
            Err(e) => return tool_err(e),
        }
    }
    if let Some(sfx) = args.get_str("sound_effects") {
        proj.cuts[idx].sound_effects = sfx.to_string();
        changed_keys.push("sound_effects");
    }
    if let Some(sf_v) = args.get("sfx_files") {
        proj.cuts[idx].sfx_files = SfxFileEntry::parse_array(sf_v);
        changed_keys.push("sfx_files");
    }
    if let Some(rh) = args.get_str("revision_history") {
        proj.cuts[idx].revision_history = rh.to_string();
        changed_keys.push("revision_history");
    }
    if let Some(rev) = args.get_str("append_revision") {
        if !rev.trim().is_empty() {
            proj.cuts[idx].revision_history =
                append_revision_line(&proj.cuts[idx].revision_history, rev, now);
            if !changed_keys.contains(&"revision_history") {
                changed_keys.push("revision_history");
            }
        }
    }
    if let Some(rn) = args.get_str("review_notes") {
        proj.cuts[idx].review_notes = rn.to_string();
        changed_keys.push("review_notes");
    }
    if let Some(rn_add) = args.get_str("append_review_note") {
        if !rn_add.trim().is_empty() {
            proj.cuts[idx].review_notes =
                append_revision_line(&proj.cuts[idx].review_notes, rn_add, now);
            if !changed_keys.contains(&"review_notes") {
                changed_keys.push("review_notes");
            }
        }
    }
    if let Some(cm) = args.get_str("comment") {
        proj.cuts[idx].comment = cm.to_string();
        changed_keys.push("comment");
    }
    if let Some(ad) = args.get_bool("adopted") {
        proj.cuts[idx].adopted = ad;
        changed_keys.push("adopted");
    }

    let cut = if !changed_keys.is_empty() {
        proj.touch_cut(idx, now);
        let updated = proj.cuts[idx].clone();
        if changed_keys.contains(&"number") || changed_keys.contains(&"name") {
            for t in &mut proj.takes {
                if t.cut_id == updated.id {
                    t.cut_number = updated.number;
                    t.cut_name = updated.name.clone();
                }
            }
            proj.cuts.sort_by_key(|c| c.number);
        }
        if let Err(e) = require_project_id(args) {
            return tool_err(e);
        }
        if let Err(e) = st.save_project(&proj) {
            return tool_err(e);
        }
        updated
    } else {
        proj.cuts[idx].clone()
    };

    let mut out = JsonValue::obj();
    out.insert("id".into(), JsonValue::Str(cut.id.clone()));
    if let Some(req_fields) = req_fields {
        for k in req_fields {
            if k == "id" {
                continue;
            }
            if let Some(v) = cut_detail_value(&cut, &k) {
                out.insert(k, v);
            }
        }
    } else if !changed_keys.is_empty() {
        for k in changed_keys {
            if let Some(v) = cut_detail_value(&cut, k) {
                out.insert(k.into(), v);
            }
        }
        out.insert("revision".into(), JsonValue::Number(cut.revision.max(1) as f64));
        out.insert("updated_at".into(), JsonValue::Str(format_unix_iso(cut.updated_at)));
    } else {
        for k in [
            "number",
            "name",
            "scene_number",
            "scene_name",
            "script",
            "dialogue",
            "sound_effects",
            "sfx_files",
            "revision_history",
            "review_notes",
            "comment",
            "adopted",
            "revision",
            "created_at",
            "updated_at",
        ] {
            if let Some(v) = cut_detail_value(&cut, k) {
                out.insert(k.into(), v);
            }
        }
    }
    tool_result(JsonValue::from_obj(out), false)
}

fn tool_asset_prompt(state: &AppState, sid: Option<&str>, args: &JsonValue) -> JsonValue {
    let pid = match resolve_project_id(state, sid, args) {
        Ok(p) => p,
        Err(e) => return tool_err(e),
    };
    let Some(aid) = args.get_str("asset_id").filter(|s| !s.trim().is_empty()) else {
        return tool_err("asset_id is required");
    };
    let st = state.store.lock().unwrap();
    let mut proj = match st.load_project(&pid) {
        Ok(p) => p,
        Err(e) => return tool_err(e),
    };
    let Some(meta) = proj.assets.get_mut(aid) else {
        return tool_err(format!("asset not found: {}", aid));
    };
    let mut updated = false;
    if let Some(p) = args.get_str("prompt") {
        meta.prompt = p.to_string();
        updated = true;
    }
    if let Some(np) = args.get_str("negative_prompt") {
        meta.negative_prompt = np.to_string();
        updated = true;
    }
    let prompt_out = meta.prompt.clone();
    let neg_out = meta.negative_prompt.clone();
    let aid_out = meta.id.clone();
    if updated {
        if let Err(e) = require_project_id(args) {
            return tool_err(e);
        }
        if let Err(e) = st.save_project(&proj) {
            return tool_err(e);
        }
    }
    let mut m = JsonValue::obj();
    m.insert("asset_id".into(), JsonValue::Str(aid_out));
    m.insert("prompt".into(), JsonValue::Str(prompt_out));
    m.insert("negative_prompt".into(), JsonValue::Str(neg_out));
    tool_result(JsonValue::from_obj(m), false)
}

fn tool_delete_cut(state: &AppState, sid: Option<&str>, args: &JsonValue) -> JsonValue {
    let pid = match require_project_id(args) {
        Ok(p) => p,
        Err(e) => return tool_err(e),
    };
    let sess = state.mcp.get_session_clone(sid);
    let (deleted_id, proj_rev) = {
        let st = state.store.lock().unwrap();
        let mut proj = match st.load_project(&pid) {
            Ok(p) => p,
            Err(e) => return tool_err(e),
        };
        let idx = match resolve_cut_index(&proj, &sess, args) {
            Ok(i) => i,
            Err(e) => return tool_err(e),
        };
        let removed = proj.cuts.remove(idx);
        let cid = removed.id.clone();
        proj.sequence_edit.cut_edits.remove(&cid);
        if proj.last_selected_cut_id.as_deref() == Some(cid.as_str()) {
            proj.last_selected_cut_id = proj.cuts.first().map(|c| c.id.clone());
        }
        let rev = proj.record_deleted_cut(removed.id, removed.number, now_unix_secs());
        if let Err(e) = st.save_project(&proj) {
            return tool_err(e);
        }
        (cid, rev)
    };
    state.mcp.update_session(sid, |s| {
        if s.selected_cut_id.as_deref() == Some(deleted_id.as_str()) {
            s.selected_cut_id = None;
        }
    });
    let mut m = JsonValue::obj();
    m.insert("ok".into(), JsonValue::Bool(true));
    m.insert("deleted_cut_id".into(), JsonValue::Str(deleted_id));
    m.insert("project_revision".into(), JsonValue::Number(proj_rev as f64));
    tool_result(JsonValue::from_obj(m), false)
}

fn tool_list_presets(state: &AppState) -> JsonValue {
    let inv = ModelInventory::scan(&state.cfg);
    let mut profiles = Vec::new();
    for (id, desc) in [
        ("fastest", "Express3 (3 steps) / sparse FP8 / INT8-VAE"),
        ("speed", "Express3 (3 steps) / dense FP8 / INT8-VAE (default)"),
        ("balanced", "Turbo4 (4 steps) / dense FP8-HQ / INT8-VAE (previz scale 0.5 when ref video set)"),
        ("quality", "Turbo4 (4 steps; FL2VA uses Turbo8 if installed) / dense FP8-HQ / FP16-VAE (previz scale 0.75 when ref video set)"),
        ("max_quality", "Turbo8 (8 steps) / dense FP8-HQ / FP16-VAE (previz scale 0.75 when ref video set)"),
    ] {
        let mut pm = JsonValue::obj();
        pm.insert("id".into(), JsonValue::Str(id.into()));
        pm.insert("description".into(), JsonValue::Str(desc.into()));
        profiles.push(JsonValue::from_obj(pm));
    }

    let mut m = JsonValue::obj();
    m.insert("system_prompts".into(), system_prompt_presets_json());
    m.insert("auto_profiles".into(), JsonValue::Array(profiles));
    m.insert("models".into(), inv.to_json());
    m.insert(
        "enhance_styles".into(),
        JsonValue::Array(vec![
            JsonValue::Str("h3_enhance".into()),
            JsonValue::Str("h3_structured".into()),
            JsonValue::Str("translate_faithful".into()),
        ]),
    );
    m.insert(
        "audio_modes".into(),
        JsonValue::Array(vec![
            JsonValue::Str("auto".into()),
            JsonValue::Str("dialogue".into()),
            JsonValue::Str("lock".into()),
            JsonValue::Str("silence".into()),
        ]),
    );
    tool_result(JsonValue::from_obj(m), false)
}

fn tool_configure_cut(state: &AppState, sid: Option<&str>, args: &JsonValue) -> JsonValue {
    let pid = match require_project_id(args) {
        Ok(p) => p,
        Err(e) => return tool_err(e),
    };
    let sess = state.mcp.get_session_clone(sid);
    let st = state.store.lock().unwrap();
    let mut proj = match st.load_project(&pid) {
        Ok(p) => p,
        Err(e) => return tool_err(e),
    };
    let idx = match resolve_cut_index(&proj, &sess, args) {
        Ok(i) => i,
        Err(e) => return tool_err(e),
    };
    if let Err(conflict) = check_optimistic_concurrency(
        args,
        "cut",
        &proj.cuts[idx].id,
        proj.cuts[idx].revision,
        proj.cuts[idx].updated_at,
    ) {
        return conflict;
    }
    let mut sm = cut_settings_map(&proj, &proj.cuts[idx]);

    if let Some(w) = args.get_u64("width") {
        let w = ((w as usize) / 32 * 32).clamp(256, 1920);
        sm.insert("width".into(), JsonValue::Number(w as f64));
    }
    if let Some(h) = args.get_u64("height") {
        let h = ((h as usize) / 32 * 32).clamp(256, 1920);
        sm.insert("height".into(), JsonValue::Number(h as f64));
    }
    if args.get("width").is_some() || args.get("height").is_some() {
        let w = sm.get("width").and_then(JsonValue::as_u64).unwrap_or(1280);
        let h = sm.get("height").and_then(JsonValue::as_u64).unwrap_or(704);
        sm.insert("res_preset".into(), JsonValue::Str(format!("{}x{}", w, h)));
    }
    if let Some(dm) = args.get_str("duration_mode") {
        sm.insert("duration_mode".into(), JsonValue::Str(dm.to_string()));
    }
    let cw_mode_eff = args
        .get_str("context_windows")
        .or_else(|| args.get("manual_params").and_then(|m| m.get_str("context_windows")))
        .or_else(|| sm.get("manual_params").and_then(|m| m.get_str("context_windows")))
        .unwrap_or("off");
    let cw_allowed = cw_mode_eff == "on" || cw_mode_eff == "auto";
    let max_frames_cfg = if cw_allowed {
        crate::engine::MAX_CW_FRAMES as u64
    } else {
        crate::engine::MAX_STANDARD_FRAMES as u64
    };
    let max_sec_cfg = if cw_allowed { 66.0 } else { 20.0 };
    if let Some(f) = args.get_u64("frames") {
        sm.insert("frames".into(), JsonValue::Number((f.clamp(5, max_frames_cfg)) as f64));
        if args.get_str("duration_mode").is_none() {
            sm.insert("duration_mode".into(), JsonValue::Str("frames".into()));
        }
    }
    if let Some(sec) = args.get_f64("duration_sec") {
        sm.insert("duration_sec".into(), JsonValue::Number(sec.clamp(0.2, max_sec_cfg)));
        if args.get_str("duration_mode").is_none() {
            sm.insert("duration_mode".into(), JsonValue::Str("seconds".into()));
        }
    }
    if let Some(fps) = args.get_u64("fps") {
        sm.insert("fps".into(), JsonValue::Number((fps.clamp(8, 60)) as f64));
    }
    if let Some(seed) = args.get_u64("seed") {
        sm.insert("seed".into(), JsonValue::Number(seed as f64));
    }
    if let Some(cfg) = args.get_f64("cfg") {
        sm.insert("cfg".into(), JsonValue::Number(cfg.clamp(1.0, 15.0)));
    }
    if let Some(sp_id) = args.get_str("system_prompt_id") {
        sm.insert("system_prompt_id".into(), JsonValue::Str(sp_id.to_string()));
        if args.get("system_prompt").is_none() {
            if let Some(txt) = system_prompt_text_by_id(sp_id) {
                sm.insert("system_prompt".into(), JsonValue::Str(txt));
            }
        }
    }
    if let Some(sp) = args.get_str("system_prompt") {
        sm.insert("system_prompt".into(), JsonValue::Str(sp.to_string()));
    }
    let mut prompt_changed = false;
    if let Some(p) = args.get_str("prompt") {
        sm.insert("prompt".into(), JsonValue::Str(p.to_string()));
        prompt_changed = true;
    }
    if let Some(np) = args.get_str("negative_prompt") {
        sm.insert("negative_prompt".into(), JsonValue::Str(np.to_string()));
        prompt_changed = true;
    }
    if prompt_changed && args.get("enhanced_prompt").is_none() {
        sm.insert("enhanced_prompt".into(), JsonValue::Null);
        sm.insert("enhanced_negative_prompt".into(), JsonValue::Null);
    }
    if let Some(ae) = args.get_bool("auto_enhance") {
        sm.insert("auto_enhance".into(), JsonValue::Bool(ae));
    }
    if let Some(es) = args.get_str("enhance_style") {
        sm.insert("enhance_style".into(), JsonValue::Str(es.to_string()));
    }
    if let Some(ep) = args.get("enhanced_prompt") {
        sm.insert("enhanced_prompt".into(), ep.clone());
    }
    if let Some(enp) = args.get("enhanced_negative_prompt") {
        sm.insert("enhanced_negative_prompt".into(), enp.clone());
    }
    if let Some(am) = args.get_str("audio_mode") {
        sm.insert("audio_mode".into(), JsonValue::Str(am.to_string()));
    }
    if let Some(pr) = args.get_str("priority") {
        sm.insert("priority".into(), JsonValue::Str(pr.to_string()));
    }

    // Optionally seed manual_params from auto resolution before applying manual overrides
    let next_pmode = args.get_str("param_mode");
    let seed_from_auto = args.get_bool("seed_manual_from_auto").unwrap_or(false)
        || (next_pmode == Some("manual")
            && sm.get("param_mode").and_then(JsonValue::as_str).unwrap_or("auto") == "auto");
    if seed_from_auto {
        let mut auto_probe = sm.clone();
        auto_probe.insert("param_mode".into(), JsonValue::Str("auto".into()));
        let auto_val = JsonValue::from_obj(auto_probe);
        if let Some(plan_j) = preview_plan_for_settings(state, &st, &proj, &proj.cuts[idx], &auto_val) {
            if let Some(auto_mp) = plan_j.get("manual_params") {
                sm.insert("manual_params".into(), auto_mp.clone());
            }
        }
    }
    if let Some(pm) = next_pmode {
        sm.insert("param_mode".into(), JsonValue::Str(pm.to_string()));
    }
    if let Some(JsonValue::Object(mp_patch)) = args.get("manual_params") {
        let mut cur_mp = match sm.get("manual_params") {
            Some(JsonValue::Object(o)) => o.clone(),
            _ => JsonValue::obj(),
        };
        for (k, v) in mp_patch {
            cur_mp.insert(k.clone(), v.clone());
        }
        sm.insert("manual_params".into(), JsonValue::from_obj(cur_mp));
    }
    apply_top_level_model_lora_args(&mut sm, args);

    let settings_val = JsonValue::from_obj(sm);
    proj.cuts[idx].settings = Some(settings_val.clone());
    proj.touch_cut(idx, now_unix_secs());
    let cut_clone = proj.cuts[idx].clone();
    if let Err(e) = st.save_project(&proj) {
        return tool_err(e);
    }
    let plan = preview_plan_for_settings(state, &st, &proj, &cut_clone, &settings_val);

    let mut m = JsonValue::obj();
    m.insert("project_id".into(), JsonValue::Str(pid));
    m.insert("cut".into(), compact_cut_summary_json(&proj, &cut_clone, sess.selected_cut_id.as_deref(), None));
    m.insert("settings".into(), settings_val);
    m.insert("resolved_plan".into(), plan.unwrap_or(JsonValue::Null));
    tool_result(JsonValue::from_obj(m), false)
}

fn apply_top_level_model_lora_args(sm: &mut BTreeMap<String, JsonValue>, args: &JsonValue) {
    let has_any = args.get("model").is_some()
        || args.get("lora").is_some()
        || args.get("lora_strength").is_some()
        || args.get("lora_mode").is_some()
        || args.get("extra_lora").is_some()
        || args.get("extra_lora_strength").is_some()
        || args.get("extra_lora_mode").is_some()
        || args.get("extra_loras").is_some()
        || args.get("context_windows").is_some()
        || args.get("cw_length").is_some()
        || args.get("cw_overlap").is_some()
        || args.get("cw_carry").is_some()
        || args.get("cw_seq_steps").is_some()
        || args.get("cw_prompts").is_some()
        || args.get("guide_video_take_id").is_some()
        || args.get("guide_video_frames").is_some();
    if !has_any {
        return;
    }
    let mut cur_mp = match sm.get("manual_params") {
        Some(JsonValue::Object(o)) => o.clone(),
        _ => JsonValue::obj(),
    };
    if let Some(v) = args.get("model") {
        if v.is_null() {
            cur_mp.insert("model".into(), JsonValue::Str("auto".into()));
        } else if let Some(s) = v.as_str() {
            let trimmed = s.trim();
            cur_mp.insert(
                "model".into(),
                JsonValue::Str(if trimmed.is_empty() { "auto".into() } else { trimmed.to_string() }),
            );
        }
    }
    if let Some(v) = args.get("lora") {
        if v.is_null() {
            cur_mp.insert("lora".into(), JsonValue::Str("auto".into()));
        } else if let Some(s) = v.as_str() {
            let trimmed = s.trim();
            cur_mp.insert(
                "lora".into(),
                JsonValue::Str(if trimmed.is_empty() { "auto".into() } else { trimmed.to_string() }),
            );
        }
    }
    if let Some(st) = args.get_f64("lora_strength") {
        if st.is_finite() {
            cur_mp.insert("lora_strength".into(), JsonValue::Number(st.clamp(0.0, 3.0)));
        }
    }
    if let Some(md) = args.get_str("lora_mode") {
        if matches!(md, "comfy" | "bypass" | "merge") {
            cur_mp.insert("lora_mode".into(), JsonValue::Str(md.to_string()));
        }
    }
    if let Some(v) = args.get("extra_lora") {
        if v.is_null() {
            cur_mp.insert("extra_lora".into(), JsonValue::Str("none".into()));
        } else if let Some(s) = v.as_str() {
            let trimmed = s.trim();
            cur_mp.insert(
                "extra_lora".into(),
                JsonValue::Str(if trimmed.is_empty() { "none".into() } else { trimmed.to_string() }),
            );
        }
    }
    if let Some(st) = args.get_f64("extra_lora_strength") {
        if st.is_finite() {
            cur_mp.insert("extra_lora_strength".into(), JsonValue::Number(st.clamp(0.0, 3.0)));
        }
    }
    if let Some(md) = args.get_str("extra_lora_mode") {
        if matches!(md, "comfy" | "bypass" | "merge") {
            cur_mp.insert("extra_lora_mode".into(), JsonValue::Str(md.to_string()));
        }
    }
    if let Some(v) = args.get("extra_loras") {
        if v.is_null() {
            cur_mp.insert("extra_loras".into(), JsonValue::Array(Vec::new()));
        } else if v.as_array().is_some() {
            cur_mp.insert("extra_loras".into(), v.clone());
        }
    }
    if let Some(cw) = args.get_str("context_windows") {
        let mode = cw.trim().to_ascii_lowercase();
        if matches!(mode.as_str(), "off" | "auto" | "on") {
            cur_mp.insert("context_windows".into(), JsonValue::Str(mode));
        }
    }
    if let Some(n) = args.get_u64("cw_length") {
        cur_mp.insert("cw_length".into(), JsonValue::Number(n.clamp(22, 362) as f64));
    }
    if let Some(n) = args.get_u64("cw_overlap") {
        cur_mp.insert("cw_overlap".into(), JsonValue::Number(n.clamp(5, 345) as f64));
    }
    if let Some(n) = args.get_u64("cw_carry") {
        cur_mp.insert("cw_carry".into(), JsonValue::Number(n.clamp(5, 345) as f64));
    }
    if let Some(v) = args.get("cw_seq_steps") {
        if v.is_null() {
            cur_mp.remove("cw_seq_steps");
        } else if let Some(n) = v.as_u64() {
            cur_mp.insert("cw_seq_steps".into(), JsonValue::Number(n as f64));
        }
    }
    if let Some(v) = args.get("cw_prompts") {
        if v.is_null() {
            cur_mp.remove("cw_prompts");
        } else if v.as_array().is_some() {
            cur_mp.insert("cw_prompts".into(), v.clone());
        }
    }
    if let Some(v) = args.get("cw_windows") {
        if v.is_null() {
            cur_mp.remove("cw_windows");
        } else if v.as_array().is_some() {
            cur_mp.insert("cw_windows".into(), v.clone());
        }
    }
    if let Some(v) = args.get("guide_video_take_id") {
        if v.is_null() || v.as_str().map(str::trim).unwrap_or("").is_empty() {
            cur_mp.remove("guide_video_take_id");
        } else if let Some(s) = v.as_str() {
            cur_mp.insert("guide_video_take_id".into(), JsonValue::Str(s.trim().to_string()));
        }
    }
    if let Some(n) = args.get_u64("guide_video_frames") {
        cur_mp.insert("guide_video_frames".into(), JsonValue::Number(n.clamp(5, 107) as f64));
    }
    sm.insert("manual_params".into(), JsonValue::from_obj(cur_mp));
}

fn ingest_material_items(
    st: &ProjectStore,
    proj: &mut ProjectData,
    kind: &str,
    args: &JsonValue,
) -> Result<Vec<String>, String> {
    let mut ids = Vec::new();
    if let Some(aid) = args.get_str("asset_id").filter(|s| !s.trim().is_empty()) {
        if !proj.assets.contains_key(aid) {
            return Err(format!("asset_id not found: {}", aid));
        }
        ids.push(aid.to_string());
    }
    if let Some(arr) = args.get("asset_ids").and_then(JsonValue::as_array) {
        for v in arr {
            if let Some(aid) = v.as_str().filter(|s| !s.trim().is_empty()) {
                if !proj.assets.contains_key(aid) {
                    return Err(format!("asset_id not found: {}", aid));
                }
                ids.push(aid.to_string());
            }
        }
    }
    let mut paths: Vec<String> = Vec::new();
    if let Some(fp) = args.get_str("file_path").filter(|s| !s.trim().is_empty()) {
        paths.push(fp.to_string());
    }
    if let Some(arr) = args.get("file_paths").and_then(JsonValue::as_array) {
        for v in arr {
            if let Some(fp) = v.as_str().filter(|s| !s.trim().is_empty()) {
                paths.push(fp.to_string());
            }
        }
    }
    for fp in paths {
        let p = Path::new(&fp);
        let bytes = fs::read(p).map_err(|e| format!("Failed to read file {}: {}", fp, e))?;
        let fname = p
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or("upload.bin");
        let (meta, _) = st.store_asset(proj, kind, fname, &bytes)?;
        ids.push(meta.id);
    }
    if let Some(b64) = args.get_str("data_base64").filter(|s| !s.trim().is_empty()) {
        let bytes = enhancer::base64_decode(b64)?;
        let fname = args.get_str("filename").unwrap_or("upload.bin");
        let (meta, _) = st.store_asset(proj, kind, fname, &bytes)?;
        ids.push(meta.id);
    }
    Ok(ids)
}

fn find_latest_done_take_for_cut(proj: &ProjectData, cut: &CutRecord) -> Option<TakeRecord> {
    if let Some(ref aid) = cut.active_take_id {
        if let Some(t) = proj
            .takes
            .iter()
            .find(|t| &t.id == aid && t.status == "done" && (t.video_preview.is_some() || t.video_master.is_some()))
        {
            return Some(t.clone());
        }
    }
    proj.takes
        .iter()
        .rev()
        .find(|t| {
            (t.cut_id == cut.id || t.cut_number == cut.number)
                && t.status == "done"
                && (t.video_preview.is_some() || t.video_master.is_some())
        })
        .cloned()
}

fn compute_cut_aligned_frames(sm: &BTreeMap<String, JsonValue>) -> usize {
    let fps = sm
        .get("fps")
        .and_then(JsonValue::as_u64)
        .unwrap_or(24)
        .clamp(8, 60) as usize;
    let max_frames = sm
        .get("manual_params")
        .map(crate::engine::max_frames_for_manual_params)
        .unwrap_or(crate::engine::MAX_STANDARD_FRAMES);
    let max_sec = if max_frames > crate::engine::MAX_STANDARD_FRAMES { 66.0 } else { 20.0 };
    let dmode = sm
        .get("duration_mode")
        .and_then(JsonValue::as_str)
        .unwrap_or("frames");
    let raw = if dmode == "seconds" {
        let sec = sm
            .get("duration_sec")
            .and_then(JsonValue::as_f64)
            .unwrap_or(5.0)
            .clamp(0.2, max_sec);
        (sec * fps as f64).round().max(5.0) as usize
    } else {
        sm.get("frames")
            .and_then(JsonValue::as_u64)
            .unwrap_or(124)
            .clamp(5, max_frames as u64) as usize
    };
    align_h3_frames(raw).min(max_frames)
}

fn tool_set_cut_materials(state: &AppState, sid: Option<&str>, args: &JsonValue) -> JsonValue {
    let Some(slot) = args.get_str("slot") else {
        return tool_err("slot is required (first_key | last_key | keys | ref_images | ref_videos | audio)");
    };
    let action = args.get_str("action").unwrap_or("set");
    let pid = match require_project_id(args) {
        Ok(p) => p,
        Err(e) => return tool_err(e),
    };
    let sess = state.mcp.get_session_clone(sid);

    // Handle frame extraction actions outside the store lock during ffmpeg execution
    if matches!(
        action,
        "extract_prev_cut_last" | "extract_next_cut_first" | "extract_from_take"
    ) {
        if slot != "first_key" && slot != "last_key" {
            return tool_err("Frame extraction actions are only supported for first_key or last_key");
        }
        let (src_video, source_cut_id, source_cut_number, source_take_id, extract_mode) = {
            let st = state.store.lock().unwrap();
            let proj = match st.load_project(&pid) {
                Ok(p) => p,
                Err(e) => return tool_err(e),
            };
            let cidx = match resolve_cut_index(&proj, &sess, args) {
                Ok(i) => i,
                Err(e) => return tool_err(e),
            };
            let cur_cut = &proj.cuts[cidx];
            let target_take = match action {
                "extract_prev_cut_last" => {
                    let mut prev_cuts: Vec<&CutRecord> = proj
                        .cuts
                        .iter()
                        .filter(|c| c.number < cur_cut.number)
                        .collect();
                    prev_cuts.sort_by_key(|c| std::cmp::Reverse(c.number));
                    let found = prev_cuts
                        .into_iter()
                        .find_map(|c| find_latest_done_take_for_cut(&proj, c));
                    match found {
                        Some(t) => t,
                        None => return tool_err("No completed take found in any previous cut"),
                    }
                }
                "extract_next_cut_first" => {
                    let mut next_cuts: Vec<&CutRecord> = proj
                        .cuts
                        .iter()
                        .filter(|c| c.number > cur_cut.number)
                        .collect();
                    next_cuts.sort_by_key(|c| c.number);
                    let found = next_cuts
                        .into_iter()
                        .find_map(|c| find_latest_done_take_for_cut(&proj, c));
                    match found {
                        Some(t) => t,
                        None => return tool_err("No completed take found in any following cut"),
                    }
                }
                _ => {
                    let Some(tid) = args.get_str("source_take_id").filter(|s| !s.trim().is_empty()) else {
                        return tool_err("source_take_id is required for action='extract_from_take'");
                    };
                    match proj.takes.iter().find(|t| t.id == tid) {
                        Some(t) => t.clone(),
                        None => return tool_err(format!("Take not found: {}", tid)),
                    }
                }
            };
            let odir = match st.outputs_dir(&proj.id) {
                Ok(d) => d,
                Err(e) => return tool_err(e),
            };
            let vp = target_take
                .video_master
                .as_ref()
                .map(|n| odir.join(n))
                .filter(|p| p.is_file())
                .or_else(|| {
                    target_take
                        .video_preview
                        .as_ref()
                        .map(|n| odir.join(n))
                        .filter(|p| p.is_file())
                });
            let Some(vpath) = vp else {
                return tool_err("Source take video file not found");
            };
            let emode = match action {
                "extract_prev_cut_last" => "last".to_string(),
                "extract_next_cut_first" => "first".to_string(),
                _ => args.get_str("extract_mode").unwrap_or("last").to_string(),
            };
            (
                vpath,
                target_take.cut_id.clone(),
                target_take.cut_number,
                target_take.id.clone(),
                emode,
            )
        };

        let extracted = match media::extract_frame_png(
            &state.cfg,
            &src_video,
            &extract_mode,
            args.get_f64("time_sec"),
            args.get_u64("frame_idx"),
        ) {
            Ok(x) => x,
            Err(e) => return tool_err(e),
        };
        let orig_name = if extract_mode == "first" {
            format!("cut{}_first.png", source_cut_number)
        } else if extracted.is_last_frame {
            format!("cut{}_last.png", source_cut_number)
        } else {
            format!("cut{}_{:.2}s.png", source_cut_number, extracted.point_sec)
        };

        let st = state.store.lock().unwrap();
        let mut proj = match st.load_project(&pid) {
            Ok(p) => p,
            Err(e) => return tool_err(e),
        };
        let cidx = match resolve_cut_index(&proj, &sess, args) {
            Ok(i) => i,
            Err(e) => return tool_err(e),
        };
        if let Err(conflict) = check_optimistic_concurrency(
            args,
            "cut",
            &proj.cuts[cidx].id,
            proj.cuts[cidx].revision,
            proj.cuts[cidx].updated_at,
        ) {
            return conflict;
        }
        let (asset, _) = match st.store_asset(&mut proj, "extracted_frame", &orig_name, &extracted.png_bytes) {
            Ok(a) => a,
            Err(e) => return tool_err(e),
        };
        let link = CutLinkSource {
            source_cut_id,
            source_cut_number,
            source_take_id,
            point_sec: extracted.point_sec,
            point_frame: extracted.point_frame,
            is_last_frame: extracted.is_last_frame,
        };
        let mut sm = cut_settings_map(&proj, &proj.cuts[cidx]);
        let mut assets = sm.get("assets").map(TakeAssets::from_json).unwrap_or_default();
        if slot == "first_key" {
            assets.first_key = Some(asset.id.clone());
            sm.insert("link_source".into(), link.to_json());
            proj.cuts[cidx].link_source = Some(link.clone());
        } else {
            assets.last_key = Some(asset.id.clone());
            sm.insert("last_key_link_source".into(), link.to_json());
        }
        sm.insert("assets".into(), assets.to_json());
        sm.insert("enhanced_prompt".into(), JsonValue::Null);
        sm.insert("enhanced_negative_prompt".into(), JsonValue::Null);
        let settings_val = JsonValue::from_obj(sm);
        proj.cuts[cidx].settings = Some(settings_val.clone());
        proj.touch_cut(cidx, now_unix_secs());
        let cut_clone = proj.cuts[cidx].clone();
        if let Err(e) = st.save_project(&proj) {
            return tool_err(e);
        }
        let plan = preview_plan_for_settings(state, &st, &proj, &cut_clone, &settings_val);
        let mut m = JsonValue::obj();
        m.insert("asset".into(), asset.to_json());
        m.insert("link_source".into(), link.to_json());
        m.insert("assets".into(), assets.to_json());
        m.insert("revision".into(), JsonValue::Number(cut_clone.revision.max(1) as f64));
        m.insert("updated_at".into(), JsonValue::Str(format_unix_iso(cut_clone.updated_at)));
        m.insert("resolved_plan".into(), plan.unwrap_or(JsonValue::Null));
        return tool_result(JsonValue::from_obj(m), false);
    }

    let kind = match slot {
        "first_key" | "last_key" | "keys" => "keyframe",
        "ref_images" => "ref_image",
        "ref_videos" => "ref_video",
        "audio" => "audio",
        _ => return tool_err(format!("Unsupported slot: {}", slot)),
    };

    let st = state.store.lock().unwrap();
    let mut proj = match st.load_project(&pid) {
        Ok(p) => p,
        Err(e) => return tool_err(e),
    };
    let cidx = match resolve_cut_index(&proj, &sess, args) {
        Ok(i) => i,
        Err(e) => return tool_err(e),
    };
    if let Err(conflict) = check_optimistic_concurrency(
        args,
        "cut",
        &proj.cuts[cidx].id,
        proj.cuts[cidx].revision,
        proj.cuts[cidx].updated_at,
    ) {
        return conflict;
    }
    let mut sm = cut_settings_map(&proj, &proj.cuts[cidx]);
    let aligned_frames = compute_cut_aligned_frames(&sm);
    let last_frame_idx = aligned_frames.saturating_sub(1);
    let mut assets = sm.get("assets").map(TakeAssets::from_json).unwrap_or_default();

    if action == "enable" || action == "disable" {
        if slot == "audio" {
            return tool_err("enable/disable is supported for first_key, last_key, keys, ref_images, and ref_videos (for audio use audio_mode)");
        }
        let disable = action == "disable";
        let mut dm = match sm.get("disabled_materials") {
            Some(JsonValue::Object(o)) => o.clone(),
            _ => JsonValue::obj(),
        };
        let read_usize_set = |key: &str| -> std::collections::BTreeSet<usize> {
            dm.get(key)
                .and_then(JsonValue::as_array)
                .map(|arr| {
                    arr.iter()
                        .filter_map(JsonValue::as_i64)
                        .filter(|&n| n >= 0)
                        .map(|n| n as usize)
                        .collect()
                })
                .unwrap_or_default()
        };
        let to_num_arr = |set: &std::collections::BTreeSet<usize>| -> JsonValue {
            JsonValue::Array(set.iter().map(|&n| JsonValue::Number(n as f64)).collect())
        };

        match slot {
            "first_key" => {
                if assets.first_key.is_none() {
                    return tool_err("No first_key attached on this cut");
                }
                dm.insert("first_key".into(), JsonValue::Bool(disable));
            }
            "last_key" => {
                if assets.last_key.is_none() {
                    return tool_err("No last_key attached on this cut");
                }
                dm.insert("last_key".into(), JsonValue::Bool(disable));
            }
            "keys" => {
                let mut targets: Vec<usize> = Vec::new();
                if let Some(f) = args.get_i64("frame_idx") {
                    if f < 0 {
                        return tool_err(format!("frame_idx must be >= 0 (got {})", f));
                    }
                    targets.push(f as usize);
                }
                if let Some(arr) = args.get("indices").and_then(JsonValue::as_array) {
                    for v in arr {
                        if let Some(n) = v.as_i64() {
                            if n < 0 {
                                return tool_err(format!("frame_idx must be >= 0 (got {})", n));
                            }
                            targets.push(n as usize);
                        }
                    }
                }
                let mut aid_filter: std::collections::HashSet<String> = std::collections::HashSet::new();
                if let Some(aid) = args.get_str("asset_id").filter(|s| !s.is_empty()) {
                    aid_filter.insert(aid.to_string());
                }
                if let Some(arr) = args.get("asset_ids").and_then(JsonValue::as_array) {
                    for v in arr {
                        if let Some(aid) = v.as_str().filter(|s| !s.is_empty()) {
                            aid_filter.insert(aid.to_string());
                        }
                    }
                }
                if !aid_filter.is_empty() {
                    for k in &assets.keys {
                        if aid_filter.contains(&k.asset) {
                            targets.push(k.frame_idx);
                        }
                    }
                }
                if targets.is_empty() {
                    targets = assets.keys.iter().map(|k| k.frame_idx).collect();
                }
                let existing: std::collections::HashSet<usize> =
                    assets.keys.iter().map(|k| k.frame_idx).collect();
                let mut dis = read_usize_set("keys");
                for f in targets {
                    if !existing.contains(&f) {
                        return tool_err(format!("No keyframe attached at frame_idx={}", f));
                    }
                    if disable {
                        dis.insert(f);
                    } else {
                        dis.remove(&f);
                    }
                }
                dm.insert("keys".into(), to_num_arr(&dis));
            }
            "ref_images" | "ref_videos" => {
                let list = if slot == "ref_images" {
                    &assets.ref_images
                } else {
                    &assets.ref_videos
                };
                let mut targets: Vec<usize> = Vec::new();
                if let Some(idx) = args.get_i64("index") {
                    if idx < 0 || (idx as usize) >= list.len() {
                        return tool_err(format!(
                            "index {} out of range for {} (len={})",
                            idx,
                            slot,
                            list.len()
                        ));
                    }
                    targets.push(idx as usize);
                }
                if let Some(arr) = args.get("indices").and_then(JsonValue::as_array) {
                    for v in arr {
                        if let Some(idx) = v.as_i64() {
                            if idx < 0 || (idx as usize) >= list.len() {
                                return tool_err(format!(
                                    "index {} out of range for {} (len={})",
                                    idx,
                                    slot,
                                    list.len()
                                ));
                            }
                            targets.push(idx as usize);
                        }
                    }
                }
                let mut aid_filter: std::collections::HashSet<String> = std::collections::HashSet::new();
                if let Some(aid) = args.get_str("asset_id").filter(|s| !s.is_empty()) {
                    aid_filter.insert(aid.to_string());
                }
                if let Some(arr) = args.get("asset_ids").and_then(JsonValue::as_array) {
                    for v in arr {
                        if let Some(aid) = v.as_str().filter(|s| !s.is_empty()) {
                            aid_filter.insert(aid.to_string());
                        }
                    }
                }
                if !aid_filter.is_empty() {
                    for (i, aid) in list.iter().enumerate() {
                        if aid_filter.contains(aid) {
                            targets.push(i);
                        }
                    }
                }
                if targets.is_empty() {
                    targets = (0..list.len()).collect();
                }
                let mut dis = read_usize_set(slot);
                for i in targets {
                    if disable {
                        dis.insert(i);
                    } else {
                        dis.remove(&i);
                    }
                }
                dm.insert(slot.into(), to_num_arr(&dis));
            }
            _ => {}
        }

        let dm_val = JsonValue::from_obj(dm);
        sm.insert("disabled_materials".into(), dm_val.clone());
        sm.insert("enhanced_prompt".into(), JsonValue::Null);
        sm.insert("enhanced_negative_prompt".into(), JsonValue::Null);
        let settings_val = JsonValue::from_obj(sm);
        proj.cuts[cidx].settings = Some(settings_val.clone());
        proj.touch_cut(cidx, now_unix_secs());
        let cut_clone = proj.cuts[cidx].clone();
        if let Err(e) = st.save_project(&proj) {
            return tool_err(e);
        }
        let plan = preview_plan_for_settings(state, &st, &proj, &cut_clone, &settings_val);
        let active_assets = filter_disabled_assets(&assets, Some(&dm_val));
        let mut m = JsonValue::obj();
        m.insert("project_id".into(), JsonValue::Str(pid));
        m.insert("cut_id".into(), JsonValue::Str(cut_clone.id));
        m.insert("revision".into(), JsonValue::Number(cut_clone.revision.max(1) as f64));
        m.insert("updated_at".into(), JsonValue::Str(format_unix_iso(cut_clone.updated_at)));
        m.insert("aligned_frames".into(), JsonValue::Number(aligned_frames as f64));
        m.insert("assets".into(), assets.to_json());
        m.insert("active_assets".into(), active_assets.to_json());
        m.insert("disabled_materials".into(), dm_val);
        m.insert("resolved_plan".into(), plan.unwrap_or(JsonValue::Null));
        return tool_result(JsonValue::from_obj(m), false);
    }

    if slot == "keys" {
        if action == "clear" {
            if let Some(f_raw) = args.get_i64("frame_idx") {
                if f_raw < 0 {
                    return tool_err(format!("frame_idx must be >= 0 (got {})", f_raw));
                }
                let f_idx = f_raw as usize;
                assets.keys.retain(|k| k.frame_idx != f_idx);
                if f_idx == 0 {
                    assets.first_key = None;
                    sm.insert("link_source".into(), JsonValue::Null);
                    proj.cuts[cidx].link_source = None;
                }
                if f_idx == last_frame_idx {
                    assets.last_key = None;
                    sm.insert("last_key_link_source".into(), JsonValue::Null);
                }
            } else {
                assets.keys.clear();
                assets.first_key = None;
                assets.last_key = None;
                sm.insert("link_source".into(), JsonValue::Null);
                sm.insert("last_key_link_source".into(), JsonValue::Null);
                proj.cuts[cidx].link_source = None;
            }
        } else if action == "set" || action == "add" {
            let mut incoming: Vec<KeyframeEntry> = Vec::new();
            let mut seen_in_batch: std::collections::HashSet<usize> = std::collections::HashSet::new();

            if let Some(arr) = args.get("keys").and_then(JsonValue::as_array) {
                if arr.is_empty() && action == "add" {
                    return tool_err("keys array must not be empty for action='add'");
                }
                for item in arr {
                    let Some(f_raw) = item.get_i64("frame_idx") else {
                        return tool_err("Each entry in keys requires integer frame_idx (0-based)");
                    };
                    if f_raw < 0 || (f_raw as usize) >= aligned_frames {
                        return tool_err(format!(
                            "frame_idx {} exceeds this cut's aligned length {} frames (valid: 0..{})",
                            f_raw, aligned_frames, last_frame_idx
                        ));
                    }
                    let f_idx = f_raw as usize;
                    if !seen_in_batch.insert(f_idx) {
                        return tool_err(format!(
                            "Duplicate frame_idx {} in keys (only one keyframe per frame_idx is allowed)",
                            f_idx
                        ));
                    }
                    let strength = item
                        .get_f64("strength")
                        .filter(|x| x.is_finite())
                        .unwrap_or(1.0)
                        .clamp(0.0, 2.0);
                    let ids = match ingest_material_items(&st, &mut proj, "keyframe", item) {
                        Ok(v) => v,
                        Err(e) => return tool_err(e),
                    };
                    let Some(aid) = ids.into_iter().next() else {
                        return tool_err(format!(
                            "Key entry at frame_idx {} requires file_path, asset_id, or data_base64",
                            f_idx
                        ));
                    };
                    incoming.push(KeyframeEntry {
                        asset: aid,
                        frame_idx: f_idx,
                        strength,
                    });
                }
            } else {
                let Some(f_raw) = args.get_i64("frame_idx") else {
                    return tool_err(
                        "Provide frame_idx (with file_path/asset_id/data_base64) or keys=[{frame_idx, file_path|asset_id, strength?}]",
                    );
                };
                if f_raw < 0 || (f_raw as usize) >= aligned_frames {
                    return tool_err(format!(
                        "frame_idx {} exceeds this cut's aligned length {} frames (valid: 0..{})",
                        f_raw, aligned_frames, last_frame_idx
                    ));
                }
                let f_idx = f_raw as usize;
                let strength = args
                    .get_f64("strength")
                    .filter(|x| x.is_finite())
                    .unwrap_or(1.0)
                    .clamp(0.0, 2.0);
                let ids = match ingest_material_items(&st, &mut proj, "keyframe", args) {
                    Ok(v) => v,
                    Err(e) => return tool_err(e),
                };
                let Some(aid) = ids.into_iter().next() else {
                    return tool_err("Provide file_path, asset_id, or data_base64 for the keyframe");
                };
                incoming.push(KeyframeEntry {
                    asset: aid,
                    frame_idx: f_idx,
                    strength,
                });
            }

            if action == "set" {
                assets.keys.clear();
                assets.first_key = None;
                assets.last_key = None;
                sm.insert("link_source".into(), JsonValue::Null);
                sm.insert("last_key_link_source".into(), JsonValue::Null);
                proj.cuts[cidx].link_source = None;
            }
            for entry in incoming {
                // Prevent two keys on the exact same frame_idx (does NOT affect ref_images)
                assets.keys.retain(|k| k.frame_idx != entry.frame_idx);
                if entry.frame_idx == 0 {
                    assets.first_key = None;
                    sm.insert("link_source".into(), JsonValue::Null);
                    proj.cuts[cidx].link_source = None;
                }
                if entry.frame_idx == last_frame_idx {
                    assets.last_key = None;
                    sm.insert("last_key_link_source".into(), JsonValue::Null);
                }
                assets.keys.push(entry);
            }
            assets.keys.sort_by_key(|k| k.frame_idx);
        } else {
            return tool_err(format!("Unsupported action '{}' for slot 'keys' (use set | add | clear)", action));
        }
    } else if action == "clear" {
        match slot {
            "first_key" => {
                assets.first_key = None;
                sm.insert("link_source".into(), JsonValue::Null);
                proj.cuts[cidx].link_source = None;
            }
            "last_key" => {
                assets.last_key = None;
                sm.insert("last_key_link_source".into(), JsonValue::Null);
            }
            "ref_images" => assets.ref_images.clear(),
            "ref_videos" => assets.ref_videos.clear(),
            "audio" => assets.audio = None,
            _ => {}
        }
    } else {
        let new_ids = match ingest_material_items(&st, &mut proj, kind, args) {
            Ok(v) => v,
            Err(e) => return tool_err(e),
        };
        if new_ids.is_empty() && !(slot == "audio" && args.get_str("audio_mode").is_some()) {
            return tool_err("Provide file_path, file_paths, asset_id, asset_ids, or data_base64");
        }
        match slot {
            "first_key" => {
                if let Some(id) = new_ids.into_iter().next() {
                    assets.keys.retain(|k| k.frame_idx != 0);
                    assets.first_key = Some(id);
                    sm.insert("link_source".into(), JsonValue::Null);
                    proj.cuts[cidx].link_source = None;
                }
            }
            "last_key" => {
                if let Some(id) = new_ids.into_iter().next() {
                    assets.keys.retain(|k| k.frame_idx != last_frame_idx);
                    assets.last_key = Some(id);
                    sm.insert("last_key_link_source".into(), JsonValue::Null);
                }
            }
            "ref_images" => {
                if action != "add" {
                    assets.ref_images.clear();
                }
                for id in new_ids {
                    if assets.ref_images.len() < 9 {
                        assets.ref_images.push(id);
                    }
                }
            }
            "ref_videos" => {
                if action != "add" {
                    assets.ref_videos.clear();
                }
                for id in new_ids {
                    if assets.ref_videos.len() < 3 {
                        assets.ref_videos.push(id);
                    }
                }
            }
            "audio" => {
                if let Some(id) = new_ids.into_iter().next() {
                    assets.audio = Some(id);
                }
            }
            _ => {}
        }
    }

    if slot == "audio" {
        if let Some(am) = args.get_str("audio_mode") {
            sm.insert("audio_mode".into(), JsonValue::Str(am.to_string()));
        }
    }
    sm.insert("assets".into(), assets.to_json());
    // Newly uploaded / updated materials in this slot default to enabled (checked)
    if let Some(JsonValue::Object(mut dm)) = sm.get("disabled_materials").cloned() {
        match slot {
            "first_key" => {
                dm.insert("first_key".into(), JsonValue::Bool(false));
            }
            "last_key" => {
                dm.insert("last_key".into(), JsonValue::Bool(false));
            }
            "keys" => {
                dm.insert("keys".into(), JsonValue::Array(Vec::new()));
                if action == "set" || action == "clear" {
                    dm.insert("first_key".into(), JsonValue::Bool(false));
                    dm.insert("last_key".into(), JsonValue::Bool(false));
                }
            }
            "ref_images" if action != "add" => {
                dm.insert("ref_images".into(), JsonValue::Array(Vec::new()));
            }
            "ref_videos" if action != "add" => {
                dm.insert("ref_videos".into(), JsonValue::Array(Vec::new()));
            }
            _ => {}
        }
        sm.insert("disabled_materials".into(), JsonValue::from_obj(dm));
    }
    sm.insert("enhanced_prompt".into(), JsonValue::Null);
    sm.insert("enhanced_negative_prompt".into(), JsonValue::Null);
    let settings_val = JsonValue::from_obj(sm);
    proj.cuts[cidx].settings = Some(settings_val.clone());
    proj.touch_cut(cidx, now_unix_secs());
    let cut_clone = proj.cuts[cidx].clone();
    if let Err(e) = st.save_project(&proj) {
        return tool_err(e);
    }
    let plan = preview_plan_for_settings(state, &st, &proj, &cut_clone, &settings_val);

    let mut m = JsonValue::obj();
    m.insert("project_id".into(), JsonValue::Str(pid));
    m.insert("cut_id".into(), JsonValue::Str(cut_clone.id));
    m.insert("revision".into(), JsonValue::Number(cut_clone.revision.max(1) as f64));
    m.insert("updated_at".into(), JsonValue::Str(format_unix_iso(cut_clone.updated_at)));
    m.insert("aligned_frames".into(), JsonValue::Number(aligned_frames as f64));
    m.insert("assets".into(), assets.to_json());
    m.insert("resolved_plan".into(), plan.unwrap_or(JsonValue::Null));
    tool_result(JsonValue::from_obj(m), false)
}

fn tool_generate_video_inner(
    state: &AppState,
    sid: Option<&str>,
    args: &JsonValue,
    mut sse_ctx: Option<(&mut SseStream<'_>, Option<&JsonValue>)>,
) -> JsonValue {
    let pid = match require_project_id(args) {
        Ok(p) => p,
        Err(e) => return tool_err(e),
    };
    let sess = state.mcp.get_session_clone(sid);
    let (gpu_bus, gpu_name) = resolve_active_gpu(state, &sess, args.get_str("gpu_pci_bus"));
    let gpu_key = normalize_gpu_key(&gpu_bus);
    let keep_model = args
        .get_bool("keep_model")
        .unwrap_or_else(|| sess.keep_model_for(&gpu_key));
    let rdna4_fast_mode = crate::engine::is_rdna4_gpu_name(&gpu_name)
        && args
            .get_bool("rdna4_fast_mode")
            .unwrap_or_else(|| sess.rdna4_fast_mode_for(&gpu_key));
    let mode = args.get_str("mode").unwrap_or("queue");

    // Build generation request payload from the cut's persisted settings + inline overrides
    let payload = {
        let st = state.store.lock().unwrap();
        let proj = match st.load_project(&pid) {
            Ok(p) => p,
            Err(e) => return tool_err(e),
        };
        let cidx = match resolve_cut_index(&proj, &sess, args) {
            Ok(i) => i,
            Err(e) => return tool_err(e),
        };
        let cut = &proj.cuts[cidx];
        let mut sm = cut_settings_map(&proj, cut);
        if let Some(dm) = sm.get("disabled_materials").cloned() {
            let full_assets = sm.get("assets").map(TakeAssets::from_json).unwrap_or_default();
            let active_assets = filter_disabled_assets(&full_assets, Some(&dm));
            sm.insert("cut_assets".into(), full_assets.to_json());
            sm.insert("assets".into(), active_assets.to_json());
        }
        sm.insert("cut_id".into(), JsonValue::Str(cut.id.clone()));
        sm.insert("cut_number".into(), JsonValue::Number(cut.number as f64));
        sm.insert("cut_name".into(), JsonValue::Str(cut.name.clone()));
        sm.insert("gpu_pci_bus".into(), JsonValue::Str(gpu_bus.clone()));
        sm.insert("gpu_name".into(), JsonValue::Str(gpu_name));
        sm.insert("keep_model".into(), JsonValue::Bool(keep_model));
        sm.insert("rdna4_fast_mode".into(), JsonValue::Bool(rdna4_fast_mode));

        // Inline overrides if provided
        if let Some(p) = args.get_str("prompt") {
            sm.insert("prompt".into(), JsonValue::Str(p.to_string()));
            sm.insert("enhanced_prompt".into(), JsonValue::Null);
        }
        if let Some(np) = args.get_str("negative_prompt") {
            sm.insert("negative_prompt".into(), JsonValue::Str(np.to_string()));
            sm.insert("enhanced_negative_prompt".into(), JsonValue::Null);
        }
        if let Some(seed) = args.get_u64("seed") {
            sm.insert("seed".into(), JsonValue::Number(seed as f64));
        }
        if let Some(cfg) = args.get_f64("cfg") {
            sm.insert("cfg".into(), JsonValue::Number(cfg.clamp(1.0, 15.0)));
        }
        if let Some(pr) = args.get_str("priority") {
            sm.insert("priority".into(), JsonValue::Str(pr.to_string()));
        }
        if let Some(ae) = args.get_bool("auto_enhance") {
            sm.insert("auto_enhance".into(), JsonValue::Bool(ae));
        }
        if let Some(es) = args.get_str("enhance_style") {
            sm.insert("enhance_style".into(), JsonValue::Str(es.to_string()));
        }
        apply_top_level_model_lora_args(&mut sm, args);
        JsonValue::from_obj(sm)
    };

    let (job_id, take_id, cut_id, queued, queue_position, plan_summary, plan_warning) =
        match submit_generation_job(state, &pid, &payload) {
            Ok(x) => x,
            Err((_, e)) => return tool_err(e),
        };

    if mode != "sync" {
        let mut m = JsonValue::obj();
        m.insert("mode".into(), JsonValue::Str("queue".into()));
        m.insert("project_id".into(), JsonValue::Str(pid));
        m.insert("cut_id".into(), JsonValue::Str(cut_id));
        m.insert("job_id".into(), JsonValue::Str(job_id));
        m.insert("take_id".into(), JsonValue::Str(take_id));
        m.insert("gpu_pci_bus".into(), JsonValue::Str(gpu_key));
        m.insert("keep_model".into(), JsonValue::Bool(keep_model));
        m.insert("rdna4_fast_mode".into(), JsonValue::Bool(rdna4_fast_mode));
        m.insert("queued".into(), JsonValue::Bool(queued));
        m.insert("queue_position".into(), JsonValue::Number(queue_position as f64));
        m.insert("summary".into(), JsonValue::Str(plan_summary));
        m.insert(
            "warning".into(),
            plan_warning.map(JsonValue::Str).unwrap_or(JsonValue::Null),
        );
        return tool_result(JsonValue::from_obj(m), false);
    }

    // Synchronous wait mode with live SSE progress notifications
    let timeout = Duration::from_secs(args.get_u64("timeout_sec").unwrap_or(1800).clamp(10, 7200));
    let t_start = Instant::now();
    let mut last_pct: u32 = 999;
    let mut last_phase = String::new();
    let mut last_ping = Instant::now();

    loop {
        if let Some((status, phase, pct, elapsed, err)) = state.jobs.get_job_progress(&job_id) {
            if let Some((ref mut sse, token_opt)) = sse_ctx {
                if pct != last_pct || phase != last_phase {
                    last_pct = pct;
                    last_phase = phase.clone();
                    let notif = if let Some(tok) = token_opt {
                        let mut pm = JsonValue::obj();
                        pm.insert("progressToken".into(), tok.clone());
                        pm.insert("progress".into(), JsonValue::Number(pct as f64));
                        pm.insert("total".into(), JsonValue::Number(100.0));
                        pm.insert(
                            "message".into(),
                            JsonValue::Str(format!("[PCI {}] {} ({:.1}s)", gpu_key, phase, elapsed)),
                        );
                        let mut n = JsonValue::obj();
                        n.insert("jsonrpc".into(), JsonValue::Str("2.0".into()));
                        n.insert("method".into(), JsonValue::Str("notifications/progress".into()));
                        n.insert("params".into(), JsonValue::from_obj(pm));
                        JsonValue::from_obj(n)
                    } else {
                        let mut pm = JsonValue::obj();
                        pm.insert("level".into(), JsonValue::Str("info".into()));
                        pm.insert(
                            "data".into(),
                            JsonValue::Str(format!("[PCI {}] {}% {} ({:.1}s)", gpu_key, pct, phase, elapsed)),
                        );
                        let mut n = JsonValue::obj();
                        n.insert("jsonrpc".into(), JsonValue::Str("2.0".into()));
                        n.insert("method".into(), JsonValue::Str("notifications/message".into()));
                        n.insert("params".into(), JsonValue::from_obj(pm));
                        JsonValue::from_obj(n)
                    };
                    let _ = sse.send_event(Some("message"), &notif.to_json_string());
                    last_ping = Instant::now();
                } else if last_ping.elapsed() >= Duration::from_secs(15) {
                    let _ = sse.send_comment("keepalive");
                    last_ping = Instant::now();
                }
            }

            if status != "running" && status != "queued" {
                let st = state.store.lock().unwrap();
                let take_json = st.load_project(&pid).ok().and_then(|proj| {
                    let base = base_http_url(state);
                    proj.takes
                        .iter()
                        .find(|t| t.id == take_id)
                        .map(|t| enrich_take_json(&base, &proj, t))
                });
                let mut m = JsonValue::obj();
                m.insert("mode".into(), JsonValue::Str("sync".into()));
                m.insert("project_id".into(), JsonValue::Str(pid));
                m.insert("cut_id".into(), JsonValue::Str(cut_id));
                m.insert("job_id".into(), JsonValue::Str(job_id));
                m.insert("take_id".into(), JsonValue::Str(take_id));
                m.insert("gpu_pci_bus".into(), JsonValue::Str(gpu_key));
                m.insert("rdna4_fast_mode".into(), JsonValue::Bool(rdna4_fast_mode));
                m.insert("status".into(), JsonValue::Str(status.clone()));
                m.insert("elapsed_sec".into(), JsonValue::Number((elapsed * 10.0).round() / 10.0));
                m.insert("error".into(), err.map(JsonValue::Str).unwrap_or(JsonValue::Null));
                m.insert("take".into(), take_json.unwrap_or(JsonValue::Null));
                return tool_result(JsonValue::from_obj(m), status != "done");
            }
        } else {
            return tool_err(format!("Job disappeared: {}", job_id));
        }

        if t_start.elapsed() >= timeout {
            return tool_err(format!(
                "Timed out waiting for job {} after {}s (job continues in background; check with get_queue)",
                job_id,
                timeout.as_secs()
            ));
        }
        thread::sleep(Duration::from_millis(400));
    }
}

fn tool_get_queue(state: &AppState, args: &JsonValue) -> JsonValue {
    if let Some(jid) = args.get_str("job_id").filter(|s| !s.trim().is_empty()) {
        if let Some(job) = state.jobs.get_job_json(jid) {
            let mut m = JsonValue::obj();
            m.insert("job".into(), job);
            m.insert("queue".into(), state.jobs.queue_snapshot_json());
            return tool_result(JsonValue::from_obj(m), false);
        }
        // Fallback after server restart: resolve persisted TakeRecord by job_id / take_id
        let persisted = {
            let st = state.store.lock().unwrap();
            st.find_take_by_job_id(jid)
        };
        if let Some((proj_id, take, resolved_by)) = persisted {
            let mut jm = JsonValue::obj();
            jm.insert(
                "job_id".into(),
                take.job_id.clone().map(JsonValue::Str).unwrap_or(JsonValue::Null),
            );
            jm.insert("resolved_by".into(), JsonValue::Str(resolved_by.to_string()));
            jm.insert("project_id".into(), JsonValue::Str(proj_id));
            jm.insert("take_id".into(), JsonValue::Str(take.id.clone()));
            jm.insert("cut_id".into(), JsonValue::Str(take.cut_id.clone()));
            jm.insert("cut_number".into(), JsonValue::Number(take.cut_number as f64));
            jm.insert("status".into(), JsonValue::Str(take.status.clone()));
            jm.insert("created_at".into(), JsonValue::Str(format_unix_iso(take.created_at)));
            jm.insert("elapsed_sec".into(), JsonValue::Number((take.elapsed_sec * 100.0).round() / 100.0));
            if let Some(ref err) = take.error {
                jm.insert("error".into(), JsonValue::Str(err.clone()));
            }
            jm.insert("recovered_after_restart".into(), JsonValue::Bool(true));
            let mut m = JsonValue::obj();
            m.insert("job".into(), JsonValue::from_obj(jm));
            m.insert("queue".into(), state.jobs.queue_snapshot_json());
            return tool_result(JsonValue::from_obj(m), false);
        }
        return tool_err(format!("Job not found: {}", jid));
    }
    let snap = state.jobs.queue_snapshot_json();
    if let Some(bus) = args.get_str("gpu_pci_bus").filter(|s| !s.trim().is_empty()) {
        let key = normalize_gpu_key(bus);
        let lane = snap
            .get("lanes")
            .and_then(JsonValue::as_array)
            .and_then(|arr| {
                arr.iter()
                    .find(|l| l.get_str("gpu_pci_bus").map(normalize_gpu_key).as_deref() == Some(key.as_str()))
                    .cloned()
            });
        let recent_filtered: Vec<JsonValue> = snap
            .get("recent")
            .and_then(JsonValue::as_array)
            .map(|arr| {
                arr.iter()
                    .filter(|r| r.get_str("gpu_pci_bus").map(normalize_gpu_key).as_deref() == Some(key.as_str()))
                    .cloned()
                    .collect()
            })
            .unwrap_or_default();
        let mut m = JsonValue::obj();
        m.insert("gpu_pci_bus".into(), JsonValue::Str(key.clone()));
        m.insert("lane".into(), lane.unwrap_or(JsonValue::Null));
        m.insert("recent".into(), JsonValue::Array(recent_filtered));
        m.insert("worker".into(), state.jobs.worker_status_for_gpu_json(&key));
        return tool_result(JsonValue::from_obj(m), false);
    }
    tool_result(snap, false)
}

fn tool_cancel_generation(state: &AppState, args: &JsonValue) -> JsonValue {
    if args.get_bool("clear_waiting").unwrap_or(false) {
        let gpu_bus = args.get_str("gpu_pci_bus").map(str::trim).filter(|s| !s.is_empty());
        let clear_all = args.get_bool("all").unwrap_or(false);
        if gpu_bus.is_none() && !clear_all {
            return tool_err("Specify gpu_pci_bus or set all=true when clear_waiting=true");
        }
        let cleared = state.jobs.cancel_all_queued(&state.store, gpu_bus);
        let mut m = JsonValue::obj();
        m.insert("ok".into(), JsonValue::Bool(true));
        m.insert("cleared".into(), JsonValue::Number(cleared as f64));
        m.insert("queue".into(), state.jobs.queue_snapshot_json());
        return tool_result(JsonValue::from_obj(m), false);
    }
    let Some(jid) = args.get_str("job_id").filter(|s| !s.trim().is_empty()) else {
        return tool_err("Specify job_id or set clear_waiting=true");
    };
    match state.jobs.cancel_job(jid, &state.store) {
        Ok(immediate) => {
            let mut m = JsonValue::obj();
            m.insert("ok".into(), JsonValue::Bool(true));
            m.insert("job_id".into(), JsonValue::Str(jid.to_string()));
            m.insert("immediate".into(), JsonValue::Bool(immediate));
            m.insert("queue".into(), state.jobs.queue_snapshot_json());
            tool_result(JsonValue::from_obj(m), false)
        }
        Err(e) => tool_err(e),
    }
}

fn tool_list_takes(state: &AppState, sid: Option<&str>, args: &JsonValue) -> JsonValue {
    let pid = match resolve_project_id(state, sid, args) {
        Ok(p) => p,
        Err(e) => return tool_err(e),
    };
    let st = state.store.lock().unwrap();
    let proj = match st.load_project(&pid) {
        Ok(p) => p,
        Err(e) => return tool_err(e),
    };
    let filter_take_id = args.get_str("take_id").filter(|s| !s.trim().is_empty());
    let filter_cut_id = args.get_str("cut_id").filter(|s| !s.trim().is_empty());
    let filter_cut_num = match opt_strict_i32(args, "cut_number") {
        Ok(v) => v,
        Err(e) => return tool_err(e),
    };
    if let (Some(cid), Some(cnum)) = (filter_cut_id, filter_cut_num) {
        if let Some(c) = proj.cuts.iter().find(|c| c.id == cid) {
            if c.number != cnum {
                return tool_err(format!(
                    "Ambiguous cut selector: cut_id '{}' refers to Cut #{}, which conflicts with cut_number={}",
                    cid, c.number, cnum
                ));
            }
        }
    }
    let filter_status = args.get_str("status").filter(|s| !s.trim().is_empty());
    let detail = args.get_str("detail").unwrap_or("summary");
    let req_fields = match parse_requested_fields(args) {
        Ok(f) => f,
        Err(err) => return err,
    };
    if let Some(ref fields) = req_fields {
        if let Err(err) = validate_requested_fields(fields, LIST_TAKES_FIELDS, None) {
            return err;
        }
    }
    let limit = match opt_strict_u64(args, "limit") {
        Ok(Some(n)) => (n as usize).clamp(1, 200),
        Ok(None) => 50,
        Err(e) => return tool_err(e),
    };
    let base_url = base_http_url(state);

    let mut arr = Vec::new();
    for t in proj.takes.iter().rev() {
        if let Some(tid) = filter_take_id {
            if t.id != tid {
                continue;
            }
        }
        if let Some(cid) = filter_cut_id {
            if t.cut_id != cid {
                continue;
            }
        }
        if let Some(cnum) = filter_cut_num {
            if t.cut_number != cnum {
                continue;
            }
        }
        if let Some(st_f) = filter_status {
            if t.status != st_f {
                continue;
            }
        }
        let item = if let Some(ref fields) = req_fields {
            let full = enrich_take_json(&base_url, &proj, t);
            let mut m = JsonValue::obj();
            m.insert("id".into(), JsonValue::Str(t.id.clone()));
            for k in fields {
                if k == "id" {
                    continue;
                }
                if let Some(v) = full.get(k) {
                    m.insert(k.clone(), v.clone());
                }
            }
            JsonValue::from_obj(m)
        } else if detail.eq_ignore_ascii_case("full") {
            enrich_take_json(&base_url, &proj, t)
        } else {
            summarize_take_json(&proj, t)
        };
        arr.push(item);
        if arr.len() >= limit {
            break;
        }
    }

    let mut m = JsonValue::obj();
    m.insert("project_id".into(), JsonValue::Str(pid));
    m.insert("count".into(), JsonValue::Number(arr.len() as f64));
    m.insert("takes".into(), JsonValue::Array(arr));
    tool_result(JsonValue::from_obj(m), false)
}

fn tool_upload_take_video(state: &AppState, sid: Option<&str>, args: &JsonValue) -> JsonValue {
    let pid = match require_project_id(args) {
        Ok(p) => p,
        Err(e) => return tool_err(e),
    };
    let cut_id_opt = args.get_str("cut_id").filter(|s| !s.trim().is_empty());
    let cut_num_opt = match args.get("cut_number") {
        None | Some(JsonValue::Null) => None,
        Some(v) => match v.as_i64() {
            Some(n) => Some(n as i32),
            None => return tool_err("cut_number must be an integer"),
        },
    };
    let expected_rev = match args.get("expected_revision") {
        None | Some(JsonValue::Null) => None,
        Some(v) => match v.as_u64() {
            Some(n) => Some(n),
            None => return tool_err("expected_revision must be a non-negative integer"),
        },
    };
    let adopt = args.get_bool("adopt").unwrap_or(true);
    let note_opt = args.get_str("note").filter(|s| !s.trim().is_empty());

    let mut tmp_file: Option<PathBuf> = None;
    let (src_path, orig_filename) = if let Some(fp) = args.get_str("file_path").filter(|s| !s.trim().is_empty()) {
        let p = PathBuf::from(fp);
        if !p.is_file() {
            return tool_err(format!("file_path not found: {}", fp));
        }
        let fname = args
            .get_str("filename")
            .filter(|s| !s.trim().is_empty())
            .map(String::from)
            .or_else(|| p.file_name().and_then(|n| n.to_str()).map(String::from))
            .unwrap_or_else(|| "uploaded.mp4".to_string());
        (p, fname)
    } else if let Some(b64) = args.get_str("data_base64").filter(|s| !s.trim().is_empty()) {
        let bytes = match enhancer::base64_decode(b64) {
            Ok(b) => b,
            Err(e) => return tool_err(format!("invalid data_base64: {}", e)),
        };
        let fname = args
            .get_str("filename")
            .filter(|s| !s.trim().is_empty())
            .unwrap_or("uploaded.mp4")
            .to_string();
        let tp = std::env::temp_dir().join(format!("{}.upload", make_unique_id("mcpup")));
        if let Err(e) = fs::write(&tp, &bytes) {
            return tool_err(format!("write temp upload: {}", e));
        }
        tmp_file = Some(tp.clone());
        (tp, fname)
    } else {
        return tool_err("file_path or data_base64 is required");
    };

    let res = crate::create_uploaded_take_for_cut(
        state,
        &pid,
        cut_id_opt,
        cut_num_opt,
        &src_path,
        &orig_filename,
        adopt,
        note_opt,
        expected_rev,
    );
    if let Some(tp) = tmp_file {
        let _ = fs::remove_file(tp);
    }
    match res {
        Ok(up) => {
            state.mcp.update_session(sid, |s| {
                s.selected_project_id = Some(pid.clone());
                s.selected_cut_id = Some(up.cut.id.clone());
            });
            let mut m = JsonValue::obj();
            m.insert("ok".into(), JsonValue::Bool(true));
            m.insert("project_id".into(), JsonValue::Str(pid.clone()));
            m.insert("cut_id".into(), JsonValue::Str(up.cut.id));
            m.insert("cut_number".into(), JsonValue::Number(up.cut.number as f64));
            m.insert("take_id".into(), JsonValue::Str(up.take.id));
            m.insert("adopted".into(), JsonValue::Bool(up.adopted));
            m.insert("source".into(), JsonValue::Str("uploaded".to_string()));
            m.insert("width".into(), JsonValue::Number(up.take.width as f64));
            m.insert("height".into(), JsonValue::Number(up.take.height as f64));
            m.insert("fps".into(), JsonValue::Number(up.take.fps as f64));
            m.insert("frames".into(), JsonValue::Number(up.take.frames as f64));
            m.insert("duration_sec".into(), JsonValue::Number(up.take.duration_sec));
            if let Some(ref pv) = up.take.video_preview {
                m.insert(
                    "video_url".into(),
                    JsonValue::Str(format!("/api/projects/{}/outputs/{}", pid, pv)),
                );
            }
            m.insert("cut_revision".into(), JsonValue::Number(up.cut.revision as f64));
            m.insert("project_revision".into(), JsonValue::Number(up.project_revision as f64));
            tool_result(JsonValue::from_obj(m), false)
        }
        Err((409, msg)) => {
            let mut m = JsonValue::obj();
            m.insert("error".into(), JsonValue::Str("conflict".to_string()));
            m.insert("message".into(), JsonValue::Str(msg));
            tool_result(JsonValue::from_obj(m), true)
        }
        Err((_, msg)) => tool_err(msg),
    }
}

fn tool_select_take(state: &AppState, sid: Option<&str>, args: &JsonValue) -> JsonValue {
    let Some(tid) = args.get_str("take_id").filter(|s| !s.trim().is_empty()) else {
        return tool_err("take_id is required");
    };
    let pid = match require_project_id(args) {
        Ok(p) => p,
        Err(e) => return tool_err(e),
    };
    let adopt = args.get_bool("adopt").unwrap_or(true);
    let restore_settings = args.get_bool("restore_settings").unwrap_or(false);

    let (cut_id, cut_summary, take_json, settings_val, adopted) = {
        let st = state.store.lock().unwrap();
        let mut proj = match st.load_project(&pid) {
            Ok(p) => p,
            Err(e) => return tool_err(e),
        };
        let Some(take) = proj.takes.iter().find(|t| t.id == tid).cloned() else {
            return tool_err(format!("Take not found: {}", tid));
        };
        let Some(cidx) = proj.cuts.iter().position(|c| c.id == take.cut_id) else {
            return tool_err("Cut for this take no longer exists");
        };
        if let Err(conflict) = check_optimistic_concurrency(
            args,
            "cut",
            &proj.cuts[cidx].id,
            proj.cuts[cidx].revision,
            proj.cuts[cidx].updated_at,
        ) {
            return conflict;
        }
        let mut cut_mutated = false;
        let settings_val = if restore_settings {
            let sv = settings_from_take_json(&take);
            proj.cuts[cidx].settings = Some(sv.clone());
            proj.cuts[cidx].link_source = take.link_source.clone();
            cut_mutated = true;
            Some(sv)
        } else {
            None
        };
        let adopted = if adopt && take.status == "done" {
            if proj.cuts[cidx].active_take_id.as_deref() != Some(take.id.as_str()) {
                proj.cuts[cidx].active_take_id = Some(take.id.clone());
                cut_mutated = true;
            }
            true
        } else {
            false
        };
        if cut_mutated {
            proj.touch_cut(cidx, now_unix_secs());
        }
        proj.last_selected_cut_id = Some(proj.cuts[cidx].id.clone());
        let cut_clone = proj.cuts[cidx].clone();
        if let Err(e) = st.save_project(&proj) {
            return tool_err(e);
        }
        let tj = summarize_take_json(&proj, &take);
        let cut_summary = compact_cut_summary_json(&proj, &cut_clone, Some(&cut_clone.id), None);
        (cut_clone.id, cut_summary, tj, settings_val, adopted)
    };

    // Note: intentionally preserves selected GPU in session
    state.mcp.update_session(sid, |s| {
        s.selected_project_id = Some(pid.clone());
        s.selected_cut_id = Some(cut_id.clone());
    });

    let mut m = JsonValue::obj();
    m.insert("project_id".into(), JsonValue::Str(pid));
    m.insert("cut".into(), cut_summary);
    m.insert("take".into(), take_json);
    m.insert("adopted".into(), JsonValue::Bool(adopted));
    m.insert("settings_restored".into(), JsonValue::Bool(restore_settings));
    if let Some(sv) = settings_val {
        m.insert("restored_settings".into(), sv);
    }
    tool_result(JsonValue::from_obj(m), false)
}

fn tool_delete_takes(state: &AppState, _sid: Option<&str>, args: &JsonValue) -> JsonValue {
    let pid = match require_project_id(args) {
        Ok(p) => p,
        Err(e) => return tool_err(e),
    };
    let ids: Vec<String> = args
        .get("take_ids")
        .and_then(JsonValue::as_array)
        .map(|a| a.iter().filter_map(JsonValue::as_str).map(String::from).collect())
        .unwrap_or_default();
    if ids.is_empty() {
        return tool_err("take_ids array is required");
    }
    let live_active = state.jobs.active_take_ids();
    let st = state.store.lock().unwrap();
    let mut proj = match st.load_project(&pid) {
        Ok(p) => p,
        Err(e) => return tool_err(e),
    };
    match st.delete_takes(&mut proj, &ids, &live_active) {
        Ok((deleted, skipped_protected)) => {
            let mut m = JsonValue::obj();
            m.insert("deleted".into(), JsonValue::Number(deleted as f64));
            m.insert(
                "skipped_protected".into(),
                JsonValue::Number(skipped_protected as f64),
            );
            tool_result(JsonValue::from_obj(m), false)
        }
        Err(e) => tool_err(e),
    }
}

fn copy_to_destination(src: &Path, default_filename: &str, save_to: &str) -> Result<PathBuf, String> {
    let dest_in = PathBuf::from(save_to);
    let dest = if dest_in.is_dir() || save_to.ends_with('\\') || save_to.ends_with('/') {
        fs::create_dir_all(&dest_in).map_err(|e| format!("create_dir_all: {}", e))?;
        dest_in.join(default_filename)
    } else {
        if let Some(parent) = dest_in.parent() {
            if !parent.as_os_str().is_empty() {
                fs::create_dir_all(parent).map_err(|e| format!("create_dir_all: {}", e))?;
            }
        }
        dest_in
    };
    fs::copy(src, &dest).map_err(|e| format!("copy to {}: {}", dest.display(), e))?;
    Ok(dest)
}

fn tool_download_media(state: &AppState, sid: Option<&str>, args: &JsonValue) -> JsonValue {
    let Some(target) = args.get_str("target") else {
        return tool_err("target is required (take_video_preview | take_video_master | take_audio | take_thumb | asset | render)");
    };
    let pid = match resolve_project_id(state, sid, args) {
        Ok(p) => p,
        Err(e) => return tool_err(e),
    };
    let base_url = base_http_url(state);

    let (src_path, filename, download_url) = {
        let st = state.store.lock().unwrap();
        let proj = match st.load_project(&pid) {
            Ok(p) => p,
            Err(e) => return tool_err(e),
        };
        match target {
            "take_video_preview" | "take_video_master" | "take_audio" | "take_thumb" => {
                let Some(tid) = args.get_str("take_id").filter(|s| !s.trim().is_empty()) else {
                    return tool_err("take_id is required");
                };
                let Some(take) = proj.takes.iter().find(|t| t.id == tid) else {
                    return tool_err(format!("Take not found: {}", tid));
                };
                let fname_opt = match target {
                    "take_video_preview" => take.video_preview.as_deref(),
                    "take_video_master" => take.video_master.as_deref(),
                    "take_audio" => take.audio_wav.as_deref(),
                    _ => take.thumb.as_deref(),
                };
                let Some(fname) = fname_opt else {
                    return tool_err(format!("{} is not available on take {}", target, tid));
                };
                let odir = match st.outputs_dir(&proj.id) {
                    Ok(d) => d,
                    Err(e) => return tool_err(e),
                };
                let p = odir.join(fname);
                let url = format!("{}/api/projects/{}/outputs/{}?download=1", base_url, proj.id, fname);
                (p, fname.to_string(), url)
            }
            "asset" => {
                let Some(aid) = args.get_str("asset_id").filter(|s| !s.trim().is_empty()) else {
                    return tool_err("asset_id is required");
                };
                let (p, meta) = match st.asset_file_path(&proj, aid) {
                    Ok(x) => x,
                    Err(e) => return tool_err(e),
                };
                let url = format!("{}/api/projects/{}/assets/{}?download=1", base_url, proj.id, aid);
                (p, meta.orig_name, url)
            }
            "render" => {
                let Some(rid) = args.get_str("render_id").filter(|s| !s.trim().is_empty()) else {
                    return tool_err("render_id is required");
                };
                let Some(rec) = proj.renders.iter().find(|r| r.id == rid) else {
                    return tool_err(format!("Render not found: {}", rid));
                };
                let rdir = match st.renders_dir(&proj.id) {
                    Ok(d) => d,
                    Err(e) => return tool_err(e),
                };
                let p = rdir.join(&rec.file_name);
                let url = format!(
                    "{}/api/projects/{}/renders/{}?download=1",
                    base_url, proj.id, rec.file_name
                );
                (p, rec.file_name.clone(), url)
            }
            _ => return tool_err(format!("Unknown target: {}", target)),
        }
    };

    if !src_path.is_file() {
        return tool_err(format!("File not found on disk: {}", src_path.display()));
    }
    let size_bytes = fs::metadata(&src_path).map(|m| m.len()).unwrap_or(0);
    let ext = src_path.extension().and_then(|e| e.to_str()).unwrap_or("bin");
    let mime = mime_from_ext(ext);

    let saved_to = if let Some(dest) = args.get_str("save_to").filter(|s| !s.trim().is_empty()) {
        match copy_to_destination(&src_path, &filename, dest) {
            Ok(p) => Some(p.to_string_lossy().to_string()),
            Err(e) => return tool_err(e),
        }
    } else {
        None
    };

    let mut m = JsonValue::obj();
    m.insert("filename".into(), JsonValue::Str(filename));
    m.insert("mime_type".into(), JsonValue::Str(mime.to_string()));
    m.insert("size_bytes".into(), JsonValue::Number(size_bytes as f64));
    m.insert(
        "file_path".into(),
        JsonValue::Str(src_path.to_string_lossy().to_string()),
    );
    m.insert(
        "saved_to".into(),
        saved_to.map(JsonValue::Str).unwrap_or(JsonValue::Null),
    );
    m.insert("download_url".into(), JsonValue::Str(download_url));

    if args.get_bool("include_base64").unwrap_or(false) {
        if size_bytes > MAX_INLINE_BASE64_BYTES {
            return tool_err(format!(
                "File size ({} bytes) exceeds inline base64 limit ({} bytes). Use save_to or download_url instead.",
                size_bytes, MAX_INLINE_BASE64_BYTES
            ));
        }
        match fs::read(&src_path) {
            Ok(bytes) => {
                m.insert("data_base64".into(), JsonValue::Str(enhancer::base64_encode(&bytes)));
            }
            Err(e) => return tool_err(format!("Failed to read file: {}", e)),
        }
    }

    tool_result(JsonValue::from_obj(m), false)
}

fn tool_sequence_edit(state: &AppState, sid: Option<&str>, args: &JsonValue) -> JsonValue {
    let action = args.get_str("action").unwrap_or("get").trim().to_ascii_lowercase();
    let pid = if action == "get" {
        match resolve_project_id(state, sid, args) {
            Ok(p) => p,
            Err(e) => return tool_err(e),
        }
    } else {
        match require_project_id(args) {
            Ok(p) => p,
            Err(e) => return tool_err(e),
        }
    };
    let sess = state.mcp.get_session_clone(sid);
    let st = state.store.lock().unwrap();
    let mut proj = match st.load_project(&pid) {
        Ok(p) => p,
        Err(e) => return tool_err(e),
    };
    if action != "get" {
        if let Err(conflict) =
            check_optimistic_concurrency(args, "project", &proj.id, proj.revision, proj.updated_at)
        {
            return conflict;
        }
    }

    match action.as_str() {
        "get" => {
            let filter_cid = args.get_str("cut_id").map(str::trim).filter(|s| !s.is_empty());
            let filter_cnum = match opt_strict_i32(args, "cut_number") {
                Ok(v) => v,
                Err(e) => return tool_err(e),
            };
            let filter_cnums_vec = match opt_strict_i32_list(args, "cut_numbers") {
                Ok(v) => v,
                Err(e) => return tool_err(e),
            };
            if let (Some(cid), Some(cn)) = (filter_cid, filter_cnum) {
                let Some(c) = proj.cuts.iter().find(|c| c.id == cid) else {
                    return tool_err(format!("Cut not found: {}", cid));
                };
                if c.number != cn {
                    return tool_err(format!(
                        "Ambiguous cut selector: cut_id '{}' refers to Cut #{}, which conflicts with cut_number={}",
                        cid, c.number, cn
                    ));
                }
            }
            let filter_cnums: Option<HashSet<i32>> =
                filter_cnums_vec.as_ref().map(|v| v.iter().copied().collect());
            let existing_numbers: HashSet<i32> = proj.cuts.iter().map(|c| c.number).collect();
            let missing_cut_numbers: Vec<i32> = filter_cnums_vec
                .as_ref()
                .map(|v| {
                    let mut m: Vec<i32> = v.iter().copied().filter(|n| !existing_numbers.contains(n)).collect();
                    m.sort_unstable();
                    m.dedup();
                    m
                })
                .unwrap_or_default();
            drop(st);
            let store_ro = match crate::store::ProjectStore::new(&state.cfg.data_dir) {
                Ok(s) => s,
                Err(e) => return tool_err(e),
            };
            match media::build_sequence_edit_overview(&state.cfg, &store_ro, &proj) {
                Ok(mut v) => {
                    let is_filtered =
                        filter_cid.is_some() || filter_cnum.is_some() || filter_cnums.is_some();
                    if let JsonValue::Object(ref mut obj) = v {
                        obj.insert("project_revision".into(), JsonValue::Number(proj.revision.max(1) as f64));
                        if is_filtered {
                            let filtered_cuts: Vec<JsonValue> = obj
                                .get("cuts")
                                .and_then(JsonValue::as_array)
                                .map(|arr| {
                                    arr.iter()
                                        .filter(|c| {
                                            if let Some(cid) = filter_cid {
                                                if c.get_str("cut_id") != Some(cid) {
                                                    return false;
                                                }
                                            }
                                            if let Some(cn) = filter_cnum {
                                                if c.get_i64("cut_number").map(|n| n as i32) != Some(cn) {
                                                    return false;
                                                }
                                            }
                                            if let Some(ref nums) = filter_cnums {
                                                let Some(cn) = c.get_i64("cut_number").map(|n| n as i32) else {
                                                    return false;
                                                };
                                                if !nums.contains(&cn) {
                                                    return false;
                                                }
                                            }
                                            true
                                        })
                                        .cloned()
                                        .collect()
                                })
                                .unwrap_or_default();
                            if filtered_cuts.is_empty() && (filter_cid.is_some() || filter_cnum.is_some()) {
                                return tool_err("Requested cut not found in sequence_edit");
                            }
                            obj.insert("filtered".into(), JsonValue::Bool(true));
                            obj.insert("cuts".into(), JsonValue::Array(filtered_cuts));
                            if !missing_cut_numbers.is_empty() {
                                obj.insert(
                                    "missing_cut_numbers".into(),
                                    JsonValue::Array(
                                        missing_cut_numbers
                                            .into_iter()
                                            .map(|n| JsonValue::Number(n as f64))
                                            .collect(),
                                    ),
                                );
                            }
                        }
                    }
                    tool_result(v, false)
                }
                Err(e) => tool_err(e),
            }
        }
        "set_cut" => {
            let cut_idx = match resolve_cut_index(&proj, &sess, args) {
                Ok(i) => i,
                Err(e) => return tool_err(e),
            };
            let cut_id = proj.cuts[cut_idx].id.clone();
            if args.get_bool("clear").unwrap_or(false) {
                proj.sequence_edit.cut_edits.remove(&cut_id);
                proj.touch_project(now_unix_secs());
                if let Err(e) = st.save_project(&proj) {
                    return tool_err(e);
                }
                let mut m = JsonValue::obj();
                m.insert("ok".into(), JsonValue::Bool(true));
                m.insert("cut_id".into(), JsonValue::Str(cut_id));
                m.insert("cut_edit".into(), JsonValue::Null);
                m.insert("project_revision".into(), JsonValue::Number(proj.revision.max(1) as f64));
                return tool_result(JsonValue::from_obj(m), false);
            }
            let mut ce = proj
                .sequence_edit
                .cut_edits
                .get(&cut_id)
                .cloned()
                .unwrap_or_else(|| crate::store::CutSequenceEdit {
                    cut_id: cut_id.clone(),
                    trim_start_sec: None,
                    trim_end_sec: None,
                    fit_mode: "pad".to_string(),
                });
            if let Some(v) = args.get("trim_start_sec") {
                if v.is_null() {
                    ce.trim_start_sec = None;
                } else if let Some(sec) = v.as_f64() {
                    if !sec.is_finite() || sec < 0.0 {
                        return tool_err("trim_start_sec must be >= 0");
                    }
                    ce.trim_start_sec = Some(sec);
                }
            }
            if let Some(v) = args.get("trim_end_sec") {
                if v.is_null() {
                    ce.trim_end_sec = None;
                } else if let Some(sec) = v.as_f64() {
                    if !sec.is_finite() || sec <= 0.05 {
                        return tool_err("trim_end_sec must be > 0.05");
                    }
                    ce.trim_end_sec = Some(sec);
                }
            }
            if let Some(fm) = args.get_str("fit_mode") {
                if !fm.eq_ignore_ascii_case("pad") && !fm.eq_ignore_ascii_case("crop") {
                    return tool_err("fit_mode must be 'pad' or 'crop'");
                }
                ce.fit_mode = crate::store::normalize_fit_mode(fm);
            }
            if let (Some(ts), Some(te)) = (ce.trim_start_sec, ce.trim_end_sec) {
                if te <= ts + 0.05 {
                    return tool_err("trim_end_sec must be greater than trim_start_sec + 0.05");
                }
            }
            let out_edit = if ce.is_default() {
                proj.sequence_edit.cut_edits.remove(&cut_id);
                JsonValue::Null
            } else {
                let j = ce.to_json();
                proj.sequence_edit.cut_edits.insert(cut_id.clone(), ce);
                j
            };
            proj.touch_project(now_unix_secs());
            if let Err(e) = st.save_project(&proj) {
                return tool_err(e);
            }
            let mut m = JsonValue::obj();
            m.insert("ok".into(), JsonValue::Bool(true));
            m.insert("cut_id".into(), JsonValue::Str(cut_id));
            m.insert("cut_edit".into(), out_edit);
            m.insert("project_revision".into(), JsonValue::Number(proj.revision.max(1) as f64));
            tool_result(JsonValue::from_obj(m), false)
        }
        "add_insert" => {
            let ids = match ingest_material_items(&st, &mut proj, "seq_video", args) {
                Ok(v) => v,
                Err(e) => return tool_err(e),
            };
            let Some(asset_id) = ids.into_iter().next() else {
                return tool_err("Provide file_path, asset_id, or data_base64 for the video clip");
            };
            let pos_raw = args.get_str("position").unwrap_or("opening");
            let Some(position) = crate::store::normalize_insert_position(pos_raw) else {
                return tool_err("position must be 'opening', 'after_cut', or 'ending'");
            };
            let (after_cut_id, after_cut_number) = if position == "after_cut" {
                if let Some(cid) = args.get_str("after_cut_id").filter(|s| !s.trim().is_empty()) {
                    let Some(c) = proj.cuts.iter().find(|c| c.id == cid) else {
                        return tool_err(format!("after_cut_id not found: {}", cid));
                    };
                    (Some(c.id.clone()), Some(c.number))
                } else if let Some(cn) = args.get_i64("after_cut_number") {
                    let cn32 = cn as i32;
                    let matched = proj.cuts.iter().find(|c| c.number == cn32).map(|c| c.id.clone());
                    (matched, Some(cn32))
                } else {
                    return tool_err("after_cut_id or after_cut_number is required when position='after_cut'");
                }
            } else {
                (None, None)
            };
            let trim_start_sec = args
                .get("trim_start_sec")
                .and_then(JsonValue::as_f64)
                .filter(|x| x.is_finite() && *x >= 0.0);
            let trim_end_sec = args
                .get("trim_end_sec")
                .and_then(JsonValue::as_f64)
                .filter(|x| x.is_finite() && *x > 0.05);
            if let (Some(ts), Some(te)) = (trim_start_sec, trim_end_sec) {
                if te <= ts + 0.05 {
                    return tool_err("trim_end_sec must be greater than trim_start_sec + 0.05");
                }
            }
            let fit_mode = match args.get_str("fit_mode") {
                Some(fm) if fm.eq_ignore_ascii_case("pad") || fm.eq_ignore_ascii_case("crop") => {
                    crate::store::normalize_fit_mode(fm)
                }
                Some(_) => return tool_err("fit_mode must be 'pad' or 'crop'"),
                None => "pad".to_string(),
            };
            let default_name = proj
                .assets
                .get(&asset_id)
                .map(|a| a.orig_name.clone())
                .unwrap_or_else(|| "insert.mp4".to_string());
            let name = args
                .get_str("name")
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(String::from)
                .unwrap_or(default_name);
            let next_order = proj
                .sequence_edit
                .inserts
                .iter()
                .filter(|i| i.position == position)
                .map(|i| i.order)
                .max()
                .map(|m| m + 1)
                .unwrap_or(0);
            let clip = crate::store::SequenceInsertClip {
                id: make_unique_id("ins"),
                name,
                asset_id,
                position,
                after_cut_id,
                after_cut_number,
                order: args.get_i64("order").map(|n| n as i32).unwrap_or(next_order),
                enabled: args.get_bool("enabled").unwrap_or(true),
                trim_start_sec,
                trim_end_sec,
                fit_mode,
            };
            let clip_json = clip.to_json();
            proj.sequence_edit.inserts.push(clip);
            proj.touch_project(now_unix_secs());
            if let Err(e) = st.save_project(&proj) {
                return tool_err(e);
            }
            let mut m = JsonValue::obj();
            m.insert("ok".into(), JsonValue::Bool(true));
            m.insert("insert".into(), clip_json);
            m.insert("project_revision".into(), JsonValue::Number(proj.revision.max(1) as f64));
            tool_result(JsonValue::from_obj(m), false)
        }
        "update_insert" => {
            let Some(ins_id) = args.get_str("insert_id").filter(|s| !s.trim().is_empty()) else {
                return tool_err("insert_id is required");
            };
            let new_asset_id = if args.get_str("asset_id").is_some()
                || args.get_str("file_path").is_some()
                || args.get_str("data_base64").is_some()
            {
                match ingest_material_items(&st, &mut proj, "seq_video", args) {
                    Ok(v) => v.into_iter().next(),
                    Err(e) => return tool_err(e),
                }
            } else {
                None
            };
            let cuts_snapshot = proj.cuts.clone();
            let Some(clip) = proj
                .sequence_edit
                .inserts
                .iter_mut()
                .find(|i| i.id == ins_id)
            else {
                return tool_err(format!("insert_id not found: {}", ins_id));
            };
            if let Some(aid) = new_asset_id {
                clip.asset_id = aid;
            }
            if let Some(nm) = args.get_str("name") {
                clip.name = nm.trim().to_string();
            }
            if let Some(pos_raw) = args.get_str("position") {
                let Some(pos) = crate::store::normalize_insert_position(pos_raw) else {
                    return tool_err("position must be 'opening', 'after_cut', or 'ending'");
                };
                clip.position = pos;
                if clip.position != "after_cut" {
                    clip.after_cut_id = None;
                    clip.after_cut_number = None;
                }
            }
            if clip.position == "after_cut" {
                if let Some(cid) = args.get_str("after_cut_id").filter(|s| !s.trim().is_empty()) {
                    let Some(c) = cuts_snapshot.iter().find(|c| c.id == cid) else {
                        return tool_err(format!("after_cut_id not found: {}", cid));
                    };
                    clip.after_cut_id = Some(c.id.clone());
                    clip.after_cut_number = Some(c.number);
                } else if let Some(cn) = args.get_i64("after_cut_number") {
                    let cn32 = cn as i32;
                    clip.after_cut_number = Some(cn32);
                    clip.after_cut_id = cuts_snapshot
                        .iter()
                        .find(|c| c.number == cn32)
                        .map(|c| c.id.clone());
                }
            }
            if let Some(ord) = args.get_i64("order") {
                clip.order = ord as i32;
            }
            if let Some(en) = args.get_bool("enabled") {
                clip.enabled = en;
            }
            if let Some(v) = args.get("trim_start_sec") {
                if v.is_null() {
                    clip.trim_start_sec = None;
                } else if let Some(sec) = v.as_f64() {
                    if !sec.is_finite() || sec < 0.0 {
                        return tool_err("trim_start_sec must be >= 0");
                    }
                    clip.trim_start_sec = Some(sec);
                }
            }
            if let Some(v) = args.get("trim_end_sec") {
                if v.is_null() {
                    clip.trim_end_sec = None;
                } else if let Some(sec) = v.as_f64() {
                    if !sec.is_finite() || sec <= 0.05 {
                        return tool_err("trim_end_sec must be > 0.05");
                    }
                    clip.trim_end_sec = Some(sec);
                }
            }
            if let (Some(ts), Some(te)) = (clip.trim_start_sec, clip.trim_end_sec) {
                if te <= ts + 0.05 {
                    return tool_err("trim_end_sec must be greater than trim_start_sec + 0.05");
                }
            }
            if let Some(fm) = args.get_str("fit_mode") {
                if !fm.eq_ignore_ascii_case("pad") && !fm.eq_ignore_ascii_case("crop") {
                    return tool_err("fit_mode must be 'pad' or 'crop'");
                }
                clip.fit_mode = crate::store::normalize_fit_mode(fm);
            }
            let clip_json = clip.to_json();
            proj.touch_project(now_unix_secs());
            if let Err(e) = st.save_project(&proj) {
                return tool_err(e);
            }
            let mut m = JsonValue::obj();
            m.insert("ok".into(), JsonValue::Bool(true));
            m.insert("insert".into(), clip_json);
            m.insert("project_revision".into(), JsonValue::Number(proj.revision.max(1) as f64));
            tool_result(JsonValue::from_obj(m), false)
        }
        "remove_insert" => {
            let Some(ins_id) = args.get_str("insert_id").filter(|s| !s.trim().is_empty()) else {
                return tool_err("insert_id is required");
            };
            let before = proj.sequence_edit.inserts.len();
            proj.sequence_edit.inserts.retain(|i| i.id != ins_id);
            if proj.sequence_edit.inserts.len() == before {
                return tool_err(format!("insert_id not found: {}", ins_id));
            }
            proj.touch_project(now_unix_secs());
            if let Err(e) = st.save_project(&proj) {
                return tool_err(e);
            }
            let mut m = JsonValue::obj();
            m.insert("ok".into(), JsonValue::Bool(true));
            m.insert("removed_insert_id".into(), JsonValue::Str(ins_id.to_string()));
            m.insert("project_revision".into(), JsonValue::Number(proj.revision.max(1) as f64));
            tool_result(JsonValue::from_obj(m), false)
        }
        _ => tool_err("action must be one of: get, set_cut, add_insert, update_insert, remove_insert"),
    }
}

fn tool_render_sequence(state: &AppState, _sid: Option<&str>, args: &JsonValue) -> JsonValue {
    let pid = match require_project_id(args) {
        Ok(p) => p,
        Err(e) => return tool_err(e),
    };
    let start_cut = args.get_i64("start_cut").unwrap_or(0) as i32;
    let end_cut = args.get_i64("end_cut").unwrap_or(9999) as i32;
    let name = args.get_str("name").unwrap_or("");
    let mut opts = media::RenderSequenceOptions::default();
    if let Some(inc) = args.get_bool("include_inserts") {
        opts.include_inserts = inc;
    }
    if let Some(au) = args.get_bool("allow_unshot") {
        opts.allow_unshot = au;
    }
    if let Some(w) = args.get_u64("width") {
        if w >= 64 {
            opts.width_override = Some(w as usize);
        }
    }
    if let Some(h) = args.get_u64("height") {
        if h >= 64 {
            opts.height_override = Some(h as usize);
        }
    }
    if let Some(f) = args.get_u64("fps") {
        if f >= 1 && f <= 120 {
            opts.fps_override = Some(f as usize);
        }
    }
    if let Some(obj) = args.get("out_overrides").and_then(JsonValue::as_object) {
        for (k, v) in obj {
            if let Some(sec) = v.as_f64() {
                if sec > 0.05 {
                    opts.out_overrides.insert(k.clone(), sec);
                }
            }
        }
    }

    // A14: Execute sequence rendering without holding the global ProjectStore mutex
    let rec = match media::render_cut_sequence_unlocked(
        &state.cfg,
        &state.store,
        &pid,
        start_cut,
        end_cut,
        name,
        &opts,
    ) {
        Ok(r) => r,
        Err(e) => return tool_err(e),
    };
    let file_path = {
        let st = state.store.lock().unwrap();
        match st.renders_dir(&pid) {
            Ok(d) => d.join(&rec.file_name),
            Err(e) => return tool_err(e),
        }
    };

    let saved_to = if let Some(dest) = args.get_str("save_to").filter(|s| !s.trim().is_empty()) {
        match copy_to_destination(&file_path, &rec.file_name, dest) {
            Ok(p) => Some(p.to_string_lossy().to_string()),
            Err(e) => return tool_err(e),
        }
    } else {
        None
    };

    let base_url = base_http_url(state);
    let url = format!(
        "{}/api/projects/{}/renders/{}?download=1",
        base_url, pid, rec.file_name
    );
    let mut m = JsonValue::obj();
    m.insert("render".into(), rec.to_json());
    m.insert(
        "file_path".into(),
        JsonValue::Str(file_path.to_string_lossy().to_string()),
    );
    m.insert(
        "saved_to".into(),
        saved_to.map(JsonValue::Str).unwrap_or(JsonValue::Null),
    );
    m.insert("download_url".into(), JsonValue::Str(url));
    tool_result(JsonValue::from_obj(m), false)
}

fn tool_list_renders(state: &AppState, sid: Option<&str>, args: &JsonValue) -> JsonValue {
    let pid = match resolve_project_id(state, sid, args) {
        Ok(p) => p,
        Err(e) => return tool_err(e),
    };
    let st = state.store.lock().unwrap();
    let proj = match st.load_project(&pid) {
        Ok(p) => p,
        Err(e) => return tool_err(e),
    };
    let rdir = match st.renders_dir(&proj.id) {
        Ok(d) => d,
        Err(e) => return tool_err(e),
    };
    let base_url = base_http_url(state);
    let mut arr = Vec::new();
    for r in proj.renders.iter().rev() {
        let mut obj = match r.to_json() {
            JsonValue::Object(x) => x,
            _ => JsonValue::obj(),
        };
        obj.insert(
            "file_path".into(),
            JsonValue::Str(rdir.join(&r.file_name).to_string_lossy().to_string()),
        );
        obj.insert(
            "download_url".into(),
            JsonValue::Str(format!(
                "{}/api/projects/{}/renders/{}?download=1",
                base_url, proj.id, r.file_name
            )),
        );
        arr.push(JsonValue::from_obj(obj));
    }
    let mut m = JsonValue::obj();
    m.insert("project_id".into(), JsonValue::Str(pid));
    m.insert("renders".into(), JsonValue::Array(arr));
    tool_result(JsonValue::from_obj(m), false)
}

fn tool_delete_render(state: &AppState, _sid: Option<&str>, args: &JsonValue) -> JsonValue {
    let Some(rid) = args.get_str("render_id").filter(|s| !s.trim().is_empty()) else {
        return tool_err("render_id is required");
    };
    if sanitize_id(rid).is_err() {
        return tool_err("Invalid render_id");
    }
    let pid = match require_project_id(args) {
        Ok(p) => p,
        Err(e) => return tool_err(e),
    };
    let st = state.store.lock().unwrap();
    let mut proj = match st.load_project(&pid) {
        Ok(p) => p,
        Err(e) => return tool_err(e),
    };
    let rdir = match st.renders_dir(&proj.id) {
        Ok(d) => d,
        Err(e) => return tool_err(e),
    };
    let before = proj.renders.len();
    let mut files_to_remove: Vec<PathBuf> = Vec::new();
    proj.renders.retain(|r| {
        if r.id == rid {
            files_to_remove.push(rdir.join(&r.file_name));
            false
        } else {
            true
        }
    });
    if proj.renders.len() == before {
        return tool_err(format!("Render not found: {}", rid));
    }
    proj.touch_project(now_unix_secs());
    if let Err(e) = st.save_project(&proj) {
        return tool_err(e);
    }
    for p in files_to_remove {
        if p.is_file() {
            let _ = fs::remove_file(p);
        }
    }
    let mut m = JsonValue::obj();
    m.insert("ok".into(), JsonValue::Bool(true));
    m.insert("deleted_render_id".into(), JsonValue::Str(rid.to_string()));
    tool_result(JsonValue::from_obj(m), false)
}

// ---------------------------------------------------------------------------
// Clean, concise, usage-only MCP tool manifest (zero internal architecture info)
// ---------------------------------------------------------------------------

fn prop(ty: &str, desc: &str) -> JsonValue {
    let mut m = JsonValue::obj();
    m.insert("type".into(), JsonValue::Str(ty.into()));
    m.insert("description".into(), JsonValue::Str(desc.into()));
    JsonValue::from_obj(m)
}

fn prop_enum(vals: &[&str], desc: &str) -> JsonValue {
    let mut m = JsonValue::obj();
    m.insert("type".into(), JsonValue::Str("string".into()));
    m.insert(
        "enum".into(),
        JsonValue::Array(vals.iter().map(|s| JsonValue::Str((*s).into())).collect()),
    );
    m.insert("description".into(), JsonValue::Str(desc.into()));
    JsonValue::from_obj(m)
}

fn prop_str_array(desc: &str) -> JsonValue {
    let mut items = JsonValue::obj();
    items.insert("type".into(), JsonValue::Str("string".into()));
    let mut m = JsonValue::obj();
    m.insert("type".into(), JsonValue::Str("array".into()));
    m.insert("items".into(), JsonValue::from_obj(items));
    m.insert("description".into(), JsonValue::Str(desc.into()));
    JsonValue::from_obj(m)
}

fn prop_str_enum_array(values: &[&str], desc: &str) -> JsonValue {
    let mut items = JsonValue::obj();
    items.insert("type".into(), JsonValue::Str("string".into()));
    items.insert(
        "enum".into(),
        JsonValue::Array(values.iter().map(|v| JsonValue::Str((*v).into())).collect()),
    );
    let mut m = JsonValue::obj();
    m.insert("type".into(), JsonValue::Str("array".into()));
    m.insert("items".into(), JsonValue::from_obj(items));
    m.insert("description".into(), JsonValue::Str(desc.into()));
    JsonValue::from_obj(m)
}

fn tool_def(
    name: &str,
    description: &str,
    properties: Vec<(&str, JsonValue)>,
    required: &[&str],
) -> JsonValue {
    let mut props = JsonValue::obj();
    for (k, v) in properties {
        props.insert(k.into(), v);
    }
    let mut schema = JsonValue::obj();
    schema.insert("type".into(), JsonValue::Str("object".into()));
    schema.insert("properties".into(), JsonValue::from_obj(props));
    if !required.is_empty() {
        schema.insert(
            "required".into(),
            JsonValue::Array(required.iter().map(|s| JsonValue::Str((*s).into())).collect()),
        );
    }
    let mut t = JsonValue::obj();
    t.insert("name".into(), JsonValue::Str(name.into()));
    t.insert("description".into(), JsonValue::Str(description.into()));
    t.insert("inputSchema".into(), JsonValue::from_obj(schema));
    JsonValue::from_obj(t)
}

pub fn tools_manifest() -> JsonValue {
    let manual_params_schema = {
        let mut mp = JsonValue::obj();
        mp.insert("model".into(), prop("string", "Model name ('auto', 'ref2va', 'ref2va-w6a8', 'fl2va', 'fl2va-w6a8', or filename)."));
        mp.insert("lora".into(), prop("string", "LoRA filename, 'auto', or 'none'."));
        mp.insert("lora_strength".into(), prop("number", "LoRA strength (default 1.0)."));
        mp.insert("lora_mode".into(), prop_enum(&["comfy", "bypass", "merge"], "LoRA application mode."));
        mp.insert("preset".into(), prop_enum(&["express3", "turbo4", "turbo8", "custom"], "Step preset."));
        mp.insert("steps".into(), prop("integer", "Step count when preset='custom'."));
        mp.insert("sampler".into(), prop_enum(&["euler", "res_multistep"], "Sampler algorithm."));
        mp.insert("scheduler".into(), prop_enum(&["simple", "beta", "normal"], "Noise scheduler."));
        mp.insert("attn".into(), prop_enum(&["dense-fp8-hq", "dense-fp8", "sparse", "exact"], "Attention mode."));
        mp.insert("previz_scale".into(), prop("number", "Reference video scale (0.5, 0.75, or 1.0)."));
        mp.insert("offload_layers".into(), prop("integer", "CPU offload layers (-1 for automatic)."));
        mp.insert("sigmas".into(), prop("string", "Comma-separated custom sigma schedule (optional)."));
        mp.insert("video_vae_int8".into(), prop("boolean", "Use fast INT8 Video VAE decoding."));
        mp.insert("fl2va_mode".into(), prop("boolean", "Enable FL2VA keyframe conditioning mode."));
        let mut m = JsonValue::obj();
        m.insert("type".into(), JsonValue::Str("object".into()));
        m.insert("description".into(), JsonValue::Str("Manual parameters used when param_mode='manual'.".into()));
        m.insert("properties".into(), JsonValue::from_obj(mp));
        JsonValue::from_obj(m)
    };

    JsonValue::Array(vec![
        tool_def(
            "list_gpus",
            "List available local and virtual-queue GPUs with free VRAM, active GPU selection, runtime flags (keep_model, rdna4_fast_mode), and loaded model status.",
            vec![],
            &[],
        ),
        tool_def(
            "configure_runtime",
            "Select the active GPU (local or virtual queue), configure runtime options (keep_model, rdna4_fast_mode), or explicitly unload loaded model memory. Switching GPUs does not unload other GPUs; unloading a GPU fails while that GPU has running or queued jobs.",
            vec![
                ("gpu_pci_bus", prop("string", "Target GPU ID (e.g. '07', '04', or virtual queue GPU ID 'pc-5070ti@01').")),
                ("keep_model", prop("boolean", "Keep model loaded after generation (true) or release memory after each run and immediately unload now (false).")),
                ("rdna4_fast_mode", prop("boolean", "Enable optional speed boost on AMD RDNA4 GPUs (default false; ignored on other GPUs).")),
                ("unload_now", prop("boolean", "Immediately unload the target GPU's loaded model.")),
                ("unload_all", prop("boolean", "Unload all idle GPUs that have no active or queued jobs.")),
            ],
            &[],
        ),
        tool_def(
            "list_virtual_queues",
            "List registered virtual queues (remote h3rust Studio instances), their connection status, and available GPU IDs.",
            vec![
                ("check_connection", prop("boolean", "Actively test connectivity and refresh remote GPU status (default true).")),
            ],
            &[],
        ),
        tool_def(
            "register_virtual_queue",
            "Register or update a remote h3rust Studio instance as a virtual queue. Its GPU(s) appear in list_gpus and can be targeted in configure_runtime and generate_video.",
            vec![
                ("id", prop("string", "Unique identifier for this virtual queue (lowercase letters, digits, '-' or '_'; e.g. 'pc-5070ti').")),
                ("url", prop("string", "Base URL of the remote h3rust Studio (e.g. 'http://192.168.1.50:7860').")),
                ("name", prop("string", "Optional display label for this virtual queue.")),
                ("gpu_pci_bus", prop("string", "Optional remote GPU PCI bus ID to expose only that GPU (omit to expose all GPUs on the remote PC).")),
                ("token", prop("string", "Optional authentication token (omit or pass empty/null for no authentication).")),
                ("enabled", prop("boolean", "Enable or disable this virtual queue (default true).")),
                ("test_connection", prop("boolean", "Check connectivity and discover remote GPUs immediately (default true).")),
            ],
            &["id", "url"],
        ),
        tool_def(
            "remove_virtual_queue",
            "Unregister a virtual queue by ID. Fails while jobs are running or queued on it.",
            vec![
                ("id", prop("string", "Virtual queue ID to remove.")),
            ],
            &["id"],
        ),
        tool_def(
            "get_enhancer_status",
            "Check whether the prompt enhancer is configured and reachable, along with its model and settings.",
            vec![
                ("check_connection", prop("boolean", "Actively test connectivity to the enhancer endpoint (default true).")),
            ],
            &[],
        ),
        tool_def(
            "enhance_prompt",
            "Enhance or translate a prompt (and optional negative prompt) using the configured prompt enhancer.",
            vec![
                ("project_id", prop("string", "Project ID (defaults to selected project).")),
                ("cut_id", prop("string", "Cut ID for context/materials (defaults to selected cut).")),
                ("prompt", prop("string", "Input prompt text (defaults to cut's prompt).")),
                ("negative_prompt", prop("string", "Optional negative prompt text.")),
                ("system_prompt", prop("string", "Optional system prompt text.")),
                ("enhance_style", prop_enum(&["h3_enhance", "h3_structured", "translate_faithful"], "Enhancement template.")),
                ("apply_to_cut", prop("boolean", "Save enhanced result onto the target cut (default false).")),
            ],
            &[],
        ),
        tool_def(
            "list_projects",
            "List all projects and indicate which project is currently selected.",
            vec![],
            &[],
        ),
        tool_def(
            "create_project",
            "Create a new project with default resolution and FPS.",
            vec![
                ("name", prop("string", "Project name.")),
                ("default_width", prop("integer", "Default video width (default 1280).")),
                ("default_height", prop("integer", "Default video height (default 704).")),
                ("default_fps", prop("integer", "Default FPS (default 24).")),
                ("select", prop("boolean", "Select the newly created project (default true).")),
            ],
            &["name"],
        ),
        tool_def(
            "select_project",
            "Select an active project by ID and return its compact cut summaries.",
            vec![
                ("project_id", prop("string", "Project ID to select.")),
                ("include_cuts", prop("boolean", "Include compact cut summaries (default true; set false to omit).")),
            ],
            &["project_id"],
        ),
        tool_def(
            "project_details",
            "Get or update project details (name, work_title, comment, script, script_history, previz_history, render size/FPS). Omit update fields to read; pass fields to fetch only selected keys.",
            vec![
                ("project_id", prop("string", "Project ID (default: selected).")),
                ("fields", prop_str_enum_array(PROJECT_DETAILS_FIELDS, "Keys to return (rejects unknown keys).")),
                ("expected_revision", prop("integer", "Preferred optimistic concurrency check; rejects with conflict if project revision changed.")),
                ("expected_updated_at", prop("string", "Legacy timestamp concurrency check (ISO-8601 UTC or Unix seconds).")),
                ("name", prop("string", "New project name.")),
                ("work_title", prop("string", "Work title.")),
                ("comment", prop("string", "Project comment (Markdown).")),
                ("script", prop("string", "Project script (Markdown).")),
                ("append_script_history", prop("string", "Append one timestamped Markdown entry to script_history.")),
                ("remove_script_history_id", prop("string", "Remove one script_history entry by id.")),
                ("append_previz_history", prop("string", "Append one timestamped Markdown entry to previz_history.")),
                ("remove_previz_history_id", prop("string", "Remove one previz_history entry by id.")),
                ("render_width", prop("integer", "Sequence render width (64-3840, even; also updates cut default_width). Pass null to clear.")),
                ("render_height", prop("integer", "Sequence render height (64-3840, even; also updates cut default_height). Pass null to clear.")),
                ("render_fps", prop("integer", "Sequence render FPS (1-120; also updates cut default_fps). Pass null to clear.")),
                ("default_width", prop("integer", "Cut default width override (256-1920, multiple of 32).")),
                ("default_height", prop("integer", "Cut default height override (256-1920, multiple of 32).")),
                ("default_fps", prop("integer", "Cut default FPS override (8-60).")),
            ],
            &[],
        ),
        tool_def(
            "project_review_summary",
            "Get a summary of project script/previz update histories and per-cut revision_history & review_notes. Defaults to compact counts/IDs (detail='summary'); pass detail='full' or format='markdown' for full text.",
            vec![
                ("project_id", prop("string", "Project ID (default: selected).")),
                ("detail", prop_enum(&["summary", "full"], "Response verbosity for json format (default 'summary'; pass 'full' for complete text).")),
                ("sections", prop_str_array("Sections to include: script, script_history, previz_history, cuts (default: script_history, previz_history, cuts).")),
                ("only_with_entries", prop("boolean", "Include only cuts that have revision_history or review_notes (default true).")),
                ("cut_filter", prop_enum(&["all", "review_notes", "revision_history"], "Filter cuts by entry type (default all).")),
                ("cut_numbers", {
                    let mut it = JsonValue::obj();
                    it.insert("type".into(), JsonValue::Str("integer".into()));
                    let mut a = JsonValue::obj();
                    a.insert("type".into(), JsonValue::Str("array".into()));
                    a.insert("items".into(), JsonValue::from_obj(it));
                    a.insert("description".into(), JsonValue::Str("Optional list of cut numbers to fetch full entries for.".into()));
                    JsonValue::from_obj(a)
                }),
                ("format", prop_enum(&["json", "markdown"], "Output format (default json).")),
            ],
            &[],
        ),
        tool_def(
            "backup_project",
            "Return a project backup ZIP download URL (optionally saving the ZIP to save_to). Choose whether to include generation history and sequence renders.",
            vec![
                ("project_id", prop("string", "Project ID (defaults to selected project).")),
                ("include_history", prop("boolean", "Include generated takes & outputs (default true).")),
                ("include_renders", prop("boolean", "Include sequence rendered videos (default false).")),
                ("save_to", prop("string", "Optional local file path or directory to save the ZIP directly.")),
            ],
            &[],
        ),
        tool_def(
            "delete_project",
            "Delete a project and all of its stored files.",
            vec![("project_id", prop("string", "Project ID to delete."))],
            &["project_id"],
        ),
        tool_def(
            "list_cuts",
            "List compact cut summaries ordered by cut number (excludes settings/long text). Supports scene/adoption/range/revision-diff filtering and selective fields.",
            vec![
                ("project_id", prop("string", "Project ID (defaults to selected project).")),
                ("scene_number", prop("string", "Filter by exact stored scene_number (e.g. '01', without UI 'S' prefix).")),
                ("adopted", prop("boolean", "Filter by adopted status.")),
                ("start_cut", prop("integer", "Minimum cut number (inclusive).")),
                ("end_cut", prop("integer", "Maximum cut number (inclusive).")),
                ("cut_numbers", {
                    let mut it = JsonValue::obj();
                    it.insert("type".into(), JsonValue::Str("integer".into()));
                    let mut a = JsonValue::obj();
                    a.insert("type".into(), JsonValue::Str("array".into()));
                    a.insert("items".into(), JsonValue::from_obj(it));
                    a.insert("description".into(), JsonValue::Str("Filter to specific cut numbers.".into()));
                    JsonValue::from_obj(a)
                }),
                ("since_revision", prop("integer", "Preferred diff cursor: return only cuts with revision > since_revision.")),
                ("since_updated_at", prop("string", "Return only cuts updated after this ISO-8601 UTC string (invalid values return error).")),
                ("fields", prop_str_enum_array(LIST_CUTS_FIELDS, "Keys to return per cut (rejects unknown keys).")),
            ],
            &[],
        ),
        tool_def(
            "create_cut",
            "Create a new cut in the project.",
            vec![
                ("project_id", prop("string", "Project ID (defaults to selected project).")),
                ("number", prop("integer", "Cut number (defaults to max + 1).")),
                ("name", prop("string", "Cut display name.")),
                ("scene_number", prop("string", "Optional stored scene_number (e.g. '01').")),
                ("scene_name", prop("string", "Optional scene name.")),
                ("adopted", prop("boolean", "Include in sequence renders (default true).")),
                ("select", prop("boolean", "Select the newly created cut (default true).")),
            ],
            &[],
        ),
        tool_def(
            "select_cut",
            "Select an active cut by cut_id or cut_number and return its current settings and adopted take.",
            vec![
                ("project_id", prop("string", "Project ID (defaults to selected project).")),
                ("cut_id", prop("string", "Cut ID.")),
                ("cut_number", prop("integer", "Cut number (alternative to cut_id).")),
            ],
            &[],
        ),
        tool_def(
            "update_cut",
            "Legacy compat: update a cut's number and/or name (prefer cut_details for new clients).",
            vec![
                ("project_id", prop("string", "Project ID (defaults to selected project).")),
                ("cut_id", prop("string", "Cut ID (defaults to selected cut).")),
                ("cut_number", prop("integer", "Existing cut number if cut_id is omitted.")),
                ("expected_revision", prop("integer", "Optimistic concurrency check; rejects with conflict if cut revision changed.")),
                ("expected_updated_at", prop("string", "Legacy timestamp concurrency check.")),
                ("number", prop("integer", "New cut number.")),
                ("name", prop("string", "New cut name.")),
            ],
            &[],
        ),
        tool_def(
            "cut_details",
            "Get or update cut details. Single-cut mode reads/writes; batch selectors (cut_numbers/cut_ids/filter_scene) are strictly read-only. Pass fields to minimize payload.",
            vec![
                ("project_id", prop("string", "Project ID (default: selected).")),
                ("cut_id", prop("string", "Cut ID (default: selected).")),
                ("cut_number", prop("integer", "Cut number (alternative to cut_id).")),
                ("cut_numbers", {
                    let mut it = JsonValue::obj();
                    it.insert("type".into(), JsonValue::Str("integer".into()));
                    let mut a = JsonValue::obj();
                    a.insert("type".into(), JsonValue::Str("array".into()));
                    a.insert("items".into(), JsonValue::from_obj(it));
                    a.insert("description".into(), JsonValue::Str("Batch read-only: return details for these cut numbers.".into()));
                    JsonValue::from_obj(a)
                }),
                ("cut_ids", prop_str_array("Batch read-only: return details for these cut IDs.")),
                ("filter_scene", prop("string", "Batch read-only: exact stored scene_number (e.g. '01', without UI 'S' prefix).")),
                ("fields", prop_str_enum_array(CUT_DETAILS_FIELDS, "Keys to return (rejects unknown keys; active_take_id/settings are in list_cuts).")),
                ("expected_revision", prop("integer", "Preferred optimistic concurrency check; rejects with conflict if cut revision changed.")),
                ("expected_updated_at", prop("string", "Legacy timestamp concurrency check (ISO-8601 UTC or Unix seconds).")),
                ("number", prop("integer", "New cut number.")),
                ("name", prop("string", "New cut name.")),
                ("scene_number", prop("string", "Stored scene number (e.g. '01').")),
                ("scene_name", prop("string", "Scene name.")),
                ("script", prop("string", "Script text.")),
                ("dialogue", {
                    let mut ip = JsonValue::obj();
                    ip.insert("id".into(), prop("string", "Optional unique dialogue ID within this cut."));
                    ip.insert("speaker".into(), prop("string", "Speaker name."));
                    ip.insert("text".into(), prop("string", "Spoken line text."));
                    ip.insert("acting".into(), prop("string", "Acting/stage direction."));
                    ip.insert("timecode".into(), prop("string", "Optional script timecode label (e.g. '00:12+04')."));
                    ip.insert("start_sec".into(), prop("number", "Cut-relative start time in seconds (>= 0, inclusive)."));
                    ip.insert("end_sec".into(), prop("number", "Cut-relative end time in seconds (>= start_sec, inclusive)."));
                    ip.insert("emotion_tags".into(), prop_str_array("Emotion tags."));
                    ip.insert("style_tags".into(), prop_str_array("Style tags."));
                    let mut item = JsonValue::obj();
                    item.insert("type".into(), JsonValue::Str("object".into()));
                    item.insert("properties".into(), JsonValue::from_obj(ip));
                    let mut m = JsonValue::obj();
                    m.insert("type".into(), JsonValue::Str("array".into()));
                    m.insert("items".into(), JsonValue::from_obj(item));
                    m.insert("description".into(), JsonValue::Str("Structured dialogue array (unique id, 0 <= start_sec <= end_sec). Plain string also accepted.".into()));
                    JsonValue::from_obj(m)
                }),
                ("sound_effects", prop("string", "Sound effects and their prompts (Markdown).")),
                ("sfx_files", {
                    let mut m = JsonValue::obj();
                    m.insert("type".into(), JsonValue::Str("array".into()));
                    m.insert("description".into(), JsonValue::Str("Named SFX WAV entries [{name, asset, prompt?}].".into()));
                    JsonValue::from_obj(m)
                }),
                ("revision_history", prop("string", "Replace revision history text.")),
                ("append_revision", prop("string", "Append one timestamped line to revision_history.")),
                ("review_notes", prop("string", "Replace review notes / retake reasons (Markdown).")),
                ("append_review_note", prop("string", "Append one timestamped line to review_notes.")),
                ("comment", prop("string", "Cut comment.")),
                ("adopted", prop("boolean", "Include this cut in sequence renders (default true).")),
            ],
            &[],
        ),
        tool_def(
            "delete_cut",
            "Remove a cut from the cut list (existing history takes remain preserved).",
            vec![
                ("project_id", prop("string", "Project ID (defaults to selected project).")),
                ("cut_id", prop("string", "Cut ID (defaults to selected cut).")),
                ("cut_number", prop("integer", "Cut number (alternative to cut_id).")),
            ],
            &[],
        ),
        tool_def(
            "list_presets",
            "List available system prompt presets, auto parameter profiles, installed models, LoRAs, and audio/enhance modes.",
            vec![],
            &[],
        ),
        tool_def(
            "configure_cut",
            "Update generation settings on a cut: resolution, duration, prompts, enhancer options, sampling, and auto/manual parameter controls. Returns the resolved execution plan.",
            vec![
                ("project_id", prop("string", "Project ID (defaults to selected project).")),
                ("cut_id", prop("string", "Cut ID (defaults to selected cut).")),
                ("cut_number", prop("integer", "Cut number (alternative to cut_id).")),
                ("expected_revision", prop("integer", "Preferred optimistic concurrency check; rejects with conflict if cut revision changed.")),
                ("expected_updated_at", prop("string", "Legacy timestamp concurrency check.")),
                ("width", prop("integer", "Video width in pixels (multiple of 32, 256..1920).")),
                ("height", prop("integer", "Video height in pixels (multiple of 32, 256..1920).")),
                ("duration_mode", prop_enum(&["frames", "seconds"], "Specify duration by frames or seconds.")),
                ("frames", prop("integer", "Frame count (5..362 standard, or up to 1569 when context_windows is 'on'/'auto'; aligned to H3 17k+5 grid).")),
                ("duration_sec", prop("number", "Duration in seconds (0.2..20.0 standard, or up to 66.0 when context_windows is 'on'/'auto').")),
                ("fps", prop("integer", "Frames per second (8..60).")),
                ("seed", prop("integer", "Random seed.")),
                ("cfg", prop("number", "CFG scale (1.0 for Turbo; >1.0 enables negative prompt).")),
                ("system_prompt_id", prop("string", "System prompt preset ID from list_presets.")),
                ("system_prompt", prop("string", "Custom system prompt text.")),
                ("prompt", prop("string", "Main scene/action/audio prompt.")),
                ("negative_prompt", prop("string", "Negative prompt (effective when cfg > 1.0).")),
                ("auto_enhance", prop("boolean", "Automatically enhance prompt at generation time (default false).")),
                ("enhance_style", prop_enum(&["h3_enhance", "h3_structured", "translate_faithful"], "Prompt enhancement style.")),
                ("enhanced_prompt", prop("string", "Pre-enhanced English prompt override (or null to clear).")),
                ("enhanced_negative_prompt", prop("string", "Pre-enhanced English negative prompt override (or null to clear).")),
                ("audio_mode", prop_enum(&["auto", "dialogue", "lock", "silence"], "Audio generation/conditioning mode.")),
                ("param_mode", prop_enum(&["auto", "manual"], "Automatic profile mode or manual detailed parameters.")),
                ("priority", prop_enum(&["fastest", "speed", "balanced", "quality", "max_quality"], "Automatic profile when param_mode='auto'.")),
                ("model", prop("string", "Model override in both auto and manual modes ('auto', 'ref2va', 'ref2va-w6a8', 'fl2va', 'fl2va-w6a8', or filename from list_presets.models.diffusion_files).")),
                ("lora", prop("string", "Primary LoRA in both auto and manual modes ('auto', 'none', or filename from list_presets.models.lora_files).")),
                ("lora_strength", prop("number", "Primary LoRA strength (default 1.0).")),
                ("lora_mode", prop_enum(&["comfy", "bypass", "merge"], "Primary LoRA application mode (default comfy).")),
                ("extra_lora", prop("string", "Additional LoRA stacked on top of auto/primary LoRA ('none' or filename from list_presets.models.lora_files).")),
                ("extra_lora_strength", prop("number", "Additional LoRA strength (default 1.0).")),
                ("extra_lora_mode", prop_enum(&["comfy", "bypass", "merge"], "Additional LoRA application mode (default comfy).")),
                ("extra_loras", {
                    let mut ip = JsonValue::obj();
                    ip.insert("lora".into(), prop("string", "LoRA filename from list_presets.models.lora_files."));
                    ip.insert("strength".into(), prop("number", "Strength (default 1.0)."));
                    ip.insert("mode".into(), prop_enum(&["comfy", "bypass", "merge"], "Application mode (default comfy)."));
                    let mut item = JsonValue::obj();
                    item.insert("type".into(), JsonValue::Str("object".into()));
                    item.insert("properties".into(), JsonValue::from_obj(ip));
                    item.insert("required".into(), JsonValue::Array(vec![JsonValue::Str("lora".into())]));
                    let mut m = JsonValue::obj();
                    m.insert("type".into(), JsonValue::Str("array".into()));
                    m.insert("items".into(), JsonValue::from_obj(item));
                    m.insert("description".into(), JsonValue::Str("Optional list of additional stacked LoRAs.".into()));
                    JsonValue::from_obj(m)
                }),
                ("seed_manual_from_auto", prop("boolean", "Initialize manual_params from the current auto profile before applying manual_params overrides.")),
                ("context_windows", prop_enum(&["off", "auto", "on"], "Optional sliding-window long-clip generation ('off' default, 'auto' when > cw_length, 'on' force).")),
                ("cw_length", prop("integer", "Context window length in frames, 17k+5 (default 209).")),
                ("cw_overlap", prop("integer", "Context window overlap in frames, 17k+5 (default 39).")),
                ("cw_carry", prop("integer", "Sequential carry anchor frames, 17k+5 (default 22).")),
                ("cw_seq_steps", prop("integer", "Sequential carry steps before joint pyramid fusion (null = auto).")),
                ("cw_prompts", prop_str_array("Optional per-window prompts [W0, W1, ...] for context_windows.")),
                ("cw_windows", {
                    let mut ip = JsonValue::obj();
                    ip.insert("prompt".into(), prop("string", "Per-window prompt."));
                    ip.insert("ref_images".into(), prop_str_array("Asset IDs of reference images for this window (max 9)."));
                    ip.insert("ref_videos".into(), prop_str_array("Asset IDs of reference videos for this window (max 3)."));
                    let mut item = JsonValue::obj();
                    item.insert("type".into(), JsonValue::Str("object".into()));
                    item.insert("properties".into(), JsonValue::from_obj(ip));
                    let mut m = JsonValue::obj();
                    m.insert("type".into(), JsonValue::Str("array".into()));
                    m.insert("items".into(), JsonValue::from_obj(item));
                    m.insert("description".into(), JsonValue::Str("Per-window overrides [W0, W1, ...] for context_windows (prompt, ref_images, ref_videos).".into()));
                    JsonValue::from_obj(m)
                }),
                ("guide_video_take_id", prop("string", "Optional completed take ID whose tail frames + audio serve as frame-0 continuation anchor (null to clear).")),
                ("guide_video_frames", prop("integer", "Tail frame count for guide_video_take_id (default 22 = 17*1+5).")),
                ("manual_params", manual_params_schema),
            ],
            &[],
        ),
        tool_def(
            "set_cut_materials",
            "Assign, append, toggle enable/disable, extract, or clear cut materials (first_key, last_key, keys, ref_images, ref_videos, audio).",
            vec![
                ("project_id", prop("string", "Project ID (defaults to selected project).")),
                ("cut_id", prop("string", "Cut ID (defaults to selected cut).")),
                ("cut_number", prop("integer", "Cut number (alternative to cut_id).")),
                ("expected_revision", prop("integer", "Preferred optimistic concurrency check; rejects with conflict if cut revision changed.")),
                ("expected_updated_at", prop("string", "Legacy timestamp concurrency check.")),
                ("slot", prop_enum(&["first_key", "last_key", "keys", "ref_images", "ref_videos", "audio"], "Target material slot.")),
                ("action", prop_enum(&["set", "add", "clear", "enable", "disable", "extract_prev_cut_last", "extract_next_cut_first", "extract_from_take"], "Operation (default 'set'). 'enable'/'disable' toggles use in generation without removing.")),
                ("file_path", prop("string", "Local file path to attach.")),
                ("file_paths", prop_str_array("Multiple local file paths (ref_images / ref_videos).")),
                ("asset_id", prop("string", "Existing asset ID (SHA-256) to attach or target for enable/disable.")),
                ("asset_ids", prop_str_array("Multiple existing asset IDs to attach or target for enable/disable.")),
                ("data_base64", prop("string", "Base64 file content (alternative to file_path).")),
                ("filename", prop("string", "Filename with extension for data_base64.")),
                ("frame_idx", prop("integer", "0-based frame index for slot='keys' (must be < aligned frames) or extract_mode='frame'.")),
                ("index", prop("integer", "0-based item index for enable/disable on ref_images/ref_videos.")),
                ("indices", {
                    let mut it = JsonValue::obj();
                    it.insert("type".into(), JsonValue::Str("integer".into()));
                    let mut a = JsonValue::obj();
                    a.insert("type".into(), JsonValue::Str("array".into()));
                    a.insert("items".into(), JsonValue::from_obj(it));
                    a.insert("description".into(), JsonValue::Str("0-based indices (ref_images/ref_videos) or frame numbers (keys) for enable/disable. Omit to toggle all in slot.".into()));
                    JsonValue::from_obj(a)
                }),
                ("strength", prop("number", "Optional guide strength for slot='keys' (default 1.0).")),
                ("keys", {
                    let mut item_props = JsonValue::obj();
                    item_props.insert("frame_idx".into(), prop("integer", "0-based frame index (< aligned frames)."));
                    item_props.insert("file_path".into(), prop("string", "Local image path."));
                    item_props.insert("asset_id".into(), prop("string", "Existing asset ID (SHA-256)."));
                    item_props.insert("data_base64".into(), prop("string", "Base64 image bytes."));
                    item_props.insert("filename".into(), prop("string", "Filename for data_base64."));
                    item_props.insert("strength".into(), prop("number", "Optional strength (default 1.0)."));
                    let mut item_schema = JsonValue::obj();
                    item_schema.insert("type".into(), JsonValue::Str("object".into()));
                    item_schema.insert("properties".into(), JsonValue::from_obj(item_props));
                    item_schema.insert("required".into(), JsonValue::Array(vec![JsonValue::Str("frame_idx".into())]));
                    let mut arr_schema = JsonValue::obj();
                    arr_schema.insert("type".into(), JsonValue::Str("array".into()));
                    arr_schema.insert("items".into(), JsonValue::from_obj(item_schema));
                    arr_schema.insert("description".into(), JsonValue::Str("Batch keyframes for slot='keys' (set/add).".into()));
                    JsonValue::from_obj(arr_schema)
                }),
                ("source_take_id", prop("string", "Source take ID for action='extract_from_take'.")),
                ("extract_mode", prop_enum(&["first", "last", "time", "frame"], "Frame position for action='extract_from_take'.")),
                ("time_sec", prop("number", "Timestamp in seconds for extract_mode='time'.")),
                ("audio_mode", prop_enum(&["auto", "dialogue", "lock", "silence"], "Audio mode when slot='audio'.")),
            ],
            &["slot"],
        ),
        tool_def(
            "asset_prompt",
            "Get or set prompt and negative_prompt stored on a keyframe, reference image, or SFX asset. Omit update fields to read.",
            vec![
                ("project_id", prop("string", "Project ID (default: selected).")),
                ("asset_id", prop("string", "Asset ID (SHA-256).")),
                ("prompt", prop("string", "Generation prompt text (Markdown ok).")),
                ("negative_prompt", prop("string", "Negative prompt text (Markdown ok).")),
            ],
            &["asset_id"],
        ),
        tool_def(
            "generate_video",
            "Generate a video for a cut on the selected (or specified) GPU. Use mode='queue' to enqueue immediately on that GPU's queue, or mode='sync' to wait until completion with streaming progress updates.",
            vec![
                ("project_id", prop("string", "Project ID (defaults to selected project).")),
                ("cut_id", prop("string", "Cut ID (defaults to selected cut).")),
                ("cut_number", prop("integer", "Cut number (alternative to cut_id).")),
                ("mode", prop_enum(&["queue", "sync"], "Execution mode: 'queue' (return immediately) or 'sync' (wait until done). Default 'queue'.")),
                ("gpu_pci_bus", prop("string", "Override GPU PCI bus ID for this job.")),
                ("keep_model", prop("boolean", "Override keep_model for this job.")),
                ("rdna4_fast_mode", prop("boolean", "Override rdna4_fast_mode for this job (AMD RDNA4 GPUs only).")),
                ("auto_enhance", prop("boolean", "Override auto_enhance for this job.")),
                ("enhance_style", prop_enum(&["h3_enhance", "h3_structured", "translate_faithful"], "Override prompt enhancement style.")),
                ("seed", prop("integer", "Override seed for this job.")),
                ("cfg", prop("number", "Override CFG scale for this job.")),
                ("priority", prop_enum(&["fastest", "speed", "balanced", "quality", "max_quality"], "Override auto priority for this job.")),
                ("model", prop("string", "Override DiT model for this job ('auto' or filename/preset).")),
                ("lora", prop("string", "Override primary LoRA for this job ('auto', 'none', or filename).")),
                ("extra_lora", prop("string", "Optional extra LoRA stacked on top of primary/auto LoRA for this job.")),
                ("prompt", prop("string", "Override prompt for this job.")),
                ("negative_prompt", prop("string", "Override negative prompt for this job.")),
                ("timeout_sec", prop("integer", "Max wait seconds when mode='sync' (default 1800).")),
            ],
            &[],
        ),
        tool_def(
            "get_queue",
            "Get per-GPU queue status, or inspect a specific job_id (falls back to persisted takes after server restarts).",
            vec![
                ("gpu_pci_bus", prop("string", "Filter results to a single GPU PCI bus ID.")),
                ("job_id", prop("string", "Inspect detailed status for a specific job ID (or persisted take after restart).")),
            ],
            &[],
        ),
        tool_def(
            "cancel_generation",
            "Cancel a running or queued generation job by job_id, or clear all waiting jobs (optionally scoped to one GPU).",
            vec![
                ("job_id", prop("string", "Job ID to cancel.")),
                ("clear_waiting", prop("boolean", "Cancel waiting jobs instead of a single job_id. Requires gpu_pci_bus or all=true.")),
                ("gpu_pci_bus", prop("string", "Limit clear_waiting to a single GPU PCI bus ID.")),
                ("all", prop("boolean", "Required with clear_waiting=true when clearing all GPUs.")),
            ],
            &[],
        ),
        tool_def(
            "list_takes",
            "List generation history takes. Returns compact summaries by default; pass detail='full' or fields for prompts/parameters/materials.",
            vec![
                ("project_id", prop("string", "Project ID (defaults to selected project).")),
                ("take_id", prop("string", "Filter to a specific take ID.")),
                ("cut_id", prop("string", "Filter by cut ID.")),
                ("cut_number", prop("integer", "Filter by cut number.")),
                ("status", prop_enum(&["done", "running", "queued", "failed", "cancelled"], "Filter by take status.")),
                ("detail", prop_enum(&["summary", "full"], "Response verbosity (default 'summary').")),
                ("fields", prop_str_enum_array(LIST_TAKES_FIELDS, "Select specific keys per take (rejects unknown keys).")),
                ("limit", prop("integer", "Maximum items to return (default 50, max 200).")),
            ],
            &[],
        ),
        tool_def(
            "select_take",
            "Select or adopt a take from history on its cut (keeping current GPU selection). Bumps cut revision when active_take_id or settings change.",
            vec![
                ("project_id", prop("string", "Project ID (defaults to selected project).")),
                ("take_id", prop("string", "Take ID to select.")),
                ("expected_revision", prop("integer", "Optional optimistic concurrency check against the cut's revision.")),
                ("expected_updated_at", prop("string", "Legacy timestamp concurrency check.")),
                ("adopt", prop("boolean", "Adopt this take as the cut's active take for sequence rendering when status='done' (default true).")),
                ("restore_settings", prop("boolean", "Overwrite the cut's saved generation settings and materials with this take's historical parameters (default false).")),
            ],
            &["take_id"],
        ),
        tool_def(
            "upload_take_video",
            "Upload an externally corrected video as a completed take for a cut and optionally adopt it for playback and sequence rendering.",
            vec![
                ("project_id", prop("string", "Project ID (defaults to selected project).")),
                ("cut_id", prop("string", "Target cut ID.")),
                ("cut_number", prop("integer", "Target cut number (alternative to cut_id).")),
                ("file_path", prop("string", "Local path to video file (MP4/MOV/MKV/WEBM).")),
                ("data_base64", prop("string", "Base64-encoded video bytes (alternative to file_path).")),
                ("filename", prop("string", "Original filename (e.g. 'cut01_fixed.mp4').")),
                ("adopt", prop("boolean", "Adopt as cut's active take (default true).")),
                ("note", prop("string", "Short label shown in take history.")),
                ("expected_revision", prop("integer", "Optimistic concurrency check against cut revision.")),
            ],
            &[],
        ),
        tool_def(
            "delete_takes",
            "Delete history takes by ID. Adopted, running, and queued takes are protected and skipped.",
            vec![
                ("project_id", prop("string", "Project ID (defaults to selected project).")),
                ("take_ids", prop_str_array("List of take IDs to delete.")),
            ],
            &["take_ids"],
        ),
        tool_def(
            "download_media",
            "Download a generated video (preview/master), audio, thumbnail, cut material asset (keyframe/reference image/reference video/audio), or rendered sequence video. Copies to save_to when specified and always returns file_path and download_url.",
            vec![
                ("project_id", prop("string", "Project ID (defaults to selected project).")),
                ("target", prop_enum(&["take_video_preview", "take_video_master", "take_audio", "take_thumb", "asset", "render"], "Media type to download.")),
                ("take_id", prop("string", "Take ID (required for take_* targets).")),
                ("asset_id", prop("string", "Asset ID (required when target='asset').")),
                ("render_id", prop("string", "Render ID (required when target='render').")),
                ("save_to", prop("string", "Local destination file path or directory to copy the file into.")),
                ("include_base64", prop("boolean", "Include Base64 content in the response (files <= 10 MiB only; default false).")),
            ],
            &["target"],
        ),
        tool_def(
            "sequence_edit",
            "Inspect or edit sequence rendering plan: per-cut start/end trim and pad/crop fit_mode, plus external video inserts (opening, after_cut, ending).",
            vec![
                ("project_id", prop("string", "Project ID (default: selected).")),
                ("expected_revision", prop("integer", "Preferred optimistic concurrency check for mutations.")),
                ("expected_updated_at", prop("string", "Legacy timestamp concurrency check for mutations.")),
                ("action", prop_enum(&["get", "set_cut", "add_insert", "update_insert", "remove_insert"], "Operation (default: get).")),
                ("cut_id", prop("string", "Target cut ID (filters cuts on get; target for set_cut).")),
                ("cut_number", prop("integer", "Target cut number (filters cuts on get; target for set_cut).")),
                ("cut_numbers", {
                    let mut it = JsonValue::obj();
                    it.insert("type".into(), JsonValue::Str("integer".into()));
                    let mut a = JsonValue::obj();
                    a.insert("type".into(), JsonValue::Str("array".into()));
                    a.insert("items".into(), JsonValue::from_obj(it));
                    a.insert("description".into(), JsonValue::Str("Filter to specific cut numbers on action='get'.".into()));
                    JsonValue::from_obj(a)
                }),
                ("clear", prop("boolean", "For set_cut: reset trim and fit_mode to default.")),
                ("insert_id", prop("string", "Insert clip ID for update_insert / remove_insert.")),
                ("file_path", prop("string", "Local video file path to upload for add_insert / update_insert.")),
                ("asset_id", prop("string", "Existing project video asset ID for add_insert / update_insert.")),
                ("data_base64", prop("string", "Base64 video payload for add_insert / update_insert.")),
                ("filename", prop("string", "Filename when using data_base64.")),
                ("name", prop("string", "Display name for external video insert.")),
                ("position", prop_enum(&["opening", "after_cut", "ending"], "Insert placement.")),
                ("after_cut_id", prop("string", "Anchor cut ID when position='after_cut'.")),
                ("after_cut_number", prop("integer", "Anchor cut number when position='after_cut'.")),
                ("order", prop("integer", "Sort order among inserts at the same placement.")),
                ("enabled", prop("boolean", "Include insert in sequence rendering (default true).")),
                ("trim_start_sec", prop("number", "Clip start trim in seconds (null to clear).")),
                ("trim_end_sec", prop("number", "Clip end trim in seconds (null to clear).")),
                ("fit_mode", prop_enum(&["pad", "crop"], "Aspect-ratio fit mode (default pad).")),
            ],
            &[],
        ),
        tool_def(
            "render_sequence",
            "Concatenate adopted cuts (adopted=true) and enabled external inserts from start_cut through end_cut using project render size/FPS, saved trims, and pad/crop settings.",
            vec![
                ("project_id", prop("string", "Project ID (defaults to selected project).")),
                ("start_cut", prop("integer", "Starting cut number (inclusive).")),
                ("end_cut", prop("integer", "Ending cut number (inclusive).")),
                ("name", prop("string", "Output sequence name (optional).")),
                ("include_inserts", prop("boolean", "Include enabled external inserts (default true).")),
                ("width", prop("integer", "Optional output width override.")),
                ("height", prop("integer", "Optional output height override.")),
                ("fps", prop("integer", "Optional output FPS override.")),
                ("out_overrides", prop("object", "Optional map of cut_id -> trim end seconds.")),
                ("save_to", prop("string", "Optional local path or directory to copy the rendered MP4 into.")),
            ],
            &["start_cut", "end_cut"],
        ),
        tool_def(
            "list_renders",
            "List completed sequence renders with durations, segment details, file paths, and download URLs.",
            vec![("project_id", prop("string", "Project ID (defaults to selected project)."))],
            &[],
        ),
        tool_def(
            "delete_render",
            "Delete a rendered sequence video by render_id.",
            vec![
                ("project_id", prop("string", "Project ID (defaults to selected project).")),
                ("render_id", prop("string", "Render ID to delete.")),
            ],
            &["render_id"],
        ),
    ])
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn manifest_is_nonempty_and_unique() {
        let m = tools_manifest();
        let arr = m.as_array().expect("tools array");
        assert!(arr.len() >= 25);
        let mut seen = std::collections::HashSet::new();
        for t in arr {
            let name = t.get_str("name").expect("tool name");
            assert!(seen.insert(name.to_string()), "duplicate tool name: {}", name);
            assert!(t.get_str("description").is_some_and(|d| !d.is_empty()));
            assert!(t.get("inputSchema").is_some());
        }
    }

    #[test]
    fn base64_roundtrip() {
        let orig = b"h3rust-mcp-streamable-http-test-\x00\xff\x7f";
        let enc = enhancer::base64_encode(orig);
        let dec = enhancer::base64_decode(&enc).expect("decode");
        assert_eq!(dec, orig);
    }

    #[test]
    fn take_assets_keys_roundtrip_sorted_and_deduped() {
        let raw = json::parse_json(
            r#"{
                "ref_images": ["aaa111"],
                "ref_videos": [],
                "first_key": null,
                "last_key": null,
                "keys": [
                    {"asset": "ccc333", "frame_idx": 126},
                    {"asset": "aaa111", "frame_idx": 0, "strength": 1.0},
                    {"asset": "bbb222", "frame_idx": 42},
                    {"asset": "ddd444", "frame_idx": 42}
                ]
            }"#,
        )
        .expect("parse");
        let parsed = TakeAssets::from_json(&raw);
        // Same image allowed in BOTH ref_images and keys[frame_idx=0]
        assert_eq!(parsed.ref_images, vec!["aaa111".to_string()]);
        // Sorted ascending, duplicate frame 42 resolved to last entry
        assert_eq!(parsed.keys.len(), 3);
        assert_eq!(parsed.keys[0].frame_idx, 0);
        assert_eq!(parsed.keys[0].asset, "aaa111");
        assert_eq!(parsed.keys[1].frame_idx, 42);
        assert_eq!(parsed.keys[1].asset, "ddd444");
        assert_eq!(parsed.keys[2].frame_idx, 126);
        assert_eq!(parsed.keys[2].asset, "ccc333");
        // RoPE cond_t offset matches (5/3) * frame_idx
        assert!((parsed.keys[2].cond_t_offset() - 210.0).abs() < 1e-4);

        let re = parsed.to_json();
        let reparsed = TakeAssets::from_json(&re);
        assert_eq!(reparsed.keys.len(), 3);
        assert_eq!(reparsed.keys[1].frame_idx, 42);
        assert_eq!(reparsed.keys[1].asset, "ddd444");
    }

    #[test]
    fn filter_disabled_assets_excludes_unchecked_items() {
        let raw = json::parse_json(
            r#"{
                "first_key": "fk1",
                "last_key": "lk1",
                "keys": [
                    {"asset": "k10", "frame_idx": 10},
                    {"asset": "k20", "frame_idx": 20}
                ],
                "ref_images": ["img0", "img1", "img2"],
                "ref_videos": ["vid0", "vid1"],
                "audio": "aud0"
            }"#,
        )
        .expect("parse assets");
        let assets = TakeAssets::from_json(&raw);
        let dm = json::parse_json(
            r#"{
                "first_key": true,
                "last_key": false,
                "keys": [10],
                "ref_images": [0, 2],
                "ref_videos": [1]
            }"#,
        )
        .expect("parse dm");
        let filtered = filter_disabled_assets(&assets, Some(&dm));
        assert_eq!(filtered.first_key, None);
        assert_eq!(filtered.last_key.as_deref(), Some("lk1"));
        assert_eq!(filtered.keys.len(), 1);
        assert_eq!(filtered.keys[0].frame_idx, 20);
        assert_eq!(filtered.ref_images, vec!["img1".to_string()]);
        assert_eq!(filtered.ref_videos, vec!["vid0".to_string()]);
        assert_eq!(filtered.audio.as_deref(), Some("aud0"));
    }

    #[test]
    fn details_iso_format_and_revision_append() {
        assert_eq!(format_unix_iso(0), "");
        assert_eq!(format_unix_iso(1_700_000_000), "2023-11-14T22:13:20Z");
        let r1 = append_revision_line("", "初稿作成", 1_700_000_000);
        assert_eq!(r1, "2023-11-14T22:13:20Z 初稿作成");
        let r2 = append_revision_line(&r1, "表情修正", 1_700_000_060);
        assert_eq!(r2, "2023-11-14T22:13:20Z 初稿作成\n2023-11-14T22:14:20Z 表情修正");

        let legacy_cut = json::parse_json(r#"{"id":"cut_1","number":3,"name":"Cut 3","created_at":1700000000}"#)
            .expect("legacy cut");
        let c = CutRecord::from_json(&legacy_cut).expect("parse cut");
        assert_eq!(c.scene_number, "");
        assert!(c.adopted);
        assert_eq!(c.updated_at, 1_700_000_000);

        let dl_in = json::parse_json(
            r#"[{"speaker":"Selen","text":"Hi","emotion_tags":["calm"," sleepy "],"style_tags":["whisper"]}]"#,
        )
        .expect("dl json");
        let encoded = encode_dialogue_param(&dl_in).expect("encode dialogue");
        let decoded = dialogue_json_value(&encoded);
        let arr = decoded.as_array().expect("decoded array");
        assert_eq!(arr.len(), 1);
        assert_eq!(arr[0].get_str("speaker"), Some("Selen"));
        assert_eq!(arr[0].get_str("text"), Some("Hi"));
    }

    #[test]
    fn backup_restore_backward_compat_and_new_fields_roundtrip() {
        // Legacy project.json without any of the newly added fields must parse cleanly
        let legacy = json::parse_json(
            r#"{
                "id":"proj_old","name":"OldProj","created_at":1700000000,"updated_at":1700000100,
                "assets":{"h1":{"id":"h1","kind":"keyframe","orig_name":"k.png","ext":"png","size":10,"created_at":1700000000}},
                "cuts":[{"id":"c1","number":0,"name":"Cut 0","created_at":1700000000}]
            }"#,
        )
        .expect("parse legacy");
        let p_old = ProjectData::from_json(&legacy).expect("legacy ProjectData");
        assert_eq!(p_old.work_title, "");
        assert_eq!(p_old.comment, "");
        assert_eq!(p_old.assets["h1"].prompt, "");
        assert_eq!(p_old.cuts[0].scene_number, "");
        assert_eq!(p_old.cuts[0].dialogue, "");
        assert_eq!(p_old.cuts[0].sound_effects, "");
        assert!(p_old.cuts[0].sfx_files.is_empty());
        assert!(p_old.cuts[0].adopted);
        assert_eq!(p_old.cuts[0].updated_at, 1_700_000_000);

        // New fields roundtrip cleanly and SFX asset is retained in history-less backup filter
        let mut p_new = p_old.clone();
        p_new.work_title = "EP01".into();
        p_new.comment = "note".into();
        p_new.assets.get_mut("h1").unwrap().prompt = "anime girl".into();
        p_new.assets.insert(
            "sfx1".into(),
            crate::store::AssetMeta {
                id: "sfx1".into(),
                kind: "audio".into(),
                orig_name: "door.wav".into(),
                ext: "wav".into(),
                size: 42,
                created_at: 1_700_000_000,
                prompt: "wooden door creak".into(),
                negative_prompt: "noise".into(),
            },
        );
        p_new.cuts[0].sfx_files.push(SfxFileEntry {
            name: "扉".into(),
            asset: "sfx1".into(),
            prompt: String::new(),
        });
        p_new.cuts[0].adopted = false;
        let round = ProjectData::from_json(&p_new.to_json()).expect("roundtrip");
        assert_eq!(round.work_title, "EP01");
        assert_eq!(round.assets["h1"].prompt, "anime girl");
        assert_eq!(round.assets["sfx1"].prompt, "wooden door creak");
        assert_eq!(round.assets["sfx1"].negative_prompt, "noise");
        assert_eq!(round.cuts[0].sfx_files.len(), 1);
        assert_eq!(round.cuts[0].sfx_files[0].asset, "sfx1");
        assert!(!round.cuts[0].adopted);
        let kept = crate::collect_cut_referenced_asset_ids(&round);
        assert!(kept.contains("sfx1"));
    }

    #[test]
    fn sequence_edit_roundtrip_legacy_compat_and_filters() {
        // Legacy project.json without render_* or sequence_edit parses cleanly
        let legacy = json::parse_json(
            r#"{"id":"proj_leg","name":"Leg","created_at":1,"updated_at":2,"assets":{},"cuts":[{"id":"c0","number":0,"name":"Cut 0","created_at":1}]}"#,
        )
        .unwrap();
        let mut proj = ProjectData::from_json(&legacy).unwrap();
        assert_eq!(proj.render_width, None);
        assert_eq!(proj.render_height, None);
        assert_eq!(proj.render_fps, None);
        assert!(proj.sequence_edit.cut_edits.is_empty());
        assert!(proj.sequence_edit.inserts.is_empty());

        // Populate render size/FPS, cut trim/crop, and opening/ending inserts
        proj.render_width = Some(1920);
        proj.render_height = Some(1080);
        proj.render_fps = Some(30);
        proj.sequence_edit.cut_edits.insert(
            "c0".into(),
            crate::store::CutSequenceEdit {
                cut_id: "c0".into(),
                trim_start_sec: Some(0.5),
                trim_end_sec: Some(4.2),
                fit_mode: "crop".into(),
            },
        );
        proj.sequence_edit.inserts.push(crate::store::SequenceInsertClip {
            id: "ins_op".into(),
            name: "OP".into(),
            asset_id: "op_hash_1".into(),
            position: "opening".into(),
            after_cut_id: None,
            after_cut_number: None,
            order: 0,
            enabled: true,
            trim_start_sec: Some(1.0),
            trim_end_sec: Some(5.0),
            fit_mode: "pad".into(),
        });

        let round = ProjectData::from_json(&proj.to_json()).unwrap();
        assert_eq!(round.render_width, Some(1920));
        assert_eq!(round.render_height, Some(1080));
        assert_eq!(round.render_fps, Some(30));
        let ce = round.sequence_edit.cut_edits.get("c0").unwrap();
        assert_eq!(ce.trim_start_sec, Some(0.5));
        assert_eq!(ce.trim_end_sec, Some(4.2));
        assert_eq!(ce.fit_mode, "crop");
        assert_eq!(round.sequence_edit.inserts.len(), 1);
        assert_eq!(round.sequence_edit.inserts[0].asset_id, "op_hash_1");
        assert_eq!(round.sequence_edit.inserts[0].position, "opening");

        // Backup asset filter must protect external sequence inserts
        let kept = crate::collect_cut_referenced_asset_ids(&round);
        assert!(kept.contains("op_hash_1"));

        // FFmpeg video filter generation for pad vs crop
        let f_pad = media::build_segment_video_filter(0, 0.5, 4.2, true, "pad", 1920, 1080, 30);
        assert!(f_pad.contains("trim=start=0.5000:end=4.2000,setpts=PTS-STARTPTS,"));
        assert!(f_pad.contains("force_original_aspect_ratio=decrease,pad=1920:1080"));
        assert!(f_pad.contains("setsar=1,fps=30,format=yuv420p[v0]"));

        let f_crop = media::build_segment_video_filter(1, 0.0, 5.0, false, "crop", 1280, 720, 24);
        assert!(!f_crop.contains("trim="));
        assert!(f_crop.contains("force_original_aspect_ratio=increase,crop=1280:720"));
        assert!(f_crop.contains("setsar=1,fps=24,format=yuv420p[v1]"));
    }

    #[test]
    fn review_notes_and_project_histories_roundtrip_and_summary() {
        let legacy = json::parse_json(
            r#"{"id":"p_old","name":"Old","created_at":1,"updated_at":2,"assets":{},"cuts":[{"id":"c0","number":0,"name":"Cut 0","created_at":1}]}"#,
        )
        .unwrap();
        let mut proj = ProjectData::from_json(&legacy).unwrap();
        assert_eq!(proj.script, "");
        assert!(proj.script_history.is_empty());
        assert!(proj.previz_history.is_empty());
        assert_eq!(proj.cuts[0].review_notes, "");

        proj.script = "# 第1話 脚本\n\n朝のキッチン。".into();
        proj.script_history
            .push(crate::store::HistoryEntry::new("導入のテンポを改善".into(), 1700000100));
        proj.previz_history
            .push(crate::store::HistoryEntry::new("カメラ寄りを2秒短縮".into(), 1700000200));
        proj.cuts[0].revision_history = "- [2026-12-12 10:00:00Z] 構図修正".into();
        proj.cuts[0].review_notes = "- [2026-12-12 10:05:00Z] キャラの手が崩れたため取り直し".into();

        let round = ProjectData::from_json(&proj.to_json()).unwrap();
        assert_eq!(round.script, proj.script);
        assert_eq!(round.script_history.len(), 1);
        assert_eq!(round.previz_history.len(), 1);
        assert_eq!(round.cuts[0].review_notes, proj.cuts[0].review_notes);

        let summary_json = crate::build_review_summary_json(&round, false, true, true, true, true, "all");
        assert!(summary_json.get("script").is_none());
        assert_eq!(summary_json.get("cuts").and_then(JsonValue::as_array).unwrap().len(), 1);
        let md = crate::build_review_summary_markdown(&round, true, true, true, true, true, "all");
        assert!(md.contains("プロジェクト脚本"));
        assert!(md.contains("導入のテンポを改善"));
        assert!(md.contains("カメラ寄りを2秒短縮"));
        assert!(md.contains("キャラの手が崩れたため取り直し"));
    }

    #[test]
    fn mcp_token_efficiency_no_dup_iso_parse_dialogue_and_conflict() {
        // 1. tool_result must NOT duplicate payload into structuredContent
        let mut payload = JsonValue::obj();
        payload.insert("ok".into(), JsonValue::Bool(true));
        let res = tool_result(JsonValue::from_obj(payload), false);
        assert!(res.get("structuredContent").is_none());
        assert!(res.get("content").is_some());

        // 2. ISO-8601 UTC parse round-trip
        let ts = 1_765_542_000u64;
        let iso = format_unix_iso(ts);
        assert_eq!(crate::store::parse_unix_iso(&iso), Some(ts));
        assert_eq!(crate::store::parse_timestamp_value(&JsonValue::Str(iso.clone())), Some(ts));
        assert_eq!(crate::store::parse_timestamp_value(&JsonValue::Number(ts as f64)), Some(ts));

        // 3. Structured dialogue preserves id, acting, timecode, start_sec, end_sec
        let dlg_in = json::parse_json(
            r#"[{"id":"D001","speaker":"クエル","text":"おはよう","acting":"眠そうに目をこすりながら","timecode":"00:12+04","start_sec":12.167,"end_sec":14.5,"emotion_tags":["眠い"],"style_tags":["小声"]}]"#,
        )
        .unwrap();
        let encoded = encode_dialogue_param(&dlg_in).unwrap();
        let parsed = dialogue_json_value(&encoded);
        let row = &parsed.as_array().unwrap()[0];
        assert_eq!(row.get_str("id"), Some("D001"));
        assert_eq!(row.get_str("acting"), Some("眠そうに目をこすりながら"));
        assert_eq!(row.get_str("timecode"), Some("00:12+04"));
        assert_eq!(row.get_f64("start_sec"), Some(12.167));
        assert_eq!(row.get_f64("end_sec"), Some(14.5));

        // 4. Optimistic concurrency check rejects mismatched expected_revision and expected_updated_at
        let mut args_ok = JsonValue::obj();
        args_ok.insert("expected_revision".into(), JsonValue::Number(5.0));
        args_ok.insert("expected_updated_at".into(), JsonValue::Str(iso));
        assert!(check_optimistic_concurrency(&JsonValue::from_obj(args_ok), "cut", "c1", 5, ts).is_ok());

        let mut args_bad_rev = JsonValue::obj();
        args_bad_rev.insert("expected_revision".into(), JsonValue::Number(4.0));
        let err_rev = check_optimistic_concurrency(&JsonValue::from_obj(args_bad_rev), "cut", "c1", 5, ts).unwrap_err();
        assert_eq!(err_rev.get_bool("isError"), Some(true));
        let err_rev_txt = err_rev.get("content").unwrap().as_array().unwrap()[0].get_str("text").unwrap();
        assert!(err_rev_txt.contains("\"conflict\""));
        assert!(err_rev_txt.contains("\"current_revision\":5"));

        let mut args_bad = JsonValue::obj();
        args_bad.insert("expected_updated_at".into(), JsonValue::Number((ts - 1) as f64));
        let err = check_optimistic_concurrency(&JsonValue::from_obj(args_bad), "cut", "c1", 5, ts).unwrap_err();
        assert_eq!(err.get_bool("isError"), Some(true));
        let err_txt = err.get("content").unwrap().as_array().unwrap()[0].get_str("text").unwrap();
        assert!(err_txt.contains("\"conflict\""));

        // 5. F08 dialogue validation: rejects duplicate id, negative start_sec, end_sec < start_sec
        let dup_dlg = json::parse_json(r#"[{"id":"D1","speaker":"A","text":"hi"},{"id":"D1","speaker":"B","text":"yo"}]"#).unwrap();
        assert!(encode_dialogue_param(&dup_dlg).is_err());
        let rev_time_dlg = json::parse_json(r#"[{"id":"D1","speaker":"A","text":"hi","start_sec":8,"end_sec":3}]"#).unwrap();
        assert!(encode_dialogue_param(&rev_time_dlg).is_err());
        let neg_time_dlg = json::parse_json(r#"[{"speaker":"A","text":"hi","start_sec":-1}]"#).unwrap();
        assert!(encode_dialogue_param(&neg_time_dlg).is_err());

        // 6. F06 field validation rejects unknown fields with allowed_fields list
        assert!(validate_requested_fields(&["number".into(), "revision".into()], CUT_DETAILS_FIELDS, None).is_ok());
        let bad_f = validate_requested_fields(&["wrong_name".into()], LIST_CUTS_FIELDS, None).unwrap_err();
        assert_eq!(bad_f.get_bool("isError"), Some(true));
        let bad_f_txt = bad_f.get("content").unwrap().as_array().unwrap()[0].get_str("text").unwrap();
        assert!(bad_f_txt.contains("\"unknown_fields\""));
        assert!(bad_f_txt.contains("wrong_name"));
    }

    #[test]
    fn auto_mode_honors_custom_model_and_stacked_extra_lora() {
        let mut cfg = crate::config::AppConfig::load();
        cfg.models_dir = Some(PathBuf::from("C:\\fake_models"));
        let inv = ModelInventory {
            models_dir: Some("C:\\fake_models".into()),
            has_ref2va_int8: true,
            has_ref2va_w6a8: false,
            has_fl2va_int8: true,
            has_fl2va_w6a8: false,
            diffusion_files: vec!["Singularity_V2_int8_convrot.safetensors".into()],
            lora_files: vec!["Motion_Repair_V2.safetensors".into()],
            ref2v_turbo_4step: Some("C:\\fake_models\\loras\\minimax_h3_ref2v_turbo_4step.safetensors".into()),
            ref2v_turbo_8step: None,
            fl2v_turbo_4step: None,
            fl2v_turbo_8step: None,
        };
        let tmp_dir = std::env::temp_dir().join(format!("h3_auto_model_test_{}", now_unix_secs()));
        let store = ProjectStore::new(&tmp_dir).unwrap();
        let proj = store.create_project("AutoModelTest", 1280, 704, 24).unwrap();
        let mut mp = JsonValue::obj();
        mp.insert("model".into(), JsonValue::Str("Singularity_V2_int8_convrot.safetensors".into()));
        mp.insert("lora".into(), JsonValue::Str("auto".into()));
        mp.insert("extra_lora".into(), JsonValue::Str("Motion_Repair_V2.safetensors".into()));
        mp.insert("extra_lora_strength".into(), JsonValue::Number(0.8));
        let mut take = build_take_from_body(&JsonValue::from_obj(JsonValue::obj()), &proj.cuts[0]);
        take.param_mode = "auto".into();
        take.priority = "balanced".into();
        take.manual_params = JsonValue::from_obj(mp);

        let plan = resolve_generation_plan(
            &cfg,
            &inv,
            &proj,
            &store,
            &take,
            Path::new("prompt.txt"),
            Path::new("out"),
            Path::new("cancel"),
            false,
        )
        .unwrap();
        assert!(plan.model.ends_with("Singularity_V2_int8_convrot.safetensors"));
        let lora_args: Vec<&String> = plan
            .args
            .windows(2)
            .filter(|w| w[0] == "--lora")
            .map(|w| &w[1])
            .collect();
        assert_eq!(lora_args.len(), 2, "Expected auto Turbo LoRA + stacked extra_lora: {:?}", lora_args);
        assert!(lora_args[0].contains("ref2v_turbo_4step"));
        assert!(lora_args[1].contains("Motion_Repair_V2.safetensors:0.80"));
        let _ = fs::remove_dir_all(&tmp_dir);
    }

    #[test]
    fn r1_to_r5_strict_validation_and_deleted_cuts() {
        // R2: strict integer parsing rejects fractional numbers
        assert_eq!(JsonValue::Number(0.5).as_u64(), None);
        assert_eq!(JsonValue::Number(8.9).as_u64(), None);
        assert_eq!(JsonValue::Number(1.9).as_i64(), None);
        assert_eq!(JsonValue::Number(8.0).as_u64(), Some(8));
        assert_eq!(JsonValue::Number(-3.0).as_i64(), Some(-3));

        // R1: resolve_cut_index rejects contradictory cut_id + cut_number and fractional cut_number
        let tmp_dir = std::env::temp_dir().join(format!("h3_r1_r5_test_{}", now_unix_secs()));
        let store = ProjectStore::new(&tmp_dir).unwrap();
        let mut proj = store.create_project("R1R5", 1280, 704, 24).unwrap();
        let mut c1 = CutRecord::new("cut_1".into(), 1, "C1".into(), 100);
        c1.revision = 2;
        let mut c3 = CutRecord::new("cut_3".into(), 3, "C3".into(), 100);
        c3.revision = 3;
        proj.cuts.push(c1);
        proj.cuts.push(c3);
        let sess = McpSession::new();

        let bad_ambig = json::parse_json(r#"{"cut_id":"cut_1","cut_number":3}"#).unwrap();
        assert!(resolve_cut_index(&proj, &sess, &bad_ambig).is_err());
        let ok_match = json::parse_json(r#"{"cut_id":"cut_1","cut_number":1}"#).unwrap();
        assert_eq!(resolve_cut_index(&proj, &sess, &ok_match).unwrap(), 1);
        let bad_frac = json::parse_json(r#"{"cut_number":1.9}"#).unwrap();
        assert!(resolve_cut_index(&proj, &sess, &bad_frac).is_err());

        // R3: stringified JSON array in dialogue runs through the exact same validator
        let bad_str_dlg = JsonValue::Str(
            r#"[{"id":"D1","speaker":"甲","text":"hi","start_sec":5.5,"end_sec":3}]"#.into(),
        );
        assert!(encode_dialogue_param(&bad_str_dlg).is_err());
        let dup_str_dlg = JsonValue::Str(
            r#"[{"id":"D1","speaker":"甲","text":"a"},{"id":"D1","speaker":"乙","text":"b"}]"#.into(),
        );
        assert!(encode_dialogue_param(&dup_str_dlg).is_err());
        let ok_str_dlg = JsonValue::Str(
            r#"[{"id":"D1","speaker":"甲","text":"hi","start_sec":1.0,"end_sec":2.5}]"#.into(),
        );
        assert!(encode_dialogue_param(&ok_str_dlg).is_ok());

        // R4: deleted_cuts tombstone survives roundtrip
        let del_rev = proj.record_deleted_cut("cut_3".into(), 3, 200);
        assert!(del_rev > 1);
        let reloaded = ProjectData::from_json(&proj.to_json()).unwrap();
        assert_eq!(reloaded.deleted_cuts.len(), 1);
        assert_eq!(reloaded.deleted_cuts[0].id, "cut_3");
        assert_eq!(reloaded.deleted_cuts[0].revision, del_rev);

        // R5: parse_requested_fields rejects wrong type, empty array, and non-string items
        let f_str = json::parse_json(r#"{"fields":"number"}"#).unwrap();
        assert!(parse_requested_fields(&f_str).is_err());
        let f_empty = json::parse_json(r#"{"fields":[]}"#).unwrap();
        assert!(parse_requested_fields(&f_empty).is_err());
        let f_num = json::parse_json(r#"{"fields":[123]}"#).unwrap();
        assert!(parse_requested_fields(&f_num).is_err());
        let f_ok = json::parse_json(r#"{"fields":["number"]}"#).unwrap();
        assert_eq!(parse_requested_fields(&f_ok).unwrap(), Some(vec!["number".to_string()]));

        let _ = fs::remove_dir_all(&tmp_dir);
    }

    #[test]
    fn context_windows_plan_optional_off_vs_on() {
        let mut cfg = crate::config::AppConfig::load();
        cfg.models_dir = Some(PathBuf::from("C:\\fake_models"));
        let inv = ModelInventory {
            models_dir: Some("C:\\fake_models".into()),
            has_ref2va_int8: true,
            has_ref2va_w6a8: false,
            has_fl2va_int8: true,
            has_fl2va_w6a8: false,
            diffusion_files: vec![],
            lora_files: vec![],
            ref2v_turbo_4step: Some("C:\\fake_models\\loras\\ref2v_turbo_4step.safetensors".into()),
            ref2v_turbo_8step: Some("C:\\fake_models\\loras\\ref2v_turbo_8step.safetensors".into()),
            fl2v_turbo_4step: None,
            fl2v_turbo_8step: None,
        };
        let tmp_dir = std::env::temp_dir().join(format!("h3_cw_plan_test_{}", now_unix_secs()));
        let store = ProjectStore::new(&tmp_dir).unwrap();
        let proj = store.create_project("CwPlanTest", 1280, 704, 24).unwrap();

        // Default OFF -> no --context-windows flag, capped at 362
        let body_off = json::parse_json(r#"{"frames": 549}"#).unwrap();
        let take_off = build_take_from_body(&body_off, &proj.cuts[0]);
        assert_eq!(take_off.aligned_frames, 362);
        let plan_off = resolve_generation_plan(
            &cfg, &inv, &proj, &store, &take_off, Path::new("p.txt"), Path::new("out"), Path::new("c"), false,
        ).unwrap();
        assert!(!plan_off.args.iter().any(|a| a == "--context-windows"));

        // Optional ON -> 549 frames (3 even windows: 170*2 + 209) emits --context-windows + params
        let body_on = json::parse_json(r#"{"frames": 549, "priority": "max_quality", "manual_params": {"context_windows": "on", "cw_length": 209, "cw_overlap": 39, "cw_carry": 22}}"#).unwrap();
        let take_on = build_take_from_body(&body_on, &proj.cuts[0]);
        assert_eq!(take_on.aligned_frames, 549);
        let plan_on = resolve_generation_plan(
            &cfg, &inv, &proj, &store, &take_on, Path::new("p.txt"), Path::new("out"), Path::new("c"), false,
        ).unwrap();
        assert!(plan_on.args.iter().any(|a| a == "--context-windows"));
        assert!(plan_on.summary.contains("CW 3窓"));
        let _ = fs::remove_dir_all(&tmp_dir);
    }

    #[test]
    fn cw_windows_per_window_config_and_upload_take_manifest() {
        // 1. Verify upload_take_video and cw_windows appear cleanly in manifest
        let manifest = tools_manifest();
        let tools = manifest.as_array().unwrap();
        assert!(tools.iter().any(|t| t.get_str("name") == Some("upload_take_video")));
        let cfg_tool = tools
            .iter()
            .find(|t| t.get_str("name") == Some("configure_cut"))
            .unwrap();
        let props = cfg_tool.get("inputSchema").unwrap().get("properties").unwrap();
        assert!(props.get("cw_windows").is_some());

        // 2. Verify cw_windows triggers ref2va auto-selection & emits --cw-config
        let mut cfg = crate::config::AppConfig::load();
        cfg.models_dir = Some(PathBuf::from("C:\\fake_models"));
        let inv = ModelInventory {
            models_dir: Some("C:\\fake_models".into()),
            has_ref2va_int8: true,
            has_ref2va_w6a8: false,
            has_fl2va_int8: true,
            has_fl2va_w6a8: false,
            diffusion_files: vec![],
            lora_files: vec![],
            ref2v_turbo_4step: Some("C:\\fake_models\\loras\\ref2v_turbo_4step.safetensors".into()),
            ref2v_turbo_8step: Some("C:\\fake_models\\loras\\ref2v_turbo_8step.safetensors".into()),
            fl2v_turbo_4step: None,
            fl2v_turbo_8step: None,
        };
        let tmp_dir = std::env::temp_dir().join(format!("h3_cwwin_test_{}", now_unix_secs()));
        let store = ProjectStore::new(&tmp_dir).unwrap();
        let mut proj = store.create_project("CwWinTest", 1280, 704, 24).unwrap();
        let (img_meta, _) = store.store_asset(&mut proj, "ref_image", "char.png", b"fake-png").unwrap();

        let body_json = format!(
            r#"{{"frames": 379, "priority": "max_quality", "manual_params": {{"context_windows": "on", "cw_windows": [{{"prompt": "W0", "ref_images": ["{}"]}}, {{"prompt": "W1"}}]}}}}"#,
            img_meta.id
        );
        let body = json::parse_json(&body_json).unwrap();
        let take = build_take_from_body(&body, &proj.cuts[0]);
        let out_prefix = store.outputs_dir(&proj.id).unwrap().join("take_test");
        let plan = resolve_generation_plan(
            &cfg, &inv, &proj, &store, &take, Path::new("p.txt"), &out_prefix, Path::new("c"), false,
        ).unwrap();
        assert_eq!(plan.model, "ref2va");
        assert!(plan.args.iter().any(|a| a == "--cw-config"));
        let cfg_file = PathBuf::from(format!("{}_cw_config.json", out_prefix.to_string_lossy()));
        assert!(cfg_file.is_file());
        let written = fs::read_to_string(&cfg_file).unwrap();
        assert!(written.contains("W0"));
        assert!(written.contains("W1"));
        let _ = fs::remove_dir_all(&tmp_dir);
    }

    #[test]
    fn phase1_a01_a02_a03_a05_a07_regressions() {
        let tmp_dir = std::env::temp_dir().join(format!("h3_p1_mcp_{}", make_unique_id("t")));
        let mut cfg = crate::config::AppConfig::load();
        cfg.data_dir = tmp_dir.clone();
        let store = ProjectStore::new(&tmp_dir).unwrap();
        let mut proj = store.create_project("Phase1Reg", 1280, 704, 24).unwrap();
        let now = now_unix_secs();

        // Add Cut 1 (unselected take), Cut 2 (wrong-cut take), Cut 3 (missing master), Cut 4 (valid master)
        let c1 = CutRecord::new("cut_1".into(), 1, "Cut 1".into(), now);
        let mut c2 = CutRecord::new("cut_2".into(), 2, "Cut 2".into(), now);
        c2.active_take_id = Some("take_of_c1".into());
        let mut c3 = CutRecord::new("cut_3".into(), 3, "Cut 3".into(), now);
        c3.active_take_id = Some("take_missing_master".into());
        let mut c4 = CutRecord::new("cut_4".into(), 4, "Cut 4".into(), now);
        c4.active_take_id = Some("take_valid".into());
        proj.cuts = vec![c1, c2, c3, c4];

        let odir = store.outputs_dir(&proj.id).unwrap();
        fs::create_dir_all(&odir).unwrap();
        fs::write(odir.join("c1_prev.mp4"), b"dummy-c1").unwrap();
        fs::write(odir.join("c3_prev.mp4"), b"dummy-c3-prev").unwrap();
        fs::write(odir.join("c4_master.mp4"), b"dummy-c4-master").unwrap();

        let make_t = |id: &str, cid: &str, cnum: i32, master: Option<&str>, prev: Option<&str>| {
            let mut t = build_take_from_body(&JsonValue::from_obj(JsonValue::obj()), &CutRecord::new(cid.into(), cnum, "C".into(), now));
            t.id = id.into();
            t.status = "done".into();
            t.video_master = master.map(String::from);
            t.video_preview = prev.map(String::from);
            t
        };
        proj.takes.push(make_t("take_of_c1", "cut_1", 1, None, Some("c1_prev.mp4")));
        proj.takes.push(make_t("take_missing_master", "cut_3", 3, Some("c3_master_gone.mp4"), Some("c3_prev.mp4")));
        proj.takes.push(make_t("take_valid", "cut_4", 4, Some("c4_master.mp4"), None));
        // Also add an old take belonging to a deleted Cut 7, plus a brand-new Cut 7
        proj.takes.push(make_t("take_deleted_c7", "cut_7_deleted", 7, None, Some("c1_prev.mp4")));
        proj.cuts.push(CutRecord::new("cut_7_new".into(), 7, "New Cut 7".into(), now));

        // Add 2 renders: 1 existing MP4 and 1 missing MP4 (A07 backup filter check)
        let rdir = store.renders_dir(&proj.id).unwrap();
        fs::create_dir_all(&rdir).unwrap();
        fs::write(rdir.join("render_ok.mp4"), b"mp4-bytes").unwrap();
        proj.renders.push(crate::store::RenderRecord {
            id: "render_ok".into(),
            name: "OK".into(),
            created_at: now,
            start_cut: 4,
            end_cut: 4,
            file_name: "render_ok.mp4".into(),
            duration_sec: 5.0,
            width: Some(1280),
            height: Some(704),
            fps: Some(24),
            segments: JsonValue::Array(Vec::new()),
        });
        proj.renders.push(crate::store::RenderRecord {
            id: "render_gone".into(),
            name: "Missing".into(),
            created_at: now,
            start_cut: 4,
            end_cut: 4,
            file_name: "render_gone.mp4".into(),
            duration_sec: 5.0,
            width: Some(1280),
            height: Some(704),
            fps: Some(24),
            segments: JsonValue::Array(Vec::new()),
        });
        store.save_project(&proj).unwrap();

        // A01: Cut 1 has unselected active_take_id (None) even though a done take exists -> Unselected & render rejects
        assert!(matches!(
            media::resolve_cut_video_for_sequence_strict(&proj, &odir, &proj.cuts[0]),
            media::CutVideoResolve::Unselected
        ));
        let err_c1 = media::render_cut_sequence(&cfg, &store, &mut proj, 1, 1, "r1", &media::RenderSequenceOptions::default()).unwrap_err();
        assert!(err_c1.contains("未選択"), "unexpected err: {}", err_c1);

        // A02: Cut 2 points to Cut 1's take -> WrongCutTake & render rejects
        assert!(matches!(
            media::resolve_cut_video_for_sequence_strict(&proj, &odir, &proj.cuts[1]),
            media::CutVideoResolve::WrongCutTake { .. }
        ));
        let err_c2 = media::render_cut_sequence(&cfg, &store, &mut proj, 2, 2, "r2", &media::RenderSequenceOptions::default()).unwrap_err();
        assert!(err_c2.contains("別カット"), "unexpected err: {}", err_c2);

        // A03: Cut 3 has missing master file -> MissingMasterFile (NO silent downgrade to preview!)
        assert!(matches!(
            media::resolve_cut_video_for_sequence_strict(&proj, &odir, &proj.cuts[2]),
            media::CutVideoResolve::MissingMasterFile { .. }
        ));
        let err_c3 = media::render_cut_sequence(&cfg, &store, &mut proj, 3, 3, "r3", &media::RenderSequenceOptions::default()).unwrap_err();
        assert!(err_c3.contains("欠損"), "unexpected err: {}", err_c3);

        // Valid Cut 4 resolves cleanly as master
        assert!(matches!(
            media::resolve_cut_video_for_sequence_strict(&proj, &odir, &proj.cuts[3]),
            media::CutVideoResolve::Found { source_kind: "master", .. }
        ));

        // A07: Backup plan filters out missing render from project.json
        let (proj_bytes, files, _) = crate::plan_project_backup_files(&store, &proj, false, true).unwrap();
        let backed = json::parse_json(&String::from_utf8(proj_bytes).unwrap()).unwrap();
        let renders_arr = backed.get("renders").unwrap().as_array().unwrap();
        assert_eq!(renders_arr.len(), 1);
        assert_eq!(renders_arr[0].get_str("id"), Some("render_ok"));
        assert!(files.iter().any(|(rel, _, _)| rel == "renders/render_ok.mp4"));
        assert!(!files.iter().any(|(rel, _, _)| rel == "renders/render_gone.mp4"));

        // Build AppState to verify MCP tools (A02 select_take, A05 cancel_generation, A07 delete_project)
        let state = AppState {
            cfg: std::sync::Arc::new(cfg),
            store: std::sync::Arc::new(Mutex::new(store)),
            jobs: crate::engine::JobManager::new(),
            mcp: std::sync::Arc::new(McpState::new()),
        };

        // A02: select_take for deleted Cut 7 must NOT silently adopt onto new Cut 7!
        let r_sel = tool_select_take(
            &state,
            None,
            &json::parse_json(&format!(r#"{{"project_id":"{}","take_id":"take_deleted_c7"}}"#, proj.id)).unwrap(),
        );
        assert_eq!(r_sel.get_bool("isError"), Some(true));

        // A05: cancel_generation(clear_waiting=true) without gpu_pci_bus or all=true must error
        let r_clr_bad = tool_cancel_generation(&state, &json::parse_json(r#"{"clear_waiting":true}"#).unwrap());
        assert_eq!(r_clr_bad.get_bool("isError"), Some(true));
        let r_clr_ok = tool_cancel_generation(&state, &json::parse_json(r#"{"clear_waiting":true,"all":true}"#).unwrap());
        assert_eq!(r_clr_ok.get_bool("isError"), Some(false));

        // A07: delete_project must be rejected while an active job exists for that project
        {
            let mut jg = state.jobs.jobs.lock().unwrap();
            jg.insert(
                "job_block_del".into(),
                crate::engine::JobState {
                    job_id: "job_block_del".into(),
                    project_id: proj.id.clone(),
                    project_name: "Phase1Reg".into(),
                    take_id: "take_of_c1".into(),
                    cut_id: "cut_1".into(),
                    cut_number: 1,
                    cut_name: "Cut 1".into(),
                    prompt_preview: String::new(),
                    summary: String::new(),
                    specs: String::new(),
                    gpu_pci_bus: "01".into(),
                    model_label: "ref2va".into(),
                    initial_active_take_id: None,
                    created_at: now,
                    started_at: Some(now),
                    started_instant: Some(std::time::Instant::now()),
                    status: "running".into(),
                    phase: "running".into(),
                    progress_pct: 50,
                    elapsed_sec: 1.0,
                    logs: Vec::new(),
                    cancel_file: PathBuf::from("c"),
                    error: None,
                },
            );
        }
        let r_del = tool_delete_project(
            &state,
            None,
            &json::parse_json(&format!(r#"{{"project_id":"{}"}}"#, proj.id)).unwrap(),
        );
        assert_eq!(r_del.get_bool("isError"), Some(true));
        assert!(state.store.lock().unwrap().load_project(&proj.id).is_ok());

        let _ = fs::remove_dir_all(&tmp_dir);
    }

    #[test]
    fn phase2_a12_strict_write_project_id_and_a13_strict_probe() {
        let tmp_dir = std::env::temp_dir().join(format!("h3_p2_mcp_{}", make_unique_id("t")));
        let mut cfg = crate::config::AppConfig::load();
        cfg.data_dir = tmp_dir.clone();
        cfg.ffprobe_exe = PathBuf::from("__nonexistent_ffprobe__");
        let store = ProjectStore::new(&tmp_dir).unwrap();
        let proj = store.create_project("Phase2Reg", 1280, 704, 24).unwrap();

        // A13: probe_video_strict MUST fail when ffprobe is unavailable (never return silent dummy 1280x704!)
        let dummy_mp4 = tmp_dir.join("dummy.mp4");
        fs::write(&dummy_mp4, b"not-even-probed").unwrap();
        assert!(media::probe_video_strict(&cfg, &dummy_mp4).is_err());

        let state = AppState {
            cfg: std::sync::Arc::new(cfg),
            store: std::sync::Arc::new(Mutex::new(store)),
            jobs: crate::engine::JobManager::new(),
            mcp: std::sync::Arc::new(McpState::new()),
        };
        // Even when session has selected_project_id set, mutating tools MUST require explicit project_id (A12)
        state.mcp.update_session(Some("s1"), |s| {
            s.selected_project_id = Some(proj.id.clone());
        });

        let r_create = tool_create_cut(&state, Some("s1"), &json::parse_json(r#"{"number":1,"name":"C1"}"#).unwrap());
        assert_eq!(r_create.get_bool("isError"), Some(true));
        let r_del_cut = tool_delete_cut(&state, Some("s1"), &json::parse_json(r#"{"cut_number":0}"#).unwrap());
        assert_eq!(r_del_cut.get_bool("isError"), Some(true));
        let r_cd_write = tool_cut_details(&state, Some("s1"), &json::parse_json(r#"{"cut_number":0,"comment":"hi"}"#).unwrap());
        assert_eq!(r_cd_write.get_bool("isError"), Some(true));
        let r_pd_write = tool_project_details(&state, Some("s1"), &json::parse_json(r#"{"comment":"hi"}"#).unwrap());
        assert_eq!(r_pd_write.get_bool("isError"), Some(true));
        let r_seq_write = tool_sequence_edit(&state, Some("s1"), &json::parse_json(r#"{"action":"set_cut","cut_number":0,"fit_mode":"crop"}"#).unwrap());
        assert_eq!(r_seq_write.get_bool("isError"), Some(true));
        let r_render = tool_render_sequence(&state, Some("s1"), &json::parse_json(r#"{"start_cut":0,"end_cut":0}"#).unwrap());
        assert_eq!(r_render.get_bool("isError"), Some(true));

        // Meanwhile read-only calls still succeed via session fallback
        let r_list = tool_list_cuts(&state, Some("s1"), &json::parse_json(r#"{}"#).unwrap());
        assert_eq!(r_list.get_bool("isError"), Some(false));
        let r_cd_read = tool_cut_details(&state, Some("s1"), &json::parse_json(r#"{"cut_number":0}"#).unwrap());
        assert_eq!(r_cd_read.get_bool("isError"), Some(false));
        let r_seq_read = tool_sequence_edit(&state, Some("s1"), &json::parse_json(r#"{"action":"get"}"#).unwrap());
        assert_eq!(r_seq_read.get_bool("isError"), Some(false));

        // Explicit project_id write succeeds
        let r_create_ok = tool_create_cut(
            &state,
            Some("s1"),
            &json::parse_json(&format!(r#"{{"project_id":"{}","number":1,"name":"C1"}}"#, proj.id)).unwrap(),
        );
        assert_eq!(r_create_ok.get_bool("isError"), Some(false));

        let _ = fs::remove_dir_all(&tmp_dir);
    }
}
