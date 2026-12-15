use crate::json::{self, JsonValue};
use crate::sha256;
use std::collections::{BTreeMap, HashSet};
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

static ID_COUNTER: AtomicU64 = AtomicU64::new(1);

pub fn now_unix_secs() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

/// Format Unix epoch seconds as compact ISO-8601 UTC (`YYYY-MM-DDTHH:MM:SSZ`).
/// Zero-dependency conversion (Howard Hinnant civil-from-days algorithm).
pub fn format_unix_iso(ts: u64) -> String {
    if ts == 0 {
        return String::new();
    }
    let days = (ts / 86_400) as i64;
    let secs = ts % 86_400;
    let hour = secs / 3_600;
    let min = (secs % 3_600) / 60;
    let sec = secs % 60;
    let z = days + 719_468;
    let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
    let doe = (z - era * 146_097) as u64;
    let yoe = (doe - doe / 1_460 + doe / 36_524 - doe / 146_096) / 365;
    let mut y = yoe as i64 + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    if m <= 2 {
        y += 1;
    }
    format!("{:04}-{:02}-{:02}T{:02}:{:02}:{:02}Z", y, m, d, hour, min, sec)
}

/// Parse an ISO-8601 UTC string (`YYYY-MM-DDTHH:MM:SSZ` or with fractional seconds) into Unix epoch seconds.
pub fn parse_unix_iso(s: &str) -> Option<u64> {
    let raw = s.trim();
    if raw.is_empty() {
        return None;
    }
    if let Ok(num) = raw.parse::<u64>() {
        return Some(num);
    }
    let clean = raw.strip_suffix('Z').or_else(|| raw.strip_suffix('z')).unwrap_or(raw);
    let (date_part, time_part) = clean.split_once('T').or_else(|| clean.split_once(' '))?;
    let mut dp = date_part.split('-');
    let y: i64 = dp.next()?.parse().ok()?;
    let m: u32 = dp.next()?.parse().ok()?;
    let d: u32 = dp.next()?.parse().ok()?;
    if !(1..=12).contains(&m) || !(1..=31).contains(&d) {
        return None;
    }
    let time_no_frac = time_part.split('.').next().unwrap_or(time_part);
    let mut tp = time_no_frac.split(':');
    let hh: u64 = tp.next()?.parse().ok()?;
    let mm: u64 = tp.next()?.parse().ok()?;
    let ss: u64 = tp.next().unwrap_or("0").parse().ok()?;
    if hh > 23 || mm > 59 || ss > 59 {
        return None;
    }
    let y_adj = y - if m <= 2 { 1 } else { 0 };
    let era = if y_adj >= 0 { y_adj } else { y_adj - 399 } / 400;
    let yoe = (y_adj - era * 400) as u64;
    let mp = if m > 2 { m - 3 } else { m + 9 } as u64;
    let doy = (153 * mp + 2) / 5 + d as u64 - 1;
    let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    let days = era * 146_097 + doe as i64 - 719_468;
    if days < 0 {
        return None;
    }
    Some(days as u64 * 86_400 + hh * 3_600 + mm * 60 + ss)
}

/// Parse a timestamp parameter given as Unix seconds (number) or ISO-8601 UTC string.
pub fn parse_timestamp_value(v: &JsonValue) -> Option<u64> {
    if let Some(n) = v.as_u64() {
        return Some(n);
    }
    v.as_str().and_then(parse_unix_iso)
}

pub fn append_revision_line(existing: &str, note: &str, ts: u64) -> String {
    let trimmed = note.trim();
    if trimmed.is_empty() {
        return existing.to_string();
    }
    let line = format!("{} {}", format_unix_iso(ts), trimmed);
    if existing.trim().is_empty() {
        line
    } else {
        format!("{}\n{}", existing.trim_end(), line)
    }
}

/// Normalize and validate a structured dialogue array/string input into compact stored text.
/// Any string beginning with `[` is parsed and validated with the exact same rules as a JSON array,
/// guaranteeing symmetry with `dialogue_json_value`.
pub fn encode_dialogue_param(v: &JsonValue) -> Result<String, String> {
    match v {
        JsonValue::Str(s) => {
            let trimmed = s.trim();
            if trimmed.starts_with('[') {
                let parsed = json::parse_json(trimmed)
                    .map_err(|e| format!("dialogue JSON array parse error: {}", e))?;
                if !matches!(parsed, JsonValue::Array(_)) {
                    return Err("dialogue starting with '[' must be a valid JSON array".to_string());
                }
                encode_dialogue_param(&parsed)
            } else {
                Ok(s.clone())
            }
        }
        JsonValue::Null => Ok(String::new()),
        JsonValue::Array(items) => {
            if items.is_empty() {
                return Ok(String::new());
            }
            let mut out_arr = Vec::with_capacity(items.len());
            let mut seen_ids: HashSet<String> = HashSet::new();
            for (idx, item) in items.iter().enumerate() {
                if !matches!(item, JsonValue::Object(_)) {
                    return Err(format!("dialogue[{}] must be an object", idx));
                }
                let mut obj = JsonValue::obj();
                if let Some(id) = item.get_str("id").map(str::trim).filter(|s| !s.is_empty()) {
                    if !seen_ids.insert(id.to_string()) {
                        return Err(format!("duplicate dialogue id '{}' in cut", id));
                    }
                    obj.insert("id".into(), JsonValue::Str(id.to_string()));
                }
                obj.insert(
                    "speaker".into(),
                    JsonValue::Str(item.get_str("speaker").unwrap_or("").trim().to_string()),
                );
                obj.insert(
                    "text".into(),
                    JsonValue::Str(item.get_str("text").unwrap_or("").to_string()),
                );
                if let Some(acting) = item.get_str("acting").map(str::trim).filter(|s| !s.is_empty()) {
                    obj.insert("acting".into(), JsonValue::Str(acting.to_string()));
                }
                if let Some(tc) = item.get_str("timecode").map(str::trim).filter(|s| !s.is_empty()) {
                    obj.insert("timecode".into(), JsonValue::Str(tc.to_string()));
                }
                let mut parsed_start: Option<f64> = None;
                if let Some(sv) = item.get("start_sec") {
                    if !sv.is_null() {
                        let Some(ss) = sv.as_f64().filter(|x| x.is_finite() && *x >= 0.0) else {
                            return Err(format!("dialogue[{}].start_sec must be a non-negative number", idx));
                        };
                        let rounded = (ss * 1000.0).round() / 1000.0;
                        parsed_start = Some(rounded);
                        obj.insert("start_sec".into(), JsonValue::Number(rounded));
                    }
                }
                let mut parsed_end: Option<f64> = None;
                if let Some(ev) = item.get("end_sec") {
                    if !ev.is_null() {
                        let Some(es) = ev.as_f64().filter(|x| x.is_finite() && *x >= 0.0) else {
                            return Err(format!("dialogue[{}].end_sec must be a non-negative number", idx));
                        };
                        let rounded = (es * 1000.0).round() / 1000.0;
                        parsed_end = Some(rounded);
                        obj.insert("end_sec".into(), JsonValue::Number(rounded));
                    }
                }
                if let (Some(ss), Some(es)) = (parsed_start, parsed_end) {
                    if es < ss {
                        return Err(format!(
                            "dialogue[{}]: end_sec ({}) must be >= start_sec ({})",
                            idx, es, ss
                        ));
                    }
                }
                let tags_of = |key: &str| -> JsonValue {
                    let vals = item
                        .get(key)
                        .and_then(JsonValue::as_array)
                        .map(|a| {
                            a.iter()
                                .filter_map(JsonValue::as_str)
                                .map(|s| s.trim())
                                .filter(|s| !s.is_empty())
                                .map(|s| JsonValue::Str(s.to_string()))
                                .collect()
                        })
                        .unwrap_or_default();
                    JsonValue::Array(vals)
                };
                obj.insert("emotion_tags".into(), tags_of("emotion_tags"));
                obj.insert("style_tags".into(), tags_of("style_tags"));
                out_arr.push(JsonValue::from_obj(obj));
            }
            Ok(JsonValue::Array(out_arr).to_json_string())
        }
        _ => Err("dialogue must be an array of objects or a string".to_string()),
    }
}

/// Return structured dialogue as a JSON array when valid JSON array text, otherwise as string.
pub fn dialogue_json_value(raw: &str) -> JsonValue {
    let trimmed = raw.trim();
    if trimmed.starts_with('[') {
        if let Ok(parsed) = json::parse_json(trimmed) {
            if matches!(parsed, JsonValue::Array(_)) {
                return parsed;
            }
        }
    }
    JsonValue::Str(raw.to_string())
}

pub fn make_unique_id(prefix: &str) -> String {
    let ts = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis())
        .unwrap_or(0);
    let seq = ID_COUNTER.fetch_add(1, Ordering::Relaxed);
    format!("{}_{:x}_{}", prefix, ts, seq)
}

pub fn sanitize_id(s: &str) -> Result<String, String> {
    let clean: String = s
        .chars()
        .filter(|c| c.is_ascii_alphanumeric() || *c == '_' || *c == '-')
        .collect();
    if clean.is_empty() || clean != s {
        return Err("invalid identifier".to_string());
    }
    Ok(clean)
}

pub fn sanitize_ext(filename: &str, fallback: &str) -> String {
    let ext = Path::new(filename)
        .extension()
        .and_then(|e| e.to_str())
        .unwrap_or(fallback)
        .to_ascii_lowercase();
    let clean: String = ext.chars().filter(|c| c.is_ascii_alphanumeric()).take(8).collect();
    if clean.is_empty() {
        fallback.to_string()
    } else {
        clean
    }
}

pub fn mime_from_ext(ext: &str) -> &'static str {
    match ext.to_ascii_lowercase().as_str() {
        "mp4" => "video/mp4",
        "webm" => "video/webm",
        "mov" => "video/quicktime",
        "mkv" => "video/x-matroska",
        "png" => "image/png",
        "jpg" | "jpeg" => "image/jpeg",
        "webp" => "image/webp",
        "bmp" => "image/bmp",
        "wav" => "audio/wav",
        "mp3" => "audio/mpeg",
        "flac" => "audio/flac",
        "ogg" => "audio/ogg",
        "m4a" => "audio/mp4",
        "json" => "application/json; charset=utf-8",
        "html" => "text/html; charset=utf-8",
        "css" => "text/css; charset=utf-8",
        "js" => "application/javascript; charset=utf-8",
        _ => "application/octet-stream",
    }
}

/// Link metadata recording that a cut / take started from an extracted frame of another take.
#[derive(Debug, Clone)]
pub struct CutLinkSource {
    pub source_cut_id: String,
    pub source_cut_number: i32,
    pub source_take_id: String,
    pub point_sec: f64,
    pub point_frame: u64,
    pub is_last_frame: bool,
}

impl CutLinkSource {
    pub fn to_json(&self) -> JsonValue {
        let mut m = JsonValue::obj();
        m.insert("source_cut_id".into(), JsonValue::Str(self.source_cut_id.clone()));
        m.insert("source_cut_number".into(), JsonValue::Number(self.source_cut_number as f64));
        m.insert("source_take_id".into(), JsonValue::Str(self.source_take_id.clone()));
        m.insert("point_sec".into(), JsonValue::Number(self.point_sec));
        m.insert("point_frame".into(), JsonValue::Number(self.point_frame as f64));
        m.insert("is_last_frame".into(), JsonValue::Bool(self.is_last_frame));
        JsonValue::from_obj(m)
    }

    pub fn from_json(v: &JsonValue) -> Option<Self> {
        let obj = v.as_object()?;
        Some(Self {
            source_cut_id: obj.get("source_cut_id")?.as_str()?.to_string(),
            source_cut_number: obj.get("source_cut_number").and_then(|x| x.as_i64()).unwrap_or(0) as i32,
            source_take_id: obj.get("source_take_id")?.as_str()?.to_string(),
            point_sec: obj.get("point_sec").and_then(|x| x.as_f64()).unwrap_or(0.0),
            point_frame: obj.get("point_frame").and_then(|x| x.as_u64()).unwrap_or(0),
            is_last_frame: obj.get("is_last_frame").and_then(|x| x.as_bool()).unwrap_or(true),
        })
    }
}

#[derive(Debug, Clone)]
pub struct AssetMeta {
    pub id: String, // sha256 hex
    pub kind: String, // ref_image | ref_video | keyframe | audio | extracted_frame
    pub orig_name: String,
    pub ext: String,
    pub size: u64,
    pub created_at: u64,
    pub prompt: String,
    pub negative_prompt: String,
}

impl AssetMeta {
    pub fn file_name(&self) -> String {
        format!("{}.{}", self.id, self.ext)
    }

    pub fn to_json(&self) -> JsonValue {
        let mut m = JsonValue::obj();
        m.insert("id".into(), JsonValue::Str(self.id.clone()));
        m.insert("kind".into(), JsonValue::Str(self.kind.clone()));
        m.insert("orig_name".into(), JsonValue::Str(self.orig_name.clone()));
        m.insert("ext".into(), JsonValue::Str(self.ext.clone()));
        m.insert("size".into(), JsonValue::Number(self.size as f64));
        m.insert("created_at".into(), JsonValue::Number(self.created_at as f64));
        if !self.prompt.is_empty() {
            m.insert("prompt".into(), JsonValue::Str(self.prompt.clone()));
        }
        if !self.negative_prompt.is_empty() {
            m.insert("negative_prompt".into(), JsonValue::Str(self.negative_prompt.clone()));
        }
        JsonValue::from_obj(m)
    }

    pub fn from_json(v: &JsonValue) -> Option<Self> {
        Some(Self {
            id: v.get_str("id")?.to_string(),
            kind: v.get_str("kind").unwrap_or("file").to_string(),
            orig_name: v.get_str("orig_name").unwrap_or("file").to_string(),
            ext: v.get_str("ext").unwrap_or("bin").to_string(),
            size: v.get_u64("size").unwrap_or(0),
            created_at: v.get_u64("created_at").unwrap_or(0),
            prompt: v.get_str("prompt").unwrap_or("").to_string(),
            negative_prompt: v.get_str("negative_prompt").unwrap_or("").to_string(),
        })
    }
}

#[derive(Debug, Clone)]
pub struct KeyframeEntry {
    pub asset: String,    // sha256 hex asset id (content fingerprint)
    pub frame_idx: usize, // 0-based pixel frame index (exact, no latent rounding in MiniMax H3 AddGuide)
    pub strength: f64,    // default 1.0 (kept for API compatibility; MiniMax H3 AddGuide is 1.0 fixed)
}

impl KeyframeEntry {
    pub fn cond_t_offset(&self) -> f64 {
        // Matches ComfyUI MiniMaxH3AddGuide & h3rust dit.rs: cond_t = origin + (5.0 / 3.0) * resolved_frame_index
        ((self.frame_idx as f64 * (5.0 / 3.0)) * 10000.0).round() / 10000.0
    }

    pub fn to_json(&self) -> JsonValue {
        let mut m = JsonValue::obj();
        m.insert("asset".into(), JsonValue::Str(self.asset.clone()));
        m.insert("frame_idx".into(), JsonValue::Number(self.frame_idx as f64));
        m.insert("resolved_frame_idx".into(), JsonValue::Number(self.frame_idx as f64));
        m.insert("cond_t_offset".into(), JsonValue::Number(self.cond_t_offset()));
        m.insert("strength".into(), JsonValue::Number(self.strength));
        JsonValue::from_obj(m)
    }

    pub fn from_json(v: &JsonValue) -> Option<Self> {
        let asset = v
            .get_str("asset")
            .or_else(|| v.get_str("asset_id"))
            .filter(|s| !s.is_empty())?
            .to_string();
        let f_raw = v.get_i64("frame_idx")?;
        if f_raw < 0 {
            return None;
        }
        let strength = v
            .get_f64("strength")
            .filter(|x| x.is_finite())
            .unwrap_or(1.0)
            .clamp(0.0, 2.0);
        Some(Self {
            asset,
            frame_idx: f_raw as usize,
            strength,
        })
    }
}

#[derive(Debug, Clone, Default)]
pub struct TakeAssets {
    pub ref_images: Vec<String>,
    pub ref_videos: Vec<String>,
    pub first_key: Option<String>,
    pub last_key: Option<String>,
    pub keys: Vec<KeyframeEntry>,
    pub audio: Option<String>,
    pub ref_audios: Vec<String>,
}

impl TakeAssets {
    pub fn collect_ids(&self, out: &mut HashSet<String>) {
        for id in &self.ref_images {
            out.insert(id.clone());
        }
        for id in &self.ref_videos {
            out.insert(id.clone());
        }
        if let Some(id) = &self.first_key {
            out.insert(id.clone());
        }
        if let Some(id) = &self.last_key {
            out.insert(id.clone());
        }
        for k in &self.keys {
            out.insert(k.asset.clone());
        }
        if let Some(id) = &self.audio {
            out.insert(id.clone());
        }
        for id in &self.ref_audios {
            out.insert(id.clone());
        }
    }

    pub fn to_json(&self) -> JsonValue {
        let mut m = JsonValue::obj();
        m.insert(
            "ref_images".into(),
            JsonValue::Array(self.ref_images.iter().cloned().map(JsonValue::Str).collect()),
        );
        m.insert(
            "ref_videos".into(),
            JsonValue::Array(self.ref_videos.iter().cloned().map(JsonValue::Str).collect()),
        );
        m.insert(
            "first_key".into(),
            self.first_key.clone().map(JsonValue::Str).unwrap_or(JsonValue::Null),
        );
        m.insert(
            "last_key".into(),
            self.last_key.clone().map(JsonValue::Str).unwrap_or(JsonValue::Null),
        );
        m.insert(
            "keys".into(),
            JsonValue::Array(self.keys.iter().map(KeyframeEntry::to_json).collect()),
        );
        m.insert(
            "audio".into(),
            self.audio.clone().map(JsonValue::Str).unwrap_or(JsonValue::Null),
        );
        m.insert(
            "ref_audios".into(),
            JsonValue::Array(self.ref_audios.iter().cloned().map(JsonValue::Str).collect()),
        );
        JsonValue::from_obj(m)
    }

    pub fn from_json(v: &JsonValue) -> Self {
        let str_arr = |k: &str| -> Vec<String> {
            v.get(k)
                .and_then(JsonValue::as_array)
                .map(|a| a.iter().filter_map(JsonValue::as_str).map(String::from).collect())
                .unwrap_or_default()
        };
        let opt_str = |k: &str| -> Option<String> {
            v.get_str(k).filter(|s| !s.is_empty()).map(String::from)
        };
        let mut by_frame: BTreeMap<usize, KeyframeEntry> = BTreeMap::new();
        if let Some(arr) = v.get("keys").and_then(JsonValue::as_array) {
            for item in arr {
                if let Some(k) = KeyframeEntry::from_json(item) {
                    by_frame.insert(k.frame_idx, k);
                }
            }
        }
        Self {
            ref_images: str_arr("ref_images"),
            ref_videos: str_arr("ref_videos"),
            first_key: opt_str("first_key"),
            last_key: opt_str("last_key"),
            keys: by_frame.into_values().collect(),
            audio: opt_str("audio"),
            ref_audios: str_arr("ref_audios"),
        }
    }
}

#[derive(Debug, Clone)]
pub struct SfxFileEntry {
    pub name: String,
    pub asset: String,
    pub prompt: String,
}

impl SfxFileEntry {
    pub fn to_json(&self) -> JsonValue {
        let mut m = JsonValue::obj();
        m.insert("name".into(), JsonValue::Str(self.name.clone()));
        m.insert("asset".into(), JsonValue::Str(self.asset.clone()));
        if !self.prompt.is_empty() {
            m.insert("prompt".into(), JsonValue::Str(self.prompt.clone()));
        }
        JsonValue::from_obj(m)
    }

    pub fn from_json(v: &JsonValue) -> Option<Self> {
        let asset = v.get_str("asset").filter(|s| !s.trim().is_empty())?.trim().to_string();
        let name = v.get_str("name").unwrap_or("").trim().to_string();
        let prompt = v.get_str("prompt").unwrap_or("").to_string();
        Some(Self { name, asset, prompt })
    }

    pub fn parse_array(v: &JsonValue) -> Vec<Self> {
        v.as_array()
            .map(|arr| arr.iter().filter_map(Self::from_json).collect())
            .unwrap_or_default()
    }
}

#[derive(Debug, Clone)]
pub struct HistoryEntry {
    pub id: String,
    pub created_at: u64,
    pub content: String,
}

impl HistoryEntry {
    pub fn new(content: String, now: u64) -> Self {
        Self {
            id: make_unique_id("hist"),
            created_at: now,
            content,
        }
    }

    pub fn to_json(&self) -> JsonValue {
        let mut m = JsonValue::obj();
        m.insert("id".into(), JsonValue::Str(self.id.clone()));
        m.insert("created_at".into(), JsonValue::Number(self.created_at as f64));
        m.insert("content".into(), JsonValue::Str(self.content.clone()));
        JsonValue::from_obj(m)
    }

    pub fn from_json(v: &JsonValue) -> Option<Self> {
        if let Some(s) = v.as_str() {
            let trimmed = s.trim();
            if trimmed.is_empty() {
                return None;
            }
            return Some(Self::new(trimmed.to_string(), now_unix_secs()));
        }
        let content = v.get_str("content")?.to_string();
        if content.trim().is_empty() {
            return None;
        }
        let id = v
            .get_str("id")
            .filter(|s| !s.trim().is_empty())
            .map(String::from)
            .unwrap_or_else(|| make_unique_id("hist"));
        let created_at = v.get_u64("created_at").unwrap_or_else(now_unix_secs);
        Some(Self {
            id,
            created_at,
            content,
        })
    }

    pub fn parse_array(v: &JsonValue) -> Vec<Self> {
        v.as_array()
            .map(|arr| arr.iter().filter_map(Self::from_json).collect())
            .unwrap_or_default()
    }
}

#[derive(Debug, Clone)]
pub struct CutRecord {
    pub id: String,
    pub number: i32,
    pub name: String,
    pub scene_number: String,
    pub scene_name: String,
    pub script: String,
    pub dialogue: String,
    pub sound_effects: String,
    pub sfx_files: Vec<SfxFileEntry>,
    pub revision_history: String,
    pub review_notes: String,
    pub comment: String,
    pub adopted: bool,
    pub active_take_id: Option<String>,
    pub link_source: Option<CutLinkSource>,
    pub settings: Option<JsonValue>,
    pub revision: u64,
    pub created_at: u64,
    pub updated_at: u64,
}

impl CutRecord {
    pub fn new(id: String, number: i32, name: String, now: u64) -> Self {
        Self {
            id,
            number,
            name,
            scene_number: String::new(),
            scene_name: String::new(),
            script: String::new(),
            dialogue: String::new(),
            sound_effects: String::new(),
            sfx_files: Vec::new(),
            revision_history: String::new(),
            review_notes: String::new(),
            comment: String::new(),
            adopted: true,
            active_take_id: None,
            link_source: None,
            settings: None,
            revision: 1,
            created_at: now,
            updated_at: now,
        }
    }

    pub fn to_json(&self) -> JsonValue {
        let mut m = JsonValue::obj();
        m.insert("id".into(), JsonValue::Str(self.id.clone()));
        m.insert("number".into(), JsonValue::Number(self.number as f64));
        m.insert("name".into(), JsonValue::Str(self.name.clone()));
        m.insert("scene_number".into(), JsonValue::Str(self.scene_number.clone()));
        m.insert("scene_name".into(), JsonValue::Str(self.scene_name.clone()));
        m.insert("script".into(), JsonValue::Str(self.script.clone()));
        m.insert("dialogue".into(), JsonValue::Str(self.dialogue.clone()));
        m.insert("sound_effects".into(), JsonValue::Str(self.sound_effects.clone()));
        m.insert(
            "sfx_files".into(),
            JsonValue::Array(self.sfx_files.iter().map(SfxFileEntry::to_json).collect()),
        );
        m.insert("revision_history".into(), JsonValue::Str(self.revision_history.clone()));
        m.insert("review_notes".into(), JsonValue::Str(self.review_notes.clone()));
        m.insert("comment".into(), JsonValue::Str(self.comment.clone()));
        m.insert("adopted".into(), JsonValue::Bool(self.adopted));
        m.insert(
            "active_take_id".into(),
            self.active_take_id.clone().map(JsonValue::Str).unwrap_or(JsonValue::Null),
        );
        m.insert(
            "link_source".into(),
            self.link_source
                .as_ref()
                .map(CutLinkSource::to_json)
                .unwrap_or(JsonValue::Null),
        );
        m.insert(
            "settings".into(),
            self.settings.clone().unwrap_or(JsonValue::Null),
        );
        m.insert("revision".into(), JsonValue::Number(self.revision.max(1) as f64));
        m.insert("created_at".into(), JsonValue::Number(self.created_at as f64));
        m.insert("updated_at".into(), JsonValue::Number(self.updated_at as f64));
        JsonValue::from_obj(m)
    }

    pub fn from_json(v: &JsonValue) -> Option<Self> {
        let settings = v.get("settings").and_then(|s| match s {
            JsonValue::Object(_) => Some(s.clone()),
            _ => None,
        });
        let created_at = v.get_u64("created_at").unwrap_or(0);
        let updated_at = v.get_u64("updated_at").unwrap_or(created_at);
        let revision = v.get_u64("revision").unwrap_or(1).max(1);
        Some(Self {
            id: v.get_str("id")?.to_string(),
            number: v.get_i64("number").unwrap_or(0) as i32,
            name: v.get_str("name").unwrap_or("").to_string(),
            scene_number: v.get_str("scene_number").unwrap_or("").to_string(),
            scene_name: v.get_str("scene_name").unwrap_or("").to_string(),
            script: v.get_str("script").unwrap_or("").to_string(),
            dialogue: v.get_str("dialogue").unwrap_or("").to_string(),
            sound_effects: v.get_str("sound_effects").unwrap_or("").to_string(),
            sfx_files: v.get("sfx_files").map(SfxFileEntry::parse_array).unwrap_or_default(),
            revision_history: v.get_str("revision_history").unwrap_or("").to_string(),
            review_notes: v.get_str("review_notes").unwrap_or("").to_string(),
            comment: v.get_str("comment").unwrap_or("").to_string(),
            adopted: v.get_bool("adopted").unwrap_or(true),
            active_take_id: v.get_str("active_take_id").map(String::from),
            link_source: v.get("link_source").and_then(CutLinkSource::from_json),
            settings,
            revision,
            created_at,
            updated_at,
        })
    }
}

#[derive(Debug, Clone)]
pub struct TakeRecord {
    pub id: String,
    pub job_id: Option<String>,
    pub cut_id: String,
    pub cut_number: i32,
    pub cut_name: String,
    pub created_at: u64,
    pub elapsed_sec: f64,
    pub status: String, // running | done | failed | cancelled
    pub error: Option<String>,
    pub gpu_pci_bus: String,
    pub gpu_name: String,
    pub width: usize,
    pub height: usize,
    pub frames: usize,
    pub aligned_frames: usize,
    pub fps: usize,
    pub duration_mode: String, // frames | seconds
    pub duration_sec: f64,
    pub seed: u64,
    pub cfg: f64,
    pub system_prompt_id: String,
    pub system_prompt: String,
    pub prompt: String,
    pub enhanced_prompt: Option<String>,
    pub negative_prompt: String,
    pub enhanced_negative_prompt: Option<String>,
    pub auto_enhance: Option<bool>,
    pub enhance_style: Option<String>,
    pub param_mode: String, // auto | manual
    pub priority: String,   // fastest | speed | balanced | quality | max_quality
    pub manual_params: JsonValue,
    pub audio_mode: String, // auto | dialogue | lock | silence
    pub resolved_model: String,
    pub resolved_lora: String,
    pub resolved_args: Vec<String>,
    pub assets: TakeAssets,
    pub link_source: Option<CutLinkSource>,
    pub last_key_link_source: Option<CutLinkSource>,
    pub video_preview: Option<String>,
    pub video_master: Option<String>,
    pub audio_wav: Option<String>,
    pub thumb: Option<String>,
}

impl TakeRecord {
    pub fn to_json(&self) -> JsonValue {
        let mut m = JsonValue::obj();
        m.insert("id".into(), JsonValue::Str(self.id.clone()));
        if let Some(ref jid) = self.job_id {
            if !jid.is_empty() {
                m.insert("job_id".into(), JsonValue::Str(jid.clone()));
            }
        }
        m.insert("cut_id".into(), JsonValue::Str(self.cut_id.clone()));
        m.insert("cut_number".into(), JsonValue::Number(self.cut_number as f64));
        m.insert("cut_name".into(), JsonValue::Str(self.cut_name.clone()));
        m.insert("created_at".into(), JsonValue::Number(self.created_at as f64));
        m.insert("elapsed_sec".into(), JsonValue::Number(self.elapsed_sec));
        m.insert("status".into(), JsonValue::Str(self.status.clone()));
        m.insert(
            "error".into(),
            self.error.clone().map(JsonValue::Str).unwrap_or(JsonValue::Null),
        );
        m.insert("gpu_pci_bus".into(), JsonValue::Str(self.gpu_pci_bus.clone()));
        m.insert("gpu_name".into(), JsonValue::Str(self.gpu_name.clone()));
        m.insert("width".into(), JsonValue::Number(self.width as f64));
        m.insert("height".into(), JsonValue::Number(self.height as f64));
        m.insert("frames".into(), JsonValue::Number(self.frames as f64));
        m.insert("aligned_frames".into(), JsonValue::Number(self.aligned_frames as f64));
        m.insert("fps".into(), JsonValue::Number(self.fps as f64));
        m.insert("duration_mode".into(), JsonValue::Str(self.duration_mode.clone()));
        m.insert("duration_sec".into(), JsonValue::Number(self.duration_sec));
        m.insert("seed".into(), JsonValue::Number(self.seed as f64));
        m.insert("cfg".into(), JsonValue::Number(self.cfg));
        m.insert("system_prompt_id".into(), JsonValue::Str(self.system_prompt_id.clone()));
        m.insert("system_prompt".into(), JsonValue::Str(self.system_prompt.clone()));
        m.insert("prompt".into(), JsonValue::Str(self.prompt.clone()));
        m.insert(
            "enhanced_prompt".into(),
            self.enhanced_prompt.clone().map(JsonValue::Str).unwrap_or(JsonValue::Null),
        );
        m.insert("negative_prompt".into(), JsonValue::Str(self.negative_prompt.clone()));
        m.insert(
            "enhanced_negative_prompt".into(),
            self.enhanced_negative_prompt
                .clone()
                .map(JsonValue::Str)
                .unwrap_or(JsonValue::Null),
        );
        m.insert(
            "auto_enhance".into(),
            self.auto_enhance.map(JsonValue::Bool).unwrap_or(JsonValue::Null),
        );
        m.insert(
            "enhance_style".into(),
            self.enhance_style
                .clone()
                .map(JsonValue::Str)
                .unwrap_or(JsonValue::Null),
        );
        m.insert("param_mode".into(), JsonValue::Str(self.param_mode.clone()));
        m.insert("priority".into(), JsonValue::Str(self.priority.clone()));
        m.insert("manual_params".into(), self.manual_params.clone());
        m.insert("audio_mode".into(), JsonValue::Str(self.audio_mode.clone()));
        m.insert("resolved_model".into(), JsonValue::Str(self.resolved_model.clone()));
        m.insert("resolved_lora".into(), JsonValue::Str(self.resolved_lora.clone()));
        m.insert(
            "resolved_args".into(),
            JsonValue::Array(self.resolved_args.iter().cloned().map(JsonValue::Str).collect()),
        );
        m.insert("assets".into(), self.assets.to_json());
        m.insert(
            "link_source".into(),
            self.link_source
                .as_ref()
                .map(CutLinkSource::to_json)
                .unwrap_or(JsonValue::Null),
        );
        m.insert(
            "last_key_link_source".into(),
            self.last_key_link_source
                .as_ref()
                .map(CutLinkSource::to_json)
                .unwrap_or(JsonValue::Null),
        );
        m.insert(
            "video_preview".into(),
            self.video_preview.clone().map(JsonValue::Str).unwrap_or(JsonValue::Null),
        );
        m.insert(
            "video_master".into(),
            self.video_master.clone().map(JsonValue::Str).unwrap_or(JsonValue::Null),
        );
        m.insert(
            "audio_wav".into(),
            self.audio_wav.clone().map(JsonValue::Str).unwrap_or(JsonValue::Null),
        );
        m.insert(
            "thumb".into(),
            self.thumb.clone().map(JsonValue::Str).unwrap_or(JsonValue::Null),
        );
        JsonValue::from_obj(m)
    }

    pub fn from_json(v: &JsonValue) -> Option<Self> {
        let resolved_args = v
            .get("resolved_args")
            .and_then(JsonValue::as_array)
            .map(|a| a.iter().filter_map(JsonValue::as_str).map(String::from).collect())
            .unwrap_or_default();
        Some(Self {
            id: v.get_str("id")?.to_string(),
            job_id: v
                .get_str("job_id")
                .filter(|s| !s.trim().is_empty())
                .map(String::from),
            cut_id: v.get_str("cut_id").unwrap_or("").to_string(),
            cut_number: v.get_i64("cut_number").unwrap_or(0) as i32,
            cut_name: v.get_str("cut_name").unwrap_or("").to_string(),
            created_at: v.get_u64("created_at").unwrap_or(0),
            elapsed_sec: v.get_f64("elapsed_sec").unwrap_or(0.0),
            status: v.get_str("status").unwrap_or("done").to_string(),
            error: v.get_str("error").map(String::from),
            gpu_pci_bus: v.get_str("gpu_pci_bus").unwrap_or("").to_string(),
            gpu_name: v.get_str("gpu_name").unwrap_or("").to_string(),
            width: v.get_u64("width").unwrap_or(1280) as usize,
            height: v.get_u64("height").unwrap_or(704) as usize,
            frames: v.get_u64("frames").unwrap_or(124) as usize,
            aligned_frames: v.get_u64("aligned_frames").unwrap_or(124) as usize,
            fps: v.get_u64("fps").unwrap_or(24) as usize,
            duration_mode: v.get_str("duration_mode").unwrap_or("frames").to_string(),
            duration_sec: v.get_f64("duration_sec").unwrap_or(5.0),
            seed: v.get_u64("seed").unwrap_or(42),
            cfg: v.get_f64("cfg").unwrap_or(1.0),
            system_prompt_id: v.get_str("system_prompt_id").unwrap_or("none").to_string(),
            system_prompt: v.get_str("system_prompt").unwrap_or("").to_string(),
            prompt: v.get_str("prompt").unwrap_or("").to_string(),
            enhanced_prompt: v.get_str("enhanced_prompt").map(String::from),
            negative_prompt: v.get_str("negative_prompt").unwrap_or("").to_string(),
            enhanced_negative_prompt: v.get_str("enhanced_negative_prompt").map(String::from),
            auto_enhance: v.get_bool("auto_enhance"),
            enhance_style: v
                .get_str("enhance_style")
                .filter(|s| !s.is_empty())
                .map(String::from),
            param_mode: v.get_str("param_mode").unwrap_or("auto").to_string(),
            priority: v.get_str("priority").unwrap_or("speed").to_string(),
            manual_params: v
                .get("manual_params")
                .cloned()
                .unwrap_or_else(|| JsonValue::Object(BTreeMap::new())),
            audio_mode: v.get_str("audio_mode").unwrap_or("auto").to_string(),
            resolved_model: v.get_str("resolved_model").unwrap_or("ref2va").to_string(),
            resolved_lora: v.get_str("resolved_lora").unwrap_or("").to_string(),
            resolved_args,
            assets: v
                .get("assets")
                .map(TakeAssets::from_json)
                .unwrap_or_default(),
            link_source: v.get("link_source").and_then(CutLinkSource::from_json),
            last_key_link_source: v.get("last_key_link_source").and_then(CutLinkSource::from_json),
            video_preview: v.get_str("video_preview").map(String::from),
            video_master: v.get_str("video_master").map(String::from),
            audio_wav: v.get_str("audio_wav").map(String::from),
            thumb: v.get_str("thumb").map(String::from),
        })
    }
}

#[derive(Debug, Clone)]
pub struct CutSequenceEdit {
    pub cut_id: String,
    pub trim_start_sec: Option<f64>,
    pub trim_end_sec: Option<f64>,
    pub fit_mode: String, // "pad" | "crop"
}

pub fn normalize_fit_mode(s: &str) -> String {
    if s.trim().eq_ignore_ascii_case("crop") {
        "crop".to_string()
    } else {
        "pad".to_string()
    }
}

pub fn normalize_insert_position(s: &str) -> Option<String> {
    match s.trim().to_ascii_lowercase().as_str() {
        "opening" => Some("opening".to_string()),
        "after_cut" => Some("after_cut".to_string()),
        "ending" => Some("ending".to_string()),
        _ => None,
    }
}

pub fn normalize_render_dim(v: usize) -> usize {
    ((v / 2) * 2).clamp(64, 3840)
}

pub fn align_cut_default_dim(v: usize) -> usize {
    (((v + 16) / 32) * 32).clamp(256, 1920)
}

impl CutSequenceEdit {
    pub fn to_json(&self) -> JsonValue {
        let mut m = JsonValue::obj();
        m.insert("cut_id".into(), JsonValue::Str(self.cut_id.clone()));
        m.insert(
            "trim_start_sec".into(),
            self.trim_start_sec
                .map(JsonValue::Number)
                .unwrap_or(JsonValue::Null),
        );
        m.insert(
            "trim_end_sec".into(),
            self.trim_end_sec
                .map(JsonValue::Number)
                .unwrap_or(JsonValue::Null),
        );
        m.insert("fit_mode".into(), JsonValue::Str(normalize_fit_mode(&self.fit_mode)));
        JsonValue::from_obj(m)
    }

    pub fn from_json(v: &JsonValue, fallback_cut_id: Option<&str>) -> Option<Self> {
        let cut_id = v
            .get_str("cut_id")
            .filter(|s| !s.trim().is_empty())
            .or(fallback_cut_id)?
            .to_string();
        let trim_start_sec = v
            .get("trim_start_sec")
            .and_then(JsonValue::as_f64)
            .filter(|x| x.is_finite() && *x >= 0.0);
        let trim_end_sec = v
            .get("trim_end_sec")
            .and_then(JsonValue::as_f64)
            .filter(|x| x.is_finite() && *x > 0.0);
        let fit_mode = normalize_fit_mode(v.get_str("fit_mode").unwrap_or("pad"));
        Some(Self {
            cut_id,
            trim_start_sec,
            trim_end_sec,
            fit_mode,
        })
    }

    pub fn is_default(&self) -> bool {
        self.trim_start_sec.is_none()
            && self.trim_end_sec.is_none()
            && normalize_fit_mode(&self.fit_mode) == "pad"
    }
}

#[derive(Debug, Clone)]
pub struct SequenceInsertClip {
    pub id: String,
    pub name: String,
    pub asset_id: String,
    pub position: String, // "opening" | "after_cut" | "ending"
    pub after_cut_id: Option<String>,
    pub after_cut_number: Option<i32>,
    pub order: i32,
    pub enabled: bool,
    pub trim_start_sec: Option<f64>,
    pub trim_end_sec: Option<f64>,
    pub fit_mode: String, // "pad" | "crop"
}

impl SequenceInsertClip {
    pub fn to_json(&self) -> JsonValue {
        let mut m = JsonValue::obj();
        m.insert("id".into(), JsonValue::Str(self.id.clone()));
        m.insert("name".into(), JsonValue::Str(self.name.clone()));
        m.insert("asset_id".into(), JsonValue::Str(self.asset_id.clone()));
        m.insert("position".into(), JsonValue::Str(self.position.clone()));
        m.insert(
            "after_cut_id".into(),
            self.after_cut_id
                .clone()
                .map(JsonValue::Str)
                .unwrap_or(JsonValue::Null),
        );
        m.insert(
            "after_cut_number".into(),
            self.after_cut_number
                .map(|n| JsonValue::Number(n as f64))
                .unwrap_or(JsonValue::Null),
        );
        m.insert("order".into(), JsonValue::Number(self.order as f64));
        m.insert("enabled".into(), JsonValue::Bool(self.enabled));
        m.insert(
            "trim_start_sec".into(),
            self.trim_start_sec
                .map(JsonValue::Number)
                .unwrap_or(JsonValue::Null),
        );
        m.insert(
            "trim_end_sec".into(),
            self.trim_end_sec
                .map(JsonValue::Number)
                .unwrap_or(JsonValue::Null),
        );
        m.insert("fit_mode".into(), JsonValue::Str(normalize_fit_mode(&self.fit_mode)));
        JsonValue::from_obj(m)
    }

    pub fn from_json(v: &JsonValue) -> Option<Self> {
        let asset_id = v.get_str("asset_id")?.trim().to_string();
        if asset_id.is_empty() {
            return None;
        }
        let id = v
            .get_str("id")
            .filter(|s| !s.trim().is_empty())
            .map(String::from)
            .unwrap_or_else(|| make_unique_id("ins"));
        let position = normalize_insert_position(v.get_str("position").unwrap_or("opening"))
            .unwrap_or_else(|| "opening".to_string());
        let after_cut_id = v
            .get_str("after_cut_id")
            .filter(|s| !s.trim().is_empty())
            .map(String::from);
        let after_cut_number = v.get_i64("after_cut_number").map(|n| n as i32);
        let trim_start_sec = v
            .get("trim_start_sec")
            .and_then(JsonValue::as_f64)
            .filter(|x| x.is_finite() && *x >= 0.0);
        let trim_end_sec = v
            .get("trim_end_sec")
            .and_then(JsonValue::as_f64)
            .filter(|x| x.is_finite() && *x > 0.0);
        Some(Self {
            id,
            name: v.get_str("name").unwrap_or("").to_string(),
            asset_id,
            position,
            after_cut_id,
            after_cut_number,
            order: v.get_i64("order").unwrap_or(0) as i32,
            enabled: v.get_bool("enabled").unwrap_or(true),
            trim_start_sec,
            trim_end_sec,
            fit_mode: normalize_fit_mode(v.get_str("fit_mode").unwrap_or("pad")),
        })
    }
}

#[derive(Debug, Clone, Default)]
pub struct SequenceEditConfig {
    pub cut_edits: BTreeMap<String, CutSequenceEdit>,
    pub inserts: Vec<SequenceInsertClip>,
}

impl SequenceEditConfig {
    pub fn to_json(&self) -> JsonValue {
        let mut m = JsonValue::obj();
        let mut cmap = JsonValue::obj();
        for (k, v) in &self.cut_edits {
            cmap.insert(k.clone(), v.to_json());
        }
        m.insert("cut_edits".into(), JsonValue::from_obj(cmap));
        m.insert(
            "inserts".into(),
            JsonValue::Array(self.inserts.iter().map(SequenceInsertClip::to_json).collect()),
        );
        JsonValue::from_obj(m)
    }

    pub fn from_json(v: &JsonValue) -> Self {
        let mut cut_edits = BTreeMap::new();
        if let Some(obj) = v.get("cut_edits").and_then(JsonValue::as_object) {
            for (k, ev) in obj {
                if let Some(ce) = CutSequenceEdit::from_json(ev, Some(k)) {
                    if !ce.is_default() {
                        cut_edits.insert(ce.cut_id.clone(), ce);
                    }
                }
            }
        }
        let inserts = v
            .get("inserts")
            .and_then(JsonValue::as_array)
            .map(|a| a.iter().filter_map(SequenceInsertClip::from_json).collect())
            .unwrap_or_default();
        Self { cut_edits, inserts }
    }
}

#[derive(Debug, Clone)]
pub struct RenderRecord {
    pub id: String,
    pub name: String,
    pub created_at: u64,
    pub start_cut: i32,
    pub end_cut: i32,
    pub file_name: String,
    pub duration_sec: f64,
    pub width: Option<usize>,
    pub height: Option<usize>,
    pub fps: Option<usize>,
    pub segments: JsonValue,
}

impl RenderRecord {
    pub fn to_json(&self) -> JsonValue {
        let mut m = JsonValue::obj();
        m.insert("id".into(), JsonValue::Str(self.id.clone()));
        m.insert("name".into(), JsonValue::Str(self.name.clone()));
        m.insert("created_at".into(), JsonValue::Number(self.created_at as f64));
        m.insert("start_cut".into(), JsonValue::Number(self.start_cut as f64));
        m.insert("end_cut".into(), JsonValue::Number(self.end_cut as f64));
        m.insert("file_name".into(), JsonValue::Str(self.file_name.clone()));
        m.insert("duration_sec".into(), JsonValue::Number(self.duration_sec));
        m.insert(
            "width".into(),
            self.width
                .map(|v| JsonValue::Number(v as f64))
                .unwrap_or(JsonValue::Null),
        );
        m.insert(
            "height".into(),
            self.height
                .map(|v| JsonValue::Number(v as f64))
                .unwrap_or(JsonValue::Null),
        );
        m.insert(
            "fps".into(),
            self.fps
                .map(|v| JsonValue::Number(v as f64))
                .unwrap_or(JsonValue::Null),
        );
        m.insert("segments".into(), self.segments.clone());
        JsonValue::from_obj(m)
    }

    pub fn from_json(v: &JsonValue) -> Option<Self> {
        Some(Self {
            id: v.get_str("id")?.to_string(),
            name: v.get_str("name").unwrap_or("sequence").to_string(),
            created_at: v.get_u64("created_at").unwrap_or(0),
            start_cut: v.get_i64("start_cut").unwrap_or(0) as i32,
            end_cut: v.get_i64("end_cut").unwrap_or(0) as i32,
            file_name: v.get_str("file_name")?.to_string(),
            duration_sec: v.get_f64("duration_sec").unwrap_or(0.0),
            width: v.get_u64("width").map(|n| n as usize),
            height: v.get_u64("height").map(|n| n as usize),
            fps: v.get_u64("fps").map(|n| n as usize),
            segments: v
                .get("segments")
                .cloned()
                .unwrap_or_else(|| JsonValue::Array(Vec::new())),
        })
    }
}

#[derive(Debug, Clone)]
pub struct DeletedCutRecord {
    pub id: String,
    pub number: i32,
    pub revision: u64,
}

impl DeletedCutRecord {
    pub fn to_json(&self) -> JsonValue {
        let mut m = JsonValue::obj();
        m.insert("id".into(), JsonValue::Str(self.id.clone()));
        m.insert("number".into(), JsonValue::Number(self.number as f64));
        m.insert("revision".into(), JsonValue::Number(self.revision as f64));
        JsonValue::from_obj(m)
    }

    pub fn from_json(v: &JsonValue) -> Option<Self> {
        Some(Self {
            id: v.get_str("id")?.to_string(),
            number: v.get_i64("number")? as i32,
            revision: v.get_u64("revision").unwrap_or(1).max(1),
        })
    }
}

#[derive(Debug, Clone)]
pub struct ProjectData {
    pub id: String,
    pub name: String,
    pub work_title: String,
    pub comment: String,
    pub script: String,
    pub script_history: Vec<HistoryEntry>,
    pub previz_history: Vec<HistoryEntry>,
    pub revision: u64,
    pub created_at: u64,
    pub updated_at: u64,
    pub default_width: usize,
    pub default_height: usize,
    pub default_fps: usize,
    pub render_width: Option<usize>,
    pub render_height: Option<usize>,
    pub render_fps: Option<usize>,
    pub last_selected_cut_id: Option<String>,
    pub sequence_edit: SequenceEditConfig,
    pub assets: BTreeMap<String, AssetMeta>,
    pub cuts: Vec<CutRecord>,
    pub deleted_cuts: Vec<DeletedCutRecord>,
    pub takes: Vec<TakeRecord>,
    pub renders: Vec<RenderRecord>,
}

impl ProjectData {
    /// Increment project-wide monotonic revision and update timestamp.
    pub fn touch_project(&mut self, now: u64) -> u64 {
        self.revision = self.revision.saturating_add(1).max(1);
        self.updated_at = now;
        self.revision
    }

    /// Increment project-wide monotonic revision and assign it to the specified cut.
    pub fn touch_cut(&mut self, cut_idx: usize, now: u64) -> u64 {
        self.revision = self.revision.saturating_add(1).max(1);
        self.updated_at = now;
        let rev = self.revision;
        if let Some(c) = self.cuts.get_mut(cut_idx) {
            c.revision = rev;
            c.updated_at = now;
        }
        rev
    }

    /// Increment project-wide monotonic revision and assign it to the cut matching `cut_id`.
    pub fn touch_cut_by_id(&mut self, cut_id: &str, now: u64) -> Option<u64> {
        let idx = self.cuts.iter().position(|c| c.id == cut_id)?;
        Some(self.touch_cut(idx, now))
    }

    /// Record a deleted cut tombstone and bump project revision (capped to the 200 most recent).
    pub fn record_deleted_cut(&mut self, id: String, number: i32, now: u64) -> u64 {
        let rev = self.touch_project(now);
        self.deleted_cuts.push(DeletedCutRecord {
            id,
            number,
            revision: rev,
        });
        if self.deleted_cuts.len() > 200 {
            let excess = self.deleted_cuts.len() - 200;
            self.deleted_cuts.drain(0..excess);
        }
        rev
    }

    pub fn to_json(&self) -> JsonValue {
        let mut m = JsonValue::obj();
        m.insert("id".into(), JsonValue::Str(self.id.clone()));
        m.insert("name".into(), JsonValue::Str(self.name.clone()));
        m.insert("work_title".into(), JsonValue::Str(self.work_title.clone()));
        m.insert("comment".into(), JsonValue::Str(self.comment.clone()));
        m.insert("script".into(), JsonValue::Str(self.script.clone()));
        m.insert(
            "script_history".into(),
            JsonValue::Array(self.script_history.iter().map(HistoryEntry::to_json).collect()),
        );
        m.insert(
            "previz_history".into(),
            JsonValue::Array(self.previz_history.iter().map(HistoryEntry::to_json).collect()),
        );
        m.insert("revision".into(), JsonValue::Number(self.revision.max(1) as f64));
        m.insert("created_at".into(), JsonValue::Number(self.created_at as f64));
        m.insert("updated_at".into(), JsonValue::Number(self.updated_at as f64));
        m.insert("default_width".into(), JsonValue::Number(self.default_width as f64));
        m.insert("default_height".into(), JsonValue::Number(self.default_height as f64));
        m.insert("default_fps".into(), JsonValue::Number(self.default_fps as f64));
        m.insert(
            "render_width".into(),
            self.render_width
                .map(|v| JsonValue::Number(v as f64))
                .unwrap_or(JsonValue::Null),
        );
        m.insert(
            "render_height".into(),
            self.render_height
                .map(|v| JsonValue::Number(v as f64))
                .unwrap_or(JsonValue::Null),
        );
        m.insert(
            "render_fps".into(),
            self.render_fps
                .map(|v| JsonValue::Number(v as f64))
                .unwrap_or(JsonValue::Null),
        );
        m.insert(
            "last_selected_cut_id".into(),
            self.last_selected_cut_id
                .clone()
                .map(JsonValue::Str)
                .unwrap_or(JsonValue::Null),
        );
        m.insert("sequence_edit".into(), self.sequence_edit.to_json());

        let mut amap = JsonValue::obj();
        for (k, v) in &self.assets {
            amap.insert(k.clone(), v.to_json());
        }
        m.insert("assets".into(), JsonValue::from_obj(amap));
        m.insert(
            "cuts".into(),
            JsonValue::Array(self.cuts.iter().map(CutRecord::to_json).collect()),
        );
        if !self.deleted_cuts.is_empty() {
            m.insert(
                "deleted_cuts".into(),
                JsonValue::Array(self.deleted_cuts.iter().map(DeletedCutRecord::to_json).collect()),
            );
        }
        m.insert(
            "takes".into(),
            JsonValue::Array(self.takes.iter().map(TakeRecord::to_json).collect()),
        );
        m.insert(
            "renders".into(),
            JsonValue::Array(self.renders.iter().map(RenderRecord::to_json).collect()),
        );
        JsonValue::from_obj(m)
    }

    pub fn from_json(v: &JsonValue) -> Option<Self> {
        let mut assets = BTreeMap::new();
        if let Some(obj) = v.get("assets").and_then(JsonValue::as_object) {
            for (k, av) in obj {
                if let Some(am) = AssetMeta::from_json(av) {
                    assets.insert(k.clone(), am);
                }
            }
        }
        let cuts: Vec<CutRecord> = v
            .get("cuts")
            .and_then(JsonValue::as_array)
            .map(|a| a.iter().filter_map(CutRecord::from_json).collect())
            .unwrap_or_default();
        let deleted_cuts: Vec<DeletedCutRecord> = v
            .get("deleted_cuts")
            .and_then(JsonValue::as_array)
            .map(|a| a.iter().filter_map(DeletedCutRecord::from_json).collect())
            .unwrap_or_default();
        let takes = v
            .get("takes")
            .and_then(JsonValue::as_array)
            .map(|a| a.iter().filter_map(TakeRecord::from_json).collect())
            .unwrap_or_default();
        let renders = v
            .get("renders")
            .and_then(JsonValue::as_array)
            .map(|a| a.iter().filter_map(RenderRecord::from_json).collect())
            .unwrap_or_default();
        let sequence_edit = v
            .get("sequence_edit")
            .map(SequenceEditConfig::from_json)
            .unwrap_or_default();
        let script_history = v
            .get("script_history")
            .map(HistoryEntry::parse_array)
            .unwrap_or_default();
        let previz_history = v
            .get("previz_history")
            .map(HistoryEntry::parse_array)
            .unwrap_or_default();
        let max_cut_rev = cuts.iter().map(|c: &CutRecord| c.revision).max().unwrap_or(1);
        let max_del_rev = deleted_cuts.iter().map(|d: &DeletedCutRecord| d.revision).max().unwrap_or(1);
        let revision = v.get_u64("revision").unwrap_or(1).max(max_cut_rev).max(max_del_rev).max(1);
        Some(Self {
            id: v.get_str("id")?.to_string(),
            name: v.get_str("name").unwrap_or("Untitled").to_string(),
            work_title: v.get_str("work_title").unwrap_or("").to_string(),
            comment: v.get_str("comment").unwrap_or("").to_string(),
            script: v.get_str("script").unwrap_or("").to_string(),
            script_history,
            previz_history,
            revision,
            created_at: v.get_u64("created_at").unwrap_or(0),
            updated_at: v.get_u64("updated_at").unwrap_or(0),
            default_width: v.get_u64("default_width").unwrap_or(1280) as usize,
            default_height: v.get_u64("default_height").unwrap_or(704) as usize,
            default_fps: v.get_u64("default_fps").unwrap_or(24) as usize,
            render_width: v
                .get_u64("render_width")
                .filter(|&n| n >= 64)
                .map(|n| normalize_render_dim(n as usize)),
            render_height: v
                .get_u64("render_height")
                .filter(|&n| n >= 64)
                .map(|n| normalize_render_dim(n as usize)),
            render_fps: v
                .get_u64("render_fps")
                .filter(|&n| n >= 1)
                .map(|n| (n as usize).clamp(1, 120)),
            last_selected_cut_id: v
                .get_str("last_selected_cut_id")
                .filter(|s| !s.is_empty())
                .map(String::from),
            sequence_edit,
            assets,
            cuts,
            deleted_cuts,
            takes,
            renders,
        })
    }

    pub fn summary_json(&self) -> JsonValue {
        let mut m = JsonValue::obj();
        m.insert("id".into(), JsonValue::Str(self.id.clone()));
        m.insert("name".into(), JsonValue::Str(self.name.clone()));
        m.insert("work_title".into(), JsonValue::Str(self.work_title.clone()));
        m.insert("comment".into(), JsonValue::Str(self.comment.clone()));
        m.insert("revision".into(), JsonValue::Number(self.revision.max(1) as f64));
        m.insert("created_at".into(), JsonValue::Number(self.created_at as f64));
        m.insert("updated_at".into(), JsonValue::Number(self.updated_at as f64));
        m.insert("default_width".into(), JsonValue::Number(self.default_width as f64));
        m.insert("default_height".into(), JsonValue::Number(self.default_height as f64));
        m.insert("default_fps".into(), JsonValue::Number(self.default_fps as f64));
        m.insert(
            "render_width".into(),
            self.render_width
                .map(|v| JsonValue::Number(v as f64))
                .unwrap_or(JsonValue::Null),
        );
        m.insert(
            "render_height".into(),
            self.render_height
                .map(|v| JsonValue::Number(v as f64))
                .unwrap_or(JsonValue::Null),
        );
        m.insert(
            "render_fps".into(),
            self.render_fps
                .map(|v| JsonValue::Number(v as f64))
                .unwrap_or(JsonValue::Null),
        );
        m.insert("cut_count".into(), JsonValue::Number(self.cuts.len() as f64));
        m.insert("take_count".into(), JsonValue::Number(self.takes.len() as f64));
        m.insert("render_count".into(), JsonValue::Number(self.renders.len() as f64));
        JsonValue::from_obj(m)
    }
}

pub struct ProjectStore {
    pub root_dir: PathBuf,
}

impl ProjectStore {
    pub fn new(data_dir: &Path) -> Result<Self, String> {
        let root_dir = data_dir.join("projects");
        fs::create_dir_all(&root_dir).map_err(|e| format!("create projects dir: {}", e))?;
        Ok(Self { root_dir })
    }

    pub fn project_dir(&self, project_id: &str) -> Result<PathBuf, String> {
        let id = sanitize_id(project_id)?;
        Ok(self.root_dir.join(id))
    }

    pub fn assets_dir(&self, project_id: &str) -> Result<PathBuf, String> {
        Ok(self.project_dir(project_id)?.join("assets"))
    }

    pub fn outputs_dir(&self, project_id: &str) -> Result<PathBuf, String> {
        Ok(self.project_dir(project_id)?.join("outputs"))
    }

    pub fn renders_dir(&self, project_id: &str) -> Result<PathBuf, String> {
        Ok(self.project_dir(project_id)?.join("renders"))
    }

    pub fn list_projects(&self) -> Result<Vec<ProjectData>, String> {
        let mut list = Vec::new();
        let Ok(entries) = fs::read_dir(&self.root_dir) else {
            return Ok(list);
        };
        for entry in entries.flatten() {
            let p = entry.path().join("project.json");
            if p.is_file() {
                if let Ok(raw) = fs::read_to_string(&p) {
                    if let Ok(v) = json::parse_json(&raw) {
                        if let Some(proj) = ProjectData::from_json(&v) {
                            list.push(proj);
                        }
                    }
                }
            }
        }
        list.sort_by(|a, b| b.updated_at.cmp(&a.updated_at));
        Ok(list)
    }

    pub fn create_project(
        &self,
        name: &str,
        width: usize,
        height: usize,
        fps: usize,
    ) -> Result<ProjectData, String> {
        let id = make_unique_id("proj");
        let dir = self.project_dir(&id)?;
        fs::create_dir_all(dir.join("assets")).map_err(|e| format!("mkdir assets: {}", e))?;
        fs::create_dir_all(dir.join("outputs")).map_err(|e| format!("mkdir outputs: {}", e))?;
        fs::create_dir_all(dir.join("renders")).map_err(|e| format!("mkdir renders: {}", e))?;
        let now = now_unix_secs();
        let initial_cut_id = make_unique_id("cut");
        let proj = ProjectData {
            id,
            name: if name.trim().is_empty() {
                "新規プロジェクト".to_string()
            } else {
                name.trim().to_string()
            },
            work_title: String::new(),
            comment: String::new(),
            script: String::new(),
            script_history: Vec::new(),
            previz_history: Vec::new(),
            revision: 1,
            created_at: now,
            updated_at: now,
            default_width: align_cut_default_dim(width),
            default_height: align_cut_default_dim(height),
            default_fps: fps.clamp(8, 60),
            render_width: Some(normalize_render_dim(width)),
            render_height: Some(normalize_render_dim(height)),
            render_fps: Some(fps.clamp(1, 120)),
            last_selected_cut_id: Some(initial_cut_id.clone()),
            sequence_edit: SequenceEditConfig::default(),
            assets: BTreeMap::new(),
            cuts: vec![CutRecord::new(initial_cut_id, 0, "Cut 0".to_string(), now)],
            deleted_cuts: Vec::new(),
            takes: Vec::new(),
            renders: Vec::new(),
        };
        self.save_project(&proj)?;
        Ok(proj)
    }

    pub fn load_project(&self, project_id: &str) -> Result<ProjectData, String> {
        let dir = self.project_dir(project_id)?;
        let p = dir.join("project.json");
        let raw = fs::read_to_string(&p).map_err(|e| format!("project not found: {}", e))?;
        let v = json::parse_json(&raw)?;
        ProjectData::from_json(&v).ok_or_else(|| "corrupt project.json".to_string())
    }

    pub fn save_project(&self, proj: &ProjectData) -> Result<(), String> {
        let dir = self.project_dir(&proj.id)?;
        fs::create_dir_all(&dir).map_err(|e| format!("mkdir project: {}", e))?;
        let mut p = proj.clone();
        p.updated_at = now_unix_secs();
        let tmp = dir.join("project.json.tmp");
        let dst = dir.join("project.json");
        fs::write(&tmp, p.to_json().to_pretty_string())
            .map_err(|e| format!("write project.json.tmp: {}", e))?;
        fs::rename(&tmp, &dst).map_err(|e| format!("commit project.json: {}", e))?;
        Ok(())
    }

    pub fn delete_project(&self, project_id: &str) -> Result<(), String> {
        let dir = self.project_dir(project_id)?;
        if dir.is_dir() {
            fs::remove_dir_all(&dir).map_err(|e| format!("delete project: {}", e))?;
        }
        Ok(())
    }

    /// Store bytes content-addressed by SHA-256 (returns existing asset if identical bytes already exist).
    pub fn store_asset(
        &self,
        proj: &mut ProjectData,
        kind: &str,
        orig_name: &str,
        bytes: &[u8],
    ) -> Result<(AssetMeta, bool), String> {
        let hash = sha256::sha256_hex(bytes);
        let adir = self.assets_dir(&proj.id)?;
        fs::create_dir_all(&adir).map_err(|e| format!("mkdir assets: {}", e))?;
        if let Some(existing) = proj.assets.get(&hash).cloned() {
            let p = adir.join(existing.file_name());
            if p.is_file() {
                return Ok((existing, true));
            }
        }
        let default_ext = match kind {
            "ref_video" | "seq_video" => "mp4",
            "audio" => "wav",
            _ => "png",
        };
        let ext = sanitize_ext(orig_name, default_ext);
        let meta = AssetMeta {
            id: hash.clone(),
            kind: kind.to_string(),
            orig_name: orig_name.to_string(),
            ext,
            size: bytes.len() as u64,
            created_at: now_unix_secs(),
            prompt: String::new(),
            negative_prompt: String::new(),
        };
        let dst = adir.join(meta.file_name());
        if !dst.is_file() {
            fs::write(&dst, bytes).map_err(|e| format!("write asset: {}", e))?;
        }
        proj.assets.insert(hash, meta.clone());
        self.save_project(proj)?;
        Ok((meta, false))
    }

    pub fn asset_file_path(&self, proj: &ProjectData, asset_id: &str) -> Result<(PathBuf, AssetMeta), String> {
        let meta = proj
            .assets
            .get(asset_id)
            .cloned()
            .ok_or_else(|| format!("asset not found: {}", asset_id))?;
        let p = self.assets_dir(&proj.id)?.join(meta.file_name());
        Ok((p, meta))
    }

    /// Look up a persisted take by its `job_id` (or `take_id` fallback) across all projects.
    /// Returns `(project_id, take, resolved_by)` where `resolved_by` is `"job_id"` or `"take_id"`.
    /// Exact `job_id` matches always take priority over `take_id` fallback.
    pub fn find_take_by_job_id(&self, job_id: &str) -> Option<(String, TakeRecord, &'static str)> {
        let projects = self.list_projects().ok()?;
        for proj in &projects {
            if let Some(t) = proj
                .takes
                .iter()
                .rev()
                .find(|t| t.job_id.as_deref() == Some(job_id))
            {
                return Some((proj.id.clone(), t.clone(), "job_id"));
            }
        }
        for proj in &projects {
            if let Some(t) = proj.takes.iter().rev().find(|t| t.id == job_id) {
                return Some((proj.id.clone(), t.clone(), "take_id"));
            }
        }
        None
    }

    /// Recover any stale `running`/`queued` takes left behind after a previous server restart/crash.
    pub fn recover_stale_takes(&self) -> usize {
        let Ok(projects) = self.list_projects() else {
            return 0;
        };
        let mut recovered = 0usize;
        for mut proj in projects {
            let mut changed = false;
            for t in &mut proj.takes {
                if t.status == "running" || t.status == "queued" {
                    t.status = "cancelled".to_string();
                    if t.error.is_none() {
                        t.error = Some("サーバー再起動により中断されました".to_string());
                    }
                    changed = true;
                    recovered += 1;
                }
            }
            if changed {
                let _ = self.save_project(&proj);
            }
        }
        recovered
    }

    /// Delete selected takes and garbage-collect assets no longer referenced by any remaining take.
    /// Protects any take currently adopted by a Cut (`active_take_id`) or live `running`/`queued` in `JobManager`.
    pub fn delete_takes(
        &self,
        proj: &mut ProjectData,
        take_ids: &[String],
        live_active_take_ids: &HashSet<String>,
    ) -> Result<(usize, usize), String> {
        let mut protected: HashSet<String> = HashSet::new();
        for cut in &proj.cuts {
            if let Some(ref aid) = cut.active_take_id {
                protected.insert(aid.clone());
            }
        }
        for tid in live_active_take_ids {
            protected.insert(tid.clone());
        }

        let mut skipped_protected = 0usize;
        let mut del_set: HashSet<&str> = HashSet::new();
        for id in take_ids {
            if protected.contains(id) {
                skipped_protected += 1;
            } else {
                del_set.insert(id.as_str());
            }
        }
        if del_set.is_empty() && skipped_protected > 0 {
            return Err(
                "カットで選択中（採用中）または生成中・キュー待機中の履歴は削除できません".to_string(),
            );
        }

        let odir = self.outputs_dir(&proj.id)?;
        let before = proj.takes.len();
        let mut removed = Vec::new();
        proj.takes.retain(|t| {
            if del_set.contains(t.id.as_str()) {
                removed.push(t.clone());
                false
            } else {
                true
            }
        });
        // Repair cut active_take_id if somehow deleted and bump cut revisions for affected cuts
        let mut affected_cut_ids: HashSet<String> = HashSet::new();
        for t in &removed {
            if !t.cut_id.is_empty() {
                affected_cut_ids.insert(t.cut_id.clone());
            }
        }
        for cut in &mut proj.cuts {
            if let Some(ref aid) = cut.active_take_id {
                if del_set.contains(aid.as_str()) {
                    cut.active_take_id = proj
                        .takes
                        .iter()
                        .rev()
                        .find(|t| t.cut_id == cut.id && t.status == "done")
                        .map(|t| t.id.clone());
                    affected_cut_ids.insert(cut.id.clone());
                }
            }
        }
        let now_del = now_unix_secs();
        if !affected_cut_ids.is_empty() {
            for cid in &affected_cut_ids {
                proj.touch_cut_by_id(cid, now_del);
            }
        } else if !removed.is_empty() {
            proj.touch_project(now_del);
        }
        // Garbage-collect assets that are no longer referenced by any remaining take
        // (Only GC if takes were removed; keep newly uploaded assets that were never used in deleted takes!)
        let mut deleted_asset_candidates = HashSet::new();
        for t in &removed {
            t.assets.collect_ids(&mut deleted_asset_candidates);
        }
        let mut still_referenced = HashSet::new();
        for t in &proj.takes {
            t.assets.collect_ids(&mut still_referenced);
        }
        // Also protect any asset currently referenced by a Cut's persisted Generation Settings or SFX files
        for c in &proj.cuts {
            if let Some(ref settings) = c.settings {
                if let Some(assets_v) = settings.get("assets") {
                    TakeAssets::from_json(assets_v).collect_ids(&mut still_referenced);
                }
            }
            for sfx in &c.sfx_files {
                if !sfx.asset.is_empty() {
                    still_referenced.insert(sfx.asset.clone());
                }
            }
        }
        // Protect external videos referenced in sequence_edit inserts
        for ins in &proj.sequence_edit.inserts {
            if !ins.asset_id.is_empty() {
                still_referenced.insert(ins.asset_id.clone());
            }
        }
        let adir = self.assets_dir(&proj.id)?;
        let mut asset_files_to_remove: Vec<PathBuf> = Vec::new();
        for cand in deleted_asset_candidates {
            if !still_referenced.contains(&cand) {
                if let Some(meta) = proj.assets.remove(&cand) {
                    asset_files_to_remove.push(adir.join(meta.file_name()));
                }
            }
        }
        // A07: Commit updated project.json FIRST before deleting media files on disk!
        self.save_project(proj)?;
        for t in &removed {
            for f in [&t.video_preview, &t.video_master, &t.audio_wav, &t.thumb] {
                if let Some(name) = f {
                    let p = odir.join(name);
                    if p.is_file() {
                        if let Err(e) = fs::remove_file(&p) {
                            eprintln!("[WARN] Failed to delete take output {}: {}", p.display(), e);
                        }
                    }
                }
            }
        }
        for p in asset_files_to_remove {
            if p.is_file() {
                if let Err(e) = fs::remove_file(&p) {
                    eprintln!("[WARN] Failed to delete GC asset {}: {}", p.display(), e);
                }
            }
        }
        Ok((before - proj.takes.len(), skipped_protected))
    }
}
