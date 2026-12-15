use crate::config::AppConfig;
use crate::json::JsonValue;
use crate::store::{ProjectData, ProjectStore, TakeRecord, now_unix_secs};
use std::collections::{BTreeMap, HashMap, VecDeque};
use std::fs;
use std::io::{BufRead, BufReader, Write};
use std::path::{Path, PathBuf};
use std::process::{Child, ChildStdin, Command, Stdio};
use std::sync::mpsc::{self, Receiver};
use std::sync::{Arc, Condvar, Mutex};
use std::thread;
use std::time::{Duration, Instant};

#[derive(Debug, Clone)]
pub struct GpuInfo {
    pub device_id: i32,
    pub name: String,
    pub pci_bus: String, // e.g. "04" (local) or "node@04" (virtual/remote)
    pub sm: String,
    pub free_gib: f64,
    pub total_gib: f64,
    pub util_pct: Option<u32>,
    pub remote_node_id: Option<String>,
    pub remote_node_name: Option<String>,
    pub remote_pci_bus: Option<String>,
    pub online: bool,
}

impl GpuInfo {
    pub fn is_rdna4(&self) -> bool {
        let lower = self.name.to_ascii_lowercase();
        lower.contains("gfx1200") || lower.contains("gfx1201")
    }

    pub fn is_remote(&self) -> bool {
        self.remote_node_id.is_some()
    }

    pub fn to_json(&self) -> JsonValue {
        let mut m = JsonValue::obj();
        m.insert("device_id".into(), JsonValue::Number(self.device_id as f64));
        m.insert("name".into(), JsonValue::Str(self.name.clone()));
        m.insert("pci_bus".into(), JsonValue::Str(self.pci_bus.clone()));
        m.insert("sm".into(), JsonValue::Str(self.sm.clone()));
        m.insert("free_gib".into(), JsonValue::Number((self.free_gib * 100.0).round() / 100.0));
        m.insert("total_gib".into(), JsonValue::Number((self.total_gib * 100.0).round() / 100.0));
        m.insert(
            "util_pct".into(),
            self.util_pct.map(|u| JsonValue::Number(u as f64)).unwrap_or(JsonValue::Null),
        );
        m.insert("is_rdna4".into(), JsonValue::Bool(self.is_rdna4()));
        m.insert("is_remote".into(), JsonValue::Bool(self.is_remote()));
        m.insert("online".into(), JsonValue::Bool(self.online));
        m.insert(
            "remote_node_id".into(),
            self.remote_node_id
                .clone()
                .map(JsonValue::Str)
                .unwrap_or(JsonValue::Null),
        );
        m.insert(
            "remote_node_name".into(),
            self.remote_node_name
                .clone()
                .map(JsonValue::Str)
                .unwrap_or(JsonValue::Null),
        );
        m.insert(
            "remote_pci_bus".into(),
            self.remote_pci_bus
                .clone()
                .map(JsonValue::Str)
                .unwrap_or(JsonValue::Null),
        );
        JsonValue::from_obj(m)
    }
}

pub fn detect_local_gpus(cfg: &AppConfig) -> Vec<GpuInfo> {
    // Query live utilization & VRAM via nvidia-smi keyed by uppercase 2-char PCI bus
    let mut smi_map: HashMap<String, (f64, f64, u32)> = HashMap::new();
    if let Ok(out) = Command::new("nvidia-smi")
        .args([
            "--query-gpu=pci.bus_id,memory.free,memory.total,utilization.gpu",
            "--format=csv,noheader,nounits",
        ])
        .output()
    {
        if out.status.success() {
            let txt = String::from_utf8_lossy(&out.stdout);
            for line in txt.lines() {
                let parts: Vec<&str> = line.split(',').map(|s| s.trim()).collect();
                if parts.len() >= 4 {
                    // pci.bus_id looks like "00000000:04:00.0"
                    let segs: Vec<&str> = parts[0].split(':').collect();
                    if segs.len() >= 2 {
                        let bus = segs[1].to_ascii_uppercase();
                        let free_mib = parts[1].parse::<f64>().unwrap_or(0.0);
                        let tot_mib = parts[2].parse::<f64>().unwrap_or(0.0);
                        let util = parts[3].parse::<u32>().unwrap_or(0);
                        smi_map.insert(bus, (free_mib / 1024.0, tot_mib / 1024.0, util));
                    }
                }
            }
        }
    }

    let mut gpus = Vec::new();
    if cfg.h3rust_exe.is_file() {
        if let Ok(out) = Command::new(&cfg.h3rust_exe).arg("info").output() {
            if out.status.success() {
                let txt = String::from_utf8_lossy(&out.stdout);
                for line in txt.lines() {
                    let t = line.trim();
                    if !t.starts_with("[GPU ") {
                        continue;
                    }
                    // [GPU 2] NVIDIA GeForce RTX 5090 | PCI 04:00 | SM 12.0 | 170 SMs | VRAM 30.26 / 31.84 GiB
                    let Some(rb) = t.find(']') else { continue };
                    let dev_id = t[5..rb].trim().parse::<i32>().unwrap_or(0);
                    let rest = t[rb + 1..].trim();
                    let parts: Vec<&str> = rest.split('|').map(|s| s.trim()).collect();
                    let name = parts.first().copied().unwrap_or("GPU").to_string();
                    let mut pci_bus = String::new();
                    let mut sm = String::new();
                    let mut free_gib = 0.0f64;
                    let mut total_gib = 0.0f64;
                    for p in parts.iter().skip(1) {
                        if let Some(v) = p.strip_prefix("PCI ") {
                            pci_bus = v.split(':').next().unwrap_or(v).trim().to_ascii_uppercase();
                        } else if let Some(v) = p.strip_prefix("SM ").or_else(|| p.strip_prefix("GFX ")) {
                            sm = v.trim().to_string();
                        } else if let Some(v) = p.strip_prefix("VRAM ") {
                            let clean = v.trim_end_matches("GiB").trim();
                            if let Some((f, tot)) = clean.split_once('/') {
                                free_gib = f.trim().parse().unwrap_or(0.0);
                                total_gib = tot.trim().parse().unwrap_or(0.0);
                            }
                        }
                    }
                    let util_pct = smi_map.get(&pci_bus).map(|&(f, tot, u)| {
                        if total_gib <= 0.1 {
                            free_gib = f;
                            total_gib = tot;
                        }
                        u
                    });
                    gpus.push(GpuInfo {
                        device_id: dev_id,
                        name,
                        pci_bus,
                        sm,
                        free_gib,
                        total_gib,
                        util_pct,
                        remote_node_id: None,
                        remote_node_name: None,
                        remote_pci_bus: None,
                        online: true,
                    });
                }
            }
        }
    }

    // Fallback to nvidia-smi if h3rust.exe is not found yet
    if gpus.is_empty() {
        if let Ok(out) = Command::new("nvidia-smi")
            .args([
                "--query-gpu=index,name,pci.bus_id,memory.free,memory.total,utilization.gpu",
                "--format=csv,noheader,nounits",
            ])
            .output()
        {
            if out.status.success() {
                let txt = String::from_utf8_lossy(&out.stdout);
                for line in txt.lines() {
                    let parts: Vec<&str> = line.split(',').map(|s| s.trim()).collect();
                    if parts.len() >= 6 {
                        let segs: Vec<&str> = parts[2].split(':').collect();
                        let bus = segs.get(1).copied().unwrap_or("00").to_ascii_uppercase();
                        gpus.push(GpuInfo {
                            device_id: parts[0].parse().unwrap_or(0),
                            name: parts[1].to_string(),
                            pci_bus: bus,
                            sm: "-".to_string(),
                            free_gib: parts[3].parse::<f64>().unwrap_or(0.0) / 1024.0,
                            total_gib: parts[4].parse::<f64>().unwrap_or(0.0) / 1024.0,
                            util_pct: parts[5].parse().ok(),
                            remote_node_id: None,
                            remote_node_name: None,
                            remote_pci_bus: None,
                            online: true,
                        });
                    }
                }
            }
        }
    }
    gpus
}

/// Returns local GPUs plus virtual GPUs from all enabled reachable remote Studio nodes.
pub fn detect_gpus(cfg: &AppConfig) -> Vec<GpuInfo> {
    let mut gpus = detect_local_gpus(cfg);
    let probes = crate::remote::probe_all_remote_nodes(cfg, false, 1500);
    for p in probes {
        if p.online {
            gpus.extend(p.gpus);
        } else {
            gpus.push(GpuInfo {
                device_id: -1,
                name: p.node.name.clone(),
                pci_bus: format!("{}@offline", p.node.id),
                sm: String::new(),
                free_gib: 0.0,
                total_gib: 0.0,
                util_pct: None,
                remote_node_id: Some(p.node.id),
                remote_node_name: Some(p.node.name),
                remote_pci_bus: None,
                online: false,
            });
        }
    }
    gpus
}

#[derive(Debug, Clone)]
pub struct ModelInventory {
    pub models_dir: Option<String>,
    pub has_ref2va_int8: bool,
    pub has_ref2va_w6a8: bool,
    pub has_fl2va_int8: bool,
    pub has_fl2va_w6a8: bool,
    pub diffusion_files: Vec<String>,
    pub lora_files: Vec<String>,
    pub ref2v_turbo_4step: Option<String>,
    pub ref2v_turbo_8step: Option<String>,
    pub fl2v_turbo_4step: Option<String>,
    pub fl2v_turbo_8step: Option<String>,
}

impl ModelInventory {
    pub fn scan(cfg: &AppConfig) -> Self {
        let mut inv = Self {
            models_dir: cfg.models_dir.as_ref().map(|p| p.to_string_lossy().to_string()),
            has_ref2va_int8: false,
            has_ref2va_w6a8: false,
            has_fl2va_int8: false,
            has_fl2va_w6a8: false,
            diffusion_files: Vec::new(),
            lora_files: Vec::new(),
            ref2v_turbo_4step: None,
            ref2v_turbo_8step: None,
            fl2v_turbo_4step: None,
            fl2v_turbo_8step: None,
        };
        let Some(ref mdir) = cfg.models_dir else {
            return inv;
        };
        if let Ok(rd) = fs::read_dir(mdir.join("diffusion_models")) {
            for e in rd.flatten() {
                let p = e.path();
                if p.extension().and_then(|x| x.to_str()) == Some("safetensors") {
                    let name = e.file_name().to_string_lossy().to_string();
                    let low = name.to_ascii_lowercase();
                    if low == "minimax_h3_ref2va_pruned_int8_convrot.safetensors" {
                        inv.has_ref2va_int8 = true;
                    } else if low == "minimax_h3_ref2va_pruned_w6a8.safetensors" {
                        inv.has_ref2va_w6a8 = true;
                    } else if low == "minimax_h3_fl2va_pruned_int8_convrot.safetensors" {
                        inv.has_fl2va_int8 = true;
                    } else if low == "minimax_h3_fl2va_pruned_w6a8.safetensors" {
                        inv.has_fl2va_w6a8 = true;
                    }
                    inv.diffusion_files.push(name);
                }
            }
        }
        inv.diffusion_files.sort();
        if let Ok(rd) = fs::read_dir(mdir.join("loras")) {
            for e in rd.flatten() {
                let p = e.path();
                if p.extension().and_then(|x| x.to_str()) == Some("safetensors") {
                    let name = e.file_name().to_string_lossy().to_string();
                    let full = p.to_string_lossy().to_string();
                    let low = name.to_ascii_lowercase();
                    if low.contains("ref2v_turbo_4step") {
                        inv.ref2v_turbo_4step = Some(full);
                    } else if low.contains("ref2v_turbo_8step") {
                        inv.ref2v_turbo_8step = Some(full);
                    } else if low.contains("fl2v_turbo_4step") {
                        inv.fl2v_turbo_4step = Some(full);
                    } else if low.contains("fl2v_turbo_8step") {
                        inv.fl2v_turbo_8step = Some(full);
                    }
                    inv.lora_files.push(name);
                }
            }
        }
        inv.lora_files.sort();
        inv
    }

    pub fn to_json(&self) -> JsonValue {
        let mut m = JsonValue::obj();
        m.insert(
            "models_dir".into(),
            self.models_dir.clone().map(JsonValue::Str).unwrap_or(JsonValue::Null),
        );
        m.insert("has_ref2va_int8".into(), JsonValue::Bool(self.has_ref2va_int8));
        m.insert("has_ref2va_w6a8".into(), JsonValue::Bool(self.has_ref2va_w6a8));
        m.insert("has_fl2va_int8".into(), JsonValue::Bool(self.has_fl2va_int8));
        m.insert("has_fl2va_w6a8".into(), JsonValue::Bool(self.has_fl2va_w6a8));
        m.insert(
            "diffusion_files".into(),
            JsonValue::Array(self.diffusion_files.iter().cloned().map(JsonValue::Str).collect()),
        );
        m.insert(
            "lora_files".into(),
            JsonValue::Array(self.lora_files.iter().cloned().map(JsonValue::Str).collect()),
        );
        m.insert(
            "ref2v_turbo_4step".into(),
            self.ref2v_turbo_4step.clone().map(JsonValue::Str).unwrap_or(JsonValue::Null),
        );
        m.insert(
            "ref2v_turbo_8step".into(),
            self.ref2v_turbo_8step.clone().map(JsonValue::Str).unwrap_or(JsonValue::Null),
        );
        m.insert(
            "fl2v_turbo_4step".into(),
            self.fl2v_turbo_4step.clone().map(JsonValue::Str).unwrap_or(JsonValue::Null),
        );
        m.insert(
            "fl2v_turbo_8step".into(),
            self.fl2v_turbo_8step.clone().map(JsonValue::Str).unwrap_or(JsonValue::Null),
        );
        JsonValue::from_obj(m)
    }
}

pub fn system_prompt_presets_json() -> JsonValue {
    let presets = [
        (
            "none",
            "なし（プロンプトのみ）",
            "",
        ),
        (
            "anime_tv",
            "日本TVアニメ（セル画・高品質）",
            "One single continuous TV-anime shot in Japanese anime cel style. Crisp thin clean line art, flat shadow cel shading, rich painted backgrounds, consistent character design, face, hair, and clothing throughout the entire shot. No cuts, no subtitles, no text overlays.",
        ),
        (
            "anime_dialogue",
            "アニメ会話・演技重視（カメラ安定）",
            "One continuous Japanese TV-anime shot with a steady camera and natural character acting. Expressive eyes, subtle breathing, accurate lip sync and natural pauses, soft hair and fabric movement. Keep lighting, color palette, and character identity strictly consistent.",
        ),
        (
            "anime_action",
            "アニメアクション・カメラワーク重視",
            "Dynamic Japanese anime shot with smooth cinematic camera motion, clear spatial continuity, crisp key-animation weight, natural motion blur only on fast limbs, consistent character proportions and background perspective. No jump cuts.",
        ),
        (
            "cinematic_live",
            "実写シネマティック（映画調・自然光）",
            "Cinematic live-action film shot on 35mm lens, natural lighting, realistic skin texture and micro-expressions, shallow depth of field, smooth stabilized camera movement, physically accurate cloth and hair motion, coherent ambient soundscape. No cuts, no watermarks.",
        ),
        (
            "cg_3d",
            "3DCG / ゲームシネマティック",
            "High-end 3D CG cinematic shot with physically based rendering, volumetric lighting, detailed textures, smooth keyframe-accurate character animation, stable camera framing, coherent environmental audio.",
        ),
        (
            "painterly",
            "イラスト・絵画調（ファンタジー）",
            "Atmospheric painterly illustration brought to life in one continuous shot. Soft brushwork textures, warm dramatic lighting, gentle environmental motion such as drifting dust, wind, and light rays, preserving exact color harmony.",
        ),
    ];
    JsonValue::Array(
        presets
            .iter()
            .map(|(id, label, text)| {
                let mut m = JsonValue::obj();
                m.insert("id".into(), JsonValue::Str((*id).to_string()));
                m.insert("label".into(), JsonValue::Str((*label).to_string()));
                m.insert("text".into(), JsonValue::Str((*text).to_string()));
                JsonValue::from_obj(m)
            })
            .collect(),
    )
}

/// Align frame count to MiniMax H3 temporal grid (17k + 5), matching `pipeline::temporal_shape`.
pub const MAX_STANDARD_FRAMES: usize = 362;
pub const MAX_CW_FRAMES: usize = 1569; // 9 even windows: 170 * 8 + 209 (~65.4s @ 24fps)

pub fn max_frames_for_manual_params(mp: &JsonValue) -> usize {
    let cw_mode = mp.get_str("context_windows").unwrap_or("off");
    if cw_mode == "on" || cw_mode == "auto" {
        MAX_CW_FRAMES
    } else {
        MAX_STANDARD_FRAMES
    }
}

pub fn align_h3_frames(raw_frames: usize) -> usize {
    if raw_frames <= 5 {
        5
    } else {
        ((raw_frames - 5 + 16) / 17) * 17 + 5
    }
}

pub struct ResolvedPlan {
    pub model: String,
    pub lora: String,
    pub fl2va_mode: bool,
    pub args: Vec<String>,
    pub summary: String,
    pub warning: Option<String>,
    pub manual_params: JsonValue,
}

pub fn is_rdna4_gpu_name(name: &str) -> bool {
    let lower = name.to_ascii_lowercase();
    lower.contains("gfx1200") || lower.contains("gfx1201")
}

/// Resolve CLI arguments for `h3rust.exe generate` from a TakeRecord + ModelInventory.
pub fn resolve_generation_plan(
    cfg: &AppConfig,
    inv: &ModelInventory,
    proj: &ProjectData,
    store: &ProjectStore,
    take: &TakeRecord,
    prompt_file_path: &Path,
    out_prefix: &Path,
    cancel_file: &Path,
    rdna4_fast_mode: bool,
) -> Result<ResolvedPlan, String> {
    let mp = &take.manual_params;
    let cw_windows_raw = mp.get("cw_windows").and_then(JsonValue::as_array);
    let cw_has_ref_videos = cw_windows_raw
        .map(|arr| {
            arr.iter().any(|w| {
                w.get("ref_videos")
                    .and_then(JsonValue::as_array)
                    .map(|v| !v.is_empty())
                    .unwrap_or(false)
            })
        })
        .unwrap_or(false);
    let cw_has_ref_images = cw_windows_raw
        .map(|arr| {
            arr.iter().any(|w| {
                w.get("ref_images")
                    .and_then(JsonValue::as_array)
                    .map(|v| !v.is_empty())
                    .unwrap_or(false)
            })
        })
        .unwrap_or(false);
    let has_ref_videos = !take.assets.ref_videos.is_empty() || cw_has_ref_videos;
    let has_ref_images = !take.assets.ref_images.is_empty() || cw_has_ref_images;
    let has_ref_audios = !take.assets.ref_audios.is_empty();
    let has_any_ref = has_ref_videos || has_ref_images || has_ref_audios;
    let has_keys = take.assets.first_key.is_some()
        || take.assets.last_key.is_some()
        || !take.assets.keys.is_empty();
    let use_cfg = take.cfg > 1.001;

    let mut warning: Option<String> = None;
    let is_manual = take.param_mode == "manual";

    // 1. Model selection (honored in BOTH auto and manual modes when explicitly specified)
    let requested_model = mp.get_str("model").unwrap_or("auto").trim();

    let (model_arg, is_fl2va_model) = if requested_model != "auto" && !requested_model.is_empty() {
        let low = requested_model.to_ascii_lowercase();
        let fl = low.contains("fl2v");
        let resolved = if requested_model == "ref2va"
            || requested_model == "ref2va-w6a8"
            || requested_model == "fl2va"
            || requested_model == "fl2va-w6a8"
            || Path::new(requested_model).is_absolute()
        {
            requested_model.to_string()
        } else if let Some(ref mdir) = cfg.models_dir {
            mdir.join("diffusion_models")
                .join(requested_model)
                .to_string_lossy()
                .to_string()
        } else {
            requested_model.to_string()
        };
        (resolved, fl)
    } else if has_any_ref {
        if inv.has_ref2va_int8 {
            ("ref2va".to_string(), false)
        } else if inv.has_ref2va_w6a8 {
            ("ref2va-w6a8".to_string(), false)
        } else {
            ("ref2va".to_string(), false)
        }
    } else {
        // I2V / FL2V / T2V -> prefer FL2VA if installed, fallback to Ref2VA
        if inv.has_fl2va_int8 {
            ("fl2va".to_string(), true)
        } else if inv.has_fl2va_w6a8 {
            ("fl2va-w6a8".to_string(), true)
        } else if inv.has_ref2va_int8 {
            warning = Some("FL2VA モデル未検出のため Ref2VA モデルに自動フォールバックしました。".to_string());
            ("ref2va".to_string(), false)
        } else if inv.has_ref2va_w6a8 {
            warning = Some("FL2VA モデル未検出のため Ref2VA-W6A8 モデルに自動フォールバックしました。".to_string());
            ("ref2va-w6a8".to_string(), false)
        } else {
            ("ref2va".to_string(), false)
        }
    };

    let fl2va_mode = if is_manual {
        mp.get_bool("fl2va_mode").unwrap_or(is_fl2va_model && has_keys && !has_any_ref)
    } else {
        is_fl2va_model && has_keys && !has_any_ref
    };

    // 2. Primary LoRA & Extra LoRAs (honored in BOTH auto and manual modes)
    let resolve_lora_spec = |raw_name: &str, strength: f64, mode_str: &str| -> (String, String) {
        let p = if Path::new(raw_name).is_absolute() || raw_name == "turbo" {
            raw_name.to_string()
        } else if let Some(ref mdir) = cfg.models_dir {
            mdir.join("loras").join(raw_name).to_string_lossy().to_string()
        } else {
            raw_name.to_string()
        };
        let suffix = if mode_str == "bypass" {
            ":bypass"
        } else if mode_str == "merge" {
            ":merge"
        } else {
            ""
        };
        let label = Path::new(&p)
            .file_name()
            .and_then(|x| x.to_str())
            .unwrap_or(&p)
            .to_string();
        (format!("{}:{:.2}{}", p, strength, suffix), label)
    };

    let requested_lora = mp.get_str("lora").unwrap_or("auto").trim();
    let manual_lora_strength = mp.get_f64("lora_strength").unwrap_or(1.0);
    let manual_lora_mode = mp.get_str("lora_mode").unwrap_or("comfy");

    let mut lora_specs: Vec<String> = Vec::new();
    let mut lora_labels: Vec<String> = Vec::new();
    let mut primary_lora_label = String::from("none");

    if requested_lora == "none" {
        // Explicitly no primary LoRA
    } else if requested_lora != "auto" && !requested_lora.is_empty() {
        let (spec, lbl) = resolve_lora_spec(requested_lora, manual_lora_strength, manual_lora_mode);
        primary_lora_label = lbl.clone();
        lora_specs.push(spec);
        lora_labels.push(if (manual_lora_strength - 1.0).abs() > 0.005 {
            format!("{} ({:.2})", lbl, manual_lora_strength)
        } else {
            lbl.clone()
        });
        // Helpful warning if user puts a non-Turbo LoRA into the primary slot in Auto mode (CFG=1.0)
        if !is_manual && !use_cfg && !requested_lora.to_ascii_lowercase().contains("turbo") {
            warning = Some(
                "自動設定のメイン LoRA に Turbo 以外が指定されています。Turbo 加速と併用したい場合はメインを「自動選択」にし、「追加 LoRA」欄へ指定してください。"
                    .to_string(),
            );
        }
    } else if !use_cfg {
        // Auto LoRA when CFG == 1.0 (Turbo distilled)
        let chosen = if is_fl2va_model {
            if (take.priority == "max_quality" || take.priority == "quality") && inv.fl2v_turbo_8step.is_some() {
                inv.fl2v_turbo_8step.clone()
            } else {
                inv.fl2v_turbo_4step.clone().or_else(|| inv.ref2v_turbo_4step.clone())
            }
        } else if take.priority == "max_quality" && inv.ref2v_turbo_8step.is_some() {
            inv.ref2v_turbo_8step.clone()
        } else {
            inv.ref2v_turbo_4step.clone()
        };
        if let Some(lp) = chosen {
            let lbl = Path::new(&lp)
                .file_name()
                .and_then(|x| x.to_str())
                .unwrap_or(&lp)
                .to_string();
            primary_lora_label = lbl.clone();
            lora_specs.push(format!("{}:1.0", lp));
            lora_labels.push(lbl);
        }
    }

    // Optional Extra LoRA (stacked on top of primary/auto Turbo LoRA, e.g. Motion_Repair_V2)
    let extra_lora_single = mp.get_str("extra_lora").unwrap_or("none").trim();
    let extra_lora_strength = mp.get_f64("extra_lora_strength").unwrap_or(1.0);
    let extra_lora_mode = mp.get_str("extra_lora_mode").unwrap_or("comfy");
    if !extra_lora_single.is_empty() && extra_lora_single != "none" && extra_lora_single != "auto" {
        let (spec, lbl) = resolve_lora_spec(extra_lora_single, extra_lora_strength, extra_lora_mode);
        lora_specs.push(spec);
        lora_labels.push(format!("{} ({:.2})", lbl, extra_lora_strength));
    }
    if let Some(arr) = mp.get("extra_loras").and_then(JsonValue::as_array) {
        for item in arr {
            let (raw_name, str_val, mode_val) = if let Some(s) = item.as_str() {
                (s.trim(), 1.0, "comfy")
            } else {
                let n = item
                    .get_str("lora")
                    .or_else(|| item.get_str("path"))
                    .unwrap_or("")
                    .trim();
                let st = item.get_f64("strength").unwrap_or(1.0);
                let md = item.get_str("mode").unwrap_or("comfy");
                (n, st, md)
            };
            if raw_name.is_empty() || raw_name == "none" || raw_name == "auto" {
                continue;
            }
            if raw_name == extra_lora_single {
                continue;
            }
            let (spec, lbl) = resolve_lora_spec(raw_name, str_val, mode_val);
            lora_specs.push(spec);
            lora_labels.push(format!("{} ({:.2})", lbl, str_val));
        }
    }

    let lora_label = if !lora_labels.is_empty() {
        lora_labels.join(" + ")
    } else if use_cfg {
        "なし (CFG>1.0ベース推論)".to_string()
    } else {
        "なし".to_string()
    };

    let mut args: Vec<String> = Vec::new();
    args.push("generate".into());
    if !take.gpu_pci_bus.trim().is_empty() {
        args.push("--pci-bus".into());
        args.push(take.gpu_pci_bus.trim().to_string());
    }
    args.push("--id".into());
    args.push(take.id.clone());
    args.push("--model".into());
    args.push(model_arg.clone());

    for ls in &lora_specs {
        args.push("--lora".into());
        args.push(ls.clone());
    }

    args.push("--width".into());
    args.push(take.width.to_string());
    args.push("--height".into());
    args.push(take.height.to_string());
    args.push("--frames".into());
    args.push(take.aligned_frames.to_string());
    args.push("--fps".into());
    args.push(take.fps.to_string());
    args.push("--seed".into());
    args.push(take.seed.to_string());
    args.push("--cfg".into());
    args.push(format!("{:.3}", take.cfg));

    args.push("--prompt-file".into());
    args.push(prompt_file_path.to_string_lossy().to_string());

    let eff_neg = take
        .enhanced_negative_prompt
        .as_deref()
        .filter(|s| !s.trim().is_empty())
        .unwrap_or(&take.negative_prompt);
    if !eff_neg.trim().is_empty() {
        if !use_cfg {
            warning = Some(
                "ネガティブプロンプトが入力されていますが CFG=1.0 のため適用されません（有効にするには CFG > 1.0 を指定してください）。"
                    .to_string(),
            );
        } else {
            args.push("--negative-prompt".into());
            args.push(eff_neg.to_string());
        }
    }

    // Attach media assets
    for aid in &take.assets.ref_images {
        let (p, _) = store.asset_file_path(proj, aid)?;
        args.push("--ref-image".into());
        args.push(p.to_string_lossy().to_string());
    }
    for aid in &take.assets.ref_videos {
        let (p, _) = store.asset_file_path(proj, aid)?;
        args.push("--ref-video".into());
        args.push(p.to_string_lossy().to_string());
    }
    for aid in &take.assets.ref_audios {
        let (p, _) = store.asset_file_path(proj, aid)?;
        args.push("--ref-audio".into());
        args.push(p.to_string_lossy().to_string());
    }
    // Validate arbitrary keyframes against aligned frame count (17k+5)
    let mut non_unit_strength = false;
    for k in &take.assets.keys {
        if k.frame_idx >= take.aligned_frames {
            return Err(format!(
                "キーフレームのコマ番号 frame_idx={} がカットの実尺 {} コマ（有効範囲: 0..{}）を超えています",
                k.frame_idx,
                take.aligned_frames,
                take.aligned_frames.saturating_sub(1)
            ));
        }
        if (k.strength - 1.0).abs() > 1e-4 {
            non_unit_strength = true;
        }
    }
    if non_unit_strength && warning.is_none() {
        warning = Some(
            "MiniMax H3 の AddGuide には strength 調整がないため、すべてのキーは ComfyUI と同じく strength=1.0 固定で適用されます。"
                .to_string(),
        );
    }

    let last_frame_idx = take.aligned_frames.saturating_sub(1);
    if !fl2va_mode && !take.assets.keys.is_empty() {
        // In Ref2VA mode, merge first_key (0), last_key (last_frame_idx), and keys[] in ascending frame_idx order
        // (same frame deduplicated; identical to chaining MiniMaxH3AddGuide nodes in ComfyUI).
        let mut ordered_keys: std::collections::BTreeMap<usize, String> = std::collections::BTreeMap::new();
        if let Some(ref aid) = take.assets.first_key {
            ordered_keys.insert(0, aid.clone());
        }
        if let Some(ref aid) = take.assets.last_key {
            ordered_keys.insert(last_frame_idx, aid.clone());
        }
        for k in &take.assets.keys {
            ordered_keys.insert(k.frame_idx, k.asset.clone());
        }
        for (f_idx, aid) in ordered_keys {
            let (p, _) = store.asset_file_path(proj, &aid)?;
            args.push("--guide-key".into());
            args.push(format!("{}:{}", f_idx, p.to_string_lossy()));
        }
    } else {
        // Legacy / FL2VA path: keep --first-key / --last-key and emit any extra guide keys in ascending order
        let key_at_0 = take.assets.keys.iter().find(|k| k.frame_idx == 0).map(|k| k.asset.as_str());
        let key_at_last = take
            .assets
            .keys
            .iter()
            .find(|k| k.frame_idx == last_frame_idx)
            .map(|k| k.asset.as_str());
        let eff_first = key_at_0.or(take.assets.first_key.as_deref());
        let eff_last = key_at_last.or(take.assets.last_key.as_deref());
        if let Some(aid) = eff_first {
            let (p, _) = store.asset_file_path(proj, aid)?;
            args.push("--first-key".into());
            args.push(p.to_string_lossy().to_string());
        }
        if let Some(aid) = eff_last {
            let (p, _) = store.asset_file_path(proj, aid)?;
            args.push("--last-key".into());
            args.push(p.to_string_lossy().to_string());
        }
        let mut mid_keys: Vec<(usize, &str)> = take
            .assets
            .keys
            .iter()
            .filter(|k| {
                !(k.frame_idx == 0 && eff_first.is_some())
                    && !(k.frame_idx == last_frame_idx && eff_last.is_some())
            })
            .map(|k| (k.frame_idx, k.asset.as_str()))
            .collect();
        mid_keys.sort_by_key(|(f, _)| *f);
        for (f_idx, aid) in mid_keys {
            let (p, _) = store.asset_file_path(proj, aid)?;
            args.push("--guide-key".into());
            args.push(format!("{}:{}", f_idx, p.to_string_lossy()));
        }
    }
    if fl2va_mode {
        args.push("--fl2va-mode".into());
    }

    // Audio mode
    if let Some(ref aid) = take.assets.audio {
        let (p, _) = store.asset_file_path(proj, aid)?;
        match take.audio_mode.as_str() {
            "lock" => {
                args.push("--lock-audio-wav".into());
                args.push(p.to_string_lossy().to_string());
            }
            _ => {
                args.push("--dialogue-wav".into());
                args.push(p.to_string_lossy().to_string());
            }
        }
    } else if take.audio_mode == "silence" {
        args.push("--silence".into());
    }

    // 3. Schedule, attention, previz-scale, VAE INT8
    let mut summary: String;
    let eff_preset: String;
    let eff_steps: u64;
    let mut eff_sampler = String::from("euler");
    let mut eff_scheduler = String::from("simple");
    let mut eff_attn: String;
    let mut eff_previz_scale: f64 = 0.5;
    let mut eff_offload_layers: i64 = -1;
    let mut eff_sigmas = String::new();
    let eff_vae_int8: bool;

    if is_manual {
        let preset = mp.get_str("preset").unwrap_or("express3");
        let sigmas = mp.get_str("sigmas").unwrap_or("").trim();
        eff_preset = preset.to_string();
        eff_steps = mp.get_u64("steps").unwrap_or(4).max(1);
        eff_sampler = mp.get_str("sampler").unwrap_or("euler").to_string();
        eff_scheduler = mp.get_str("scheduler").unwrap_or("simple").to_string();
        eff_sigmas = sigmas.to_string();
        if !sigmas.is_empty() {
            args.push("--sigmas".into());
            args.push(sigmas.to_string());
            if let Some(smp) = mp.get_str("sampler").filter(|s| !s.is_empty()) {
                args.push("--sampler".into());
                args.push(smp.to_string());
            }
        } else if preset == "custom" {
            args.push("--steps".into());
            args.push(eff_steps.to_string());
            args.push("--sampler".into());
            args.push(eff_sampler.clone());
            args.push("--scheduler".into());
            args.push(eff_scheduler.clone());
        } else {
            args.push("--preset".into());
            args.push(preset.to_string());
        }

        let attn = mp.get_str("attn").unwrap_or("dense-fp8-hq");
        eff_attn = attn.to_string();
        match attn {
            "dense-fp8" => args.push("--dense-fp8".into()),
            "dense-fp8-hq" => args.push("--dense-fp8-hq".into()),
            "exact" => {
                args.push("--attn".into());
                args.push("exact".into());
            }
            "sparse" => {
                args.push("--attn".into());
                args.push("sparse".into());
                if let Some(tau) = mp.get_f64("sparse_tau") {
                    args.push("--sparse-tau".into());
                    args.push(format!("{:.2}", tau));
                }
            }
            _ => {
                eff_attn = "dense-fp8-hq".to_string();
                args.push("--dense-fp8-hq".into());
            }
        }

        eff_previz_scale = mp.get_f64("previz_scale").unwrap_or(0.5);
        if has_ref_videos {
            args.push("--previz-scale".into());
            args.push(format!("{:.2}", eff_previz_scale));
        }
        eff_vae_int8 = mp.get_bool("video_vae_int8").unwrap_or(true);
        if eff_vae_int8 {
            args.push("--video-vae-int8".into());
        } else {
            args.push("--no-video-vae-int8".into());
        }
        if let Some(off) = mp.get_i64("offload_layers") {
            eff_offload_layers = off;
            if off >= 0 {
                args.push("--offload-layers".into());
                args.push(off.to_string());
            }
        }
        if let Some(sv) = mp.get_f64("shift_video") {
            args.push("--shift-video".into());
            args.push(format!("{:.2}", sv));
        }
        if let Some(sa) = mp.get_f64("shift_audio") {
            args.push("--shift-audio".into());
            args.push(format!("{:.2}", sa));
        }
        summary = format!("マニュアル ({} / {} / attn={})", model_arg, lora_label, attn);
    } else {
        // Smart Auto Mode
        if use_cfg {
            let steps: u64 = match take.priority.as_str() {
                "fastest" => 8,
                "speed" => 12,
                "quality" => 24,
                "max_quality" => 32,
                _ => 16,
            };
            eff_preset = "custom".to_string();
            eff_steps = steps;
            args.push("--steps".into());
            args.push(steps.to_string());
            args.push("--sampler".into());
            args.push("euler".into());
            args.push("--scheduler".into());
            args.push("simple".into());
            match take.priority.as_str() {
                "fastest" => {
                    eff_attn = "sparse".to_string();
                    eff_previz_scale = 0.5;
                    eff_vae_int8 = true;
                    args.push("--fp8-attn".into());
                    args.push("--sparse-tau".into());
                    args.push("0.85".into());
                    args.push("--no-dense-first-step".into());
                    args.push("--pv-skip".into());
                    args.push("-9.0".into());
                    if has_ref_videos {
                        args.push("--previz-scale".into());
                        args.push("0.5".into());
                        args.push("--previz-band-sec".into());
                        args.push("1.5".into());
                    }
                    args.push("--video-vae-int8".into());
                }
                "speed" => {
                    eff_attn = "dense-fp8".to_string();
                    eff_previz_scale = 0.5;
                    eff_vae_int8 = true;
                    args.push("--dense-fp8".into());
                    if has_ref_videos {
                        args.push("--previz-scale".into());
                        args.push("0.5".into());
                    }
                    args.push("--video-vae-int8".into());
                }
                "quality" | "max_quality" => {
                    eff_attn = "dense-fp8-hq".to_string();
                    eff_previz_scale = 0.75;
                    eff_vae_int8 = false;
                    args.push("--dense-fp8-hq".into());
                    if has_ref_videos {
                        args.push("--previz-scale".into());
                        args.push("0.75".into());
                    }
                    args.push("--no-video-vae-int8".into());
                }
                _ => {
                    eff_attn = "dense-fp8-hq".to_string();
                    eff_previz_scale = 0.5;
                    eff_vae_int8 = true;
                    args.push("--dense-fp8-hq".into());
                    if has_ref_videos {
                        args.push("--previz-scale".into());
                        args.push("0.5".into());
                    }
                    args.push("--video-vae-int8".into());
                }
            }
            summary = format!(
                "自動 [CFG {:.1} / {}段 / {} / {}]",
                take.cfg, steps, model_arg, take.priority
            );
            let cfg_warn = format!(
                "CFG > 1.0 のため Turbo LoRA が外れ、ベースモデル {} ステップ × 2 パス（通常の約 6〜10 倍の時間）になります。通常の速さに戻すには CFG を 1.0 にしてください。",
                steps
            );
            warning = Some(match warning {
                Some(prev) => format!("{} / {}", prev, cfg_warn),
                None => cfg_warn,
            });
        } else if is_fl2va_model {
            match take.priority.as_str() {
                "fastest" => {
                    eff_preset = "express3".to_string();
                    eff_steps = 3;
                    eff_attn = "sparse".to_string();
                    eff_vae_int8 = true;
                    args.push("--express3".into());
                    args.push("--fp8-attn".into());
                    args.push("--sparse-tau".into());
                    args.push("0.85".into());
                    args.push("--no-dense-first-step".into());
                    args.push("--pv-skip".into());
                    args.push("-9.0".into());
                    args.push("--video-vae-int8".into());
                    summary = format!("自動・最速 [{} / Express3 / 疎FP8++(tau=0.85) / INT8-VAE]", model_arg);
                }
                "speed" => {
                    eff_preset = "express3".to_string();
                    eff_steps = 3;
                    eff_attn = "dense-fp8".to_string();
                    eff_vae_int8 = true;
                    args.push("--express3".into());
                    args.push("--dense-fp8".into());
                    args.push("--video-vae-int8".into());
                    summary = format!("自動・速度優先 [{} / Express3 / 密FP8++ / INT8-VAE]", model_arg);
                }
                "quality" => {
                    if inv.fl2v_turbo_8step.is_some() {
                        eff_preset = "turbo8".to_string();
                        eff_steps = 8;
                        args.push("--preset".into());
                        args.push("turbo8".into());
                    } else {
                        eff_preset = "turbo4".to_string();
                        eff_steps = 4;
                        args.push("--preset".into());
                        args.push("turbo4".into());
                    }
                    eff_sampler = "res_multistep".to_string();
                    eff_attn = "dense-fp8-hq".to_string();
                    eff_vae_int8 = false;
                    args.push("--dense-fp8-hq".into());
                    args.push("--no-video-vae-int8".into());
                    summary = format!("自動・品質優先 [{} / {} / FP8++HQ / FP16-VAE]", model_arg, lora_label);
                }
                "max_quality" => {
                    eff_preset = "turbo8".to_string();
                    eff_steps = 8;
                    eff_sampler = "res_multistep".to_string();
                    eff_attn = "dense-fp8-hq".to_string();
                    eff_vae_int8 = false;
                    args.push("--preset".into());
                    args.push("turbo8".into());
                    args.push("--dense-fp8-hq".into());
                    args.push("--no-video-vae-int8".into());
                    summary = format!(
                        "自動・最高画質 [{} / Turbo8(8段) / {} / FP8++HQ / FP16-VAE]",
                        model_arg, lora_label
                    );
                }
                _ => {
                    eff_preset = "turbo4".to_string();
                    eff_steps = 4;
                    eff_attn = "dense-fp8-hq".to_string();
                    eff_vae_int8 = true;
                    args.push("--preset".into());
                    args.push("turbo4".into());
                    args.push("--dense-fp8-hq".into());
                    args.push("--video-vae-int8".into());
                    summary = format!("自動・バランス [{} / Turbo4(4段) / FP8++HQ / INT8-VAE]", model_arg);
                }
            }
        } else {
            // Ref2VA
            match take.priority.as_str() {
                "fastest" => {
                    eff_preset = "express3".to_string();
                    eff_steps = 3;
                    eff_attn = "sparse".to_string();
                    eff_previz_scale = 0.5;
                    eff_vae_int8 = true;
                    args.push("--express3".into());
                    args.push("--fp8-attn".into());
                    args.push("--sparse-tau".into());
                    args.push("0.85".into());
                    args.push("--no-dense-first-step".into());
                    args.push("--pv-skip".into());
                    args.push("-9.0".into());
                    if has_ref_videos {
                        args.push("--previz-scale".into());
                        args.push("0.5".into());
                        args.push("--previz-band-sec".into());
                        args.push("1.5".into());
                    }
                    args.push("--video-vae-int8".into());
                    summary = format!("自動・最速 [{} / Express3 / 疎FP8++(tau=0.85) / scale 0.5 / INT8-VAE]", model_arg);
                }
                "speed" => {
                    eff_preset = "express3".to_string();
                    eff_steps = 3;
                    eff_attn = "dense-fp8".to_string();
                    eff_previz_scale = 0.5;
                    eff_vae_int8 = true;
                    args.push("--express3".into());
                    args.push("--dense-fp8".into());
                    if has_ref_videos {
                        args.push("--previz-scale".into());
                        args.push("0.5".into());
                    }
                    args.push("--video-vae-int8".into());
                    summary = format!("自動・速度優先 [{} / Express3 / 密FP8++ / INT8-VAE]", model_arg);
                }
                "quality" => {
                    eff_preset = "turbo4".to_string();
                    eff_steps = 4;
                    eff_sampler = "res_multistep".to_string();
                    eff_attn = "dense-fp8-hq".to_string();
                    eff_previz_scale = 0.75;
                    eff_vae_int8 = false;
                    args.push("--preset".into());
                    args.push("turbo4".into());
                    args.push("--dense-fp8-hq".into());
                    if has_ref_videos {
                        args.push("--previz-scale".into());
                        args.push("0.75".into());
                        args.push("--no-video-vae-int8".into());
                        summary = format!(
                            "自動・品質優先 [{} / Turbo4(4段) / FP8++HQ / scale 0.75 / FP16-VAE]",
                            model_arg
                        );
                    } else {
                        args.push("--no-video-vae-int8".into());
                        summary = format!("自動・品質優先 [{} / Turbo4(4段) / FP8++HQ / FP16-VAE]", model_arg);
                    }
                }
                "max_quality" => {
                    eff_preset = "turbo8".to_string();
                    eff_steps = 8;
                    eff_sampler = "res_multistep".to_string();
                    eff_attn = "dense-fp8-hq".to_string();
                    eff_previz_scale = 0.75;
                    eff_vae_int8 = false;
                    args.push("--preset".into());
                    args.push("turbo8".into());
                    args.push("--dense-fp8-hq".into());
                    if has_ref_videos {
                        args.push("--previz-scale".into());
                        args.push("0.75".into());
                        args.push("--no-video-vae-int8".into());
                        summary = format!(
                            "自動・最高画質 [{} / Turbo8(8段) / FP8++HQ / scale 0.75 / FP16-VAE]",
                            model_arg
                        );
                    } else {
                        args.push("--no-video-vae-int8".into());
                        summary = format!("自動・最高画質 [{} / Turbo8(8段) / FP8++HQ / FP16-VAE]", model_arg);
                    }
                }
                _ => {
                    eff_preset = "turbo4".to_string();
                    eff_steps = 4;
                    eff_attn = "dense-fp8-hq".to_string();
                    eff_previz_scale = 0.5;
                    eff_vae_int8 = true;
                    args.push("--preset".into());
                    args.push("turbo4".into());
                    args.push("--dense-fp8-hq".into());
                    if has_ref_videos {
                        args.push("--previz-scale".into());
                        args.push("0.5".into());
                        args.push("--video-vae-int8".into());
                        summary = format!(
                            "自動・バランス [{} / Turbo4(4段) / FP8++HQ / scale 0.5 / INT8-VAE]",
                            model_arg
                        );
                    } else {
                        args.push("--video-vae-int8".into());
                        summary = format!("自動・バランス [{} / Turbo4(4段) / FP8++HQ / INT8-VAE]", model_arg);
                    }
                }
            }
        }
    }

    // Optional Context Windows (long continuous shots > cw_length, default OFF)
    let cw_mode = mp.get_str("context_windows").unwrap_or("off").trim().to_ascii_lowercase();
    let cw_length = align_h3_frames(
        (mp.get_u64("cw_length").unwrap_or(209) as usize).clamp(22, MAX_STANDARD_FRAMES),
    );
    let max_ov = cw_length.saturating_sub(17).max(5);
    let cw_overlap_raw = (mp.get_u64("cw_overlap").unwrap_or(39) as usize).clamp(5, max_ov);
    let cw_overlap = {
        let mut f = cw_overlap_raw;
        while f > 5 && f % 17 != 5 {
            f -= 1;
        }
        f.max(5)
    };
    let cw_carry_raw = (mp.get_u64("cw_carry").unwrap_or(22) as usize).clamp(5, cw_overlap);
    let cw_carry = {
        let mut f = cw_carry_raw;
        while f > 5 && f % 17 != 5 {
            f -= 1;
        }
        f.max(5)
    };
    let cw_seq_steps = mp
        .get("cw_seq_steps")
        .and_then(JsonValue::as_u64)
        .map(|n| n as usize);
    let cw_prompts: Vec<String> = mp
        .get("cw_prompts")
        .and_then(JsonValue::as_array)
        .map(|a| {
            a.iter()
                .filter_map(JsonValue::as_str)
                .map(|s| s.trim().to_string())
                .filter(|s| !s.is_empty())
                .collect()
        })
        .unwrap_or_default();

    let cw_active = (cw_mode == "on" || (cw_mode == "auto" && take.aligned_frames > cw_length))
        && take.aligned_frames > cw_length;
    if cw_active {
        let stride = cw_length.saturating_sub(cw_overlap).max(17);
        let mut n_wins = 1usize;
        let mut s = 0usize;
        while s + cw_length < take.aligned_frames {
            s += stride;
            n_wins += 1;
        }
        args.push("--context-windows".into());
        args.push("--cw-length".into());
        args.push(cw_length.to_string());
        args.push("--cw-overlap".into());
        args.push(cw_overlap.to_string());
        args.push("--cw-carry".into());
        args.push(cw_carry.to_string());
        if let Some(ss) = cw_seq_steps {
            args.push("--cw-seq-steps".into());
            args.push(ss.to_string());
        }
        for wp in &cw_prompts {
            args.push("--cw-prompt".into());
            args.push(wp.clone());
        }
        // Optional per-window config (prompt + ref_images + ref_videos -> written to --cw-config JSON)
        let mut cw_win_resolved_count = 0usize;
        if let Some(win_arr) = cw_windows_raw {
            let mut resolved_items: Vec<JsonValue> = Vec::new();
            for item in win_arr {
                let mut obj = JsonValue::obj();
                let mut has_any = false;
                if let Some(p) = item.get_str("prompt").map(str::trim).filter(|s| !s.is_empty()) {
                    obj.insert("prompt".into(), JsonValue::Str(p.to_string()));
                    has_any = true;
                }
                if let Some(imgs) = item.get("ref_images").and_then(JsonValue::as_array) {
                    let mut paths = Vec::new();
                    for v in imgs {
                        if let Some(aid) = v.as_str().map(str::trim).filter(|s| !s.is_empty()) {
                            let (p, _) = store.asset_file_path(proj, aid)?;
                            paths.push(JsonValue::Str(p.to_string_lossy().to_string()));
                        }
                    }
                    if !paths.is_empty() {
                        obj.insert("ref_images".into(), JsonValue::Array(paths));
                        has_any = true;
                    }
                }
                if let Some(vids) = item.get("ref_videos").and_then(JsonValue::as_array) {
                    let mut paths = Vec::new();
                    for v in vids {
                        if let Some(aid) = v.as_str().map(str::trim).filter(|s| !s.is_empty()) {
                            let (p, _) = store.asset_file_path(proj, aid)?;
                            paths.push(JsonValue::Str(p.to_string_lossy().to_string()));
                        }
                    }
                    if !paths.is_empty() {
                        obj.insert("ref_videos".into(), JsonValue::Array(paths));
                        has_any = true;
                    }
                }
                if has_any {
                    cw_win_resolved_count += 1;
                }
                resolved_items.push(JsonValue::from_obj(obj));
            }
            if cw_win_resolved_count > 0 {
                let cfg_path = PathBuf::from(format!("{}_cw_config.json", out_prefix.to_string_lossy()));
                if out_prefix.parent().is_some_and(|p| !p.as_os_str().is_empty() && p.exists()) {
                    let json_txt = JsonValue::Array(resolved_items).to_pretty_string();
                    fs::write(&cfg_path, json_txt).map_err(|e| format!("write cw_config: {}", e))?;
                }
                args.push("--cw-config".into());
                args.push(cfg_path.to_string_lossy().to_string());
            }
        }
        let cw_tag = if cw_win_resolved_count > 0 {
            format!("CW {}窓({}f/ov{}f/carry{}f/窓別{})", n_wins, cw_length, cw_overlap, cw_carry, cw_win_resolved_count)
        } else {
            format!("CW {}窓({}f/ov{}f/carry{}f)", n_wins, cw_length, cw_overlap, cw_carry)
        };
        if summary.ends_with(']') {
            summary.pop();
            summary.push_str(&format!(" / {}]", cw_tag));
        } else {
            summary.push_str(&format!(" [{}]", cw_tag));
        }
        if !is_manual && !use_cfg && eff_steps < 8 {
            let cw_hint = "コンテキストウィンドウ使用時は、継ぎ目の滑らかさ向上のため「最高画質 (Turbo8 / 8段)」またはマニュアル 16段設定を推奨します。";
            warning = Some(match warning {
                Some(prev) => format!("{} / {}", prev, cw_hint),
                None => cw_hint.to_string(),
            });
        }
    }

    // Optional 22f Video+Audio continuation anchor (--guide-video)
    let guide_video_take_id = mp
        .get_str("guide_video_take_id")
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(String::from);
    let guide_video_frames = align_h3_frames(
        (mp.get_u64("guide_video_frames").unwrap_or(22) as usize).clamp(5, 107),
    );
    if let Some(ref gv_tid) = guide_video_take_id {
        if let Some(src_take) = proj.takes.iter().find(|t| &t.id == gv_tid && t.status == "done") {
            let vfile = src_take.video_master.as_ref().or(src_take.video_preview.as_ref());
            if let Some(fname) = vfile {
                if let Ok(odir) = store.outputs_dir(&proj.id) {
                    let vp = odir.join(fname);
                    if vp.is_file() {
                        args.push("--guide-video".into());
                        args.push(vp.to_string_lossy().to_string());
                        args.push("--guide-video-frames".into());
                        args.push(guide_video_frames.to_string());
                        let gv_tag = format!("末尾{}f動+音接続", guide_video_frames);
                        if summary.ends_with(']') {
                            summary.pop();
                            summary.push_str(&format!(" / {}]", gv_tag));
                        } else {
                            summary.push_str(&format!(" [{}]", gv_tag));
                        }
                    }
                }
            }
        }
    }

    let mut eff_mp = JsonValue::obj();
    eff_mp.insert("context_windows".into(), JsonValue::Str(cw_mode));
    eff_mp.insert("cw_length".into(), JsonValue::Number(cw_length as f64));
    eff_mp.insert("cw_overlap".into(), JsonValue::Number(cw_overlap as f64));
    eff_mp.insert("cw_carry".into(), JsonValue::Number(cw_carry as f64));
    if let Some(ss) = cw_seq_steps {
        eff_mp.insert("cw_seq_steps".into(), JsonValue::Number(ss as f64));
    }
    if !cw_prompts.is_empty() {
        eff_mp.insert(
            "cw_prompts".into(),
            JsonValue::Array(cw_prompts.into_iter().map(JsonValue::Str).collect()),
        );
    }
    if let Some(arr) = mp.get("cw_windows") {
        eff_mp.insert("cw_windows".into(), arr.clone());
    }
    if let Some(gv_tid) = guide_video_take_id {
        eff_mp.insert("guide_video_take_id".into(), JsonValue::Str(gv_tid));
        eff_mp.insert("guide_video_frames".into(), JsonValue::Number(guide_video_frames as f64));
    }
    eff_mp.insert(
        "model".into(),
        JsonValue::Str(if requested_model != "auto" && !requested_model.is_empty() {
            requested_model.to_string()
        } else {
            model_arg.clone()
        }),
    );
    eff_mp.insert("lora".into(), JsonValue::Str(primary_lora_label));
    eff_mp.insert("lora_strength".into(), JsonValue::Number(manual_lora_strength));
    eff_mp.insert("lora_mode".into(), JsonValue::Str(manual_lora_mode.to_string()));
    eff_mp.insert("extra_lora".into(), JsonValue::Str(extra_lora_single.to_string()));
    eff_mp.insert("extra_lora_strength".into(), JsonValue::Number(extra_lora_strength));
    eff_mp.insert("extra_lora_mode".into(), JsonValue::Str(extra_lora_mode.to_string()));
    if let Some(arr) = mp.get("extra_loras") {
        eff_mp.insert("extra_loras".into(), arr.clone());
    }
    eff_mp.insert("preset".into(), JsonValue::Str(eff_preset));
    eff_mp.insert("steps".into(), JsonValue::Number(eff_steps as f64));
    eff_mp.insert("sampler".into(), JsonValue::Str(eff_sampler));
    eff_mp.insert("scheduler".into(), JsonValue::Str(eff_scheduler));
    eff_mp.insert("attn".into(), JsonValue::Str(eff_attn));
    eff_mp.insert("previz_scale".into(), JsonValue::Number(eff_previz_scale));
    eff_mp.insert("offload_layers".into(), JsonValue::Number(eff_offload_layers as f64));
    eff_mp.insert("sigmas".into(), JsonValue::Str(eff_sigmas));
    eff_mp.insert("video_vae_int8".into(), JsonValue::Bool(eff_vae_int8));
    eff_mp.insert("fl2va_mode".into(), JsonValue::Bool(fl2va_mode));

    // Optional RDNA4 fast mode (only active on AMD RDNA4 GPUs when explicitly checked/enabled)
    if rdna4_fast_mode
        && is_rdna4_gpu_name(&take.gpu_name)
        && !args.iter().any(|a| a == "--pv-skip" || a == "--rdna4-pv-skip")
    {
        args.push("--rdna4-pv-skip".into());
        if summary.ends_with(']') {
            summary.pop();
            summary.push_str(" / RDNA4高速化]");
        } else {
            summary.push_str(" [RDNA4高速化]");
        }
    }

    let _ = fs::create_dir_all(&cfg.cond_cache_dir);
    args.push("--cond-cache-dir".into());
    args.push(cfg.cond_cache_dir.to_string_lossy().to_string());
    args.push("--cancel-file".into());
    args.push(cancel_file.to_string_lossy().to_string());
    args.push("--out".into());
    args.push(out_prefix.to_string_lossy().to_string());

    Ok(ResolvedPlan {
        model: model_arg,
        lora: lora_label,
        fl2va_mode,
        args,
        summary,
        warning,
        manual_params: JsonValue::from_obj(eff_mp),
    })
}

#[derive(Debug, Clone)]
pub struct JobMeta {
    pub project_name: String,
    pub cut_id: String,
    pub cut_number: i32,
    pub cut_name: String,
    pub prompt_preview: String,
    pub summary: String,
    pub specs: String,
    pub gpu_pci_bus: String,
    pub model_label: String,
    pub initial_active_take_id: Option<String>,
}

#[derive(Debug, Clone)]
pub struct JobState {
    pub job_id: String,
    pub project_id: String,
    pub project_name: String,
    pub take_id: String,
    pub cut_id: String,
    pub cut_number: i32,
    pub cut_name: String,
    pub prompt_preview: String,
    pub summary: String,
    pub specs: String,
    pub gpu_pci_bus: String,
    pub model_label: String,
    pub initial_active_take_id: Option<String>,
    pub created_at: u64,
    pub started_at: Option<u64>,
    pub started_instant: Option<Instant>,
    pub status: String, // queued | running | done | failed | cancelled
    pub phase: String,
    pub progress_pct: u32,
    pub elapsed_sec: f64,
    pub logs: Vec<String>,
    pub cancel_file: PathBuf,
    pub error: Option<String>,
}

impl JobState {
    pub fn effective_elapsed_sec(&self) -> f64 {
        if self.status == "running" {
            if let Some(t0) = self.started_instant {
                return t0.elapsed().as_secs_f64();
            }
        }
        self.elapsed_sec
    }

    pub fn to_json(&self) -> JsonValue {
        self.to_json_with_opts(true, None)
    }

    pub fn to_json_with_opts(&self, include_logs: bool, queue_position: Option<usize>) -> JsonValue {
        let eff_elapsed = self.effective_elapsed_sec();
        let mut m = JsonValue::obj();
        m.insert("job_id".into(), JsonValue::Str(self.job_id.clone()));
        m.insert("project_id".into(), JsonValue::Str(self.project_id.clone()));
        if !self.project_name.is_empty() {
            m.insert("project_name".into(), JsonValue::Str(self.project_name.clone()));
        }
        m.insert("take_id".into(), JsonValue::Str(self.take_id.clone()));
        m.insert("cut_id".into(), JsonValue::Str(self.cut_id.clone()));
        m.insert("cut_number".into(), JsonValue::Number(self.cut_number as f64));
        m.insert("cut_name".into(), JsonValue::Str(self.cut_name.clone()));
        m.insert("prompt_preview".into(), JsonValue::Str(self.prompt_preview.clone()));
        m.insert("summary".into(), JsonValue::Str(self.summary.clone()));
        m.insert("specs".into(), JsonValue::Str(self.specs.clone()));
        m.insert("gpu_pci_bus".into(), JsonValue::Str(self.gpu_pci_bus.clone()));
        m.insert("model_label".into(), JsonValue::Str(self.model_label.clone()));
        m.insert("created_at".into(), JsonValue::Number(self.created_at as f64));
        if let Some(sa) = self.started_at {
            m.insert("started_at".into(), JsonValue::Number(sa as f64));
        }
        m.insert("status".into(), JsonValue::Str(self.status.clone()));
        m.insert("phase".into(), JsonValue::Str(self.phase.clone()));
        m.insert("progress_pct".into(), JsonValue::Number(self.progress_pct as f64));
        m.insert("elapsed_sec".into(), JsonValue::Number((eff_elapsed * 10.0).round() / 10.0));
        if let Some(pos) = queue_position {
            m.insert("queue_position".into(), JsonValue::Number(pos as f64));
        } else {
            m.insert("queue_position".into(), JsonValue::Null);
        }
        if include_logs {
            m.insert(
                "logs".into(),
                JsonValue::Array(self.logs.iter().cloned().map(JsonValue::Str).collect()),
            );
        }
        m.insert(
            "error".into(),
            self.error.clone().map(JsonValue::Str).unwrap_or(JsonValue::Null),
        );
        JsonValue::from_obj(m)
    }
}

enum WorkerLine {
    Stdout(String),
    Stderr(String),
    Eof,
}

#[derive(Clone, Default)]
pub struct WorkerStatus {
    pub alive: bool,
    pub gpu_pci_bus: Option<String>,
    pub loaded_model: Option<String>,
}

impl WorkerStatus {
    pub fn to_json(&self) -> JsonValue {
        let mut m = JsonValue::obj();
        m.insert("alive".into(), JsonValue::Bool(self.alive));
        m.insert(
            "gpu_pci_bus".into(),
            self.gpu_pci_bus.clone().map(JsonValue::Str).unwrap_or(JsonValue::Null),
        );
        m.insert(
            "loaded_model".into(),
            self.loaded_model.clone().map(JsonValue::Str).unwrap_or(JsonValue::Null),
        );
        JsonValue::from_obj(m)
    }
}

struct PersistentWorker {
    gpu_pci_bus: String,
    child: Child,
    stdin: Option<ChildStdin>,
    line_rx: Receiver<WorkerLine>,
}

impl PersistentWorker {
    fn spawn(cfg: &AppConfig, gpu_pci_bus: &str) -> Result<Self, String> {
        let mut cmd = Command::new(&cfg.h3rust_exe);
        cmd.arg("worker");
        if !gpu_pci_bus.trim().is_empty() {
            cmd.args(["--pci-bus", gpu_pci_bus.trim()]);
        }
        cmd.stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped());
        if let Some(ref mdir) = cfg.models_dir {
            cmd.env("H3_MODELS_DIR", mdir);
        }
        if let Some(parent) = cfg.h3rust_exe.parent() {
            cmd.current_dir(parent);
        }
        let mut child = cmd
            .spawn()
            .map_err(|e| format!("h3rust.exe worker 起動失敗: {}", e))?;
        let stdin = child
            .stdin
            .take()
            .ok_or_else(|| "worker stdin unavailable".to_string())?;
        let stdout = child
            .stdout
            .take()
            .ok_or_else(|| "worker stdout unavailable".to_string())?;
        let stderr = child.stderr.take();

        let (tx, rx) = mpsc::channel::<WorkerLine>();
        let tx_out = tx.clone();
        thread::spawn(move || {
            let reader = BufReader::new(stdout);
            for line in reader.lines().map_while(Result::ok) {
                if tx_out.send(WorkerLine::Stdout(line)).is_err() {
                    break;
                }
            }
            let _ = tx_out.send(WorkerLine::Eof);
        });
        if let Some(se) = stderr {
            thread::spawn(move || {
                let reader = BufReader::new(se);
                for line in reader.lines().map_while(Result::ok) {
                    if tx.send(WorkerLine::Stderr(line)).is_err() {
                        break;
                    }
                }
            });
        }

        // Wait for @@H3_WORKER_READY handshake
        let deadline = Instant::now() + Duration::from_secs(60);
        let mut err_lines: Vec<String> = Vec::new();
        loop {
            let rem = deadline.saturating_duration_since(Instant::now());
            if rem.is_zero() {
                let _ = child.kill();
                let _ = child.wait();
                return Err("h3rust.exe worker の起動がタイムアウトしました".to_string());
            }
            match rx.recv_timeout(rem) {
                Ok(WorkerLine::Stdout(line)) => {
                    if line.starts_with("@@H3_WORKER_READY") {
                        break;
                    }
                }
                Ok(WorkerLine::Stderr(line)) => {
                    err_lines.push(line);
                }
                Ok(WorkerLine::Eof) | Err(_) => {
                    let _ = child.wait();
                    let detail = if err_lines.is_empty() {
                        "worker プロセスが起動直後に終了しました".to_string()
                    } else {
                        err_lines.join(" | ")
                    };
                    return Err(format!("h3rust.exe worker 起動失敗: {}", detail));
                }
            }
        }

        Ok(Self {
            gpu_pci_bus: gpu_pci_bus.to_string(),
            child,
            stdin: Some(stdin),
            line_rx: rx,
        })
    }

    fn is_exited(&mut self) -> bool {
        matches!(self.child.try_wait(), Ok(Some(_)) | Err(_))
    }

    fn shutdown(mut self) {
        if let Some(mut stdin) = self.stdin.take() {
            let _ = writeln!(stdin, "QUIT");
            let _ = stdin.flush();
        }
        let deadline = Instant::now() + Duration::from_secs(6);
        while Instant::now() < deadline {
            match self.child.try_wait() {
                Ok(Some(_)) => return,
                Ok(None) => thread::sleep(Duration::from_millis(50)),
                Err(_) => break,
            }
        }
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

impl Drop for PersistentWorker {
    fn drop(&mut self) {
        if let Some(mut stdin) = self.stdin.take() {
            let _ = writeln!(stdin, "QUIT");
            let _ = stdin.flush();
        }
        let deadline = Instant::now() + Duration::from_secs(3);
        while Instant::now() < deadline {
            if matches!(self.child.try_wait(), Ok(Some(_)) | Err(_)) {
                return;
            }
            thread::sleep(Duration::from_millis(40));
        }
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

pub struct PendingEnhance {
    pub ecfg: crate::enhancer::EnhancerConfig,
    pub ectx: crate::enhancer::EnhanceContext,
    pub prompt_file: PathBuf,
    pub take_snapshot: TakeRecord,
}

struct QueuedTask {
    job_id: String,
    cfg: Arc<AppConfig>,
    store: Arc<Mutex<ProjectStore>>,
    project_id: String,
    take_id: String,
    args: Vec<String>,
    out_prefix: PathBuf,
    cancel_file: PathBuf,
    gpu_pci_bus: String,
    model_label: String,
    keep_model: bool,
    pending_enhance: Option<PendingEnhance>,
    remote: Option<crate::remote::RemoteDispatchSpec>,
    is_inbound_remote: bool,
}

pub(crate) fn remote_poll_backoff_ms(consecutive_errs: usize) -> u64 {
    if consecutive_errs == 0 {
        return 500;
    }
    let shift = (consecutive_errs - 1).min(4) as u32;
    (500u64 << shift).min(5_000)
}

fn normalize_local_pci_bus(bus: &str) -> String {
    let mut b = bus.trim().to_ascii_uppercase();
    if let Some(stripped) = b.strip_prefix("PCI ") {
        b = stripped.trim().to_string();
    }
    if b.is_empty() || b == "AUTO" {
        return "auto".to_string();
    }
    // Canonicalize full/partial PCI strings:
    //   "0000:02:00.0" or "00000000:02:00.0" -> "02"
    //   "02:00.0" or "02:00" -> "02"
    //   "2" -> "02"
    let segs: Vec<&str> = b.split(':').collect();
    let core = if segs.len() >= 3 {
        segs[1].trim()
    } else if segs.len() == 2 {
        segs[0].trim()
    } else {
        b.as_str()
    };
    if core.is_empty() {
        return "auto".to_string();
    }
    if core.len() == 1 && core.chars().all(|c| c.is_ascii_hexdigit()) {
        format!("0{}", core)
    } else {
        core.to_string()
    }
}

pub fn normalize_gpu_key(bus: &str) -> String {
    if let Some((node, rbus)) = crate::remote::parse_remote_gpu_key(bus) {
        return format!("{}@{}", node, normalize_local_pci_bus(&rbus));
    }
    normalize_local_pci_bus(bus)
}

struct GpuLane {
    gpu_key: String,
    queue: Mutex<VecDeque<QueuedTask>>,
    queue_cv: Condvar,
    worker: Mutex<Option<PersistentWorker>>,
    worker_meta: Mutex<WorkerStatus>,
}

pub struct JobManager {
    pub jobs: Mutex<HashMap<String, JobState>>,
    lanes: Mutex<BTreeMap<String, Arc<GpuLane>>>,
}

impl JobManager {
    pub fn new() -> Arc<Self> {
        Arc::new(Self {
            jobs: Mutex::new(HashMap::new()),
            lanes: Mutex::new(BTreeMap::new()),
        })
    }

    fn get_or_create_lane(self: &Arc<Self>, gpu_key: &str) -> Arc<GpuLane> {
        let mut lanes = self.lanes.lock().unwrap();
        if let Some(existing) = lanes.get(gpu_key) {
            return Arc::clone(existing);
        }
        let lane = Arc::new(GpuLane {
            gpu_key: gpu_key.to_string(),
            queue: Mutex::new(VecDeque::new()),
            queue_cv: Condvar::new(),
            worker: Mutex::new(None),
            worker_meta: Mutex::new(WorkerStatus::default()),
        });
        lanes.insert(gpu_key.to_string(), Arc::clone(&lane));
        drop(lanes);
        let bg = Arc::clone(self);
        let lane_bg = Arc::clone(&lane);
        thread::spawn(move || bg.lane_dispatcher_loop(lane_bg));
        lane
    }

    fn all_lanes(&self) -> Vec<Arc<GpuLane>> {
        self.lanes.lock().unwrap().values().cloned().collect()
    }

    fn find_lane(&self, gpu_key: &str) -> Option<Arc<GpuLane>> {
        self.lanes.lock().unwrap().get(gpu_key).cloned()
    }

    fn lane_dispatcher_loop(self: Arc<Self>, lane: Arc<GpuLane>) {
        loop {
            let task = {
                let mut q = lane.queue.lock().unwrap();
                while q.is_empty() {
                    q = lane.queue_cv.wait(q).unwrap();
                }
                q.pop_front().unwrap()
            };

            // Skip if cancelled while waiting in the queue
            let started_t0 = Instant::now();
            {
                let mut guard = self.jobs.lock().unwrap();
                let Some(job) = guard.get_mut(&task.job_id) else {
                    continue;
                };
                if job.status == "cancelled" {
                    continue;
                }
                job.status = "running".to_string();
                job.started_at = Some(now_unix_secs());
                job.started_instant = Some(started_t0);
                job.elapsed_sec = 0.0;
                job.progress_pct = 2;
                job.phase = if task.keep_model {
                    "常駐ワーカーへジョブ送信中...".to_string()
                } else {
                    "h3rust.exe 起動中...".to_string()
                };
            }

            // Mark corresponding take as running in persisted ProjectData (skip for inbound remote jobs)
            if !task.is_inbound_remote {
                if let Ok(st) = task.store.lock() {
                    if let Ok(mut proj) = st.load_project(&task.project_id) {
                        if let Some(t) = proj.takes.iter_mut().find(|x| x.id == task.take_id) {
                            if t.status == "queued" {
                                t.status = "running".to_string();
                                let _ = st.save_project(&proj);
                            }
                        }
                    }
                }
            }

            self.execute_task(&lane, &task, started_t0);
        }
    }

    fn execute_task(self: &Arc<Self>, lane: &GpuLane, task: &QueuedTask, t0: Instant) {
        let mut args = task.args.clone();

        let mut enhanced_remote_neg: Option<String> = None;

        // Run LLM prompt enhancement asynchronously inside the background queue dispatcher
        // so POST /generate returns immediately and never blocks switching/queueing other cuts!
        if let Some(ref pe) = task.pending_enhance {
            {
                let mut guard = self.jobs.lock().unwrap();
                if let Some(job) = guard.get_mut(&task.job_id) {
                    job.phase = "✨ プロンプト強化中...".to_string();
                    job.progress_pct = 3;
                }
            }
            self.push_log(
                &task.job_id,
                "[Enhancer] プロンプト強化を実行中...".to_string(),
                t0.elapsed().as_secs_f64(),
            );
            match crate::enhancer::enhance_prompt(&pe.ecfg, &pe.ectx) {
                Ok(er) => {
                    if task.cancel_file.is_file() {
                        let _ = fs::remove_file(&task.cancel_file);
                        self.finish_job(
                            &task.store,
                            &task.job_id,
                            &task.project_id,
                            &task.take_id,
                            "cancelled",
                            Some("ユーザーによりキャンセルされました".to_string()),
                            t0.elapsed().as_secs_f64(),
                            &task.cfg,
                            &task.out_prefix,
                        );
                        return;
                    }
                    let mut updated_take = pe.take_snapshot.clone();
                    updated_take.enhanced_prompt = Some(er.enhanced_prompt.clone());
                    if let Some(ref en_neg) = er.enhanced_negative {
                        updated_take.enhanced_negative_prompt = Some(en_neg.clone());
                    }

                    let eff_prompt = updated_take.enhanced_prompt.as_deref().unwrap_or(&updated_take.prompt);
                    let combined_prompt = match (
                        updated_take.system_prompt.trim().is_empty(),
                        eff_prompt.trim().is_empty(),
                    ) {
                        (true, _) => eff_prompt.to_string(),
                        (false, true) => updated_take.system_prompt.clone(),
                        (false, false) => format!("{}\n\n{}", updated_take.system_prompt.trim(), eff_prompt.trim()),
                    };
                    if let Err(e) = fs::write(&pe.prompt_file, combined_prompt.as_bytes()) {
                        self.finish_job(
                            &task.store,
                            &task.job_id,
                            &task.project_id,
                            &task.take_id,
                            "failed",
                            Some(format!("write enhanced prompt file: {}", e)),
                            t0.elapsed().as_secs_f64(),
                            &task.cfg,
                            &task.out_prefix,
                        );
                        return;
                    }

                    let updated_take_neg = updated_take.enhanced_negative_prompt.clone();
                    if task.remote.is_some() {
                        enhanced_remote_neg = updated_take_neg;
                        let st = task.store.lock().unwrap();
                        if let Ok(mut proj) = st.load_project(&task.project_id) {
                            if let Some(t) = proj.takes.iter_mut().find(|x| x.id == task.take_id) {
                                t.enhanced_prompt = updated_take.enhanced_prompt.clone();
                                t.enhanced_negative_prompt = updated_take.enhanced_negative_prompt.clone();
                            }
                            if let Some(cut) = proj.cuts.iter_mut().find(|c| c.id == updated_take.cut_id) {
                                if let Some(JsonValue::Object(ref mut sm)) = cut.settings {
                                    // A11: Only write back enhanced prompt if the cut's prompt & assets still match this take
                                    let same_prompt = sm
                                        .get("prompt")
                                        .and_then(JsonValue::as_str)
                                        .unwrap_or("")
                                        .trim()
                                        == updated_take.prompt.trim();
                                    if same_prompt {
                                        if let Some(ref ep) = updated_take.enhanced_prompt {
                                            sm.insert("enhanced_prompt".into(), JsonValue::Str(ep.clone()));
                                        }
                                        if let Some(ref en) = updated_take.enhanced_negative_prompt {
                                            sm.insert(
                                                "enhanced_negative_prompt".into(),
                                                JsonValue::Str(en.clone()),
                                            );
                                        }
                                    }
                                }
                            }
                            let _ = st.save_project(&proj);
                        }
                        self.push_log(
                            &task.job_id,
                            format!("[Enhancer] プロンプト強化完了 ({})", er.model_used),
                            t0.elapsed().as_secs_f64(),
                        );
                    } else {
                        let inv = ModelInventory::scan(&task.cfg);
                        let plan_res = {
                            let st = task.store.lock().unwrap();
                            match st.load_project(&task.project_id) {
                                Ok(mut proj) => {
                                    let res = resolve_generation_plan(
                                        &task.cfg,
                                        &inv,
                                        &proj,
                                        &st,
                                        &updated_take,
                                        &pe.prompt_file,
                                        &task.out_prefix,
                                        &task.cancel_file,
                                        args.iter().any(|a| a == "--rdna4-pv-skip"),
                                    );
                                    if let Ok(ref plan) = res {
                                        if let Some(t) = proj.takes.iter_mut().find(|x| x.id == task.take_id) {
                                            t.enhanced_prompt = updated_take.enhanced_prompt.clone();
                                            t.enhanced_negative_prompt = updated_take.enhanced_negative_prompt.clone();
                                            t.resolved_args = plan.args.clone();
                                        }
                                        if let Some(cut) = proj.cuts.iter_mut().find(|c| c.id == updated_take.cut_id) {
                                            if let Some(JsonValue::Object(ref mut sm)) = cut.settings {
                                                // A11: Preserve enhanced_source_key and only write back when cut prompt still matches
                                                let same_prompt = sm
                                                    .get("prompt")
                                                    .and_then(JsonValue::as_str)
                                                    .unwrap_or("")
                                                    .trim()
                                                    == updated_take.prompt.trim();
                                                if same_prompt {
                                                    if let Some(ref ep) = updated_take.enhanced_prompt {
                                                        sm.insert("enhanced_prompt".into(), JsonValue::Str(ep.clone()));
                                                    }
                                                    if let Some(ref en) = updated_take.enhanced_negative_prompt {
                                                        sm.insert(
                                                            "enhanced_negative_prompt".into(),
                                                            JsonValue::Str(en.clone()),
                                                        );
                                                    }
                                                }
                                            }
                                        }
                                        let _ = st.save_project(&proj);
                                    }
                                    res
                                }
                                Err(e) => Err(e),
                            }
                        };
                        match plan_res {
                            Ok(plan) => {
                                args = plan.args;
                                self.push_log(
                                    &task.job_id,
                                    format!(
                                        "[Enhancer] プロンプト強化完了 ({}) -> {} {}",
                                        er.model_used,
                                        task.cfg.h3rust_exe.display(),
                                        args.join(" ")
                                    ),
                                    t0.elapsed().as_secs_f64(),
                                );
                            }
                            Err(e) => {
                                self.finish_job(
                                    &task.store,
                                    &task.job_id,
                                    &task.project_id,
                                    &task.take_id,
                                    "failed",
                                    Some(format!("プラン再解決失敗: {}", e)),
                                    t0.elapsed().as_secs_f64(),
                                    &task.cfg,
                                    &task.out_prefix,
                                );
                                return;
                            }
                        }
                    }
                }
                Err(e) => {
                    let _ = fs::remove_file(&task.cancel_file);
                    self.finish_job(
                        &task.store,
                        &task.job_id,
                        &task.project_id,
                        &task.take_id,
                        "failed",
                        Some(format!("プロンプト強化失敗: {}", e)),
                        t0.elapsed().as_secs_f64(),
                        &task.cfg,
                        &task.out_prefix,
                    );
                    return;
                }
            }
        }

        if let Some(ref rspec) = task.remote {
            self.execute_remote_task(lane, task, rspec, enhanced_remote_neg.as_deref(), t0);
            return;
        }

        if task.keep_model {
            self.run_on_persistent_worker(
                lane,
                &task.cfg,
                &task.store,
                &task.job_id,
                &task.project_id,
                &task.take_id,
                &args,
                &task.out_prefix,
                &task.cancel_file,
                &task.gpu_pci_bus,
                &task.model_label,
                t0,
            );
            return;
        }

        // Non-resident mode: ensure any previously held worker on THIS GPU is unloaded first to free VRAM
        if let Some(old) = lane.worker.lock().unwrap().take() {
            *lane.worker_meta.lock().unwrap() = WorkerStatus::default();
            self.push_log(
                &task.job_id,
                format!(
                    "[Resident] モデル維持OFFのため常駐ワーカー (PCI {}) をアンロード中...",
                    old.gpu_pci_bus
                ),
                t0.elapsed().as_secs_f64(),
            );
            old.shutdown();
        }

        let mut cmd = Command::new(&task.cfg.h3rust_exe);
        cmd.args(&args)
            .stdout(Stdio::piped())
            .stderr(Stdio::piped());
        if let Some(ref mdir) = task.cfg.models_dir {
            cmd.env("H3_MODELS_DIR", mdir);
        }
        if let Some(parent) = task.cfg.h3rust_exe.parent() {
            cmd.current_dir(parent);
        }

        let mut child = match cmd.spawn() {
            Ok(c) => c,
            Err(e) => {
                let msg = format!("h3rust.exe 起動失敗: {}", e);
                self.finish_job(
                    &task.store,
                    &task.job_id,
                    &task.project_id,
                    &task.take_id,
                    "failed",
                    Some(msg),
                    t0.elapsed().as_secs_f64(),
                    &task.cfg,
                    &task.out_prefix,
                );
                return;
            }
        };

        let stderr_mgr = Arc::clone(self);
        let stderr_jid = task.job_id.clone();
        let stderr_handle = child.stderr.take().map(|se| {
            thread::spawn(move || {
                let reader = BufReader::new(se);
                for line in reader.lines().map_while(Result::ok) {
                    stderr_mgr.push_log(&stderr_jid, format!("[stderr] {}", line), t0.elapsed().as_secs_f64());
                }
            })
        });

        if let Some(so) = child.stdout.take() {
            let reader = BufReader::new(so);
            for line in reader.lines().map_while(Result::ok) {
                self.push_log(&task.job_id, line, t0.elapsed().as_secs_f64());
            }
        }
        if let Some(h) = stderr_handle {
            let _ = h.join();
        }

        let exit = child.wait();
        let elapsed = t0.elapsed().as_secs_f64();
        let was_cancelled = task.cancel_file.is_file();
        let _ = fs::remove_file(&task.cancel_file);

        match exit {
            Ok(st) if st.success() => {
                self.finish_job(&task.store, &task.job_id, &task.project_id, &task.take_id, "done", None, elapsed, &task.cfg, &task.out_prefix);
            }
            Ok(_) if was_cancelled => {
                self.finish_job(
                    &task.store,
                    &task.job_id,
                    &task.project_id,
                    &task.take_id,
                    "cancelled",
                    Some("ユーザーによりキャンセルされました".to_string()),
                    elapsed,
                    &task.cfg,
                    &task.out_prefix,
                );
            }
            Ok(st) => {
                self.finish_job(
                    &task.store,
                    &task.job_id,
                    &task.project_id,
                    &task.take_id,
                    "failed",
                    Some(format!("h3rust.exe が終了コード {:?} で終了しました", st.code())),
                    elapsed,
                    &task.cfg,
                    &task.out_prefix,
                );
            }
            Err(e) => {
                self.finish_job(
                    &task.store,
                    &task.job_id,
                    &task.project_id,
                    &task.take_id,
                    "failed",
                    Some(format!("プロセス待機エラー: {}", e)),
                    elapsed,
                    &task.cfg,
                    &task.out_prefix,
                );
            }
        }
    }

    fn execute_remote_task(
        &self,
        lane: &GpuLane,
        task: &QueuedTask,
        rspec: &crate::remote::RemoteDispatchSpec,
        enhanced_neg: Option<&str>,
        t0: Instant,
    ) {
        let base_url = rspec.node.url.trim_end_matches('/');
        let tok = &rspec.node.token;
        let fail_out = |msg: String| {
            let _ = fs::remove_file(&task.cancel_file);
            self.finish_job(
                &task.store,
                &task.job_id,
                &task.project_id,
                &task.take_id,
                "failed",
                Some(msg),
                t0.elapsed().as_secs_f64(),
                &task.cfg,
                &task.out_prefix,
            );
        };

        let set_phase = |phase: String, pct: u32| {
            let mut guard = self.jobs.lock().unwrap();
            if let Some(job) = guard.get_mut(&task.job_id) {
                job.phase = phase;
                job.progress_pct = job.progress_pct.max(pct);
                job.elapsed_sec = t0.elapsed().as_secs_f64();
            }
        };

        // 1. Check & upload only missing SHA-256 assets to remote cache
        if !rspec.assets_meta.is_empty() {
            set_phase(
                format!("仮想キュー ({}) へ素材を確認中...", rspec.node.name),
                4,
            );
            let mut arr = Vec::with_capacity(rspec.assets_meta.len());
            for a in &rspec.assets_meta {
                let mut am = JsonValue::obj();
                am.insert("id".into(), JsonValue::Str(a.id.clone()));
                am.insert("ext".into(), JsonValue::Str(a.ext.clone()));
                arr.push(JsonValue::from_obj(am));
            }
            let mut req_m = JsonValue::obj();
            req_m.insert("assets".into(), JsonValue::Array(arr));
            let check_url = format!("{}/api/remote/assets/check", base_url);
            let missing: std::collections::HashSet<String> = match crate::remote::http_request_json(
                "POST",
                &check_url,
                tok,
                Some(&JsonValue::from_obj(req_m)),
                Duration::from_secs(5),
                Duration::from_secs(15),
            ) {
                Ok((200, val)) => val
                    .get("missing")
                    .and_then(JsonValue::as_array)
                    .map(|a| a.iter().filter_map(JsonValue::as_str).map(ToString::to_string).collect())
                    .unwrap_or_default(),
                Ok((code, val)) => {
                    fail_out(format!(
                        "仮想キュー素材確認失敗 (HTTP {}): {}",
                        code,
                        val.get_str("error").unwrap_or("unknown")
                    ));
                    return;
                }
                Err(e) => {
                    fail_out(format!("仮想キュー ({}) 接続エラー: {}", rspec.node.name, e));
                    return;
                }
            };

            let to_upload: Vec<&crate::remote::RemoteAssetRef> = rspec
                .assets_meta
                .iter()
                .filter(|a| missing.contains(&a.id))
                .collect();
            for (idx, a) in to_upload.iter().enumerate() {
                if task.cancel_file.is_file() {
                    let _ = fs::remove_file(&task.cancel_file);
                    self.finish_job(
                        &task.store,
                        &task.job_id,
                        &task.project_id,
                        &task.take_id,
                        "cancelled",
                        Some("ユーザーによりキャンセルされました".to_string()),
                        t0.elapsed().as_secs_f64(),
                        &task.cfg,
                        &task.out_prefix,
                    );
                    return;
                }
                set_phase(
                    format!("仮想キュー ({}) へ素材転送中 ({}/{})...", rspec.node.name, idx + 1, to_upload.len()),
                    5,
                );
                let up_url = format!(
                    "{}/api/remote/assets/{}?ext={}",
                    base_url,
                    a.id,
                    crate::http::percent_encode_rfc5987(&a.ext)
                );
                match crate::remote::http_upload_file(
                    &up_url,
                    tok,
                    &a.local_path,
                    Duration::from_secs(5),
                    Duration::from_secs(300),
                ) {
                    Ok((200 | 201, _)) => {
                        self.push_log(
                            &task.job_id,
                            format!("[Remote:{}] Uploaded asset {}.{}", rspec.node.id, &a.id[..a.id.len().min(12)], a.ext),
                            t0.elapsed().as_secs_f64(),
                        );
                    }
                    Ok((code, val)) => {
                        fail_out(format!(
                            "素材転送失敗 (HTTP {}): {}",
                            code,
                            val.get_str("error").unwrap_or("unknown")
                        ));
                        return;
                    }
                    Err(e) => {
                        fail_out(format!("素材転送エラー: {}", e));
                        return;
                    }
                }
            }
        }

        // 2. Submit logical generation job to Remote Studio
        let combined_prompt = fs::read_to_string(&rspec.prompt_file)
            .unwrap_or_else(|_| rspec.take_snapshot.prompt.clone());
        let neg_prompt = enhanced_neg
            .or(rspec.take_snapshot.enhanced_negative_prompt.as_deref())
            .unwrap_or(&rspec.take_snapshot.negative_prompt);
        let spec_json = rspec.build_spec_json(&combined_prompt, neg_prompt, task.keep_model);

        set_phase(format!("仮想キュー ({}) へジョブ送信中...", rspec.node.name), 6);
        let submit_url = format!("{}/api/remote/jobs", base_url);
        let remote_job_id = match crate::remote::http_request_json(
            "POST",
            &submit_url,
            tok,
            Some(&spec_json),
            Duration::from_secs(5),
            Duration::from_secs(30),
        ) {
            Ok((200 | 202, val)) => {
                if let Some(sum) = val.get_str("summary") {
                    let mut guard = self.jobs.lock().unwrap();
                    if let Some(job) = guard.get_mut(&task.job_id) {
                        job.summary = format!("[{}] {}", rspec.node.name, sum);
                    }
                }
                match val.get_str("job_id") {
                    Some(id) if !id.is_empty() => id.to_string(),
                    _ => {
                        fail_out("仮想キューから job_id が返りませんでした".to_string());
                        return;
                    }
                }
            }
            Ok((code, val)) => {
                fail_out(format!(
                    "仮想キュー投入失敗 (HTTP {}): {}",
                    code,
                    val.get_str("error").unwrap_or("unknown")
                ));
                return;
            }
            Err(e) => {
                fail_out(format!("仮想キュー投入エラー: {}", e));
                return;
            }
        };

        self.push_log(
            &task.job_id,
            format!(
                "[Remote:{}] Dispatched remote job {} (PCI {})",
                rspec.node.id, remote_job_id, rspec.remote_pci_bus
            ),
            t0.elapsed().as_secs_f64(),
        );

        // 3. Poll progress & logs until remote job reaches terminal state
        const POLL_MAX_CONSECUTIVE_ERRS: usize = 18;
        const CANCEL_MAX_ATTEMPTS: usize = 5;
        let mut log_offset: usize = 0;
        let mut cancel_forwarded = false;
        let mut cancel_attempts: usize = 0;
        let mut consecutive_errs: usize = 0;
        let mut final_status: String;
        let mut final_err: Option<String>;
        let mut remote_outputs: Vec<String> = Vec::new();

        loop {
            if !cancel_forwarded && cancel_attempts < CANCEL_MAX_ATTEMPTS && task.cancel_file.is_file() {
                cancel_attempts += 1;
                let cancel_url = format!("{}/api/remote/jobs/{}/cancel", base_url, remote_job_id);
                match crate::remote::http_request_json(
                    "POST",
                    &cancel_url,
                    tok,
                    None,
                    Duration::from_secs(3),
                    Duration::from_secs(10),
                ) {
                    Ok((200 | 202 | 204 | 404, _)) => {
                        cancel_forwarded = true;
                        self.push_log(
                            &task.job_id,
                            format!("[Remote:{}] キャンセル要求を送信しました", rspec.node.id),
                            t0.elapsed().as_secs_f64(),
                        );
                    }
                    Ok((code, _)) => {
                        self.push_log(
                            &task.job_id,
                            format!(
                                "[Remote:{}] キャンセル要求を再送予定 ({}/{}, HTTP {})",
                                rspec.node.id, cancel_attempts, CANCEL_MAX_ATTEMPTS, code
                            ),
                            t0.elapsed().as_secs_f64(),
                        );
                    }
                    Err(e) => {
                        self.push_log(
                            &task.job_id,
                            format!(
                                "[Remote:{}] キャンセル要求送信失敗 ({}/{}): {}",
                                rspec.node.id, cancel_attempts, CANCEL_MAX_ATTEMPTS, e
                            ),
                            t0.elapsed().as_secs_f64(),
                        );
                    }
                }
            }

            let poll_url = format!(
                "{}/api/remote/jobs/{}?log_offset={}",
                base_url, remote_job_id, log_offset
            );
            let mut sleep_ms: u64 = 500;
            match crate::remote::http_request_json(
                "GET",
                &poll_url,
                tok,
                None,
                Duration::from_secs(3),
                Duration::from_secs(15),
            ) {
                Ok((200, val)) => {
                    if consecutive_errs > 0 {
                        self.push_log(
                            &task.job_id,
                            format!(
                                "[Remote:{}] 通信が復帰しました（{} 回リトライ後）",
                                rspec.node.id, consecutive_errs
                            ),
                            t0.elapsed().as_secs_f64(),
                        );
                        consecutive_errs = 0;
                    }
                    if let Some(logs) = val.get("logs").and_then(JsonValue::as_array) {
                        for l in logs {
                            if let Some(s) = l.as_str() {
                                self.push_log(&task.job_id, s.to_string(), t0.elapsed().as_secs_f64());
                            }
                        }
                    }
                    if let Some(tot) = val.get_u64("total_logs") {
                        log_offset = tot as usize;
                    }
                    let r_status = val.get_str("status").unwrap_or("running");
                    let r_phase = val.get_str("phase").unwrap_or("");
                    let r_pct = val.get_u64("progress_pct").unwrap_or(0) as u32;
                    {
                        let mut guard = self.jobs.lock().unwrap();
                        if let Some(job) = guard.get_mut(&task.job_id) {
                            job.elapsed_sec = t0.elapsed().as_secs_f64();
                            if !r_phase.is_empty() && r_status != "done" {
                                job.phase = format!("[{}] {}", rspec.node.name, r_phase);
                            }
                            if r_pct > 0 && r_status != "done" {
                                job.progress_pct = job.progress_pct.max(r_pct.min(95));
                            }
                        }
                    }
                    if matches!(r_status, "done" | "failed" | "cancelled") {
                        final_status = r_status.to_string();
                        final_err = val.get_str("error").map(ToString::to_string);
                        if let Some(outs) = val.get("outputs").and_then(JsonValue::as_array) {
                            remote_outputs = outs
                                .iter()
                                .filter_map(JsonValue::as_str)
                                .map(ToString::to_string)
                                .collect();
                        }
                        break;
                    }
                }
                Ok((code, val)) => {
                    consecutive_errs += 1;
                    sleep_ms = remote_poll_backoff_ms(consecutive_errs);
                    if consecutive_errs >= POLL_MAX_CONSECUTIVE_ERRS {
                        final_status = "failed".to_string();
                        final_err = Some(format!(
                            "仮想キュー進捗取得失敗 (HTTP {}): {}",
                            code,
                            val.get_str("error").unwrap_or("unknown")
                        ));
                        break;
                    }
                    if consecutive_errs == 1 || consecutive_errs % 3 == 0 {
                        self.push_log(
                            &task.job_id,
                            format!(
                                "[Remote:{}] 進捗取得リトライ中 ({}/{}, HTTP {}, {}ms待機)",
                                rspec.node.id, consecutive_errs, POLL_MAX_CONSECUTIVE_ERRS, code, sleep_ms
                            ),
                            t0.elapsed().as_secs_f64(),
                        );
                    }
                }
                Err(e) => {
                    consecutive_errs += 1;
                    sleep_ms = remote_poll_backoff_ms(consecutive_errs);
                    if consecutive_errs >= POLL_MAX_CONSECUTIVE_ERRS {
                        final_status = "failed".to_string();
                        final_err = Some(format!("仮想キュー ({}) との通信が途絶えました: {}", rspec.node.name, e));
                        break;
                    }
                    if consecutive_errs == 1 || consecutive_errs % 3 == 0 {
                        self.push_log(
                            &task.job_id,
                            format!(
                                "[Remote:{}] 一時通信断・再接続中 ({}/{}, {}ms待機): {}",
                                rspec.node.id, consecutive_errs, POLL_MAX_CONSECUTIVE_ERRS, sleep_ms, e
                            ),
                            t0.elapsed().as_secs_f64(),
                        );
                    }
                }
            }
            thread::sleep(Duration::from_millis(sleep_ms));
        }

        // 4. Pull generated outputs back into Main Studio's project outputs directory (with retry)
        if final_status == "done" {
            const DL_MAX_ATTEMPTS: usize = 3;
            set_phase(format!("仮想キュー ({}) から生成結果を回収中...", rspec.node.name), 96);
            let odir = task.out_prefix.parent().unwrap_or_else(|| Path::new("."));
            let _ = fs::create_dir_all(odir);
            let mut pull_err: Option<String> = None;
            for kind in &remote_outputs {
                let local_name = match kind.as_str() {
                    "preview" => format!("{}_preview_8bit420.mp4", task.take_id),
                    "master" => format!("{}_master_10bit444.mp4", task.take_id),
                    "wav" => format!("{}.wav", task.take_id),
                    _ => continue,
                };
                let dst = odir.join(&local_name);
                let dl_url = format!("{}/api/remote/jobs/{}/outputs/{}", base_url, remote_job_id, kind);
                let mut ok = false;
                let mut last_err = String::new();
                for attempt in 1..=DL_MAX_ATTEMPTS {
                    match crate::remote::http_download_file(
                        &dl_url,
                        tok,
                        &dst,
                        Duration::from_secs(5),
                        Duration::from_secs(300),
                    ) {
                        Ok(200) => {
                            self.push_log(
                                &task.job_id,
                                format!("[Remote:{}] Downloaded {}", rspec.node.id, local_name),
                                t0.elapsed().as_secs_f64(),
                            );
                            ok = true;
                            break;
                        }
                        Ok(code) if (400..500).contains(&code) && code != 408 && code != 429 => {
                            last_err = format!("生成結果 ({}) の回収失敗 (HTTP {})", kind, code);
                            break;
                        }
                        Ok(code) => {
                            last_err = format!("生成結果 ({}) の回収失敗 (HTTP {})", kind, code);
                        }
                        Err(e) => {
                            last_err = format!("生成結果 ({}) の回収エラー: {}", kind, e);
                        }
                    }
                    if attempt < DL_MAX_ATTEMPTS {
                        let wait_ms = 1000u64 << (attempt - 1);
                        self.push_log(
                            &task.job_id,
                            format!(
                                "[Remote:{}] {} 回収リトライ ({}/{}, {}ms待機): {}",
                                rspec.node.id, local_name, attempt, DL_MAX_ATTEMPTS, wait_ms, last_err
                            ),
                            t0.elapsed().as_secs_f64(),
                        );
                        thread::sleep(Duration::from_millis(wait_ms));
                    }
                }
                if !ok {
                    pull_err = Some(last_err);
                    break;
                }
            }
            if let Some(e) = pull_err {
                final_status = "failed".to_string();
                final_err = Some(e);
            }
        }

        // 5. Cleanup remote job scratch & update local worker_meta cache
        let del_url = format!("{}/api/remote/jobs/{}", base_url, remote_job_id);
        let _ = crate::remote::http_request_json(
            "DELETE",
            &del_url,
            tok,
            None,
            Duration::from_secs(3),
            Duration::from_secs(10),
        );

        {
            let mut wm = lane.worker_meta.lock().unwrap();
            if task.keep_model && final_status == "done" {
                wm.alive = true;
                wm.gpu_pci_bus = Some(lane.gpu_key.clone());
                wm.loaded_model = Some(task.model_label.clone());
            } else if !task.keep_model {
                *wm = WorkerStatus::default();
            }
        }

        let _ = fs::remove_file(&task.cancel_file);
        self.finish_job(
            &task.store,
            &task.job_id,
            &task.project_id,
            &task.take_id,
            &final_status,
            final_err,
            t0.elapsed().as_secs_f64(),
            &task.cfg,
            &task.out_prefix,
        );
    }

    pub fn workers_status_json(&self) -> JsonValue {
        let mut out = Vec::new();
        for lane in self.all_lanes() {
            let wm = lane.worker_meta.lock().unwrap();
            if wm.alive {
                out.push(wm.to_json());
            }
        }
        JsonValue::Array(out)
    }

    pub fn worker_status_json(&self) -> JsonValue {
        for lane in self.all_lanes() {
            let wm = lane.worker_meta.lock().unwrap();
            if wm.alive {
                return wm.to_json();
            }
        }
        WorkerStatus::default().to_json()
    }

    pub fn worker_status_for_gpu_json(&self, gpu_pci_bus: &str) -> JsonValue {
        let key = normalize_gpu_key(gpu_pci_bus);
        if let Some(lane) = self.find_lane(&key) {
            return lane.worker_meta.lock().unwrap().to_json();
        }
        WorkerStatus::default().to_json()
    }

    pub fn has_running_job_on_gpu(&self, gpu_pci_bus: &str) -> Option<String> {
        let key = normalize_gpu_key(gpu_pci_bus);
        let guard = self.jobs.lock().unwrap();
        guard
            .values()
            .find(|j| j.status == "running" && normalize_gpu_key(&j.gpu_pci_bus) == key)
            .map(|j| j.job_id.clone())
    }

    pub fn lane_active_count(&self, gpu_pci_bus: &str) -> usize {
        let key = normalize_gpu_key(gpu_pci_bus);
        let q_len = self
            .find_lane(&key)
            .map(|l| l.queue.lock().unwrap().len())
            .unwrap_or(0);
        let running = self
            .jobs
            .lock()
            .unwrap()
            .values()
            .filter(|j| j.status == "running" && normalize_gpu_key(&j.gpu_pci_bus) == key)
            .count();
        q_len + running
    }

    /// A08: Pick the best concrete local GPU PCI bus taking BOTH live VRAM/utilization
    /// AND Studio's own lane reservations into account.
    pub fn resolve_best_local_gpu(&self, gpus: &[GpuInfo]) -> Option<String> {
        let mut best: Option<(usize, bool, f64, String)> = None;
        for g in gpus {
            if g.is_remote() || !g.online {
                continue;
            }
            let key = normalize_gpu_key(&g.pci_bus);
            if key == "auto" {
                continue;
            }
            let active = self.lane_active_count(&key);
            let idle_hw = g.free_gib >= 14.0 && (g.util_pct == Some(0) || g.util_pct.is_none());
            let better = match &best {
                None => true,
                Some((b_act, b_idle, b_free, _)) => {
                    if active != *b_act {
                        active < *b_act
                    } else if idle_hw != *b_idle {
                        idle_hw
                    } else {
                        g.free_gib > *b_free
                    }
                }
            };
            if better {
                best = Some((active, idle_hw, g.free_gib, key));
            }
        }
        best.map(|(_, _, _, k)| k)
    }

    pub fn has_active_jobs_on_gpu(&self, gpu_pci_bus: &str) -> bool {
        let key = normalize_gpu_key(gpu_pci_bus);
        let q_nonempty = self
            .find_lane(&key)
            .is_some_and(|l| !l.queue.lock().unwrap().is_empty());
        q_nonempty || self.has_running_job_on_gpu(&key).is_some()
    }

    pub fn has_active_jobs_for_node(&self, node_id: &str) -> bool {
        let prefix = format!("{}@", node_id.trim().to_ascii_lowercase());
        for lane in self.all_lanes() {
            if lane.gpu_key.starts_with(&prefix) && self.has_active_jobs_on_gpu(&lane.gpu_key) {
                return true;
            }
        }
        false
    }

    pub fn unload_worker(&self, cfg: &AppConfig, gpu_pci_bus: Option<&str>) -> Result<(bool, Vec<String>), String> {
        if let Some(bus) = gpu_pci_bus.filter(|s| !s.trim().is_empty()) {
            let key = normalize_gpu_key(bus);
            if self.has_active_jobs_on_gpu(&key) {
                return Err(format!(
                    "GPU PCI {} に実行中またはキュー待機中のジョブがあるためモデルを解放できません（先にキューを取り消してください）",
                    key
                ));
            }
            if let Some((node_id, rbus)) = crate::remote::parse_remote_gpu_key(&key) {
                let node = crate::remote::find_remote_node(cfg, &node_id)
                    .ok_or_else(|| format!("仮想キュー '{}' が見つかりません", node_id))?;
                let res = crate::remote::remote_unload_worker(&node, Some(&rbus))?;
                if let Some(lane) = self.find_lane(&key) {
                    *lane.worker_meta.lock().unwrap() = WorkerStatus::default();
                }
                return Ok(res);
            }
            let Some(lane) = self.find_lane(&key) else {
                return Ok((false, Vec::new()));
            };
            let old = lane.worker.lock().unwrap().take();
            *lane.worker_meta.lock().unwrap() = WorkerStatus::default();
            if let Some(w) = old {
                let was = if w.gpu_pci_bus.is_empty() {
                    "auto".to_string()
                } else {
                    w.gpu_pci_bus.clone()
                };
                w.shutdown();
                return Ok((true, vec![was]));
            }
            return Ok((false, Vec::new()));
        }

        // Unload all idle workers across local + remote GPUs (skipping any GPU with running or queued jobs)
        let lanes = self.all_lanes();
        let mut unloaded_gpus = Vec::new();
        let mut busy_gpus = Vec::new();
        for lane in lanes {
            let alive = lane.worker_meta.lock().unwrap().alive;
            if !alive {
                continue;
            }
            if self.has_active_jobs_on_gpu(&lane.gpu_key) {
                busy_gpus.push(lane.gpu_key.clone());
                continue;
            }
            if let Some((node_id, rbus)) = crate::remote::parse_remote_gpu_key(&lane.gpu_key) {
                if let Some(node) = crate::remote::find_remote_node(cfg, &node_id) {
                    if let Ok((true, gpus)) = crate::remote::remote_unload_worker(&node, Some(&rbus)) {
                        unloaded_gpus.extend(gpus);
                    }
                }
                *lane.worker_meta.lock().unwrap() = WorkerStatus::default();
                continue;
            }
            let old = lane.worker.lock().unwrap().take();
            *lane.worker_meta.lock().unwrap() = WorkerStatus::default();
            if let Some(w) = old {
                let was = if w.gpu_pci_bus.is_empty() {
                    "auto".to_string()
                } else {
                    w.gpu_pci_bus.clone()
                };
                w.shutdown();
                unloaded_gpus.push(was);
            }
        }
        if unloaded_gpus.is_empty() && !busy_gpus.is_empty() {
            return Err(format!(
                "GPU PCI {} に実行中またはキュー待機中のジョブがあるためモデルを解放できません（先にキューを取り消してください）",
                busy_gpus.join(", ")
            ));
        }
        Ok((!unloaded_gpus.is_empty(), unloaded_gpus))
    }

    pub fn has_running_job(&self) -> Option<String> {
        let guard = self.jobs.lock().unwrap();
        guard
            .values()
            .find(|j| j.status == "running")
            .map(|j| j.job_id.clone())
    }

    #[allow(dead_code)]
    pub fn has_active_jobs(&self) -> bool {
        let any_q = self
            .all_lanes()
            .iter()
            .any(|l| !l.queue.lock().unwrap().is_empty());
        any_q || self.has_running_job().is_some()
    }

    pub fn has_active_jobs_for_project(&self, project_id: &str) -> bool {
        let guard = self.jobs.lock().unwrap();
        guard
            .values()
            .any(|j| j.project_id == project_id && (j.status == "running" || j.status == "queued"))
    }

    pub fn active_take_ids(&self) -> std::collections::HashSet<String> {
        let guard = self.jobs.lock().unwrap();
        guard
            .values()
            .filter(|j| j.status == "running" || j.status == "queued")
            .map(|j| j.take_id.clone())
            .collect()
    }

    pub fn get_job_progress(&self, job_id: &str) -> Option<(String, String, u32, f64, Option<String>)> {
        let guard = self.jobs.lock().unwrap();
        guard.get(job_id).map(|j| {
            (
                j.status.clone(),
                j.phase.clone(),
                j.progress_pct,
                j.effective_elapsed_sec(),
                j.error.clone(),
            )
        })
    }

    pub fn queue_snapshot_json(&self) -> JsonValue {
        let lanes = self.all_lanes();
        let lane_queued_ids: Vec<(Arc<GpuLane>, Vec<String>, WorkerStatus)> = lanes
            .into_iter()
            .map(|l| {
                let qids = l.queue.lock().unwrap().iter().map(|t| t.job_id.clone()).collect();
                let wm = l.worker_meta.lock().unwrap().clone();
                (l, qids, wm)
            })
            .collect();

        let guard = self.jobs.lock().unwrap();
        let mut lanes_arr = Vec::new();
        let mut all_running = Vec::new();
        let mut all_queued = Vec::new();
        let mut all_workers = Vec::new();

        for (lane, qids, wm) in &lane_queued_ids {
            let running_job = guard
                .values()
                .find(|j| j.status == "running" && normalize_gpu_key(&j.gpu_pci_bus) == lane.gpu_key)
                .map(|j| j.to_json_with_opts(true, None));
            let mut lane_q = Vec::with_capacity(qids.len());
            for (idx, jid) in qids.iter().enumerate() {
                if let Some(j) = guard.get(jid) {
                    if j.status == "queued" {
                        let jv = j.to_json_with_opts(false, Some(idx + 1));
                        all_queued.push(jv.clone());
                        lane_q.push(jv);
                    }
                }
            }
            if wm.alive {
                all_workers.push(wm.to_json());
            }
            if let Some(ref rj) = running_job {
                all_running.push(rj.clone());
            }
            let lane_q_count = lane_q.len();
            let lane_active = lane_q_count + if running_job.is_some() { 1 } else { 0 };
            if lane_active > 0 || wm.alive {
                let mut lm = JsonValue::obj();
                lm.insert("gpu_pci_bus".into(), JsonValue::Str(lane.gpu_key.clone()));
                lm.insert("running".into(), running_job.unwrap_or(JsonValue::Null));
                lm.insert("queued".into(), JsonValue::Array(lane_q));
                lm.insert("queued_count".into(), JsonValue::Number(lane_q_count as f64));
                lm.insert("active_count".into(), JsonValue::Number(lane_active as f64));
                lm.insert("worker".into(), wm.to_json());
                lanes_arr.push(JsonValue::from_obj(lm));
            }
        }

        let mut recent: Vec<&JobState> = guard
            .values()
            .filter(|j| j.status != "running" && j.status != "queued")
            .collect();
        recent.sort_by(|a, b| b.job_id.cmp(&a.job_id));
        let recent_arr: Vec<JsonValue> = recent
            .into_iter()
            .take(16)
            .map(|j| j.to_json_with_opts(false, None))
            .collect();

        let running_count = all_running.len();
        let queued_count = all_queued.len();
        let active_count = running_count + queued_count;
        let first_running = all_running.first().cloned().unwrap_or(JsonValue::Null);
        let first_worker = all_workers
            .first()
            .cloned()
            .unwrap_or_else(|| WorkerStatus::default().to_json());

        let mut m = JsonValue::obj();
        m.insert("lanes".into(), JsonValue::Array(lanes_arr));
        m.insert("running".into(), first_running);
        m.insert("running_jobs".into(), JsonValue::Array(all_running));
        m.insert("running_count".into(), JsonValue::Number(running_count as f64));
        m.insert("queued".into(), JsonValue::Array(all_queued));
        m.insert("queued_count".into(), JsonValue::Number(queued_count as f64));
        m.insert("active_count".into(), JsonValue::Number(active_count as f64));
        m.insert("recent".into(), JsonValue::Array(recent_arr));
        m.insert("workers".into(), JsonValue::Array(all_workers));
        m.insert("worker".into(), first_worker);
        JsonValue::from_obj(m)
    }

    pub fn list_jobs_json(&self) -> JsonValue {
        let guard = self.jobs.lock().unwrap();
        let mut list: Vec<&JobState> = guard.values().collect();
        list.sort_by(|a, b| b.job_id.cmp(&a.job_id));
        JsonValue::Array(list.into_iter().take(20).map(JobState::to_json).collect())
    }

    pub fn get_job_json(&self, job_id: &str) -> Option<JsonValue> {
        let guard = self.jobs.lock().unwrap();
        guard.get(job_id).map(JobState::to_json)
    }

    /// Cancel either a waiting queued job (immediately removed) or a currently running job.
    /// Returns Ok(true) if cancelled immediately from a queue, Ok(false) if stop signal sent to running job.
    pub fn cancel_job(&self, job_id: &str, store: &Arc<Mutex<ProjectStore>>) -> Result<bool, String> {
        // 1. Check if waiting in any GPU lane queue
        let mut removed_queued: Option<QueuedTask> = None;
        for lane in self.all_lanes() {
            let mut q = lane.queue.lock().unwrap();
            if let Some(pos) = q.iter().position(|t| t.job_id == job_id) {
                removed_queued = q.remove(pos);
                break;
            }
        }
        if let Some(task) = removed_queued {
            {
                let mut guard = self.jobs.lock().unwrap();
                if let Some(job) = guard.get_mut(job_id) {
                    job.status = "cancelled".to_string();
                    job.phase = "キャンセル済み（待機キューから削除）".to_string();
                    job.error = Some("キューからキャンセルされました".to_string());
                }
            }
            if let Ok(st) = store.lock() {
                if let Ok(mut proj) = st.load_project(&task.project_id) {
                    if let Some(t) = proj.takes.iter_mut().find(|x| x.id == task.take_id) {
                        t.status = "cancelled".to_string();
                        t.error = Some("キューからキャンセルされました".to_string());
                        let _ = st.save_project(&proj);
                    }
                }
            }
            return Ok(true);
        }

        // 2. Otherwise check job state (handles both running jobs AND A09 popped-but-not-yet-running queued jobs)
        let mut cancel_persisted_queued: Option<(String, String)> = None;
        let cancel_path: Option<PathBuf> = {
            let mut guard = self.jobs.lock().unwrap();
            let job = guard
                .get_mut(job_id)
                .ok_or_else(|| "job not found".to_string())?;
            if job.status == "queued" {
                // A09: Job was just popped from lane.queue by dispatcher before entering running.
                // Mark cancelled here so dispatcher skips execution immediately.
                job.status = "cancelled".to_string();
                job.phase = "キャンセル済み（開始直前に停止）".to_string();
                job.error = Some("キューからキャンセルされました".to_string());
                cancel_persisted_queued = Some((job.project_id.clone(), job.take_id.clone()));
                None
            } else if job.status != "running" {
                return Ok(true);
            } else {
                job.phase = "キャンセル要求中（現在の層が完了次第停止）...".to_string();
                Some(job.cancel_file.clone())
            }
        };
        if let Some((pid, tid)) = cancel_persisted_queued {
            if pid != "__remote__" {
                if let Ok(st) = store.lock() {
                    if let Ok(mut proj) = st.load_project(&pid) {
                        if let Some(t) = proj.takes.iter_mut().find(|x| x.id == tid) {
                            t.status = "cancelled".to_string();
                            t.error = Some("キューからキャンセルされました".to_string());
                            let _ = st.save_project(&proj);
                        }
                    }
                }
            }
            return Ok(true);
        }
        if let Some(cp) = cancel_path {
            fs::write(&cp, b"cancel").map_err(|e| format!("write cancel file: {}", e))?;
        }
        Ok(false)
    }

    /// Cancel waiting jobs in a specific GPU lane, or across all GPU lanes when gpu_pci_bus is None.
    pub fn cancel_all_queued(
        &self,
        store: &Arc<Mutex<ProjectStore>>,
        gpu_pci_bus: Option<&str>,
    ) -> usize {
        let target_lanes: Vec<Arc<GpuLane>> = if let Some(bus) = gpu_pci_bus.filter(|s| !s.trim().is_empty()) {
            let key = normalize_gpu_key(bus);
            self.find_lane(&key).into_iter().collect()
        } else {
            self.all_lanes()
        };
        let mut removed = Vec::new();
        for lane in target_lanes {
            let mut q = lane.queue.lock().unwrap();
            removed.extend(q.drain(..));
        }
        let count = removed.len();
        if count == 0 {
            return 0;
        }
        {
            let mut guard = self.jobs.lock().unwrap();
            for task in &removed {
                if let Some(job) = guard.get_mut(&task.job_id) {
                    job.status = "cancelled".to_string();
                    job.phase = "キャンセル済み（待機キューから削除）".to_string();
                    job.error = Some("キューからキャンセルされました".to_string());
                }
            }
        }
        if let Ok(st) = store.lock() {
            for task in &removed {
                if let Ok(mut proj) = st.load_project(&task.project_id) {
                    if let Some(t) = proj.takes.iter_mut().find(|x| x.id == task.take_id) {
                        t.status = "cancelled".to_string();
                        t.error = Some("キューからキャンセルされました".to_string());
                        let _ = st.save_project(&proj);
                    }
                }
            }
        }
        count
    }

    #[allow(clippy::too_many_arguments)]
    pub fn enqueue_generation(
        self: &Arc<Self>,
        cfg: Arc<AppConfig>,
        store: Arc<Mutex<ProjectStore>>,
        project_id: String,
        take_id: String,
        meta: JobMeta,
        args: Vec<String>,
        out_prefix: PathBuf,
        cancel_file: PathBuf,
        keep_model: bool,
        pending_enhance: Option<PendingEnhance>,
        remote: Option<crate::remote::RemoteDispatchSpec>,
    ) -> Result<(String, bool, usize), String> {
        let is_remote = remote.is_some();
        if !is_remote && !cfg.h3rust_exe.is_file() {
            return Err(format!(
                "h3rust.exe が見つかりません: {}（.env の H3RUST_EXE を確認してください）",
                cfg.h3rust_exe.display()
            ));
        }

        let gpu_key = normalize_gpu_key(&meta.gpu_pci_bus);
        let lane = self.get_or_create_lane(&gpu_key);
        let job_id = crate::store::make_unique_id("job");
        let was_busy = self.has_active_jobs_on_gpu(&gpu_key);
        let has_enhance = pending_enhance.is_some();
        let is_inbound_remote = project_id == "__remote__";
        if !is_inbound_remote {
            if let Ok(st) = store.lock() {
                if let Ok(mut proj) = st.load_project(&project_id) {
                    if let Some(t) = proj.takes.iter_mut().find(|t| t.id == take_id) {
                        t.job_id = Some(job_id.clone());
                        let _ = st.save_project(&proj);
                    }
                }
            }
        }
        // A09: Lock lane.queue -> jobs together so jobs map insertion and queue push are atomic
        // (eliminating the unqueued-ghost window and matching cancel_job's lock order).
        let queue_pos = {
            let mut q = lane.queue.lock().unwrap();
            {
                let mut guard = self.jobs.lock().unwrap();
                guard.insert(
                    job_id.clone(),
                    JobState {
                        job_id: job_id.clone(),
                        project_id: project_id.clone(),
                        project_name: meta.project_name.clone(),
                        take_id: take_id.clone(),
                        cut_id: meta.cut_id.clone(),
                        cut_number: meta.cut_number,
                        cut_name: meta.cut_name.clone(),
                        prompt_preview: meta.prompt_preview.clone(),
                        summary: meta.summary.clone(),
                        specs: meta.specs.clone(),
                        gpu_pci_bus: gpu_key.clone(),
                        model_label: meta.model_label.clone(),
                        initial_active_take_id: meta.initial_active_take_id.clone(),
                        created_at: now_unix_secs(),
                        started_at: None,
                        started_instant: None,
                        status: "queued".to_string(),
                        phase: if was_busy {
                            format!("GPU {} キュー待機中...", gpu_key)
                        } else if has_enhance {
                            "✨ プロンプト強化中...".to_string()
                        } else if is_remote {
                            "仮想キューへ送信準備中...".to_string()
                        } else if keep_model {
                            "常駐ワーカーへジョブ送信中...".to_string()
                        } else {
                            "h3rust.exe 起動中...".to_string()
                        },
                        progress_pct: if was_busy { 0 } else { 2 },
                        elapsed_sec: 0.0,
                        logs: if has_enhance {
                            vec!["[Enhancer] プロンプト強化をキュー先頭で実行予定...".to_string()]
                        } else if let Some(ref r) = remote {
                            vec![format!("[Remote:{}] 仮想キュー ({}) PCI {} へ投入", r.node.id, r.node.name, r.remote_pci_bus)]
                        } else {
                            vec![format!("> {} {}", cfg.h3rust_exe.display(), args.join(" "))]
                        },
                        cancel_file: cancel_file.clone(),
                        error: None,
                    },
                );
            }
            q.push_back(QueuedTask {
                job_id: job_id.clone(),
                cfg,
                store,
                project_id,
                take_id,
                args,
                out_prefix,
                cancel_file,
                gpu_pci_bus: gpu_key,
                model_label: meta.model_label,
                keep_model,
                pending_enhance,
                remote,
                is_inbound_remote,
            });
            let pos = q.len();
            lane.queue_cv.notify_one();
            pos
        };

        Ok((job_id, was_busy, queue_pos))
    }

    pub fn get_job_take_id(&self, job_id: &str) -> Option<String> {
        let guard = self.jobs.lock().unwrap();
        guard.get(job_id).map(|j| j.take_id.clone())
    }

    pub fn get_remote_job_status_json(
        &self,
        job_id: &str,
        log_offset: usize,
        job_dir: &Path,
    ) -> Option<JsonValue> {
        let guard = self.jobs.lock().unwrap();
        let j = guard.get(job_id)?;
        let mut m = JsonValue::obj();
        m.insert("job_id".into(), JsonValue::Str(j.job_id.clone()));
        m.insert("status".into(), JsonValue::Str(j.status.clone()));
        m.insert("phase".into(), JsonValue::Str(j.phase.clone()));
        m.insert("progress_pct".into(), JsonValue::Number(j.progress_pct as f64));
        let eff_elapsed = j.effective_elapsed_sec();
        m.insert("elapsed_sec".into(), JsonValue::Number((eff_elapsed * 10.0).round() / 10.0));
        m.insert(
            "error".into(),
            j.error.clone().map(JsonValue::Str).unwrap_or(JsonValue::Null),
        );
        let total = j.logs.len();
        let slice = if log_offset < total {
            &j.logs[log_offset..]
        } else {
            &[]
        };
        m.insert(
            "logs".into(),
            JsonValue::Array(slice.iter().cloned().map(JsonValue::Str).collect()),
        );
        m.insert("total_logs".into(), JsonValue::Number(total as f64));

        let mut outs = Vec::new();
        if j.status == "done" {
            if job_dir.join(format!("{}_preview_8bit420.mp4", j.take_id)).is_file() {
                outs.push(JsonValue::Str("preview".to_string()));
            }
            if job_dir.join(format!("{}_master_10bit444.mp4", j.take_id)).is_file() {
                outs.push(JsonValue::Str("master".to_string()));
            }
            if job_dir.join(format!("{}.wav", j.take_id)).is_file() {
                outs.push(JsonValue::Str("wav".to_string()));
            }
        }
        m.insert("outputs".into(), JsonValue::Array(outs));
        Some(JsonValue::from_obj(m))
    }

    #[allow(clippy::too_many_arguments)]
    fn run_on_persistent_worker(
        &self,
        lane: &GpuLane,
        cfg: &AppConfig,
        store: &Arc<Mutex<ProjectStore>>,
        jid: &str,
        project_id: &str,
        take_id: &str,
        args: &[String],
        out_prefix: &Path,
        cancel_file: &Path,
        gpu_pci_bus: &str,
        model_label: &str,
        t0: Instant,
    ) {
        let mut worker_guard = lane.worker.lock().unwrap();

        // Check if existing worker is on a different GPU or exited unexpectedly
        let need_replace = match worker_guard.as_mut() {
            Some(w) => w.gpu_pci_bus != gpu_pci_bus || w.is_exited(),
            None => false,
        };
        if need_replace {
            if let Some(old) = worker_guard.take() {
                *lane.worker_meta.lock().unwrap() = WorkerStatus::default();
                old.shutdown();
            }
        }

        if worker_guard.is_none() {
            self.push_log(
                jid,
                format!(
                    "[Resident] 常駐ワーカーを起動中 (GPU PCI {})...",
                    if gpu_pci_bus.is_empty() { "auto" } else { gpu_pci_bus }
                ),
                t0.elapsed().as_secs_f64(),
            );
            match PersistentWorker::spawn(cfg, gpu_pci_bus) {
                Ok(w) => {
                    *lane.worker_meta.lock().unwrap() = WorkerStatus {
                        alive: true,
                        gpu_pci_bus: if gpu_pci_bus.is_empty() {
                            None
                        } else {
                            Some(gpu_pci_bus.to_string())
                        },
                        loaded_model: Some(model_label.to_string()),
                    };
                    *worker_guard = Some(w);
                }
                Err(e) => {
                    let _ = fs::remove_file(cancel_file);
                    self.finish_job(
                        store,
                        jid,
                        project_id,
                        take_id,
                        "failed",
                        Some(e),
                        t0.elapsed().as_secs_f64(),
                        cfg,
                        out_prefix,
                    );
                    return;
                }
            }
        }

        let args_json = JsonValue::Array(args.iter().cloned().map(JsonValue::Str).collect()).to_json_string();
        let send_res = {
            let w = worker_guard.as_mut().unwrap();
            match w.stdin.as_mut() {
                Some(sin) => writeln!(sin, "RUN {}", args_json).and_then(|_| sin.flush()),
                None => Err(std::io::Error::new(std::io::ErrorKind::BrokenPipe, "worker stdin closed")),
            }
        };
        if let Err(e) = send_res {
            if let Some(dead) = worker_guard.take() {
                dead.shutdown();
            }
            *lane.worker_meta.lock().unwrap() = WorkerStatus::default();
            let _ = fs::remove_file(cancel_file);
            self.finish_job(
                store,
                jid,
                project_id,
                take_id,
                "failed",
                Some(format!("常駐ワーカーへの送信失敗: {}", e)),
                t0.elapsed().as_secs_f64(),
                cfg,
                out_prefix,
            );
            return;
        }

        // Stream stdout/stderr lines until @@H3_JOB_DONE
        let mut final_status;
        let mut final_err: Option<String> = None;
        let mut worker_died = false;
        {
            let w = worker_guard.as_ref().unwrap();
            loop {
                match w.line_rx.recv() {
                    Ok(WorkerLine::Stdout(line)) => {
                        if let Some(rest) = line.strip_prefix("@@H3_JOB_DONE ") {
                            if rest == "ok" {
                                final_status = "done";
                            } else if rest == "cancelled" {
                                final_status = "cancelled";
                                final_err = Some("ユーザーによりキャンセルされました".to_string());
                            } else if let Some(emsg) = rest.strip_prefix("err ") {
                                final_status = "failed";
                                final_err = Some(emsg.to_string());
                            } else {
                                final_status = "failed";
                                final_err = Some(rest.to_string());
                            }
                            break;
                        }
                        self.push_log(jid, line, t0.elapsed().as_secs_f64());
                    }
                    Ok(WorkerLine::Stderr(line)) => {
                        self.push_log(jid, format!("[stderr] {}", line), t0.elapsed().as_secs_f64());
                    }
                    Ok(WorkerLine::Eof) | Err(_) => {
                        worker_died = true;
                        final_status = "failed";
                        final_err = Some("常駐ワーカーが予期せず終了しました".to_string());
                        break;
                    }
                }
            }
        }

        let elapsed = t0.elapsed().as_secs_f64();
        let was_cancelled = cancel_file.is_file();
        let _ = fs::remove_file(cancel_file);

        if worker_died {
            if let Some(dead) = worker_guard.take() {
                dead.shutdown();
            }
            *lane.worker_meta.lock().unwrap() = WorkerStatus::default();
            if was_cancelled {
                final_status = "cancelled";
                final_err = Some("ユーザーによりキャンセルされました".to_string());
            }
        } else if final_status == "done" {
            let mut wm = lane.worker_meta.lock().unwrap();
            wm.alive = true;
            wm.gpu_pci_bus = if gpu_pci_bus.is_empty() {
                None
            } else {
                Some(gpu_pci_bus.to_string())
            };
            wm.loaded_model = Some(model_label.to_string());
        }

        self.finish_job(
            store,
            jid,
            project_id,
            take_id,
            final_status,
            final_err,
            elapsed,
            cfg,
            out_prefix,
        );
    }

    fn push_log(&self, job_id: &str, line: String, elapsed: f64) {
        let mut guard = self.jobs.lock().unwrap();
        let Some(job) = guard.get_mut(job_id) else {
            return;
        };
        job.elapsed_sec = elapsed;
        // Parse progress milestones from h3rust stdout
        if line.contains("[Phase 1a]") {
            job.phase = "Phase 1: メディアエンコード中...".into();
            job.progress_pct = job.progress_pct.max(8);
        } else if line.contains("[Phase 1b]") {
            job.phase = "Phase 1: Qwen3-VL プロンプト処理中...".into();
            job.progress_pct = job.progress_pct.max(15);
        } else if line.contains("[Phase 1] Done") {
            job.phase = "Phase 2: DiT モデル準備中...".into();
            job.progress_pct = job.progress_pct.max(22);
        } else if line.contains("Reused resident MiniMax H3 DiT") || line.contains("Restored resident MiniMax H3 DiT") {
            job.phase = "Phase 2: 常駐 DiT モデルを再利用中...".into();
            job.progress_pct = job.progress_pct.max(25);
        } else if line.contains("Sampling ") {
            job.phase = "Phase 2: DiT サンプリング開始...".into();
            job.progress_pct = job.progress_pct.max(28);
        } else if let Some(pos) = line.find("step ") {
            // e.g. "step 2/4 (sigma ..."
            let rest = &line[pos + 5..];
            if let Some(tok) = rest.split_whitespace().next() {
                if let Some((a, b)) = tok.split_once('/') {
                    if let (Ok(cur), Ok(tot)) = (a.parse::<u32>(), b.parse::<u32>()) {
                        if tot > 0 {
                            job.phase = format!("Phase 2: DiT ステップ {}/{} 完了", cur, tot);
                            let pct = 28 + (cur * 54) / tot;
                            job.progress_pct = job.progress_pct.max(pct.min(82));
                        }
                    }
                }
            }
        } else if line.contains("[Phase 3]") {
            job.phase = "Phase 3: VAE デコード・動画書き出し中...".into();
            job.progress_pct = job.progress_pct.max(86);
        } else if line.contains("Exported BT.709") {
            job.phase = "書き出し完了・サムネイル作成中...".into();
            job.progress_pct = job.progress_pct.max(96);
        }
        job.logs.push(line);
        if job.logs.len() > 400 {
            let drop_n = job.logs.len() - 400;
            job.logs.drain(0..drop_n);
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn finish_job(
        &self,
        store: &Arc<Mutex<ProjectStore>>,
        job_id: &str,
        project_id: &str,
        take_id: &str,
        status: &str,
        error: Option<String>,
        elapsed: f64,
        cfg: &AppConfig,
        out_prefix: &Path,
    ) {
        let preview_name = format!("{}_preview_8bit420.mp4", take_id);
        let master_name = format!("{}_master_10bit444.mp4", take_id);
        let wav_name = format!("{}.wav", take_id);
        let thumb_name = format!("{}_thumb.jpg", take_id);

        let odir = out_prefix.parent().unwrap_or_else(|| Path::new("."));
        let non_empty_file = |p: &Path| {
            fs::metadata(p).map(|m| m.is_file() && m.len() > 0).unwrap_or(false)
        };
        let has_preview = non_empty_file(&odir.join(&preview_name));
        let has_master = non_empty_file(&odir.join(&master_name));
        let has_wav = non_empty_file(&odir.join(&wav_name));

        // A07: Never record a job as "done" if neither preview nor master video file exists (> 0 bytes).
        let mut final_status = status.to_string();
        let mut final_error = error;
        if final_status == "done" && !has_preview && !has_master {
            final_status = "failed".to_string();
            final_error = Some(
                "生成プロセスは終了しましたが、出力動画ファイルが見つかりません（未出力または 0 バイト）".to_string(),
            );
        }

        let initial_active_take_id = {
            let guard = self.jobs.lock().unwrap();
            guard.get(job_id).and_then(|j| j.initial_active_take_id.clone())
        };

        let is_inbound_remote = project_id == "__remote__";
        let mut has_thumb = false;
        if !is_inbound_remote && final_status == "done" {
            let thumb_src = if has_preview {
                Some(odir.join(&preview_name))
            } else if has_master {
                Some(odir.join(&master_name))
            } else {
                None
            };
            if let Some(src) = thumb_src {
                let dst = odir.join(&thumb_name);
                if crate::media::make_thumbnail(cfg, &src, &dst).is_ok() {
                    has_thumb = non_empty_file(&dst);
                }
            }
        }

        // Update persisted ProjectData (skip for inbound remote scratch jobs)
        let mut persist_err: Option<String> = None;
        if !is_inbound_remote {
            match store.lock() {
                Ok(st) => match st.load_project(project_id) {
                    Ok(mut proj) => {
                        let mut target_cut_id = String::new();
                        for t in &mut proj.takes {
                            if t.id == take_id {
                                t.status = final_status.clone();
                                t.elapsed_sec = (elapsed * 10.0).round() / 10.0;
                                t.error = final_error.clone();
                                if has_preview {
                                    t.video_preview = Some(preview_name.clone());
                                }
                                if has_master {
                                    t.video_master = Some(master_name.clone());
                                }
                                if has_wav {
                                    t.audio_wav = Some(wav_name.clone());
                                }
                                if has_thumb {
                                    t.thumb = Some(thumb_name.clone());
                                }
                                target_cut_id = t.cut_id.clone();
                                break;
                            }
                        }
                        // A01: Only auto-adopt this newly generated take if the user did NOT
                        // manually switch active_take_id while this job was running/queued.
                        if final_status == "done" && !target_cut_id.is_empty() {
                            let valid_done_ids: std::collections::HashSet<&str> = proj
                                .takes
                                .iter()
                                .filter(|t| t.cut_id == target_cut_id && t.status == "done")
                                .map(|t| t.id.as_str())
                                .collect();
                            if let Some(cut) = proj.cuts.iter_mut().find(|c| c.id == target_cut_id) {
                                let cur_is_broken = cut
                                    .active_take_id
                                    .as_deref()
                                    .is_some_and(|aid| !valid_done_ids.contains(aid));
                                let unchanged_since_enqueue =
                                    cut.active_take_id == initial_active_take_id;
                                if cut.active_take_id.is_none()
                                    || cur_is_broken
                                    || unchanged_since_enqueue
                                {
                                    cut.active_take_id = Some(take_id.to_string());
                                }
                            }
                        }
                        let now_fin = crate::store::now_unix_secs();
                        if !target_cut_id.is_empty() {
                            proj.touch_cut_by_id(&target_cut_id, now_fin);
                        } else {
                            proj.touch_project(now_fin);
                        }
                        if let Err(e) = st.save_project(&proj) {
                            persist_err = Some(format!("project.json の保存に失敗: {}", e));
                        }
                    }
                    Err(e) => {
                        persist_err = Some(format!("プロジェクト読込失敗: {}", e));
                    }
                },
                Err(e) => {
                    persist_err = Some(format!("ストアロック取得失敗: {}", e));
                }
            }
        }

        if let Some(pe) = persist_err {
            if final_status == "done" {
                final_status = "failed".to_string();
                final_error = Some(pe);
            }
        }

        let mut guard = self.jobs.lock().unwrap();
        if let Some(job) = guard.get_mut(job_id) {
            job.status = final_status.clone();
            job.elapsed_sec = elapsed;
            job.error = final_error;
            job.progress_pct = if final_status == "done" { 100 } else { job.progress_pct };
            job.phase = match final_status.as_str() {
                "done" => format!("完了 ({:.1}秒)", elapsed),
                "cancelled" => "キャンセル済み".to_string(),
                _ => "エラー終了".to_string(),
            };
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_job(status: &str, started_instant: Option<Instant>, started_at: Option<u64>) -> JobState {
        JobState {
            job_id: "job_test_1".to_string(),
            project_id: "proj_other".to_string(),
            project_name: "第4話 テスト".to_string(),
            take_id: "take_1".to_string(),
            cut_id: "cut_1".to_string(),
            cut_number: 5,
            cut_name: "Cut 5".to_string(),
            prompt_preview: "test".to_string(),
            summary: String::new(),
            specs: String::new(),
            gpu_pci_bus: "01".to_string(),
            model_label: "h3".to_string(),
            initial_active_take_id: None,
            created_at: 1_700_000_000,
            started_at,
            started_instant,
            status: status.to_string(),
            phase: "running".to_string(),
            progress_pct: 10,
            elapsed_sec: 1.5,
            logs: Vec::new(),
            cancel_file: PathBuf::from("cancel.flag"),
            error: None,
        }
    }

    #[test]
    fn running_job_elapsed_ticks_realtime_and_freezes_when_done() {
        let past = Instant::now() - Duration::from_secs(12);
        let mut job = sample_job("running", Some(past), Some(1_700_000_010));
        let eff = job.effective_elapsed_sec();
        assert!(eff >= 11.9, "expected live elapsed >= 11.9s, got {}", eff);

        let jv = job.to_json_with_opts(false, None);
        assert_eq!(jv.get_str("project_name"), Some("第4話 テスト"));
        assert_eq!(jv.get_u64("started_at"), Some(1_700_000_010));
        assert!(jv.get_f64("elapsed_sec").unwrap_or(0.0) >= 11.9);

        // Once finished, effective_elapsed_sec freezes to final elapsed_sec
        job.status = "done".to_string();
        job.elapsed_sec = 42.3;
        assert!((job.effective_elapsed_sec() - 42.3).abs() < 1e-6);
    }

    #[test]
    fn queued_job_omits_started_at_and_uses_zero_elapsed() {
        let mut job = sample_job("queued", None, None);
        job.elapsed_sec = 0.0;
        let jv = job.to_json_with_opts(false, Some(2));
        assert!(jv.get("started_at").is_none());
        assert_eq!(jv.get_f64("elapsed_sec"), Some(0.0));
        assert_eq!(jv.get_u64("queue_position"), Some(2));
    }

    #[test]
    fn a01_late_finish_preserves_manual_adopt_and_normal_gen_adopts() {
        let tmp_dir = std::env::temp_dir().join(format!("h3_p1_a01_{}", crate::store::make_unique_id("t")));
        let st = ProjectStore::new(&tmp_dir).unwrap();
        let mut proj = st.create_project("A01Test", 1280, 704, 24).unwrap();
        let cut_id = proj.cuts[0].id.clone();

        let cut0 = proj.cuts[0].clone();
        let make_take = |tid: &str, status: &str| {
            let mut t = crate::build_take_from_body(&JsonValue::from_obj(JsonValue::obj()), &cut0);
            t.id = tid.to_string();
            t.status = status.to_string();
            t.video_preview = Some(format!("{}_preview_8bit420.mp4", tid));
            t
        };

        // Gen A started while active_take_id was None; user manually adopted Corrected B mid-flight
        proj.takes.push(make_take("take_gen_a", "running"));
        proj.takes.push(make_take("take_corr_b", "done"));
        proj.cuts[0].active_take_id = Some("take_corr_b".to_string());
        st.save_project(&proj).unwrap();

        let odir = st.outputs_dir(&proj.id).unwrap();
        fs::create_dir_all(&odir).unwrap();
        fs::write(odir.join("take_gen_a_preview_8bit420.mp4"), b"valid-video-bytes").unwrap();

        let jm = JobManager::new();
        {
            let mut g = jm.jobs.lock().unwrap();
            let mut js = sample_job("running", Some(Instant::now()), Some(1_700_000_000));
            js.job_id = "job_a".to_string();
            js.project_id = proj.id.clone();
            js.take_id = "take_gen_a".to_string();
            js.cut_id = cut_id.clone();
            js.initial_active_take_id = None;
            g.insert("job_a".to_string(), js);
        }
        let store_arc = Arc::new(Mutex::new(st));
        let mut cfg = AppConfig::load();
        cfg.ffmpeg_exe = PathBuf::from("__nonexistent_ffmpeg__");
        jm.finish_job(
            &store_arc,
            "job_a",
            &proj.id,
            "take_gen_a",
            "done",
            None,
            5.0,
            &cfg,
            &odir.join("take_gen_a"),
        );

        let reloaded = store_arc.lock().unwrap().load_project(&proj.id).unwrap();
        assert_eq!(reloaded.cuts[0].active_take_id.as_deref(), Some("take_corr_b"));
        assert_eq!(
            reloaded.takes.iter().find(|t| t.id == "take_gen_a").unwrap().status,
            "done"
        );

        // Normal retake: Gen C starts with initial_active_take_id = Some("take_corr_b"), no manual change -> auto-adopts!
        {
            let st_lock = store_arc.lock().unwrap();
            let mut p2 = st_lock.load_project(&proj.id).unwrap();
            p2.takes.push(make_take("take_gen_c", "running"));
            st_lock.save_project(&p2).unwrap();
        }
        fs::write(odir.join("take_gen_c_preview_8bit420.mp4"), b"valid-video-bytes-c").unwrap();
        {
            let mut g = jm.jobs.lock().unwrap();
            let mut js = sample_job("running", Some(Instant::now()), Some(1_700_000_000));
            js.job_id = "job_c".to_string();
            js.project_id = proj.id.clone();
            js.take_id = "take_gen_c".to_string();
            js.cut_id = cut_id.clone();
            js.initial_active_take_id = Some("take_corr_b".to_string());
            g.insert("job_c".to_string(), js);
        }
        jm.finish_job(
            &store_arc,
            "job_c",
            &proj.id,
            "take_gen_c",
            "done",
            None,
            6.0,
            &cfg,
            &odir.join("take_gen_c"),
        );
        let reloaded2 = store_arc.lock().unwrap().load_project(&proj.id).unwrap();
        assert_eq!(reloaded2.cuts[0].active_take_id.as_deref(), Some("take_gen_c"));

        let _ = fs::remove_dir_all(&tmp_dir);
    }

    #[test]
    fn a07_finish_job_rejects_missing_or_zero_byte_output() {
        let tmp_dir = std::env::temp_dir().join(format!("h3_p1_a07_{}", crate::store::make_unique_id("t")));
        let st = ProjectStore::new(&tmp_dir).unwrap();
        let mut proj = st.create_project("A07Test", 1280, 704, 24).unwrap();
        let cut_id = proj.cuts[0].id.clone();
        let mut empty_take = crate::build_take_from_body(&JsonValue::from_obj(JsonValue::obj()), &proj.cuts[0]);
        empty_take.id = "take_empty".to_string();
        empty_take.job_id = Some("job_empty".to_string());
        empty_take.status = "running".to_string();
        proj.takes.push(empty_take);
        st.save_project(&proj).unwrap();

        let odir = st.outputs_dir(&proj.id).unwrap();
        fs::create_dir_all(&odir).unwrap();
        // Create 0-byte preview file — must NOT count as valid output!
        fs::write(odir.join("take_empty_preview_8bit420.mp4"), b"").unwrap();

        let jm = JobManager::new();
        {
            let mut g = jm.jobs.lock().unwrap();
            let mut js = sample_job("running", Some(Instant::now()), Some(1_700_000_000));
            js.job_id = "job_empty".to_string();
            js.project_id = proj.id.clone();
            js.take_id = "take_empty".to_string();
            js.cut_id = cut_id.clone();
            g.insert("job_empty".to_string(), js);
        }
        let store_arc = Arc::new(Mutex::new(st));
        let cfg = AppConfig::load();
        jm.finish_job(
            &store_arc,
            "job_empty",
            &proj.id,
            "take_empty",
            "done",
            None,
            2.0,
            &cfg,
            &odir.join("take_empty"),
        );

        let j_after = jm.jobs.lock().unwrap().get("job_empty").unwrap().status.clone();
        assert_eq!(j_after, "failed");
        let reloaded = store_arc.lock().unwrap().load_project(&proj.id).unwrap();
        assert_eq!(reloaded.takes[0].status, "failed");
        assert!(reloaded.cuts[0].active_take_id.is_none());

        let _ = fs::remove_dir_all(&tmp_dir);
    }

    #[test]
    fn a08_gpu_key_canonicalization_and_reservation_aware_selection() {
        assert_eq!(normalize_gpu_key("0000:02:00.0"), "02");
        assert_eq!(normalize_gpu_key("00000000:af:00.0"), "AF");
        assert_eq!(normalize_gpu_key("02:00.0"), "02");
        assert_eq!(normalize_gpu_key("PCI 04:00"), "04");
        assert_eq!(normalize_gpu_key("2"), "02");
        assert_eq!(normalize_gpu_key(""), "auto");
        assert_eq!(normalize_gpu_key("auto"), "auto");
        assert_eq!(normalize_gpu_key("pc-5070ti@0000:01:00.0"), "pc-5070ti@01");

        let gpus = vec![
            GpuInfo {
                device_id: 0,
                name: "RTX 4090".into(),
                pci_bus: "02".into(),
                sm: "8.9".into(),
                free_gib: 24.0,
                total_gib: 24.0,
                util_pct: Some(0),
                remote_node_id: None,
                remote_node_name: None,
                remote_pci_bus: None,
                online: true,
            },
            GpuInfo {
                device_id: 1,
                name: "RTX 5090".into(),
                pci_bus: "04".into(),
                sm: "12.0".into(),
                free_gib: 20.0,
                total_gib: 32.0,
                util_pct: Some(0),
                remote_node_id: None,
                remote_node_name: None,
                remote_pci_bus: None,
                online: true,
            },
        ];
        let jm = JobManager::new();
        // When both idle, picks higher free VRAM ("02")
        assert_eq!(jm.resolve_best_local_gpu(&gpus).as_deref(), Some("02"));
        // Once "02" has a running job in Studio (even if util_pct is still 0!), must pick unreserved "04"
        {
            let mut g = jm.jobs.lock().unwrap();
            let mut js = sample_job("running", Some(Instant::now()), Some(1_700_000_000));
            js.gpu_pci_bus = "0000:02:00.0".into();
            g.insert("job_busy_02".into(), js);
        }
        assert_eq!(jm.resolve_best_local_gpu(&gpus).as_deref(), Some("04"));
    }

    #[test]
    fn a09_cancel_popped_queued_job_marks_cancelled_immediately() {
        let tmp_dir = std::env::temp_dir().join(format!("h3_p2_a09_{}", crate::store::make_unique_id("t")));
        let st = ProjectStore::new(&tmp_dir).unwrap();
        let mut proj = st.create_project("A09Test", 1280, 704, 24).unwrap();
        let mut tk = crate::build_take_from_body(&JsonValue::from_obj(JsonValue::obj()), &proj.cuts[0]);
        tk.id = "take_popped".into();
        tk.job_id = Some("job_popped".into());
        tk.status = "queued".into();
        proj.takes.push(tk);
        st.save_project(&proj).unwrap();

        let jm = JobManager::new();
        {
            let mut g = jm.jobs.lock().unwrap();
            let mut js = sample_job("queued", None, None);
            js.job_id = "job_popped".into();
            js.project_id = proj.id.clone();
            js.take_id = "take_popped".into();
            g.insert("job_popped".into(), js);
        }
        let store_arc = Arc::new(Mutex::new(st));
        let immediate = jm.cancel_job("job_popped", &store_arc).unwrap();
        assert!(immediate, "popped queued job must cancel immediately");
        assert_eq!(jm.jobs.lock().unwrap().get("job_popped").unwrap().status, "cancelled");
        let reloaded = store_arc.lock().unwrap().load_project(&proj.id).unwrap();
        assert_eq!(reloaded.takes[0].status, "cancelled");

        let _ = fs::remove_dir_all(&tmp_dir);
    }
}
