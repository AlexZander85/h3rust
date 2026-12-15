#![allow(dead_code)]

use crate::cond_cache;
use crate::context_window;
use crate::cuda_mem::{GpuBuf, GpuContext, PinnedBuf};
use crate::dit::{
    AUDIO_COND_TIMESTEP, DitAttentionMode, KeyframeCond, LoraMode, LoraSpec, MiniMaxH3Dit,
    PackedLayout, RefBlock, VISUAL_COND_TIMESTEP, pack_audio, patchify_video,
};
use crate::ffi::{self, cuda_check};
use crate::io_media::{
    DualFfmpegPipe, QcSheetConfig, compose_qc_sheet_rgb24, load_audio_stereo_32khz,
    load_image_rgb_f32, load_video_rgb_f32_fps, load_video_tail_rgb_and_audio,
    make_silence_stereo_32khz, parse_qc_grid, probe_image_size, resize_rgb_f32_lanczos,
    write_png_from_rgb_f32, write_rgb24_image_via_ffmpeg, write_wav_stereo_16bit,
};
use crate::json::{self, JsonValue};
use crate::qwen3vl::{PromptSegment, Qwen3VL32B, VisionBlockInput};
use crate::safetensors::{BackgroundRamPreload, PinnedRingLoader};
use crate::sampler::{self, SeedRng, TorchCpuRng};
use crate::tokenizer::QwenTokenizer;
use crate::vae_audio::AudioVae;
use crate::vae_video::VideoVae;
use std::collections::{BTreeMap, HashMap, HashSet};
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Instant;

pub const DEFAULT_COMFY_MODELS_ROOT: &str =
    r"D:\AI\MiniMax-H3\ComfyUI_windows_portable\ComfyUI\models";
pub const DEFAULT_TOKENIZER_DIR: &str =
    r"D:\AI\ComfyUI-h3test\ComfyUI_windows_portable\ComfyUI\comfy\text_encoders\qwen25_tokenizer";
pub const DEFAULT_TURBO_LORA_FILENAME: &str =
    "minimax_h3_ref2v_turbo_4step_v0.1_comfyui_bf16.safetensors";

/// Resolve models root directory with portable-first precedence:
/// 1. `H3_MODELS_DIR` env var (if set and non-empty)
/// 2. `<exe_dir>\models` (if directory exists — created by `setup_h3rust.bat`)
/// 3. Legacy workstation default (`DEFAULT_COMFY_MODELS_ROOT`)
pub fn resolve_models_root() -> PathBuf {
    if let Ok(env_dir) = std::env::var("H3_MODELS_DIR") {
        let trimmed = env_dir.trim();
        if !trimmed.is_empty() {
            return PathBuf::from(trimmed);
        }
    }
    if let Ok(exe) = std::env::current_exe() {
        if let Some(dir) = exe.parent() {
            let portable = dir.join("models");
            if portable.is_dir() {
                return portable;
            }
        }
    }
    PathBuf::from(DEFAULT_COMFY_MODELS_ROOT)
}

/// Resolve Qwen tokenizer directory (`vocab.json` + `merges.txt`):
/// 1. `H3_TOKENIZER_DIR` env var (if set and non-empty)
/// 2. `<exe_dir>\models\tokenizer` (if `vocab.json` exists)
/// 3. `<models_root>\tokenizer` (if `vocab.json` exists)
/// 4. Legacy workstation default (`DEFAULT_TOKENIZER_DIR`)
pub fn resolve_tokenizer_dir() -> PathBuf {
    if let Ok(env_dir) = std::env::var("H3_TOKENIZER_DIR") {
        let trimmed = env_dir.trim();
        if !trimmed.is_empty() {
            return PathBuf::from(trimmed);
        }
    }
    if let Ok(exe) = std::env::current_exe() {
        if let Some(dir) = exe.parent() {
            let p = dir.join("models").join("tokenizer");
            if p.join("vocab.json").is_file() {
                return p;
            }
        }
    }
    let models_root = resolve_models_root();
    let mr = models_root.join("tokenizer");
    if mr.join("vocab.json").is_file() {
        return mr;
    }
    if let Some(parent) = models_root.parent() {
        let comfy_tok = parent.join("comfy").join("text_encoders").join("qwen25_tokenizer");
        if comfy_tok.join("vocab.json").is_file() {
            return comfy_tok;
        }
    }
    PathBuf::from(DEFAULT_TOKENIZER_DIR)
}

/// "H3 Express Sigmas, 3 calls" (ManualSigmas + euler): shift 12 turbo schedule in 3 model calls.
pub const EXPRESS3_SIGMAS: [f64; 4] = [1.0, 0.96, 0.706, 0.0];

pub fn parse_sigmas_str(s: &str) -> Result<Vec<f64>, String> {
    let mut out = Vec::new();
    for part in s.split(|c: char| c == ',' || c.is_whitespace()) {
        let p = part.trim();
        if p.is_empty() {
            continue;
        }
        let v: f64 = p
            .parse()
            .map_err(|_| format!("invalid sigma value '{}' in '{}'", p, s))?;
        out.push(v);
    }
    if out.len() < 2 {
        return Err(format!("manual sigmas needs at least 2 values, got '{}'", s));
    }
    Ok(out)
}

const CANVAS_MULTIPLE: usize = 32;
const BASE_SHORT_EDGE: f64 = 768.0;
const MAX_PIXELS: f64 = 768.0 * 1344.0;
const REF_IMAGE_SHORT_EDGE: f64 = 2048.0;

pub fn align_frame_count(n: usize) -> usize {
    let mut f = n.max(5);
    while f % 17 != 5 {
        f += 1;
    }
    f
}

pub fn align_frame_count_down(n: usize) -> usize {
    if n < 5 {
        return 5;
    }
    let mut f = n;
    while f % 17 != 5 {
        f -= 1;
    }
    f
}

pub fn video_latent_t(frame_count: usize) -> usize {
    if frame_count <= 5 {
        2
    } else {
        ((frame_count - 5) / 17) * 5 + 2
    }
}

pub fn temporal_shape(length: usize, fps: usize) -> (usize, usize, usize) {
    let frame_count = align_frame_count(length);
    let duration = frame_count as f64 / fps as f64;
    let lat_t = video_latent_t(frame_count);
    let aud_t = (duration * 40.0).round() as usize;
    (frame_count, lat_t, aud_t)
}

pub fn adapt_canvas(width: usize, height: usize) -> (usize, usize) {
    let ratio = width as f64 / height as f64;
    let (mut nom_w, mut nom_h) = if ratio >= 1.0 {
        (BASE_SHORT_EDGE * ratio, BASE_SHORT_EDGE)
    } else {
        (BASE_SHORT_EDGE, BASE_SHORT_EDGE / ratio)
    };
    if nom_w * nom_h > MAX_PIXELS {
        let s = (MAX_PIXELS / (nom_w * nom_h)).sqrt();
        nom_w *= s;
        nom_h *= s;
    }
    let cw = CANVAS_MULTIPLE.max((nom_w / CANVAS_MULTIPLE as f64).round() as usize * CANVAS_MULTIPLE);
    let ch = CANVAS_MULTIPLE.max((nom_h / CANVAS_MULTIPLE as f64).round() as usize * CANVAS_MULTIPLE);
    (cw, ch)
}

pub fn resolve_model_path(spec: &str) -> String {
    let root = resolve_models_root();
    let dm = root.join("diffusion_models");
    match spec {
        "ref2va" | "r2v" => {
            let i8 = dm.join("minimax_h3_ref2va_pruned_int8_convrot.safetensors");
            let w6 = dm.join("minimax_h3_ref2va_pruned_w6a8.safetensors");
            if i8.is_file() || !w6.is_file() {
                i8.to_string_lossy().to_string()
            } else {
                w6.to_string_lossy().to_string()
            }
        }
        "ref2va-w6a8" | "r2v-w6a8" => dm
            .join("minimax_h3_ref2va_pruned_w6a8.safetensors")
            .to_string_lossy()
            .to_string(),
        "fl2va" | "i2v" | "t2va" => {
            let i8 = dm.join("minimax_h3_fl2va_pruned_int8_convrot.safetensors");
            let w6 = dm.join("minimax_h3_fl2va_pruned_w6a8.safetensors");
            if i8.is_file() || !w6.is_file() {
                i8.to_string_lossy().to_string()
            } else {
                w6.to_string_lossy().to_string()
            }
        }
        "fl2va-w6a8" | "i2v-w6a8" => dm
            .join("minimax_h3_fl2va_pruned_w6a8.safetensors")
            .to_string_lossy()
            .to_string(),
        other => {
            if Path::new(other).is_file() {
                other.to_string()
            } else {
                let candidate = dm.join(other);
                if candidate.is_file() {
                    candidate.to_string_lossy().to_string()
                } else {
                    other.to_string()
                }
            }
        }
    }
}

#[derive(Clone)]
pub struct ModelPaths {
    pub dit_path: String,
    pub qwen_path: String,
    pub video_vae_path: String,
    pub audio_vae_path: String,
    pub tokenizer_dir: String,
}

impl Default for ModelPaths {
    fn default() -> Self {
        let root = resolve_models_root();
        let te_dir = root.join("text_encoders");
        let qwen_awq = te_dir.join("qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors");
        let qwen_heretic = te_dir.join("qwen3vl_32b_heretic_minimax_h3_nvfp4.safetensors");
        let qwen_path = if qwen_awq.exists() {
            qwen_awq
        } else if qwen_heretic.exists() {
            qwen_heretic
        } else if let Ok(entries) = fs::read_dir(&te_dir) {
            entries
                .flatten()
                .map(|e| e.path())
                .find(|p| {
                    p.file_name()
                        .and_then(|s| s.to_str())
                        .map(|n| {
                            let l = n.to_ascii_lowercase();
                            l.starts_with("qwen3vl") && l.contains("minimax_h3") && l.ends_with(".safetensors")
                        })
                        .unwrap_or(false)
                })
                .unwrap_or(qwen_awq)
        } else {
            qwen_awq
        };
        Self {
            dit_path: resolve_model_path("ref2va"),
            qwen_path: qwen_path.to_string_lossy().to_string(),
            video_vae_path: root
                .join("vae")
                .join("minimax_h3_video_vae_fp16.safetensors")
                .to_string_lossy()
                .to_string(),
            audio_vae_path: root
                .join("vae")
                .join("minimax_h3_audio_vae_fp32.safetensors")
                .to_string_lossy()
                .to_string(),
            tokenizer_dir: resolve_tokenizer_dir().to_string_lossy().to_string(),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Fp8PvMode {
    /// Hybrid default: Step 0 (Dense coarse layout) uses INT8-QK + FP8-PV + PV-Skip; detail steps (2+) use exact BF16-PV (no PV-Skip).
    Step0Only,
    /// All steps use INT8-QK + FP8-PV (FP32 acc) + PV-Skip.
    All,
    /// All steps use exact INT8-QK + BF16-PV (highest fidelity).
    Off,
    /// All steps use SageAttention2++ FP8-QK + FP8-PV with FP16 TensorCore acc + 2-level FP32 acc (mma_fp8.mma_fp8, 2x+ faster Dense!).
    Fp8QkPv,
    /// Hybrid Dense HQ: Steps 0..N-2 use mma_fp8.mma_fp8 (fast), and the final detail step uses exact INT8-QK + BF16-PV (crisp edges!).
    Fp8QkPvDetailBf16,
}

/// Optional per-window overrides for Context Windows mode (`--cw-config <json>`).
#[derive(Clone, Default)]
pub struct CwWindowOverride {
    pub prompt: Option<String>,
    pub ref_images: Vec<String>,
    pub ref_videos: Vec<String>,
}

#[derive(Clone)]
pub struct CutRequest {
    pub id: String,
    pub prompt: String,
    pub negative_prompt: Option<String>,
    pub width: usize,
    pub height: usize,
    pub frames: usize,
    pub fps: usize,
    pub seed: u64,
    pub steps: usize,
    pub sampler: String,
    pub scheduler: String,
    /// Optional explicit ManualSigmas schedule (e.g. Express 3: [1.0, 0.96, 0.706, 0.0]).
    pub manual_sigmas: Option<Vec<f64>>,
    pub cfg: f32,
    pub shift_video: f64,
    pub shift_audio: f64,
    pub denoise: f64,
    pub visual_cond_noise_aug: f64, // ComfyUI VISUAL_COND_TIMESTEP = 0.999 (1.0 disables noise aug)
    /// Optional noise aug level specifically for RefImage (None = inherit `visual_cond_noise_aug`).
    pub ref_cond_noise_aug: Option<f64>,
    pub audio_cond_noise_aug: f64,  // ComfyUI AUDIO_COND_TIMESTEP = 1.0 (1.0 disables noise aug)
    pub ref_image_size: String, // "match" or "max"
    /// Spatial scale factor for Video-VAE encoding of `--ref-image` (default: 1.0 = native; 0.25..=1.0).
    /// Qwen3-VL vision input always keeps full `(tw, th)` resolution.
    pub ref_image_scale: f32,
    /// Experimental extra temporal RoPE gap added between Ref blocks and Keyframe/Audio/Video (default: 0.0; 0.0..=64.0).
    pub ref_rope_t_gap: f64,
    pub is_fl2va_mode: bool,    // if true and no refs, first/last keyframes also enter Qwen as <Picture 1>/<Picture 2>
    /// If true, abort before GPU init / weight load when Ref2VA is invoked with 0 visual anchors
    /// (or FL2VA is paired with ref_images/ref_videos/ref2v_turbo). Also via H3_STRICT_REF_GUARD=1.
    pub strict_ref_guard: bool,
    // User's 4 Ref2VA inputs:
    pub ref_videos: Vec<String>,              // up to 3 gray previz videos (24fps, 17k+5, <= 140/141 frames)
    pub ref_video_audios: Vec<(usize, String)>, // (1-based ref_video index, audio path)
    pub ref_images: Vec<String>,              // up to 9 images (character full/face, room, start key)
    pub first_key: Option<String>,            // frame 0 anchor (AddGuide)
    pub last_key: Option<String>,             // optional frame -1 anchor (AddGuide)
    pub guide_keys: Vec<(isize, String)>,     // repeatable arbitrary (frame_idx, path) keyframes (AddGuide; negative resolves from end)
    pub guide_video: Option<String>,          // optional continuation anchor video (tail N frames + matching audio at frame 0)
    pub guide_video_frames: usize,            // number of tail frames from guide_video (default 22 = 17*1+5)
    pub context_windows: bool,                // enable optional clean-room sliding-window long-clip generation
    pub cw_length: usize,                     // window pixel length aligned to 17k+5 (default 209)
    pub cw_overlap: usize,                    // overlap pixel frames aligned to 17k+5 (default 39)
    pub cw_carry_frames: usize,               // carried anchor frames during sequential phase (default 22)
    pub cw_seq_steps: Option<usize>,          // optional sequential step count (None = auto from total_steps)
    pub cw_prompts: Vec<String>,              // optional per-window prompts (empty = share `prompt`)
    pub cw_windows: Vec<CwWindowOverride>,    // optional per-window prompt/ref_images/ref_videos (--cw-config)
    pub dialogue_wav: Option<String>,         // dialogue audio anchored at frame 0 (AddGuide)
    pub lock_audio_wav: Option<String>,       // locked target audio latent (EP07H3LockAudio: noise_mask=0, t_a=1.0)
    pub ref_audios: Vec<String>,              // optional standalone reference audio (up to 3)
    pub silence: bool,                        // non-dialogue cut -> anchor silence at frame 0 so mouth stays closed!
    // Attention & output controls:
    pub use_sparse_attn: bool,
    pub sparse_tau: f32,
    pub dense_head_blocks: usize,
    /// Run step 0 (sigma=1.0) with dense INT8 SageAttention and later steps sparse (matching start_percent=0.1).
    pub dense_first_step: bool,
    /// FP8 (E4M3) PV TensorCore mode (default: Fp8QkPvDetailBf16 = FP8++ early steps + exact INT8-QK/BF16-PV final step).
    pub fp8_pv_mode: Fp8PvMode,
    /// SpargeAttn dynamic PV-Skip threshold in log2 softmax space (default: -1000.0 disabled; e.g. -10.0 enables for INT8-QK/FP8-PV).
    pub pv_skip_log2: f32,
    /// Option 3A Previz Temporal-Band half-width in seconds (default: 0.0 disabled for Dense; e.g. 2.0 for sparse steps).
    pub previz_band_sec: f32,
    /// Spatial scale factor for `--ref-video` previz encoding (default: 0.5 = half W/H for ~2.5x faster DiT while keeping all frames; 1.0 = native).
    pub previz_scale: f32,
    /// W8A8 CUTLASS INT8 Video VAE ViT3D decoder acceleration (default: true = ~2x faster, PSNR 51.78 dB; `--no-video-vae-int8` forces exact FP16).
    pub video_vae_int8: bool,
    /// Use ComfyUI/PyTorch-exact CPU MT19937 RNG (`TorchCpuRng`) for initial Gaussian noise (default: true).
    pub use_torch_rng: bool,
    /// Optional disk cache directory for Phase 1 conditioning (PreparedCut + per-asset media latents).
    pub cond_cache_dir: Option<String>,
    pub out_prefix: String,
    pub export_preview: bool,
    /// Skip Phase 3 Audio VAE decode, .wav export, and FFmpeg AAC audio muxing (video-only MP4 output).
    pub video_only: bool,
    /// Optional native QC contact-sheet output path (".png"/".jpg"/".webp", or "auto" -> "<out_prefix>_qc_sheet.jpg").
    pub qc_sheet_path: Option<String>,
    pub qc_grid: (usize, usize),
    pub qc_tile_width: usize,
    pub qc_labels: bool,
    // Verification / debugging hooks:
    pub init_noise_v_path: Option<String>,
    pub init_noise_a_path: Option<String>,
    pub dump_latent_dir: Option<String>,
    pub skip_decode: bool,
}

impl CutRequest {
    pub fn apply_preset(&mut self, preset: &str) -> Result<(), String> {
        match preset.to_ascii_lowercase().as_str() {
            "express3" | "e3" | "express" => {
                self.manual_sigmas = Some(EXPRESS3_SIGMAS.to_vec());
                self.steps = 3;
                self.sampler = "euler".to_string();
                self.scheduler = "manual".to_string();
                self.cfg = 1.0;
                self.shift_video = 12.0;
                self.shift_audio = 3.0;
                Ok(())
            }
            "turbo4" | "4" => {
                self.manual_sigmas = None;
                self.steps = 4;
                self.sampler = "res_multistep".to_string();
                self.scheduler = "simple".to_string();
                self.cfg = 1.0;
                Ok(())
            }
            "turbo8" | "8" => {
                self.manual_sigmas = None;
                self.steps = 8;
                self.sampler = "res_multistep".to_string();
                self.scheduler = "simple".to_string();
                self.cfg = 1.0;
                Ok(())
            }
            other => Err(format!(
                "unknown preset '{}' (supported: express3, turbo4, turbo8)",
                other
            )),
        }
    }
}

impl Default for CutRequest {
    fn default() -> Self {
        Self {
            id: "cut_001".to_string(),
            prompt: String::new(),
            negative_prompt: None,
            width: 1280,
            height: 704,
            frames: 124,
            fps: 24,
            seed: 42,
            // Default: Express 3-step (ManualSigmas [1.0, 0.96, 0.706, 0.0] + euler)
            steps: 3,
            sampler: "euler".to_string(),
            scheduler: "manual".to_string(),
            manual_sigmas: Some(EXPRESS3_SIGMAS.to_vec()),
            cfg: 1.0,
            shift_video: 12.0,
            shift_audio: 3.0,
            denoise: 1.0,
            visual_cond_noise_aug: VISUAL_COND_TIMESTEP,
            ref_cond_noise_aug: None,
            audio_cond_noise_aug: AUDIO_COND_TIMESTEP,
            ref_image_size: "match".to_string(),
            ref_image_scale: 1.0,
            ref_rope_t_gap: 0.0,
            is_fl2va_mode: false,
            strict_ref_guard: env_flag_enabled("H3_STRICT_REF_GUARD"),
            ref_videos: Vec::new(),
            ref_video_audios: Vec::new(),
            ref_images: Vec::new(),
            first_key: None,
            last_key: None,
            guide_keys: Vec::new(),
            guide_video: None,
            guide_video_frames: context_window::DEFAULT_CW_CARRY,
            context_windows: false,
            cw_length: context_window::DEFAULT_CW_LENGTH,
            cw_overlap: context_window::DEFAULT_CW_OVERLAP,
            cw_carry_frames: context_window::DEFAULT_CW_CARRY,
            cw_seq_steps: None,
            cw_prompts: Vec::new(),
            cw_windows: Vec::new(),
            dialogue_wav: None,
            lock_audio_wav: None,
            ref_audios: Vec::new(),
            silence: false,
            // Default: Preset B (Quality-first production: --dense-fp8-hq --previz-scale 0.5 --video-vae-int8)
            use_sparse_attn: true,
            sparse_tau: 0.0,
            dense_head_blocks: 32,
            dense_first_step: true,
            fp8_pv_mode: Fp8PvMode::Fp8QkPvDetailBf16,
            pv_skip_log2: -1000.0,
            previz_band_sec: 0.0,
            previz_scale: 0.5,
            video_vae_int8: true,
            use_torch_rng: true,
            cond_cache_dir: std::env::var("H3_COND_CACHE_DIR")
                .ok()
                .filter(|s| !s.trim().is_empty()),
            out_prefix: "output/h3_cut".to_string(),
            export_preview: true,
            video_only: false,
            qc_sheet_path: None,
            qc_grid: (4, 2),
            qc_tile_width: 0,
            qc_labels: true,
            init_noise_v_path: None,
            init_noise_a_path: None,
            dump_latent_dir: None,
            skip_decode: false,
        }
    }
}

/// Prepared conditioning payload in CPU RAM (zero disk I/O between phases!).
struct PreparedCut {
    req: CutRequest,
    frame_count: usize,
    latent_t: usize,
    lat_h: usize,
    lat_w: usize,
    audio_t: usize,
    /// Qwen3-VL layer-50 BF16 bytes [text_len * 5120 * 2]
    qwen_pos_bf16: Vec<u8>,
    text_len_pos: usize,
    tags_pos: Vec<i32>,
    /// Optional per-window Qwen3-VL embeddings when `context_windows` is active
    window_qwen_pos: Vec<(Vec<u8>, usize, Vec<i32>)>,
    /// Optional per-window DiT RefBlocks when `--cw-config` specifies per-window ref_images/ref_videos
    window_refs: Vec<Vec<RefBlock>>,
    /// Optional negative prompt conditioning when cfg > 1.0
    qwen_neg_bf16: Option<Vec<u8>>,
    text_len_neg: usize,
    tags_neg: Vec<i32>,
    keyframes: Vec<KeyframeCond>,
    refs: Vec<RefBlock>,
    cond_video_rows: Vec<f32>,
    cond_audio_rows: Vec<f32>,
    locked_audio_latent: Option<Vec<f32>>,
}

struct SampledCut {
    req: CutRequest,
    frame_count: usize,
    latent_t: usize,
    lat_h: usize,
    lat_w: usize,
    audio_t: usize,
    video_latent: Vec<f32>, // [24, latent_t, lat_h, lat_w]
    audio_latent: Vec<f32>, // [32, 2, audio_t] (unscaled, ready for AudioVae::decode)
}

#[derive(Default)]
struct ConditionCache {
    /// Cached encoded ref images: key = (path, qwen_w, qwen_h, vae_w, vae_h) -> (latent [24,1,lh,lw], rgb_hwc)
    ref_images: HashMap<(String, usize, usize, usize, usize), (Vec<f32>, Vec<f32>)>,
    /// Cached encoded keyframe images: key = (path, target_w, target_h, cover_crop) -> (latent [24,1,lh,lw], rgb_hwc)
    keyframes: HashMap<(String, usize, usize, bool), (Vec<f32>, Vec<f32>)>,
    /// Cached encoded silence audio latent: key = audio_t -> [32, 2, audio_t]
    silence_audio: HashMap<usize, Vec<f32>>,
}

// ============================================================================
// Native inter-cut chaining (`cut:<id>:<selector>`) + Topological Wave Planner
// ============================================================================

#[derive(Debug, Clone, PartialEq)]
pub enum ChainSelector {
    First,
    Last,
    Frame(isize),
    Sec(f64),
    Master,
}

#[derive(Debug, Clone, PartialEq)]
pub struct ChainRef {
    pub cut_id: String,
    pub selector: ChainSelector,
}

#[derive(Clone)]
pub struct ChainedFrame {
    pub rgb_hwc: Vec<f32>, // [H, W, 3] in [0.0, 1.0]
    pub width: usize,
    pub height: usize,
    pub sha256_hex: String, // deterministic SHA-256 hex for cond_cache
}

#[derive(Debug, Clone)]
pub struct ChainExtractGroup {
    pub frame_idx: usize,
    /// Virtual `cut:...` keys mapped to this `(cut_idx, frame_idx)` and the last wave that reads each key.
    pub aliases: Vec<(String, usize)>,
}

#[derive(Default)]
pub struct ChainedFrameStore {
    frames: HashMap<String, Arc<ChainedFrame>>,
    hashes: HashMap<String, String>,
    last_use_wave: HashMap<String, usize>,
    master_paths: HashMap<String, String>,
}

impl ChainedFrameStore {
    pub fn register_frame(&mut self, group: &ChainExtractGroup, frame: ChainedFrame) {
        let shared = Arc::new(frame);
        for (ref_key, last_wave) in &group.aliases {
            self.frames.insert(ref_key.clone(), Arc::clone(&shared));
            self.hashes
                .insert(ref_key.clone(), shared.sha256_hex.clone());
            self.last_use_wave.insert(ref_key.clone(), *last_wave);
        }
    }

    pub fn register_master(&mut self, cut_id: &str, master_path: String) {
        self.master_paths.insert(cut_id.to_string(), master_path);
    }

    pub fn get_frame(&self, ref_key: &str) -> Option<&ChainedFrame> {
        self.frames.get(ref_key).map(|a| a.as_ref())
    }

    pub fn get_master(&self, cut_id: &str) -> Result<String, String> {
        self.master_paths
            .get(cut_id)
            .cloned()
            .ok_or_else(|| format!("missing master video path for chained cut '{}'", cut_id))
    }

    pub fn hashes(&self) -> &HashMap<String, String> {
        &self.hashes
    }

    /// Free in-memory frames that are no longer needed by any wave after `completed_wave`.
    pub fn gc_after_wave(&mut self, completed_wave: usize) {
        let drop_keys: Vec<String> = self
            .last_use_wave
            .iter()
            .filter_map(|(k, &w)| if w <= completed_wave { Some(k.clone()) } else { None })
            .collect();
        for k in drop_keys {
            self.frames.remove(&k);
            self.hashes.remove(&k);
            self.last_use_wave.remove(&k);
        }
    }
}

#[derive(Debug, Clone)]
pub struct ManifestWavePlan {
    pub waves: Vec<Vec<usize>>,
    pub cut_wave: Vec<usize>,
    pub extract_plan: HashMap<usize, Vec<ChainExtractGroup>>,
}

/// Parse an optional virtual cut reference `cut:<id>:<selector>`.
/// Returns `Ok(None)` for normal filesystem paths (including Windows drive paths like `C:\...`).
pub fn parse_cut_ref(raw: &str) -> Result<Option<ChainRef>, String> {
    let Some(rest) = raw.strip_prefix("cut:") else {
        return Ok(None);
    };
    let Some((cut_id, sel_str)) = rest.split_once(':') else {
        return Err(format!(
            "invalid cut reference '{}' (expected cut:<id>:<selector>)",
            raw
        ));
    };
    if cut_id.is_empty() || sel_str.is_empty() {
        return Err(format!(
            "invalid cut reference '{}' (empty cut id or selector)",
            raw
        ));
    }
    let selector = match sel_str {
        "last" => ChainSelector::Last,
        "first" => ChainSelector::First,
        "master" => ChainSelector::Master,
        s if s.starts_with("frame:") => {
            let num_str = &s["frame:".len()..];
            let idx = num_str.parse::<isize>().map_err(|_| {
                format!(
                    "invalid frame index '{}' in cut reference '{}'",
                    num_str, raw
                )
            })?;
            ChainSelector::Frame(idx)
        }
        s if s.starts_with("sec:") => {
            let num_str = &s["sec:".len()..];
            let sec = num_str.parse::<f64>().map_err(|_| {
                format!("invalid seconds '{}' in cut reference '{}'", num_str, raw)
            })?;
            if !sec.is_finite() || sec < 0.0 {
                return Err(format!(
                    "invalid seconds '{}' in cut reference '{}' (must be finite and >= 0)",
                    num_str, raw
                ));
            }
            ChainSelector::Sec(sec)
        }
        other => {
            return Err(format!(
                "unknown selector '{}' in cut reference '{}' (supported: first, last, frame:<n>, sec:<t>, master)",
                other, raw
            ));
        }
    };
    Ok(Some(ChainRef {
        cut_id: cut_id.to_string(),
        selector,
    }))
}

fn resolve_chain_frame_idx(
    sel: &ChainSelector,
    target_cut: &CutRequest,
    raw_ref: &str,
) -> Result<usize, String> {
    let aligned_t = align_frame_count(target_cut.frames);
    match sel {
        ChainSelector::First => Ok(0),
        ChainSelector::Last => Ok(aligned_t.saturating_sub(1)),
        ChainSelector::Frame(k) => resolve_guide_frame_idx(*k, aligned_t).map_err(|_| {
            format!(
                "cut reference '{}' frame index {} is outside target cut '{}' ({} aligned frames)",
                raw_ref, k, target_cut.id, aligned_t
            )
        }),
        ChainSelector::Sec(s) => {
            let fps = target_cut.fps.max(1) as f64;
            let max_sec = aligned_t as f64 / fps;
            if !s.is_finite() || *s < 0.0 || *s > max_sec + 1e-6 {
                return Err(format!(
                    "cut reference '{}' timestamp {:.3}s exceeds target cut '{}' duration {:.3}s ({}f @ {}fps)",
                    raw_ref,
                    s,
                    target_cut.id,
                    max_sec,
                    aligned_t,
                    target_cut.fps.max(1)
                ));
            }
            let idx = (s * fps).round() as isize;
            let clamped = idx.clamp(0, (aligned_t as isize) - 1) as usize;
            Ok(clamped)
        }
        ChainSelector::Master => Err(format!(
            "internal: expected frame selector, got ':master' in '{}'",
            raw_ref
        )),
    }
}

/// Extract a single frame `[frame_idx]` from frame-major planar `[T, 3, H, W]` f32 video into
/// interleaved `[H, W, 3]` f32 in `[0.0, 1.0]` with a deterministic SHA-256 fingerprint.
pub fn extract_frame_chw_to_hwc(
    vid_tchw: &[f32],
    frame_idx: usize,
    h: usize,
    w: usize,
) -> ChainedFrame {
    let hw = h * w;
    let base = frame_idx * 3 * hw;
    let mut rgb_hwc = vec![0.0f32; hw * 3];
    for p in 0..hw {
        rgb_hwc[p * 3] = vid_tchw[base + p].clamp(0.0, 1.0);
        rgb_hwc[p * 3 + 1] = vid_tchw[base + hw + p].clamp(0.0, 1.0);
        rgb_hwc[p * 3 + 2] = vid_tchw[base + 2 * hw + p].clamp(0.0, 1.0);
    }
    let mut sha = cond_cache::Sha256::new();
    let bytes = unsafe {
        std::slice::from_raw_parts(rgb_hwc.as_ptr() as *const u8, rgb_hwc.len() * 4)
    };
    sha.update(bytes);
    ChainedFrame {
        rgb_hwc,
        width: w,
        height: h,
        sha256_hex: sha.finalize_hex(),
    }
}

#[derive(Copy, Clone, PartialEq, Eq)]
enum ChainFieldKind {
    Image,
    Video,
}

/// Pre-flight DAG validator and Kahn topological wave planner.
/// Runs before `GpuContext::create` for instant fail-fast validation (< 1 ms).
pub fn plan_manifest_waves(cuts: &[CutRequest]) -> Result<ManifestWavePlan, String> {
    let n = cuts.len();
    let mut id_to_idx: HashMap<&str, usize> = HashMap::with_capacity(n);
    let mut first_dup_id: Option<&str> = None;
    for (i, c) in cuts.iter().enumerate() {
        if id_to_idx.contains_key(c.id.as_str()) {
            if first_dup_id.is_none() {
                first_dup_id = Some(c.id.as_str());
            }
        } else {
            id_to_idx.insert(c.id.as_str(), i);
        }
    }

    let mut adj: Vec<Vec<usize>> = vec![Vec::new(); n];
    let mut deps_of: Vec<Vec<usize>> = vec![Vec::new(); n];
    let mut in_degree: Vec<usize> = vec![0; n];
    let mut seen_edges: HashSet<(usize, usize)> = HashSet::new();
    let mut raw_extracts: Vec<(usize, usize, String, usize)> = Vec::new();
    let mut has_any_chain_ref = false;

    for (i, c) in cuts.iter().enumerate() {
        let mut fields: Vec<(&str, ChainFieldKind, &str)> = Vec::new();
        if let Some(ref p) = c.first_key {
            fields.push(("first_key", ChainFieldKind::Image, p.as_str()));
        }
        if let Some(ref p) = c.last_key {
            fields.push(("last_key", ChainFieldKind::Image, p.as_str()));
        }
        for (_, p) in &c.guide_keys {
            fields.push(("guide_keys", ChainFieldKind::Image, p.as_str()));
        }
        for p in &c.ref_images {
            fields.push(("ref_images", ChainFieldKind::Image, p.as_str()));
        }
        if let Some(ref p) = c.guide_video {
            fields.push(("guide_video", ChainFieldKind::Video, p.as_str()));
        }
        for p in &c.ref_videos {
            fields.push(("ref_videos", ChainFieldKind::Video, p.as_str()));
        }

        for (field_name, field_kind, raw_path) in fields {
            if raw_path.starts_with("cut:") {
                has_any_chain_ref = true;
                if let Some(dup) = first_dup_id {
                    return Err(format!("duplicate cut id '{}' in manifest", dup));
                }
            }
            let Some(cref) = parse_cut_ref(raw_path)? else {
                continue;
            };
            match (field_kind, &cref.selector) {
                (ChainFieldKind::Image, ChainSelector::Master) => {
                    return Err(format!(
                        "cut '{}': selector ':master' is only valid in guide_video/ref_videos, not in {} ('{}')",
                        c.id, field_name, raw_path
                    ));
                }
                (ChainFieldKind::Video, sel) if *sel != ChainSelector::Master => {
                    return Err(format!(
                        "cut '{}': frame selector in '{}' is only valid in first_key/last_key/guide_keys/ref_images, not in {} (use ':master')",
                        c.id, raw_path, field_name
                    ));
                }
                _ => {}
            }

            let Some(&target_idx) = id_to_idx.get(cref.cut_id.as_str()) else {
                return Err(format!(
                    "cut '{}': unknown cut id '{}' in '{}'",
                    c.id, cref.cut_id, raw_path
                ));
            };
            if target_idx == i {
                return Err(format!(
                    "cut '{}': self-reference '{}' is not allowed",
                    c.id, raw_path
                ));
            }
            if cuts[target_idx].skip_decode {
                return Err(format!(
                    "cut '{}': cannot reference '{}' because target cut '{}' has skip_decode=true",
                    c.id, raw_path, cuts[target_idx].id
                ));
            }

            if field_kind == ChainFieldKind::Image {
                let frame_idx = resolve_chain_frame_idx(&cref.selector, &cuts[target_idx], raw_path)?;
                raw_extracts.push((target_idx, frame_idx, raw_path.to_string(), i));
            }

            if seen_edges.insert((target_idx, i)) {
                adj[target_idx].push(i);
                deps_of[i].push(target_idx);
                in_degree[i] += 1;
            }
        }
    }

    if !has_any_chain_ref {
        let wave0: Vec<usize> = (0..n).collect();
        let waves = if n == 0 { Vec::new() } else { vec![wave0] };
        return Ok(ManifestWavePlan {
            waves,
            cut_wave: vec![0; n],
            extract_plan: HashMap::new(),
        });
    }

    // Kahn's topological wave grouping (preserving manifest index order within every wave)
    let mut waves: Vec<Vec<usize>> = Vec::new();
    let mut cut_wave: Vec<usize> = vec![0; n];
    let mut current_wave: Vec<usize> = (0..n).filter(|&i| in_degree[i] == 0).collect();
    let mut scheduled = 0usize;

    while !current_wave.is_empty() {
        let w_idx = waves.len();
        let mut next_wave: Vec<usize> = Vec::new();
        for &u in &current_wave {
            cut_wave[u] = w_idx;
            scheduled += 1;
            for &v in &adj[u] {
                in_degree[v] -= 1;
                if in_degree[v] == 0 {
                    next_wave.push(v);
                }
            }
        }
        waves.push(current_wave);
        next_wave.sort_unstable();
        current_wave = next_wave;
    }

    if scheduled < n {
        // Find exact dependency cycle via DFS on unscheduled nodes for an actionable error message
        for d in &mut deps_of {
            d.sort_unstable();
        }
        let mut state = vec![0u8; n]; // 0=unvisited, 1=visiting, 2=done
        let mut stack: Vec<usize> = Vec::new();

        fn find_cycle(
            u: usize,
            deps_of: &[Vec<usize>],
            in_degree: &[usize],
            state: &mut [u8],
            stack: &mut Vec<usize>,
        ) -> Option<Vec<usize>> {
            state[u] = 1;
            stack.push(u);
            for &v in &deps_of[u] {
                if in_degree[v] == 0 {
                    continue;
                }
                if state[v] == 1 {
                    let pos = stack.iter().position(|&x| x == v).unwrap();
                    let mut cyc = stack[pos..].to_vec();
                    cyc.push(v);
                    return Some(cyc);
                }
                if state[v] == 0 {
                    if let Some(cyc) = find_cycle(v, deps_of, in_degree, state, stack) {
                        return Some(cyc);
                    }
                }
            }
            stack.pop();
            state[u] = 2;
            None
        }

        let mut cycle_str = String::new();
        for i in 0..n {
            if in_degree[i] > 0 && state[i] == 0 {
                if let Some(cyc) = find_cycle(i, &deps_of, &in_degree, &mut state, &mut stack) {
                    let names: Vec<&str> = cyc.iter().map(|&idx| cuts[idx].id.as_str()).collect();
                    cycle_str = names.join(" -> ");
                    break;
                }
            }
        }
        return Err(format!("Manifest cut dependency cycle detected: {}", cycle_str));
    }

    // Group frame extraction requests by (target_idx, frame_idx) and track max consumer wave for GC
    let mut grouped: BTreeMap<usize, BTreeMap<usize, BTreeMap<String, usize>>> = BTreeMap::new();
    for (target_idx, frame_idx, ref_key, consumer_idx) in raw_extracts {
        let consumer_wave = cut_wave[consumer_idx];
        let entry = grouped
            .entry(target_idx)
            .or_default()
            .entry(frame_idx)
            .or_default()
            .entry(ref_key)
            .or_insert(0);
        if consumer_wave > *entry {
            *entry = consumer_wave;
        }
    }

    let mut extract_plan: HashMap<usize, Vec<ChainExtractGroup>> = HashMap::new();
    for (target_idx, by_frame) in grouped {
        let mut groups = Vec::with_capacity(by_frame.len());
        for (frame_idx, aliases_map) in by_frame {
            let aliases: Vec<(String, usize)> = aliases_map.into_iter().collect();
            groups.push(ChainExtractGroup { frame_idx, aliases });
        }
        extract_plan.insert(target_idx, groups);
    }

    Ok(ManifestWavePlan {
        waves,
        cut_wave,
        extract_plan,
    })
}

/// Materialize `CutRequest`s for one wave: replace `cut:<id>:master` in video fields with
/// the finalized master MP4 path while preserving virtual `cut:...` image refs for in-RAM lookup.
fn materialize_wave_cuts(
    cuts: &[CutRequest],
    wave_indices: &[usize],
    chain_store: &ChainedFrameStore,
) -> Result<Vec<CutRequest>, String> {
    let mut out = Vec::with_capacity(wave_indices.len());
    for &idx in wave_indices {
        let mut c = cuts[idx].clone();
        if let Some(ref gv) = c.guide_video {
            if let Some(cref) = parse_cut_ref(gv)? {
                if cref.selector != ChainSelector::Master {
                    return Err(format!(
                        "cut '{}': guide_video only accepts ':master' selector, got '{}'",
                        c.id, gv
                    ));
                }
                c.guide_video = Some(chain_store.get_master(&cref.cut_id)?);
            }
        }
        for rv in &mut c.ref_videos {
            if let Some(cref) = parse_cut_ref(rv)? {
                if cref.selector != ChainSelector::Master {
                    return Err(format!(
                        "cut '{}': ref_videos only accepts ':master' selector, got '{}'",
                        c.id, rv
                    ));
                }
                *rv = chain_store.get_master(&cref.cut_id)?;
            }
        }
        out.push(c);
    }
    Ok(out)
}

fn read_f32_bin(path: &str) -> Result<Vec<f32>, String> {
    let bytes = fs::read(path).map_err(|e| format!("read {}: {}", path, e))?;
    if bytes.len() % 4 != 0 {
        return Err(format!("{} byte len not multiple of 4", path));
    }
    let mut out = vec![0.0f32; bytes.len() / 4];
    unsafe {
        std::ptr::copy_nonoverlapping(bytes.as_ptr(), out.as_mut_ptr() as *mut u8, bytes.len());
    }
    Ok(out)
}

fn write_f32_bin(path: &Path, data: &[f32]) -> Result<(), String> {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent).map_err(|e| format!("mkdir {:?}: {}", parent, e))?;
    }
    let bytes = unsafe { std::slice::from_raw_parts(data.as_ptr() as *const u8, data.len() * 4) };
    fs::write(path, bytes).map_err(|e| format!("write {:?}: {}", path, e))
}

fn resolve_guide_frame_idx(frame_idx: isize, frame_count: usize) -> Result<usize, String> {
    let resolved = if frame_idx >= 0 {
        frame_idx
    } else {
        frame_count as isize + frame_idx
    };
    if resolved < 0 || resolved >= frame_count as isize {
        return Err(format!(
            "--guide-key frame_idx {} is outside the video's {} frames",
            frame_idx, frame_count
        ));
    }
    Ok(resolved as usize)
}

fn apply_cond_noise_aug(rows: &mut [f32], aug: f64, seed: u64) {
    if aug < 1.0 && !rows.is_empty() {
        let mut rng = TorchCpuRng::new(seed);
        let noise = rng.randn_vec(rows.len());
        let a = aug as f32;
        let b = (1.0 - aug) as f32;
        for (r, &n) in rows.iter_mut().zip(noise.iter()) {
            *r = a * *r + b * n;
        }
    }
}

fn env_flag_enabled(name: &str) -> bool {
    std::env::var(name)
        .ok()
        .map(|raw| {
            matches!(
                raw.trim().to_ascii_lowercase().as_str(),
                "1" | "true" | "yes" | "on"
            )
        })
        .unwrap_or(false)
}

/// Pre-flight check preventing accidental out-of-distribution pure-T2V runs on Ref2VA
/// (0 visual refs and 0 visual keyframes, even when `--silence` / audio-only keyframes are set)
/// as well as FL2VA + Ref2VA-input/LoRA mismatches.
pub fn check_ref2va_visual_guard(
    models: &ModelPaths,
    loras: &[LoraSpec],
    req: &CutRequest,
    strict: bool,
) -> Result<(), String> {
    let dit_low = Path::new(&models.dit_path)
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("")
        .to_ascii_lowercase();
    let is_fl2va_model = dit_low.contains("fl2v");
    let is_ref2va_model = dit_low.contains("ref2v") || dit_low.contains("r2v") || !is_fl2va_model;
    let has_ref2v_turbo = loras.iter().any(|l| {
        let n = Path::new(&l.path)
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("")
            .to_ascii_lowercase();
        n.contains("ref2v") && n.contains("turbo")
    });
    let has_cw_visual_ref = req.context_windows
        && req
            .cw_windows
            .iter()
            .any(|w| !w.ref_images.is_empty() || !w.ref_videos.is_empty());
    let has_visual_ref =
        !req.ref_images.is_empty() || !req.ref_videos.is_empty() || has_cw_visual_ref;
    let has_visual_key = req.first_key.is_some()
        || req.last_key.is_some()
        || !req.guide_keys.is_empty()
        || req.guide_video.is_some();

    if is_ref2va_model && !has_visual_ref && !has_visual_key {
        let fl2va_installed = Path::new(&resolve_model_path("fl2va")).is_file();
        let fl2va_hint = if fl2va_installed {
            " (installed locally)"
        } else {
            " (not installed; run setup_h3rust.bat --with-fl2va)"
        };
        let turbo_tag = if has_ref2v_turbo {
            " + ref2v_turbo LoRA"
        } else {
            ""
        };
        let msg = format!(
            "[WARN][{}] Ref2VA model{} invoked with 0 visual refs and 0 keyframes (pure T2V). \
             This is out-of-distribution for ref2va{} and may produce top-edge band/grid or vertical streak artifacts. \
             Recommended: pass --first-key / --guide-key / --ref-image, or switch to --model fl2va{}.",
            req.id, turbo_tag, turbo_tag, fl2va_hint
        );
        if strict {
            return Err(format!("{} (blocked by --strict-ref-guard)", msg));
        }
        eprintln!("{}", msg);
        return Ok(());
    }

    if is_ref2va_model && !has_visual_ref && has_visual_key && !req.is_fl2va_mode {
        eprintln!(
            "[NOTE][{}] Ref2VA invoked with visual keyframe(s) and 0 refs without --fl2va-mode: \
             keyframe(s) will condition Video VAE (CondVideo) only, not Qwen3-VL <Picture 1>. \
             Add --fl2va-mode or --ref-image if you also want VLM visual conditioning.",
            req.id
        );
        return Ok(());
    }

    if is_fl2va_model && (has_visual_ref || has_ref2v_turbo) {
        let mut reasons = Vec::new();
        if has_visual_ref {
            reasons.push("visual refs (--ref-image/--ref-video)");
        }
        if has_ref2v_turbo {
            reasons.push("ref2v_turbo LoRA");
        }
        let msg = format!(
            "[WARN][{}] FL2VA model invoked with {} which targets Ref2VA weights. \
             Recommended: switch to --model ref2va or remove incompatible Ref2VA inputs/LoRA.",
            req.id,
            reasons.join(" and ")
        );
        if strict {
            return Err(format!("{} (blocked by --strict-ref-guard)", msg));
        }
        eprintln!("{}", msg);
    }

    Ok(())
}

fn validate_cut(req: &CutRequest) -> Result<(), String> {
    if req.width % 32 != 0 || req.height % 32 != 0 {
        return Err(format!(
            "Resolution {}x{} must be a multiple of 32",
            req.width, req.height
        ));
    }
    if req.ref_videos.len() > 3 {
        return Err(format!(
            "Too many ref_videos ({} > max 3)",
            req.ref_videos.len()
        ));
    }
    if req.ref_images.len() > 9 {
        return Err(format!(
            "Too many ref_images ({} > max 9)",
            req.ref_images.len()
        ));
    }
    if req.ref_audios.len() > 3 {
        return Err(format!(
            "Too many ref_audios ({} > max 3)",
            req.ref_audios.len()
        ));
    }
    if req.lock_audio_wav.is_some() && (req.silence || req.dialogue_wav.is_some()) {
        return Err(
            "--lock-audio-wav cannot be combined with --silence or --dialogue-wav".to_string(),
        );
    }
    let frame_count = align_frame_count(req.frames);
    for &(f_idx, _) in &req.guide_keys {
        resolve_guide_frame_idx(f_idx, frame_count)?;
    }
    let (qc_cols, qc_rows) = req.qc_grid;
    if !(1..=12).contains(&qc_cols) || !(1..=12).contains(&qc_rows) || qc_cols * qc_rows > 64 {
        return Err(format!(
            "Invalid --qc-grid {}x{} (cols and rows must be 1..=12 and cols*rows <= 64)",
            qc_cols, qc_rows
        ));
    }
    if req.qc_tile_width != 0 && req.qc_tile_width < 64 {
        return Err(format!(
            "Invalid --qc-tile-width {} (must be 0 for auto or >= 64)",
            req.qc_tile_width
        ));
    }
    if let Some(ref qc_path) = req.qc_sheet_path {
        if qc_path.trim().is_empty() {
            return Err("--qc-sheet path cannot be empty".to_string());
        }
    }
    if !(0.25..=1.0).contains(&req.ref_image_scale) {
        return Err(format!(
            "--ref-image-scale {} is out of range (expected 0.25..=1.0)",
            req.ref_image_scale
        ));
    }
    if let Some(v) = req.ref_cond_noise_aug {
        if !(0.0..=1.0).contains(&v) {
            return Err(format!(
                "--ref-cond-noise-aug {} is out of range (expected 0.0..=1.0)",
                v
            ));
        }
    }
    if !(0.0..=64.0).contains(&req.ref_rope_t_gap) {
        return Err(format!(
            "--ref-rope-t-gap {} is out of range (expected 0.0..=64.0)",
            req.ref_rope_t_gap
        ));
    }
    Ok(())
}

fn resolve_qc_sheet_path(spec: &str, out_prefix: &str, cut_id: &str) -> PathBuf {
    let trimmed = spec.trim();
    if trimmed.eq_ignore_ascii_case("auto") {
        PathBuf::from(format!("{}_qc_sheet.jpg", out_prefix))
    } else {
        PathBuf::from(trimmed.replace("{id}", cut_id))
    }
}

fn append_id_before_ext(path: &str, cut_id: &str) -> String {
    let last_sep = path.rfind(['/', '\\']);
    let ext_dot = path
        .rfind('.')
        .filter(|&dot| last_sep.map_or(true, |sep| dot > sep + 1));
    match ext_dot {
        Some(dot) => format!("{}_{}{}", &path[..dot], cut_id, &path[dot..]),
        None => format!("{}_{}", path, cut_id),
    }
}

struct MediaPreparedCut {
    req: CutRequest,
    frame_count: usize,
    latent_t: usize,
    lat_h: usize,
    lat_w: usize,
    audio_t: usize,
    prompt_segments: Vec<PromptSegment>,
    window_prompt_segments: Vec<Vec<PromptSegment>>,
    window_refs: Vec<Vec<RefBlock>>,
    keyframes: Vec<KeyframeCond>,
    refs: Vec<RefBlock>,
    cond_video_rows: Vec<f32>,
    cond_audio_rows: Vec<f32>,
    locked_audio_latent: Option<Vec<f32>>,
}

/// Append 2-fps Qwen3-VL 2-frame `<Video N>` vision blocks for frame slice `[f_lo, f_hi)`
/// using window-local timestamps starting at `<0.0 seconds>`.
fn append_ref_video_qwen_segments(
    dst: &mut Vec<PromptSegment>,
    vid_idx: usize,
    frames_rgb: &[f32],
    cw: usize,
    ch: usize,
    fps: usize,
    f_lo: usize,
    f_hi: usize,
) {
    let frame_elems = cw * ch * 3;
    let step = (fps / 2).max(1);
    let mut sample_idx: Vec<usize> = (f_lo..f_hi).step_by(step).collect();
    if sample_idx.is_empty() {
        sample_idx.push(f_lo);
    }
    let mut timestamps: Vec<f64> = (0..sample_idx.len()).map(|i| i as f64 / 2.0).collect();
    if sample_idx.len() % 2 == 1 {
        sample_idx.push(*sample_idx.last().unwrap());
        timestamps.push(*timestamps.last().unwrap());
    }
    dst.push(PromptSegment::Text(format!("<Video {}>: ", vid_idx)));
    for pair in (0..sample_idx.len()).step_by(2) {
        let block_ts = (timestamps[pair] + timestamps[pair + 1]) / 2.0;
        dst.push(PromptSegment::Text(format!("<{:.1} seconds>", block_ts)));
        let f0 = sample_idx[pair];
        let f1 = sample_idx[pair + 1];
        let mut pair_rgb = Vec::with_capacity(frame_elems * 2);
        pair_rgb.extend_from_slice(&frames_rgb[f0 * frame_elems..(f0 + 1) * frame_elems]);
        pair_rgb.extend_from_slice(&frames_rgb[f1 * frame_elems..(f1 + 1) * frame_elems]);
        dst.push(PromptSegment::Vision(VisionBlockInput {
            frames_hwc: pair_rgb,
            num_frames: 2,
            height: ch,
            width: cw,
        }));
    }
}

fn push_prompt_seg(
    seg: PromptSegment,
    global_segs: &mut Vec<PromptSegment>,
    win_segs: &mut [Vec<PromptSegment>],
) {
    if win_segs.is_empty() {
        global_segs.push(seg);
    } else {
        for ws in win_segs.iter_mut() {
            ws.push(seg.clone());
        }
    }
}

/// Pre-patchify condition video rows and pack condition audio rows in exact PackedLayout order,
/// applying ComfyUI-matching per-condition noise augmentation (each condition restarts the same RNG stream).
fn build_cond_rows(
    keyframes: &[KeyframeCond],
    refs: &[RefBlock],
    vis_aug: f64,
    ref_vis_aug_opt: Option<f64>,
    aud_aug: f64,
    seed: u64,
) -> (Vec<f32>, Vec<f32>) {
    let ref_vis_aug = ref_vis_aug_opt.unwrap_or(vis_aug);
    let vis_seed = seed;
    let aud_seed = seed.wrapping_add(1);
    let mut cond_video_rows: Vec<f32> = Vec::new();
    let mut cond_audio_rows: Vec<f32> = Vec::new();
    for kf in keyframes {
        if let Some((ref z, vt, lh, lw)) = kf.video_latent {
            let mut rows = patchify_video(z, vt, lh, lw);
            apply_cond_noise_aug(&mut rows, vis_aug, vis_seed);
            cond_video_rows.extend_from_slice(&rows);
        }
        if let Some((ref az, rt)) = kf.audio_latent {
            let mut rows = pack_audio(az, rt);
            apply_cond_noise_aug(&mut rows, aud_aug, aud_seed);
            cond_audio_rows.extend_from_slice(&rows);
        }
    }
    for blk in refs {
        match blk {
            RefBlock::Image { latent, lh, lw } => {
                let mut rows = patchify_video(latent, 1, *lh, *lw);
                apply_cond_noise_aug(&mut rows, ref_vis_aug, vis_seed);
                cond_video_rows.extend_from_slice(&rows);
            }
            RefBlock::Audio { audio_latent, rt } => {
                if *rt > 0 {
                    let mut rows = pack_audio(audio_latent, *rt);
                    apply_cond_noise_aug(&mut rows, aud_aug, aud_seed);
                    cond_audio_rows.extend_from_slice(&rows);
                }
            }
            RefBlock::VideoAudio {
                latent,
                vt,
                lh,
                lw,
                audio_latent,
                rt,
            } => {
                if *rt > 0 {
                    if let Some(az) = audio_latent {
                        let mut rows = pack_audio(az, *rt);
                        apply_cond_noise_aug(&mut rows, aud_aug, aud_seed);
                        cond_audio_rows.extend_from_slice(&rows);
                    }
                }
                let mut rows = patchify_video(latent, *vt, *lh, *lw);
                apply_cond_noise_aug(&mut rows, vis_aug, vis_seed);
                cond_video_rows.extend_from_slice(&rows);
            }
        }
    }
    (cond_video_rows, cond_audio_rows)
}

/// Scale previz canvas `(cw, ch)` by `scale` into 32px-aligned dimensions that minimize aspect-ratio distortion.
/// Exact multiples (e.g. 1280x704 * 0.5 = 640x352) remain exact; fractional scales (e.g. 0.75 -> 928x512)
/// avoid ~3% aspect skew compared to naive independent rounding (960x544).
pub fn scale_previz_dims(cw: usize, ch: usize, scale: f32) -> (usize, usize) {
    if !(scale > 0.0 && scale < 0.999) {
        return (cw, ch);
    }
    let sc = scale as f64;
    let min_dim = CANVAS_MULTIPLE * 4; // 128 px floor
    let raw_w = cw as f64 * sc;
    let raw_h = ch as f64 * sc;
    let base_w = min_dim.max((raw_w / CANVAS_MULTIPLE as f64).round() as usize * CANVAS_MULTIPLE);
    let base_h = min_dim.max((raw_h / CANVAS_MULTIPLE as f64).round() as usize * CANVAS_MULTIPLE);
    // Fast path: exact 32px hit on both axes
    if (raw_w - base_w as f64).abs() < 1e-6 && (raw_h - base_h as f64).abs() < 1e-6 {
        return (base_w, base_h);
    }
    let target_ratio = cw as f64 / ch as f64;
    let target_area = raw_w * raw_h;
    let mut best = (base_w, base_h);
    let mut best_cost = f64::INFINITY;
    for dw in [-1isize, 0, 1] {
        let tw = (base_w as isize + dw * CANVAS_MULTIPLE as isize).max(min_dim as isize) as usize;
        for dh in [-1isize, 0, 1] {
            let th = (base_h as isize + dh * CANVAS_MULTIPLE as isize).max(min_dim as isize) as usize;
            let r_err = ((tw as f64 / th as f64) / target_ratio - 1.0).abs();
            let a_err = ((tw as f64 * th as f64) / target_area - 1.0).abs();
            let cost = r_err * 4.0 + a_err;
            if cost < best_cost {
                best_cost = cost;
                best = (tw, th);
            }
        }
    }
    best
}

/// Phase 1a: Encode media conditions (ref_images, ref_videos, keyframes, dialogue/silence)
/// using only Video VAE Enc + Audio VAE Enc (~1.6 GiB base VRAM -> zero WDDM spillover!).
fn prepare_cut_media(
    ctx: &GpuContext,
    vvae: Option<&VideoVae>,
    avae: Option<&AudioVae>,
    video_vae_path: &str,
    audio_vae_path: &str,
    cache: &mut ConditionCache,
    req: &CutRequest,
    chain_store: Option<&ChainedFrameStore>,
) -> Result<MediaPreparedCut, String> {
    validate_cut(req)?;
    let chain_hashes = chain_store.map(|s| s.hashes());
    let (frame_count, latent_t, audio_t) = temporal_shape(req.frames, req.fps);
    let lat_h = req.height / 16;
    let lat_w = req.width / 16;

    let cw_windows = if req.context_windows && frame_count > req.cw_length {
        let w = context_window::plan_context_windows(
            frame_count,
            req.fps,
            req.cw_length,
            req.cw_overlap,
            req.cw_carry_frames,
        )?;
        if w.len() >= 2 { Some(w) } else { None }
    } else {
        None
    };
    let mut prompt_segments: Vec<PromptSegment> = Vec::new();
    let mut window_prompt_segments: Vec<Vec<PromptSegment>> = match cw_windows {
        Some(ref wins) => vec![Vec::new(); wins.len()],
        None => Vec::new(),
    };
    let mut window_refs: Vec<Vec<RefBlock>> = Vec::new();
    let mut keyframes: Vec<KeyframeCond> = Vec::new();
    let mut refs: Vec<RefBlock> = Vec::new();

    let has_per_window_media = cw_windows.is_some()
        && req
            .cw_windows
            .iter()
            .any(|o| !o.ref_images.is_empty() || !o.ref_videos.is_empty());

    let has_ref_items = !req.ref_images.is_empty()
        || !req.ref_videos.is_empty()
        || !req.ref_audios.is_empty()
        || has_per_window_media;

    if has_per_window_media {
        let wins = cw_windows.as_ref().unwrap();
        window_refs = (0..wins.len()).map(|_| Vec::new()).collect();

        // Pre-encode global ref_videos once only if at least one window falls back to global ref_videos
        let any_win_needs_global_vid = !req.ref_videos.is_empty()
            && (0..wins.len()).any(|wi| {
                req.cw_windows
                    .get(wi)
                    .map(|o| o.ref_videos.is_empty())
                    .unwrap_or(true)
            });
        let mut global_vid_cache: Vec<(Vec<f32>, usize, usize, usize, RefBlock, bool)> = Vec::new();
        if any_win_needs_global_vid {
            for (v_i, vid_path) in req.ref_videos.iter().enumerate() {
                let paired_audio = req
                    .ref_video_audios
                    .iter()
                    .find(|(idx, _)| *idx == v_i + 1)
                    .map(|(_, p)| p.as_str());
                let (vw, vh) = probe_image_size(vid_path)?;
                let (mut cw, mut ch) = adapt_canvas(vw, vh);
                if vw * vh < cw * ch {
                    cw = CANVAS_MULTIPLE.max((vw as f64 / CANVAS_MULTIPLE as f64).round() as usize * CANVAS_MULTIPLE);
                    ch = CANVAS_MULTIPLE.max((vh as f64 / CANVAS_MULTIPLE as f64).round() as usize * CANVAS_MULTIPLE);
                }
                if req.previz_scale > 0.0 && req.previz_scale < 0.999 {
                    let (sw, sh) = scale_previz_dims(cw, ch, req.previz_scale);
                    cw = sw;
                    ch = sh;
                }
                let (mut frames_rgb, raw_n) =
                    load_video_rgb_f32_fps(vid_path, cw, ch, req.fps as f64, frame_count, false)?;
                if raw_n < 5 {
                    return Err(format!("Reference video '{}' has only {} frames (minimum 5)", vid_path, raw_n));
                }
                let n = align_frame_count_down(raw_n.min(frame_count));
                frames_rgb.truncate(n * cw * ch * 3);
                let vv = vvae.ok_or("Video VAE required for --ref-video")?;
                let (z, zt, zh, zw) = vv.encode_video(ctx, &frames_rgb, n, ch, cw);
                let (aud_lat, rt) = if let (Some(ap), Some(av)) = (paired_audio, avae) {
                    let (l, r) = load_audio_stereo_32khz(ap, None)?;
                    let (az, at) = av.encode_audio(ctx, &l, &r);
                    (Some(az), at)
                } else {
                    (None, 0)
                };
                global_vid_cache.push((
                    frames_rgb,
                    n,
                    cw,
                    ch,
                    RefBlock::VideoAudio {
                        latent: z,
                        vt: zt,
                        lh: zh,
                        lw: zw,
                        audio_latent: aud_lat,
                        rt,
                    },
                    paired_audio.is_some(),
                ));
            }
        }

        // Pre-encode global standalone ref_audios once
        let mut global_aud_blocks: Vec<RefBlock> = Vec::new();
        for aud_path in &req.ref_audios {
            if let Some(av) = avae {
                let (l, r) = load_audio_stereo_32khz(aud_path, None)?;
                let (az, at) = av.encode_audio(ctx, &l, &r);
                global_aud_blocks.push(RefBlock::Audio { audio_latent: az, rt: at });
            }
        }

        let denom = frame_count.max(1) as f64;
        for (wi, w) in wins.iter().enumerate() {
            let ov = req.cw_windows.get(wi);
            let win_imgs: &[String] = ov
                .filter(|o| !o.ref_images.is_empty())
                .map(|o| o.ref_images.as_slice())
                .unwrap_or(req.ref_images.as_slice());
            let mut pic_idx = 0usize;
            let mut vid_idx = 0usize;
            let mut aud_idx = 0usize;

            for img_path in win_imgs.iter().take(9) {
                pic_idx += 1;
                let (orig_w, orig_h) = probe_image_size(img_path)?;
                let scale = if req.ref_image_size == "max" {
                    (REF_IMAGE_SHORT_EDGE / orig_w.min(orig_h) as f64).min(1.0)
                } else {
                    (((req.width * req.height) as f64 / (orig_w * orig_h) as f64).sqrt()).min(1.0)
                };
                let tw = CANVAS_MULTIPLE
                    .max((orig_w as f64 * scale / CANVAS_MULTIPLE as f64).round() as usize * CANVAS_MULTIPLE);
                let th = CANVAS_MULTIPLE
                    .max((orig_h as f64 * scale / CANVAS_MULTIPLE as f64).round() as usize * CANVAS_MULTIPLE);
                let (vae_w, vae_h) = if req.ref_image_scale > 0.0 && req.ref_image_scale < 0.999 {
                    scale_previz_dims(tw, th, req.ref_image_scale)
                } else {
                    (tw, th)
                };
                let key = (img_path.clone(), tw, th, vae_w, vae_h);
                let (latent, rgb) = if let Some(hit) = cache.ref_images.get(&key) {
                    hit.clone()
                } else {
                    let (rgb, rw, rh) = load_image_rgb_f32(img_path, Some(tw), Some(th), false)?;
                    let (vae_rgb_owned, vae_rw, vae_rh) = if (vae_w, vae_h) == (rw, rh) {
                        (None, rw, rh)
                    } else {
                        let (vrgb, vrw, vrh) =
                            load_image_rgb_f32(img_path, Some(vae_w), Some(vae_h), false)?;
                        (Some(vrgb), vrw, vrh)
                    };
                    let vae_rgb: &[f32] = vae_rgb_owned.as_deref().unwrap_or(&rgb);
                    let lat = if let Some(vv) = vvae {
                        let (z, zt, zh, zw) = vv.encode_video(ctx, vae_rgb, 1, vae_rh, vae_rw);
                        assert_eq!((zt, zh, zw), (1, vae_rh / 16, vae_rw / 16));
                        z
                    } else {
                        Vec::new()
                    };
                    cache.ref_images.insert(key, (lat.clone(), rgb.clone()));
                    (lat, rgb)
                };
                window_prompt_segments[wi].push(PromptSegment::Text(format!("<Picture {}>: ", pic_idx)));
                window_prompt_segments[wi].push(PromptSegment::Vision(VisionBlockInput {
                    frames_hwc: rgb,
                    num_frames: 1,
                    height: th,
                    width: tw,
                }));
                if !latent.is_empty() {
                    window_refs[wi].push(RefBlock::Image {
                        latent,
                        lh: vae_h / 16,
                        lw: vae_w / 16,
                    });
                }
            }

            let custom_vids: &[String] = ov
                .filter(|o| !o.ref_videos.is_empty())
                .map(|o| o.ref_videos.as_slice())
                .unwrap_or(&[]);
            if !custom_vids.is_empty() {
                let win_frames = (w.f_end - w.f_start).max(5);
                for vid_path in custom_vids.iter().take(3) {
                    vid_idx += 1;
                    let (vw, vh) = probe_image_size(vid_path)?;
                    let (mut cw, mut ch) = adapt_canvas(vw, vh);
                    if vw * vh < cw * ch {
                        cw = CANVAS_MULTIPLE.max((vw as f64 / CANVAS_MULTIPLE as f64).round() as usize * CANVAS_MULTIPLE);
                        ch = CANVAS_MULTIPLE.max((vh as f64 / CANVAS_MULTIPLE as f64).round() as usize * CANVAS_MULTIPLE);
                    }
                    if req.previz_scale > 0.0 && req.previz_scale < 0.999 {
                        let (sw, sh) = scale_previz_dims(cw, ch, req.previz_scale);
                        cw = sw;
                        ch = sh;
                    }
                    let (mut frames_rgb, raw_n) =
                        load_video_rgb_f32_fps(vid_path, cw, ch, req.fps as f64, win_frames, false)?;
                    if raw_n < 5 {
                        return Err(format!("Window #{} ref_video '{}' has only {} frames", wi + 1, vid_path, raw_n));
                    }
                    let n = align_frame_count_down(raw_n.min(win_frames));
                    frames_rgb.truncate(n * cw * ch * 3);
                    append_ref_video_qwen_segments(
                        &mut window_prompt_segments[wi],
                        vid_idx,
                        &frames_rgb,
                        cw,
                        ch,
                        req.fps,
                        0,
                        n,
                    );
                    if let Some(vv) = vvae {
                        let (z, zt, zh, zw) = vv.encode_video(ctx, &frames_rgb, n, ch, cw);
                        window_refs[wi].push(RefBlock::VideoAudio {
                            latent: z,
                            vt: zt,
                            lh: zh,
                            lw: zw,
                            audio_latent: None,
                            rt: 0,
                        });
                    }
                }
            } else {
                let r0 = (w.f_start as f64 / denom).clamp(0.0, 1.0);
                let r1 = (w.f_end as f64 / denom).clamp(r0, 1.0);
                for (frames_rgb, n, cw, ch, ref_blk, has_pa) in &global_vid_cache {
                    vid_idx += 1;
                    if *has_pa {
                        aud_idx += 1;
                        window_prompt_segments[wi].push(PromptSegment::Text(format!("<Audio {}>: ", aud_idx)));
                    }
                    let f_lo = ((*n as f64 * r0).floor() as usize).min(n.saturating_sub(1));
                    let f_hi = ((*n as f64 * r1).ceil() as usize).clamp(f_lo + 1, *n);
                    append_ref_video_qwen_segments(
                        &mut window_prompt_segments[wi],
                        vid_idx,
                        frames_rgb,
                        *cw,
                        *ch,
                        req.fps,
                        f_lo,
                        f_hi,
                    );
                    let sliced = context_window::slice_refs_for_window(
                        std::slice::from_ref(ref_blk),
                        w.f_start,
                        w.f_end,
                        frame_count,
                    );
                    window_refs[wi].extend(sliced);
                }
            }

            for ab in &global_aud_blocks {
                aud_idx += 1;
                window_prompt_segments[wi].push(PromptSegment::Text(format!("<Audio {}>: ", aud_idx)));
                if let RefBlock::Audio { audio_latent, rt } = ab {
                    window_refs[wi].push(RefBlock::Audio {
                        audio_latent: audio_latent.clone(),
                        rt: *rt,
                    });
                }
            }
        }
    } else if has_ref_items {
        // Ref2VA presentation order (matches MiniMaxH3ReferenceToVideo + MiniMaxH3Tokenizer):
        //   1. ref_images -> "<Picture i>: " <vision>
        //   2. ref_videos -> optional "<Audio j>: ", then "<Video k>: " <T.T seconds> <vision 2-frame>...
        //   3. ref_audios -> "<Audio j>: "
        let mut pic_idx = 0usize;
        let mut vid_idx = 0usize;
        let mut aud_idx = 0usize;

        // 1. Reference images (up to 9)
        for img_path in &req.ref_images {
            pic_idx += 1;
            let chained_frame = if img_path.starts_with("cut:") {
                Some(
                    chain_store
                        .and_then(|s| s.get_frame(img_path))
                        .ok_or_else(|| {
                            format!("missing chained frame for ref_image '{}'", img_path)
                        })?,
                )
            } else {
                None
            };
            let (orig_w, orig_h) = if let Some(cf) = chained_frame {
                (cf.width, cf.height)
            } else {
                probe_image_size(img_path)?
            };
            let scale = if req.ref_image_size == "max" {
                (REF_IMAGE_SHORT_EDGE / orig_w.min(orig_h) as f64).min(1.0)
            } else {
                (((req.width * req.height) as f64 / (orig_w * orig_h) as f64).sqrt()).min(1.0)
            };
            let tw = CANVAS_MULTIPLE
                .max((orig_w as f64 * scale / CANVAS_MULTIPLE as f64).round() as usize * CANVAS_MULTIPLE);
            let th = CANVAS_MULTIPLE
                .max((orig_h as f64 * scale / CANVAS_MULTIPLE as f64).round() as usize * CANVAS_MULTIPLE);
            let (vae_w, vae_h) = if req.ref_image_scale > 0.0 && req.ref_image_scale < 0.999 {
                scale_previz_dims(tw, th, req.ref_image_scale)
            } else {
                (tw, th)
            };

            let key = (img_path.clone(), tw, th, vae_w, vae_h);
            let (latent, rgb) = if let Some(hit) = cache.ref_images.get(&key) {
                hit.clone()
            } else {
                let (rgb, rw, rh) = if let Some(cf) = chained_frame {
                    if cf.width == tw && cf.height == th {
                        (cf.rgb_hwc.clone(), tw, th)
                    } else {
                        let resized = resize_rgb_f32_lanczos(
                            &cf.rgb_hwc,
                            cf.width,
                            cf.height,
                            tw,
                            th,
                            false,
                        )?;
                        (resized, tw, th)
                    }
                } else {
                    load_image_rgb_f32(img_path, Some(tw), Some(th), false)?
                };
                let (vae_rgb_owned, vae_rw, vae_rh) = if (vae_w, vae_h) == (rw, rh) {
                    (None, rw, rh)
                } else if let Some(cf) = chained_frame {
                    if cf.width == vae_w && cf.height == vae_h {
                        (Some(cf.rgb_hwc.clone()), vae_w, vae_h)
                    } else {
                        let resized = resize_rgb_f32_lanczos(
                            &cf.rgb_hwc,
                            cf.width,
                            cf.height,
                            vae_w,
                            vae_h,
                            false,
                        )?;
                        (Some(resized), vae_w, vae_h)
                    }
                } else {
                    let (vrgb, vrw, vrh) =
                        load_image_rgb_f32(img_path, Some(vae_w), Some(vae_h), false)?;
                    (Some(vrgb), vrw, vrh)
                };
                let vae_rgb: &[f32] = vae_rgb_owned.as_deref().unwrap_or(&rgb);
                let disk_key = req.cond_cache_dir.as_deref().and_then(|_| {
                    cond_cache::media_latent_cache_key(
                        video_vae_path,
                        img_path,
                        "refimg",
                        vae_rw,
                        vae_rh,
                        0,
                        chain_hashes,
                    )
                    .ok()
                });
                let lat = if let (Some(dir), Some(dk)) = (req.cond_cache_dir.as_deref(), disk_key.as_deref()) {
                    if let Some((z, zt, zh, zw)) = cond_cache::load_media_latent_cache(dir, dk) {
                        if (zt, zh, zw) == (1, vae_rh / 16, vae_rw / 16) {
                            z
                        } else if let Some(vv) = vvae {
                            let (z, zt, zh, zw) = vv.encode_video(ctx, vae_rgb, 1, vae_rh, vae_rw);
                            assert_eq!((zt, zh, zw), (1, vae_rh / 16, vae_rw / 16));
                            cond_cache::save_media_latent_cache(dir, dk, &z, zt, zh, zw);
                            z
                        } else {
                            Vec::new()
                        }
                    } else if let Some(vv) = vvae {
                        let (z, zt, zh, zw) = vv.encode_video(ctx, vae_rgb, 1, vae_rh, vae_rw);
                        assert_eq!((zt, zh, zw), (1, vae_rh / 16, vae_rw / 16));
                        cond_cache::save_media_latent_cache(dir, dk, &z, zt, zh, zw);
                        z
                    } else {
                        Vec::new()
                    }
                } else if let Some(vv) = vvae {
                    let (z, zt, zh, zw) = vv.encode_video(ctx, vae_rgb, 1, vae_rh, vae_rw);
                    assert_eq!((zt, zh, zw), (1, vae_rh / 16, vae_rw / 16));
                    z
                } else {
                    Vec::new()
                };
                cache.ref_images.insert(key, (lat.clone(), rgb.clone()));
                (lat, rgb)
            };

            push_prompt_seg(
                PromptSegment::Text(format!("<Picture {}>: ", pic_idx)),
                &mut prompt_segments,
                &mut window_prompt_segments,
            );
            push_prompt_seg(
                PromptSegment::Vision(VisionBlockInput {
                    frames_hwc: rgb,
                    num_frames: 1,
                    height: th,
                    width: tw,
                }),
                &mut prompt_segments,
                &mut window_prompt_segments,
            );
            if !latent.is_empty() {
                refs.push(RefBlock::Image {
                    latent,
                    lh: vae_h / 16,
                    lw: vae_w / 16,
                });
            }
        }

        // 2. Reference videos (up to 3, 24fps, 17k+5 grid, optional paired soundtrack)
        for (v_i, vid_path) in req.ref_videos.iter().enumerate() {
            vid_idx += 1;
            let paired_audio = req
                .ref_video_audios
                .iter()
                .find(|(idx, _)| *idx == v_i + 1)
                .map(|(_, p)| p.as_str());

            let (vw, vh) = probe_image_size(vid_path)?;
            let (mut cw, mut ch) = adapt_canvas(vw, vh);
            if vw * vh < cw * ch {
                cw = CANVAS_MULTIPLE.max((vw as f64 / CANVAS_MULTIPLE as f64).round() as usize * CANVAS_MULTIPLE);
                ch = CANVAS_MULTIPLE.max((vh as f64 / CANVAS_MULTIPLE as f64).round() as usize * CANVAS_MULTIPLE);
            }
            if req.previz_scale > 0.0 && req.previz_scale < 0.999 {
                let (sw, sh) = scale_previz_dims(cw, ch, req.previz_scale);
                cw = sw;
                ch = sh;
            }
            // Load at 24 fps, capped to frame_count (e.g. <= 141 frames)
            let (mut frames_rgb, raw_n) =
                load_video_rgb_f32_fps(vid_path, cw, ch, req.fps as f64, frame_count, false)?;
            if raw_n < 5 {
                return Err(format!(
                    "Reference video '{}' has only {} frames (minimum 5)",
                    vid_path, raw_n
                ));
            }
            let n = align_frame_count_down(raw_n.min(frame_count));
            let frame_elems = cw * ch * 3;
            frames_rgb.truncate(n * frame_elems);

            if paired_audio.is_some() {
                aud_idx += 1;
                push_prompt_seg(
                    PromptSegment::Text(format!("<Audio {}>: ", aud_idx)),
                    &mut prompt_segments,
                    &mut window_prompt_segments,
                );
            }

            // Sample at 2 fps (every fps/2 = 12 frames) for Qwen vision 2-frame blocks.
            // In multi-window Context Windows mode, slice each window's Qwen <Video> vision blocks
            // strictly to that window's temporal span [f_start, f_end) with window-local timestamps!
            if let Some(ref wins) = cw_windows {
                let denom = frame_count.max(1) as f64;
                for (wi, w) in wins.iter().enumerate() {
                    let r0 = (w.f_start as f64 / denom).clamp(0.0, 1.0);
                    let r1 = (w.f_end as f64 / denom).clamp(r0, 1.0);
                    let f_lo = ((n as f64 * r0).floor() as usize).min(n.saturating_sub(1));
                    let f_hi = ((n as f64 * r1).ceil() as usize).clamp(f_lo + 1, n);
                    append_ref_video_qwen_segments(
                        &mut window_prompt_segments[wi],
                        vid_idx,
                        &frames_rgb,
                        cw,
                        ch,
                        req.fps,
                        f_lo,
                        f_hi,
                    );
                }
            } else {
                append_ref_video_qwen_segments(
                    &mut prompt_segments,
                    vid_idx,
                    &frames_rgb,
                    cw,
                    ch,
                    req.fps,
                    0,
                    n,
                );
            }

            if vvae.is_some() || req.cond_cache_dir.is_some() {
                let disk_key = req.cond_cache_dir.as_deref().and_then(|_| {
                    cond_cache::media_latent_cache_key(
                        video_vae_path,
                        vid_path,
                        "refvid",
                        cw,
                        ch,
                        (n << 8) | req.fps,
                        chain_hashes,
                    )
                    .ok()
                });
                let cached_vid = if let (Some(dir), Some(dk)) = (req.cond_cache_dir.as_deref(), disk_key.as_deref()) {
                    cond_cache::load_media_latent_cache(dir, dk)
                } else {
                    None
                };
                let (z, zt, zh, zw) = if let Some(hit) = cached_vid {
                    println!("    [media-cache] HIT ref_video {} ({}f {}x{})", vid_path, n, cw, ch);
                    hit
                } else if let Some(vv) = vvae {
                    let (z, zt, zh, zw) = vv.encode_video(ctx, &frames_rgb, n, ch, cw);
                    if let (Some(dir), Some(dk)) = (req.cond_cache_dir.as_deref(), disk_key.as_deref()) {
                        cond_cache::save_media_latent_cache(dir, dk, &z, zt, zh, zw);
                    }
                    (z, zt, zh, zw)
                } else {
                    return Err("Video VAE required for --ref-video".to_string());
                };
                let (aud_lat, rt) = if let (Some(ap), Some(av)) = (paired_audio, avae) {
                    let (l, r) = load_audio_stereo_32khz(ap, None)?;
                    let (az, at) = av.encode_audio(ctx, &l, &r);
                    (Some(az), at)
                } else {
                    (None, 0)
                };
                refs.push(RefBlock::VideoAudio {
                    latent: z,
                    vt: zt,
                    lh: zh,
                    lw: zw,
                    audio_latent: aud_lat,
                    rt,
                });
            }
        }

        // 3. Standalone reference audio (up to 3)
        for aud_path in &req.ref_audios {
            aud_idx += 1;
            push_prompt_seg(
                PromptSegment::Text(format!("<Audio {}>: ", aud_idx)),
                &mut prompt_segments,
                &mut window_prompt_segments,
            );
            if let Some(av) = avae {
                let (l, r) = load_audio_stereo_32khz(aud_path, None)?;
                let (az, at) = av.encode_audio(ctx, &l, &r);
                refs.push(RefBlock::Audio {
                    audio_latent: az,
                    rt: at,
                });
            }
        }
    }

    // 4. Start keyframe (frame 0) + Optional end keyframe (frame_count - 1)
    //    AND Dialogue WAV / Silence audio guide at frame 0!
    let mut start_kf_video: Option<(Vec<f32>, usize, usize, usize)> = None;
    let mut end_kf_video: Option<(Vec<f32>, usize, usize, usize)> = None;

    // Helper for keyframe image loading + Video VAE encoding with optional disk latent cache
    let encode_keyframe_image = |path: &str,
                                 cover_crop: bool,
                                 cache: &mut ConditionCache|
     -> Result<(Vec<f32>, Vec<f32>), String> {
        let key = (path.to_string(), req.width, req.height, cover_crop);
        if let Some(hit) = cache.keyframes.get(&key) {
            return Ok(hit.clone());
        }
        let (rgb, rw, rh) = if path.starts_with("cut:") {
            let cf = chain_store
                .and_then(|s| s.get_frame(path))
                .ok_or_else(|| format!("missing chained frame for keyframe '{}'", path))?;
            if cf.width == req.width && cf.height == req.height {
                (cf.rgb_hwc.clone(), req.width, req.height)
            } else {
                let resized = resize_rgb_f32_lanczos(
                    &cf.rgb_hwc,
                    cf.width,
                    cf.height,
                    req.width,
                    req.height,
                    cover_crop,
                )?;
                (resized, req.width, req.height)
            }
        } else {
            load_image_rgb_f32(path, Some(req.width), Some(req.height), cover_crop)?
        };
        let disk_key = req.cond_cache_dir.as_deref().and_then(|_| {
            cond_cache::media_latent_cache_key(
                video_vae_path,
                path,
                "keyframe",
                rw,
                rh,
                cover_crop as usize,
                chain_hashes,
            )
            .ok()
        });
        let z = if let (Some(dir), Some(dk)) = (req.cond_cache_dir.as_deref(), disk_key.as_deref()) {
            if let Some((cz, zt, zh, zw)) = cond_cache::load_media_latent_cache(dir, dk) {
                if (zt, zh, zw) == (1, lat_h, lat_w) {
                    cz
                } else {
                    let vv = vvae.ok_or("Video VAE required for keyframe")?;
                    let (z, zt, zh, zw) = vv.encode_video(ctx, &rgb, 1, rh, rw);
                    assert_eq!((zt, zh, zw), (1, lat_h, lat_w));
                    cond_cache::save_media_latent_cache(dir, dk, &z, zt, zh, zw);
                    z
                }
            } else {
                let vv = vvae.ok_or("Video VAE required for keyframe")?;
                let (z, zt, zh, zw) = vv.encode_video(ctx, &rgb, 1, rh, rw);
                assert_eq!((zt, zh, zw), (1, lat_h, lat_w));
                cond_cache::save_media_latent_cache(dir, dk, &z, zt, zh, zw);
                z
            }
        } else {
            let vv = vvae.ok_or("Video VAE required for keyframe")?;
            let (z, zt, zh, zw) = vv.encode_video(ctx, &rgb, 1, rh, rw);
            assert_eq!((zt, zh, zw), (1, lat_h, lat_w));
            z
        };
        cache.keyframes.insert(key, (z.clone(), rgb.clone()));
        Ok((z, rgb))
    };

    if let Some(ref fk_path) = req.first_key {
        let cover_crop = !req.is_fl2va_mode; // AddGuide uses center cover-crop; FL2VA stretches first_frame
        let (lat, rgb) = encode_keyframe_image(fk_path, cover_crop, cache)?;
        if req.is_fl2va_mode && !has_ref_items {
            push_prompt_seg(
                PromptSegment::Text("<Picture 1>: ".to_string()),
                &mut prompt_segments,
                &mut window_prompt_segments,
            );
            push_prompt_seg(
                PromptSegment::Vision(VisionBlockInput {
                    frames_hwc: rgb,
                    num_frames: 1,
                    height: req.height,
                    width: req.width,
                }),
                &mut prompt_segments,
                &mut window_prompt_segments,
            );
        }
        start_kf_video = Some((lat, 1, lat_h, lat_w));
    }

    if let Some(ref lk_path) = req.last_key {
        let cover_crop = true; // both AddGuide and FL2VA last_frame use center cover-crop
        let (lat, rgb) = encode_keyframe_image(lk_path, cover_crop, cache)?;
        if req.is_fl2va_mode && !has_ref_items {
            let idx = if req.first_key.is_some() { 2 } else { 1 };
            push_prompt_seg(
                PromptSegment::Text(format!("<Picture {}>: ", idx)),
                &mut prompt_segments,
                &mut window_prompt_segments,
            );
            push_prompt_seg(
                PromptSegment::Vision(VisionBlockInput {
                    frames_hwc: rgb,
                    num_frames: 1,
                    height: req.height,
                    width: req.width,
                }),
                &mut prompt_segments,
                &mut window_prompt_segments,
            );
        }
        end_kf_video = Some((lat, 1, lat_h, lat_w));
    }

    // Audio guide at frame 0: dialogue .wav OR digital silence (mouth closed!)
    let mut start_kf_audio: Option<(Vec<f32>, usize)> = None;
    if let Some(ref wav_path) = req.dialogue_wav {
        let av = avae.ok_or("Audio VAE required for --dialogue-wav")?;
        let (l, r) = load_audio_stereo_32khz(wav_path, None)?;
        let (mut az, mut at) = av.encode_audio(ctx, &l, &r);
        if at > audio_t {
            // Crop along T dimension ([32, 2, at] -> [32, 2, audio_t])
            let mut cropped = vec![0.0f32; 32 * 2 * audio_t];
            for c in 0..32 {
                for ch in 0..2 {
                    let src_off = (c * 2 + ch) * at;
                    let dst_off = (c * 2 + ch) * audio_t;
                    cropped[dst_off..dst_off + audio_t]
                        .copy_from_slice(&az[src_off..src_off + audio_t]);
                }
            }
            az = cropped;
            at = audio_t;
        }
        start_kf_audio = Some((az, at));
    } else if req.silence {
        let az = if let Some(hit) = cache.silence_audio.get(&audio_t) {
            hit.clone()
        } else {
            let av = avae.ok_or("Audio VAE required for --silence")?;
            let (l, r) = make_silence_stereo_32khz(audio_t * 800);
            let (z, at) = av.encode_audio(ctx, &l, &r);
            assert_eq!(at, audio_t);
            if let Some(ref dir) = req.cond_cache_dir {
                let skey = cond_cache::silence_latent_cache_key(audio_vae_path, audio_t);
                if let Err(e) = cond_cache::save_silence_latent_cache(dir, &skey, audio_t, &z) {
                    eprintln!("  [{}] Warning: failed to save silence cache: {}", req.id, e);
                }
            }
            cache.silence_audio.insert(audio_t, z.clone());
            z
        };
        start_kf_audio = Some((az, audio_t));
    }

    // 4a. Optional continuation anchor video (--guide-video <prev.mp4> --guide-video-frames 22):
    // Encodes the final N frames (aligned to 17k+5) + matching tail audio as frame-0 multi-frame guide.
    if let Some(ref gv_path) = req.guide_video {
        let vv = vvae.ok_or("Video VAE required for --guide-video")?;
        let target_tail = align_frame_count(req.guide_video_frames.max(5));
        let (tail_rgb, actual_f, tail_audio) =
            load_video_tail_rgb_and_audio(gv_path, req.width, req.height, req.fps as f64, target_tail)?;
        let use_f = align_frame_count_down(actual_f).max(1);
        let frame_elems = req.width * req.height * 3;
        let rgb_slice = &tail_rgb[(actual_f - use_f) * frame_elems..];
        let (gv_lat, gv_vt, gv_lh, gv_lw) = vv.encode_video(ctx, rgb_slice, use_f, req.height, req.width);
        assert_eq!((gv_lh, gv_lw), (lat_h, lat_w));
        let gv_audio = if start_kf_audio.is_none() && req.lock_audio_wav.is_none() {
            if let (Some(av), Some((al, ar))) = (avae, tail_audio) {
                let target_aud_t = ((use_f as f64 / req.fps.max(1) as f64) * 40.0).round() as usize;
                let (mut az, mut at) = av.encode_audio(ctx, &al, &ar);
                if target_aud_t > 0 && at > target_aud_t {
                    let mut cropped = vec![0.0f32; 32 * 2 * target_aud_t];
                    for c in 0..32 {
                        for ch in 0..2 {
                            let s = (c * 2 + ch) * at + (at - target_aud_t);
                            let d = (c * 2 + ch) * target_aud_t;
                            cropped[d..d + target_aud_t].copy_from_slice(&az[s..s + target_aud_t]);
                        }
                    }
                    az = cropped;
                    at = target_aud_t;
                }
                if at > 0 { Some((az, at)) } else { None }
            } else {
                None
            }
        } else {
            None
        };
        println!(
            "  [{}] Guide video anchor: {} ({}f -> {} video latents, audio={})",
            req.id,
            gv_path,
            use_f,
            gv_vt,
            gv_audio.as_ref().map(|(_, t)| format!("{}t", t)).unwrap_or_else(|| "none".into())
        );
        start_kf_video = Some((gv_lat, gv_vt, gv_lh, gv_lw));
        if gv_audio.is_some() {
            start_kf_audio = gv_audio;
        }
    }

    if start_kf_video.is_some() || start_kf_audio.is_some() {
        keyframes.push(KeyframeCond {
            resolved_frame_index: 0,
            video_latent: start_kf_video,
            audio_latent: start_kf_audio,
        });
    }
    if end_kf_video.is_some() {
        keyframes.push(KeyframeCond {
            resolved_frame_index: frame_count - 1,
            video_latent: end_kf_video,
            audio_latent: None,
        });
    }

    // 4b. Arbitrary multi-keyframes (--guide-key <frame_idx>:<path>, matching MiniMaxH3AddGuide)
    for (f_idx, k_path) in &req.guide_keys {
        let resolved = resolve_guide_frame_idx(*f_idx, frame_count)?;
        let (lat, _rgb) = encode_keyframe_image(k_path, true, cache)?;
        keyframes.push(KeyframeCond {
            resolved_frame_index: resolved,
            video_latent: Some((lat, 1, lat_h, lat_w)),
            audio_latent: None,
        });
    }

    // 4c. Locked target audio latent (--lock-audio-wav, matching EP07H3LockAudio: silence-pad or trim to audio_t)
    let locked_audio_latent = if let Some(ref wav_path) = req.lock_audio_wav {
        let av = avae.ok_or("Audio VAE required for --lock-audio-wav")?;
        let (l, r) = load_audio_stereo_32khz(wav_path, None)?;
        let (az, at) = av.encode_audio(ctx, &l, &r);
        let mut locked = if at < audio_t {
            if let Some(hit) = cache.silence_audio.get(&audio_t) {
                hit.clone()
            } else {
                let (sl, sr) = make_silence_stereo_32khz(audio_t * 800);
                let (sz, sat) = av.encode_audio(ctx, &sl, &sr);
                assert_eq!(sat, audio_t);
                if let Some(ref dir) = req.cond_cache_dir {
                    let skey = cond_cache::silence_latent_cache_key(audio_vae_path, audio_t);
                    if let Err(e) = cond_cache::save_silence_latent_cache(dir, &skey, audio_t, &sz) {
                        eprintln!("  [{}] Warning: failed to save silence cache: {}", req.id, e);
                    }
                }
                cache.silence_audio.insert(audio_t, sz.clone());
                sz
            }
        } else {
            vec![0.0f32; 32 * 2 * audio_t]
        };
        let copy_t = at.min(audio_t);
        for c in 0..32 {
            for ch in 0..2 {
                let src_off = (c * 2 + ch) * at;
                let dst_off = (c * 2 + ch) * audio_t;
                locked[dst_off..dst_off + copy_t]
                    .copy_from_slice(&az[src_off..src_off + copy_t]);
            }
        }
        Some(locked)
    } else {
        None
    };

    // Append raw user prompt text (or per-window prompt texts in multi-window Context Windows mode)
    if window_prompt_segments.is_empty() {
        prompt_segments.push(PromptSegment::Text(req.prompt.clone()));
    } else {
        for (wi, wsegs) in window_prompt_segments.iter_mut().enumerate() {
            let wp = req
                .cw_windows
                .get(wi)
                .and_then(|o| o.prompt.as_deref())
                .filter(|s| !s.trim().is_empty())
                .or_else(|| {
                    if !req.cw_prompts.is_empty() {
                        Some(req.cw_prompts[wi.min(req.cw_prompts.len() - 1)].as_str())
                    } else {
                        None
                    }
                })
                .unwrap_or(req.prompt.as_str());
            wsegs.push(PromptSegment::Text(wp.to_string()));
        }
    }

    let (cond_video_rows, cond_audio_rows) = build_cond_rows(
        &keyframes,
        &refs,
        req.visual_cond_noise_aug,
        req.ref_cond_noise_aug,
        req.audio_cond_noise_aug,
        req.seed,
    );

    Ok(MediaPreparedCut {
        req: req.clone(),
        frame_count,
        latent_t,
        lat_h,
        lat_w,
        audio_t,
        prompt_segments,
        window_prompt_segments,
        window_refs,
        keyframes,
        refs,
        cond_video_rows,
        cond_audio_rows,
        locked_audio_latent,
    })
}

/// Phase 1b: Encode prompt + vision blocks through resident Qwen3-VL-32B (~14.6 GiB VRAM).
fn encode_cut_qwen(
    ctx: &GpuContext,
    qwen: &Qwen3VL32B,
    tok: &QwenTokenizer,
    m: MediaPreparedCut,
) -> PreparedCut {
    let (qwen_pos_bf16, text_len_pos, tags_pos, window_qwen_pos) = if !m.window_prompt_segments.is_empty() {
        let mut wq = Vec::with_capacity(m.window_prompt_segments.len());
        for (wi, segs) in m.window_prompt_segments.iter().enumerate() {
            let wcond = qwen.encode(ctx, tok, segs);
            let mut wbuf = vec![0u8; wcond.seq_len * 5120 * 2];
            wcond
                .hidden_bf16
                .copy_to_host(&mut wbuf, ctx.compute_stream());
            ctx.sync();
            println!(
                "  [{}] Encoded CW window #{} prompt ({} tokens, window-sliced)",
                m.req.id, wi, wcond.seq_len
            );
            wq.push((wbuf, wcond.seq_len, wcond.token_tags));
        }
        let (fb_buf, fb_len, fb_tags) = wq[0].clone();
        (fb_buf, fb_len, fb_tags, wq)
    } else {
        let pos_cond = qwen.encode(ctx, tok, &m.prompt_segments);
        let mut buf = vec![0u8; pos_cond.seq_len * 5120 * 2];
        pos_cond
            .hidden_bf16
            .copy_to_host(&mut buf, ctx.compute_stream());
        ctx.sync();
        (buf, pos_cond.seq_len, pos_cond.token_tags, Vec::new())
    };

    let (qwen_neg_bf16, text_len_neg, tags_neg) = if m.req.cfg > 1.001 {
        let neg_text = m.req.negative_prompt.as_deref().unwrap_or("");
        let neg_segs = vec![PromptSegment::Text(neg_text.to_string())];
        let neg_cond = qwen.encode(ctx, tok, &neg_segs);
        let mut buf = vec![0u8; neg_cond.seq_len * 5120 * 2];
        neg_cond
            .hidden_bf16
            .copy_to_host(&mut buf, ctx.compute_stream());
        ctx.sync();
        (Some(buf), neg_cond.seq_len, neg_cond.token_tags)
    } else {
        (None, 0, Vec::new())
    };

    PreparedCut {
        req: m.req,
        frame_count: m.frame_count,
        latent_t: m.latent_t,
        lat_h: m.lat_h,
        lat_w: m.lat_w,
        audio_t: m.audio_t,
        qwen_pos_bf16,
        text_len_pos,
        tags_pos,
        window_qwen_pos,
        window_refs: m.window_refs,
        qwen_neg_bf16,
        text_len_neg,
        tags_neg,
        keyframes: m.keyframes,
        refs: m.refs,
        cond_video_rows: m.cond_video_rows,
        cond_audio_rows: m.cond_audio_rows,
        locked_audio_latent: m.locked_audio_latent,
    }
}

/// Clean-room 2-phase sliding-window sampling for long clips (`frame_count > cw_length`):
///   - Phase 1 (`0..seq_steps`): Sequential window-by-window denoising with exact trajectory carry-locking
///     on the overlap prefix (`carry_v` video + `ov_a` audio) followed by linear ramp blending on `[carry_v..ov_v)`.
///   - Phase 2 (`seq_steps..total_steps`): Joint MultiDiffusion pyramid-weighted latent fusion across all
///     windows at each tail step, followed by a unified global sampler step.
fn sample_cut_context_windows(
    ctx: &GpuContext,
    dit: &MiniMaxH3Dit,
    prep: &PreparedCut,
) -> Result<Option<SampledCut>, String> {
    let req = &prep.req;
    let windows = context_window::plan_context_windows(
        prep.frame_count,
        req.fps,
        req.cw_length,
        req.cw_overlap,
        req.cw_carry_frames,
    )?;
    if windows.len() <= 1 {
        println!(
            "  [{}] Context Windows enabled but {}f <= cw_length={}f -> using single-pass sampling",
            req.id, prep.frame_count, req.cw_length
        );
        return Ok(None);
    }

    let stream = ctx.compute_stream();
    let sigmas = if let Some(ref ms) = req.manual_sigmas {
        ms.clone()
    } else {
        sampler::apply_denoise(&req.scheduler, req.shift_video, req.steps, req.denoise)
    };
    let total_steps = sigmas.len() - 1;
    let seq_steps = req
        .cw_seq_steps
        .unwrap_or_else(|| context_window::default_seq_steps(total_steps))
        .min(total_steps);

    let hw = prep.lat_h * prep.lat_w;
    let n_v = 24 * prep.latent_t * hw;
    let n_a = 32 * 2 * prep.audio_t;
    let lock_audio = prep.locked_audio_latent.is_some();

    // Initialize full-length noise buffers
    let mut torch_rng = TorchCpuRng::new(req.seed);
    let mut seed_rng = SeedRng::new(req.seed);
    let mut vx = if let Some(ref p) = req.init_noise_v_path {
        let v = read_f32_bin(p)?;
        assert_eq!(v.len(), n_v, "init_noise_v length mismatch");
        v
    } else if req.use_torch_rng {
        torch_rng.randn_vec(n_v)
    } else {
        seed_rng.randn_vec(n_v)
    };
    let mut ax = if let Some(ref locked) = prep.locked_audio_latent {
        assert_eq!(locked.len(), n_a, "locked_audio_latent length mismatch");
        locked.clone()
    } else if let Some(ref p) = req.init_noise_a_path {
        let a = read_f32_bin(p)?;
        assert_eq!(a.len(), n_a, "init_noise_a length mismatch");
        a
    } else if req.use_torch_rng {
        torch_rng.randn_vec(n_a)
    } else {
        seed_rng.randn_vec(n_a)
    };

    let s0 = sigmas[0] as f32;
    if (s0 - 1.0).abs() > 1e-6 {
        for v in &mut vx {
            *v *= s0;
        }
        if !lock_audio {
            for a in &mut ax {
                *a *= s0;
            }
        }
    }

    // Refine default positive embedding + optional per-window prompt embeddings ONCE
    let refine_qwen = |bytes: &[u8], tlen: usize| -> GpuBuf {
        let q = GpuBuf::alloc(bytes.len());
        q.copy_from_host(bytes, stream);
        dit.preprocess_text_embeds(ctx, &q, tlen)
    };
    let mut win_refined_pos: Vec<(GpuBuf, usize, Vec<i32>)> = Vec::new();
    for (bytes, tlen, tags) in &prep.window_qwen_pos {
        win_refined_pos.push((refine_qwen(bytes, *tlen), *tlen, tags.clone()));
    }
    let default_refined_pos: Option<GpuBuf> = if win_refined_pos.is_empty() {
        Some(refine_qwen(&prep.qwen_pos_bf16, prep.text_len_pos))
    } else {
        None
    };
    let refined_neg = prep
        .qwen_neg_bf16
        .as_ref()
        .map(|bytes| refine_qwen(bytes, prep.text_len_neg));

    // Build per-window static conditioning layouts + RoPE tables
    struct WinCond {
        text_slot: Option<usize>, // index into win_refined_pos, or None -> default_refined_pos
        tlen: usize,
        kf_w: Vec<KeyframeCond>,
        refs_w: Vec<RefBlock>,
        layout_pos: PackedLayout,
        rope_pos: GpuBuf,
        layout_neg: Option<PackedLayout>,
        rope_neg: Option<GpuBuf>,
        cond_v: Vec<f32>,
        cond_a: Vec<f32>,
        v_weights: Vec<f32>,
        a_weights: Vec<f32>,
    }

    let mut win_conds: Vec<WinCond> = Vec::with_capacity(windows.len());
    for (wi, w) in windows.iter().enumerate() {
        let text_slot = if win_refined_pos.is_empty() {
            None
        } else {
            Some(wi.min(win_refined_pos.len() - 1))
        };
        let tlen = match text_slot {
            Some(si) => win_refined_pos[si].1,
            None => prep.text_len_pos,
        };
        let kf_w = context_window::filter_keyframes_for_window(
            &prep.keyframes,
            w.f_start,
            w.f_end,
            w.v_len,
            w.a_len,
        );
        let refs_w = if wi < prep.window_refs.len() && !prep.window_refs[wi].is_empty() {
            context_window::slice_refs_for_window(&prep.window_refs[wi], 0, w.f_end - w.f_start, w.f_end - w.f_start)
        } else {
            context_window::slice_refs_for_window(
                &prep.refs,
                w.f_start,
                w.f_end,
                prep.frame_count,
            )
        };
        let (cond_v, cond_a) = build_cond_rows(
            &kf_w,
            &refs_w,
            req.visual_cond_noise_aug,
            req.ref_cond_noise_aug,
            req.audio_cond_noise_aug,
            req.seed,
        );
        let layout_pos = PackedLayout::build(
            tlen,
            w.v_len,
            prep.lat_h,
            prep.lat_w,
            w.a_len,
            &kf_w,
            &refs_w,
            req.ref_rope_t_gap,
        );
        let rope_pos = dit.build_rope_table_gpu(ctx, &layout_pos);
        let (layout_neg, rope_neg) = if refined_neg.is_some() {
            let ln = PackedLayout::build(
                prep.text_len_neg,
                w.v_len,
                prep.lat_h,
                prep.lat_w,
                w.a_len,
                &[],
                &[],
                0.0,
            );
            let rn = dit.build_rope_table_gpu(ctx, &ln);
            (Some(ln), Some(rn))
        } else {
            (None, None)
        };
        win_conds.push(WinCond {
            text_slot,
            tlen,
            kf_w,
            refs_w,
            layout_pos,
            rope_pos,
            layout_neg,
            rope_neg,
            cond_v,
            cond_a,
            v_weights: context_window::pyramid_weights(w.v_len),
            a_weights: context_window::pyramid_weights(w.a_len),
        });
    }

    // Build attention mode helper identical to single-pass sampling
    let eff_pv_skip_log2 = if req.pv_skip_log2 > -100.0 {
        req.pv_skip_log2
    } else if cfg!(feature = "hip") {
        std::env::var("H3_RDNA4_PV_SKIP")
            .ok()
            .and_then(|raw| {
                let s = raw.trim().to_ascii_lowercase();
                if s.is_empty() || s == "0" || s == "false" || s == "off" || s == "no" {
                    None
                } else if s == "1" || s == "true" || s == "on" || s == "safe" {
                    Some(-12.0f32)
                } else {
                    s.parse::<f32>().ok().filter(|&v| v > -100.0 && v <= 0.0)
                }
            })
            .unwrap_or(-1000.0f32)
    } else {
        -1000.0f32
    };
    let detail_fp8_mode = match req.fp8_pv_mode {
        Fp8PvMode::Fp8QkPv | Fp8PvMode::Fp8QkPvDetailBf16 => 2,
        Fp8PvMode::All => 1,
        Fp8PvMode::Step0Only | Fp8PvMode::Off => 0,
    };
    let detail_pv_skip = if matches!(req.fp8_pv_mode, Fp8PvMode::Step0Only | Fp8PvMode::Off) {
        -1000.0f32
    } else {
        eff_pv_skip_log2
    };
    let base_attn = if req.use_sparse_attn {
        DitAttentionMode::SparseInt8 {
            tau: req.sparse_tau,
            always_dense_head_blocks: req.dense_head_blocks,
            reuse_first_token_kv: true,
            fp8_mode: detail_fp8_mode,
            pv_skip_log2: detail_pv_skip,
            previz_band_sec: req.previz_band_sec,
        }
    } else {
        DitAttentionMode::ExactBf16
    };
    let step_attn_for = |step: usize| -> DitAttentionMode {
        let is_final = step + 1 == total_steps;
        if req.use_sparse_attn
            && matches!(req.fp8_pv_mode, Fp8PvMode::Fp8QkPvDetailBf16)
            && is_final
        {
            DitAttentionMode::SparseInt8 {
                tau: req.sparse_tau,
                always_dense_head_blocks: req.dense_head_blocks,
                reuse_first_token_kv: true,
                fp8_mode: 0,
                pv_skip_log2: -1000.0,
                previz_band_sec: req.previz_band_sec,
            }
        } else if req.use_sparse_attn && step == 0 {
            let s0_fp8 = match req.fp8_pv_mode {
                Fp8PvMode::Fp8QkPv | Fp8PvMode::Fp8QkPvDetailBf16 => 2,
                Fp8PvMode::Step0Only | Fp8PvMode::All => 1,
                Fp8PvMode::Off => 0,
            };
            let s0_skip = if matches!(req.fp8_pv_mode, Fp8PvMode::Off) {
                -1000.0f32
            } else {
                eff_pv_skip_log2
            };
            DitAttentionMode::SparseInt8 {
                tau: if req.dense_first_step { 0.0 } else { req.sparse_tau },
                always_dense_head_blocks: req.dense_head_blocks,
                reuse_first_token_kv: true,
                fp8_mode: s0_fp8,
                pv_skip_log2: s0_skip,
                previz_band_sec: if req.dense_first_step { 0.0 } else { req.previz_band_sec },
            }
        } else {
            base_attn.clone()
        }
    };

    let run_window_denoised = |wi: usize,
                               step: usize,
                               sigma: f64,
                               vx_w: &[f32],
                               ax_w: &[f32],
                               seq_override: Option<(&PackedLayout, &GpuBuf, &[f32], &[f32])>|
     -> Result<(Vec<f32>, Vec<f32>), String> {
        let w = &windows[wi];
        let wc = &win_conds[wi];
        let s_attn = step_attn_for(step);
        let (ref_pos, tags_pos): (&GpuBuf, &[i32]) = match wc.text_slot {
            Some(si) => (&win_refined_pos[si].0, &win_refined_pos[si].2),
            None => (default_refined_pos.as_ref().unwrap(), &prep.tags_pos),
        };
        let (lp, rp, cv_slice, ca_slice) = match seq_override {
            Some((ol, or, ocv, oca)) => (ol, or, ocv, oca),
            None => (&wc.layout_pos, &wc.rope_pos, wc.cond_v.as_slice(), wc.cond_a.as_slice()),
        };
        let cv = if cv_slice.is_empty() { None } else { Some(cv_slice) };
        let ca = if ca_slice.is_empty() { None } else { Some(ca_slice) };

        let (mut vel_v, mut vel_a) = dit.forward_step(
            ctx,
            lp,
            rp,
            vx_w,
            w.v_len,
            prep.lat_h,
            prep.lat_w,
            ax_w,
            w.a_len,
            ref_pos,
            tags_pos,
            cv,
            ca,
            sigma,
            req.shift_video,
            req.shift_audio,
            true,
            lock_audio,
            req.visual_cond_noise_aug,
            req.ref_cond_noise_aug,
            req.audio_cond_noise_aug,
            &s_attn,
        );
        crate::cuda_mem::check_cancelled(&format!("CW W{} step {}/{}", wi, step + 1, total_steps))?;

        if req.cfg > 1.001 {
            let (uv, ua) = dit.forward_step(
                ctx,
                wc.layout_neg.as_ref().unwrap(),
                wc.rope_neg.as_ref().unwrap(),
                vx_w,
                w.v_len,
                prep.lat_h,
                prep.lat_w,
                ax_w,
                w.a_len,
                refined_neg.as_ref().unwrap(),
                &prep.tags_neg,
                None,
                None,
                sigma,
                req.shift_video,
                req.shift_audio,
                true,
                lock_audio,
                req.visual_cond_noise_aug,
                req.ref_cond_noise_aug,
                req.audio_cond_noise_aug,
                &s_attn,
            );
            crate::cuda_mem::check_cancelled(&format!("CW CFG W{} step {}/{}", wi, step + 1, total_steps))?;
            let cfg = req.cfg;
            for i in 0..vel_v.len() {
                vel_v[i] = uv[i] + cfg * (vel_v[i] - uv[i]);
            }
            if !lock_audio {
                for i in 0..vel_a.len() {
                    vel_a[i] = ua[i] + cfg * (vel_a[i] - ua[i]);
                }
            }
        }
        let mut den_v = vec![0.0f32; vx_w.len()];
        let mut den_a = vec![0.0f32; ax_w.len()];
        sampler::const_calculate_denoised(vx_w, &vel_v, sigma as f32, &mut den_v);
        if !lock_audio {
            sampler::const_calculate_denoised(ax_w, &vel_a, sigma as f32, &mut den_a);
        }
        Ok((den_v, den_a))
    };

    println!(
        "  [{}] Context Windows: {} windows ({}f @ {}fps, cl={}f/ov={}f/carry={}f, seq={}+joint={} steps, {}x{}, per_win_prompts={})",
        req.id,
        windows.len(),
        prep.frame_count,
        req.fps,
        req.cw_length,
        req.cw_overlap,
        req.cw_carry_frames,
        seq_steps,
        total_steps - seq_steps,
        req.width,
        req.height,
        win_refined_pos.len()
    );

    let t_samp = Instant::now();

    // PHASE 1: Sequential carry-anchor steps (0..seq_steps)
    if seq_steps > 0 {
        let mut prev_v_traj: Vec<Vec<f32>> = Vec::new();
        let mut prev_a_traj: Vec<Vec<f32>> = Vec::new();
        // Clean x0 denoised carry prediction from Window (wi - 1) -> fed as frame-0 KeyframeCond
        // during Window wi's Phase 1 so Window wi sees the exact previous world/palette/motion from Step 1!
        let mut prev_clean_carry: Option<(Vec<f32>, usize, Option<(Vec<f32>, usize)>)> = None;
        let carry_a_target = temporal_shape(req.cw_carry_frames.max(5), req.fps).2;
        for wi in 0..windows.len() {
            let w = &windows[wi];
            let wc = &win_conds[wi];
            let mut vx_w = context_window::slice_video_latent(&vx, prep.latent_t, hw, w.v_start, w.v_len);
            let mut ax_w = context_window::slice_audio_latent(&ax, prep.audio_t, w.a_start, w.a_len);

            // Build Phase-1-only augmented KeyframeCond from previous window's clean x0 tail
            let seq_cond_override: Option<(PackedLayout, GpuBuf, Vec<f32>, Vec<f32>)> =
                if wi > 0 && w.carry_v_from_prev > 0 {
                    if let Some((ref cv_lat, cv_t, ref ca_opt)) = prev_clean_carry {
                        let has_user_f0 = wc.kf_w.iter().any(|k| k.resolved_frame_index == 0);
                        if !has_user_f0 {
                            let mut kf_aug = Vec::with_capacity(wc.kf_w.len() + 1);
                            kf_aug.push(KeyframeCond {
                                resolved_frame_index: 0,
                                video_latent: Some((cv_lat.clone(), cv_t, prep.lat_h, prep.lat_w)),
                                audio_latent: ca_opt.clone(),
                            });
                            kf_aug.extend(wc.kf_w.iter().map(|k| KeyframeCond {
                                resolved_frame_index: k.resolved_frame_index,
                                video_latent: k.video_latent.clone(),
                                audio_latent: k.audio_latent.clone(),
                            }));
                            let (ocv, oca) = build_cond_rows(
                                &kf_aug,
                                &wc.refs_w,
                                req.visual_cond_noise_aug,
                                req.ref_cond_noise_aug,
                                req.audio_cond_noise_aug,
                                req.seed,
                            );
                            let ol = PackedLayout::build(
                                wc.tlen,
                                w.v_len,
                                prep.lat_h,
                                prep.lat_w,
                                w.a_len,
                                &kf_aug,
                                &wc.refs_w,
                                req.ref_rope_t_gap,
                            );
                            let or = dit.build_rope_table_gpu(ctx, &ol);
                            Some((ol, or, ocv, oca))
                        } else {
                            None
                        }
                    } else {
                        None
                    }
                } else {
                    None
                };

            if wi > 0 {
                if w.carry_v_from_prev > 0 {
                    context_window::copy_video_latent_range(
                        &mut vx_w,
                        w.v_len,
                        0,
                        &prev_v_traj[0],
                        w.carry_v_from_prev,
                        0,
                        w.carry_v_from_prev,
                        hw,
                    );
                }
                if !lock_audio && w.ov_a_from_prev > 0 {
                    context_window::copy_audio_latent_range(
                        &mut ax_w,
                        w.a_len,
                        0,
                        &prev_a_traj[0],
                        w.ov_a_from_prev,
                        0,
                        w.ov_a_from_prev,
                    );
                }
            }

            let next_carry_v = if wi + 1 < windows.len() {
                windows[wi + 1].carry_v_from_prev
            } else {
                0
            };
            let next_v_off = if wi + 1 < windows.len() {
                windows[wi + 1].v_start - w.v_start
            } else {
                0
            };
            let next_ov_a = if wi + 1 < windows.len() {
                windows[wi + 1].ov_a_from_prev
            } else {
                0
            };
            let next_a_off = if wi + 1 < windows.len() {
                windows[wi + 1].a_start - w.a_start
            } else {
                0
            };

            let mut next_v_traj: Vec<Vec<f32>> = Vec::with_capacity(seq_steps + 1);
            let mut next_a_traj: Vec<Vec<f32>> = Vec::with_capacity(seq_steps + 1);
            if next_carry_v > 0 {
                next_v_traj.push(context_window::slice_video_latent(&vx_w, w.v_len, hw, next_v_off, next_carry_v));
            }
            if !lock_audio && next_ov_a > 0 {
                next_a_traj.push(context_window::slice_audio_latent(&ax_w, w.a_len, next_a_off, next_ov_a));
            }

            let mut old_den_v_w: Option<Vec<f32>> = None;
            let mut old_den_a_w: Option<Vec<f32>> = None;
            let mut old_sigma_down_w = sigmas[0];
            let mut sigma_prev_w = sigmas[0];

            let mut last_den_v_w: Option<Vec<f32>> = None;
            let mut last_den_a_w: Option<Vec<f32>> = None;
            let seq_ov_ref = seq_cond_override
                .as_ref()
                .map(|(ol, or, ocv, oca)| (ol, or, ocv.as_slice(), oca.as_slice()));

            for step in 0..seq_steps {
                let sigma = sigmas[step];
                let sigma_next = sigmas[step + 1];
                let t_s = Instant::now();
                let (den_v_w, den_a_w) =
                    run_window_denoised(wi, step, sigma, &vx_w, &ax_w, seq_ov_ref)?;

                if req.sampler == "euler" {
                    sampler::euler_step(&mut vx_w, &den_v_w, sigma, sigma_next);
                    if !lock_audio {
                        sampler::euler_step(&mut ax_w, &den_a_w, sigma, sigma_next);
                    }
                } else {
                    sampler::res_multistep_step(
                        &mut vx_w,
                        &den_v_w,
                        old_den_v_w.as_deref(),
                        sigma,
                        sigma_next,
                        sigma_prev_w,
                        old_sigma_down_w,
                    );
                    if !lock_audio {
                        sampler::res_multistep_step(
                            &mut ax_w,
                            &den_a_w,
                            old_den_a_w.as_deref(),
                            sigma,
                            sigma_next,
                            sigma_prev_w,
                            old_sigma_down_w,
                        );
                    }
                }

                // Re-lock carried trajectory prefix to Window (wi - 1)'s exact trajectory at step + 1
                if wi > 0 {
                    if w.carry_v_from_prev > 0 {
                        context_window::copy_video_latent_range(
                            &mut vx_w,
                            w.v_len,
                            0,
                            &prev_v_traj[step + 1],
                            w.carry_v_from_prev,
                            0,
                            w.carry_v_from_prev,
                            hw,
                        );
                    }
                    if !lock_audio && w.ov_a_from_prev > 0 {
                        context_window::copy_audio_latent_range(
                            &mut ax_w,
                            w.a_len,
                            0,
                            &prev_a_traj[step + 1],
                            w.ov_a_from_prev,
                            0,
                            w.ov_a_from_prev,
                        );
                    }
                }

                if next_carry_v > 0 {
                    next_v_traj.push(context_window::slice_video_latent(&vx_w, w.v_len, hw, next_v_off, next_carry_v));
                }
                if !lock_audio && next_ov_a > 0 {
                    next_a_traj.push(context_window::slice_audio_latent(&ax_w, w.a_len, next_a_off, next_ov_a));
                }

                sigma_prev_w = sigma;
                old_sigma_down_w = sigma_next;
                if step + 1 == seq_steps {
                    last_den_v_w = Some(den_v_w.clone());
                    if !lock_audio {
                        last_den_a_w = Some(den_a_w.clone());
                    }
                }
                old_den_v_w = Some(den_v_w);
                if !lock_audio {
                    old_den_a_w = Some(den_a_w);
                }

                println!(
                    "    [CW seq W{}/{}] step {}/{} (sigma {:.4} -> {:.4}) in {:.3}s",
                    wi + 1,
                    windows.len(),
                    step + 1,
                    total_steps,
                    sigma,
                    sigma_next,
                    t_s.elapsed().as_secs_f64()
                );
            }

            // Commit Window wi's state at sigmas[seq_steps] into global (vx, ax)
            if wi == 0 {
                context_window::copy_video_latent_range(&mut vx, prep.latent_t, w.v_start, &vx_w, w.v_len, 0, w.v_len, hw);
                if !lock_audio {
                    context_window::copy_audio_latent_range(&mut ax, prep.audio_t, w.a_start, &ax_w, w.a_len, 0, w.a_len);
                }
            } else {
                let ramp_v = w.ov_v_from_prev.saturating_sub(w.carry_v_from_prev);
                context_window::blend_video_latent_ramp(
                    &mut vx,
                    prep.latent_t,
                    w.v_start + w.carry_v_from_prev,
                    &vx_w,
                    w.v_len,
                    w.carry_v_from_prev,
                    ramp_v,
                    hw,
                );
                let fresh_v = w.v_len.saturating_sub(w.ov_v_from_prev);
                context_window::copy_video_latent_range(
                    &mut vx,
                    prep.latent_t,
                    w.v_start + w.ov_v_from_prev,
                    &vx_w,
                    w.v_len,
                    w.ov_v_from_prev,
                    fresh_v,
                    hw,
                );
                if !lock_audio {
                    let fresh_a = w.a_len.saturating_sub(w.ov_a_from_prev);
                    context_window::copy_audio_latent_range(
                        &mut ax,
                        prep.audio_t,
                        w.a_start + w.ov_a_from_prev,
                        &ax_w,
                        w.a_len,
                        w.ov_a_from_prev,
                        fresh_a,
                    );
                }
            }

            prev_v_traj = next_v_traj;
            prev_a_traj = next_a_traj;
            prev_clean_carry = if next_carry_v > 0 {
                if let Some(ref dv) = last_den_v_w {
                    let cv = context_window::slice_video_latent(dv, w.v_len, hw, next_v_off, next_carry_v);
                    let ca = if !lock_audio && next_ov_a > 0 {
                        let ca_len = carry_a_target.min(next_ov_a);
                        last_den_a_w.as_ref().map(|da| {
                            (
                                context_window::slice_audio_latent(da, w.a_len, next_a_off, ca_len),
                                ca_len,
                            )
                        })
                    } else {
                        None
                    };
                    Some((cv, next_carry_v, ca))
                } else {
                    None
                }
            } else {
                None
            };
        }
    }

    // PHASE 2: Joint MultiDiffusion pyramid-weighted fusion steps (seq_steps..total_steps)
    let mut old_den_v: Option<Vec<f32>> = None;
    let mut old_den_a: Option<Vec<f32>> = None;
    let mut old_sigma_down = sigmas[seq_steps];
    let mut sigma_prev = sigmas[seq_steps];

    for step in seq_steps..total_steps {
        let sigma = sigmas[step];
        let sigma_next = sigmas[step + 1];
        let t_s = Instant::now();

        let mut den_v_acc = vec![0.0f32; n_v];
        let mut w_v_acc = vec![0.0f32; prep.latent_t];
        let mut den_a_acc = vec![0.0f32; n_a];
        let mut w_a_acc = vec![0.0f32; prep.audio_t];

        for wi in 0..windows.len() {
            let w = &windows[wi];
            let wc = &win_conds[wi];
            let vx_w = context_window::slice_video_latent(&vx, prep.latent_t, hw, w.v_start, w.v_len);
            let ax_w = context_window::slice_audio_latent(&ax, prep.audio_t, w.a_start, w.a_len);
            let (den_v_w, den_a_w) = run_window_denoised(wi, step, sigma, &vx_w, &ax_w, None)?;
            context_window::accumulate_video_weighted(
                &mut den_v_acc,
                &mut w_v_acc,
                prep.latent_t,
                hw,
                w.v_start,
                &den_v_w,
                w.v_len,
                &wc.v_weights,
            );
            if !lock_audio {
                context_window::accumulate_audio_weighted(
                    &mut den_a_acc,
                    &mut w_a_acc,
                    prep.audio_t,
                    w.a_start,
                    &den_a_w,
                    w.a_len,
                    &wc.a_weights,
                );
            }
        }
        context_window::normalize_video_accum(&mut den_v_acc, &w_v_acc, prep.latent_t, hw);
        if !lock_audio {
            context_window::normalize_audio_accum(&mut den_a_acc, &w_a_acc, prep.audio_t);
        }

        if req.sampler == "euler" {
            sampler::euler_step(&mut vx, &den_v_acc, sigma, sigma_next);
            if !lock_audio {
                sampler::euler_step(&mut ax, &den_a_acc, sigma, sigma_next);
            }
        } else {
            sampler::res_multistep_step(
                &mut vx,
                &den_v_acc,
                old_den_v.as_deref(),
                sigma,
                sigma_next,
                sigma_prev,
                old_sigma_down,
            );
            if !lock_audio {
                sampler::res_multistep_step(
                    &mut ax,
                    &den_a_acc,
                    old_den_a.as_deref(),
                    sigma,
                    sigma_next,
                    sigma_prev,
                    old_sigma_down,
                );
            }
        }

        sigma_prev = sigma;
        old_sigma_down = sigma_next;
        old_den_v = Some(den_v_acc);
        if !lock_audio {
            old_den_a = Some(den_a_acc);
        }

        println!(
            "    [CW joint {} wins] step {}/{} (sigma {:.4} -> {:.4}) in {:.3}s",
            windows.len(),
            step + 1,
            total_steps,
            sigma,
            sigma_next,
            t_s.elapsed().as_secs_f64()
        );
    }

    println!(
        "  [{}] Context Windows DiT sampling finished in {:.3}s",
        req.id,
        t_samp.elapsed().as_secs_f64()
    );

    let audio_scale = (req.shift_video / req.shift_audio) as f32;
    if !lock_audio && (audio_scale - 1.0).abs() > 1e-6 {
        let inv = 1.0 / audio_scale;
        for a in &mut ax {
            *a *= inv;
        }
    }

    if let Some(ref dump_dir) = req.dump_latent_dir {
        let d = Path::new(dump_dir);
        write_f32_bin(&d.join(format!("{}_video_latent.bin", req.id)), &vx)?;
        write_f32_bin(&d.join(format!("{}_audio_latent.bin", req.id)), &ax)?;
    }

    Ok(Some(SampledCut {
        req: req.clone(),
        frame_count: prep.frame_count,
        latent_t: prep.latent_t,
        lat_h: prep.lat_h,
        lat_w: prep.lat_w,
        audio_t: prep.audio_t,
        video_latent: vx,
        audio_latent: ax,
    }))
}

/// Phase 2: Run DiT sampling for a prepared cut using resident MiniMax H3 DiT!
fn sample_cut(
    ctx: &GpuContext,
    dit: &MiniMaxH3Dit,
    prep: &PreparedCut,
) -> Result<SampledCut, String> {
    let req = &prep.req;
    if req.context_windows {
        if let Some(sampled) = sample_cut_context_windows(ctx, dit, prep)? {
            return Ok(sampled);
        }
    }
    let stream = ctx.compute_stream();

    // Upload Qwen hidden states and run condition_proj + token_refiner ONCE
    let qwen_pos_gpu = GpuBuf::alloc(prep.qwen_pos_bf16.len());
    qwen_pos_gpu.copy_from_host(&prep.qwen_pos_bf16, stream);
    let refined_pos = dit.preprocess_text_embeds(ctx, &qwen_pos_gpu, prep.text_len_pos);
    drop(qwen_pos_gpu);

    let layout_pos = PackedLayout::build(
        prep.text_len_pos,
        prep.latent_t,
        prep.lat_h,
        prep.lat_w,
        prep.audio_t,
        &prep.keyframes,
        &prep.refs,
        req.ref_rope_t_gap,
    );
    let rope_pos = dit.build_rope_table_gpu(ctx, &layout_pos);

    let (refined_neg, layout_neg, rope_neg) = if let Some(ref neg_bytes) = prep.qwen_neg_bf16 {
        let qn = GpuBuf::alloc(neg_bytes.len());
        qn.copy_from_host(neg_bytes, stream);
        let rn = dit.preprocess_text_embeds(ctx, &qn, prep.text_len_neg);
        let ln = PackedLayout::build(
            prep.text_len_neg,
            prep.latent_t,
            prep.lat_h,
            prep.lat_w,
            prep.audio_t,
            &[],
            &[],
            0.0,
        );
        let rpn = dit.build_rope_table_gpu(ctx, &ln);
        (Some(rn), Some(ln), Some(rpn))
    } else {
        (None, None, None)
    };

    // Build sigma schedule: explicit ManualSigmas (e.g. Express 3: [1.0, 0.96, 0.706, 0.0]) or scheduler
    let sigmas = if let Some(ref ms) = req.manual_sigmas {
        ms.clone()
    } else {
        sampler::apply_denoise(&req.scheduler, req.shift_video, req.steps, req.denoise)
    };
    let n_v = 24 * prep.latent_t * prep.lat_h * prep.lat_w;
    let n_a = 32 * 2 * prep.audio_t;

    // Initial Gaussian noise (ComfyUI/PyTorch-exact MT19937 by default, or injected exact noise for PSNR verification!)
    let mut torch_rng = TorchCpuRng::new(req.seed);
    let mut seed_rng = SeedRng::new(req.seed);
    let mut vx = if let Some(ref p) = req.init_noise_v_path {
        let v = read_f32_bin(p)?;
        assert_eq!(v.len(), n_v, "init_noise_v length mismatch");
        v
    } else if req.use_torch_rng {
        torch_rng.randn_vec(n_v)
    } else {
        seed_rng.randn_vec(n_v)
    };
    let lock_audio = prep.locked_audio_latent.is_some();
    let mut ax = if let Some(ref locked) = prep.locked_audio_latent {
        assert_eq!(locked.len(), n_a, "locked_audio_latent length mismatch");
        locked.clone()
    } else if let Some(ref p) = req.init_noise_a_path {
        let a = read_f32_bin(p)?;
        assert_eq!(a.len(), n_a, "init_noise_a length mismatch");
        a
    } else if req.use_torch_rng {
        torch_rng.randn_vec(n_a)
    } else {
        seed_rng.randn_vec(n_a)
    };

    // Scale initial noise by sigmas[0] (flow-matching CONST noise_scaling with zero latent_image: x = sigma * noise)
    let s0 = sigmas[0] as f32;
    if (s0 - 1.0).abs() > 1e-6 {
        for v in &mut vx {
            *v *= s0;
        }
        if !lock_audio {
            for a in &mut ax {
                *a *= s0;
            }
        }
    }

    // Optional RDNA4 HIP ultra-safe Wave32 PV-Skip via H3_RDNA4_PV_SKIP (default OFF -> exact Dense).
    // Applies only to FP8++ early steps; final BF16-PV detail step always stays exact (-1000.0).
    let eff_pv_skip_log2 = if req.pv_skip_log2 > -100.0 {
        req.pv_skip_log2
    } else if cfg!(feature = "hip") {
        std::env::var("H3_RDNA4_PV_SKIP")
            .ok()
            .and_then(|raw| {
                let s = raw.trim().to_ascii_lowercase();
                if s.is_empty() || s == "0" || s == "false" || s == "off" || s == "no" {
                    None
                } else if s == "1" || s == "true" || s == "on" || s == "safe" {
                    Some(-12.0f32)
                } else {
                    s.parse::<f32>().ok().filter(|&v| v > -100.0 && v <= 0.0)
                }
            })
            .unwrap_or(-1000.0f32)
    } else {
        -1000.0f32
    };

    let detail_fp8_mode = match req.fp8_pv_mode {
        Fp8PvMode::Fp8QkPv | Fp8PvMode::Fp8QkPvDetailBf16 => 2,
        Fp8PvMode::All => 1,
        Fp8PvMode::Step0Only | Fp8PvMode::Off => 0,
    };
    let detail_pv_skip = if matches!(req.fp8_pv_mode, Fp8PvMode::Step0Only | Fp8PvMode::Off) {
        -1000.0f32
    } else {
        eff_pv_skip_log2
    };
    let attn_mode = if req.use_sparse_attn {
        DitAttentionMode::SparseInt8 {
            tau: req.sparse_tau,
            always_dense_head_blocks: req.dense_head_blocks,
            reuse_first_token_kv: true,
            fp8_mode: detail_fp8_mode,
            pv_skip_log2: detail_pv_skip,
            previz_band_sec: req.previz_band_sec,
        }
    } else {
        DitAttentionMode::ExactBf16
    };

    let cond_v_opt = if prep.cond_video_rows.is_empty() {
        None
    } else {
        Some(prep.cond_video_rows.as_slice())
    };
    let cond_a_opt = if prep.cond_audio_rows.is_empty() {
        None
    } else {
        Some(prep.cond_audio_rows.as_slice())
    };

    let mut old_den_v: Option<Vec<f32>> = None;
    let mut old_den_a: Option<Vec<f32>> = None;
    let mut old_sigma_down = sigmas[0];
    let mut sigma_prev = sigmas[0];

    let total_steps = sigmas.len() - 1;
    let sched_label = if req.manual_sigmas.is_some() {
        format!("ManualSigmas({:?})", sigmas)
    } else {
        req.scheduler.clone()
    };
    println!(
        "  [{}] Sampling {} steps ({}/{}, seq_len={}, {}x{} {}f, rng={}, attn={})",
        req.id,
        total_steps,
        req.sampler,
        sched_label,
        layout_pos.seq_len,
        req.width,
        req.height,
        prep.frame_count,
        if req.use_torch_rng { "torch-mt19937" } else { "legacy-splitmix" },
        if req.use_sparse_attn {
            let pv_tag = match req.fp8_pv_mode {
                Fp8PvMode::Step0Only => "FP8-Step0+BF16-Detail",
                Fp8PvMode::All => "FP8-PV",
                Fp8PvMode::Off => "BF16-PV",
                Fp8PvMode::Fp8QkPv => "FP8++(mma_fp8.mma_fp8)",
                Fp8PvMode::Fp8QkPvDetailBf16 => "FP8++(Early)+BF16-Final",
            };
            let skip_tag = if eff_pv_skip_log2 > -100.0
                && !matches!(req.fp8_pv_mode, Fp8PvMode::Off)
            {
                format!(",pvskip={:.1}", eff_pv_skip_log2)
            } else {
                String::new()
            };
            let band_tag = if req.previz_band_sec > 0.0 {
                format!(",band={:.1}s", req.previz_band_sec)
            } else {
                String::new()
            };
            if req.sparse_tau <= 0.0 && req.previz_band_sec <= 0.0 {
                format!("Dense({}{})", pv_tag, skip_tag)
            } else if req.dense_first_step {
                format!(
                    "SageDense0+Sparse(tau={},{}{}{})",
                    req.sparse_tau, pv_tag, skip_tag, band_tag
                )
            } else {
                format!(
                    "SageSparse(tau={},{}{}{})",
                    req.sparse_tau, pv_tag, skip_tag, band_tag
                )
            }
        } else {
            "ExactBF16".to_string()
        }
    );

    let t_samp = Instant::now();
    for step in 0..total_steps {
        crate::cuda_mem::check_cancelled(&format!("DiT step {}/{}", step + 1, total_steps))?;
        let sigma = sigmas[step];
        let sigma_next = sigmas[step + 1];
        let t_s = Instant::now();
        let is_final_step = step + 1 == total_steps;
        let step_attn = if req.use_sparse_attn
            && matches!(req.fp8_pv_mode, Fp8PvMode::Fp8QkPvDetailBf16)
            && is_final_step
        {
            // Final detail-synthesis step: exact INT8-QK + BF16-PV (zero PV-Skip) for crisp edges!
            DitAttentionMode::SparseInt8 {
                tau: req.sparse_tau,
                always_dense_head_blocks: req.dense_head_blocks,
                reuse_first_token_kv: true,
                fp8_mode: 0,
                pv_skip_log2: -1000.0,
                previz_band_sec: req.previz_band_sec,
            }
        } else if req.use_sparse_attn && step == 0 {
            let step0_fp8_mode = match req.fp8_pv_mode {
                Fp8PvMode::Fp8QkPv | Fp8PvMode::Fp8QkPvDetailBf16 => 2,
                Fp8PvMode::Step0Only | Fp8PvMode::All => 1,
                Fp8PvMode::Off => 0,
            };
            let step0_pv_skip = if matches!(req.fp8_pv_mode, Fp8PvMode::Off) {
                -1000.0f32
            } else {
                eff_pv_skip_log2
            };
            if req.dense_first_step {
                DitAttentionMode::SparseInt8 {
                    tau: 0.0, // dense on step 0 for composition fidelity
                    always_dense_head_blocks: req.dense_head_blocks,
                    reuse_first_token_kv: true,
                    fp8_mode: step0_fp8_mode,
                    pv_skip_log2: step0_pv_skip,
                    previz_band_sec: 0.0,
                }
            } else {
                DitAttentionMode::SparseInt8 {
                    tau: req.sparse_tau,
                    always_dense_head_blocks: req.dense_head_blocks,
                    reuse_first_token_kv: true,
                    fp8_mode: step0_fp8_mode,
                    pv_skip_log2: step0_pv_skip,
                    previz_band_sec: req.previz_band_sec,
                }
            }
        } else {
            attn_mode.clone()
        };

        let (mut vel_v, mut vel_a) = dit.forward_step(
            ctx,
            &layout_pos,
            &rope_pos,
            &vx,
            prep.latent_t,
            prep.lat_h,
            prep.lat_w,
            &ax,
            prep.audio_t,
            &refined_pos,
            &prep.tags_pos,
            cond_v_opt,
            cond_a_opt,
            sigma,
            req.shift_video,
            req.shift_audio,
            true,
            lock_audio,
            req.visual_cond_noise_aug,
            req.ref_cond_noise_aug,
            req.audio_cond_noise_aug,
            &step_attn,
        );
        crate::cuda_mem::check_cancelled(&format!("DiT step {}/{}", step + 1, total_steps))?;

        // Optional CFG when cfg > 1.0
        if req.cfg > 1.001 {
            let (uv, ua) = dit.forward_step(
                ctx,
                layout_neg.as_ref().unwrap(),
                rope_neg.as_ref().unwrap(),
                &vx,
                prep.latent_t,
                prep.lat_h,
                prep.lat_w,
                &ax,
                prep.audio_t,
                refined_neg.as_ref().unwrap(),
                &prep.tags_neg,
                None,
                None,
                sigma,
                req.shift_video,
                req.shift_audio,
                true,
                lock_audio,
                req.visual_cond_noise_aug,
                req.ref_cond_noise_aug,
                req.audio_cond_noise_aug,
                &step_attn,
            );
            crate::cuda_mem::check_cancelled(&format!("DiT CFG step {}/{}", step + 1, total_steps))?;
            let cfg = req.cfg;
            for i in 0..vel_v.len() {
                vel_v[i] = uv[i] + cfg * (vel_v[i] - uv[i]);
            }
            if !lock_audio {
                for i in 0..vel_a.len() {
                    vel_a[i] = ua[i] + cfg * (vel_a[i] - ua[i]);
                }
            }
        }

        // Convert CONST velocity to denoised x0 prediction: denoised = x - sigma * v
        let mut den_v = vec![0.0f32; n_v];
        let mut den_a = vec![0.0f32; n_a];
        sampler::const_calculate_denoised(&vx, &vel_v, sigma as f32, &mut den_v);
        if !lock_audio {
            sampler::const_calculate_denoised(&ax, &vel_a, sigma as f32, &mut den_a);
        }

        // Advance sampler (euler or res_multistep)
        if req.sampler == "euler" {
            sampler::euler_step(&mut vx, &den_v, sigma, sigma_next);
            if !lock_audio {
                sampler::euler_step(&mut ax, &den_a, sigma, sigma_next);
            }
        } else {
            sampler::res_multistep_step(
                &mut vx,
                &den_v,
                old_den_v.as_deref(),
                sigma,
                sigma_next,
                sigma_prev,
                old_sigma_down,
            );
            if !lock_audio {
                sampler::res_multistep_step(
                    &mut ax,
                    &den_a,
                    old_den_a.as_deref(),
                    sigma,
                    sigma_next,
                    sigma_prev,
                    old_sigma_down,
                );
            }
        }

        sigma_prev = sigma;
        old_sigma_down = sigma_next;
        old_den_v = Some(den_v);
        if !lock_audio {
            old_den_a = Some(den_a);
        }

        println!(
            "    step {}/{} (sigma {:.4} -> {:.4}) in {:.3}s",
            step + 1,
            total_steps,
            sigma,
            sigma_next,
            t_s.elapsed().as_secs_f64()
        );
    }
    println!(
        "  [{}] DiT sampling finished in {:.3}s",
        req.id,
        t_samp.elapsed().as_secs_f64()
    );

    // ModelSamplingAV process_latent_out: unscale carried audio latent by 1 / (shift_v / shift_a)!
    // (Skipped when audio is locked clean via --lock-audio-wav!)
    let audio_scale = (req.shift_video / req.shift_audio) as f32;
    if !lock_audio && (audio_scale - 1.0).abs() > 1e-6 {
        let inv = 1.0 / audio_scale;
        for a in &mut ax {
            *a *= inv;
        }
    }

    if let Some(ref dump_dir) = req.dump_latent_dir {
        let d = Path::new(dump_dir);
        write_f32_bin(&d.join(format!("{}_video_latent.bin", req.id)), &vx)?;
        write_f32_bin(&d.join(format!("{}_audio_latent.bin", req.id)), &ax)?;
    }

    Ok(SampledCut {
        req: req.clone(),
        frame_count: prep.frame_count,
        latent_t: prep.latent_t,
        lat_h: prep.lat_h,
        lat_w: prep.lat_w,
        audio_t: prep.audio_t,
        video_latent: vx,
        audio_latent: ax,
    })
}

/// Phase 3: Decode video+audio latents, convert on GPU to BT.709 10-bit 4:4:4 + 8-bit 4:2:0,
/// and pipe simultaneously to 2 FFmpeg processes (master HEVC CQ12 + preview H.264 CQ16)!
fn decode_and_export_cut(
    ctx: &GpuContext,
    vvae: &VideoVae,
    avae: Option<&AudioVae>,
    samp: &SampledCut,
    extract_groups: &[ChainExtractGroup],
    save_chain_frames: bool,
) -> Result<(Vec<ChainedFrame>, Option<String>), String> {
    let req = &samp.req;
    if req.skip_decode {
        return Ok((Vec::new(), None));
    }
    let out_prefix = PathBuf::from(&req.out_prefix);
    if let Some(parent) = out_prefix.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent).map_err(|e| format!("mkdir {:?}: {}", parent, e))?;
        }
    }

    // 1. Decode Audio VAE -> 32 kHz stereo WAV (skipped when --video-only)
    let (wav_path_opt, decoded_audio_opt) = if req.video_only {
        println!("  [{}] Audio VAE decode skipped (--video-only)", req.id);
        (None, None)
    } else {
        let av = avae.ok_or("Audio VAE decoder missing for non-video-only cut")?;
        let t_a = Instant::now();
        let (left, right) = av.decode_audio(ctx, &samp.audio_latent, samp.audio_t);
        let wav_path = PathBuf::from(format!("{}.wav", req.out_prefix));
        write_wav_stereo_16bit(&wav_path, &left, &right, 32000)?;
        println!(
            "  [{}] Audio VAE decoded ({} samples @ 32kHz) -> {:?} in {:.3}s",
            req.id,
            left.len(),
            wav_path,
            t_a.elapsed().as_secs_f64()
        );
        (Some(wav_path), Some((left, right)))
    };

    // 2. Decode Video VAE -> RGB [T, 3, H, W] f32 in [0, 1] (frame-major!)
    let t_v = Instant::now();
    let (vid_tchw, out_t, out_h, out_w) = vvae.decode_video_with_mode(
        ctx,
        &samp.video_latent,
        samp.latent_t,
        samp.lat_h,
        samp.lat_w,
        req.video_vae_int8,
    );
    println!(
        "  [{}] Video VAE decoded ({} frames {}x{}, {}) in {:.3}s",
        req.id,
        out_t,
        out_w,
        out_h,
        if req.video_vae_int8 { "INT8-W8A8" } else { "FP16" },
        t_v.elapsed().as_secs_f64()
    );

    if let Some(ref dump_dir) = req.dump_latent_dir {
        let d = Path::new(dump_dir);
        write_f32_bin(&d.join(format!("{}_video_rgb.bin", req.id)), &vid_tchw)?;
        if let Some((ref left, ref right)) = decoded_audio_opt {
            let mut stereo = Vec::with_capacity(left.len() * 2);
            stereo.extend_from_slice(left);
            stereo.extend_from_slice(right);
            write_f32_bin(&d.join(format!("{}_audio_wav.bin", req.id)), &stereo)?;
        }
    }

    // Optional native QC contact sheet: compose small RGB24 grid on CPU (~3-6 ms) and encode via
    // FFmpeg on a background thread concurrently with GPU BT.709 + DualFfmpegPipe!
    let qc_handle = if let Some(ref qc_spec) = req.qc_sheet_path {
        let t_qc = Instant::now();
        let qc_path = resolve_qc_sheet_path(qc_spec, &req.out_prefix, &req.id);
        let qc_cfg = QcSheetConfig {
            cols: req.qc_grid.0,
            rows: req.qc_grid.1,
            tile_width: req.qc_tile_width,
            draw_labels: req.qc_labels,
        };
        let (qc_rgb, qc_w, qc_h) =
            compose_qc_sheet_rgb24(&vid_tchw, out_t, out_h, out_w, req.fps as u32, &qc_cfg)?;
        let qc_path_bg = qc_path.clone();
        let handle = std::thread::spawn(move || -> Result<f64, String> {
            write_rgb24_image_via_ffmpeg(&qc_path_bg, &qc_rgb, qc_w, qc_h)?;
            Ok(t_qc.elapsed().as_secs_f64())
        });
        Some((qc_path, req.qc_grid, qc_w, qc_h, handle))
    } else {
        None
    };

    // 3. GPU BT.709 Dual Conversion (10-bit 4:4:4 + 8-bit 4:2:0) -> Simultaneous Dual FFmpeg Pipe!
    let t_enc = Instant::now();
    let master_path = PathBuf::from(format!("{}_master_10bit444.mp4", req.out_prefix));
    let preview_path = PathBuf::from(format!("{}_preview_8bit420.mp4", req.out_prefix));
    let export_res: Result<(), String> = (|| {
        let mut pipe = DualFfmpegPipe::spawn(
            &master_path,
            if req.export_preview {
                Some(preview_path.as_path())
            } else {
                None
            },
            wav_path_opt.as_deref(),
            out_w,
            out_h,
            req.fps as u32,
            out_t,
            ctx.device_id,
        )?;

        let hw = out_h * out_w;
        let rgb_frame_gpu = GpuBuf::alloc(3 * hw * 4);
        let yuv444_10_gpu = GpuBuf::alloc(3 * hw * 2);
        let yuv420_8_gpu = GpuBuf::alloc(hw + hw / 2);

        let mut yuv444_host = vec![0u8; 3 * hw * 2];
        let mut yuv420_host = vec![0u8; hw + hw / 2];
        let stream = ctx.compute_stream();

        let frame_elems = 3 * hw;
        for t in 0..out_t {
            // vid_tchw is already frame-major [T, 3, H, W] -> zero CPU transpose!
            let frame_slice = &vid_tchw[t * frame_elems..(t + 1) * frame_elems];
            rgb_frame_gpu.copy_from_host(
                unsafe {
                    std::slice::from_raw_parts(
                        frame_slice.as_ptr() as *const u8,
                        frame_slice.len() * 4,
                    )
                },
                stream,
            );
            cuda_check(
                unsafe {
                    ffi::h3_rgb_to_bt709_dual(
                        ctx.raw,
                        rgb_frame_gpu.ptr as *const f32,
                        yuv444_10_gpu.ptr as *mut u16,
                        yuv420_8_gpu.ptr as *mut u8,
                        out_h as i32,
                        out_w as i32,
                    )
                },
                "rgb_to_bt709_dual",
            );
            yuv444_10_gpu.copy_to_host(&mut yuv444_host, stream);
            if req.export_preview {
                yuv420_8_gpu.copy_to_host(&mut yuv420_host, stream);
            }
            ctx.sync();
            pipe.write_frame(&yuv444_host, &yuv420_host)?;
        }
        pipe.finish()?;
        println!(
            "  [{}] Exported BT.709 Master ({:?}){} in {:.3}s",
            req.id,
            master_path,
            match (req.export_preview, req.video_only) {
                (true, true) => " + Preview (video-only)",
                (true, false) => " + Preview",
                (false, true) => " (video-only)",
                (false, false) => "",
            },
            t_enc.elapsed().as_secs_f64()
        );
        Ok(())
    })();

    if let Some((qc_path, (qc_cols, qc_rows), qc_w, qc_h, handle)) = qc_handle {
        let qc_res = handle
            .join()
            .map_err(|_| "QC sheet writer thread panicked".to_string())?;
        if export_res.is_ok() {
            let qc_secs = qc_res?;
            println!(
                "  [{}] Exported QC sheet ({}x{}, {}x{}) -> {:?} in {:.3}s",
                req.id, qc_cols, qc_rows, qc_w, qc_h, qc_path, qc_secs
            );
        }
    }
    export_res?;

    let mut extracted = Vec::with_capacity(extract_groups.len());
    for group in extract_groups {
        if group.frame_idx >= out_t {
            return Err(format!(
                "cut '{}': requested chain frame {} is outside decoded {} frames",
                req.id, group.frame_idx, out_t
            ));
        }
        let frame = extract_frame_chw_to_hwc(&vid_tchw, group.frame_idx, out_h, out_w);
        if save_chain_frames {
            let png_path =
                PathBuf::from(format!("{}_chain_f{}.png", req.out_prefix, group.frame_idx));
            write_png_from_rgb_f32(&png_path, &frame.rgb_hwc, frame.width, frame.height)?;
            println!(
                "  [{}] Saved chain frame {} -> {:?} (sha256={}...)",
                req.id,
                group.frame_idx,
                png_path,
                &frame.sha256_hex[..12]
            );
        } else {
            println!(
                "  [{}] Extracted chain frame {} ({}x{}, sha256={}...)",
                req.id,
                group.frame_idx,
                frame.width,
                frame.height,
                &frame.sha256_hex[..12]
            );
        }
        extracted.push(frame);
    }

    Ok((extracted, Some(master_path.to_string_lossy().to_string())))
}

/// Execute a batch of 1 or more cuts with optimal RTX 5090 3-phase orchestration:
///   - Phase 1: Qwen3-VL-32B + Video VAE Enc + Audio VAE Enc (loaded ONCE for all cuts, with ref/silence cache!)
///              While Qwen reads disk, disk_busy=true prevents NVMe contention; immediately after Qwen disk load,
///              background RAM preload stages the 19.53 GiB DiT weights during GPU conditioning!
///   - Phase 2: MiniMax H3 DiT + LoRAs (loaded ONCE for all cuts -> 0.0s reload between cuts!)
///   - Phase 3: Video VAE Dec + Audio VAE Dec (loaded ONCE for all cuts -> GPU BT.709 dual FFmpeg!)
/// Persistent DiT + LoRA cache held across jobs by `h3rust worker`.
/// Keeps the LoRA-merged DiT hot in GPU VRAM and retains an immutable pinned-RAM snapshot
/// lazily on first park so subsequent VRAM evictions (for Phase 1 Qwen3-VL) take ~5 ms
/// (zero D2H copy, zero cudaMallocHost) and restores are pure H2D DMA!
pub struct PersistentDitCache {
    pub key: String,
    pub dit: MiniMaxH3Dit,
    pub snapshot: Option<PinnedBuf>,
}

impl PersistentDitCache {
    pub fn make_key(dit_path: &str, loras: &[LoraSpec], offload_override: i32) -> String {
        let mut s = format!("dit={}|off={}", dit_path, offload_override);
        for l in loras {
            s.push_str(&format!(
                "|lora={}:{}:{:?}",
                l.path,
                l.strength.to_bits(),
                l.mode
            ));
        }
        s
    }

    pub fn park_if_resident(&mut self, ctx: &GpuContext, reason: &str) -> Result<bool, String> {
        if self.dit.is_arena_parked() {
            return Ok(false);
        }
        let t0 = Instant::now();
        let (copied, bytes) = self
            .dit
            .park_arena_with_snapshot(ctx, &mut self.snapshot)?;
        if bytes > 0 {
            let gib = bytes as f64 / (1024.0 * 1024.0 * 1024.0);
            if copied {
                println!(
                    "[Resident] Snapshotted & parked DiT arena ({:.2} GiB) to pinned RAM in {:.3}s ({})",
                    gib,
                    t0.elapsed().as_secs_f64(),
                    reason
                );
            } else {
                println!(
                    "[Resident] Released DiT VRAM ({:.2} GiB) in {:.3}s via cached RAM snapshot ({})",
                    gib,
                    t0.elapsed().as_secs_f64(),
                    reason
                );
            }
            Ok(true)
        } else {
            Ok(false)
        }
    }

    pub fn ensure_on_gpu(&mut self, ctx: &GpuContext) -> Result<f64, String> {
        if !self.dit.is_arena_parked() {
            return Ok(0.0);
        }
        let snap = self
            .snapshot
            .as_ref()
            .ok_or_else(|| "resident DiT arena parked without snapshot".to_string())?;
        let t0 = Instant::now();
        self.dit.unpark_arena_from_snapshot(ctx, snap)?;
        Ok(t0.elapsed().as_secs_f64())
    }
}

/// Full 3-phase multi-cut pipeline (one-shot CLI mode: drops all models before exit).
pub fn run_cuts(
    models: &ModelPaths,
    loras: &[LoraSpec],
    cuts: &[CutRequest],
    device: Option<i32>,
) -> Result<(), String> {
    if cuts.is_empty() {
        return Err("No cuts specified".to_string());
    }
    for cut in cuts {
        validate_cut(cut)?;
        check_ref2va_visual_guard(models, loras, cut, cut.strict_ref_guard)?;
    }
    let ctx = GpuContext::create(device);
    let total_vram_gib = ctx.total_vram as f64 / (1024.0 * 1024.0 * 1024.0);
    let mut ring = if total_vram_gib < 20.0 {
        PinnedRingLoader::new_compact()
    } else {
        PinnedRingLoader::new_rtx5090_default()
    };
    let mut cache: Option<PersistentDitCache> = None;
    run_cuts_with_cache_inner(
        &ctx,
        &mut ring,
        &mut cache,
        models,
        loras,
        cuts,
        false,
        None,
        None,
        None,
        false,
        true,
    )
}

/// Full 3-phase pipeline that optionally keeps the LoRA-merged DiT resident across calls
/// (`keep_resident = true` for `h3rust worker`).
pub fn run_cuts_with_cache(
    ctx: &GpuContext,
    ring: &mut PinnedRingLoader,
    dit_cache: &mut Option<PersistentDitCache>,
    models: &ModelPaths,
    loras: &[LoraSpec],
    cuts: &[CutRequest],
    keep_resident: bool,
) -> Result<(), String> {
    run_cuts_with_cache_inner(
        ctx,
        ring,
        dit_cache,
        models,
        loras,
        cuts,
        keep_resident,
        None,
        None,
        None,
        false,
        false,
    )
}

#[allow(clippy::too_many_arguments)]
fn run_cuts_with_cache_inner(
    ctx: &GpuContext,
    ring: &mut PinnedRingLoader,
    dit_cache: &mut Option<PersistentDitCache>,
    models: &ModelPaths,
    loras: &[LoraSpec],
    cuts: &[CutRequest],
    keep_resident: bool,
    mut chain_store: Option<&mut ChainedFrameStore>,
    wave_extract_reqs: Option<&HashMap<usize, Vec<ChainExtractGroup>>>,
    wave_orig_indices: Option<&[usize]>,
    save_chain_frames: bool,
    prevalidated: bool,
) -> Result<(), String> {
    if cuts.is_empty() {
        return Err("No cuts specified".to_string());
    }
    if !prevalidated {
        for cut in cuts {
            validate_cut(cut)?;
            check_ref2va_visual_guard(models, loras, cut, cut.strict_ref_guard)?;
        }
    }
    let t_total = Instant::now();
    println!(
        "=== h3rust Engine | GPU {}: {} (SM {}.{}, free VRAM {:.2} GiB) | {} cut(s){} ===",
        ctx.device_id,
        ctx.device_name,
        ctx.sm_major,
        ctx.sm_minor,
        ctx.free_vram() as f64 / (1024.0 * 1024.0 * 1024.0),
        cuts.len(),
        if keep_resident { " | resident mode" } else { "" }
    );

    let offload_ov = crate::dit::OFFLOAD_LAYERS_OVERRIDE.load(Ordering::Relaxed);
    let wanted_dit_key = PersistentDitCache::make_key(&models.dit_path, loras, offload_ov);

    // If a different model/LoRA/offload config was cached, drop it right away to free VRAM.
    if dit_cache.as_ref().is_some_and(|c| c.key != wanted_dit_key) {
        println!("[Resident] Model or LoRA changed -> unloading previous resident DiT");
        *dit_cache = None;
    }

    let disk_busy = Arc::new(AtomicBool::new(true));

    // ------------------------------------------------------------------------
    // PHASE 1: Conditioning (check full PreparedCut disk cache first!)
    // On 100% cache hit (e.g. seed retakes), skips Video VAE Enc, Audio VAE Enc,
    // AND Qwen3-VL-32B completely -> Phase 1 completes in <0.2s!
    // ------------------------------------------------------------------------
    let t_p1 = Instant::now();
    let mut prepared_slots: Vec<Option<PreparedCut>> = (0..cuts.len()).map(|_| None).collect();
    let mut miss_entries: Vec<(usize, &CutRequest, Option<(String, String)>)> = Vec::new();
    let mut cache_hits = 0usize;

    for (idx, cut) in cuts.iter().enumerate() {
        let use_disk_cache = !cut.context_windows && cut.guide_video.is_none();
        if use_disk_cache {
            if let Some(ref cache_dir) = cut.cond_cache_dir {
                let chain_hashes = chain_store.as_deref().map(|s| s.hashes());
                let key = cond_cache::prepared_cut_cache_key(models, cut, chain_hashes)?;
                if let Some(payload) = cond_cache::load_prepared_cut_cache(cache_dir, &key) {
                    let (cond_video_rows, cond_audio_rows) = build_cond_rows(
                        &payload.keyframes,
                        &payload.refs,
                        cut.visual_cond_noise_aug,
                        cut.ref_cond_noise_aug,
                        cut.audio_cond_noise_aug,
                        cut.seed,
                    );
                    println!(
                        "  [{}] Phase 1 CACHE HIT (cond_{}...) -> skipping Media Enc & Qwen3-VL!",
                        cut.id,
                        &key[..12]
                    );
                    prepared_slots[idx] = Some(PreparedCut {
                        req: cut.clone(),
                        frame_count: payload.frame_count,
                        latent_t: payload.latent_t,
                        lat_h: payload.lat_h,
                        lat_w: payload.lat_w,
                        audio_t: payload.audio_t,
                        qwen_pos_bf16: payload.qwen_pos_bf16,
                        text_len_pos: payload.text_len_pos,
                        tags_pos: payload.tags_pos,
                        window_qwen_pos: Vec::new(),
                        window_refs: Vec::new(),
                        qwen_neg_bf16: payload.qwen_neg_bf16,
                        text_len_neg: payload.text_len_neg,
                        tags_neg: payload.tags_neg,
                        keyframes: payload.keyframes,
                        refs: payload.refs,
                        cond_video_rows,
                        cond_audio_rows,
                        locked_audio_latent: payload.locked_audio_latent,
                    });
                    cache_hits += 1;
                    continue;
                }
                miss_entries.push((idx, cut, Some((cache_dir.clone(), key))));
                continue;
            }
        }
        miss_entries.push((idx, cut, None));
    }

    let mut dit_preload = if !miss_entries.is_empty() {
        // Phase 1 cache miss needs VRAM for Video VAE Enc + Qwen3-VL-32B (~15 GiB):
        // park resident DiT arena to pinned host RAM so we skip disk load + LoRA merge in Phase 2!
        if let Some(cached) = dit_cache.as_mut() {
            if let Err(e) = cached.park_if_resident(ctx, "Phase 1 Qwen3-VL") {
                println!(
                    "[Resident] Pinned RAM park unavailable ({}) -> dropping cached DiT before Phase 1",
                    e
                );
                *dit_cache = None;
            }
        }

        let mut cache = ConditionCache::default();
        // Pre-load disk-cached silence latents so --silence cuts don't load Audio VAE on cache hit!
        for (_, c, _) in &miss_entries {
            if c.silence || c.lock_audio_wav.is_some() {
                if let Some(ref dir) = c.cond_cache_dir {
                    let (_, _, audio_t) = temporal_shape(c.frames, c.fps);
                    if !cache.silence_audio.contains_key(&audio_t) {
                        let skey = cond_cache::silence_latent_cache_key(&models.audio_vae_path, audio_t);
                        if let Some(z) = cond_cache::load_silence_latent_cache(dir, &skey, audio_t) {
                            println!(
                                "[Phase 1a] Loaded disk-cached silence latent (audio_t={}) -> skipped Audio VAE encode",
                                audio_t
                            );
                            cache.silence_audio.insert(audio_t, z);
                        }
                    }
                }
            }
        }

        // Check whether any cache-miss cut needs Video VAE Encoder or Audio VAE Encoder
        let need_vvae_enc = miss_entries.iter().any(|(_, c, _)| {
            !c.ref_images.is_empty()
                || !c.ref_videos.is_empty()
                || c.first_key.is_some()
                || c.last_key.is_some()
                || !c.guide_keys.is_empty()
                || c.guide_video.is_some()
                || c.cw_windows
                    .iter()
                    .any(|w| !w.ref_images.is_empty() || !w.ref_videos.is_empty())
        });
        let need_avae_enc = miss_entries.iter().any(|(_, c, _)| {
            let (_, _, audio_t) = temporal_shape(c.frames, c.fps);
            let silence_needs_enc = c.silence && !cache.silence_audio.contains_key(&audio_t);
            c.dialogue_wav.is_some()
                || c.lock_audio_wav.is_some()
                || silence_needs_enc
                || !c.ref_audios.is_empty()
                || !c.ref_video_audios.is_empty()
                || c.guide_video.is_some()
        });

        // PHASE 1a: Media Encoders (Video VAE Enc + Audio VAE Enc only -> <2 GiB base VRAM!)
        let vvae_enc = if need_vvae_enc {
            let t = Instant::now();
            let v = VideoVae::load(ctx, ring, &models.video_vae_path, true, false)?;
            println!("[Phase 1a] Loaded Video VAE (encoder) in {:.3}s", t.elapsed().as_secs_f64());
            Some(v)
        } else {
            None
        };
        let avae_enc = if need_avae_enc {
            let t = Instant::now();
            let a = AudioVae::load(ctx, ring, &models.audio_vae_path, true)?;
            println!("[Phase 1a] Loaded Audio VAE (encoder) in {:.3}s", t.elapsed().as_secs_f64());
            Some(a)
        } else {
            None
        };

        let mut media_preps: Vec<(usize, MediaPreparedCut, Option<(String, String)>)> =
            Vec::with_capacity(miss_entries.len());
        for (idx, cut, cache_info) in miss_entries {
            let tc = Instant::now();
            let m = prepare_cut_media(
                ctx,
                vvae_enc.as_ref(),
                avae_enc.as_ref(),
                &models.video_vae_path,
                &models.audio_vae_path,
                &mut cache,
                cut,
                chain_store.as_deref(),
            )?;
            println!(
                "  [{}] Encoded media (refs={}, keyframes={}) in {:.3}s",
                cut.id,
                m.refs.len(),
                m.keyframes.len(),
                tc.elapsed().as_secs_f64()
            );
            media_preps.push((idx, m, cache_info));
        }
        drop(vvae_enc);
        drop(avae_enc);

        // PHASE 1b: Qwen3-VL-32B Text + Vision Conditioning
        let tok = QwenTokenizer::load(&models.tokenizer_dir)?;
        let t_qload = Instant::now();
        let qwen = Qwen3VL32B::load(ctx, ring, &models.qwen_path)?;
        if qwen.offloaded_layers.is_empty() {
            println!(
                "[Phase 1b] Loaded Qwen3-VL-32B ({} layers, all VRAM resident) in {:.3}s",
                qwen.num_layers,
                t_qload.elapsed().as_secs_f64()
            );
        } else {
            println!(
                "[Phase 1b] Loaded Qwen3-VL-32B ({} layers: {} VRAM resident + {} pinned-RAM async offload) in {:.3}s",
                qwen.num_layers,
                qwen.resident_layers,
                qwen.offloaded_layers.len(),
                t_qload.elapsed().as_secs_f64()
            );
        }

        disk_busy.store(false, Ordering::SeqCst);
        let preload = if media_preps.len() > 1 && dit_cache.is_none() {
            Some(BackgroundRamPreload::spawn(
                PathBuf::from(&models.dit_path),
                Arc::clone(&disk_busy),
                8,
            ))
        } else {
            None
        };

        for (idx, m, cache_info) in media_preps {
            let tc = Instant::now();
            let p = encode_cut_qwen(ctx, &qwen, &tok, m);
            println!(
                "  [{}] Qwen3-VL encoded (text_len={}) in {:.3}s",
                p.req.id,
                p.text_len_pos,
                tc.elapsed().as_secs_f64()
            );
            if let Some((ref dir, ref key)) = cache_info {
                let payload = cond_cache::CachedPreparedPayload {
                    frame_count: p.frame_count,
                    latent_t: p.latent_t,
                    lat_h: p.lat_h,
                    lat_w: p.lat_w,
                    audio_t: p.audio_t,
                    qwen_pos_bf16: p.qwen_pos_bf16.clone(),
                    text_len_pos: p.text_len_pos,
                    tags_pos: p.tags_pos.clone(),
                    qwen_neg_bf16: p.qwen_neg_bf16.clone(),
                    text_len_neg: p.text_len_neg,
                    tags_neg: p.tags_neg.clone(),
                    keyframes: p.keyframes.iter().map(|kf| KeyframeCond {
                        resolved_frame_index: kf.resolved_frame_index,
                        video_latent: kf.video_latent.clone(),
                        audio_latent: kf.audio_latent.clone(),
                    }).collect(),
                    refs: p.refs.iter().map(|blk| match blk {
                        RefBlock::Image { latent, lh, lw } => RefBlock::Image {
                            latent: latent.clone(),
                            lh: *lh,
                            lw: *lw,
                        },
                        RefBlock::Audio { audio_latent, rt } => RefBlock::Audio {
                            audio_latent: audio_latent.clone(),
                            rt: *rt,
                        },
                        RefBlock::VideoAudio {
                            latent,
                            vt,
                            lh,
                            lw,
                            audio_latent,
                            rt,
                        } => RefBlock::VideoAudio {
                            latent: latent.clone(),
                            vt: *vt,
                            lh: *lh,
                            lw: *lw,
                            audio_latent: audio_latent.clone(),
                            rt: *rt,
                        },
                    }).collect(),
                    locked_audio_latent: p.locked_audio_latent.clone(),
                };
                match cond_cache::save_prepared_cut_cache(dir, key, &payload) {
                    Ok(saved) => println!("  [{}] Saved Phase 1 cache -> {}", p.req.id, saved.display()),
                    Err(e) => eprintln!("  [{}] Warning: failed to save Phase 1 cache: {}", p.req.id, e),
                }
            }
            prepared_slots[idx] = Some(p);
        }
        drop(qwen);
        preload
    } else {
        disk_busy.store(false, Ordering::SeqCst);
        None
    };

    let prepared: Vec<PreparedCut> = prepared_slots.into_iter().map(|s| s.unwrap()).collect();
    if cache_hits == cuts.len() {
        println!(
            "[Phase 1] Done in {:.3}s ({}/{} disk cache hit — skipped VAEs & Qwen3-VL!)",
            t_p1.elapsed().as_secs_f64(),
            cache_hits,
            cuts.len()
        );
    } else {
        println!(
            "[Phase 1] Done in {:.3}s ({}/{} disk cache hit)",
            t_p1.elapsed().as_secs_f64(),
            cache_hits,
            cuts.len()
        );
    }

    crate::cuda_mem::check_cancelled("Phase 1 -> Phase 2")?;

    // ------------------------------------------------------------------------
    // PHASE 2: MiniMax H3 DiT Sampling (Resident across cuts & worker jobs!)
    // ------------------------------------------------------------------------
    let t_p2 = Instant::now();
    let mut dit_reused = false;
    if let Some(cached) = dit_cache.as_mut().filter(|c| c.key == wanted_dit_key) {
        match cached.ensure_on_gpu(ctx) {
            Ok(unpark_sec) => {
                drop(dit_preload.take());
                dit_reused = true;
                if unpark_sec > 0.0 {
                    println!(
                        "[Phase 2] Restored resident MiniMax H3 DiT [{}] from pinned RAM in {:.3}s (skipped disk load & LoRA merge!)",
                        cached.dit.weight_format.label(),
                        unpark_sec
                    );
                } else {
                    println!(
                        "[Phase 2] Reused resident MiniMax H3 DiT [{}] on GPU in 0.000s (skipped disk load & LoRA merge!)",
                        cached.dit.weight_format.label()
                    );
                }
            }
            Err(e) => {
                println!(
                    "[Resident] Could not restore DiT to VRAM ({}) -> reloading with current free VRAM",
                    e
                );
                *dit_cache = None;
            }
        }
    }
    if !dit_reused {
        *dit_cache = None;
        let t_dload = Instant::now();
        let mut dit = if let Some(preload) = dit_preload {
            match preload.join() {
                Ok(host_model) => MiniMaxH3Dit::load_from_host_ram(ctx, ring, &host_model)?,
                Err(_) => MiniMaxH3Dit::load(ctx, ring, &models.dit_path)?,
            }
        } else {
            MiniMaxH3Dit::load(ctx, ring, &models.dit_path)?
        };
        if dit.offloaded_layers.is_empty() {
            println!(
                "[Phase 2] Loaded MiniMax H3 DiT [{}] ({} layers, all VRAM resident) in {:.3}s",
                dit.weight_format.label(),
                dit.num_layers,
                t_dload.elapsed().as_secs_f64()
            );
        } else {
            println!(
                "[Phase 2] Loaded MiniMax H3 DiT [{}] ({} layers: {} VRAM resident + {} pinned-RAM async offload) in {:.3}s",
                dit.weight_format.label(),
                dit.num_layers,
                dit.resident_layers,
                dit.offloaded_layers.len(),
                t_dload.elapsed().as_secs_f64()
            );
        }
        if !loras.is_empty() {
            let t_lora = Instant::now();
            dit.apply_loras(ctx, loras)?;
            println!(
                "[Phase 2] Applied {} LoRA(s) in {:.3}s",
                loras.len(),
                t_lora.elapsed().as_secs_f64()
            );
        }
        *dit_cache = Some(PersistentDitCache {
            key: wanted_dit_key,
            dit,
            snapshot: None,
        });
    }

    let mut sampled: Vec<SampledCut> = Vec::with_capacity(prepared.len());
    {
        let dit_ref = &dit_cache.as_ref().unwrap().dit;
        for prep in &prepared {
            sampled.push(sample_cut(ctx, dit_ref, prep)?);
        }
    }
    if !keep_resident {
        *dit_cache = None;
    }
    println!("[Phase 2] Done in {:.3}s", t_p2.elapsed().as_secs_f64());

    crate::cuda_mem::check_cancelled("Phase 2 -> Phase 3")?;

    // ------------------------------------------------------------------------
    // PHASE 3: Decode & Simultaneous Dual BT.709 FFmpeg Export
    // ------------------------------------------------------------------------
    let any_decode = sampled.iter().any(|s| !s.req.skip_decode);
    if any_decode {
        let any_vae_int8 = sampled.iter().any(|s| !s.req.skip_decode && s.req.video_vae_int8);
        let any_audio_decode = sampled.iter().any(|s| !s.req.skip_decode && !s.req.video_only);
        if keep_resident {
            let free_gib = ctx.free_vram() as f64 / (1024.0 * 1024.0 * 1024.0);
            // VideoVae INT8 keeps both FP16 arena (~4.5 GiB) + INT8 linear copies (~2.25 GiB)
            // + optional AudioVae (~0.76 GiB) + decode scratch (~2.35 GiB) + NVENC (~0.4 GiB) ≈ 10.3 GiB peak.
            // FP16 VideoVae skips the +2.25 GiB INT8 copies ≈ 7.9 GiB peak.
            // Skip ~0.8 GiB AudioVae VRAM headroom when all cuts are --video-only.
            let audio_gib = if any_audio_decode { 0.8 } else { 0.0 };
            let needed_gib = (if any_vae_int8 { 11.0 } else { 8.7 }) + audio_gib;
            if free_gib < needed_gib {
                if let Some(cached) = dit_cache.as_mut() {
                    if let Err(e) = cached.park_if_resident(ctx, "Phase 3 VAE Decode") {
                        println!(
                            "[Resident] Pinned RAM park unavailable ({}) -> dropping cached DiT before Phase 3",
                            e
                        );
                        *dit_cache = None;
                    }
                }
            }
        }
        let t_p3 = Instant::now();
        let t_vdec_l = Instant::now();
        let vvae_dec = VideoVae::load_with_opts(ctx, ring, &models.video_vae_path, false, true, any_vae_int8)?;
        let avae_dec = if any_audio_decode {
            Some(AudioVae::load(ctx, ring, &models.audio_vae_path, false)?)
        } else {
            None
        };
        println!(
            "[Phase 3] Loaded Video VAE (dec{}){} in {:.3}s",
            if any_vae_int8 { ", INT8-W8A8 ready" } else { ", FP16" },
            if avae_dec.is_some() { " + Audio VAE (dec)" } else { " (video-only, Audio VAE skipped)" },
            t_vdec_l.elapsed().as_secs_f64()
        );
        for (local_idx, s) in sampled.iter().enumerate() {
            let orig_idx = wave_orig_indices.map(|wi| wi[local_idx]).unwrap_or(local_idx);
            let extract_groups: &[ChainExtractGroup] = wave_extract_reqs
                .and_then(|m| m.get(&orig_idx))
                .map(|v| v.as_slice())
                .unwrap_or(&[]);
            let (extracted, master_path_opt) = decode_and_export_cut(
                ctx,
                &vvae_dec,
                avae_dec.as_ref(),
                s,
                extract_groups,
                save_chain_frames,
            )?;
            if let Some(store) = chain_store.as_deref_mut() {
                if let Some(mp) = master_path_opt {
                    store.register_master(&s.req.id, mp);
                }
                for (group, frame) in extract_groups.iter().zip(extracted.into_iter()) {
                    store.register_frame(group, frame);
                }
            }
        }
        drop(vvae_dec);
        drop(avae_dec);
        println!("[Phase 3] Done in {:.3}s", t_p3.elapsed().as_secs_f64());

        // Lazy unpark: if DiT had to park for Phase 3 (e.g. 16 GiB GPU), keep it parked in
        // pinned RAM until the next Phase 2 so prompt edits never bounce VRAM->RAM->VRAM!
        if keep_resident {
            if let Some(cached) = dit_cache.as_ref() {
                if cached.dit.is_arena_parked() {
                    println!(
                        "[Resident] Keeping DiT arena parked in pinned RAM until next Phase 2 (avoids redundant bounce)"
                    );
                }
            }
        }
    }

    println!(
        "=== ALL {} CUT(S) COMPLETED IN {:.3}s ===",
        cuts.len(),
        t_total.elapsed().as_secs_f64()
    );
    Ok(())
}

/// Multi-wave orchestrator for manifests with `cut:<id>:<selector>` dependencies.
/// Zero-overhead fast path: manifests with no `cut:` references execute via `run_cuts` identically.
pub fn run_cuts_waves(
    models: &ModelPaths,
    loras: &[LoraSpec],
    cuts: &[CutRequest],
    device: Option<i32>,
    save_chain_frames: bool,
) -> Result<(), String> {
    if cuts.is_empty() {
        return Err("No cuts specified".to_string());
    }
    // Pre-flight static validation BEFORE CUDA initialization (< 1 ms fail-fast)
    for cut in cuts {
        validate_cut(cut)?;
        check_ref2va_visual_guard(models, loras, cut, cut.strict_ref_guard)?;
    }
    let plan = plan_manifest_waves(cuts)?;

    if plan.waves.len() == 1 {
        return run_cuts(models, loras, cuts, device);
    }

    println!(
        "=== h3rust Chained Manifest | {} cut(s) scheduled into {} topological wave(s) ===",
        cuts.len(),
        plan.waves.len()
    );
    for (w_idx, w_cuts) in plan.waves.iter().enumerate() {
        let names: Vec<&str> = w_cuts.iter().map(|&i| cuts[i].id.as_str()).collect();
        println!("  Wave {}: [{}]", w_idx, names.join(", "));
    }

    crate::cuda_mem::check_cancelled("Before wave execution")?;

    let ctx = GpuContext::create(device);
    let total_vram_gib = ctx.total_vram as f64 / (1024.0 * 1024.0 * 1024.0);
    let mut ring = if total_vram_gib < 20.0 {
        PinnedRingLoader::new_compact()
    } else {
        PinnedRingLoader::new_rtx5090_default()
    };
    let mut dit_cache: Option<PersistentDitCache> = None;
    let mut chain_store = ChainedFrameStore::default();
    let t_manifest = Instant::now();

    for (w_idx, wave_indices) in plan.waves.iter().enumerate() {
        crate::cuda_mem::check_cancelled(&format!("Before Wave {}", w_idx))?;
        let keep_resident = w_idx + 1 < plan.waves.len();
        let wave_cuts = materialize_wave_cuts(cuts, wave_indices, &chain_store)?;
        println!(
            "--- Wave {}/{}: {} cut(s) (keep_resident={}) ---",
            w_idx + 1,
            plan.waves.len(),
            wave_cuts.len(),
            keep_resident
        );
        run_cuts_with_cache_inner(
            &ctx,
            &mut ring,
            &mut dit_cache,
            models,
            loras,
            &wave_cuts,
            keep_resident,
            Some(&mut chain_store),
            Some(&plan.extract_plan),
            Some(wave_indices.as_slice()),
            save_chain_frames,
            true,
        )?;
        chain_store.gc_after_wave(w_idx);
    }

    drop(dit_cache);
    drop(chain_store);
    println!(
        "=== CHAINED MANIFEST ({} CUT(S), {} WAVE(S)) COMPLETED IN {:.3}s ===",
        cuts.len(),
        plan.waves.len(),
        t_manifest.elapsed().as_secs_f64()
    );
    Ok(())
}

pub struct ParsedManifest {
    pub models: ModelPaths,
    pub loras: Vec<LoraSpec>,
    pub cuts: Vec<CutRequest>,
    pub save_chain_frames: bool,
}

pub fn parse_manifest_json(raw: &str) -> Result<ParsedManifest, String> {
    let root = json::parse_json(raw)?;
    let obj = root.as_object().ok_or("manifest root must be JSON object")?;

    let get_str = |m: &HashMap<String, JsonValue>, k: &str| -> Option<String> {
        m.get(k).and_then(|v| v.as_str()).map(|s| s.to_string())
    };
    let get_usize = |m: &HashMap<String, JsonValue>, k: &str| -> Option<usize> {
        m.get(k).and_then(|v| v.as_i64()).map(|n| n as usize)
    };
    let get_f64 = |m: &HashMap<String, JsonValue>, k: &str| -> Option<f64> {
        m.get(k).and_then(|v| v.as_f64())
    };
    let get_bool = |m: &HashMap<String, JsonValue>, k: &str| -> Option<bool> {
        m.get(k).and_then(|v| v.as_bool())
    };
    let get_str_arr = |m: &HashMap<String, JsonValue>, k: &str| -> Vec<String> {
        m.get(k)
            .and_then(|v| v.as_array())
            .map(|arr| {
                arr.iter()
                    .filter_map(|x| x.as_str().map(|s| s.to_string()))
                    .collect()
            })
            .unwrap_or_default()
    };

    let mut models = ModelPaths::default();
    if let Some(m) = get_str(obj, "model") {
        models.dit_path = resolve_model_path(&m);
    }
    if let Some(p) = get_str(obj, "qwen_path") {
        models.qwen_path = p;
    }
    if let Some(p) = get_str(obj, "video_vae_path") {
        models.video_vae_path = p;
    }
    if let Some(p) = get_str(obj, "audio_vae_path") {
        models.audio_vae_path = p;
    }
    if let Some(p) = get_str(obj, "tokenizer_dir") {
        models.tokenizer_dir = p;
    }

    let mut loras: Vec<LoraSpec> = Vec::new();
    if let Some(arr) = obj.get("loras").and_then(|v| v.as_array()) {
        for item in arr {
            if let Some(s) = item.as_str() {
                loras.push(parse_lora_spec(s)?);
            } else if let Some(lo) = item.as_object() {
                let path = get_str(lo, "path").ok_or("lora object missing 'path'")?;
                let strength = get_f64(lo, "strength").unwrap_or(1.0) as f32;
                let mode = if let Some(m) = get_str(lo, "mode") {
                    match m.as_str() {
                        "comfy" | "merge" => LoraMode::ComfyMerge,
                        "bypass" => LoraMode::Bypass,
                        "f32merge" => LoraMode::F32Merge,
                        other => return Err(format!("invalid lora mode '{}'", other)),
                    }
                } else if lo.get("merge").and_then(|v| v.as_bool()) == Some(false) {
                    LoraMode::Bypass
                } else {
                    LoraMode::ComfyMerge
                };
                loras.push(LoraSpec {
                    path,
                    strength,
                    mode,
                });
            }
        }
    }

    let parse_sigmas_json = |m: &HashMap<String, JsonValue>| -> Result<Option<Vec<f64>>, String> {
        let Some(v) = m.get("sigmas") else {
            return Ok(None);
        };
        if let Some(s) = v.as_str() {
            return Ok(Some(parse_sigmas_str(s)?));
        }
        if let Some(arr) = v.as_array() {
            let mut out = Vec::with_capacity(arr.len());
            for x in arr {
                let f = x.as_f64().ok_or("sigmas array must contain numbers")?;
                out.push(f);
            }
            if out.len() < 2 {
                return Err("sigmas array must have at least 2 values".to_string());
            }
            return Ok(Some(out));
        }
        Err("'sigmas' must be a comma-separated string or array of numbers".to_string())
    };

    // Project-wide defaults (fixed project resolution & fps, e.g. 1280x704 @ 24fps, default Express 3!)
    let mut base = CutRequest::default();
    if let Some(p) = get_str(obj, "preset") {
        base.apply_preset(&p)?;
    }
    if let Some(v) = get_usize(obj, "width") { base.width = v; }
    if let Some(v) = get_usize(obj, "height") { base.height = v; }
    if let Some(v) = get_usize(obj, "fps") { base.fps = v; }
    if let Some(v) = get_usize(obj, "frames") { base.frames = v; }
    if let Some(v) = get_usize(obj, "steps") {
        base.steps = v;
        if obj.get("sigmas").is_none() && obj.get("preset").is_none() {
            base.manual_sigmas = None;
            if base.scheduler == "manual" {
                base.scheduler = "simple".to_string();
            }
        }
    }
    if let Some(v) = get_str(obj, "sampler") { base.sampler = v; }
    if let Some(v) = get_str(obj, "scheduler") {
        base.scheduler = v;
        if base.scheduler != "manual" && obj.get("sigmas").is_none() {
            base.manual_sigmas = None;
        }
    }
    if let Some(ms) = parse_sigmas_json(obj)? {
        base.steps = ms.len() - 1;
        base.manual_sigmas = Some(ms);
        base.scheduler = "manual".to_string();
    }
    if let Some(v) = get_f64(obj, "cfg") { base.cfg = v as f32; }
    if let Some(v) = get_f64(obj, "shift_video") { base.shift_video = v; }
    if let Some(v) = get_f64(obj, "shift_audio") { base.shift_audio = v; }
    if let Some(v) = get_f64(obj, "visual_cond_noise_aug") { base.visual_cond_noise_aug = v; }
    if let Some(v) = get_f64(obj, "audio_cond_noise_aug") { base.audio_cond_noise_aug = v; }
    if get_bool(obj, "no_cond_noise_aug") == Some(true) {
        base.visual_cond_noise_aug = 1.0;
        base.audio_cond_noise_aug = 1.0;
    }
    if let Some(v) = get_f64(obj, "ref_cond_noise_aug") { base.ref_cond_noise_aug = Some(v); }
    if let Some(v) = get_str(obj, "ref_image_size") { base.ref_image_size = v; }
    if let Some(v) = get_f64(obj, "ref_image_scale") { base.ref_image_scale = v as f32; }
    if let Some(v) = get_f64(obj, "ref_rope_t_gap") { base.ref_rope_t_gap = v; }
    if let Some(v) = get_bool(obj, "fl2va_mode") { base.is_fl2va_mode = v; }
    if let Some(v) = get_bool(obj, "strict_ref_guard") { base.strict_ref_guard = v; }
    if let Some(v) = get_bool(obj, "use_sparse_attn") { base.use_sparse_attn = v; }
    if let Some(v) = get_f64(obj, "sparse_tau") { base.sparse_tau = v as f32; }
    if let Some(v) = get_usize(obj, "dense_head_blocks") { base.dense_head_blocks = v; }
    if let Some(v) = get_bool(obj, "dense_first_step") { base.dense_first_step = v; }
    if let Some(v) = get_bool(obj, "fp8_pv") {
        base.fp8_pv_mode = if v { Fp8PvMode::All } else { Fp8PvMode::Off };
    } else if let Some(s) = get_str(obj, "fp8_pv").or_else(|| get_str(obj, "fp8_pv_mode")) {
        base.fp8_pv_mode = match s.to_ascii_lowercase().as_str() {
            "step0" | "hybrid" => Fp8PvMode::Step0Only,
            "all" | "on" | "true" => Fp8PvMode::All,
            "off" | "none" | "false" => Fp8PvMode::Off,
            "fp8++" | "fp8_attn" | "mma_fp8" | "fp8qkpv" => Fp8PvMode::Fp8QkPv,
            "fp8++_hq" | "fp8_hq" | "dense_fp8_hq" | "fp8-hq" => Fp8PvMode::Fp8QkPvDetailBf16,
            _ => return Err(format!("invalid fp8_pv_mode '{}'", s)),
        };
    }
    if get_bool(obj, "dense_fp8") == Some(true) {
        base.use_sparse_attn = true;
        base.fp8_pv_mode = Fp8PvMode::Fp8QkPv;
        base.sparse_tau = 0.0;
        base.previz_band_sec = 0.0;
        base.pv_skip_log2 = -1000.0;
    }
    if get_bool(obj, "dense_fp8_hq") == Some(true) {
        base.use_sparse_attn = true;
        base.fp8_pv_mode = Fp8PvMode::Fp8QkPvDetailBf16;
        base.sparse_tau = 0.0;
        base.previz_band_sec = 0.0;
        base.pv_skip_log2 = -1000.0;
    }
    if let Some(v) = get_bool(obj, "torch_rng") { base.use_torch_rng = v; }
    if let Some(v) = get_f64(obj, "pv_skip_log2") { base.pv_skip_log2 = v as f32; }
    if let Some(v) = get_f64(obj, "previz_band_sec") { base.previz_band_sec = v as f32; }
    if let Some(v) = get_f64(obj, "previz_scale") { base.previz_scale = v as f32; }
    if let Some(v) = get_bool(obj, "video_vae_int8") { base.video_vae_int8 = v; }
    if let Some(v) = get_str(obj, "cond_cache_dir") { base.cond_cache_dir = Some(v); }
    if let Some(v) = get_bool(obj, "export_preview") { base.export_preview = v; }
    if let Some(v) = get_bool(obj, "video_only") { base.video_only = v; }
    if let Some(v) = get_str(obj, "qc_sheet") {
        let trimmed = v.trim();
        if !trimmed.is_empty() {
            base.qc_sheet_path = Some(trimmed.to_string());
        }
    }
    if let Some(v) = get_str(obj, "qc_grid") { base.qc_grid = parse_qc_grid(&v)?; }
    if let Some(v) = get_usize(obj, "qc_tile_width") { base.qc_tile_width = v; }
    if let Some(v) = get_bool(obj, "qc_labels") { base.qc_labels = v; }
    if let Some(v) = get_usize(obj, "guide_video_frames") { base.guide_video_frames = v; }
    let save_chain_frames = get_bool(obj, "save_chain_frames").unwrap_or(false);
    let shared_ref_images = get_str_arr(obj, "shared_ref_images");
    for p in &shared_ref_images {
        if p.starts_with("cut:") {
            return Err(format!(
                "cut reference '{}' is not allowed in 'shared_ref_images' (would create a self-reference/cycle)",
                p
            ));
        }
    }

    let cuts_arr = obj
        .get("cuts")
        .and_then(|v| v.as_array())
        .ok_or("manifest missing 'cuts' array")?;

    let mut cuts = Vec::with_capacity(cuts_arr.len());
    for (idx, item) in cuts_arr.iter().enumerate() {
        let co = item.as_object().ok_or("each cut must be a JSON object")?;
        let mut c = base.clone();
        c.id = get_str(co, "id").unwrap_or_else(|| format!("cut_{:03}", idx + 1));
        c.prompt = crate::tokenizer::normalize_prompt_text(&get_str(co, "prompt").unwrap_or_default());
        c.negative_prompt = get_str(co, "negative_prompt").map(|s| crate::tokenizer::normalize_prompt_text(&s));
        if let Some(p) = get_str(co, "preset") { c.apply_preset(&p)?; }
        if let Some(v) = get_usize(co, "width") { c.width = v; }
        if let Some(v) = get_usize(co, "height") { c.height = v; }
        if let Some(v) = get_usize(co, "frames") { c.frames = v; }
        if let Some(v) = get_usize(co, "steps") {
            c.steps = v;
            if co.get("sigmas").is_none() && co.get("preset").is_none() {
                c.manual_sigmas = None;
                if c.scheduler == "manual" {
                    c.scheduler = "simple".to_string();
                }
            }
        }
        if let Some(v) = get_str(co, "sampler") { c.sampler = v; }
        if let Some(v) = get_str(co, "scheduler") {
            c.scheduler = v;
            if c.scheduler != "manual" && co.get("sigmas").is_none() {
                c.manual_sigmas = None;
            }
        }
        if let Some(ms) = parse_sigmas_json(co)? {
            c.steps = ms.len() - 1;
            c.manual_sigmas = Some(ms);
            c.scheduler = "manual".to_string();
        }
        if let Some(v) = get_bool(co, "dense_first_step") { c.dense_first_step = v; }
        if let Some(v) = get_bool(co, "fp8_pv") {
            c.fp8_pv_mode = if v { Fp8PvMode::All } else { Fp8PvMode::Off };
        } else if let Some(s) = get_str(co, "fp8_pv").or_else(|| get_str(co, "fp8_pv_mode")) {
            c.fp8_pv_mode = match s.to_ascii_lowercase().as_str() {
                "step0" | "hybrid" => Fp8PvMode::Step0Only,
                "all" | "on" | "true" => Fp8PvMode::All,
                "off" | "none" | "false" => Fp8PvMode::Off,
                "fp8++" | "fp8_attn" | "mma_fp8" | "fp8qkpv" => Fp8PvMode::Fp8QkPv,
                "fp8++_hq" | "fp8_hq" | "dense_fp8_hq" | "fp8-hq" => Fp8PvMode::Fp8QkPvDetailBf16,
                _ => return Err(format!("invalid fp8_pv_mode '{}'", s)),
            };
        }
        if get_bool(co, "dense_fp8") == Some(true) {
            c.use_sparse_attn = true;
            c.fp8_pv_mode = Fp8PvMode::Fp8QkPv;
            c.sparse_tau = 0.0;
            c.previz_band_sec = 0.0;
            c.pv_skip_log2 = -1000.0;
        }
        if get_bool(co, "dense_fp8_hq") == Some(true) {
            c.use_sparse_attn = true;
            c.fp8_pv_mode = Fp8PvMode::Fp8QkPvDetailBf16;
            c.sparse_tau = 0.0;
            c.previz_band_sec = 0.0;
            c.pv_skip_log2 = -1000.0;
        }
        if let Some(v) = get_bool(co, "torch_rng") { c.use_torch_rng = v; }
        if let Some(v) = get_f64(co, "pv_skip_log2") { c.pv_skip_log2 = v as f32; }
        if let Some(v) = get_f64(co, "previz_band_sec") { c.previz_band_sec = v as f32; }
        if let Some(v) = get_f64(co, "previz_scale") { c.previz_scale = v as f32; }
        if let Some(v) = get_bool(co, "video_vae_int8") { c.video_vae_int8 = v; }
        if let Some(v) = get_str(co, "cond_cache_dir") { c.cond_cache_dir = Some(v); }
        if let Some(v) = get_f64(co, "visual_cond_noise_aug") { c.visual_cond_noise_aug = v; }
        if let Some(v) = get_f64(co, "audio_cond_noise_aug") { c.audio_cond_noise_aug = v; }
        if get_bool(co, "no_cond_noise_aug") == Some(true) {
            c.visual_cond_noise_aug = 1.0;
            c.audio_cond_noise_aug = 1.0;
        }
        if let Some(v) = get_f64(co, "ref_cond_noise_aug") { c.ref_cond_noise_aug = Some(v); }
        if let Some(v) = get_f64(co, "ref_image_scale") { c.ref_image_scale = v as f32; }
        if let Some(v) = get_f64(co, "ref_rope_t_gap") { c.ref_rope_t_gap = v; }
        if let Some(v) = get_bool(co, "fl2va_mode") { c.is_fl2va_mode = v; }
        if let Some(v) = get_bool(co, "strict_ref_guard") { c.strict_ref_guard = v; }
        if let Some(v) = co.get("seed").and_then(|x| x.as_i64()) { c.seed = v as u64; }
        c.ref_images = shared_ref_images.clone();
        c.ref_images.extend(get_str_arr(co, "ref_images"));
        c.ref_videos = get_str_arr(co, "ref_videos");
        c.ref_audios = get_str_arr(co, "ref_audios");
        c.first_key = get_str(co, "first_key");
        c.last_key = get_str(co, "last_key");
        if let Some(arr) = co.get("guide_keys").and_then(|v| v.as_array()) {
            for item in arr {
                if let Some(pair) = item.as_array() {
                    if pair.len() == 2 {
                        if let (Some(p), Some(f)) = (pair[0].as_str(), pair[1].as_i64()) {
                            c.guide_keys.push((f as isize, p.to_string()));
                        } else if let (Some(f), Some(p)) = (pair[0].as_i64(), pair[1].as_str()) {
                            c.guide_keys.push((f as isize, p.to_string()));
                        }
                    }
                }
            }
        }
        c.guide_video = get_str(co, "guide_video");
        if let Some(v) = get_usize(co, "guide_video_frames") {
            c.guide_video_frames = v;
        }
        if let Some(v) = get_bool(co, "skip_decode") {
            c.skip_decode = v;
        }
        c.dialogue_wav = get_str(co, "dialogue_wav");
        c.lock_audio_wav = get_str(co, "lock_audio_wav");
        c.silence = get_bool(co, "silence").unwrap_or(
            c.dialogue_wav.is_none() && c.lock_audio_wav.is_none() && c.guide_video.is_none(),
        );
        if let Some(v) = get_bool(co, "video_only") { c.video_only = v; }
        c.out_prefix = get_str(co, "out_prefix")
            .unwrap_or_else(|| format!("output/{}", c.id));
        if let Some(jv) = co.get("qc_sheet") {
            if matches!(jv, JsonValue::Null) {
                c.qc_sheet_path = None;
            } else if let Some(s) = jv.as_str() {
                let trimmed = s.trim();
                c.qc_sheet_path = if trimmed.is_empty() {
                    None
                } else {
                    Some(trimmed.to_string())
                };
            }
        } else if cuts_arr.len() > 1 {
            if let Some(ref root_qc) = c.qc_sheet_path {
                if !root_qc.trim().eq_ignore_ascii_case("auto") && !root_qc.contains("{id}") {
                    c.qc_sheet_path = Some(append_id_before_ext(root_qc, &c.id));
                }
            }
        }
        if let Some(v) = get_str(co, "qc_grid") { c.qc_grid = parse_qc_grid(&v)?; }
        if let Some(v) = get_usize(co, "qc_tile_width") { c.qc_tile_width = v; }
        if let Some(v) = get_bool(co, "qc_labels") { c.qc_labels = v; }
        cuts.push(c);
    }

    Ok(ParsedManifest {
        models,
        loras,
        cuts,
        save_chain_frames,
    })
}

/// Parse and execute a project JSON manifest (`h3rust run-manifest project.json`) for multi-cut warm execution!
pub fn run_manifest(manifest_path: &str, device: Option<i32>) -> Result<(), String> {
    run_manifest_with_opts(manifest_path, device, false)
}

/// Parse and execute a project JSON manifest with optional CLI overrides (`--save-chain-frames`).
pub fn run_manifest_with_opts(
    manifest_path: &str,
    device: Option<i32>,
    cli_save_chain_frames: bool,
) -> Result<(), String> {
    let raw = fs::read_to_string(manifest_path)
        .map_err(|e| format!("read manifest {}: {}", manifest_path, e))?;
    let parsed = parse_manifest_json(&raw)?;
    run_cuts_waves(
        &parsed.models,
        &parsed.loras,
        &parsed.cuts,
        device,
        parsed.save_chain_frames || cli_save_chain_frames,
    )
}

/// Parse `--lora <path>[:strength][:merge]` (Windows drive letters like `D:\...` handled safely!).
pub fn parse_lora_spec(spec: &str) -> Result<LoraSpec, String> {
    // Preserve Windows drive prefix `X:` before splitting optional `:strength[:merge]`
    let (prefix, rest) = if spec.len() >= 2 && spec.as_bytes()[1] == b':' {
        (&spec[..2], &spec[2..])
    } else {
        ("", spec)
    };
    let parts: Vec<&str> = rest.split(':').collect();
    let raw_path = format!("{}{}", prefix, parts[0]);
    let path = if raw_path.eq_ignore_ascii_case("turbo") || raw_path.eq_ignore_ascii_case("turbo4") {
        resolve_models_root()
            .join("loras")
            .join(DEFAULT_TURBO_LORA_FILENAME)
            .to_string_lossy()
            .to_string()
    } else if Path::new(&raw_path).is_file() {
        raw_path
    } else {
        let cand = resolve_models_root().join("loras").join(&raw_path);
        if cand.is_file() {
            cand.to_string_lossy().to_string()
        } else {
            raw_path
        }
    };
    let mut strength = 1.0f32;
    let mut mode = LoraMode::ComfyMerge;
    for p in parts.iter().skip(1) {
        if *p == "comfy" || *p == "merge" {
            mode = LoraMode::ComfyMerge;
        } else if *p == "bypass" {
            mode = LoraMode::Bypass;
        } else if *p == "f32merge" {
            mode = LoraMode::F32Merge;
        } else if let Ok(v) = p.parse::<f32>() {
            strength = v;
        } else {
            return Err(format!("invalid lora option '{}' in '{}'", p, spec));
        }
    }
    Ok(LoraSpec {
        path,
        strength,
        mode,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn guide_key_bounds_match_comfyui() {
        assert_eq!(resolve_guide_frame_idx(0, 124).unwrap(), 0);
        assert_eq!(resolve_guide_frame_idx(123, 124).unwrap(), 123);
        assert_eq!(resolve_guide_frame_idx(-1, 124).unwrap(), 123);
        assert_eq!(resolve_guide_frame_idx(-124, 124).unwrap(), 0);
        assert!(resolve_guide_frame_idx(124, 124).is_err());
        assert!(resolve_guide_frame_idx(-125, 124).is_err());
    }

    #[test]
    fn validate_cut_rejects_conflicting_audio_and_bad_guide() {
        let mut req = CutRequest::default();
        req.lock_audio_wav = Some("a.wav".to_string());
        req.silence = true;
        assert!(validate_cut(&req).is_err());

        req.silence = false;
        req.dialogue_wav = Some("b.wav".to_string());
        assert!(validate_cut(&req).is_err());

        req.dialogue_wav = None;
        assert!(validate_cut(&req).is_ok());

        req.guide_keys.push((124, "k.png".to_string()));
        assert!(validate_cut(&req).is_err());

        req.guide_keys = vec![(-125, "k.png".to_string())];
        assert!(validate_cut(&req).is_err());

        req.guide_keys = vec![(-1, "k.png".to_string())];
        assert!(validate_cut(&req).is_ok());
    }

    #[test]
    fn cond_noise_aug_matches_pytorch_and_disables_at_one() {
        let mut rows = vec![1.0f32; 96];
        apply_cond_noise_aug(&mut rows, 1.0, 3101);
        assert!(rows.iter().all(|&v| v == 1.0));

        let mut aug_rows = vec![1.0f32; 96];
        apply_cond_noise_aug(&mut aug_rows, 0.999, 3101);
        let expected0 = 0.999f32 * 1.0 + 0.001f32 * (-0.16025127f32);
        assert!((aug_rows[0] - expected0).abs() < 1e-7);
    }

    #[test]
    fn dense_first_step_defaults_true_and_can_disable_in_manifest() {
        let mut base = CutRequest::default();
        assert!(base.dense_first_step);
        let root = json::parse_json(r#"{"dense_first_step": false}"#).unwrap();
        let obj = root.as_object().unwrap();
        if let Some(v) = obj.get("dense_first_step").and_then(|x| x.as_bool()) {
            base.dense_first_step = v;
        }
        assert!(!base.dense_first_step);
    }

    #[test]
    fn turbo_lora_shorthand_resolves_to_models_loras_dir() {
        let spec = parse_lora_spec("turbo:0.8:merge").unwrap();
        assert!(spec.path.ends_with(DEFAULT_TURBO_LORA_FILENAME));
        assert!((spec.strength - 0.8).abs() < 1e-6);
        assert_eq!(spec.mode, LoraMode::ComfyMerge);
        let spec_def = parse_lora_spec("turbo").unwrap();
        assert_eq!(spec_def.mode, LoraMode::ComfyMerge);
        let spec_byp = parse_lora_spec("turbo:1.0:bypass").unwrap();
        assert_eq!(spec_byp.mode, LoraMode::Bypass);
        let spec_f32 = parse_lora_spec("turbo:1.0:f32merge").unwrap();
        assert_eq!(spec_f32.mode, LoraMode::F32Merge);
    }

    #[test]
    fn scale_previz_dims_preserves_aspect_ratio_and_32px_alignment() {
        assert_eq!(scale_previz_dims(1280, 704, 1.0), (1280, 704));
        assert_eq!(scale_previz_dims(1280, 704, 0.5), (640, 352));
        let (w75, h75) = scale_previz_dims(1280, 704, 0.75);
        assert_eq!(w75 % 32, 0);
        assert_eq!(h75 % 32, 0);
        let orig_r = 1280.0 / 704.0;
        let scaled_r = w75 as f64 / h75 as f64;
        assert!((scaled_r / orig_r - 1.0).abs() < 0.005);
    }

    #[test]
    fn default_cut_request_matches_quality_priority_preset_b() {
        let req = CutRequest::default();
        assert!(req.use_sparse_attn);
        assert_eq!(req.fp8_pv_mode, Fp8PvMode::Fp8QkPvDetailBf16);
        assert_eq!(req.sparse_tau, 0.0);
        assert_eq!(req.previz_band_sec, 0.0);
        assert!(req.pv_skip_log2 <= -100.0);
        assert!((req.previz_scale - 0.5).abs() < 1e-6);
        assert!(req.video_vae_int8);
        assert!(!req.video_only);
        assert!(req.qc_sheet_path.is_none());
        assert_eq!(req.qc_grid, (4, 2));
        assert_eq!(req.qc_tile_width, 0);
        assert!(req.qc_labels);
        assert_eq!(req.ref_cond_noise_aug, None);
        assert!((req.ref_image_scale - 1.0).abs() < 1e-6);
        assert_eq!(req.ref_rope_t_gap, 0.0);
    }

    #[test]
    fn video_only_preserves_prepared_cut_cache_key_and_validates() {
        let models = ModelPaths::default();
        let mut req_normal = CutRequest::default();
        req_normal.prompt = "A cheerful child exploring a sunny meadow.".to_string();
        req_normal.silence = true;

        let mut req_video_only = req_normal.clone();
        req_video_only.video_only = true;

        assert!(validate_cut(&req_video_only).is_ok());

        let mut req_dialogue = CutRequest::default();
        req_dialogue.video_only = true;
        req_dialogue.dialogue_wav = Some("voice.wav".to_string());
        assert!(validate_cut(&req_dialogue).is_ok());

        let mut req_locked = CutRequest::default();
        req_locked.video_only = true;
        req_locked.lock_audio_wav = Some("lock.wav".to_string());
        assert!(validate_cut(&req_locked).is_ok());

        let key_normal = cond_cache::prepared_cut_cache_key(&models, &req_normal, None).unwrap();
        let key_video_only = cond_cache::prepared_cut_cache_key(&models, &req_video_only, None).unwrap();
        assert_eq!(key_normal, key_video_only);
    }

    #[test]
    fn validate_cut_checks_qc_sheet_constraints() {
        let mut req = CutRequest::default();
        assert!(validate_cut(&req).is_ok());

        req.qc_grid = (0, 2);
        assert!(validate_cut(&req).is_err());
        req.qc_grid = (13, 2);
        assert!(validate_cut(&req).is_err());
        req.qc_grid = (9, 8);
        assert!(validate_cut(&req).is_err());
        req.qc_grid = (4, 2);

        req.qc_tile_width = 32;
        assert!(validate_cut(&req).is_err());
        req.qc_tile_width = 64;
        assert!(validate_cut(&req).is_ok());
        req.qc_tile_width = 0;

        req.qc_sheet_path = Some("   ".to_string());
        assert!(validate_cut(&req).is_err());
        req.qc_sheet_path = Some("auto".to_string());
        assert!(validate_cut(&req).is_ok());
    }

    #[test]
    fn qc_sheet_path_resolution_and_batch_suffix() {
        assert_eq!(
            resolve_qc_sheet_path("auto", "output/cut01", "cut01"),
            PathBuf::from("output/cut01_qc_sheet.jpg")
        );
        assert_eq!(
            resolve_qc_sheet_path("AUTO", "output/cut01", "cut01"),
            PathBuf::from("output/cut01_qc_sheet.jpg")
        );
        assert_eq!(
            resolve_qc_sheet_path("out/{id}_sheet.png", "output/cut01", "shot_a"),
            PathBuf::from("out/shot_a_sheet.png")
        );
        assert_eq!(
            append_id_before_ext("output/batch.jpg", "cut02"),
            "output/batch_cut02.jpg"
        );
        assert_eq!(
            append_id_before_ext(r"dir.v1\sheet.png", "cut02"),
            r"dir.v1\sheet_cut02.png"
        );
        assert_eq!(
            append_id_before_ext("dir.v1/sheet", "cut02"),
            "dir.v1/sheet_cut02"
        );
    }

    #[test]
    fn chain_ref_parser_handles_all_selectors_and_windows_paths() {
        assert_eq!(
            parse_cut_ref("cut:cut01:last").unwrap(),
            Some(ChainRef {
                cut_id: "cut01".to_string(),
                selector: ChainSelector::Last,
            })
        );
        assert_eq!(
            parse_cut_ref("cut:cut01:first").unwrap(),
            Some(ChainRef {
                cut_id: "cut01".to_string(),
                selector: ChainSelector::First,
            })
        );
        assert_eq!(
            parse_cut_ref("cut:cut01:frame:7").unwrap(),
            Some(ChainRef {
                cut_id: "cut01".to_string(),
                selector: ChainSelector::Frame(7),
            })
        );
        assert_eq!(
            parse_cut_ref("cut:cut01:frame:-1").unwrap(),
            Some(ChainRef {
                cut_id: "cut01".to_string(),
                selector: ChainSelector::Frame(-1),
            })
        );
        assert_eq!(
            parse_cut_ref("cut:cut01:sec:0.30").unwrap(),
            Some(ChainRef {
                cut_id: "cut01".to_string(),
                selector: ChainSelector::Sec(0.30),
            })
        );
        assert_eq!(
            parse_cut_ref("cut:cut01:master").unwrap(),
            Some(ChainRef {
                cut_id: "cut01".to_string(),
                selector: ChainSelector::Master,
            })
        );

        // Windows drive-letter paths must never be confused with `cut:`
        assert_eq!(parse_cut_ref(r"C:\frames\a.png").unwrap(), None);
        assert_eq!(parse_cut_ref(r"D:\a\b.png").unwrap(), None);
        assert_eq!(parse_cut_ref("relative/cut_01.png").unwrap(), None);

        // Malformed cut references must return Err
        assert!(parse_cut_ref("cut:").is_err());
        assert!(parse_cut_ref("cut:a").is_err());
        assert!(parse_cut_ref("cut::last").is_err());
        assert!(parse_cut_ref("cut:a:").is_err());
        assert!(parse_cut_ref("cut:a:sec:-0.5").is_err());
        assert!(parse_cut_ref("cut:a:sec:nan").is_err());
        assert!(parse_cut_ref("cut:a:sec:inf").is_err());
        assert!(parse_cut_ref("cut:a:frame:abc").is_err());
        assert!(parse_cut_ref("cut:a:unknown").is_err());
    }

    #[test]
    fn wave_planner_single_wave_when_no_refs() {
        let mut c0 = CutRequest::default();
        c0.id = "cut01".to_string();
        c0.first_key = Some(r"C:\frames\s1.png".to_string());
        let mut c1 = CutRequest::default();
        c1.id = "cut02".to_string();
        let mut c2 = CutRequest::default();
        c2.id = "cut03".to_string();

        let plan = plan_manifest_waves(&[c0, c1, c2]).unwrap();
        assert_eq!(plan.waves, vec![vec![0, 1, 2]]);
        assert!(plan.extract_plan.is_empty());
    }

    #[test]
    fn wave_planner_topological_waves_and_fanout() {
        let mut c0 = CutRequest::default();
        c0.id = "cut01".to_string();
        c0.frames = 124;
        c0.fps = 24;

        let mut c1 = CutRequest::default();
        c1.id = "cut02".to_string();
        c1.frames = 124;
        c1.first_key = Some("cut:cut01:last".to_string());

        let mut c2 = CutRequest::default();
        c2.id = "cut03".to_string();
        c2.frames = 73;

        let mut c3 = CutRequest::default();
        c3.id = "cut04".to_string();
        c3.frames = 124;
        c3.first_key = Some("cut:cut02:last".to_string());
        c3.ref_images = vec!["cut:cut01:sec:0.30".to_string()];

        let plan = plan_manifest_waves(&[c0, c1, c2, c3]).unwrap();
        assert_eq!(plan.waves, vec![vec![0, 2], vec![1], vec![3]]);
        assert_eq!(plan.cut_wave, vec![0, 1, 0, 2]);

        // cut01 must extract frame 7 (round(0.30 * 24) = 7, needed until wave 2) and frame 123 (last, needed until wave 1)
        let c0_groups = plan.extract_plan.get(&0).unwrap();
        assert_eq!(c0_groups.len(), 2);
        assert_eq!(c0_groups[0].frame_idx, 7);
        assert_eq!(c0_groups[0].aliases, vec![("cut:cut01:sec:0.30".to_string(), 2)]);
        assert_eq!(c0_groups[1].frame_idx, 123);
        assert_eq!(c0_groups[1].aliases, vec![("cut:cut01:last".to_string(), 1)]);

        // cut02 extracts frame 123 for wave 2; cut03 and cut04 have no downstream dependents
        let c1_groups = plan.extract_plan.get(&1).unwrap();
        assert_eq!(c1_groups.len(), 1);
        assert_eq!(c1_groups[0].frame_idx, 123);
        assert_eq!(c1_groups[0].aliases, vec![("cut:cut02:last".to_string(), 2)]);
        assert!(!plan.extract_plan.contains_key(&2));
        assert!(!plan.extract_plan.contains_key(&3));
    }

    #[test]
    fn wave_planner_rejects_cycles_self_ref_missing_id_and_skip_decode() {
        // 1) Self-reference A -> A
        let mut self_cut = CutRequest::default();
        self_cut.id = "A".to_string();
        self_cut.first_key = Some("cut:A:last".to_string());
        let err_self = plan_manifest_waves(&[self_cut]).unwrap_err();
        assert!(
            err_self.contains("self-reference"),
            "expected self-reference error, got: {}",
            err_self
        );

        // 2) Cycle A -> B -> A
        let mut cyc_a = CutRequest::default();
        cyc_a.id = "A".to_string();
        cyc_a.first_key = Some("cut:B:last".to_string());
        let mut cyc_b = CutRequest::default();
        cyc_b.id = "B".to_string();
        cyc_b.first_key = Some("cut:A:last".to_string());
        let err_cyc = plan_manifest_waves(&[cyc_a, cyc_b]).unwrap_err();
        assert!(
            err_cyc.contains("A -> B -> A"),
            "expected cycle path 'A -> B -> A', got: {}",
            err_cyc
        );

        // 3) Missing target ID
        let mut missing = CutRequest::default();
        missing.id = "cut01".to_string();
        missing.first_key = Some("cut:ghost:last".to_string());
        let err_missing = plan_manifest_waves(&[missing]).unwrap_err();
        assert!(
            err_missing.contains("unknown cut id 'ghost'"),
            "expected unknown cut id error, got: {}",
            err_missing
        );

        // 4) Reference to target cut with skip_decode = true
        let mut src_skip = CutRequest::default();
        src_skip.id = "cut01".to_string();
        src_skip.skip_decode = true;
        let mut dst_skip = CutRequest::default();
        dst_skip.id = "cut02".to_string();
        dst_skip.first_key = Some("cut:cut01:last".to_string());
        let err_skip = plan_manifest_waves(&[src_skip, dst_skip]).unwrap_err();
        assert!(
            err_skip.contains("skip_decode"),
            "expected skip_decode error, got: {}",
            err_skip
        );

        // 5) Out-of-bounds frame index (frame:999 on 124f cut) rejected pre-GPU
        let mut src_oob = CutRequest::default();
        src_oob.id = "cut01".to_string();
        src_oob.frames = 124;
        let mut dst_oob = CutRequest::default();
        dst_oob.id = "cut02".to_string();
        dst_oob.first_key = Some("cut:cut01:frame:999".to_string());
        assert!(plan_manifest_waves(&[src_oob, dst_oob]).is_err());
    }

    #[test]
    fn extract_frame_chw_to_hwc_exact_layout_and_hash() {
        // Synthetic [T=2, C=3, H=4, W=4] planar tensor
        let t = 2usize;
        let h = 4usize;
        let w = 4usize;
        let hw = h * w;
        let mut vid_tchw = vec![0.0f32; t * 3 * hw];
        for fi in 0..t {
            for c in 0..3 {
                for y in 0..h {
                    for x in 0..w {
                        let val = ((fi * 100 + c * 20 + y * 4 + x) as f32) / 255.0;
                        vid_tchw[fi * 3 * hw + c * hw + y * w + x] = val;
                    }
                }
            }
        }
        // Test clamping as well on one pixel of frame 1
        let f0_a = extract_frame_chw_to_hwc(&vid_tchw, 0, h, w);
        let f0_b = extract_frame_chw_to_hwc(&vid_tchw, 0, h, w);
        let f1 = extract_frame_chw_to_hwc(&vid_tchw, 1, h, w);

        assert_eq!(f0_a.width, w);
        assert_eq!(f0_a.height, h);
        assert_eq!(f0_a.rgb_hwc.len(), hw * 3);
        assert_eq!(f0_a.sha256_hex.len(), 64);
        assert_eq!(f0_a.sha256_hex, f0_b.sha256_hex);
        assert_ne!(f0_a.sha256_hex, f1.sha256_hex);

        for y in 0..h {
            for x in 0..w {
                let p = y * w + x;
                for c in 0..3 {
                    let expected0 = ((c * 20 + y * 4 + x) as f32) / 255.0;
                    assert!((f0_a.rgb_hwc[p * 3 + c] - expected0).abs() < 1e-7);
                    let expected1 = ((100 + c * 20 + y * 4 + x) as f32) / 255.0;
                    assert!((f1.rgb_hwc[p * 3 + c] - expected1).abs() < 1e-7);
                }
            }
        }
    }

    #[test]
    fn wave_planner_validates_master_field_compat_duplicates_and_sec_bounds() {
        // 1) :master in guide_video is valid and schedules into wave 1
        let mut c0 = CutRequest::default();
        c0.id = "cut01".to_string();
        c0.frames = 124;
        c0.fps = 24;
        let mut c1 = CutRequest::default();
        c1.id = "cut02".to_string();
        c1.guide_video = Some("cut:cut01:master".to_string());
        let plan = plan_manifest_waves(&[c0.clone(), c1]).unwrap();
        assert_eq!(plan.waves, vec![vec![0], vec![1]]);
        assert!(plan.extract_plan.is_empty());

        // 2) :master in first_key must fail
        let mut bad_img = CutRequest::default();
        bad_img.id = "cut02".to_string();
        bad_img.first_key = Some("cut:cut01:master".to_string());
        assert!(plan_manifest_waves(&[c0.clone(), bad_img]).is_err());

        // 3) :last in guide_video must fail
        let mut bad_vid = CutRequest::default();
        bad_vid.id = "cut02".to_string();
        bad_vid.guide_video = Some("cut:cut01:last".to_string());
        assert!(plan_manifest_waves(&[c0.clone(), bad_vid]).is_err());

        // 4) Duplicate cut ID when chaining is used must fail
        let mut dup = c0.clone();
        let mut consumer = CutRequest::default();
        consumer.id = "cut02".to_string();
        consumer.first_key = Some("cut:cut01:last".to_string());
        let err_dup = plan_manifest_waves(&[c0.clone(), dup.clone(), consumer]).unwrap_err();
        assert!(err_dup.contains("duplicate cut id 'cut01'"));
        dup.id = "cut03".to_string();

        // 5) sec exceeding duration (124 / 24 = 5.166s) must fail
        let mut bad_sec = CutRequest::default();
        bad_sec.id = "cut02".to_string();
        bad_sec.first_key = Some("cut:cut01:sec:9.5".to_string());
        assert!(plan_manifest_waves(&[c0, bad_sec]).is_err());
    }

    #[test]
    fn manifest_parser_supports_guide_video_skip_decode_and_rejects_shared_cut_ref() {
        let ok_json = r#"{
            "save_chain_frames": true,
            "cuts": [
                {
                    "id": "cut01",
                    "frames": 73,
                    "prompt": "opening",
                    "out_prefix": "out/s1"
                },
                {
                    "id": "cut02",
                    "frames": 73,
                    "guide_video": "cut:cut01:master",
                    "guide_video_frames": 39,
                    "skip_decode": true,
                    "prompt": "continuation",
                    "out_prefix": "out/s2"
                }
            ]
        }"#;
        let parsed = parse_manifest_json(ok_json).unwrap();
        assert!(parsed.save_chain_frames);
        assert_eq!(parsed.cuts.len(), 2);
        assert!(parsed.cuts[0].silence);
        assert!(!parsed.cuts[0].skip_decode);
        assert_eq!(
            parsed.cuts[1].guide_video.as_deref(),
            Some("cut:cut01:master")
        );
        assert_eq!(parsed.cuts[1].guide_video_frames, 39);
        assert!(parsed.cuts[1].skip_decode);
        // With guide_video present and no explicit silence, silence defaults to false so tail audio passes through
        assert!(!parsed.cuts[1].silence);

        // shared_ref_images must reject cut: references
        let bad_shared = r#"{
            "shared_ref_images": ["cut:cut01:last"],
            "cuts": [{ "id": "cut01", "prompt": "hi" }]
        }"#;
        assert!(parse_manifest_json(bad_shared).is_err());
    }

    #[test]
    fn chained_frame_store_gc_and_materialize_master_paths() {
        let mut store = ChainedFrameStore::default();
        let frame = extract_frame_chw_to_hwc(&vec![0.5f32; 3 * 4], 0, 2, 2);
        let expected_hash = frame.sha256_hex.clone();
        let group = ChainExtractGroup {
            frame_idx: 0,
            aliases: vec![
                ("cut:cut01:first".to_string(), 1),
                ("cut:cut01:frame:0".to_string(), 2),
            ],
        };
        store.register_frame(&group, frame);
        store.register_master("cut01", "out/s1_master_10bit444.mp4".to_string());

        assert_eq!(store.hashes().get("cut:cut01:first"), Some(&expected_hash));
        assert_eq!(store.hashes().get("cut:cut01:frame:0"), Some(&expected_hash));

        let mut c = CutRequest::default();
        c.id = "cut02".to_string();
        c.first_key = Some("cut:cut01:first".to_string());
        c.guide_video = Some("cut:cut01:master".to_string());
        c.ref_videos = vec!["cut:cut01:master".to_string()];

        let mat = materialize_wave_cuts(&[c], &[0], &store).unwrap();
        assert_eq!(mat[0].first_key.as_deref(), Some("cut:cut01:first"));
        assert_eq!(
            mat[0].guide_video.as_deref(),
            Some("out/s1_master_10bit444.mp4")
        );
        assert_eq!(mat[0].ref_videos, vec!["out/s1_master_10bit444.mp4"]);

        // GC after wave 1 drops cut:cut01:first (last_use=1) but keeps cut:cut01:frame:0 (last_use=2)
        store.gc_after_wave(1);
        assert!(store.get_frame("cut:cut01:first").is_none());
        assert!(store.get_frame("cut:cut01:frame:0").is_some());

        store.gc_after_wave(2);
        assert!(store.get_frame("cut:cut01:frame:0").is_none());
    }

    #[test]
    fn ref2va_guard_warns_or_errors_on_zero_visual_anchors_even_with_silence() {
        let mut models = ModelPaths::default();
        models.dit_path = "minimax_h3_ref2va_pruned_w6a8.safetensors".to_string();
        let turbo = vec![LoraSpec {
            path: DEFAULT_TURBO_LORA_FILENAME.to_string(),
            strength: 1.0,
            mode: LoraMode::ComfyMerge,
        }];
        let mut req = CutRequest::default();
        req.silence = true;

        // Ref2VA + turbo + refs=0 + first_key=None + silence=true -> Ok (warn) in non-strict, Err in strict
        assert!(check_ref2va_visual_guard(&models, &turbo, &req, false).is_ok());
        assert!(check_ref2va_visual_guard(&models, &turbo, &req, true).is_err());

        // Adding a visual keyframe satisfies Ref2VA guard even in strict mode
        req.first_key = Some("s.png".to_string());
        assert!(check_ref2va_visual_guard(&models, &turbo, &req, true).is_ok());

        // Switching to FL2VA (without ref2v_turbo LoRA) with 0 refs passes strict mode
        req.first_key = None;
        models.dit_path = "minimax_h3_fl2va_pruned_w6a8.safetensors".to_string();
        assert!(check_ref2va_visual_guard(&models, &[], &req, true).is_ok());

        // FL2VA + ref2v_turbo LoRA or visual refs warns in non-strict and fails in strict
        assert!(check_ref2va_visual_guard(&models, &turbo, &req, false).is_ok());
        assert!(check_ref2va_visual_guard(&models, &turbo, &req, true).is_err());
        req.ref_images.push("char.png".to_string());
        assert!(check_ref2va_visual_guard(&models, &[], &req, false).is_ok());
        assert!(check_ref2va_visual_guard(&models, &[], &req, true).is_err());
    }

    #[test]
    fn ref_cond_noise_aug_decoupled_from_keyframes_and_previz() {
        let lh = 4usize;
        let lw = 4usize;
        let frame_elems = 24 * 1 * lh * lw;
        let kf_rows_len = (lh / 2) * (lw / 2) * 96;
        let ref_img_rows_len = (lh / 2) * (lw / 2) * 96;
        let ref_vid_rows_len = 2 * (lh / 2) * (lw / 2) * 96;

        let keyframes = vec![KeyframeCond {
            resolved_frame_index: 0,
            video_latent: Some((vec![0.5f32; frame_elems], 1, lh, lw)),
            audio_latent: None,
        }];
        let refs = vec![
            RefBlock::Image {
                latent: vec![0.25f32; frame_elems],
                lh,
                lw,
            },
            RefBlock::VideoAudio {
                latent: vec![0.75f32; 2 * frame_elems],
                vt: 2,
                lh,
                lw,
                audio_latent: None,
                rt: 0,
            },
        ];

        let (base_v, base_a) = build_cond_rows(&keyframes, &refs, 0.999, None, 1.0, 3101);
        let (same_v, same_a) = build_cond_rows(&keyframes, &refs, 0.999, Some(0.999), 1.0, 3101);
        assert_eq!(base_v, same_v);
        assert_eq!(base_a, same_a);

        let (decoupled_v, _) = build_cond_rows(&keyframes, &refs, 0.999, Some(0.90), 1.0, 3101);
        assert_eq!(base_v.len(), kf_rows_len + ref_img_rows_len + ref_vid_rows_len);
        assert_eq!(decoupled_v.len(), base_v.len());

        // KeyframeCond slice is bit-identical to 0.999
        assert_eq!(
            &decoupled_v[0..kf_rows_len],
            &base_v[0..kf_rows_len]
        );
        // RefBlock::Image slice changed under 0.90
        assert_ne!(
            &decoupled_v[kf_rows_len..kf_rows_len + ref_img_rows_len],
            &base_v[kf_rows_len..kf_rows_len + ref_img_rows_len]
        );
        // RefBlock::VideoAudio (previz) slice is bit-identical to 0.999
        assert_eq!(
            &decoupled_v[kf_rows_len + ref_img_rows_len..],
            &base_v[kf_rows_len + ref_img_rows_len..]
        );
    }

    #[test]
    fn validate_cut_checks_ref_tuning_ranges() {
        let mut req = CutRequest::default();
        assert!(validate_cut(&req).is_ok());

        req.ref_image_scale = 0.24;
        assert!(validate_cut(&req).is_err());
        req.ref_image_scale = 1.01;
        assert!(validate_cut(&req).is_err());
        req.ref_image_scale = f32::NAN;
        assert!(validate_cut(&req).is_err());
        req.ref_image_scale = 0.5;
        assert!(validate_cut(&req).is_ok());

        req.ref_cond_noise_aug = Some(-0.01);
        assert!(validate_cut(&req).is_err());
        req.ref_cond_noise_aug = Some(1.01);
        assert!(validate_cut(&req).is_err());
        req.ref_cond_noise_aug = Some(f64::NAN);
        assert!(validate_cut(&req).is_err());
        req.ref_cond_noise_aug = Some(0.92);
        assert!(validate_cut(&req).is_ok());

        req.ref_rope_t_gap = -1.0;
        assert!(validate_cut(&req).is_err());
        req.ref_rope_t_gap = 64.1;
        assert!(validate_cut(&req).is_err());
        req.ref_rope_t_gap = f64::NAN;
        assert!(validate_cut(&req).is_err());
        req.ref_rope_t_gap = 4.0;
        assert!(validate_cut(&req).is_ok());
    }

    #[test]
    fn strict_ref_guard_accepts_per_window_cw_visual_refs() {
        let mut models = ModelPaths::default();
        models.dit_path = "minimax_h3_ref2va_pruned_w6a8.safetensors".to_string();

        let mut req = CutRequest::default();
        req.context_windows = true;
        req.cw_windows = vec![CwWindowOverride {
            prompt: Some("Window 0".to_string()),
            ref_images: vec!["gosha.png".to_string()],
            ref_videos: Vec::new(),
        }];
        assert!(check_ref2va_visual_guard(&models, &[], &req, true).is_ok());

        // When context_windows is off, cw_windows are inactive and strict guard still blocks refs=0
        req.context_windows = false;
        assert!(check_ref2va_visual_guard(&models, &[], &req, true).is_err());
    }
}
