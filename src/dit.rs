#![allow(dead_code)]

use crate::cuda_mem::{CudaEvent, DType, GpuBuf, GpuContext, PinnedBuf};
use crate::ffi::{self, cuda_check};
use crate::qwen3vl::{bf16_bits_to_f32, f32_to_bf16_bits};
use crate::safetensors::{
    GpuWeightArena, HostRamModel, PinnedRingLoader, SafetensorsFile, parallel_read_range,
};
use crate::sampler::time_shift_sigma;
use crate::vae_video::f32_to_f16_bits;
use std::collections::HashMap;
use std::ffi::c_void;
use std::path::Path;
use std::sync::atomic::{AtomicI32, Ordering};

/// Optional CLI override for number of DiT blocks offloaded to pinned host RAM (-1 = auto by VRAM).
pub static OFFLOAD_LAYERS_OVERRIDE: AtomicI32 = AtomicI32::new(-1);

pub const DIT_HIDDEN: usize = 5376;
pub const DIT_HEADS: usize = 56;
pub const DIT_HEAD_DIM: usize = 128;
pub const DIT_INNER: usize = 7168; // 56 * 128
pub const DIT_FFN: usize = 14336;
pub const DIT_VIDEO_PATCH_DIM: usize = 96; // 24 * 1 * 2 * 2
pub const DIT_AUDIO_DIM: usize = 32;
pub const FRAME_PER_TOKEN: [usize; 5] = [1, 4, 4, 4, 4];
pub const FRAME_RESCALE: f64 = 5.0 / 3.0;
pub const VISUAL_COND_TIMESTEP: f64 = 0.999;
pub const AUDIO_COND_TIMESTEP: f64 = 1.0;

/// Fused BF16 LoRA bypass pair for a single linear layer.
/// Multiple LoRAs targeting the same linear layer are concatenated along `rank` so they run in 1 pass!
pub struct BypassLoraLayer {
    pub a_gpu: GpuBuf, // [rank_total, K] BF16
    pub b_gpu: GpuBuf, // [N, rank_total] BF16 (pre-scaled by strength * alpha / rank!)
    pub rank: usize,
    pub n: usize,
    pub k: usize,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LoraMode {
    /// ComfyUI v0.42+ DynamicVRAM (`ModelPatcherDynamic`) compatible weight merge (DEFAULT):
    /// Matches ComfyUI `LowVramPatch` (`compute_dtype=bfloat16` + ConvRot INT8 BF16 stochastic requantize
    /// for DiT blocks, and BF16 weight-add for `token_refiner` weights).
    /// Eliminates runtime bypass GEMMs and matches ComfyUI composition & previz tracking.
    ComfyMerge,
    /// Exact BF16 runtime bypass (`out += (x @ A^T) @ B^T`), zero weight-add truncation.
    Bypass,
    /// FP32-precision rotated stochastic merge into ConvRot INT8 weights (BF16 layers use Bypass).
    F32Merge,
}

#[derive(Clone)]
pub struct LoraSpec {
    pub path: String,
    pub strength: f32,
    pub mode: LoraMode,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum SegmentKind {
    Text,
    CondVideo,
    CondAudio,
    RefImage,
    RefVideo,
    RefAudio,
    Audio,
    Video,
}

#[derive(Clone, Debug)]
pub struct SegmentSpan {
    pub start: usize,
    pub stop: usize,
    pub kind: SegmentKind,
}

/// Keyframe condition (FL2VA / I2V / AddGuide)
pub struct KeyframeCond {
    pub resolved_frame_index: usize,
    pub video_latent: Option<(Vec<f32>, usize, usize, usize)>, // ([24, vt, lh, lw], vt, lh, lw)
    pub audio_latent: Option<(Vec<f32>, usize)>,               // ([32, 2, rt], rt)
}

/// Reference condition block (Ref2VA / R2V)
pub enum RefBlock {
    Image {
        latent: Vec<f32>, // [24, 1, lh, lw]
        lh: usize,
        lw: usize,
    },
    Audio {
        audio_latent: Vec<f32>, // [32, 2, rt]
        rt: usize,
    },
    VideoAudio {
        latent: Vec<f32>, // [24, vt, lh, lw]
        vt: usize,
        lh: usize,
        lw: usize,
        audio_latent: Option<Vec<f32>>,
        rt: usize,
    },
}

/// Static packed sequence layout for one generation shape & conditioning signature.
pub struct PackedLayout {
    pub seq_len: usize,
    pub segments: Vec<SegmentSpan>,
    pub position_ids: Vec<[f64; 3]>, // [seq_len, 3] (t, h, w)
    /// Per-64-token-block structured sparse & temporal metadata:
    ///   -2         -> Always-Keep Protected (Text / Keyframe / RefImage / Audio / RefAudio / Short RefVideo)
    ///   -1         -> Coarse Previz Anchor (exempt from temporal-band pruning; governed by tau)
    ///   >= 0       -> Target Video block at timestamp (centiseconds)
    ///   <= -10000  -> Previz CondVideo block at timestamp `(-meta) - 10000` (centiseconds)
    pub block_time_meta: Vec<i32>,
}

fn axis_from_sqrt_area(dim: usize, patch: usize, sqrt_area: f64) -> Vec<f64> {
    let ratio = dim as f64 / sqrt_area;
    let n = dim / patch;
    (0..n)
        .map(|i| (i as f64 * (ratio / n as f64) + (1.0 - ratio) / 2.0) * 32.0)
        .collect()
}

fn frame_grid(lh: usize, lw: usize) -> (Vec<[f64; 2]>, Vec<f64>) {
    let area = ((lh * lw) as f64).sqrt();
    let h_axis = axis_from_sqrt_area(lh, 2, area);
    let w_axis = axis_from_sqrt_area(lw, 2, area);
    let mut grid = Vec::with_capacity(h_axis.len() * w_axis.len());
    for &hh in &h_axis {
        for &ww in &w_axis {
            grid.push([hh, ww]);
        }
    }
    (grid, w_axis)
}

fn video_t_spans(n: usize) -> Vec<f64> {
    (0..n)
        .map(|k| FRAME_RESCALE * FRAME_PER_TOKEN[k % 5] as f64)
        .collect()
}

fn video_t_grid(n: usize, origin: f64) -> Vec<f64> {
    let spans = video_t_spans(n);
    let mut out = Vec::with_capacity(n);
    let mut acc = origin;
    for k in 0..n {
        out.push(acc);
        acc += spans[k];
    }
    out
}

fn push_audio_grid(pos: &mut Vec<[f64; 3]>, cursor: f64, rt: usize, w_low: f64, w_high: f64) {
    for t in 0..rt {
        pos.push([cursor + t as f64, 0.0, w_low]);
    }
    for t in 0..rt {
        pos.push([cursor + t as f64, 0.0, w_high]);
    }
}

fn push_video_grid(pos: &mut Vec<[f64; 3]>, vt: usize, frame: &[[f64; 2]], cursor: f64) {
    let t_grid = video_t_grid(vt, cursor);
    for &tv in &t_grid {
        for &[hv, wv] in frame {
            pos.push([tv, hv, wv]);
        }
    }
}

impl PackedLayout {
    pub fn build(
        text_len: usize,
        latent_t: usize,
        lat_h: usize,
        lat_w: usize,
        audio_t: usize,
        keyframes: &[KeyframeCond],
        refs: &[RefBlock],
        ref_rope_t_gap: f64,
    ) -> Self {
        let (frame, w_grid) = frame_grid(lat_h, lat_w);
        let frame_rows = frame.len();
        let target_audio_w = (w_grid[0], *w_grid.last().unwrap());

        let mut segments = Vec::new();
        let mut pos: Vec<[f64; 3]> = Vec::new();
        // Per-token temporal metadata for Option 3A Previz Temporal-Band masking
        let mut tok_meta: Vec<i32> = Vec::new();

        // Text segment (always-keep protected = -2)
        segments.push(SegmentSpan {
            start: 0,
            stop: text_len,
            kind: SegmentKind::Text,
        });
        for i in 0..text_len {
            pos.push([i as f64, 0.0, 0.0]);
            tok_meta.push(-2);
        }

        let mut row = text_len;
        let mut cursor = text_len as f64;
        for blk in refs {
            cursor += match blk {
                RefBlock::Image { .. } => 1.0,
                RefBlock::Audio { rt, .. } => *rt as f64,
                RefBlock::VideoAudio { vt, rt, .. } => {
                    let vspan: f64 = video_t_spans(*vt).iter().sum();
                    vspan.max(*rt as f64)
                }
            };
        }
        if !refs.is_empty() && ref_rope_t_gap > 0.0 {
            cursor += ref_rope_t_gap;
        }

        // FL2VA keyframes (always-keep protected = -2!)
        for kf in keyframes {
            let cond_t = cursor + FRAME_RESCALE * kf.resolved_frame_index as f64;
            if let Some((_, vt, _, _)) = &kf.video_latent {
                let n = vt * frame_rows;
                segments.push(SegmentSpan {
                    start: row,
                    stop: row + n,
                    kind: SegmentKind::CondVideo,
                });
                push_video_grid(&mut pos, *vt, &frame, cond_t);
                tok_meta.resize(tok_meta.len() + n, -2);
                row += n;
            }
            if let Some((_, rt)) = &kf.audio_latent {
                let n = rt * 2;
                segments.push(SegmentSpan {
                    start: row,
                    stop: row + n,
                    kind: SegmentKind::CondAudio,
                });
                push_audio_grid(&mut pos, cond_t, *rt, target_audio_w.0, target_audio_w.1);
                tok_meta.resize(tok_meta.len() + n, -2);
                row += n;
            }
        }

        // Ref2VA reference blocks
        if !refs.is_empty() {
            let mut rcur = text_len as f64;
            for blk in refs {
                match blk {
                    RefBlock::Image { lh, lw, .. } => {
                        let (rf, _) = frame_grid(*lh, *lw);
                        let n = rf.len();
                        segments.push(SegmentSpan {
                            start: row,
                            stop: row + n,
                            kind: SegmentKind::RefImage,
                        });
                        for &[hv, wv] in &rf {
                            pos.push([rcur, hv, wv]);
                        }
                        tok_meta.resize(tok_meta.len() + n, -2);
                        row += n;
                        rcur += 1.0;
                    }
                    RefBlock::Audio { rt, .. } => {
                        if *rt > 0 {
                            let n = rt * 2;
                            segments.push(SegmentSpan {
                                start: row,
                                stop: row + n,
                                kind: SegmentKind::RefAudio,
                            });
                            push_audio_grid(&mut pos, rcur, *rt, target_audio_w.0, target_audio_w.1);
                            tok_meta.resize(tok_meta.len() + n, -2);
                            row += n;
                        }
                        rcur += *rt as f64;
                    }
                    RefBlock::VideoAudio { vt, lh, lw, rt, .. } => {
                        let (rf, rw_grid) = frame_grid(*lh, *lw);
                        if *rt > 0 {
                            let n = rt * 2;
                            segments.push(SegmentSpan {
                                start: row,
                                stop: row + n,
                                kind: SegmentKind::RefAudio,
                            });
                            push_audio_grid(&mut pos, rcur, *rt, rw_grid[0], *rw_grid.last().unwrap());
                            tok_meta.resize(tok_meta.len() + n, -2);
                            row += n;
                        }
                        let n = vt * rf.len();
                        segments.push(SegmentSpan {
                            start: row,
                            stop: row + n,
                            kind: SegmentKind::RefVideo,
                        });
                        push_video_grid(&mut pos, *vt, &rf, rcur);
                        // Treat as time-aligned Previz only if it spans the target clip (vt >= 8 and vt + 4 >= latent_t);
                        // shorter identity/motion reference clips stay 100% always-keep protected (-2)!
                        let is_full_previz = *vt >= 8 && (*vt + 4) >= latent_t;
                        if is_full_previz {
                            let rf_len = rf.len();
                            for f in 0..*vt {
                                // Keep first, last, and every ~1.7s (12 latent frames) as coarse global anchors (-1)
                                let is_anchor = f == 0 || f + 1 == *vt || (f % 12 == 0);
                                let meta = if is_anchor { -1 } else { -(10000 + (f as i32) * 14) };
                                tok_meta.resize(tok_meta.len() + rf_len, meta);
                            }
                        } else {
                            tok_meta.resize(tok_meta.len() + n, -2);
                        }
                        row += n;
                        let vspan: f64 = video_t_spans(*vt).iter().sum();
                        rcur += vspan.max(*rt as f64);
                    }
                }
            }
        }

        // Target audio then target video (always last two segments)
        let n_aud = audio_t * 2;
        segments.push(SegmentSpan {
            start: row,
            stop: row + n_aud,
            kind: SegmentKind::Audio,
        });
        push_audio_grid(&mut pos, cursor, audio_t, target_audio_w.0, target_audio_w.1);
        tok_meta.resize(tok_meta.len() + n_aud, -2);
        row += n_aud;

        let n_vid = latent_t * frame_rows;
        segments.push(SegmentSpan {
            start: row,
            stop: row + n_vid,
            kind: SegmentKind::Video,
        });
        push_video_grid(&mut pos, latent_t, &frame, cursor);
        for f in 0..latent_t {
            let meta = (f as i32) * 14; // ~0.1417s (17/5 frames @ 24fps) per latent frame
            tok_meta.resize(tok_meta.len() + frame_rows, meta);
        }
        row += n_vid;

        // Aggregate per-token metadata into per-64-token block metadata (conservative: any -2 -> -2, else any -1 -> -1)
        let nblk = (row + 63) / 64;
        let mut block_time_meta = vec![-2i32; nblk];
        for b in 0..nblk {
            let s0 = b * 64;
            let s1 = (s0 + 64).min(row);
            let mut has_always_keep = false;
            let mut has_anchor = false;
            let mut has_target = false;
            let mut has_previz = false;
            let mut t_sum: i64 = 0;
            let mut t_cnt: i64 = 0;
            for t in s0..s1 {
                let m = tok_meta[t];
                if m == -2 {
                    has_always_keep = true;
                    break;
                } else if m == -1 {
                    has_anchor = true;
                } else if m <= -10000 {
                    has_previz = true;
                    t_sum += ((-m) - 10000) as i64;
                    t_cnt += 1;
                } else {
                    has_target = true;
                    t_sum += m as i64;
                    t_cnt += 1;
                }
            }
            if has_always_keep {
                block_time_meta[b] = -2;
            } else if has_anchor || (has_target && has_previz) || t_cnt == 0 {
                block_time_meta[b] = -1;
            } else {
                let t_avg = (t_sum / t_cnt) as i32;
                block_time_meta[b] = if has_previz { -(10000 + t_avg) } else { t_avg };
            }
        }

        Self {
            seq_len: row,
            segments,
            position_ids: pos,
            block_time_meta,
        }
    }
}

/// Patchify video latent [24, T, H, W] -> [T*(H/2)*(W/2), 96]
pub fn patchify_video(z: &[f32], t: usize, h: usize, w: usize) -> Vec<f32> {
    let hp = h / 2;
    let wp = w / 2;
    let mut out = vec![0.0f32; t * hp * wp * 96];
    for tt in 0..t {
        for y in 0..hp {
            for x in 0..wp {
                let row = ((tt * hp + y) * wp + x) * 96;
                for c in 0..24 {
                    for ph in 0..2 {
                        for pw in 0..2 {
                            let src = ((c * t + tt) * h + (y * 2 + ph)) * w + (x * 2 + pw);
                            out[row + (c * 4 + ph * 2 + pw)] = z[src];
                        }
                    }
                }
            }
        }
    }
    out
}

/// Unpatchify [T*(H/2)*(W/2), 96] -> [24, T, H, W]
pub fn unpatchify_video(rows: &[f32], t: usize, h: usize, w: usize) -> Vec<f32> {
    let hp = h / 2;
    let wp = w / 2;
    let mut out = vec![0.0f32; 24 * t * h * w];
    for tt in 0..t {
        for y in 0..hp {
            for x in 0..wp {
                let row = ((tt * hp + y) * wp + x) * 96;
                for c in 0..24 {
                    for ph in 0..2 {
                        for pw in 0..2 {
                            let dst = ((c * t + tt) * h + (y * 2 + ph)) * w + (x * 2 + pw);
                            out[dst] = rows[row + (c * 4 + ph * 2 + pw)];
                        }
                    }
                }
            }
        }
    }
    out
}

/// Pack audio [32, 2, T] -> [2*T, 32] channel-major (ch0 t0..T-1, ch1 t0..T-1)
pub fn pack_audio(z: &[f32], t: usize) -> Vec<f32> {
    let mut out = vec![0.0f32; 2 * t * 32];
    for ch in 0..2 {
        for tt in 0..t {
            let row = (ch * t + tt) * 32;
            for c in 0..32 {
                out[row + c] = z[(c * 2 + ch) * t + tt];
            }
        }
    }
    out
}

/// Unpack [2*T, 32] -> [32, 2, T]
pub fn unpack_audio(rows: &[f32], t: usize) -> Vec<f32> {
    let mut out = vec![0.0f32; 32 * 2 * t];
    for ch in 0..2 {
        for tt in 0..t {
            let row = (ch * t + tt) * 32;
            for c in 0..32 {
                out[(c * 2 + ch) * t + tt] = rows[row + c];
            }
        }
    }
    out
}

/// Attention mode for DiT forward pass.
#[derive(Clone, Debug)]
pub enum DitAttentionMode {
    /// Exact BF16 FlashAttention (baseline for bit-accurate PSNR verification).
    ExactBf16,
    /// SageAttention-style INT8/FP8 QK^T + BF16/FP8 PV Block-Sparse/Dense Attention + SpargeAttn PV-Skip + Previz Band.
    SparseInt8 {
        tau: f32,
        always_dense_head_blocks: usize, // e.g. 32 blocks for 768p quality
        reuse_first_token_kv: bool,
        /// 0 = INT8 QK + BF16 PV, 1 = INT8 QK + FP8 PV (FP32 acc), 2 = FP8 QK + FP8 PV (FP16 acc, mma_fp8.mma_fp8)
        fp8_mode: i32,
        pv_skip_log2: f32,               // e.g. -10.0; <= -100.0 disables dynamic PV-Skip
        previz_band_sec: f32,            // Option 3A temporal band half-width in seconds; <= 0.0 disables
    },
}

/// Weight quantization format auto-detected from the DiT safetensors checkpoint.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DitWeightFormat {
    /// ComfyUI standard ConvRot INT8 (`minimax_h3_*_pruned_int8_convrot.safetensors`, ~20.5 GiB)
    Int8ConvRot,
    /// ComfyUI standard `AsymW4A8Int8Layout` — covers BOTH official W6A8 (`minimax_h3_*_pruned_w6a8.safetensors`,
    /// 14.89 GiB, bits=6, group_size=32) AND community W4A8 (`asym_w4a8_int8`, bits=4, group_size=16/32)
    PackedW4A8ConvRot {
        bits: usize,
        group_size: usize,
        s_rel_is_fp8: bool,
        use_fixed_lut: bool,
    },
    /// Local `tela` NVFP4 SVDQuant (`minimax-h3-ref2va-nvfp4.safetensors`, 11.95 GiB, block_size=16, no ConvRot)
    TelaNvfp4 { svd_rank: usize },
}

impl DitWeightFormat {
    pub fn label(self) -> &'static str {
        match self {
            DitWeightFormat::Int8ConvRot => "INT8-ConvRot",
            DitWeightFormat::PackedW4A8ConvRot { bits: 6, .. } => "W6A8-ConvRot",
            DitWeightFormat::PackedW4A8ConvRot { bits: 4, .. } => "W4A8-ConvRot",
            DitWeightFormat::PackedW4A8ConvRot { .. } => "W4A8/W6A8-ConvRot",
            DitWeightFormat::TelaNvfp4 { .. } => "tela-NVFP4",
        }
    }
}

/// CPU-resident LoRA pair applied in BF16 onto dequantized `tela` NVFP4 weights
/// via ComfyUI-compatible BF16 rounding (0 MiB persistent VRAM).
pub struct TelaComfyLora {
    pub a_bf16: Vec<u8>,
    pub b_bf16: Vec<u8>,
    pub rank: usize,
    pub scale: f32,
}

/// Single DiT block stored in contiguous 256B-aligned pinned host RAM for
/// double-buffered async PCIe DMA streaming on <= 24 GiB GPUs (RTX 4090 / 5060 Ti / 5070 Ti).
pub struct OffloadedLayer {
    pub host_pinned: PinnedBuf,
    pub bytes: usize,
    /// Relative tensor name within `blocks.{l}.*` -> byte offset inside host_pinned / GPU staging slot.
    pub offsets: HashMap<String, usize>,
}

fn parse_block_layer_idx(name: &str) -> Option<(usize, &str)> {
    let rest = name
        .strip_prefix("model.diffusion_model.")
        .unwrap_or(name)
        .strip_prefix("blocks.")?;
    let dot = rest.find('.')?;
    let idx: usize = rest[..dot].parse().ok()?;
    Some((idx, &rest[dot + 1..]))
}

fn detect_dit_format(st: &SafetensorsFile) -> (DitWeightFormat, &'static str) {
    let pfx = if st.tensors.contains_key("model.diffusion_model.adaln_t_table") {
        "model.diffusion_model."
    } else {
        ""
    };
    let s_rel_key = format!("{}blocks.0.attn.qkv_proj.weight_s_rel", pfx);
    if let Some(s_meta) = st.tensors.get(&s_rel_key) {
        let w_key = format!("{}blocks.0.attn.qkv_proj.weight", pfx);
        let w_meta = &st.tensors[&w_key];
        let bits = if w_meta.shape.get(1).copied().unwrap_or(0) == (DIT_HIDDEN * 3) / 4 {
            6
        } else {
            4
        };
        let groups = s_meta.shape.get(1).copied().unwrap_or(DIT_HIDDEN / 32).max(1);
        let group_size = DIT_HIDDEN / groups;
        let s_rel_is_fp8 = s_meta.dtype == DType::F8E4M3;
        let mut use_fixed_lut = bits == 4;
        if bits == 4 {
            if let Ok(cq_bytes) = st.read_tensor_host(&format!("{}blocks.0.attn.qkv_proj.comfy_quant", pfx)) {
                if let Ok(s) = std::str::from_utf8(&cq_bytes) {
                    if s.contains("\"codebook\": false") || s.contains("\"codebook\":false") {
                        use_fixed_lut = false;
                    }
                }
            }
        }
        return (
            DitWeightFormat::PackedW4A8ConvRot {
                bits,
                group_size,
                s_rel_is_fp8,
                use_fixed_lut,
            },
            pfx,
        );
    }
    let ws2_key = format!("{}blocks.0.attn.qkv_proj.weight_scale_2", pfx);
    if st.tensors.contains_key(&ws2_key) {
        let svd_rank = st
            .tensors
            .get(&format!("{}blocks.0.attn.qkv_proj.lora_down", pfx))
            .and_then(|m| m.shape.first().copied())
            .unwrap_or(0);
        return (DitWeightFormat::TelaNvfp4 { svd_rank }, pfx);
    }
    (DitWeightFormat::Int8ConvRot, pfx)
}

#[inline]
fn align_up_256(x: usize) -> usize {
    (x + 255) & !255
}

pub struct MiniMaxH3Dit {
    pub arena: GpuWeightArena,
    pub weight_format: DitWeightFormat,
    pub num_layers: usize,
    pub resident_layers: usize,
    pub offloaded_layers: Vec<OffloadedLayer>,
    pub refiner_layers: usize,
    pub adaln_t_table_host: Vec<f32>, // [grid, 8]
    pub adaln_grid: usize,
    pub rope_inv_freq_host: Vec<f32>, // [16]
    pub bypass_loras: HashMap<String, BypassLoraLayer>,
    pub tela_comfy_loras: HashMap<String, Vec<TelaComfyLora>>,
    /// Optional F32 upcasts for global patch/output weights when stored in BF16 (e.g. tela NVFP4).
    pub video_patch_w_f32: Option<GpuBuf>,
    pub audio_patch_w_f32: Option<GpuBuf>,
    pub video_out_w_f32: Option<GpuBuf>,
    pub audio_out_w_f32: Option<GpuBuf>,
    pub enable_pdl: bool,
}

impl MiniMaxH3Dit {
    pub fn is_arena_parked(&self) -> bool {
        self.arena.buf.bytes == 0
    }

    /// Park the resident GPU weight arena (already LoRA-merged and immutable during sampling)
    /// using an immutable pinned-RAM snapshot.
    /// - 1st park: allocates pinned RAM and copies D2H once.
    /// - 2nd+ park: snapshot is already identical -> simply frees GPU VRAM in ~5 ms (zero D2H)!
    pub fn park_arena_with_snapshot(
        &mut self,
        ctx: &GpuContext,
        snapshot: &mut Option<PinnedBuf>,
    ) -> Result<(bool, usize), String> {
        if self.arena.buf.bytes == 0 {
            return Ok((false, 0));
        }
        let bytes = self.arena.buf.bytes;
        let mut copied = false;
        if snapshot.as_ref().map(|p| p.bytes) != Some(bytes) {
            let mut pinned = PinnedBuf::try_alloc_cold(bytes)?;
            self.arena
                .buf
                .copy_to_host(pinned.as_mut_slice(), ctx.transfer_stream());
            ctx.sync_transfer();
            *snapshot = Some(pinned);
            copied = true;
        }
        // Release GPU VRAM immediately (snapshot retains the exact LoRA-merged bytes!)
        self.arena.buf = GpuBuf::alloc(0);
        Ok((copied, bytes))
    }

    /// Restore the GPU weight arena from the already-pinned host snapshot (pure H2D DMA,
    /// zero disk I/O, zero LoRA re-merge, zero cudaMallocHost/cudaFreeHost overhead!).
    pub fn unpark_arena_from_snapshot(
        &mut self,
        ctx: &GpuContext,
        snapshot: &PinnedBuf,
    ) -> Result<(), String> {
        if self.arena.buf.bytes > 0 || snapshot.bytes == 0 {
            return Ok(());
        }
        let gpu_buf = GpuBuf::try_alloc(snapshot.bytes)?;
        gpu_buf.copy_from_host(snapshot.as_slice(), ctx.transfer_stream());
        ctx.sync_transfer();
        self.arena.buf = gpu_buf;
        Ok(())
    }

    /// Automatically choose how many DiT blocks to offload to pinned host RAM based on GPU VRAM
    /// and detected checkpoint weight format. Overridable via `--offload-layers` / `H3_OFFLOAD_LAYERS`.
    pub fn auto_offload_layers(ctx: &GpuContext) -> usize {
        Self::auto_offload_layers_for_format(ctx, DitWeightFormat::Int8ConvRot)
    }

    pub fn auto_offload_layers_for_format(ctx: &GpuContext, fmt: DitWeightFormat) -> usize {
        let ov = OFFLOAD_LAYERS_OVERRIDE.load(Ordering::Relaxed);
        if ov >= 0 {
            return ov as usize;
        }
        if let Ok(val) = std::env::var("H3_OFFLOAD_LAYERS") {
            if let Ok(n) = val.trim().parse::<usize>() {
                return n;
            }
        }
        let gib = 1024.0 * 1024.0 * 1024.0;
        let total_gib = ctx.total_vram as f64 / gib;
        let free_gib = ctx.free_vram() as f64 / gib;
        match fmt {
            DitWeightFormat::Int8ConvRot => {
                if total_gib >= 28.0 {
                    0
                } else if total_gib >= 20.0 {
                    22
                } else if cfg!(all(feature = "hip", windows)) {
                    // On Windows WDDM + AMD HIP 16 GiB GPUs, keeping 8 resident layers (~2.9 GiB)
                    // pushes long-cut working buffers + offload stage_bufs past WDDM's dedicated
                    // VRAM residency cap (~12.5 GiB), causing silent PCIe paging (5-9x GEMM slowdown).
                    // Full async pinned-RAM offload (~28 GB/s, 22 ms/layer) hides 100% behind compute.
                    50
                } else if free_gib < 12.0 {
                    46
                } else {
                    42
                }
            }
            DitWeightFormat::PackedW4A8ConvRot { bits: 6, .. } => {
                if total_gib >= 28.0 {
                    0
                } else if total_gib >= 20.0 {
                    8
                } else if free_gib < 12.0 {
                    40
                } else {
                    34
                }
            }
            DitWeightFormat::PackedW4A8ConvRot { .. } => {
                if total_gib >= 20.0 {
                    0
                } else if free_gib < 12.0 {
                    32
                } else {
                    24
                }
            }
            DitWeightFormat::TelaNvfp4 { .. } => {
                if total_gib >= 20.0 {
                    0
                } else if free_gib < 12.0 {
                    34
                } else {
                    26
                }
            }
        }
    }

    pub fn load<P: AsRef<Path>>(
        ctx: &GpuContext,
        ring: &mut PinnedRingLoader,
        path: P,
    ) -> Result<Self, String> {
        let st = SafetensorsFile::open(&path)?;
        let (fmt, _) = detect_dit_format(&st);
        let off = Self::auto_offload_layers_for_format(ctx, fmt);
        Self::load_with_offload(ctx, ring, path, off)
    }

    pub fn load_with_offload<P: AsRef<Path>>(
        ctx: &GpuContext,
        ring: &mut PinnedRingLoader,
        path: P,
        offload_layers: usize,
    ) -> Result<Self, String> {
        let st = SafetensorsFile::open(path)?;
        let (weight_format, key_prefix) = detect_dit_format(&st);

        // Read small host tables directly for CPU-side layout & timestep interpolation
        let t_key = format!("{}adaln_t_table", key_prefix);
        let t_table_bytes = st.read_tensor_host(&t_key)?;
        let adaln_t_table_host: Vec<f32> = t_table_bytes
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();
        let adaln_grid = st.tensors[&t_key].shape[0];

        let inv_bytes = st.read_tensor_host(&format!("{}rope.inv_freq", key_prefix))?;
        let rope_inv_freq_host: Vec<f32> = inv_bytes
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();

        let mut num_layers = 0usize;
        while st
            .tensors
            .contains_key(&format!("{}blocks.{}.norm1.weight", key_prefix, num_layers))
        {
            num_layers += 1;
        }
        let eff_offload = offload_layers.min(num_layers);
        let resident_layers = num_layers - eff_offload;

        // Stream resident weights to VRAM via 8-thread pinned ring loader
        let arena = ring.load_safetensors_to_gpu(&st, ctx.transfer_stream(), |name, _| {
            if name.ends_with(".comfy_quant") {
                return false;
            }
            match parse_block_layer_idx(name) {
                Some((idx, _)) => idx < resident_layers,
                None => true,
            }
        })?;
        ctx.sync_transfer();

        // Pack offloaded tail blocks into contiguous 256B-aligned pinned host RAM (1 DMA per layer!)
        let adaln_is_bf16 = st
            .tensors
            .get(&format!("{}blocks.0.adaln_proj.linear.weight", key_prefix))
            .is_some_and(|m| m.dtype == DType::BF16);
        let mut offloaded = Vec::with_capacity(eff_offload);
        for l in resident_layers..num_layers {
            let pfx = format!("{}blocks.{}.", key_prefix, l);
            let mut layer_metas = Vec::new();
            let mut offsets = HashMap::new();
            let mut total_bytes = 0usize;
            for name in &st.ordered_names {
                if name.ends_with(".comfy_quant") {
                    continue;
                }
                if let Some(rel) = name.strip_prefix(&pfx) {
                    let meta = &st.tensors[name];
                    offsets.insert(rel.to_string(), total_bytes);
                    layer_metas.push((total_bytes, meta));
                    total_bytes = align_up_256(total_bytes + meta.nbytes);
                }
            }
            let mut host_pinned = PinnedBuf::alloc(total_bytes);
            let dst_all = host_pinned.as_mut_slice();
            for (off, meta) in layer_metas {
                parallel_read_range(
                    &st.path,
                    meta.file_offset,
                    &mut dst_all[off..off + meta.nbytes],
                    ring.num_threads,
                )?;
            }
            Self::prepare_offloaded_layer_host(
                dst_all,
                &offsets,
                weight_format,
                adaln_is_bf16,
            );
            offloaded.push(OffloadedLayer {
                host_pinned,
                bytes: total_bytes,
                offsets,
            });
        }

        Self::finish_load(
            ctx,
            arena,
            weight_format,
            key_prefix,
            num_layers,
            resident_layers,
            offloaded,
            adaln_t_table_host,
            adaln_grid,
            rope_inv_freq_host,
        )
    }

    pub fn load_from_host_ram(
        ctx: &GpuContext,
        ring: &mut PinnedRingLoader,
        host: &HostRamModel,
    ) -> Result<Self, String> {
        let (fmt, _) = detect_dit_format(&host.st);
        let off = Self::auto_offload_layers_for_format(ctx, fmt);
        Self::load_from_host_ram_with_offload(ctx, ring, host, off)
    }

    pub fn load_from_host_ram_with_offload(
        ctx: &GpuContext,
        ring: &mut PinnedRingLoader,
        host: &HostRamModel,
        offload_layers: usize,
    ) -> Result<Self, String> {
        let (weight_format, key_prefix) = detect_dit_format(&host.st);
        let read_host = |name: &str| -> Result<Vec<f32>, String> {
            let meta = host
                .st
                .tensors
                .get(name)
                .ok_or_else(|| format!("missing tensor {}", name))?;
            let off = (meta.file_offset - host.data_start_offset) as usize;
            let bytes = &host.raw_data[off..off + meta.nbytes];
            Ok(bytes
                .chunks_exact(4)
                .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect())
        };
        let t_key = format!("{}adaln_t_table", key_prefix);
        let adaln_t_table_host = read_host(&t_key)?;
        let adaln_grid = host.st.tensors[&t_key].shape[0];
        let rope_inv_freq_host = read_host(&format!("{}rope.inv_freq", key_prefix))?;

        let mut num_layers = 0usize;
        while host
            .st
            .tensors
            .contains_key(&format!("{}blocks.{}.norm1.weight", key_prefix, num_layers))
        {
            num_layers += 1;
        }
        let eff_offload = offload_layers.min(num_layers);
        let resident_layers = num_layers - eff_offload;

        let arena = ring.load_host_ram_to_gpu(host, ctx.transfer_stream(), |name, _| {
            if name.ends_with(".comfy_quant") {
                return false;
            }
            match parse_block_layer_idx(name) {
                Some((idx, _)) => idx < resident_layers,
                None => true,
            }
        })?;
        ctx.sync_transfer();

        let adaln_is_bf16 = host
            .st
            .tensors
            .get(&format!("{}blocks.0.adaln_proj.linear.weight", key_prefix))
            .is_some_and(|m| m.dtype == DType::BF16);
        let mut offloaded = Vec::with_capacity(eff_offload);
        for l in resident_layers..num_layers {
            let pfx = format!("{}blocks.{}.", key_prefix, l);
            let mut layer_metas = Vec::new();
            let mut offsets = HashMap::new();
            let mut total_bytes = 0usize;
            for name in &host.st.ordered_names {
                if name.ends_with(".comfy_quant") {
                    continue;
                }
                if let Some(rel) = name.strip_prefix(&pfx) {
                    let meta = &host.st.tensors[name];
                    offsets.insert(rel.to_string(), total_bytes);
                    layer_metas.push((total_bytes, meta));
                    total_bytes = align_up_256(total_bytes + meta.nbytes);
                }
            }
            let mut host_pinned = PinnedBuf::alloc(total_bytes);
            let dst_all = host_pinned.as_mut_slice();
            for (off, meta) in layer_metas {
                let src_off = (meta.file_offset - host.data_start_offset) as usize;
                dst_all[off..off + meta.nbytes]
                    .copy_from_slice(&host.raw_data[src_off..src_off + meta.nbytes]);
            }
            Self::prepare_offloaded_layer_host(
                dst_all,
                &offsets,
                weight_format,
                adaln_is_bf16,
            );
            offloaded.push(OffloadedLayer {
                host_pinned,
                bytes: total_bytes,
                offsets,
            });
        }

        Self::finish_load(
            ctx,
            arena,
            weight_format,
            key_prefix,
            num_layers,
            resident_layers,
            offloaded,
            adaln_t_table_host,
            adaln_grid,
            rope_inv_freq_host,
        )
    }

    /// Normalize one offloaded block's pinned host RAM once at load time:
    /// - Convert BF16 `adaln_proj.linear.weight` -> F16 in place (for tela NVFP4)
    /// - Pre-divide `lora_down` by `smooth_scale` once so runtime SVD residual needs zero extra input copy
    fn prepare_offloaded_layer_host(
        dst_all: &mut [u8],
        offsets: &HashMap<String, usize>,
        weight_format: DitWeightFormat,
        adaln_is_bf16: bool,
    ) {
        if adaln_is_bf16 {
            if let Some(&off) = offsets.get("adaln_proj.linear.weight") {
                let n = 3 * 6 * DIT_HIDDEN * 8;
                let slice = &mut dst_all[off..off + n * 2];
                for chunk in slice.chunks_exact_mut(2) {
                    let b = u16::from_le_bytes([chunk[0], chunk[1]]);
                    let f = f32::from_bits((b as u32) << 16);
                    let h = f32_to_f16_bits(f);
                    let hb = h.to_le_bytes();
                    chunk[0] = hb[0];
                    chunk[1] = hb[1];
                }
            }
        }
        if let DitWeightFormat::TelaNvfp4 { svd_rank } = weight_format {
            if svd_rank > 0 {
                for &(sub, k) in &[
                    ("attn.qkv_proj", DIT_HIDDEN),
                    ("attn.out_proj", DIT_INNER),
                    ("mlp.fc1", DIT_HIDDEN),
                    ("mlp.fc2", DIT_FFN),
                ] {
                    let ld_key = format!("{}.lora_down", sub);
                    let ss_key = format!("{}.smooth_scale", sub);
                    if let (Some(&ld_off), Some(&ss_off)) = (offsets.get(&ld_key), offsets.get(&ss_key)) {
                        let ss_vec: Vec<f32> = dst_all[ss_off..ss_off + k * 2]
                            .chunks_exact(2)
                            .map(|c| f32::from_bits((u16::from_le_bytes([c[0], c[1]]) as u32) << 16))
                            .collect();
                        let ld_slice = &mut dst_all[ld_off..ld_off + svd_rank * k * 2];
                        for r in 0..svd_rank {
                            for c in 0..k {
                                let p = (r * k + c) * 2;
                                let b = u16::from_le_bytes([ld_slice[p], ld_slice[p + 1]]);
                                let v = f32::from_bits((b as u32) << 16) / ss_vec[c];
                                let out_b = crate::qwen3vl::f32_to_bf16_bits(v).to_le_bytes();
                                ld_slice[p] = out_b[0];
                                ld_slice[p + 1] = out_b[1];
                            }
                        }
                    }
                }
            }
        }
    }

    fn finish_load(
        ctx: &GpuContext,
        mut arena: GpuWeightArena,
        weight_format: DitWeightFormat,
        key_prefix: &str,
        num_layers: usize,
        resident_layers: usize,
        offloaded_layers: Vec<OffloadedLayer>,
        adaln_t_table_host: Vec<f32>,
        adaln_grid: usize,
        rope_inv_freq_host: Vec<f32>,
    ) -> Result<Self, String> {
        if !key_prefix.is_empty() {
            let old = std::mem::take(&mut arena.tensors);
            arena.tensors = old
                .into_iter()
                .map(|(k, v)| (k.strip_prefix(key_prefix).unwrap_or(&k).to_string(), v))
                .collect();
        }

        // Upcast/dequantize global patch/output weights -> F32 if stored as BF16 (tela NVFP4)
        // or ConvRot W6A8/W4A8/INT8 (official ComfyUI W6A8 quantizes final_layer.video_out!).
        let maybe_global_weight_f32 = |pfx_name: &str, out_rows: usize, in_cols: usize| -> Option<GpuBuf> {
            let w_name = format!("{}.weight", pfx_name);
            let view = arena.tensors.get(&w_name)?;
            if view.dtype == DType::F32 {
                return None;
            }
            if view.dtype == DType::BF16 {
                let n = view.nbytes / 2;
                let buf = GpuBuf::alloc(n * 4);
                cuda_check(
                    unsafe {
                        ffi::h3_cast_bf16_to_f32(
                            ctx.raw,
                            arena.ptr(&w_name),
                            buf.ptr as *mut f32,
                            n,
                        )
                    },
                    "dit global bf16->f32",
                );
                return Some(buf);
            }
            // ConvRot W6A8 / W4A8 or INT8 global output linear (e.g. final_layer.video_out in W6A8):
            // Dequantize to INT8 -> multiply per-row scale -> inverse FWHT-256 (self-inverse) -> FP32 [out_rows, in_cols].
            let stream = ctx.compute_stream();
            let mut w_i8_host = vec![0i8; out_rows * in_cols];
            let mut scale_host = vec![0.0f32; out_rows];
            if let Some(sc_ptr) = arena.try_ptr(&format!("{}.weight_s_channel", pfx_name)) {
                if let DitWeightFormat::PackedW4A8ConvRot {
                    bits,
                    group_size,
                    s_rel_is_fp8,
                    use_fixed_lut,
                } = weight_format
                {
                    let sr_ptr = arena.ptr(&format!("{}.weight_s_rel", pfx_name));
                    let cb_ptr = arena
                        .try_ptr(&format!("{}.weight_codebook", pfx_name))
                        .map(|p| p as *const f32)
                        .unwrap_or(std::ptr::null());
                    let w_i8_gpu = GpuBuf::alloc(out_rows * in_cols);
                    cuda_check(
                        unsafe {
                            ffi::h3_unpack_w4a8_to_i8(
                                ctx.raw,
                                arena.ptr(&w_name),
                                sr_ptr,
                                cb_ptr,
                                w_i8_gpu.ptr,
                                out_rows as i32,
                                in_cols as i32,
                                bits as i32,
                                group_size as i32,
                                s_rel_is_fp8 as i32,
                                use_fixed_lut as i32,
                            )
                        },
                        "dit global unpack w4a8",
                    );
                    w_i8_gpu.copy_to_host(
                        unsafe {
                            std::slice::from_raw_parts_mut(
                                w_i8_host.as_mut_ptr() as *mut u8,
                                w_i8_host.len(),
                            )
                        },
                        stream,
                    );
                    cuda_check(
                        unsafe {
                            ffi::h3_cuda_memcpy_d2h_async(
                                scale_host.as_mut_ptr() as *mut c_void,
                                sc_ptr,
                                out_rows * 4,
                                stream,
                            )
                        },
                        "dit global s_channel d2h",
                    );
                    ctx.sync();
                } else {
                    return None;
                }
            } else if let Some(ws_ptr) = arena.try_ptr(&format!("{}.weight_scale", pfx_name)) {
                cuda_check(
                    unsafe {
                        ffi::h3_cuda_memcpy_d2h_async(
                            w_i8_host.as_mut_ptr() as *mut c_void,
                            arena.ptr(&w_name),
                            out_rows * in_cols,
                            stream,
                        )
                    },
                    "dit global i8 d2h",
                );
                cuda_check(
                    unsafe {
                        ffi::h3_cuda_memcpy_d2h_async(
                            scale_host.as_mut_ptr() as *mut c_void,
                            ws_ptr,
                            out_rows * 4,
                            stream,
                        )
                    },
                    "dit global ws d2h",
                );
                ctx.sync();
            } else {
                return None;
            }

            let mut w_f32 = vec![0.0f32; out_rows * in_cols];
            for r in 0..out_rows {
                let sc = scale_host[r];
                let row = &mut w_f32[r * in_cols..(r + 1) * in_cols];
                let src = &w_i8_host[r * in_cols..(r + 1) * in_cols];
                for c in 0..in_cols {
                    row[c] = (src[c] as f32) * sc;
                }
                for g in row.chunks_exact_mut(256) {
                    fwht256_inplace(g);
                }
            }
            let buf = GpuBuf::alloc(w_f32.len() * 4);
            buf.copy_from_host(
                unsafe {
                    std::slice::from_raw_parts(w_f32.as_ptr() as *const u8, w_f32.len() * 4)
                },
                stream,
            );
            Some(buf)
        };
        let video_patch_w_f32 = maybe_global_weight_f32("video_patch_proj", DIT_HIDDEN, DIT_VIDEO_PATCH_DIM);
        let audio_patch_w_f32 = maybe_global_weight_f32("audio_patch_proj", DIT_HIDDEN, DIT_AUDIO_DIM);
        let video_out_w_f32 = maybe_global_weight_f32("final_layer.video_out", DIT_VIDEO_PATCH_DIM, DIT_HIDDEN);
        let audio_out_w_f32 = maybe_global_weight_f32("final_layer.audio_out", DIT_AUDIO_DIM, DIT_HIDDEN);

        // Convert BF16 adaln_proj.linear.weight -> F16 in place for resident layers + final_layer
        let maybe_adaln_f16 = |name: &str| {
            if let Some(view) = arena.tensors.get(name) {
                if view.dtype == DType::BF16 {
                    let n = view.nbytes / 2;
                    cuda_check(
                        unsafe { ffi::h3_dit_bf16_to_f16_inplace(ctx.raw, arena.ptr(name), n) },
                        "dit adaln bf16->f16",
                    );
                }
            }
        };
        maybe_adaln_f16("final_layer.adaln_proj.linear.weight");
        for l in 0..resident_layers {
            maybe_adaln_f16(&format!("blocks.{}.adaln_proj.linear.weight", l));
        }

        // For tela NVFP4 resident layers: pre-divide lora_down by smooth_scale once on GPU
        if let DitWeightFormat::TelaNvfp4 { svd_rank } = weight_format {
            if svd_rank > 0 {
                for l in 0..resident_layers {
                    for &(sub, k) in &[
                        ("attn.qkv_proj", DIT_HIDDEN),
                        ("attn.out_proj", DIT_INNER),
                        ("mlp.fc1", DIT_HIDDEN),
                        ("mlp.fc2", DIT_FFN),
                    ] {
                        let ld_k = format!("blocks.{}.{}.lora_down", l, sub);
                        let ss_k = format!("blocks.{}.{}.smooth_scale", l, sub);
                        if let (Some(ld_p), Some(ss_p)) = (arena.try_ptr(&ld_k), arena.try_ptr(&ss_k)) {
                            cuda_check(
                                unsafe {
                                    ffi::h3_dit_div_row_vec_bf16_inplace(
                                        ctx.raw,
                                        ld_p,
                                        ss_p,
                                        svd_rank as i32,
                                        k as i32,
                                    )
                                },
                                "tela pre-div lora_down",
                            );
                        }
                    }
                }
            }
        }
        ctx.sync();

        let mut refiner_layers = 0usize;
        while arena
            .try_ptr(&format!("token_refiner.blocks.{}.norm1.weight", refiner_layers))
            .is_some()
        {
            refiner_layers += 1;
        }

        Ok(Self {
            arena,
            weight_format,
            num_layers,
            resident_layers,
            offloaded_layers,
            refiner_layers,
            adaln_t_table_host,
            adaln_grid,
            rope_inv_freq_host,
            bypass_loras: HashMap::new(),
            tela_comfy_loras: HashMap::new(),
            video_patch_w_f32,
            audio_patch_w_f32,
            video_out_w_f32,
            audio_out_w_f32,
            // Programmatic Dependent Launch is Hopper/Blackwell (SM 9.0+) only (disabled on HIP/RDNA4)!
            enable_pdl: !cfg!(feature = "hip") && ctx.sm_major >= 9,
        })
    }

    /// Load one or more LoRAs:
    /// - `LoraMode::ComfyMerge` (default): ComfyUI v0.42+ DynamicVRAM (`ModelPatcherDynamic`)
    ///   compatible BF16 weight-add merge + ConvRot INT8 BF16 stochastic requantization
    ///   (and BF16 merge on `token_refiner`), zero runtime LoRA overhead and exact previz tracking!
    /// - `LoraMode::Bypass`: BF16 runtime bypass (zero rounding loss, rank-concatenated across LoRAs).
    /// - `LoraMode::F32Merge`: FP32-precision rotated stochastic merge into ConvRot INT8 weights.
    pub fn apply_loras(&mut self, ctx: &GpuContext, specs: &[LoraSpec]) -> Result<(), String> {
        if specs.is_empty() {
            return Ok(());
        }
        let stream = ctx.compute_stream();

        // Accumulate bypass LoRAs per target weight prefix so multiple LoRAs fuse along rank!
        struct RawBypass {
            a_rows: Vec<u16>,              // concatenated [R_total, K] BF16
            b_pieces: Vec<(Vec<u16>, usize)>, // list of (scaled [N, r] BF16, r)
            rank_total: usize,
            n: usize,
            k: usize,
        }
        let mut bypass_acc: HashMap<String, RawBypass> = HashMap::new();

        // Reusable scratch for GPU merge paths
        let mut merge_a_gpu: Option<GpuBuf> = None;
        let mut merge_b_gpu: Option<GpuBuf> = None;
        let mut merge_a_rot: Option<GpuBuf> = None;
        let mut merge_dw_rot: Option<GpuBuf> = None;
        let mut merge_dw_f32: Option<GpuBuf> = None;
        let mut merge_seed: u64 = 0x5090_120A_0001;
        const COMFY_MERGE_CHUNK_ROWS: usize = 4096;

        for spec in specs {
            if spec.strength == 0.0 {
                continue;
            }
            let st = SafetensorsFile::open(&spec.path)?;
            // Read entire LoRA safetensors file in ONE sequential read (0.05s instead of 1200 file opens!)
            let raw_file = std::fs::read(&spec.path)
                .map_err(|e| format!("read lora {}: {}", spec.path, e))?;
            let slice_tensor = |meta: &crate::safetensors::TensorMeta| -> &[u8] {
                let off = meta.file_offset as usize;
                &raw_file[off..off + meta.nbytes]
            };

            // Discover all `.lora_A.weight` keys
            let mut prefixes: Vec<String> = st
                .tensors
                .keys()
                .filter_map(|k| k.strip_suffix(".lora_A.weight").map(|p| p.to_string()))
                .collect();
            prefixes.sort();

            for full_pfx in prefixes {
                let target = full_pfx
                    .strip_prefix("diffusion_model.")
                    .unwrap_or(&full_pfx)
                    .to_string();

                let a_meta = &st.tensors[&format!("{}.lora_A.weight", full_pfx)];
                let b_meta = &st.tensors[&format!("{}.lora_B.weight", full_pfx)];
                let rank = a_meta.shape[0];
                let k = a_meta.shape[1];
                let n = b_meta.shape[0];

                let alpha: f32 = if let Some(al_meta) = st.tensors.get(&format!("{}.alpha", full_pfx)) {
                    let bytes = slice_tensor(al_meta);
                    f32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]])
                } else {
                    rank as f32
                };
                let scale = spec.strength * (alpha / rank as f32);

                let a_bytes = slice_tensor(a_meta);
                let b_bytes = slice_tensor(b_meta);

                let is_resident_w4a8 =
                    matches!(self.weight_format, DitWeightFormat::PackedW4A8ConvRot { .. })
                        && self.arena.try_ptr(&format!("{}.weight_s_channel", target)).is_some();
                let is_resident_tela =
                    matches!(self.weight_format, DitWeightFormat::TelaNvfp4 { .. })
                        && self.arena.try_ptr(&format!("{}.weight_scale_2", target)).is_some();
                let is_resident_int8 = !is_resident_w4a8
                    && !is_resident_tela
                    && self.arena.try_ptr(&format!("{}.weight_scale", target)).is_some();
                let is_resident_bf16 = !is_resident_int8
                    && !is_resident_w4a8
                    && !is_resident_tela
                    && self
                        .arena
                        .tensors
                        .get(&format!("{}.weight", target))
                        .is_some_and(|v| v.dtype == DType::BF16 && v.nbytes == n * k * 2);

                let offloaded_int8 = if matches!(self.weight_format, DitWeightFormat::Int8ConvRot) {
                    parse_block_layer_idx(&target).and_then(|(idx, rel)| {
                        if idx >= self.resident_layers {
                            let off_i = idx - self.resident_layers;
                            let w_key = format!("{}.weight", rel);
                            let ws_key = format!("{}.weight_scale", rel);
                            if self.offloaded_layers[off_i].offsets.contains_key(&ws_key) {
                                return Some((off_i, w_key, ws_key));
                            }
                        }
                        None
                    })
                } else {
                    None
                };

                let offloaded_w4a8 = if matches!(self.weight_format, DitWeightFormat::PackedW4A8ConvRot { .. }) {
                    parse_block_layer_idx(&target).and_then(|(idx, rel)| {
                        if idx >= self.resident_layers {
                            let off_i = idx - self.resident_layers;
                            let w_key = format!("{}.weight", rel);
                            let sr_key = format!("{}.weight_s_rel", rel);
                            let sc_key = format!("{}.weight_s_channel", rel);
                            let cb_key = format!("{}.weight_codebook", rel);
                            if self.offloaded_layers[off_i].offsets.contains_key(&sc_key) {
                                return Some((off_i, w_key, sr_key, sc_key, cb_key));
                            }
                        }
                        None
                    })
                } else {
                    None
                };

                let is_offloaded_tela = if matches!(self.weight_format, DitWeightFormat::TelaNvfp4 { .. }) {
                    parse_block_layer_idx(&target).is_some_and(|(idx, rel)| {
                        idx >= self.resident_layers
                            && self.offloaded_layers[idx - self.resident_layers]
                                .offsets
                                .contains_key(&format!("{}.weight_scale_2", rel))
                    })
                } else {
                    false
                };

                if (is_resident_tela || is_offloaded_tela) && spec.mode == LoraMode::ComfyMerge {
                    self.tela_comfy_loras
                        .entry(target)
                        .or_default()
                        .push(TelaComfyLora {
                            a_bf16: a_bytes.to_vec(),
                            b_bf16: b_bytes.to_vec(),
                            rank,
                            scale,
                        });
                    continue;
                }

                if spec.mode == LoraMode::ComfyMerge
                    && (is_resident_int8
                        || is_resident_bf16
                        || is_resident_w4a8
                        || offloaded_int8.is_some()
                        || offloaded_w4a8.is_some())
                {
                    if merge_a_gpu.as_ref().map_or(true, |b| b.bytes < a_bytes.len()) {
                        merge_a_gpu = Some(GpuBuf::alloc(a_bytes.len()));
                    }
                    if merge_b_gpu.as_ref().map_or(true, |b| b.bytes < b_bytes.len()) {
                        merge_b_gpu = Some(GpuBuf::alloc(b_bytes.len()));
                    }
                    let a_gpu = merge_a_gpu.as_ref().unwrap();
                    let b_gpu = merge_b_gpu.as_ref().unwrap();
                    a_gpu.copy_from_host(&a_bytes, stream);
                    b_gpu.copy_from_host(&b_bytes, stream);

                    let chunk_rows = n.min(COMFY_MERGE_CHUNK_ROWS);
                    let need_dw_f32 = chunk_rows * k * 4;
                    if merge_dw_f32.as_ref().map_or(true, |b| b.bytes < need_dw_f32) {
                        merge_dw_f32 = Some(GpuBuf::alloc(need_dw_f32));
                    }
                    merge_seed = merge_seed.wrapping_add(1);

                    if is_resident_int8 {
                        cuda_check(
                            unsafe {
                                ffi::h3_dit_merge_lora_comfy_i8(
                                    ctx.raw,
                                    self.arena.ptr(&format!("{}.weight", target)),
                                    self.arena.ptr(&format!("{}.weight_scale", target)) as *mut f32,
                                    a_gpu.ptr,
                                    b_gpu.ptr,
                                    merge_dw_f32.as_ref().unwrap().ptr,
                                    chunk_rows as i32,
                                    n as i32,
                                    k as i32,
                                    rank as i32,
                                    scale,
                                    merge_seed,
                                )
                            },
                            "lora comfy merge i8",
                        );
                        ctx.sync();
                    } else if is_resident_bf16 {
                        cuda_check(
                            unsafe {
                                ffi::h3_dit_merge_lora_comfy_bf16(
                                    ctx.raw,
                                    self.arena.ptr(&format!("{}.weight", target)),
                                    a_gpu.ptr,
                                    b_gpu.ptr,
                                    merge_dw_f32.as_ref().unwrap().ptr,
                                    chunk_rows as i32,
                                    n as i32,
                                    k as i32,
                                    rank as i32,
                                    scale,
                                )
                            },
                            "lora comfy merge bf16",
                        );
                        ctx.sync();
                    } else if is_resident_w4a8 {
                        if let DitWeightFormat::PackedW4A8ConvRot {
                            bits,
                            group_size,
                            s_rel_is_fp8,
                            use_fixed_lut,
                        } = self.weight_format
                        {
                            let w_i8_tmp = GpuBuf::alloc(n * k);
                            let q_ptr = self.arena.ptr(&format!("{}.weight", target));
                            let sr_ptr = self.arena.ptr(&format!("{}.weight_s_rel", target));
                            let sc_ptr = self.arena.ptr(&format!("{}.weight_s_channel", target)) as *mut f32;
                            let cb_ptr = self
                                .arena
                                .try_ptr(&format!("{}.weight_codebook", target))
                                .map(|p| p as *const f32)
                                .unwrap_or(std::ptr::null());
                            cuda_check(
                                unsafe {
                                    ffi::h3_unpack_w4a8_to_i8(
                                        ctx.raw,
                                        q_ptr,
                                        sr_ptr,
                                        cb_ptr,
                                        w_i8_tmp.ptr,
                                        n as i32,
                                        k as i32,
                                        bits as i32,
                                        group_size as i32,
                                        s_rel_is_fp8 as i32,
                                        use_fixed_lut as i32,
                                    )
                                },
                                "lora unpack w4a8",
                            );
                            cuda_check(
                                unsafe {
                                    ffi::h3_dit_merge_lora_comfy_i8(
                                        ctx.raw,
                                        w_i8_tmp.ptr,
                                        sc_ptr,
                                        a_gpu.ptr,
                                        b_gpu.ptr,
                                        merge_dw_f32.as_ref().unwrap().ptr,
                                        chunk_rows as i32,
                                        n as i32,
                                        k as i32,
                                        rank as i32,
                                        scale,
                                        merge_seed,
                                    )
                                },
                                "lora comfy merge w4a8",
                            );
                            cuda_check(
                                unsafe {
                                    ffi::h3_pack_i8_to_w4a8(
                                        ctx.raw,
                                        w_i8_tmp.ptr,
                                        cb_ptr,
                                        q_ptr,
                                        sr_ptr,
                                        n as i32,
                                        k as i32,
                                        bits as i32,
                                        group_size as i32,
                                        s_rel_is_fp8 as i32,
                                        use_fixed_lut as i32,
                                    )
                                },
                                "lora repack w4a8",
                            );
                            ctx.sync();
                        }
                    } else if let Some((off_i, w_key, ws_key)) = offloaded_int8 {
                        let off_layer = &mut self.offloaded_layers[off_i];
                        let w_off = off_layer.offsets[&w_key];
                        let ws_off = off_layer.offsets[&ws_key];
                        let w_bytes = n * k;
                        let ws_bytes = n * 4;
                        let w_gpu = GpuBuf::alloc(w_bytes);
                        let ws_gpu = GpuBuf::alloc(ws_bytes);
                        let host_slice = off_layer.host_pinned.as_mut_slice();
                        w_gpu.copy_from_host(&host_slice[w_off..w_off + w_bytes], stream);
                        ws_gpu.copy_from_host(&host_slice[ws_off..ws_off + ws_bytes], stream);
                        cuda_check(
                            unsafe {
                                ffi::h3_dit_merge_lora_comfy_i8(
                                    ctx.raw,
                                    w_gpu.ptr,
                                    ws_gpu.ptr as *mut f32,
                                    a_gpu.ptr,
                                    b_gpu.ptr,
                                    merge_dw_f32.as_ref().unwrap().ptr,
                                    chunk_rows as i32,
                                    n as i32,
                                    k as i32,
                                    rank as i32,
                                    scale,
                                    merge_seed,
                                )
                            },
                            "lora comfy merge i8 (offloaded)",
                        );
                        w_gpu.copy_to_host(&mut host_slice[w_off..w_off + w_bytes], stream);
                        ws_gpu.copy_to_host(&mut host_slice[ws_off..ws_off + ws_bytes], stream);
                        ctx.sync();
                    } else if let Some((off_i, w_key, sr_key, sc_key, cb_key)) = offloaded_w4a8 {
                        if let DitWeightFormat::PackedW4A8ConvRot {
                            bits,
                            group_size,
                            s_rel_is_fp8,
                            use_fixed_lut,
                        } = self.weight_format
                        {
                            let off_layer = &mut self.offloaded_layers[off_i];
                            let q_off = off_layer.offsets[&w_key];
                            let sr_off = off_layer.offsets[&sr_key];
                            let sc_off = off_layer.offsets[&sc_key];
                            let cb_off_opt = off_layer.offsets.get(&cb_key).copied();
                            let packed_k = if bits == 6 { (k * 3) / 4 } else { k / 2 };
                            let q_bytes = n * packed_k;
                            let sr_bytes = n * (k / group_size) * if s_rel_is_fp8 { 1 } else { 4 };
                            let sc_bytes = n * 4;
                            let q_gpu = GpuBuf::alloc(q_bytes);
                            let sr_gpu = GpuBuf::alloc(sr_bytes);
                            let sc_gpu = GpuBuf::alloc(sc_bytes);
                            let w_i8_tmp = GpuBuf::alloc(n * k);
                            let host_slice = off_layer.host_pinned.as_mut_slice();
                            q_gpu.copy_from_host(&host_slice[q_off..q_off + q_bytes], stream);
                            sr_gpu.copy_from_host(&host_slice[sr_off..sr_off + sr_bytes], stream);
                            sc_gpu.copy_from_host(&host_slice[sc_off..sc_off + sc_bytes], stream);
                            let cb_gpu = cb_off_opt.map(|co| {
                                let b = GpuBuf::alloc(16 * 4);
                                b.copy_from_host(&host_slice[co..co + 16 * 4], stream);
                                b
                            });
                            let cb_ptr = cb_gpu
                                .as_ref()
                                .map(|b| b.ptr as *const f32)
                                .unwrap_or(std::ptr::null());
                            cuda_check(
                                unsafe {
                                    ffi::h3_unpack_w4a8_to_i8(
                                        ctx.raw,
                                        q_gpu.ptr,
                                        sr_gpu.ptr,
                                        cb_ptr,
                                        w_i8_tmp.ptr,
                                        n as i32,
                                        k as i32,
                                        bits as i32,
                                        group_size as i32,
                                        s_rel_is_fp8 as i32,
                                        use_fixed_lut as i32,
                                    )
                                },
                                "lora unpack w4a8 (offloaded)",
                            );
                            cuda_check(
                                unsafe {
                                    ffi::h3_dit_merge_lora_comfy_i8(
                                        ctx.raw,
                                        w_i8_tmp.ptr,
                                        sc_gpu.ptr as *mut f32,
                                        a_gpu.ptr,
                                        b_gpu.ptr,
                                        merge_dw_f32.as_ref().unwrap().ptr,
                                        chunk_rows as i32,
                                        n as i32,
                                        k as i32,
                                        rank as i32,
                                        scale,
                                        merge_seed,
                                    )
                                },
                                "lora comfy merge w4a8 (offloaded)",
                            );
                            cuda_check(
                                unsafe {
                                    ffi::h3_pack_i8_to_w4a8(
                                        ctx.raw,
                                        w_i8_tmp.ptr,
                                        cb_ptr,
                                        q_gpu.ptr,
                                        sr_gpu.ptr,
                                        n as i32,
                                        k as i32,
                                        bits as i32,
                                        group_size as i32,
                                        s_rel_is_fp8 as i32,
                                        use_fixed_lut as i32,
                                    )
                                },
                                "lora repack w4a8 (offloaded)",
                            );
                            q_gpu.copy_to_host(&mut host_slice[q_off..q_off + q_bytes], stream);
                            sr_gpu.copy_to_host(&mut host_slice[sr_off..sr_off + sr_bytes], stream);
                            sc_gpu.copy_to_host(&mut host_slice[sc_off..sc_off + sc_bytes], stream);
                            ctx.sync();
                        }
                    }
                } else if spec.mode == LoraMode::F32Merge && (is_resident_int8 || offloaded_int8.is_some()) {
                    // GPU FP32 stochastic-rounding merge directly into ConvRot INT8 weight (works for both resident & offloaded layers!)
                    let a_gpu = GpuBuf::alloc(a_bytes.len());
                    let b_gpu = GpuBuf::alloc(b_bytes.len());
                    a_gpu.copy_from_host(&a_bytes, stream);
                    b_gpu.copy_from_host(&b_bytes, stream);

                    let need_a = rank * k * 2;
                    let need_dw = n * k * 2;
                    if merge_a_rot.as_ref().map_or(true, |b| b.bytes < need_a) {
                        merge_a_rot = Some(GpuBuf::alloc(need_a));
                    }
                    if merge_dw_rot.as_ref().map_or(true, |b| b.bytes < need_dw) {
                        merge_dw_rot = Some(GpuBuf::alloc(need_dw));
                    }
                    merge_seed = merge_seed.wrapping_add(1);
                    if is_resident_int8 {
                        cuda_check(
                            unsafe {
                                ffi::h3_dit_merge_lora_stochastic_i8(
                                    ctx.raw,
                                    self.arena.ptr(&format!("{}.weight", target)),
                                    self.arena.ptr(&format!("{}.weight_scale", target)) as *mut f32,
                                    a_gpu.ptr,
                                    b_gpu.ptr,
                                    merge_a_rot.as_ref().unwrap().ptr,
                                    merge_dw_rot.as_ref().unwrap().ptr,
                                    n as i32,
                                    k as i32,
                                    rank as i32,
                                    scale,
                                    merge_seed,
                                )
                            },
                            "lora merge stochastic i8",
                        );
                        ctx.sync();
                    } else if let Some((off_i, w_key, ws_key)) = offloaded_int8 {
                        let off_layer = &mut self.offloaded_layers[off_i];
                        let w_off = off_layer.offsets[&w_key];
                        let ws_off = off_layer.offsets[&ws_key];
                        let w_bytes = n * k;
                        let ws_bytes = n * 4;
                        let w_gpu = GpuBuf::alloc(w_bytes);
                        let ws_gpu = GpuBuf::alloc(ws_bytes);
                        let host_slice = off_layer.host_pinned.as_mut_slice();
                        w_gpu.copy_from_host(&host_slice[w_off..w_off + w_bytes], stream);
                        ws_gpu.copy_from_host(&host_slice[ws_off..ws_off + ws_bytes], stream);
                        cuda_check(
                            unsafe {
                                ffi::h3_dit_merge_lora_stochastic_i8(
                                    ctx.raw,
                                    w_gpu.ptr,
                                    ws_gpu.ptr as *mut f32,
                                    a_gpu.ptr,
                                    b_gpu.ptr,
                                    merge_a_rot.as_ref().unwrap().ptr,
                                    merge_dw_rot.as_ref().unwrap().ptr,
                                    n as i32,
                                    k as i32,
                                    rank as i32,
                                    scale,
                                    merge_seed,
                                )
                            },
                            "lora merge stochastic i8 (offloaded)",
                        );
                        w_gpu.copy_to_host(&mut host_slice[w_off..w_off + w_bytes], stream);
                        ws_gpu.copy_to_host(&mut host_slice[ws_off..ws_off + ws_bytes], stream);
                        ctx.sync();
                    }
                } else {
                    // BF16 bypass (zero per-row heap allocs; concatenate ranks across multiple LoRAs!)
                    let a_len = a_bytes.len() / 2;
                    let mut a_u16 = vec![0u16; a_len];
                    unsafe {
                        std::ptr::copy_nonoverlapping(
                            a_bytes.as_ptr(),
                            a_u16.as_mut_ptr() as *mut u8,
                            a_bytes.len(),
                        );
                    }
                    let b_len = b_bytes.len() / 2;
                    let mut b_u16 = vec![0u16; b_len];
                    unsafe {
                        std::ptr::copy_nonoverlapping(
                            b_bytes.as_ptr(),
                            b_u16.as_mut_ptr() as *mut u8,
                            b_bytes.len(),
                        );
                    }
                    if (scale - 1.0).abs() > 1e-6 {
                        for bv in &mut b_u16 {
                            *bv = f32_to_bf16_bits(bf16_bits_to_f32(*bv) * scale);
                        }
                    }

                    let entry = bypass_acc.entry(target).or_insert_with(|| RawBypass {
                        a_rows: Vec::with_capacity(a_len),
                        b_pieces: Vec::with_capacity(2),
                        rank_total: 0,
                        n,
                        k,
                    });
                    entry.a_rows.extend_from_slice(&a_u16);
                    entry.b_pieces.push((b_u16, rank));
                    entry.rank_total += rank;
                }
            }
        }

        // Upload concatenated BF16 bypass LoRAs to GPU
        for (target, mut raw) in bypass_acc {
            let a_gpu = GpuBuf::alloc(raw.a_rows.len() * 2);
            let a_bytes = unsafe {
                std::slice::from_raw_parts(raw.a_rows.as_ptr() as *const u8, raw.a_rows.len() * 2)
            };
            a_gpu.copy_from_host(a_bytes, stream);

            let b_flat: Vec<u16> = if raw.b_pieces.len() == 1 {
                raw.b_pieces.pop().unwrap().0
            } else {
                let mut flat = vec![0u16; raw.n * raw.rank_total];
                let mut r_off = 0usize;
                for (bp, r) in raw.b_pieces {
                    for row_n in 0..raw.n {
                        let dst = row_n * raw.rank_total + r_off;
                        let src = row_n * r;
                        flat[dst..dst + r].copy_from_slice(&bp[src..src + r]);
                    }
                    r_off += r;
                }
                flat
            };
            let b_gpu = GpuBuf::alloc(b_flat.len() * 2);
            let b_bytes = unsafe {
                std::slice::from_raw_parts(b_flat.as_ptr() as *const u8, b_flat.len() * 2)
            };
            b_gpu.copy_from_host(b_bytes, stream);

            self.bypass_loras.insert(
                target,
                BypassLoraLayer {
                    a_gpu,
                    b_gpu,
                    rank: raw.rank_total,
                    n: raw.n,
                    k: raw.k,
                },
            );
        }
        ctx.sync();
        Ok(())
    }

    /// Run BF16 bypass LoRA (rank-concatenated): out += (x @ A^T) @ B^T
    fn run_bypass_lora(
        &self,
        ctx: &GpuContext,
        layer_key: &str,
        x_bf16: *const c_void,
        out_bf16: *mut c_void,
        lora_mid: &GpuBuf,
        lora_tmp: &GpuBuf,
        m: usize,
        accumulate_into_out: bool,
    ) -> bool {
        let Some(lora) = self.bypass_loras.get(layer_key) else {
            return false;
        };
        // 1. mid[M, R] = x[M, K] @ A[R, K]^T
        cuda_check(
            unsafe {
                ffi::h3_linear_bf16(
                    ctx.raw,
                    x_bf16,
                    lora.a_gpu.ptr,
                    std::ptr::null(),
                    lora_mid.ptr,
                    m as i32,
                    lora.rank as i32,
                    lora.k as i32,
                )
            },
            "lora A",
        );
        // 2. out += mid[M, R] @ B[N, R]^T (in-place cuBLAS beta=1.0 when accumulating -> zero lora_tmp!)
        if accumulate_into_out {
            cuda_check(
                unsafe {
                    ffi::h3_linear_bf16_add(
                        ctx.raw,
                        lora_mid.ptr,
                        lora.b_gpu.ptr,
                        out_bf16,
                        m as i32,
                        lora.n as i32,
                        lora.rank as i32,
                    )
                },
                "lora B add",
            );
        } else {
            cuda_check(
                unsafe {
                    ffi::h3_linear_bf16(
                        ctx.raw,
                        lora_mid.ptr,
                        lora.b_gpu.ptr,
                        std::ptr::null(),
                        out_bf16,
                        m as i32,
                        lora.n as i32,
                        lora.rank as i32,
                    )
                },
                "lora B",
            );
        }
        let _ = lora_tmp;
        true
    }

    /// Run BF16 bypass LoRA for a head slice [h0..h0+ch] of qkv_proj into separate Q, K, V buffers [M, ch*128].
    fn run_bypass_lora_qkv_slice(
        &self,
        ctx: &GpuContext,
        layer_key: &str,
        x_bf16: *const c_void,
        q_out: *mut c_void,
        k_out: *mut c_void,
        v_out: *mut c_void,
        lora_mid: &GpuBuf,
        m: usize,
        h0: usize,
        ch: usize,
    ) {
        let Some(lora) = self.bypass_loras.get(layer_key) else {
            return;
        };
        let cd = ch * DIT_HEAD_DIM;
        cuda_check(
            unsafe {
                ffi::h3_linear_bf16(
                    ctx.raw,
                    x_bf16,
                    lora.a_gpu.ptr,
                    std::ptr::null(),
                    lora_mid.ptr,
                    m as i32,
                    lora.rank as i32,
                    lora.k as i32,
                )
            },
            "lora A qkv_slice",
        );
        let row_bytes = lora.rank * 2;
        let q_row = h0 * DIT_HEAD_DIM;
        let k_row = DIT_INNER + q_row;
        let v_row = 2 * DIT_INNER + q_row;
        for &(row_off, dst) in &[(q_row, q_out), (k_row, k_out), (v_row, v_out)] {
            cuda_check(
                unsafe {
                    ffi::h3_linear_bf16_add(
                        ctx.raw,
                        lora_mid.ptr,
                        lora.b_gpu.offset_ptr(row_off * row_bytes),
                        dst,
                        m as i32,
                        cd as i32,
                        lora.rank as i32,
                    )
                },
                "lora B qkv_slice",
            );
        }
    }

    /// Preprocess Qwen3-VL layer-50 text states [text_len, 5120] -> refined [text_len, 5376] BF16 (once per sampling!)
    pub fn preprocess_text_embeds(
        &self,
        ctx: &GpuContext,
        qwen_hidden_bf16: &GpuBuf,
        text_len: usize,
    ) -> GpuBuf {
        let x = GpuBuf::alloc(text_len * DIT_HIDDEN * 2);
        // condition_proj: 5120 -> 5376 + bias
        cuda_check(
            unsafe {
                ffi::h3_linear_bf16(
                    ctx.raw,
                    qwen_hidden_bf16.ptr,
                    self.arena.ptr("condition_proj.weight"),
                    self.arena.ptr("condition_proj.bias"),
                    x.ptr,
                    text_len as i32,
                    DIT_HIDDEN as i32,
                    5120,
                )
            },
            "condition_proj",
        );

        let norm_buf = GpuBuf::alloc(text_len * DIT_HIDDEN * 2);
        let qkv_buf = GpuBuf::alloc(text_len * 3 * DIT_INNER * 2);
        let attn_out = GpuBuf::alloc(text_len * DIT_INNER * 2);
        let proj_out = GpuBuf::alloc(text_len * DIT_HIDDEN * 2);
        let mlp_fc1 = GpuBuf::alloc(text_len * 2 * DIT_FFN * 2);
        let mlp_act = GpuBuf::alloc(text_len * DIT_FFN * 2);
        let lora_mid = GpuBuf::alloc(text_len * 512 * 2);
        let lora_tmp = GpuBuf::alloc(0);
        let refiner_has_i8 = self
            .arena
            .try_ptr("token_refiner.blocks.0.attn.qkv_proj.weight_scale")
            .is_some();
        let ref_act_i8 = if refiner_has_i8 {
            GpuBuf::alloc(text_len * DIT_FFN)
        } else {
            GpuBuf::alloc(0)
        };
        let ref_act_scale = if refiner_has_i8 {
            GpuBuf::alloc(text_len * 4)
        } else {
            GpuBuf::alloc(0)
        };
        let pdl = self.enable_pdl as i32;
        let run_refiner_linear = |key: &str, x_ptr: *const c_void, out_ptr: *mut c_void, n: usize, k: usize, tag: &str| {
            let w_ptr = self.arena.ptr(&format!("{}.weight", key));
            if let Some(ws_ptr) = self.arena.try_ptr(&format!("{}.weight_scale", key)) {
                cuda_check(
                    unsafe {
                        ffi::h3_dit_convrot_i8(
                            ctx.raw,
                            x_ptr,
                            ref_act_i8.ptr,
                            ref_act_scale.ptr as *mut f32,
                            text_len as i32,
                            k as i32,
                            pdl,
                        )
                    },
                    tag,
                );
                cuda_check(
                    unsafe {
                        ffi::h3_cutlass_int8_gemm_bf16(
                            ctx.raw,
                            ref_act_i8.ptr,
                            w_ptr,
                            ref_act_scale.ptr as *const f32,
                            ws_ptr as *const f32,
                            out_ptr,
                            text_len as i32,
                            n as i32,
                            k as i32,
                        )
                    },
                    tag,
                );
            } else {
                cuda_check(
                    unsafe {
                        ffi::h3_linear_bf16(
                            ctx.raw,
                            x_ptr,
                            w_ptr,
                            std::ptr::null(),
                            out_ptr,
                            text_len as i32,
                            n as i32,
                            k as i32,
                        )
                    },
                    tag,
                );
            }
        };
        let scale_attn = (DIT_HEAD_DIM as f32).powf(-0.5);

        for l in 0..self.refiner_layers {
            let pfx = format!("token_refiner.blocks.{}", l);

            // norm1 -> qkv_proj -> Q/K RMSNorm (no RoPE) -> FlashAttention -> out_proj + residual
            cuda_check(
                unsafe {
                    ffi::h3_rms_norm_bf16(
                        ctx.raw,
                        norm_buf.ptr,
                        x.ptr,
                        self.arena.ptr(&format!("{}.norm1.weight", pfx)),
                        text_len as i32,
                        DIT_HIDDEN as i32,
                        1e-5,
                    )
                },
                "refiner norm1",
            );
            run_refiner_linear(
                &format!("{}.attn.qkv_proj", pfx),
                norm_buf.ptr,
                qkv_buf.ptr,
                3 * DIT_INNER,
                DIT_HIDDEN,
                "refiner qkv",
            );
            self.run_bypass_lora(
                ctx,
                &format!("{}.attn.qkv_proj", pfx),
                norm_buf.ptr,
                qkv_buf.ptr,
                &lora_mid,
                &lora_tmp,
                text_len,
                true,
            );

            // Q/K per-head RMSNorm (no RoPE: pass cos=1, sin=0 or direct rms_norm on head_dim=128)
            // Note: qkv_buf is [text_len, 3, 56, 128]; Q is offset 0, K is offset DIT_INNER*2, V is offset 2*DIT_INNER*2
            // Wait: rms_norm_bf16 works on contiguous rows, whereas Q/K have stride 3*DIT_INNER!
            // Reuse h3_head_norm_rope_split_half_bf16 with identity cos_sin (cos=1, sin=0)!
            let mut id_cs = vec![0.0f32; text_len * 64 * 2];
            for i in 0..(text_len * 64) {
                id_cs[i * 2] = 1.0;
            }
            let id_cs_gpu = GpuBuf::alloc(id_cs.len() * 4);
            let id_bytes = unsafe {
                std::slice::from_raw_parts(id_cs.as_ptr() as *const u8, id_cs.len() * 4)
            };
            id_cs_gpu.copy_from_host(id_bytes, ctx.compute_stream());

            let q_ptr = qkv_buf.ptr;
            let k_ptr = qkv_buf.offset_ptr(DIT_INNER * 2);
            let v_ptr = qkv_buf.offset_ptr(2 * DIT_INNER * 2);
            let stride_s = (3 * DIT_INNER) as i64;
            let stride_h = DIT_HEAD_DIM as i64;
            cuda_check(
                unsafe {
                    ffi::h3_head_norm_rope_split_half_bf16(
                        ctx.raw,
                        q_ptr,
                        id_cs_gpu.ptr as *const f32,
                        self.arena.ptr(&format!("{}.attn.q_norm.weight", pfx)),
                        text_len as i32,
                        DIT_HEADS as i32,
                        DIT_HEAD_DIM as i32,
                        stride_s,
                        stride_h,
                        1e-5,
                        1,
                    )
                },
                "refiner q_norm",
            );
            cuda_check(
                unsafe {
                    ffi::h3_head_norm_rope_split_half_bf16(
                        ctx.raw,
                        k_ptr,
                        id_cs_gpu.ptr as *const f32,
                        self.arena.ptr(&format!("{}.attn.k_norm.weight", pfx)),
                        text_len as i32,
                        DIT_HEADS as i32,
                        DIT_HEAD_DIM as i32,
                        stride_s,
                        stride_h,
                        1e-5,
                        1,
                    )
                },
                "refiner k_norm",
            );

            cuda_check(
                unsafe {
                    ffi::h3_flash_attn_bf16(
                        ctx.raw,
                        q_ptr,
                        k_ptr,
                        v_ptr,
                        attn_out.ptr,
                        1,
                        text_len as i32,
                        text_len as i32,
                        DIT_HEADS as i32,
                        DIT_HEADS as i32,
                        DIT_HEAD_DIM as i32,
                        0,
                        stride_s,
                        stride_h,
                        0,
                        stride_s,
                        stride_h,
                        0,
                        stride_s,
                        stride_h,
                        0,
                        DIT_INNER as i64,
                        DIT_HEAD_DIM as i64,
                        scale_attn,
                        0,
                    )
                },
                "refiner flash_attn",
            );

            run_refiner_linear(
                &format!("{}.attn.out_proj", pfx),
                attn_out.ptr,
                proj_out.ptr,
                DIT_HIDDEN,
                DIT_INNER,
                "refiner out_proj",
            );
            self.run_bypass_lora(
                ctx,
                &format!("{}.attn.out_proj", pfx),
                attn_out.ptr,
                proj_out.ptr,
                &lora_mid,
                &lora_tmp,
                text_len,
                true,
            );
            cuda_check(
                unsafe {
                    ffi::h3_add_inplace_bf16(ctx.raw, x.ptr, proj_out.ptr, text_len * DIT_HIDDEN)
                },
                "refiner res1",
            );

            // norm2 -> fc1 -> swiglu -> fc2 + residual
            cuda_check(
                unsafe {
                    ffi::h3_rms_norm_bf16(
                        ctx.raw,
                        norm_buf.ptr,
                        x.ptr,
                        self.arena.ptr(&format!("{}.norm2.weight", pfx)),
                        text_len as i32,
                        DIT_HIDDEN as i32,
                        1e-5,
                    )
                },
                "refiner norm2",
            );
            run_refiner_linear(
                &format!("{}.mlp.fc1", pfx),
                norm_buf.ptr,
                mlp_fc1.ptr,
                2 * DIT_FFN,
                DIT_HIDDEN,
                "refiner fc1",
            );
            self.run_bypass_lora(
                ctx,
                &format!("{}.mlp.fc1", pfx),
                norm_buf.ptr,
                mlp_fc1.ptr,
                &lora_mid,
                &lora_tmp,
                text_len,
                true,
            );
            cuda_check(
                unsafe {
                    ffi::h3_swiglu_bf16(
                        ctx.raw,
                        mlp_act.ptr,
                        mlp_fc1.ptr,
                        text_len as i32,
                        DIT_FFN as i32,
                    )
                },
                "refiner swiglu",
            );
            run_refiner_linear(
                &format!("{}.mlp.fc2", pfx),
                mlp_act.ptr,
                proj_out.ptr,
                DIT_HIDDEN,
                DIT_FFN,
                "refiner fc2",
            );
            self.run_bypass_lora(
                ctx,
                &format!("{}.mlp.fc2", pfx),
                mlp_act.ptr,
                proj_out.ptr,
                &lora_mid,
                &lora_tmp,
                text_len,
                true,
            );
            cuda_check(
                unsafe {
                    ffi::h3_add_inplace_bf16(ctx.raw, x.ptr, proj_out.ptr, text_len * DIT_HIDDEN)
                },
                "refiner res2",
            );
        }

        // final_norm
        let out = GpuBuf::alloc(text_len * DIT_HIDDEN * 2);
        cuda_check(
            unsafe {
                ffi::h3_rms_norm_bf16(
                    ctx.raw,
                    out.ptr,
                    x.ptr,
                    self.arena.ptr("token_refiner.final_norm.weight"),
                    text_len as i32,
                    DIT_HIDDEN as i32,
                    1e-5,
                )
            },
            "refiner final_norm",
        );
        ctx.sync();
        out
    }

    /// Interpolate adaln_t_table[1025, 8] for each timestep t in `unique_t` -> F16 [M_t, 8] on GPU.
    fn build_t_emb_f16(&self, ctx: &GpuContext, unique_t: &[f64]) -> GpuBuf {
        let mut host_f16 = Vec::with_capacity(unique_t.len() * 8);
        let max_idx = (self.adaln_grid - 1) as f64;
        for &tv in unique_t {
            let pos = tv.clamp(0.0, 1.0) * max_idx;
            let i0 = (pos.floor() as usize).min(self.adaln_grid - 2);
            let frac = (pos - i0 as f64) as f32;
            for c in 0..8 {
                let a = self.adaln_t_table_host[i0 * 8 + c];
                let b = self.adaln_t_table_host[(i0 + 1) * 8 + c];
                let v = a + (b - a) * frac;
                host_f16.push(f32_to_f16_bits(v));
            }
        }
        let buf = GpuBuf::alloc(host_f16.len() * 2);
        let bytes = unsafe {
            std::slice::from_raw_parts(host_f16.as_ptr() as *const u8, host_f16.len() * 2)
        };
        buf.copy_from_host(bytes, ctx.compute_stream());
        buf
    }

    /// Build DiT RoPE cos_sin table [S, 48, 2] f32 on GPU (rot_dim = 96 of 128).
    pub fn build_rope_table_gpu(&self, ctx: &GpuContext, layout: &PackedLayout) -> GpuBuf {
        let s = layout.seq_len;
        let mut cs = vec![0.0f32; s * 48 * 2];
        for tok in 0..s {
            let p = layout.position_ids[tok];
            let base = tok * 48 * 2;
            for ax in 0..3 {
                let coord = p[ax] as f32;
                for k in 0..16 {
                    let ang = coord * self.rope_inv_freq_host[k];
                    let pair = ax * 16 + k;
                    cs[base + pair * 2 + 0] = ang.cos();
                    cs[base + pair * 2 + 1] = ang.sin();
                }
            }
        }
        let buf = GpuBuf::alloc(cs.len() * 4);
        let bytes = unsafe { std::slice::from_raw_parts(cs.as_ptr() as *const u8, cs.len() * 4) };
        buf.copy_from_host(bytes, ctx.compute_stream());
        buf
    }

    /// Single DiT forward step (matches MiniMaxH3Model._forward + ModelSamplingAV scaling!).
    /// Inputs:
    ///   - video_x: [24, T_lat, H_lat, W_lat] f32 (target noisy video latent)
    ///   - audio_x: [32, 2, T_aud] f32 (target noisy audio latent, already unscaled or carried with audio_scale)
    ///   - refined_text_bf16: [text_len, 5376] BF16 on GPU
    ///   - text_token_tags: [text_len] (0=vision, 1=text)
    ///   - cond_video_rows / cond_audio_rows: pre-patchified condition rows (optional)
    ///   - sigma_v: video sigma in (0, 1]
    /// Returns: (-video_vel [24, T, H, W], -audio_vel [32, 2, T_aud]) matching ComfyUI MiniMaxH3Model.forward!
    pub fn forward_step(
        &self,
        ctx: &GpuContext,
        layout: &PackedLayout,
        rope_cs_gpu: &GpuBuf,
        video_x: &[f32],
        latent_t: usize,
        lat_h: usize,
        lat_w: usize,
        audio_x: &[f32],
        audio_t: usize,
        refined_text_bf16: &GpuBuf,
        text_token_tags: &[i32],
        cond_video_rows: Option<&[f32]>,
        cond_audio_rows: Option<&[f32]>,
        sigma_v: f64,
        shift_v: f64,
        shift_a: f64,
        apply_audio_carry_scale: bool,
        lock_audio: bool,
        visual_cond_noise_aug: f64,
        ref_cond_noise_aug: Option<f64>,
        audio_cond_noise_aug: f64,
        attn_mode: &DitAttentionMode,
    ) -> (Vec<f32>, Vec<f32>) {
        let stream = ctx.compute_stream();
        let s = layout.seq_len;
        let eff_carry_scale = apply_audio_carry_scale && !lock_audio;
        let audio_scale = if eff_carry_scale {
            shift_v / shift_a
        } else {
            1.0
        };
        let sigma_vc = sigma_v.max(1e-6);
        let sigma_a = time_shift_sigma(sigma_vc, shift_v, shift_a);
        let carry = if eff_carry_scale {
            (sigma_a / sigma_vc) as f32
        } else {
            1.0f32
        };

        // 1. Un-carry audio latent for internal forward (skipped when audio is locked clean!)
        let audio_unscaled: Vec<f32> = if eff_carry_scale {
            audio_x.iter().map(|&v| v * carry).collect()
        } else {
            audio_x.to_vec()
        };

        // 2. Patchify video & pack audio, project through video_patch_proj / audio_patch_proj (F32 -> BF16)
        let target_v_rows = patchify_video(video_x, latent_t, lat_h, lat_w);
        let target_a_rows = pack_audio(&audio_unscaled, audio_t);

        let all_v_rows: Vec<f32> = if let Some(cv) = cond_video_rows {
            let mut v = Vec::with_capacity(cv.len() + target_v_rows.len());
            v.extend_from_slice(cv);
            v.extend_from_slice(&target_v_rows);
            v
        } else {
            target_v_rows
        };
        let all_a_rows: Vec<f32> = if let Some(ca) = cond_audio_rows {
            let mut a = Vec::with_capacity(ca.len() + target_a_rows.len());
            a.extend_from_slice(ca);
            a.extend_from_slice(&target_a_rows);
            a
        } else {
            target_a_rows
        };

        let n_v_tot = all_v_rows.len() / DIT_VIDEO_PATCH_DIM;
        let n_a_tot = all_a_rows.len() / DIT_AUDIO_DIM;

        let v_in_gpu = GpuBuf::alloc(all_v_rows.len() * 4);
        v_in_gpu.copy_from_host(
            unsafe { std::slice::from_raw_parts(all_v_rows.as_ptr() as *const u8, all_v_rows.len() * 4) },
            stream,
        );
        let v_proj_chunk = n_v_tot.min(16384);
        let v_proj_f32 = GpuBuf::alloc(v_proj_chunk * DIT_HIDDEN * 4);
        let v_emb_bf16 = GpuBuf::alloc(n_v_tot * DIT_HIDDEN * 2);
        let mut vc0 = 0usize;
        while vc0 < n_v_tot {
            let vcm = (n_v_tot - vc0).min(v_proj_chunk);
            cuda_check(
                unsafe {
                    ffi::h3_linear_f32(
                        ctx.raw,
                        v_in_gpu.offset_ptr(vc0 * DIT_VIDEO_PATCH_DIM * 4),
                        self.video_patch_w_f32
                            .as_ref()
                            .map(|b| b.ptr)
                            .unwrap_or_else(|| self.arena.ptr("video_patch_proj.weight")),
                        self.arena.ptr("video_patch_proj.bias"),
                        v_proj_f32.ptr,
                        vcm as i32,
                        DIT_HIDDEN as i32,
                        DIT_VIDEO_PATCH_DIM as i32,
                    )
                },
                "video_patch_proj",
            );
            cuda_check(
                unsafe {
                    ffi::h3_cast_f32_to_bf16(
                        ctx.raw,
                        v_proj_f32.ptr as *const f32,
                        v_emb_bf16.offset_ptr(vc0 * DIT_HIDDEN * 2),
                        vcm * DIT_HIDDEN,
                    )
                },
                "cast v_emb",
            );
            vc0 += vcm;
        }
        drop(v_in_gpu);
        drop(v_proj_f32);

        let a_in_gpu = GpuBuf::alloc(all_a_rows.len() * 4);
        a_in_gpu.copy_from_host(
            unsafe { std::slice::from_raw_parts(all_a_rows.as_ptr() as *const u8, all_a_rows.len() * 4) },
            stream,
        );
        let a_proj_f32 = GpuBuf::alloc(n_a_tot * DIT_HIDDEN * 4);
        cuda_check(
            unsafe {
                ffi::h3_linear_f32(
                    ctx.raw,
                    a_in_gpu.ptr,
                    self.audio_patch_w_f32
                        .as_ref()
                        .map(|b| b.ptr)
                        .unwrap_or_else(|| self.arena.ptr("audio_patch_proj.weight")),
                    self.arena.ptr("audio_patch_proj.bias"),
                    a_proj_f32.ptr,
                    n_a_tot as i32,
                    DIT_HIDDEN as i32,
                    DIT_AUDIO_DIM as i32,
                )
            },
            "audio_patch_proj",
        );
        let a_emb_bf16 = GpuBuf::alloc(n_a_tot * DIT_HIDDEN * 2);
        cuda_check(
            unsafe {
                ffi::h3_cast_f32_to_bf16(
                    ctx.raw,
                    a_proj_f32.ptr as *const f32,
                    a_emb_bf16.ptr,
                    n_a_tot * DIT_HIDDEN,
                )
            },
            "cast a_emb",
        );
        drop(a_in_gpu);
        drop(a_proj_f32);

        // 3. Assemble packed hidden state h[S, 5376] BF16 in segment order
        let h_buf = GpuBuf::alloc(s * DIT_HIDDEN * 2);
        let mut voff = 0usize;
        let mut aoff = 0usize;
        for seg in &layout.segments {
            let n = seg.stop - seg.start;
            let dst = h_buf.offset_ptr(seg.start * DIT_HIDDEN * 2);
            match seg.kind {
                SegmentKind::Text => {
                    cuda_check(
                        unsafe {
                            ffi::h3_cuda_memcpy_d2d_async(
                                dst,
                                refined_text_bf16.ptr,
                                n * DIT_HIDDEN * 2,
                                stream,
                            )
                        },
                        "pack text",
                    );
                }
                SegmentKind::CondVideo | SegmentKind::RefImage | SegmentKind::RefVideo | SegmentKind::Video => {
                    cuda_check(
                        unsafe {
                            ffi::h3_cuda_memcpy_d2d_async(
                                dst,
                                v_emb_bf16.offset_ptr(voff * DIT_HIDDEN * 2),
                                n * DIT_HIDDEN * 2,
                                stream,
                            )
                        },
                        "pack video",
                    );
                    voff += n;
                }
                SegmentKind::CondAudio | SegmentKind::RefAudio | SegmentKind::Audio => {
                    cuda_check(
                        unsafe {
                            ffi::h3_cuda_memcpy_d2d_async(
                                dst,
                                a_emb_bf16.offset_ptr(aoff * DIT_HIDDEN * 2),
                                n * DIT_HIDDEN * 2,
                                stream,
                            )
                        },
                        "pack audio",
                    );
                    aoff += n;
                }
            }
        }
        drop(v_emb_bf16);
        drop(a_emb_bf16);

        // 4. Timesteps & contiguous mod_segments: [(start, stop, mod_row)]
        let t_v = 1.0 - sigma_vc;
        let t_a = 1.0 - sigma_a;
        let t_a_target = if lock_audio { AUDIO_COND_TIMESTEP } else { t_a };
        let t_cond_v = t_v.max(visual_cond_noise_aug);
        let t_ref_v = t_v.max(ref_cond_noise_aug.unwrap_or(visual_cond_noise_aug));
        let t_cond_a = t_a.max(audio_cond_noise_aug);

        let seg_t_val = |k: &SegmentKind| -> f64 {
            segment_timestep(k, t_v, t_a_target, t_cond_v, t_ref_v, t_cond_a)
        };
        let seg_tag = |k: &SegmentKind| -> usize {
            match k {
                SegmentKind::Text => 1,
                SegmentKind::Video | SegmentKind::CondVideo | SegmentKind::RefImage | SegmentKind::RefVideo => 0,
                SegmentKind::Audio | SegmentKind::CondAudio | SegmentKind::RefAudio => 2,
            }
        };

        let mut unique_t: Vec<f64> = vec![t_v, t_a_target];
        for seg in &layout.segments {
            let tv = seg_t_val(&seg.kind);
            if !unique_t.iter().any(|&x| (x - tv).abs() < 1e-12) {
                unique_t.push(tv);
            }
        }
        unique_t.sort_by(|a, b| a.partial_cmp(b).unwrap());
        let find_t_row = |tv: f64| -> usize {
            unique_t
                .iter()
                .position(|&x| (x - tv).abs() < 1e-12)
                .unwrap()
        };

        let mut mod_segments: Vec<(usize, usize, usize)> = Vec::new();
        for seg in &layout.segments {
            let base = find_t_row(seg_t_val(&seg.kind)) * 3;
            if matches!(seg.kind, SegmentKind::Text) && !text_token_tags.is_empty() {
                let len = seg.stop - seg.start;
                let mut rs = 0usize;
                for i in 1..=len {
                    if i == len || text_token_tags[i] != text_token_tags[rs] {
                        mod_segments.push((seg.start + rs, seg.start + i, base + text_token_tags[rs] as usize));
                        rs = i;
                    }
                }
            } else {
                mod_segments.push((seg.start, seg.stop, base + seg_tag(&seg.kind)));
            }
        }

        // Build per-token row_to_mod[S] on GPU for single-pass fused norm+AdaLN+ConvRot
        let mut row_to_mod_host = vec![0i32; s];
        for &(a, b, mr) in &mod_segments {
            for r in a..b {
                row_to_mod_host[r] = mr as i32;
            }
        }
        let row_to_mod_gpu = GpuBuf::alloc(s * 4);
        row_to_mod_gpu.copy_from_host(
            unsafe { std::slice::from_raw_parts(row_to_mod_host.as_ptr() as *const u8, s * 4) },
            stream,
        );

        let t_emb_f16 = self.build_t_emb_f16(ctx, &unique_t);
        let num_t = unique_t.len();
        let adaln_buf = GpuBuf::alloc(num_t * 3 * 6 * DIT_HIDDEN * 2); // F16

        // 5. Reusable chunked + aliased working buffers across all 50 DiTBlocks
        //    - Uses VRAM-aware single-shot qkv_proj [S, 21504] whenever free VRAM safely fits (e.g. up to
        //      S ~ 125k on RTX 5090 — eliminates 7x redundant norm1/Hadamard + 21 narrow GEMMs on 294f/362f --previz-scale 0.5!).
        //    - Automatically falls back to low-VRAM head-sliced QKV (14/8/4 heads) when VRAM is tighter
        //      (e.g. RTX 4090 or ultra-long S = 240k @ 1.0x previz) with 100% bit-identical math!
        let force_split = std::env::var("H3_FORCE_SPLIT_QKV").ok().as_deref() == Some("1");
        let token_chunk: usize = 8192;
        let chunk_cap = s.min(token_chunk);
        let max_k = DIT_FFN; // 14336
        let has_any_lora = !self.bypass_loras.is_empty();
        let max_lora_rank = self
            .bypass_loras
            .values()
            .map(|l| l.rank)
            .max()
            .unwrap_or(0);
        let has_offload = !self.offloaded_layers.is_empty();
        let max_off_bytes = self
            .offloaded_layers
            .iter()
            .map(|o| o.bytes)
            .max()
            .unwrap_or(0);
        let is_packed_w4a8 = matches!(self.weight_format, DitWeightFormat::PackedW4A8ConvRot { .. });
        let is_tela_nvfp4 = matches!(self.weight_format, DitWeightFormat::TelaNvfp4 { .. });
        let tela_svd_rank = match self.weight_format {
            DitWeightFormat::TelaNvfp4 { svd_rank } => svd_rank,
            _ => 0,
        };
        let has_tela_comfy_lora = is_tela_nvfp4 && !self.tela_comfy_loras.is_empty();
        let max_tela_a_bytes = self
            .tela_comfy_loras
            .values()
            .flatten()
            .map(|l| l.a_bf16.len())
            .max()
            .unwrap_or(0);
        let max_tela_b_bytes = self
            .tela_comfy_loras
            .values()
            .flatten()
            .map(|l| l.b_bf16.len())
            .max()
            .unwrap_or(0);

        let unrot_bytes = if has_any_lora || is_tela_nvfp4 {
            chunk_cap * DIT_FFN * 2
        } else {
            0
        };
        let fmt_scratch_bytes = if is_packed_w4a8 {
            (2 * DIT_FFN) * DIT_HIDDEN + DIT_HIDDEN * DIT_FFN // 221 MiB INT8 unpack scratch
        } else if is_tela_nvfp4 {
            (2 * DIT_FFN) * DIT_HIDDEN * 2
                + DIT_HIDDEN * DIT_FFN * 2
                + chunk_cap * tela_svd_rank * 2
                + chunk_cap * DIT_HIDDEN * 2
                + if has_tela_comfy_lora {
                    max_tela_a_bytes + max_tela_b_bytes + 1024 * DIT_FFN * 4
                } else {
                    0
                }
        } else {
            0
        };
        let sage_bytes_for = |hc: usize| -> usize {
            match attn_mode {
                DitAttentionMode::SparseInt8 { .. } => unsafe {
                    ffi::h3_sage_scratch_bytes(s as i32, hc as i32, DIT_HEAD_DIM as i32)
                },
                DitAttentionMode::ExactBf16 => 0,
            }
        };
        let fixed_bytes = chunk_cap * max_k
            + chunk_cap * 4
            + s * DIT_INNER * 2
            + fmt_scratch_bytes
            + if has_any_lora {
                chunk_cap * max_lora_rank * 2 + chunk_cap * DIT_HIDDEN * 2
            } else {
                0
            }
            + if has_offload { 2 * max_off_bytes } else { 0 };
        let free_vram = ctx.free_vram() as usize;
        let full_qkv_work = (s * 3 * DIT_INNER * 2).max(chunk_cap * 2 * DIT_FFN * 2);
        let safety_margin_single: usize = if cfg!(all(feature = "hip", windows)) {
            3400 * 1024 * 1024 // ~3.3 GiB Windows WDDM dedicated-VRAM headroom for AMD HIP
        } else {
            1800 * 1024 * 1024 // 1.76 GiB WDDM/cuBLAS headroom
        };

        let (split_qkv_heads, head_chunk) = if force_split {
            (true, 4usize)
        } else if s <= 48000 {
            let hc = if s <= 20000 { DIT_HEADS } else { 14usize };
            (false, hc)
        } else {
            // Try single-shot QKV first if free VRAM safely accommodates it!
            let mut chosen: Option<(bool, usize)> = None;
            for &hc in &[14usize, 8, 4] {
                let aux = sage_bytes_for(hc).max(unrot_bytes);
                if fixed_bytes + full_qkv_work + aux + safety_margin_single <= free_vram {
                    chosen = Some((false, hc));
                    break;
                }
            }
            if let Some(c) = chosen {
                c
            } else {
                // Low-VRAM head-sliced QKV fallback: choose largest head chunk that fits safely
                let mut hc_split = 4usize;
                let safety_margin_split: usize = if cfg!(all(feature = "hip", windows)) {
                    2200 * 1024 * 1024
                } else {
                    1200 * 1024 * 1024
                };
                let cands: &[usize] = if s > 120000 { &[8, 4] } else { &[14, 8, 4] };
                for &hc in cands {
                    let qkv_b = (s * 3 * hc * DIT_HEAD_DIM * 2).max(chunk_cap * 2 * DIT_FFN * 2);
                    let aux = sage_bytes_for(hc).max(unrot_bytes);
                    if fixed_bytes + qkv_b + aux + safety_margin_split <= free_vram {
                        hc_split = hc;
                        break;
                    }
                }
                (true, hc_split)
            }
        };

        // Allocate hottest weight staging buffers FIRST so Windows WDDM always pins them in dedicated VRAM!
        // When offloaded_layers is empty (RTX 5090), allocates 0 bytes and incurs zero overhead.
        let stage_bufs = if has_offload {
            [GpuBuf::alloc(max_off_bytes), GpuBuf::alloc(max_off_bytes)]
        } else {
            [GpuBuf::alloc(0), GpuBuf::alloc(0)]
        };

        let act_i8 = GpuBuf::alloc(chunk_cap * max_k);
        let act_scale = GpuBuf::alloc(chunk_cap * 4);
        // work_buf aliases qkv_buf ([S, 3*head_chunk*128] when split, else [S, 21504]) and chunked mlp_fc1 [chunk_cap, 28672]
        let qkv_bytes = if split_qkv_heads {
            s * 3 * head_chunk * DIT_HEAD_DIM * 2
        } else {
            s * 3 * DIT_INNER * 2
        };
        let work_bytes = qkv_bytes.max(chunk_cap * 2 * DIT_FFN * 2);
        let work_buf = GpuBuf::alloc(work_bytes);
        let qkv_buf = &work_buf;
        let mlp_fc1 = &work_buf;
        let attn_out = GpuBuf::alloc(s * DIT_INNER * 2);
        let eff_scale = GpuBuf::alloc(DIT_HIDDEN * 4);

        // Format-specific reusable weight unpack / dequant scratch buffers (0 bytes for standard INT8!)
        let w_unpack_a = if is_packed_w4a8 {
            GpuBuf::alloc((2 * DIT_FFN) * DIT_HIDDEN)
        } else {
            GpuBuf::alloc(0)
        };
        let w_unpack_b = if is_packed_w4a8 {
            GpuBuf::alloc(DIT_HIDDEN * DIT_FFN)
        } else {
            GpuBuf::alloc(0)
        };
        let w_bf16_a = if is_tela_nvfp4 {
            GpuBuf::alloc((2 * DIT_FFN) * DIT_HIDDEN * 2)
        } else {
            GpuBuf::alloc(0)
        };
        let w_bf16_b = if is_tela_nvfp4 {
            GpuBuf::alloc(DIT_HIDDEN * DIT_FFN * 2)
        } else {
            GpuBuf::alloc(0)
        };
        let svd_mid = if is_tela_nvfp4 && tela_svd_rank > 0 {
            GpuBuf::alloc(chunk_cap * tela_svd_rank * 2)
        } else {
            GpuBuf::alloc(0)
        };
        let tela_y_tmp = if is_tela_nvfp4 {
            GpuBuf::alloc(chunk_cap * DIT_HIDDEN * 2)
        } else {
            GpuBuf::alloc(0)
        };
        let tela_lora_a = if has_tela_comfy_lora {
            GpuBuf::alloc(max_tela_a_bytes)
        } else {
            GpuBuf::alloc(0)
        };
        let tela_lora_b = if has_tela_comfy_lora {
            GpuBuf::alloc(max_tela_b_bytes)
        } else {
            GpuBuf::alloc(0)
        };
        let tela_dw_f32 = if has_tela_comfy_lora {
            GpuBuf::alloc(1024 * DIT_FFN * 4)
        } else {
            GpuBuf::alloc(0)
        };

        let lora_mid = if has_any_lora {
            GpuBuf::alloc(chunk_cap * max_lora_rank * 2)
        } else {
            GpuBuf::alloc(0)
        };
        let lora_tmp = if has_any_lora {
            GpuBuf::alloc(chunk_cap * DIT_HIDDEN * 2)
        } else {
            GpuBuf::alloc(0)
        };
        // aux_buf aliases head-sliced sage_scratch and chunked unrot_buf [chunk_cap, 14336]: strictly disjoint!
        let sage_bytes = sage_bytes_for(head_chunk);
        let aux_buf = GpuBuf::alloc(sage_bytes.max(unrot_bytes));
        let unrot_buf = &aux_buf;
        let sage_scratch = &aux_buf;

        // Upload per-block protection & Option 3A temporal metadata whenever sparse masking is active (~12 KiB)
        let blk_meta_gpu = match attn_mode {
            DitAttentionMode::SparseInt8 { tau, previz_band_sec, .. }
                if (*tau > 0.0 || *previz_band_sec > 0.0) && !layout.block_time_meta.is_empty() =>
            {
                let b = GpuBuf::alloc(layout.block_time_meta.len() * 4);
                b.copy_from_host(
                    unsafe {
                        std::slice::from_raw_parts(
                            layout.block_time_meta.as_ptr() as *const u8,
                            layout.block_time_meta.len() * 4,
                        )
                    },
                    stream,
                );
                Some(b)
            }
            _ => None,
        };
        let blk_meta_ptr = blk_meta_gpu
            .as_ref()
            .map(|b| b.ptr as *const i32)
            .unwrap_or(std::ptr::null());

        let pdl = self.enable_pdl as i32;
        let attn_scale = (DIT_HEAD_DIM as f32).powf(-0.5);
        let stride_qkv_s = (3 * DIT_INNER) as i64;
        let stride_qkv_h = DIT_HEAD_DIM as i64;

        let h2d_done = [CudaEvent::new(), CudaEvent::new()];
        let compute_done = [CudaEvent::new(), CudaEvent::new()];
        let mut slot_busy = [false, false];
        let xfer_stream = ctx.transfer_stream();

        let queue_prefetch = |off_idx: usize, slot: usize, busy: &[bool; 2]| {
            if busy[slot] {
                compute_done[slot].stream_wait(xfer_stream);
            }
            let off_layer = &self.offloaded_layers[off_idx];
            cuda_check(
                unsafe {
                    ffi::h3_cuda_memcpy_h2d_async(
                        stage_bufs[slot].ptr,
                        off_layer.host_pinned.ptr as *const c_void,
                        off_layer.bytes,
                        xfer_stream,
                    )
                },
                "dit offload prefetch h2d",
            );
            h2d_done[slot].record(xfer_stream);
        };

        if has_offload && self.resident_layers == 0 {
            queue_prefetch(0, 0, &slot_busy);
        }

        // 6. Execute 50 DiTBlocks!
        // Keep at most 2 layers queued ahead on GPU via 2-slot CudaEvent pacing:
        // zero pipeline bubble during normal runs, while Ctrl+C / --cancel-file drains cleanly in ~1-2 layers!
        let layer_done = [CudaEvent::new(), CudaEvent::new()];
        let mut cancelled = false;
        for l in 0..self.num_layers {
            if l >= 2 {
                layer_done[(l - 2) & 1].sync();
            }
            if crate::cuda_mem::is_cancelled() {
                cancelled = true;
                break;
            }
            let pfx = format!("blocks.{}", l);

            // Start async prefetch of first offloaded block behind the final resident block!
            if has_offload && self.resident_layers > 0 && l == self.resident_layers - 1 {
                queue_prefetch(0, 0, &slot_busy);
            }

            let off_state = if l >= self.resident_layers {
                let off_idx = l - self.resident_layers;
                let slot = off_idx & 1;
                // Wait on GPU (compute_stream) for this layer's async H2D to finish
                h2d_done[slot].stream_wait(stream);
                // Immediately start async H2D of next offloaded layer into the other slot!
                if off_idx + 1 < self.offloaded_layers.len() {
                    queue_prefetch(off_idx + 1, slot ^ 1, &slot_busy);
                }
                Some((off_idx, slot))
            } else {
                None
            };

            let w_ptr = |rel: &str| -> *const c_void {
                if let Some((off_idx, slot)) = off_state {
                    let off = self.offloaded_layers[off_idx].offsets[rel];
                    stage_bufs[slot].offset_ptr(off) as *const c_void
                } else {
                    self.arena.ptr(&format!("{}.{}", pfx, rel))
                }
            };
            let try_w_ptr = |rel: &str| -> Option<*const c_void> {
                if let Some((off_idx, slot)) = off_state {
                    self.offloaded_layers[off_idx]
                        .offsets
                        .get(rel)
                        .map(|&off| stage_bufs[slot].offset_ptr(off) as *const c_void)
                } else {
                    self.arena
                        .try_ptr(&format!("{}.{}", pfx, rel))
                        .map(|p| p as *const c_void)
                }
            };

            let prepare_w_i8 = |sub: &str, dst_buf: &GpuBuf, n: usize, k: usize| -> (*const c_void, *const f32) {
                match self.weight_format {
                    DitWeightFormat::Int8ConvRot => (
                        w_ptr(&format!("{}.weight", sub)),
                        w_ptr(&format!("{}.weight_scale", sub)) as *const f32,
                    ),
                    DitWeightFormat::PackedW4A8ConvRot {
                        bits,
                        group_size,
                        s_rel_is_fp8,
                        use_fixed_lut,
                    } => {
                        let cb_ptr = try_w_ptr(&format!("{}.weight_codebook", sub))
                            .map(|p| p as *const f32)
                            .unwrap_or(std::ptr::null());
                        cuda_check(
                            unsafe {
                                ffi::h3_unpack_w4a8_to_i8(
                                    ctx.raw,
                                    w_ptr(&format!("{}.weight", sub)),
                                    w_ptr(&format!("{}.weight_s_rel", sub)),
                                    cb_ptr,
                                    dst_buf.ptr,
                                    n as i32,
                                    k as i32,
                                    bits as i32,
                                    group_size as i32,
                                    s_rel_is_fp8 as i32,
                                    use_fixed_lut as i32,
                                )
                            },
                            "dit unpack w4a8",
                        );
                        (
                            dst_buf.ptr as *const c_void,
                            w_ptr(&format!("{}.weight_s_channel", sub)) as *const f32,
                        )
                    }
                    DitWeightFormat::TelaNvfp4 { .. } => (std::ptr::null(), std::ptr::null()),
                }
            };

            let prepare_tela_bf16 = |sub: &str, dst_buf: &GpuBuf, n: usize, k: usize| {
                let ss_ptr = try_w_ptr(&format!("{}.smooth_scale", sub)).unwrap_or(std::ptr::null());
                cuda_check(
                    unsafe {
                        ffi::h3_dequant_tela_nvfp4_to_bf16(
                            ctx.raw,
                            w_ptr(&format!("{}.weight", sub)),
                            w_ptr(&format!("{}.weight_scale", sub)),
                            w_ptr(&format!("{}.weight_scale_2", sub)) as *const f32,
                            ss_ptr,
                            dst_buf.ptr,
                            n as i32,
                            k as i32,
                        )
                    },
                    "dit dequant tela nvfp4",
                );
                let full_key = format!("{}.{}", pfx, sub);
                if let Some(loras) = self.tela_comfy_loras.get(&full_key) {
                    for lr in loras {
                        tela_lora_a.copy_from_host(&lr.a_bf16, stream);
                        tela_lora_b.copy_from_host(&lr.b_bf16, stream);
                        cuda_check(
                            unsafe {
                                ffi::h3_dit_merge_lora_comfy_bf16(
                                    ctx.raw,
                                    dst_buf.ptr,
                                    tela_lora_a.ptr,
                                    tela_lora_b.ptr,
                                    tela_dw_f32.ptr,
                                    1024,
                                    n as i32,
                                    k as i32,
                                    lr.rank as i32,
                                    lr.scale,
                                )
                            },
                            "dit tela comfy lora",
                        );
                    }
                }
            };

            // (a) adaln_proj: [num_t, 8] -> [num_t, 96768] F16 (= [num_t*3, 6, 5376])
            cuda_check(
                unsafe {
                    ffi::h3_linear_f16(
                        ctx.raw,
                        t_emb_f16.ptr,
                        w_ptr("adaln_proj.linear.weight"),
                        w_ptr("adaln_proj.linear.bias"),
                        adaln_buf.ptr,
                        num_t as i32,
                        (3 * 6 * DIT_HIDDEN) as i32,
                        8,
                    )
                },
                "dit adaln_proj",
            );

            // (b)-(e) QKV proj + Q/K RMSNorm + RoPE + Attention
            let qkv_lora_key = format!("{}.attn.qkv_proj", pfx);
            let qkv_has_lora = self.bypass_loras.contains_key(&qkv_lora_key);
            let norm1_w = w_ptr("norm1.weight");
            let (qkv_w, qkv_ws) = if is_tela_nvfp4 {
                prepare_tela_bf16("attn.qkv_proj", &w_bf16_a, 3 * DIT_INNER, DIT_HIDDEN);
                (w_bf16_a.ptr as *const c_void, std::ptr::null())
            } else {
                prepare_w_i8("attn.qkv_proj", &w_unpack_a, 3 * DIT_INNER, DIT_HIDDEN)
            };
            let qkv_ld = if is_tela_nvfp4 && tela_svd_rank > 0 {
                try_w_ptr("attn.qkv_proj.lora_down")
            } else {
                None
            };
            let qkv_lu = if is_tela_nvfp4 && tela_svd_rank > 0 {
                try_w_ptr("attn.qkv_proj.lora_up")
            } else {
                None
            };
            let q_norm_w = w_ptr("attn.q_norm.weight");
            let k_norm_w = w_ptr("attn.k_norm.weight");

            if split_qkv_heads {
                // Low-VRAM exact head-sliced QKV + RoPE + Attention (8 heads at a time -> fits 362f+previz!)
                let mut h0 = 0usize;
                while h0 < DIT_HEADS {
                    let ch = (DIT_HEADS - h0).min(head_chunk);
                    let cd = ch * DIT_HEAD_DIM;
                    let q_slice_bytes = s * cd * 2;
                    let q_base = qkv_buf.offset_ptr(0);
                    let k_base = qkv_buf.offset_ptr(q_slice_bytes);
                    let v_base = qkv_buf.offset_ptr(2 * q_slice_bytes);

                    let q_row = h0 * DIT_HEAD_DIM;
                    let k_row = DIT_INNER + q_row;
                    let v_row = 2 * DIT_INNER + q_row;
                    let w_elem_bytes = if is_tela_nvfp4 { 2usize } else { 1usize };
                    let qw_ptr = unsafe { (qkv_w as *const u8).add(q_row * DIT_HIDDEN * w_elem_bytes) as *const c_void };
                    let kw_ptr = unsafe { (qkv_w as *const u8).add(k_row * DIT_HIDDEN * w_elem_bytes) as *const c_void };
                    let vw_ptr = unsafe { (qkv_w as *const u8).add(v_row * DIT_HIDDEN * w_elem_bytes) as *const c_void };
                    let qws_ptr = if is_tela_nvfp4 { std::ptr::null() } else { unsafe { qkv_ws.add(q_row) } };
                    let kws_ptr = if is_tela_nvfp4 { std::ptr::null() } else { unsafe { qkv_ws.add(k_row) } };
                    let vws_ptr = if is_tela_nvfp4 { std::ptr::null() } else { unsafe { qkv_ws.add(v_row) } };

                    let mut c0 = 0usize;
                    while c0 < s {
                        let cm = (s - c0).min(chunk_cap);
                        let q_dst = qkv_buf.offset_ptr(c0 * cd * 2);
                        let k_dst = qkv_buf.offset_ptr(q_slice_bytes + c0 * cd * 2);
                        let v_dst = qkv_buf.offset_ptr(2 * q_slice_bytes + c0 * cd * 2);
                        cuda_check(
                            unsafe {
                                ffi::h3_dit_norm_adaln_convrot_i8(
                                    ctx.raw,
                                    h_buf.offset_ptr(c0 * DIT_HIDDEN * 2),
                                    norm1_w,
                                    adaln_buf.ptr,
                                    (row_to_mod_gpu.ptr as *const i32).add(c0),
                                    0,
                                    1,
                                    act_i8.ptr,
                                    act_scale.ptr as *mut f32,
                                    if qkv_has_lora || is_tela_nvfp4 { unrot_buf.ptr } else { std::ptr::null_mut() },
                                    cm as i32,
                                    DIT_HIDDEN as i32,
                                    1e-5,
                                    pdl,
                                )
                            },
                            "dit norm1_adaln_convrot split",
                        );
                        if is_tela_nvfp4 {
                            for &(w_p, row_off, dst_p) in &[
                                (qw_ptr, q_row, q_dst),
                                (kw_ptr, k_row, k_dst),
                                (vw_ptr, v_row, v_dst),
                            ] {
                                cuda_check(
                                    unsafe {
                                        ffi::h3_linear_bf16(
                                            ctx.raw,
                                            unrot_buf.ptr,
                                            w_p,
                                            std::ptr::null(),
                                            dst_p,
                                            cm as i32,
                                            cd as i32,
                                            DIT_HIDDEN as i32,
                                        )
                                    },
                                    "dit tela qkv_proj split",
                                );
                                if let (Some(ld), Some(lu)) = (qkv_ld, qkv_lu) {
                                    if row_off == q_row {
                                        cuda_check(
                                            unsafe {
                                                ffi::h3_linear_bf16(
                                                    ctx.raw,
                                                    unrot_buf.ptr,
                                                    ld,
                                                    std::ptr::null(),
                                                    svd_mid.ptr,
                                                    cm as i32,
                                                    tela_svd_rank as i32,
                                                    DIT_HIDDEN as i32,
                                                )
                                            },
                                            "dit tela qkv svd down split",
                                        );
                                    }
                                    let lu_slice = unsafe {
                                        (lu as *const u8).add(row_off * tela_svd_rank * 2) as *const c_void
                                    };
                                    cuda_check(
                                        unsafe {
                                            ffi::h3_linear_bf16_add(
                                                ctx.raw,
                                                svd_mid.ptr,
                                                lu_slice,
                                                dst_p,
                                                cm as i32,
                                                cd as i32,
                                                tela_svd_rank as i32,
                                            )
                                        },
                                        "dit tela qkv svd up split",
                                    );
                                }
                            }
                        } else {
                            for &(w_p, ws_p, dst_p) in &[
                                (qw_ptr, qws_ptr, q_dst),
                                (kw_ptr, kws_ptr, k_dst),
                                (vw_ptr, vws_ptr, v_dst),
                            ] {
                                cuda_check(
                                    unsafe {
                                        ffi::h3_cutlass_int8_gemm_bf16(
                                            ctx.raw,
                                            act_i8.ptr,
                                            w_p,
                                            act_scale.ptr as *const f32,
                                            ws_p,
                                            dst_p,
                                            cm as i32,
                                            cd as i32,
                                            DIT_HIDDEN as i32,
                                        )
                                    },
                                    "dit cutlass qkv_proj split",
                                );
                            }
                        }
                        if qkv_has_lora {
                            self.run_bypass_lora_qkv_slice(
                                ctx,
                                &qkv_lora_key,
                                unrot_buf.ptr,
                                q_dst,
                                k_dst,
                                v_dst,
                                &lora_mid,
                                cm,
                                h0,
                                ch,
                            );
                        }
                        c0 += cm;
                    }

                    // Q/K RMSNorm + Split-Half Partial RoPE on [3, 1, S, ch, 128] (layout 2)
                    cuda_check(
                        unsafe {
                            ffi::h3_rms_rope_split_half_bf16(
                                ctx.raw,
                                qkv_buf.ptr,
                                rope_cs_gpu.ptr as *const f32,
                                q_norm_w,
                                k_norm_w,
                                1,
                                s as i32,
                                ch as i32,
                                DIT_HEAD_DIM as i32,
                                96,
                                1e-5,
                                2, // [3, B, S, H, D] layout
                            )
                        },
                        "dit rms_rope split",
                    );

                    let o_h = attn_out.offset_ptr(h0 * DIT_HEAD_DIM * 2);
                    let stride_split_s = cd as i64;
                    match attn_mode {
                        DitAttentionMode::ExactBf16 => {
                            cuda_check(
                                unsafe {
                                    ffi::h3_flash_attn_bf16(
                                        ctx.raw,
                                        q_base,
                                        k_base,
                                        v_base,
                                        o_h,
                                        1,
                                        s as i32,
                                        s as i32,
                                        ch as i32,
                                        ch as i32,
                                        DIT_HEAD_DIM as i32,
                                        0,
                                        stride_split_s,
                                        stride_qkv_h,
                                        0,
                                        stride_split_s,
                                        stride_qkv_h,
                                        0,
                                        stride_split_s,
                                        stride_qkv_h,
                                        0,
                                        DIT_INNER as i64,
                                        DIT_HEAD_DIM as i64,
                                        attn_scale,
                                        0,
                                    )
                                },
                                "dit flash_attn split",
                            );
                        }
                        DitAttentionMode::SparseInt8 {
                            tau,
                            always_dense_head_blocks,
                            fp8_mode,
                            pv_skip_log2,
                            previz_band_sec,
                            ..
                        } => {
                            let band_cs = if *previz_band_sec > 0.0 {
                                (*previz_band_sec * 100.0).round() as i32
                            } else {
                                0
                            };
                            cuda_check(
                                unsafe {
                                    ffi::h3_sage_sparse_attn_d128_bf16_v2(
                                        ctx.raw,
                                        q_base,
                                        k_base,
                                        v_base,
                                        o_h,
                                        s as i32,
                                        ch as i32,
                                        stride_split_s,
                                        stride_qkv_h,
                                        stride_split_s,
                                        stride_qkv_h,
                                        stride_split_s,
                                        stride_qkv_h,
                                        DIT_INNER as i64,
                                        DIT_HEAD_DIM as i64,
                                        attn_scale,
                                        *tau,
                                        *always_dense_head_blocks as i32,
                                        std::ptr::null(),
                                        0,
                                        std::ptr::null_mut(),
                                        sage_scratch.ptr,
                                        pdl,
                                        *fp8_mode,
                                        *pv_skip_log2,
                                        blk_meta_ptr,
                                        band_cs,
                                    )
                                },
                                "dit sage_sparse_attn split",
                            );
                        }
                    }
                    h0 += ch;
                }
            } else {
                // Fast single-shot QKV path for normal cuts (S <= 48000)
                let mut c0 = 0usize;
                while c0 < s {
                    let cm = (s - c0).min(chunk_cap);
                    cuda_check(
                        unsafe {
                            ffi::h3_dit_norm_adaln_convrot_i8(
                                ctx.raw,
                                h_buf.offset_ptr(c0 * DIT_HIDDEN * 2),
                                norm1_w,
                                adaln_buf.ptr,
                                (row_to_mod_gpu.ptr as *const i32).add(c0),
                                0,
                                1,
                                act_i8.ptr,
                                act_scale.ptr as *mut f32,
                                if qkv_has_lora || is_tela_nvfp4 { unrot_buf.ptr } else { std::ptr::null_mut() },
                                cm as i32,
                                DIT_HIDDEN as i32,
                                1e-5,
                                pdl,
                            )
                        },
                        "dit norm1_adaln_convrot",
                    );
                    let qkv_dst_c = qkv_buf.offset_ptr(c0 * 3 * DIT_INNER * 2);
                    if is_tela_nvfp4 {
                        cuda_check(
                            unsafe {
                                ffi::h3_linear_bf16(
                                    ctx.raw,
                                    unrot_buf.ptr,
                                    qkv_w,
                                    std::ptr::null(),
                                    qkv_dst_c,
                                    cm as i32,
                                    (3 * DIT_INNER) as i32,
                                    DIT_HIDDEN as i32,
                                )
                            },
                            "dit tela qkv_proj",
                        );
                        if let (Some(ld), Some(lu)) = (qkv_ld, qkv_lu) {
                            cuda_check(
                                unsafe {
                                    ffi::h3_linear_bf16(
                                        ctx.raw,
                                        unrot_buf.ptr,
                                        ld,
                                        std::ptr::null(),
                                        svd_mid.ptr,
                                        cm as i32,
                                        tela_svd_rank as i32,
                                        DIT_HIDDEN as i32,
                                    )
                                },
                                "dit tela qkv svd down",
                            );
                            cuda_check(
                                unsafe {
                                    ffi::h3_linear_bf16_add(
                                        ctx.raw,
                                        svd_mid.ptr,
                                        lu,
                                        qkv_dst_c,
                                        cm as i32,
                                        (3 * DIT_INNER) as i32,
                                        tela_svd_rank as i32,
                                    )
                                },
                                "dit tela qkv svd up",
                            );
                        }
                    } else {
                        cuda_check(
                            unsafe {
                                ffi::h3_cutlass_int8_gemm_bf16(
                                    ctx.raw,
                                    act_i8.ptr,
                                    qkv_w,
                                    act_scale.ptr as *const f32,
                                    qkv_ws,
                                    qkv_dst_c,
                                    cm as i32,
                                    (3 * DIT_INNER) as i32,
                                    DIT_HIDDEN as i32,
                                )
                            },
                            "dit cutlass qkv_proj",
                        );
                    }
                    if qkv_has_lora {
                        self.run_bypass_lora(
                            ctx,
                            &qkv_lora_key,
                            unrot_buf.ptr,
                            qkv_buf.offset_ptr(c0 * 3 * DIT_INNER * 2),
                            &lora_mid,
                            &lora_tmp,
                            cm,
                            true,
                        );
                    }
                    c0 += cm;
                }

                // (d) Fused Q/K RMSNorm + Split-Half Partial RoPE (rot_dim=96 of 128) in place on qkv_buf
                cuda_check(
                    unsafe {
                        ffi::h3_rms_rope_split_half_bf16(
                            ctx.raw,
                            qkv_buf.ptr,
                            rope_cs_gpu.ptr as *const f32,
                            q_norm_w,
                            k_norm_w,
                            1,
                            s as i32,
                            DIT_HEADS as i32,
                            DIT_HEAD_DIM as i32,
                            96,
                            1e-5,
                            0, // [S, 3, H, D] layout
                        )
                    },
                    "dit rms_rope",
                );

                // (e) Attention (Exact BF16 FlashAttention or Head-Sliced SageAttention INT8 Block-Sparse)
                match attn_mode {
                    DitAttentionMode::ExactBf16 => {
                        let q_ptr = qkv_buf.ptr;
                        let k_ptr = qkv_buf.offset_ptr(DIT_INNER * 2);
                        let v_ptr = qkv_buf.offset_ptr(2 * DIT_INNER * 2);
                        cuda_check(
                            unsafe {
                                ffi::h3_flash_attn_bf16(
                                    ctx.raw,
                                    q_ptr,
                                    k_ptr,
                                    v_ptr,
                                    attn_out.ptr,
                                    1,
                                    s as i32,
                                    s as i32,
                                    DIT_HEADS as i32,
                                    DIT_HEADS as i32,
                                    DIT_HEAD_DIM as i32,
                                    0,
                                    stride_qkv_s,
                                    stride_qkv_h,
                                    0,
                                    stride_qkv_s,
                                    stride_qkv_h,
                                    0,
                                    stride_qkv_s,
                                    stride_qkv_h,
                                    0,
                                    DIT_INNER as i64,
                                    DIT_HEAD_DIM as i64,
                                    attn_scale,
                                    0,
                                )
                            },
                            "dit flash_attn",
                        );
                    }
                    DitAttentionMode::SparseInt8 {
                        tau,
                        always_dense_head_blocks,
                        fp8_mode,
                        pv_skip_log2,
                        previz_band_sec,
                        ..
                    } => {
                        let band_cs = if *previz_band_sec > 0.0 {
                            (*previz_band_sec * 100.0).round() as i32
                        } else {
                            0
                        };
                        let mut h0 = 0usize;
                        while h0 < DIT_HEADS {
                            let ch = (DIT_HEADS - h0).min(head_chunk);
                            let q_h = qkv_buf.offset_ptr(h0 * DIT_HEAD_DIM * 2);
                            let k_h = qkv_buf.offset_ptr((DIT_INNER + h0 * DIT_HEAD_DIM) * 2);
                            let v_h = qkv_buf.offset_ptr((2 * DIT_INNER + h0 * DIT_HEAD_DIM) * 2);
                            let o_h = attn_out.offset_ptr(h0 * DIT_HEAD_DIM * 2);
                            cuda_check(
                                unsafe {
                                    ffi::h3_sage_sparse_attn_d128_bf16_v2(
                                        ctx.raw,
                                        q_h,
                                        k_h,
                                        v_h,
                                        o_h,
                                        s as i32,
                                        ch as i32,
                                        stride_qkv_s,
                                        stride_qkv_h,
                                        stride_qkv_s,
                                        stride_qkv_h,
                                        stride_qkv_s,
                                        stride_qkv_h,
                                        DIT_INNER as i64,
                                        DIT_HEAD_DIM as i64,
                                        attn_scale,
                                        *tau,
                                        *always_dense_head_blocks as i32,
                                        std::ptr::null(),
                                        0,
                                        std::ptr::null_mut(),
                                        sage_scratch.ptr,
                                        pdl,
                                        *fp8_mode,
                                        *pv_skip_log2,
                                        blk_meta_ptr,
                                        band_cs,
                                    )
                                },
                                "dit sage_sparse_attn",
                            );
                            h0 += ch;
                        }
                    }
                }
            }

            // (f) Chunked out_proj + Gated-Residual
            let out_lora_key = format!("{}.attn.out_proj", pfx);
            let out_has_lora = self.bypass_loras.contains_key(&out_lora_key);
            let (out_w, out_ws) = if is_tela_nvfp4 {
                prepare_tela_bf16("attn.out_proj", &w_bf16_a, DIT_HIDDEN, DIT_INNER);
                (w_bf16_a.ptr as *const c_void, std::ptr::null())
            } else {
                prepare_w_i8("attn.out_proj", &w_unpack_a, DIT_HIDDEN, DIT_INNER)
            };
            let out_ld = if is_tela_nvfp4 && tela_svd_rank > 0 {
                try_w_ptr("attn.out_proj.lora_down")
            } else {
                None
            };
            let out_lu = if is_tela_nvfp4 && tela_svd_rank > 0 {
                try_w_ptr("attn.out_proj.lora_up")
            } else {
                None
            };
            for &(seg_a, seg_b, mod_r) in &mod_segments {
                if seg_b <= seg_a {
                    continue;
                }
                if !is_tela_nvfp4 {
                    cuda_check(
                        unsafe {
                            ffi::h3_dit_mul_wscale_gate(
                                ctx.raw,
                                out_ws,
                                adaln_buf.ptr,
                                mod_r as i32,
                                2, // gate_msa
                                eff_scale.ptr as *mut f32,
                                DIT_HIDDEN as i32,
                            )
                        },
                        "dit out_proj wscale*gate",
                    );
                }
                let mut c0 = seg_a;
                while c0 < seg_b {
                    let cm = (seg_b - c0).min(chunk_cap);
                    let a_ptr = attn_out.offset_ptr(c0 * DIT_INNER * 2);
                    let h_ptr = h_buf.offset_ptr(c0 * DIT_HIDDEN * 2);
                    if !is_tela_nvfp4 {
                        cuda_check(
                            unsafe {
                                ffi::h3_dit_convrot_i8(
                                    ctx.raw,
                                    a_ptr,
                                    act_i8.ptr,
                                    act_scale.ptr as *mut f32,
                                    cm as i32,
                                    DIT_INNER as i32,
                                    pdl,
                                )
                            },
                            "dit convrot out_proj",
                        );
                    }
                    if out_has_lora {
                        self.run_bypass_lora(
                            ctx,
                            &out_lora_key,
                            a_ptr,
                            lora_tmp.ptr,
                            &lora_mid,
                            &lora_tmp,
                            cm,
                            false,
                        );
                        cuda_check(
                            unsafe {
                                ffi::h3_dit_add_gated_lora(
                                    ctx.raw,
                                    h_ptr,
                                    lora_tmp.ptr,
                                    adaln_buf.ptr,
                                    mod_r as i32,
                                    2, // gate_msa
                                    cm as i32,
                                    DIT_HIDDEN as i32,
                                )
                            },
                            "dit out_proj gated lora",
                        );
                    }
                    if is_tela_nvfp4 {
                        cuda_check(
                            unsafe {
                                ffi::h3_linear_bf16(
                                    ctx.raw,
                                    a_ptr,
                                    out_w,
                                    std::ptr::null(),
                                    tela_y_tmp.ptr,
                                    cm as i32,
                                    DIT_HIDDEN as i32,
                                    DIT_INNER as i32,
                                )
                            },
                            "dit tela out_proj",
                        );
                        if let (Some(ld), Some(lu)) = (out_ld, out_lu) {
                            cuda_check(
                                unsafe {
                                    ffi::h3_linear_bf16(
                                        ctx.raw,
                                        a_ptr,
                                        ld,
                                        std::ptr::null(),
                                        svd_mid.ptr,
                                        cm as i32,
                                        tela_svd_rank as i32,
                                        DIT_INNER as i32,
                                    )
                                },
                                "dit tela out svd down",
                            );
                            cuda_check(
                                unsafe {
                                    ffi::h3_linear_bf16_add(
                                        ctx.raw,
                                        svd_mid.ptr,
                                        lu,
                                        tela_y_tmp.ptr,
                                        cm as i32,
                                        DIT_HIDDEN as i32,
                                        tela_svd_rank as i32,
                                    )
                                },
                                "dit tela out svd up",
                            );
                        }
                        cuda_check(
                            unsafe {
                                ffi::h3_dit_add_gated_lora(
                                    ctx.raw,
                                    h_ptr,
                                    tela_y_tmp.ptr,
                                    adaln_buf.ptr,
                                    mod_r as i32,
                                    2, // gate_msa
                                    cm as i32,
                                    DIT_HIDDEN as i32,
                                )
                            },
                            "dit tela out_proj res",
                        );
                    } else {
                        cuda_check(
                            unsafe {
                                ffi::h3_cutlass_int8_gemm_res_bf16(
                                    ctx.raw,
                                    act_i8.ptr,
                                    out_w,
                                    act_scale.ptr as *const f32,
                                    eff_scale.ptr as *const f32,
                                    h_ptr,
                                    h_ptr,
                                    cm as i32,
                                    DIT_HIDDEN as i32,
                                    DIT_INNER as i32,
                                )
                            },
                            "dit cutlass out_proj res",
                        );
                    }
                    c0 += cm;
                }
            }

            // (g)-(j) Chunked MLP: norm2 -> fc1 -> swiglu -> fc2 + gated residual (reuses work_buf as mlp_fc1!)
            let norm2_w = w_ptr("norm2.weight");
            let fc1_lora_key = format!("{}.mlp.fc1", pfx);
            let fc1_has_lora = self.bypass_loras.contains_key(&fc1_lora_key);
            let (fc1_w, fc1_ws) = if is_tela_nvfp4 {
                prepare_tela_bf16("mlp.fc1", &w_bf16_a, 2 * DIT_FFN, DIT_HIDDEN);
                (w_bf16_a.ptr as *const c_void, std::ptr::null())
            } else {
                prepare_w_i8("mlp.fc1", &w_unpack_a, 2 * DIT_FFN, DIT_HIDDEN)
            };
            let fc1_ld = if is_tela_nvfp4 && tela_svd_rank > 0 {
                try_w_ptr("mlp.fc1.lora_down")
            } else {
                None
            };
            let fc1_lu = if is_tela_nvfp4 && tela_svd_rank > 0 {
                try_w_ptr("mlp.fc1.lora_up")
            } else {
                None
            };
            let fc2_lora_key = format!("{}.mlp.fc2", pfx);
            let fc2_has_lora = self.bypass_loras.contains_key(&fc2_lora_key);
            let (fc2_w, fc2_ws) = if is_tela_nvfp4 {
                prepare_tela_bf16("mlp.fc2", &w_bf16_b, DIT_HIDDEN, DIT_FFN);
                (w_bf16_b.ptr as *const c_void, std::ptr::null())
            } else {
                prepare_w_i8("mlp.fc2", &w_unpack_b, DIT_HIDDEN, DIT_FFN)
            };
            let fc2_ld = if is_tela_nvfp4 && tela_svd_rank > 0 {
                try_w_ptr("mlp.fc2.lora_down")
            } else {
                None
            };
            let fc2_lu = if is_tela_nvfp4 && tela_svd_rank > 0 {
                try_w_ptr("mlp.fc2.lora_up")
            } else {
                None
            };

            for &(seg_a, seg_b, mod_r) in &mod_segments {
                if seg_b <= seg_a {
                    continue;
                }
                if !is_tela_nvfp4 {
                    cuda_check(
                        unsafe {
                            ffi::h3_dit_mul_wscale_gate(
                                ctx.raw,
                                fc2_ws,
                                adaln_buf.ptr,
                                mod_r as i32,
                                5, // gate_mlp
                                eff_scale.ptr as *mut f32,
                                DIT_HIDDEN as i32,
                            )
                        },
                        "dit fc2 wscale*gate",
                    );
                }
                let mut c0 = seg_a;
                while c0 < seg_b {
                    let cm = (seg_b - c0).min(chunk_cap);
                    let h_ptr = h_buf.offset_ptr(c0 * DIT_HIDDEN * 2);
                    cuda_check(
                        unsafe {
                            ffi::h3_dit_norm_adaln_convrot_i8(
                                ctx.raw,
                                h_ptr,
                                norm2_w,
                                adaln_buf.ptr,
                                (row_to_mod_gpu.ptr as *const i32).add(c0),
                                3,
                                4,
                                act_i8.ptr,
                                act_scale.ptr as *mut f32,
                                if fc1_has_lora || is_tela_nvfp4 { unrot_buf.ptr } else { std::ptr::null_mut() },
                                cm as i32,
                                DIT_HIDDEN as i32,
                                1e-5,
                                pdl,
                            )
                        },
                        "dit norm2_adaln_convrot",
                    );
                    if is_tela_nvfp4 {
                        cuda_check(
                            unsafe {
                                ffi::h3_linear_bf16(
                                    ctx.raw,
                                    unrot_buf.ptr,
                                    fc1_w,
                                    std::ptr::null(),
                                    mlp_fc1.ptr,
                                    cm as i32,
                                    (2 * DIT_FFN) as i32,
                                    DIT_HIDDEN as i32,
                                )
                            },
                            "dit tela fc1",
                        );
                        if let (Some(ld), Some(lu)) = (fc1_ld, fc1_lu) {
                            cuda_check(
                                unsafe {
                                    ffi::h3_linear_bf16(
                                        ctx.raw,
                                        unrot_buf.ptr,
                                        ld,
                                        std::ptr::null(),
                                        svd_mid.ptr,
                                        cm as i32,
                                        tela_svd_rank as i32,
                                        DIT_HIDDEN as i32,
                                    )
                                },
                                "dit tela fc1 svd down",
                            );
                            cuda_check(
                                unsafe {
                                    ffi::h3_linear_bf16_add(
                                        ctx.raw,
                                        svd_mid.ptr,
                                        lu,
                                        mlp_fc1.ptr,
                                        cm as i32,
                                        (2 * DIT_FFN) as i32,
                                        tela_svd_rank as i32,
                                    )
                                },
                                "dit tela fc1 svd up",
                            );
                        }
                    } else {
                        cuda_check(
                            unsafe {
                                ffi::h3_cutlass_int8_gemm_bf16(
                                    ctx.raw,
                                    act_i8.ptr,
                                    fc1_w,
                                    act_scale.ptr as *const f32,
                                    fc1_ws,
                                    mlp_fc1.ptr,
                                    cm as i32,
                                    (2 * DIT_FFN) as i32,
                                    DIT_HIDDEN as i32,
                                )
                            },
                            "dit cutlass fc1",
                        );
                    }
                    if fc1_has_lora {
                        self.run_bypass_lora(
                            ctx,
                            &fc1_lora_key,
                            unrot_buf.ptr,
                            mlp_fc1.ptr,
                            &lora_mid,
                            &lora_tmp,
                            cm,
                            true,
                        );
                    }
                    if is_tela_nvfp4 {
                        cuda_check(
                            unsafe {
                                ffi::h3_swiglu_bf16(
                                    ctx.raw,
                                    unrot_buf.ptr,
                                    mlp_fc1.ptr,
                                    cm as i32,
                                    DIT_FFN as i32,
                                )
                            },
                            "dit tela swiglu",
                        );
                    } else {
                        cuda_check(
                            unsafe {
                                ffi::h3_dit_swiglu_convrot_i8(
                                    ctx.raw,
                                    mlp_fc1.ptr,
                                    act_i8.ptr,
                                    act_scale.ptr as *mut f32,
                                    if fc2_has_lora { unrot_buf.ptr } else { std::ptr::null_mut() },
                                    cm as i32,
                                    DIT_FFN as i32,
                                    pdl,
                                )
                            },
                            "dit swiglu_convrot",
                        );
                    }
                    if fc2_has_lora {
                        self.run_bypass_lora(
                            ctx,
                            &fc2_lora_key,
                            unrot_buf.ptr,
                            lora_tmp.ptr,
                            &lora_mid,
                            &lora_tmp,
                            cm,
                            false,
                        );
                        cuda_check(
                            unsafe {
                                ffi::h3_dit_add_gated_lora(
                                    ctx.raw,
                                    h_ptr,
                                    lora_tmp.ptr,
                                    adaln_buf.ptr,
                                    mod_r as i32,
                                    5, // gate_mlp
                                    cm as i32,
                                    DIT_HIDDEN as i32,
                                )
                            },
                            "dit fc2 gated lora",
                        );
                    }
                    if is_tela_nvfp4 {
                        cuda_check(
                            unsafe {
                                ffi::h3_linear_bf16(
                                    ctx.raw,
                                    unrot_buf.ptr,
                                    fc2_w,
                                    std::ptr::null(),
                                    tela_y_tmp.ptr,
                                    cm as i32,
                                    DIT_HIDDEN as i32,
                                    DIT_FFN as i32,
                                )
                            },
                            "dit tela fc2",
                        );
                        if let (Some(ld), Some(lu)) = (fc2_ld, fc2_lu) {
                            cuda_check(
                                unsafe {
                                    ffi::h3_linear_bf16(
                                        ctx.raw,
                                        unrot_buf.ptr,
                                        ld,
                                        std::ptr::null(),
                                        svd_mid.ptr,
                                        cm as i32,
                                        tela_svd_rank as i32,
                                        DIT_FFN as i32,
                                    )
                                },
                                "dit tela fc2 svd down",
                            );
                            cuda_check(
                                unsafe {
                                    ffi::h3_linear_bf16_add(
                                        ctx.raw,
                                        svd_mid.ptr,
                                        lu,
                                        tela_y_tmp.ptr,
                                        cm as i32,
                                        DIT_HIDDEN as i32,
                                        tela_svd_rank as i32,
                                    )
                                },
                                "dit tela fc2 svd up",
                            );
                        }
                        cuda_check(
                            unsafe {
                                ffi::h3_dit_add_gated_lora(
                                    ctx.raw,
                                    h_ptr,
                                    tela_y_tmp.ptr,
                                    adaln_buf.ptr,
                                    mod_r as i32,
                                    5, // gate_mlp
                                    cm as i32,
                                    DIT_HIDDEN as i32,
                                )
                            },
                            "dit tela fc2 res",
                        );
                    } else {
                        cuda_check(
                            unsafe {
                                ffi::h3_cutlass_int8_gemm_res_bf16(
                                    ctx.raw,
                                    act_i8.ptr,
                                    fc2_w,
                                    act_scale.ptr as *const f32,
                                    eff_scale.ptr as *const f32,
                                    h_ptr,
                                    h_ptr,
                                    cm as i32,
                                    DIT_HIDDEN as i32,
                                    DIT_FFN as i32,
                                )
                            },
                            "dit cutlass fc2 res",
                        );
                    }
                    c0 += cm;
                }
            }

            if let Some((_, slot)) = off_state {
                compute_done[slot].record(stream);
                slot_busy[slot] = true;
            }
            layer_done[l & 1].record(stream);
        }

        if cancelled {
            ctx.sync();
            if has_offload {
                ctx.sync_transfer();
            }
            return (Vec::new(), Vec::new());
        }

        // Release large DiT block workspaces BEFORE FinalLayer allocates F32 output buffers!
        if has_offload {
            ctx.sync();
            ctx.sync_transfer();
        }
        drop(stage_bufs);
        drop(w_unpack_a);
        drop(w_unpack_b);
        drop(w_bf16_a);
        drop(w_bf16_b);
        drop(svd_mid);
        drop(tela_y_tmp);
        drop(tela_lora_a);
        drop(tela_lora_b);
        drop(tela_dw_f32);
        drop(work_buf);
        drop(attn_out);
        drop(aux_buf);
        drop(act_i8);
        drop(act_scale);
        drop(eff_scale);
        drop(lora_mid);
        drop(lora_tmp);
        drop(row_to_mod_gpu);
        drop(adaln_buf);

        // 7. FinalLayer: adaln_proj -> norm + shift/scale -> video_out (F32) & audio_out (F32)
        let final_adaln = GpuBuf::alloc(num_t * 2 * DIT_HIDDEN * 2);
        cuda_check(
            unsafe {
                ffi::h3_linear_f16(
                    ctx.raw,
                    t_emb_f16.ptr,
                    self.arena.ptr("final_layer.adaln_proj.linear.weight"),
                    self.arena.ptr("final_layer.adaln_proj.linear.bias"),
                    final_adaln.ptr,
                    num_t as i32,
                    (2 * DIT_HIDDEN) as i32,
                    8,
                )
            },
            "dit final adaln",
        );

        let vid_seg = layout
            .segments
            .iter()
            .find(|seg| matches!(seg.kind, SegmentKind::Video))
            .unwrap();
        let aud_seg = layout
            .segments
            .iter()
            .find(|seg| matches!(seg.kind, SegmentKind::Audio))
            .unwrap();
        let n_vid = vid_seg.stop - vid_seg.start;
        let n_aud = aud_seg.stop - aud_seg.start;

        let vid_mod_f32 = GpuBuf::alloc(n_vid * DIT_HIDDEN * 4);
        cuda_check(
            unsafe {
                ffi::h3_dit_final_norm_adaln_f32(
                    ctx.raw,
                    h_buf.offset_ptr(vid_seg.start * DIT_HIDDEN * 2),
                    self.arena.ptr("final_layer.norm.weight"),
                    final_adaln.ptr,
                    find_t_row(t_v) as i32,
                    vid_mod_f32.ptr as *mut f32,
                    n_vid as i32,
                    DIT_HIDDEN as i32,
                    1e-5,
                )
            },
            "dit final norm video",
        );
        let vid_out_gpu = GpuBuf::alloc(n_vid * DIT_VIDEO_PATCH_DIM * 4);
        cuda_check(
            unsafe {
                ffi::h3_linear_f32(
                    ctx.raw,
                    vid_mod_f32.ptr,
                    self.video_out_w_f32
                        .as_ref()
                        .map(|b| b.ptr)
                        .unwrap_or_else(|| self.arena.ptr("final_layer.video_out.weight")),
                    self.arena.ptr("final_layer.video_out.bias"),
                    vid_out_gpu.ptr,
                    n_vid as i32,
                    DIT_VIDEO_PATCH_DIM as i32,
                    DIT_HIDDEN as i32,
                )
            },
            "dit final video_out",
        );

        let aud_mod_f32 = GpuBuf::alloc(n_aud * DIT_HIDDEN * 4);
        cuda_check(
            unsafe {
                ffi::h3_dit_final_norm_adaln_f32(
                    ctx.raw,
                    h_buf.offset_ptr(aud_seg.start * DIT_HIDDEN * 2),
                    self.arena.ptr("final_layer.norm.weight"),
                    final_adaln.ptr,
                    find_t_row(t_a_target) as i32,
                    aud_mod_f32.ptr as *mut f32,
                    n_aud as i32,
                    DIT_HIDDEN as i32,
                    1e-5,
                )
            },
            "dit final norm audio",
        );
        let aud_out_gpu = GpuBuf::alloc(n_aud * DIT_AUDIO_DIM * 4);
        cuda_check(
            unsafe {
                ffi::h3_linear_f32(
                    ctx.raw,
                    aud_mod_f32.ptr,
                    self.audio_out_w_f32
                        .as_ref()
                        .map(|b| b.ptr)
                        .unwrap_or_else(|| self.arena.ptr("final_layer.audio_out.weight")),
                    self.arena.ptr("final_layer.audio_out.bias"),
                    aud_out_gpu.ptr,
                    n_aud as i32,
                    DIT_AUDIO_DIM as i32,
                    DIT_HIDDEN as i32,
                )
            },
            "dit final audio_out",
        );

        // Download video & audio outputs
        let mut vid_rows_host = vec![0.0f32; n_vid * DIT_VIDEO_PATCH_DIM];
        vid_out_gpu.copy_to_host(
            unsafe {
                std::slice::from_raw_parts_mut(
                    vid_rows_host.as_mut_ptr() as *mut u8,
                    vid_rows_host.len() * 4,
                )
            },
            stream,
        );
        let mut aud_rows_host = vec![0.0f32; n_aud * DIT_AUDIO_DIM];
        aud_out_gpu.copy_to_host(
            unsafe {
                std::slice::from_raw_parts_mut(
                    aud_rows_host.as_mut_ptr() as *mut u8,
                    aud_rows_host.len() * 4,
                )
            },
            stream,
        );
        ctx.sync();

        // Unpatchify & negate (matching ComfyUI: return [-video_out, -audio_out])
        let mut video_vel = unpatchify_video(&vid_rows_host, latent_t, lat_h, lat_w);
        for v in &mut video_vel {
            *v = -*v;
        }
        let mut audio_vel = unpack_audio(&aud_rows_host, audio_t);
        for v in &mut audio_vel {
            *v = -*v;
        }

        // ModelSamplingAV carry-scale derivative conversion (if enabled and audio is not locked)
        if eff_carry_scale {
            let c1 = (1.0 - audio_scale) as f32;
            let c2 = (1.0 + (audio_scale - 1.0) * sigma_a) as f32;
            for i in 0..audio_vel.len() {
                audio_vel[i] = c1 * audio_unscaled[i] + c2 * audio_vel[i];
            }
        }

        (video_vel, audio_vel)
    }
}

/// Exact normalized 256-point Regular Hadamard transform (ConvRot H4^⊗4 / 16, self-inverse),
/// matching `comfy_kitchen._build_hadamard(256)` and `fwht256_regular_64t` in `h3_dit_kernels.cu`.
fn fwht256_inplace(x: &mut [f32]) {
    debug_assert_eq!(x.len(), 256);
    #[inline]
    fn h4_reg(x: &mut [f32], i0: usize, i1: usize, i2: usize, i3: usize) {
        let (a, b, c, d) = (x[i0], x[i1], x[i2], x[i3]);
        let hs = 0.5f32 * (a + b + c + d);
        x[i0] = hs - d;
        x[i1] = hs - c;
        x[i2] = hs - b;
        x[i3] = hs - a;
    }
    for &stride in &[1usize, 4, 16, 64] {
        let block = stride * 4;
        let mut base = 0usize;
        while base < 256 {
            for j in 0..stride {
                let p = base + j;
                h4_reg(x, p, p + stride, p + 2 * stride, p + 3 * stride);
            }
            base += block;
        }
    }
}

/// Map a packed sequence segment kind to its flow-matching timestep value.
/// `SegmentKind::RefVideo` stays bound to `t_cond_v` (same as `CondVideo`), while
/// `SegmentKind::RefImage` uses the optionally decoupled `t_ref_v`.
pub fn segment_timestep(
    kind: &SegmentKind,
    t_v: f64,
    t_a_target: f64,
    t_cond_v: f64,
    t_ref_v: f64,
    t_cond_a: f64,
) -> f64 {
    match kind {
        SegmentKind::Text | SegmentKind::Video => t_v,
        SegmentKind::Audio => t_a_target,
        SegmentKind::CondVideo | SegmentKind::RefVideo => t_cond_v,
        SegmentKind::RefImage => t_ref_v,
        SegmentKind::CondAudio | SegmentKind::RefAudio => t_cond_a,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fwht256_is_self_inverse() {
        let orig: Vec<f32> = (0..256).map(|i| ((i as f32) * 0.137).sin()).collect();
        let mut x = orig.clone();
        fwht256_inplace(&mut x);
        // Should actually rotate
        let diff_mid: f32 = x.iter().zip(&orig).map(|(a, b)| (a - b).abs()).sum();
        assert!(diff_mid > 10.0);
        // Applying a second time recovers orig exactly
        fwht256_inplace(&mut x);
        for (a, b) in x.iter().zip(&orig) {
            assert!((a - b).abs() < 1e-5, "fwht256 mismatch: {} vs {}", a, b);
        }
    }

    #[test]
    fn weight_format_labels() {
        assert_eq!(DitWeightFormat::Int8ConvRot.label(), "INT8-ConvRot");
        assert_eq!(
            DitWeightFormat::PackedW4A8ConvRot {
                bits: 6,
                group_size: 32,
                s_rel_is_fp8: true,
                use_fixed_lut: false,
            }
            .label(),
            "W6A8-ConvRot"
        );
        assert_eq!(
            DitWeightFormat::PackedW4A8ConvRot {
                bits: 4,
                group_size: 16,
                s_rel_is_fp8: true,
                use_fixed_lut: true,
            }
            .label(),
            "W4A8-ConvRot"
        );
        assert_eq!(DitWeightFormat::TelaNvfp4 { svd_rank: 32 }.label(), "tela-NVFP4");
    }

    #[test]
    fn packed_layout_ref_rope_t_gap_default_zero_is_bit_identical() {
        let text_len = 16usize;
        let latent_t = 4usize;
        let lat_h = 4usize;
        let lat_w = 4usize;
        let audio_t = 3usize;
        let kf = vec![KeyframeCond {
            resolved_frame_index: 0,
            video_latent: Some((vec![0.0; 24 * 1 * lat_h * lat_w], 1, lat_h, lat_w)),
            audio_latent: None,
        }];
        let refs = vec![RefBlock::Image {
            latent: vec![0.0; 24 * 1 * lat_h * lat_w],
            lh: lat_h,
            lw: lat_w,
        }];

        let base = PackedLayout::build(text_len, latent_t, lat_h, lat_w, audio_t, &kf, &refs, 0.0);
        let gapped = PackedLayout::build(text_len, latent_t, lat_h, lat_w, audio_t, &kf, &refs, 4.0);

        assert_eq!(base.seq_len, gapped.seq_len);
        assert_eq!(base.segments.len(), gapped.segments.len());
        assert_eq!(base.block_time_meta, gapped.block_time_meta);

        // At default gap = 0.0, cursor = text_len + 1.0 (exact upstream formula)
        let ref_span = base
            .segments
            .iter()
            .find(|s| s.kind == SegmentKind::RefImage)
            .expect("RefImage segment");
        let kf_span = base
            .segments
            .iter()
            .find(|s| s.kind == SegmentKind::CondVideo)
            .expect("CondVideo segment");
        let aud_span = base
            .segments
            .iter()
            .find(|s| s.kind == SegmentKind::Audio)
            .expect("Audio segment");
        let vid_span = base
            .segments
            .iter()
            .find(|s| s.kind == SegmentKind::Video)
            .expect("Video segment");

        assert_eq!(base.position_ids[ref_span.start][0].to_bits(), (text_len as f64).to_bits());
        assert_eq!(base.position_ids[kf_span.start][0].to_bits(), (text_len as f64 + 1.0).to_bits());
        assert_eq!(base.position_ids[aud_span.start][0].to_bits(), (text_len as f64 + 1.0).to_bits());
        assert_eq!(base.position_ids[vid_span.start][0].to_bits(), (text_len as f64 + 1.0).to_bits());

        // At gap = 4.0, Text & RefImage stay bit-identical at original t, while CondVideo/Audio/Video shift by +4.0
        for r in 0..text_len {
            assert_eq!(gapped.position_ids[r], base.position_ids[r]);
        }
        for r in ref_span.start..ref_span.stop {
            assert_eq!(gapped.position_ids[r][0].to_bits(), base.position_ids[r][0].to_bits());
            assert_eq!(gapped.position_ids[r][1].to_bits(), base.position_ids[r][1].to_bits());
            assert_eq!(gapped.position_ids[r][2].to_bits(), base.position_ids[r][2].to_bits());
        }
        for span in [kf_span, aud_span, vid_span] {
            for r in span.start..span.stop {
                assert_eq!(
                    gapped.position_ids[r][0].to_bits(),
                    (base.position_ids[r][0] + 4.0).to_bits()
                );
                assert_eq!(gapped.position_ids[r][1].to_bits(), base.position_ids[r][1].to_bits());
                assert_eq!(gapped.position_ids[r][2].to_bits(), base.position_ids[r][2].to_bits());
            }
        }

        // With empty refs, ref_rope_t_gap must have zero effect
        let no_ref_0 = PackedLayout::build(text_len, latent_t, lat_h, lat_w, audio_t, &kf, &[], 0.0);
        let no_ref_4 = PackedLayout::build(text_len, latent_t, lat_h, lat_w, audio_t, &kf, &[], 4.0);
        assert_eq!(no_ref_0.position_ids, no_ref_4.position_ids);
    }

    #[test]
    fn ref_video_segment_kind_maps_to_t_cond_v_while_ref_image_uses_t_ref_v() {
        let refs = vec![
            RefBlock::Image {
                latent: vec![0.0; 24 * 1 * 4 * 4],
                lh: 4,
                lw: 4,
            },
            RefBlock::VideoAudio {
                latent: vec![0.0; 24 * 2 * 4 * 4],
                vt: 2,
                lh: 4,
                lw: 4,
                audio_latent: None,
                rt: 0,
            },
        ];
        let layout = PackedLayout::build(8, 4, 4, 4, 2, &[], &refs, 0.0);
        assert!(layout.segments.iter().any(|s| s.kind == SegmentKind::RefImage));
        assert!(layout.segments.iter().any(|s| s.kind == SegmentKind::RefVideo));

        let t_v: f64 = 0.25;
        let t_a: f64 = 0.50;
        let t_cond_v = t_v.max(0.999);
        let t_ref_v = t_v.max(0.90);
        let t_cond_a: f64 = 1.0;

        assert_eq!(
            segment_timestep(&SegmentKind::CondVideo, t_v, t_a, t_cond_v, t_ref_v, t_cond_a),
            t_cond_v
        );
        assert_eq!(
            segment_timestep(&SegmentKind::RefVideo, t_v, t_a, t_cond_v, t_ref_v, t_cond_a),
            t_cond_v
        );
        assert_eq!(
            segment_timestep(&SegmentKind::RefImage, t_v, t_a, t_cond_v, t_ref_v, t_cond_a),
            t_ref_v
        );
        assert_ne!(t_ref_v, t_cond_v);
    }
}
