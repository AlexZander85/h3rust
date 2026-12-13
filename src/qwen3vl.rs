#![allow(dead_code)]

use crate::cuda_mem::{CudaEvent, GpuBuf, GpuContext, PinnedBuf};
use crate::ffi::{self, cuda_check};
use crate::safetensors::{GpuWeightArena, PinnedRingLoader, SafetensorsFile, parallel_read_range};
use crate::tokenizer::{QwenTokenizer, TOKEN_ENDOFTEXT, TOKEN_VISION_END, TOKEN_VISION_START};
use std::collections::HashMap;
use std::ffi::c_void;
use std::path::Path;

/// Single Qwen3-VL LM layer packed into contiguous 256B-aligned pinned host RAM
/// for overlapped async H2D double-buffered streaming on <= 16 GiB GPUs.
pub struct QwenOffloadedLayer {
    pub host_pinned: PinnedBuf,
    pub bytes: usize,
    pub offsets: HashMap<String, usize>,
}

pub struct Qwen3VL32B {
    pub arena: GpuWeightArena,
    /// Expanded per-row FP32 scales when `model.embed_tokens.weight_scale` is a scalar
    /// (`int8_tensorwise`, shape `()` or `[1]`), e.g. ComfyUI `qwen3vl_32b_heretic_minimax_h3_nvfp4`.
    pub embed_scales_expanded: Option<GpuBuf>,
    pub num_layers: usize,
    pub resident_layers: usize,
    pub offloaded_layers: Vec<QwenOffloadedLayer>,
    pub vision_depth: usize,
}

#[inline]
fn align_up_256(x: usize) -> usize {
    (x + 255) & !255
}

fn parse_qwen_layer_idx(name: &str) -> Option<(usize, &str)> {
    let rest = name.strip_prefix("model.layers.")?;
    let dot = rest.find('.')?;
    let idx = rest[..dot].parse::<usize>().ok()?;
    Some((idx, &rest[dot + 1..]))
}

/// Output of Qwen3-VL-32B text/vision encoding for MiniMax H3.
pub struct H3TextConditioning {
    /// Unnormalized hidden states after layer 50: [seq_len, 5120] BF16 on GPU.
    pub hidden_bf16: GpuBuf,
    pub seq_len: usize,
    /// Per-token adaLN modality tag: 0 = video (vision tokens + flanking start/end), 1 = text.
    pub token_tags: Vec<i32>,
}

/// Vision input block (either single image duplicated to 2 temporal frames, or 2-frame video pair).
#[derive(Clone)]
pub struct VisionBlockInput {
    /// RGB float32 in [0, 1], shape [num_frames, H, W, 3] where num_frames is 1 or 2.
    pub frames_hwc: Vec<f32>,
    pub num_frames: usize,
    pub height: usize,
    pub width: usize,
}

/// One segment in the H3 prompt sequence.
#[derive(Clone)]
pub enum PromptSegment {
    Text(String),
    Vision(VisionBlockInput),
}

struct VisionEncoded {
    merged_f32: GpuBuf,          // [n_merged, 5120] FP32
    deepstack_f32: [GpuBuf; 3],  // 3 x [n_merged, 5120] FP32
    grid_h: usize,
    grid_w: usize,
    n_merged: usize,
}

#[inline]
pub fn f32_to_bf16_bits(v: f32) -> u16 {
    let bits = v.to_bits();
    let lsb = (bits >> 16) & 1;
    let rounded = bits.wrapping_add(0x7FFF + lsb);
    (rounded >> 16) as u16
}

#[inline]
pub fn bf16_bits_to_f32(b: u16) -> f32 {
    f32::from_bits((b as u32) << 16)
}

/// Exact bilinear resize matching PyTorch F.interpolate(..., mode="bilinear", align_corners=False)
fn bilinear_resize_rgb(
    src_hwc: &[f32],
    src_h: usize,
    src_w: usize,
    dst_h: usize,
    dst_w: usize,
) -> Vec<f32> {
    let mut dst = vec![0.0f32; dst_h * dst_w * 3];
    let scale_y = src_h as f32 / dst_h as f32;
    let scale_x = src_w as f32 / dst_w as f32;
    for y in 0..dst_h {
        let fy = (y as f32 + 0.5) * scale_y - 0.5;
        let y0 = (fy.floor() as isize).clamp(0, src_h as isize - 1) as usize;
        let y1 = (y0 + 1).min(src_h - 1);
        let wy = (fy - fy.floor()).clamp(0.0, 1.0);
        let wy = if fy < 0.0 || fy > (src_h as f32 - 1.0) { 0.0 } else { wy };
        for x in 0..dst_w {
            let fx = (x as f32 + 0.5) * scale_x - 0.5;
            let x0 = (fx.floor() as isize).clamp(0, src_w as isize - 1) as usize;
            let x1 = (x0 + 1).min(src_w - 1);
            let wx = (fx - fx.floor()).clamp(0.0, 1.0);
            let wx = if fx < 0.0 || fx > (src_w as f32 - 1.0) { 0.0 } else { wx };

            let p00 = (y0 * src_w + x0) * 3;
            let p01 = (y0 * src_w + x1) * 3;
            let p10 = (y1 * src_w + x0) * 3;
            let p11 = (y1 * src_w + x1) * 3;
            let d = (y * dst_w + x) * 3;
            for c in 0..3 {
                let top = src_hwc[p00 + c] * (1.0 - wx) + src_hwc[p01 + c] * wx;
                let bot = src_hwc[p10 + c] * (1.0 - wx) + src_hwc[p11 + c] * wx;
                dst[d + c] = top * (1.0 - wy) + bot * wy;
            }
        }
    }
    dst
}

/// Resize & patchify 1 image (duplicated to 2 frames) or 2 video frames for Qwen3-VL Vision (FP32).
fn preprocess_vision_block(vb: &VisionBlockInput) -> (Vec<f32>, usize, usize) {
    let patch_size = 16usize;
    let merge_size = 2usize;
    let factor = patch_size * merge_size; // 32
    let min_pixels = 3136.0f64;
    let max_pixels = 12845056.0f64;

    let h = vb.height;
    let w = vb.width;
    let mut h_bar = ((h as f64 / factor as f64).round() as usize) * factor;
    let mut w_bar = ((w as f64 / factor as f64).round() as usize) * factor;
    if (h_bar * w_bar) as f64 > max_pixels {
        let beta = ((h * w) as f64 / max_pixels).sqrt();
        h_bar = factor.max(((h as f64 / beta / factor as f64).floor() as usize) * factor);
        w_bar = factor.max(((w as f64 / beta / factor as f64).floor() as usize) * factor);
    } else if ((h_bar * w_bar) as f64) < min_pixels {
        let beta = (min_pixels / (h * w) as f64).sqrt();
        h_bar = ((h as f64 * beta / factor as f64).ceil() as usize) * factor;
        w_bar = ((w as f64 * beta / factor as f64).ceil() as usize) * factor;
    }

    let f0 = bilinear_resize_rgb(&vb.frames_hwc[..h * w * 3], h, w, h_bar, w_bar);
    let f1 = if vb.num_frames >= 2 {
        bilinear_resize_rgb(&vb.frames_hwc[h * w * 3..2 * h * w * 3], h, w, h_bar, w_bar)
    } else {
        f0.clone()
    };

    let grid_h = h_bar / patch_size;
    let grid_w = w_bar / patch_size;
    let mh = grid_h / merge_size;
    let mw = grid_w / merge_size;
    let patch_dim = 3 * 2 * patch_size * patch_size; // 1536
    let mut out = vec![0.0f32; grid_h * grid_w * patch_dim];

    // Order: (mh, mw, mr=2, mc=2) -> each patch is [c=3, t=2, ph=16, pw=16]
    let mut tok = 0usize;
    for bh in 0..mh {
        for bw in 0..mw {
            for mr in 0..merge_size {
                for mc in 0..merge_size {
                    let py0 = (bh * merge_size + mr) * patch_size;
                    let px0 = (bw * merge_size + mc) * patch_size;
                    let dst_base = tok * patch_dim;
                    for c in 0..3 {
                        for t in 0..2 {
                            let frame = if t == 0 { &f0 } else { &f1 };
                            for ph in 0..patch_size {
                                for pw in 0..patch_size {
                                    let val = frame[((py0 + ph) * w_bar + (px0 + pw)) * 3 + c];
                                    let norm = (val - 0.5) / 0.5;
                                    let off = ((c * 2 + t) * patch_size + ph) * patch_size + pw;
                                    out[dst_base + off] = norm;
                                }
                            }
                        }
                    }
                    tok += 1;
                }
            }
        }
    }
    (out, grid_h, grid_w)
}

impl Qwen3VL32B {
    /// Automatically choose how many Qwen3-VL LM layers to offload to pinned host RAM:
    /// - >= 22 GiB total AND >= 19 GiB free (RTX 5090 32 GiB / RTX 4090 24 GiB): 0 layers offloaded
    /// - < 22 GiB (16 GiB RTX 5060 Ti / 5070 Ti) or tighter free VRAM: keep as many layers resident
    ///   as safely fit after reserving 6.0 GiB for visual encoder, embed_tokens, 2x staging, LM scratch,
    ///   and WDDM headroom (~285 MiB/layer). Overridable via `H3_QWEN_OFFLOAD_LAYERS=<N>`.
    pub fn auto_offload_layers(ctx: &GpuContext, num_layers: usize) -> usize {
        if let Ok(val) = std::env::var("H3_QWEN_OFFLOAD_LAYERS") {
            if let Ok(n) = val.trim().parse::<usize>() {
                return n.min(num_layers);
            }
        }
        let gib = 1024.0 * 1024.0 * 1024.0;
        let total_gib = ctx.total_vram as f64 / gib;
        let free_gib = ctx.free_vram() as f64 / gib;
        if total_gib >= 22.0 && free_gib >= 19.0 {
            return 0;
        }
        // Each Qwen3-VL-32B NVFP4 LM layer is ~0.270 GiB (~0.285 GiB with alignment margin).
        let budget_gib = (free_gib - 6.0).max(0.0);
        let resident = ((budget_gib / 0.285).floor() as usize).min(num_layers);
        num_layers.saturating_sub(resident)
    }

    pub fn load<P: AsRef<Path>>(
        ctx: &GpuContext,
        ring: &mut PinnedRingLoader,
        path: P,
    ) -> Result<Self, String> {
        let st = SafetensorsFile::open(path)?;

        let mut num_layers = 0usize;
        while st
            .tensors
            .contains_key(&format!("model.layers.{}.input_layernorm.weight", num_layers))
        {
            num_layers += 1;
        }
        let mut vision_depth = 0usize;
        while st
            .tensors
            .contains_key(&format!("visual.blocks.{}.norm1.weight", vision_depth))
        {
            vision_depth += 1;
        }

        let eff_offload = Self::auto_offload_layers(ctx, num_layers).min(num_layers);
        let resident_layers = num_layers - eff_offload;

        let arena = ring.load_safetensors_to_gpu(&st, ctx.transfer_stream(), |name, _| {
            if name.ends_with(".comfy_quant") {
                return false;
            }
            match parse_qwen_layer_idx(name) {
                Some((idx, _)) => idx < resident_layers,
                None => true,
            }
        })?;
        ctx.sync_transfer();

        let mut offloaded_layers = Vec::with_capacity(eff_offload);
        for l in resident_layers..num_layers {
            let pfx = format!("model.layers.{}.", l);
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
            let mut host_pinned = PinnedBuf::try_alloc_cold(total_bytes)?;
            let dst_all = host_pinned.as_mut_slice();
            for (off, meta) in layer_metas {
                parallel_read_range(
                    &st.path,
                    meta.file_offset,
                    &mut dst_all[off..off + meta.nbytes],
                    ring.num_threads,
                )?;
            }
            offloaded_layers.push(QwenOffloadedLayer {
                host_pinned,
                bytes: total_bytes,
                offsets,
            });
        }

        let embed_scales_expanded = match (
            st.tensors.get("model.embed_tokens.weight"),
            st.tensors.get("model.embed_tokens.weight_scale"),
        ) {
            (Some(w_meta), Some(s_meta)) if s_meta.nbytes == 4 => {
                let vocab = w_meta.shape.first().copied().unwrap_or(151936);
                let mut raw = [0u8; 4];
                parallel_read_range(&st.path, s_meta.file_offset, &mut raw, 1)?;
                let scale_val = f32::from_le_bytes(raw);
                let expanded = vec![scale_val; vocab];
                let buf = GpuBuf::alloc(vocab * 4);
                let bytes = unsafe {
                    std::slice::from_raw_parts(expanded.as_ptr() as *const u8, vocab * 4)
                };
                buf.copy_from_host(bytes, ctx.transfer_stream());
                ctx.sync_transfer();
                Some(buf)
            }
            _ => None,
        };

        Ok(Self {
            arena,
            embed_scales_expanded,
            num_layers,
            resident_layers,
            offloaded_layers,
            vision_depth,
        })
    }

    /// Encode one image or 2-frame video block through Qwen3-VL Vision Transformer in pure FP32.
    /// Running the 27-layer ViT in FP32 (matching ComfyUI `self.visual(x.float(), grid)`) eliminates
    /// BF16 drift that Qwen3-VL LM layers otherwise amplify on attention-sink vision tokens.
    /// BF16 weights in `self.arena` are upcast on the fly into one reusable 90 MiB FP32 scratch buffer.
    fn encode_vision_block(&self, ctx: &GpuContext, vb: &VisionBlockInput) -> VisionEncoded {
        let stream = ctx.compute_stream();
        let (patches_f32, grid_h, grid_w) = preprocess_vision_block(vb);
        let seq = grid_h * grid_w;
        let dim = 1152usize;
        let heads = 16usize;
        let head_dim = 72usize;
        let inter = 4304usize;
        let n_merged = seq / 4;

        // Reusable FP32 cast scratch for BF16 ViT weights/biases (max weight: 5120 x 4608 = 90 MiB)
        let w_f32 = GpuBuf::alloc(5120 * 4608 * 4);
        let b_f32 = GpuBuf::alloc(5120 * 4);
        let ln_w_f32 = GpuBuf::alloc(4608 * 4);
        let ln_b_f32 = GpuBuf::alloc(4608 * 4);

        let linear_f32 = |x_ptr: *const std::ffi::c_void,
                          w_name: &str,
                          b_name: &str,
                          out_ptr: *mut std::ffi::c_void,
                          m: usize,
                          n: usize,
                          k: usize,
                          label: &str| {
            cuda_check(
                unsafe {
                    ffi::h3_cast_bf16_to_f32(
                        ctx.raw,
                        self.arena.ptr(w_name),
                        w_f32.ptr as *mut f32,
                        n * k,
                    )
                },
                label,
            );
            cuda_check(
                unsafe {
                    ffi::h3_cast_bf16_to_f32(
                        ctx.raw,
                        self.arena.ptr(b_name),
                        b_f32.ptr as *mut f32,
                        n,
                    )
                },
                label,
            );
            cuda_check(
                unsafe {
                    ffi::h3_linear_f32(
                        ctx.raw,
                        x_ptr,
                        w_f32.ptr,
                        b_f32.ptr,
                        out_ptr,
                        m as i32,
                        n as i32,
                        k as i32,
                    )
                },
                label,
            );
        };

        let layer_norm_f32 = |out_ptr: *mut std::ffi::c_void,
                              x_ptr: *const std::ffi::c_void,
                              w_name: &str,
                              b_name: &str,
                              rows: usize,
                              cols: usize,
                              label: &str| {
            cuda_check(
                unsafe {
                    ffi::h3_cast_bf16_to_f32(
                        ctx.raw,
                        self.arena.ptr(w_name),
                        ln_w_f32.ptr as *mut f32,
                        cols,
                    )
                },
                label,
            );
            cuda_check(
                unsafe {
                    ffi::h3_cast_bf16_to_f32(
                        ctx.raw,
                        self.arena.ptr(b_name),
                        ln_b_f32.ptr as *mut f32,
                        cols,
                    )
                },
                label,
            );
            cuda_check(
                unsafe {
                    ffi::h3_layer_norm_f32(
                        ctx.raw,
                        out_ptr,
                        x_ptr,
                        ln_w_f32.ptr,
                        ln_b_f32.ptr,
                        rows as i32,
                        cols as i32,
                        1e-6,
                    )
                },
                label,
            );
        };

        let patches_gpu = GpuBuf::alloc(patches_f32.len() * 4);
        let p_bytes = unsafe {
            std::slice::from_raw_parts(patches_f32.as_ptr() as *const u8, patches_f32.len() * 4)
        };
        patches_gpu.copy_from_host(p_bytes, stream);

        // 1. patch_embed (FP32): [seq, 1536] @ [1152, 1536]^T + bias -> [seq, 1152]
        let h_buf = GpuBuf::alloc(seq * dim * 4);
        linear_f32(
            patches_gpu.ptr,
            "visual.patch_embed.proj.weight",
            "visual.patch_embed.proj.bias",
            h_buf.ptr,
            seq,
            dim,
            1536,
            "vision patch_embed",
        );
        drop(patches_gpu);

        // 2. fast_pos_embed_interpolate on CPU (tiny: 2304 x 1152 = 5.3 MB) -> upload FP32 & add
        let pos_table_bytes = 2304 * dim * 2;
        let mut pos_table_u16 = vec![0u16; 2304 * dim];
        let pos_dst = unsafe {
            std::slice::from_raw_parts_mut(pos_table_u16.as_mut_ptr() as *mut u8, pos_table_bytes)
        };
        cuda_check(
            unsafe {
                ffi::h3_cuda_memcpy_d2h_async(
                    pos_dst.as_mut_ptr() as *mut _,
                    self.arena.ptr("visual.pos_embed.weight"),
                    pos_table_bytes,
                    stream,
                )
            },
            "download vision pos_embed",
        );
        ctx.sync();

        let num_grid = 48usize;
        let mut pos_interp = vec![0.0f32; seq * dim];
        let mh = grid_h / 2;
        let mw = grid_w / 2;
        let mut tok = 0usize;
        for bh in 0..mh {
            for bw in 0..mw {
                for mr in 0..2 {
                    for mc in 0..2 {
                        let r = bh * 2 + mr;
                        let c = bw * 2 + mc;
                        let hi = if grid_h > 1 {
                            (r as f32) * ((num_grid - 1) as f32) / ((grid_h - 1) as f32)
                        } else {
                            0.0
                        };
                        let wi = if grid_w > 1 {
                            (c as f32) * ((num_grid - 1) as f32) / ((grid_w - 1) as f32)
                        } else {
                            0.0
                        };
                        let hf = (hi.floor() as usize).min(num_grid - 1);
                        let wf = (wi.floor() as usize).min(num_grid - 1);
                        let hc = (hf + 1).min(num_grid - 1);
                        let wc = (wf + 1).min(num_grid - 1);
                        let dh = hi - hf as f32;
                        let dw = wi - wf as f32;

                        let i00 = (hf * num_grid + wf) * dim;
                        let i01 = (hf * num_grid + wc) * dim;
                        let i10 = (hc * num_grid + wf) * dim;
                        let i11 = (hc * num_grid + wc) * dim;
                        let w00 = (1.0 - dh) * (1.0 - dw);
                        let w01 = (1.0 - dh) * dw;
                        let w10 = dh * (1.0 - dw);
                        let w11 = dh * dw;

                        let dst = tok * dim;
                        for d in 0..dim {
                            pos_interp[dst + d] = bf16_bits_to_f32(pos_table_u16[i00 + d]) * w00
                                + bf16_bits_to_f32(pos_table_u16[i01 + d]) * w01
                                + bf16_bits_to_f32(pos_table_u16[i10 + d]) * w10
                                + bf16_bits_to_f32(pos_table_u16[i11 + d]) * w11;
                        }
                        tok += 1;
                    }
                }
            }
        }
        let pos_gpu = GpuBuf::alloc(seq * dim * 4);
        let pi_bytes = unsafe {
            std::slice::from_raw_parts(pos_interp.as_ptr() as *const u8, seq * dim * 4)
        };
        pos_gpu.copy_from_host(pi_bytes, stream);
        cuda_check(
            unsafe {
                ffi::h3_add_inplace_f32(
                    ctx.raw,
                    h_buf.ptr as *mut f32,
                    pos_gpu.ptr as *const f32,
                    seq * dim,
                )
            },
            "vision add pos_embed",
        );
        drop(pos_gpu);

        // 3. Build Vision 2D RoPE cos_sin [seq, 36, 2] f32
        let mut rope_cs_host = vec![0.0f32; seq * 36 * 2];
        let mut inv_freq = [0.0f32; 18];
        for k in 0..18 {
            inv_freq[k] = 1.0f32 / 10000.0f32.powf((2 * k) as f32 / 36.0);
        }
        tok = 0;
        for bh in 0..mh {
            for bw in 0..mw {
                for mr in 0..2 {
                    for mc in 0..2 {
                        let r = (bh * 2 + mr) as f32;
                        let c = (bw * 2 + mc) as f32;
                        let base = tok * 36 * 2;
                        for k in 0..18 {
                            let ah = r * inv_freq[k];
                            rope_cs_host[base + k * 2 + 0] = ah.cos();
                            rope_cs_host[base + k * 2 + 1] = ah.sin();
                            let aw = c * inv_freq[k];
                            rope_cs_host[base + (18 + k) * 2 + 0] = aw.cos();
                            rope_cs_host[base + (18 + k) * 2 + 1] = aw.sin();
                        }
                        tok += 1;
                    }
                }
            }
        }
        let rope_gpu = GpuBuf::alloc(rope_cs_host.len() * 4);
        let r_bytes = unsafe {
            std::slice::from_raw_parts(rope_cs_host.as_ptr() as *const u8, rope_cs_host.len() * 4)
        };
        rope_gpu.copy_from_host(r_bytes, stream);

        // 4. 27 Vision Transformer Blocks (FP32) + 3 DeepStack mergers at layers [8, 16, 24]
        let norm_buf = GpuBuf::alloc(seq * dim * 4);
        let qkv_buf = GpuBuf::alloc(seq * 3 * dim * 4);
        let attn_out = GpuBuf::alloc(seq * dim * 4);
        let proj_buf = GpuBuf::alloc(seq * dim * 4);
        let mlp_mid = GpuBuf::alloc(seq * inter * 4);
        let ds_norm = GpuBuf::alloc(n_merged * 4608 * 4);
        let ds_fc1 = GpuBuf::alloc(n_merged * 4608 * 4);

        let scale_attn = (head_dim as f32).powf(-0.5);
        let ds_layers = [8usize, 16, 24];
        let mut deepstack_outs: Vec<GpuBuf> = Vec::with_capacity(3);

        for l in 0..self.vision_depth {
            let pfx = format!("visual.blocks.{}", l);
            // norm1 (LayerNorm FP32)
            layer_norm_f32(
                norm_buf.ptr,
                h_buf.ptr,
                &format!("{}.norm1.weight", pfx),
                &format!("{}.norm1.bias", pfx),
                seq,
                dim,
                "vis norm1",
            );
            // qkv: [seq, 3*1152] = [seq, 3, 16, 72]
            linear_f32(
                norm_buf.ptr,
                &format!("{}.attn.qkv.weight", pfx),
                &format!("{}.attn.qkv.bias", pfx),
                qkv_buf.ptr,
                seq,
                3 * dim,
                dim,
                "vis qkv",
            );
            // RoPE on Q and K (layout [seq, 3, heads, head_dim], FP32)
            let q_ptr = qkv_buf.ptr;
            let k_ptr = qkv_buf.offset_ptr(dim * 4);
            let v_ptr = qkv_buf.offset_ptr(2 * dim * 4);
            let stride_s = (3 * dim) as i64;
            let stride_h = head_dim as i64;
            cuda_check(
                unsafe {
                    ffi::h3_head_norm_rope_split_half_f32(
                        ctx.raw,
                        q_ptr as *mut f32,
                        rope_gpu.ptr as *const f32,
                        std::ptr::null(),
                        seq as i32,
                        heads as i32,
                        head_dim as i32,
                        stride_s,
                        stride_h,
                        1e-6,
                        0,
                    )
                },
                "vis rope Q",
            );
            cuda_check(
                unsafe {
                    ffi::h3_head_norm_rope_split_half_f32(
                        ctx.raw,
                        k_ptr as *mut f32,
                        rope_gpu.ptr as *const f32,
                        std::ptr::null(),
                        seq as i32,
                        heads as i32,
                        head_dim as i32,
                        stride_s,
                        stride_h,
                        1e-6,
                        0,
                    )
                },
                "vis rope K",
            );
            // FlashAttention D=72 (FP32)
            cuda_check(
                unsafe {
                    ffi::h3_flash_attn_f32(
                        ctx.raw,
                        q_ptr,
                        k_ptr,
                        v_ptr,
                        attn_out.ptr,
                        1,
                        seq as i32,
                        seq as i32,
                        heads as i32,
                        heads as i32,
                        head_dim as i32,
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
                        dim as i64,
                        head_dim as i64,
                        scale_attn,
                        0,
                    )
                },
                "vis flash_attn",
            );
            // proj + residual
            linear_f32(
                attn_out.ptr,
                &format!("{}.attn.proj.weight", pfx),
                &format!("{}.attn.proj.bias", pfx),
                proj_buf.ptr,
                seq,
                dim,
                dim,
                "vis proj",
            );
            cuda_check(
                unsafe {
                    ffi::h3_add_inplace_f32(
                        ctx.raw,
                        h_buf.ptr as *mut f32,
                        proj_buf.ptr as *const f32,
                        seq * dim,
                    )
                },
                "vis res1",
            );

            // norm2 -> mlp (gelu tanh) -> residual
            layer_norm_f32(
                norm_buf.ptr,
                h_buf.ptr,
                &format!("{}.norm2.weight", pfx),
                &format!("{}.norm2.bias", pfx),
                seq,
                dim,
                "vis norm2",
            );
            linear_f32(
                norm_buf.ptr,
                &format!("{}.mlp.linear_fc1.weight", pfx),
                &format!("{}.mlp.linear_fc1.bias", pfx),
                mlp_mid.ptr,
                seq,
                inter,
                dim,
                "vis mlp fc1",
            );
            cuda_check(
                unsafe { ffi::h3_gelu_f32(ctx.raw, mlp_mid.ptr as *mut f32, seq * inter, 1) },
                "vis gelu tanh",
            );
            linear_f32(
                mlp_mid.ptr,
                &format!("{}.mlp.linear_fc2.weight", pfx),
                &format!("{}.mlp.linear_fc2.bias", pfx),
                proj_buf.ptr,
                seq,
                dim,
                inter,
                "vis mlp fc2",
            );
            cuda_check(
                unsafe {
                    ffi::h3_add_inplace_f32(
                        ctx.raw,
                        h_buf.ptr as *mut f32,
                        proj_buf.ptr as *const f32,
                        seq * dim,
                    )
                },
                "vis res2",
            );

            // DeepStack merger at layers 8, 16, 24 (postshuffle LayerNorm on 4608, pure FP32)
            if let Some(ds_idx) = ds_layers.iter().position(|&x| x == l) {
                let ds_pfx = format!("visual.deepstack_merger_list.{}", ds_idx);
                let ds_out = GpuBuf::alloc(n_merged * 5120 * 4);
                layer_norm_f32(
                    ds_norm.ptr,
                    h_buf.ptr,
                    &format!("{}.norm.weight", ds_pfx),
                    &format!("{}.norm.bias", ds_pfx),
                    n_merged,
                    4608,
                    "ds norm",
                );
                linear_f32(
                    ds_norm.ptr,
                    &format!("{}.linear_fc1.weight", ds_pfx),
                    &format!("{}.linear_fc1.bias", ds_pfx),
                    ds_fc1.ptr,
                    n_merged,
                    4608,
                    4608,
                    "ds fc1",
                );
                cuda_check(
                    unsafe { ffi::h3_gelu_f32(ctx.raw, ds_fc1.ptr as *mut f32, n_merged * 4608, 0) },
                    "ds gelu",
                );
                linear_f32(
                    ds_fc1.ptr,
                    &format!("{}.linear_fc2.weight", ds_pfx),
                    &format!("{}.linear_fc2.bias", ds_pfx),
                    ds_out.ptr,
                    n_merged,
                    5120,
                    4608,
                    "ds fc2",
                );
                deepstack_outs.push(ds_out);
            }
        }

        // 5. Final visual.merger (preshuffle LayerNorm on 1152 -> view [n_merged, 4608] -> fc1 -> exact GELU -> fc2, pure FP32)
        layer_norm_f32(
            norm_buf.ptr,
            h_buf.ptr,
            "visual.merger.norm.weight",
            "visual.merger.norm.bias",
            seq,
            dim,
            "vis merger norm",
        );
        let merged_out = GpuBuf::alloc(n_merged * 5120 * 4);
        linear_f32(
            norm_buf.ptr,
            "visual.merger.linear_fc1.weight",
            "visual.merger.linear_fc1.bias",
            ds_fc1.ptr,
            n_merged,
            4608,
            4608,
            "vis merger fc1",
        );
        cuda_check(
            unsafe { ffi::h3_gelu_f32(ctx.raw, ds_fc1.ptr as *mut f32, n_merged * 4608, 0) },
            "vis merger gelu",
        );
        linear_f32(
            ds_fc1.ptr,
            "visual.merger.linear_fc2.weight",
            "visual.merger.linear_fc2.bias",
            merged_out.ptr,
            n_merged,
            5120,
            4608,
            "vis merger fc2",
        );

        let [ds0, ds1, ds2]: [GpuBuf; 3] = deepstack_outs
            .try_into()
            .unwrap_or_else(|_| panic!("expected 3 deepstack outputs"));
        VisionEncoded {
            merged_f32: merged_out,
            deepstack_f32: [ds0, ds1, ds2],
            grid_h,
            grid_w,
            n_merged,
        }
    }

    fn nvfp4_linear_ptrs(
        ctx: &GpuContext,
        x: &GpuBuf,
        w_ptr: *const c_void,
        ws_ptr: *const c_void,
        ws2_ptr: *const f32,
        pqs_ptr: Option<*const c_void>,
        label: &str,
        out: &GpuBuf,
        w_scratch: &GpuBuf,
        x_scaled_scratch: &GpuBuf,
        m: usize,
        n: usize,
        k: usize,
    ) {
        // Optional AWQ pre_quant_scale: x_in = x * pre_quant_scale
        let x_ptr = if let Some(pqs) = pqs_ptr {
            cuda_check(
                unsafe {
                    ffi::h3_mul_row_vec_bf16(
                        ctx.raw,
                        x.ptr,
                        pqs,
                        x_scaled_scratch.ptr,
                        m as i32,
                        k as i32,
                    )
                },
                "awq pre_quant_scale",
            );
            x_scaled_scratch.ptr
        } else {
            x.ptr
        };

        // Dequantize NVFP4 weight -> BF16 scratch
        cuda_check(
            unsafe {
                ffi::h3_dequant_nvfp4_to_bf16(
                    ctx.raw,
                    w_ptr,
                    ws_ptr,
                    ws2_ptr,
                    w_scratch.ptr,
                    n as i32,
                    k as i32,
                )
            },
            "dequant_nvfp4",
        );

        // BF16 cuBLAS TensorCore GEMM
        cuda_check(
            unsafe {
                ffi::h3_linear_bf16(
                    ctx.raw,
                    x_ptr,
                    w_scratch.ptr,
                    std::ptr::null(),
                    out.ptr,
                    m as i32,
                    n as i32,
                    k as i32,
                )
            },
            label,
        );
    }

    /// Encode MiniMax H3 prompt segments (text + optional vision blocks) into layer-50 hidden states.
    pub fn encode(
        &self,
        ctx: &GpuContext,
        tokenizer: &QwenTokenizer,
        segments: &[PromptSegment],
    ) -> H3TextConditioning {
        let stream = ctx.compute_stream();
        let hidden = 5120usize;
        let heads = 64usize;
        let kv_heads = 8usize;
        let head_dim = 128usize;
        let inter = 25600usize;

        // 1. Tokenize text segments & encode vision blocks
        struct VisSpan {
            start: usize,
            size: usize,
            vis: VisionEncoded,
        }
        let mut token_ids: Vec<i32> = Vec::new();
        let mut token_tags: Vec<i32> = Vec::new();
        let mut vis_spans: Vec<VisSpan> = Vec::new();

        for seg in segments {
            match seg {
                PromptSegment::Text(s) => {
                    if !s.is_empty() {
                        let ids = tokenizer.encode(s);
                        for id in ids {
                            token_ids.push(id);
                            token_tags.push(1);
                        }
                    }
                }
                PromptSegment::Vision(vb) => {
                    let vis = self.encode_vision_block(ctx, vb);
                    let n = vis.n_merged;
                    // <|vision_start|> (tag 0)
                    token_ids.push(TOKEN_VISION_START);
                    token_tags.push(0);
                    let start = token_ids.len();
                    for _ in 0..n {
                        token_ids.push(TOKEN_ENDOFTEXT); // placeholder, overwritten by vis.merged_bf16
                        token_tags.push(0);
                    }
                    // <|vision_end|> (tag 0)
                    token_ids.push(TOKEN_VISION_END);
                    token_tags.push(0);
                    vis_spans.push(VisSpan {
                        start,
                        size: n,
                        vis,
                    });
                }
            }
        }
        if token_ids.is_empty() {
            token_ids.push(TOKEN_ENDOFTEXT);
            token_tags.push(1);
        }

        let seq_len = token_ids.len();

        // 2. Gather token embeddings via INT8 embed_tokens into FP32 residual stream + splice FP32 vision embeddings
        let ids_gpu = GpuBuf::alloc(seq_len * 4);
        let id_bytes = unsafe {
            std::slice::from_raw_parts(token_ids.as_ptr() as *const u8, seq_len * 4)
        };
        ids_gpu.copy_from_host(id_bytes, stream);

        let embed_scales_ptr = self
            .embed_scales_expanded
            .as_ref()
            .map(|b| b.ptr as *const f32)
            .unwrap_or_else(|| self.arena.ptr("model.embed_tokens.weight_scale") as *const f32);
        let h_buf = GpuBuf::alloc(seq_len * hidden * 4);
        cuda_check(
            unsafe {
                ffi::h3_int8_embed_gather_f32(
                    ctx.raw,
                    self.arena.ptr("model.embed_tokens.weight"),
                    embed_scales_ptr,
                    ids_gpu.ptr as *const i32,
                    h_buf.ptr as *mut f32,
                    seq_len as i32,
                    hidden as i32,
                )
            },
            "embed_tokens gather f32",
        );
        for span in &vis_spans {
            cuda_check(
                unsafe {
                    ffi::h3_cuda_memcpy_d2d_async(
                        h_buf.offset_ptr(span.start * hidden * 4),
                        span.vis.merged_f32.ptr,
                        span.size * hidden * 4,
                        stream,
                    )
                },
                "splice vision embeds f32",
            );
        }

        // 3. Build 3D MRoPE position_ids (3, seq_len) & interleaved MRoPE cos_sin [seq_len, 64, 2]
        let mut pos_ids = vec![vec![0.0f32; seq_len]; 3];
        if vis_spans.is_empty() {
            for s in 0..seq_len {
                pos_ids[0][s] = s as f32;
                pos_ids[1][s] = s as f32;
                pos_ids[2][s] = s as f32;
            }
        } else {
            let mut offset: isize = 0;
            let mut initialized = false;
            for span in &vis_spans {
                let start = span.start;
                if !initialized {
                    for s in 0..start {
                        pos_ids[0][s] = s as f32;
                        pos_ids[1][s] = s as f32;
                        pos_ids[2][s] = s as f32;
                    }
                    initialized = true;
                }
                let end = start + span.size;
                let max_grid = span.vis.grid_h.max(span.vis.grid_w).max(1);
                let len_max = (max_grid / 2) as isize;
                let start_next = start as isize + len_max;
                for s in end..seq_len {
                    let v = (start_next + (s - end) as isize + offset) as f32;
                    pos_ids[0][s] = v;
                    pos_ids[1][s] = v;
                    pos_ids[2][s] = v;
                }
                let base_p = (start as isize + offset) as f32;
                let mh = span.vis.grid_h / 2;
                let mw = span.vis.grid_w / 2;
                for idx in 0..span.size {
                    let r = idx / mw;
                    let c = idx % mw;
                    pos_ids[0][start + idx] = base_p;
                    pos_ids[1][start + idx] = base_p + (r % mh) as f32;
                    pos_ids[2][start + idx] = base_p + c as f32;
                }
                offset += len_max - span.size as isize;
            }
        }

        // Interleaved MRoPE: rope_theta = 5_000_000.0, rope_dims = [24, 20, 20], half = 64
        let mut rope_cs_host = vec![0.0f32; seq_len * 64 * 2];
        let mut inv_freq = [0.0f64; 64];
        for k in 0..64 {
            inv_freq[k] = 1.0 / 5_000_000.0f64.powf((2 * k) as f64 / 128.0);
        }
        for s in 0..seq_len {
            let base = s * 64 * 2;
            for k in 0..64 {
                let axis = if k < 60 && k % 3 == 1 {
                    1
                } else if k < 60 && k % 3 == 2 {
                    2
                } else {
                    0
                };
                let ang = (pos_ids[axis][s] as f64 * inv_freq[k]) as f32;
                rope_cs_host[base + k * 2 + 0] = ang.cos();
                rope_cs_host[base + k * 2 + 1] = ang.sin();
            }
        }
        let rope_gpu = GpuBuf::alloc(rope_cs_host.len() * 4);
        let r_bytes = unsafe {
            std::slice::from_raw_parts(rope_cs_host.as_ptr() as *const u8, rope_cs_host.len() * 4)
        };
        rope_gpu.copy_from_host(r_bytes, stream);

        // 4. Allocate reusable layer scratch buffers
        let w_scratch = GpuBuf::alloc(inter * hidden * 2); // 25600 x 5120 bf16 = 250 MiB
        let x_scaled = GpuBuf::alloc(seq_len * inter * 2);
        let norm_buf = GpuBuf::alloc(seq_len * hidden * 2);
        let q_buf = GpuBuf::alloc(seq_len * heads * head_dim * 2);
        let k_buf = GpuBuf::alloc(seq_len * kv_heads * head_dim * 2);
        let v_buf = GpuBuf::alloc(seq_len * kv_heads * head_dim * 2);
        let attn_out = GpuBuf::alloc(seq_len * heads * head_dim * 2);
        let proj_out = GpuBuf::alloc(seq_len * hidden * 2);
        let gate_buf = GpuBuf::alloc(seq_len * inter * 2);
        let up_buf = GpuBuf::alloc(seq_len * inter * 2);

        let attn_scale = (head_dim as f32).powf(-0.5);

        // Optional 2-slot double-buffered GPU staging for offloaded tail LM layers (16 GiB GPUs)
        let has_offload = !self.offloaded_layers.is_empty();
        let max_off_bytes = self
            .offloaded_layers
            .iter()
            .map(|o| o.bytes)
            .max()
            .unwrap_or(0);
        let stage_bufs = if has_offload {
            [GpuBuf::alloc(max_off_bytes), GpuBuf::alloc(max_off_bytes)]
        } else {
            [GpuBuf::alloc(0), GpuBuf::alloc(0)]
        };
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
                "qwen offload prefetch h2d",
            );
            h2d_done[slot].record(xfer_stream);
        };

        if has_offload && self.resident_layers == 0 {
            queue_prefetch(0, 0, &slot_busy);
        }

        // 5. Run 50 Qwen3-VL-32B Transformer Layers
        for l in 0..self.num_layers {
            let pfx = format!("model.layers.{}", l);

            if has_offload && self.resident_layers > 0 && l == self.resident_layers - 1 {
                queue_prefetch(0, 0, &slot_busy);
            }

            let off_state = if l >= self.resident_layers {
                let off_idx = l - self.resident_layers;
                let slot = off_idx & 1;
                h2d_done[slot].stream_wait(stream);
                if off_idx + 1 < self.offloaded_layers.len() {
                    queue_prefetch(off_idx + 1, slot ^ 1, &slot_busy);
                }
                Some((off_idx, slot))
            } else {
                None
            };

            let layer_ptr = |rel: &str| -> *const c_void {
                if let Some((off_idx, slot)) = off_state {
                    let off = self.offloaded_layers[off_idx].offsets[rel];
                    stage_bufs[slot].offset_ptr(off) as *const c_void
                } else {
                    self.arena.ptr(&format!("{}.{}", pfx, rel))
                }
            };
            let try_layer_ptr = |rel: &str| -> Option<*const c_void> {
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

            let run_nvfp4 = |x: &GpuBuf,
                             sub: &str,
                             out: &GpuBuf,
                             m: usize,
                             n: usize,
                             k: usize| {
                let w_p = layer_ptr(&format!("{}.weight", sub));
                let ws_p = layer_ptr(&format!("{}.weight_scale", sub));
                let ws2_p = layer_ptr(&format!("{}.weight_scale_2", sub)) as *const f32;
                let pqs_p = try_layer_ptr(&format!("{}.pre_quant_scale", sub));
                Self::nvfp4_linear_ptrs(
                    ctx,
                    x,
                    w_p,
                    ws_p,
                    ws2_p,
                    pqs_p,
                    sub,
                    out,
                    &w_scratch,
                    &x_scaled,
                    m,
                    n,
                    k,
                );
            };

            // input_layernorm (FP32 residual stream -> BF16 activations)
            cuda_check(
                unsafe {
                    ffi::h3_rms_norm_f32_to_bf16(
                        ctx.raw,
                        norm_buf.ptr,
                        h_buf.ptr as *const f32,
                        layer_ptr("input_layernorm.weight"),
                        seq_len as i32,
                        hidden as i32,
                        1e-6,
                    )
                },
                "qwen input_ln",
            );

            // Q, K, V projections (NVFP4 AWQ)
            run_nvfp4(&norm_buf, "self_attn.q_proj", &q_buf, seq_len, heads * head_dim, hidden);
            run_nvfp4(&norm_buf, "self_attn.k_proj", &k_buf, seq_len, kv_heads * head_dim, hidden);
            run_nvfp4(&norm_buf, "self_attn.v_proj", &v_buf, seq_len, kv_heads * head_dim, hidden);

            // Q/K per-head RMSNorm + Interleaved MRoPE
            cuda_check(
                unsafe {
                    ffi::h3_head_norm_rope_split_half_bf16(
                        ctx.raw,
                        q_buf.ptr,
                        rope_gpu.ptr as *const f32,
                        layer_ptr("self_attn.q_norm.weight"),
                        seq_len as i32,
                        heads as i32,
                        head_dim as i32,
                        (heads * head_dim) as i64,
                        head_dim as i64,
                        1e-6,
                        1,
                    )
                },
                "qwen q_norm_rope",
            );
            cuda_check(
                unsafe {
                    ffi::h3_head_norm_rope_split_half_bf16(
                        ctx.raw,
                        k_buf.ptr,
                        rope_gpu.ptr as *const f32,
                        layer_ptr("self_attn.k_norm.weight"),
                        seq_len as i32,
                        kv_heads as i32,
                        head_dim as i32,
                        (kv_heads * head_dim) as i64,
                        head_dim as i64,
                        1e-6,
                        1,
                    )
                },
                "qwen k_norm_rope",
            );

            // Causal GQA FlashAttention (64 Q heads, 8 KV heads, D=128)
            cuda_check(
                unsafe {
                    ffi::h3_flash_attn_bf16(
                        ctx.raw,
                        q_buf.ptr,
                        k_buf.ptr,
                        v_buf.ptr,
                        attn_out.ptr,
                        1,
                        seq_len as i32,
                        seq_len as i32,
                        heads as i32,
                        kv_heads as i32,
                        head_dim as i32,
                        0,
                        (heads * head_dim) as i64,
                        head_dim as i64,
                        0,
                        (kv_heads * head_dim) as i64,
                        head_dim as i64,
                        0,
                        (kv_heads * head_dim) as i64,
                        head_dim as i64,
                        0,
                        (heads * head_dim) as i64,
                        head_dim as i64,
                        attn_scale,
                        1,
                    )
                },
                "qwen flash_attn",
            );

            // o_proj + residual
            run_nvfp4(&attn_out, "self_attn.o_proj", &proj_out, seq_len, hidden, heads * head_dim);
            cuda_check(
                unsafe {
                    ffi::h3_add_bf16_into_f32(
                        ctx.raw,
                        h_buf.ptr as *mut f32,
                        proj_out.ptr,
                        seq_len * hidden,
                    )
                },
                "qwen res1",
            );

            // post_attention_layernorm -> MLP (gate_proj, up_proj, silu*up, down_proj) -> residual
            cuda_check(
                unsafe {
                    ffi::h3_rms_norm_f32_to_bf16(
                        ctx.raw,
                        norm_buf.ptr,
                        h_buf.ptr as *const f32,
                        layer_ptr("post_attention_layernorm.weight"),
                        seq_len as i32,
                        hidden as i32,
                        1e-6,
                    )
                },
                "qwen post_ln",
            );
            run_nvfp4(&norm_buf, "mlp.gate_proj", &gate_buf, seq_len, inter, hidden);
            run_nvfp4(&norm_buf, "mlp.up_proj", &up_buf, seq_len, inter, hidden);
            cuda_check(
                unsafe {
                    ffi::h3_silu_mul_bf16(
                        ctx.raw,
                        gate_buf.ptr,
                        up_buf.ptr,
                        gate_buf.ptr,
                        seq_len * inter,
                    )
                },
                "qwen silu_mul",
            );
            run_nvfp4(&gate_buf, "mlp.down_proj", &proj_out, seq_len, hidden, inter);
            cuda_check(
                unsafe {
                    ffi::h3_add_bf16_into_f32(
                        ctx.raw,
                        h_buf.ptr as *mut f32,
                        proj_out.ptr,
                        seq_len * hidden,
                    )
                },
                "qwen res2",
            );

            if let Some((_, slot)) = off_state {
                compute_done[slot].record(stream);
                slot_busy[slot] = true;
            }

            // DeepStack injection after layers 0, 1, 2 (pure FP32 into FP32 residual stream)
            if l < 3 {
                for span in &vis_spans {
                    cuda_check(
                        unsafe {
                            ffi::h3_add_inplace_f32(
                                ctx.raw,
                                h_buf.offset_ptr(span.start * hidden * 4) as *mut f32,
                                span.vis.deepstack_f32[l].ptr as *const f32,
                                span.size * hidden,
                            )
                        },
                        "qwen deepstack add",
                    );
                }
            }
        }

        // Convert final FP32 layer-50 hidden state -> BF16 for DiT conditioning
        let out_bf16 = GpuBuf::alloc(seq_len * hidden * 2);
        cuda_check(
            unsafe {
                ffi::h3_cast_f32_to_bf16(
                    ctx.raw,
                    h_buf.ptr as *const f32,
                    out_bf16.ptr,
                    seq_len * hidden,
                )
            },
            "qwen final cast bf16",
        );
        ctx.sync();
        if has_offload {
            ctx.sync_transfer();
        }
        H3TextConditioning {
            hidden_bf16: out_bf16,
            seq_len,
            token_tags,
        }
    }
}
