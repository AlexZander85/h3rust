//! Clean-room sliding-window (MultiDiffusion / sequential carry-anchor) temporal context windowing
//! for MiniMax H3 (`17k + 5` pixel frame / `5k + 2` video latent grid).
//!
//! Apache License 2.0 — original Rust implementation written from mathematical first principles.

use crate::dit::{KeyframeCond, RefBlock};
use crate::pipeline::{align_frame_count, align_frame_count_down, temporal_shape, video_latent_t};

pub const DEFAULT_CW_LENGTH: usize = 209; // 17 * 12 + 5 (~8.71s at 24fps, 62 video latents)
pub const DEFAULT_CW_OVERLAP: usize = 39; // 17 * 2 + 5  (~1.63s at 24fps, 12 video latents)
pub const DEFAULT_CW_CARRY: usize = 22;   // 17 * 1 + 5  (~0.92s at 24fps, 7 video latents)

/// Planned temporal slice for a single context window.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct WindowSpec {
    pub index: usize,
    pub f_start: usize,
    pub f_end: usize,
    pub v_start: usize,
    pub v_len: usize,
    pub a_start: usize,
    pub a_len: usize,
    pub ov_v_from_prev: usize,
    pub carry_v_from_prev: usize,
    pub ov_a_from_prev: usize,
}

/// Align `n` to the nearest `17k + 5` (rounding up, min 5), and compute an evenly spaced
/// sliding-window schedule covering `[0, total_frames)`.
///
/// Key mathematical property of H3's `17k + 5` grid:
/// Because both `cw_length` and `cw_overlap` satisfy `f % 17 == 5`,
/// `stride = cw_length - cw_overlap` is an EXACT multiple of 17 pixel frames (and an exact
/// multiple of 5 video latent frames), so every window starts at latent phase `0 mod 5`.
/// Likewise, clamping the final window to `total_frames - cw_length` also yields `0 mod 17`.
pub fn plan_context_windows(
    total_frames_raw: usize,
    fps: usize,
    cw_length_raw: usize,
    cw_overlap_raw: usize,
    cw_carry_raw: usize,
) -> Result<Vec<WindowSpec>, String> {
    let fps = fps.max(1);
    let (total_frames, total_v, total_a) = temporal_shape(total_frames_raw, fps);
    let cw_len = align_frame_count(cw_length_raw.max(22));
    if cw_len < 22 {
        return Err("cw_length must be >= 22".to_string());
    }
    let cw_ov = align_frame_count_down(cw_overlap_raw.min(cw_len.saturating_sub(17)));
    if cw_ov < 5 || cw_ov >= cw_len {
        return Err(format!(
            "cw_overlap ({}) must satisfy 5 <= cw_overlap < cw_length ({})",
            cw_ov, cw_len
        ));
    }
    let cw_carry = align_frame_count_down(cw_carry_raw.min(cw_ov));
    let carry_v_target = video_latent_t(cw_carry);

    let frame_to_aud = |f: usize| -> usize {
        if f >= total_frames {
            total_a
        } else {
            ((f as f64 / fps as f64) * 40.0).round() as usize
        }
    };

    if total_frames <= cw_len {
        return Ok(vec![WindowSpec {
            index: 0,
            f_start: 0,
            f_end: total_frames,
            v_start: 0,
            v_len: total_v,
            a_start: 0,
            a_len: total_a,
            ov_v_from_prev: 0,
            carry_v_from_prev: 0,
            ov_a_from_prev: 0,
        }]);
    }

    let stride = cw_len - cw_ov; // exact multiple of 17
    debug_assert_eq!(stride % 17, 0);

    let mut starts: Vec<usize> = Vec::new();
    let mut s = 0usize;
    while s + cw_len < total_frames {
        starts.push(s);
        s += stride;
    }
    let last_start = total_frames - cw_len; // exact multiple of 17
    debug_assert_eq!(last_start % 17, 0);
    if starts.last().copied() != Some(last_start) {
        starts.push(last_start);
    }

    let v_len = video_latent_t(cw_len);
    let mut out = Vec::with_capacity(starts.len());
    for (idx, &f_start) in starts.iter().enumerate() {
        let f_end = f_start + cw_len;
        let v_start = (f_start / 17) * 5;
        debug_assert!(v_start + v_len <= total_v);
        let a_start = frame_to_aud(f_start).min(total_a);
        let a_end = frame_to_aud(f_end).min(total_a).max(a_start);
        let a_len = a_end - a_start;

        let (ov_v_from_prev, carry_v_from_prev, ov_a_from_prev) = if idx == 0 {
            (0, 0, 0)
        } else {
            let prev: &WindowSpec = &out[idx - 1];
            let prev_v_end = prev.v_start + prev.v_len;
            let ov_v = prev_v_end.saturating_sub(v_start);
            let carry_v = carry_v_target.min(ov_v);
            let prev_a_end = prev.a_start + prev.a_len;
            let ov_a = prev_a_end.saturating_sub(a_start);
            (ov_v, carry_v, ov_a)
        };

        out.push(WindowSpec {
            index: idx,
            f_start,
            f_end,
            v_start,
            v_len,
            a_start,
            a_len,
            ov_v_from_prev,
            carry_v_from_prev,
            ov_a_from_prev,
        });
    }
    Ok(out)
}

/// Suggest default sequential steps for 2-phase hybrid sampling (sequential carry + joint pyramid tail).
/// - `total_steps <= 1` -> 0 (joint only)
/// - `total_steps <= 4` -> `total_steps / 2` (e.g. 4 -> 2 seq + 2 joint)
/// - `total_steps == 8` -> 5 seq + 3 joint (Turbo8 sweet spot)
/// - `total_steps >= 12` -> `total_steps - 4` (e.g. 16 -> 12 seq + 4 joint)
pub fn default_seq_steps(total_steps: usize) -> usize {
    if total_steps <= 1 {
        0
    } else if total_steps <= 4 {
        total_steps / 2
    } else if total_steps < 12 {
        (total_steps * 5) / 8
    } else {
        total_steps - 4
    }
}

/// Symmetric triangular (pyramid) blending weights over a window of `len` latent frames.
/// Every entry is strictly positive (`>= 1.0`), peaking smoothly at the center of the window.
pub fn pyramid_weights(len: usize) -> Vec<f32> {
    (0..len).map(|i| (i + 1).min(len - i) as f32).collect()
}

// ---------------------------------------------------------------------------
// Video latent [24, T, H, W] slice / copy / blend / weighted accumulation
// ---------------------------------------------------------------------------

pub fn slice_video_latent(
    full: &[f32],
    total_t: usize,
    hw: usize,
    v_start: usize,
    v_len: usize,
) -> Vec<f32> {
    let mut out = vec![0.0f32; 24 * v_len * hw];
    for c in 0..24 {
        let src_off = (c * total_t + v_start) * hw;
        let dst_off = c * v_len * hw;
        out[dst_off..dst_off + v_len * hw].copy_from_slice(&full[src_off..src_off + v_len * hw]);
    }
    out
}

pub fn copy_video_latent_range(
    dst: &mut [f32],
    dst_t: usize,
    dst_offset: usize,
    src: &[f32],
    src_t: usize,
    src_offset: usize,
    copy_t: usize,
    hw: usize,
) {
    if copy_t == 0 {
        return;
    }
    let n = copy_t * hw;
    for c in 0..24 {
        let s = (c * src_t + src_offset) * hw;
        let d = (c * dst_t + dst_offset) * hw;
        dst[d..d + n].copy_from_slice(&src[s..s + n]);
    }
}

/// Linearly cross-fade `blend_t` frames from `dst` into `src` (`alpha = (i+1)/(blend_t+1)`).
pub fn blend_video_latent_ramp(
    dst: &mut [f32],
    dst_t: usize,
    dst_offset: usize,
    src: &[f32],
    src_t: usize,
    src_offset: usize,
    blend_t: usize,
    hw: usize,
) {
    if blend_t == 0 {
        return;
    }
    let denom = (blend_t + 1) as f32;
    for t in 0..blend_t {
        let alpha = (t + 1) as f32 / denom;
        let beta = 1.0 - alpha;
        for c in 0..24 {
            let s = (c * src_t + src_offset + t) * hw;
            let d = (c * dst_t + dst_offset + t) * hw;
            for p in 0..hw {
                dst[d + p] = dst[d + p] * beta + src[s + p] * alpha;
            }
        }
    }
}

pub fn accumulate_video_weighted(
    acc: &mut [f32],
    w_acc: &mut [f32],
    total_t: usize,
    hw: usize,
    v_start: usize,
    win_buf: &[f32],
    win_t: usize,
    weights: &[f32],
) {
    for t in 0..win_t {
        let wt = weights[t];
        let gt = v_start + t;
        w_acc[gt] += wt;
        for c in 0..24 {
            let s = (c * win_t + t) * hw;
            let d = (c * total_t + gt) * hw;
            for p in 0..hw {
                acc[d + p] += win_buf[s + p] * wt;
            }
        }
    }
}

pub fn normalize_video_accum(acc: &mut [f32], w_acc: &[f32], total_t: usize, hw: usize) {
    for t in 0..total_t {
        let w = w_acc[t];
        if w > 0.0 {
            let inv = 1.0 / w;
            for c in 0..24 {
                let d = (c * total_t + t) * hw;
                for p in 0..hw {
                    acc[d + p] *= inv;
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Audio latent [32, 2, A] slice / copy / blend / weighted accumulation
// ---------------------------------------------------------------------------

pub fn slice_audio_latent(full: &[f32], total_a: usize, a_start: usize, a_len: usize) -> Vec<f32> {
    let mut out = vec![0.0f32; 32 * 2 * a_len];
    for c in 0..32 {
        for ch in 0..2 {
            let src_off = (c * 2 + ch) * total_a + a_start;
            let dst_off = (c * 2 + ch) * a_len;
            out[dst_off..dst_off + a_len].copy_from_slice(&full[src_off..src_off + a_len]);
        }
    }
    out
}

pub fn copy_audio_latent_range(
    dst: &mut [f32],
    dst_a: usize,
    dst_offset: usize,
    src: &[f32],
    src_a: usize,
    src_offset: usize,
    copy_a: usize,
) {
    if copy_a == 0 {
        return;
    }
    for c in 0..32 {
        for ch in 0..2 {
            let s = (c * 2 + ch) * src_a + src_offset;
            let d = (c * 2 + ch) * dst_a + dst_offset;
            dst[d..d + copy_a].copy_from_slice(&src[s..s + copy_a]);
        }
    }
}

#[allow(dead_code)]
pub fn blend_audio_latent_ramp(
    dst: &mut [f32],
    dst_a: usize,
    dst_offset: usize,
    src: &[f32],
    src_a: usize,
    src_offset: usize,
    blend_a: usize,
) {
    if blend_a == 0 {
        return;
    }
    let denom = (blend_a + 1) as f32;
    for t in 0..blend_a {
        let alpha = (t + 1) as f32 / denom;
        let beta = 1.0 - alpha;
        for c in 0..32 {
            for ch in 0..2 {
                let s = (c * 2 + ch) * src_a + src_offset + t;
                let d = (c * 2 + ch) * dst_a + dst_offset + t;
                dst[d] = dst[d] * beta + src[s] * alpha;
            }
        }
    }
}

pub fn accumulate_audio_weighted(
    acc: &mut [f32],
    w_acc: &mut [f32],
    total_a: usize,
    a_start: usize,
    win_buf: &[f32],
    win_a: usize,
    weights: &[f32],
) {
    for t in 0..win_a {
        let wt = weights[t];
        let gt = a_start + t;
        w_acc[gt] += wt;
        for c in 0..32 {
            for ch in 0..2 {
                let s = (c * 2 + ch) * win_a + t;
                let d = (c * 2 + ch) * total_a + gt;
                acc[d] += win_buf[s] * wt;
            }
        }
    }
}

pub fn normalize_audio_accum(acc: &mut [f32], w_acc: &[f32], total_a: usize) {
    for t in 0..total_a {
        let w = w_acc[t];
        if w > 0.0 {
            let inv = 1.0 / w;
            for c in 0..32 {
                for ch in 0..2 {
                    let d = (c * 2 + ch) * total_a + t;
                    acc[d] *= inv;
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Per-window conditioning filtering & slicing
// ---------------------------------------------------------------------------

/// Filter keyframes into window `[f_start, f_end)`, translating `resolved_frame_index` to window-local frame index.
pub fn filter_keyframes_for_window(
    keyframes: &[KeyframeCond],
    f_start: usize,
    f_end: usize,
    win_v_len: usize,
    win_a_len: usize,
) -> Vec<KeyframeCond> {
    let mut out = Vec::new();
    for kf in keyframes {
        if kf.resolved_frame_index < f_start || kf.resolved_frame_index >= f_end {
            continue;
        }
        let local_f = kf.resolved_frame_index - f_start;
        let video_latent = kf.video_latent.as_ref().map(|(z, vt, lh, lw)| {
            let keep_vt = (*vt).min(win_v_len);
            if keep_vt == *vt {
                (z.clone(), *vt, *lh, *lw)
            } else {
                (slice_video_latent(z, *vt, lh * lw, 0, keep_vt), keep_vt, *lh, *lw)
            }
        });
        let audio_latent = kf.audio_latent.as_ref().map(|(az, rt)| {
            let keep_rt = (*rt).min(win_a_len);
            if keep_rt == *rt {
                (az.clone(), *rt)
            } else {
                (slice_audio_latent(az, *rt, 0, keep_rt), keep_rt)
            }
        });
        out.push(KeyframeCond {
            resolved_frame_index: local_f,
            video_latent,
            audio_latent,
        });
    }
    out
}

/// Clone global reference images/audios verbatim and proportionally slice any `RefBlock::VideoAudio`
/// (previz reference video) to match window `[f_start, f_end)` out of `total_frames`.
pub fn slice_refs_for_window(
    refs: &[RefBlock],
    f_start: usize,
    f_end: usize,
    total_frames: usize,
) -> Vec<RefBlock> {
    let mut out = Vec::with_capacity(refs.len());
    let denom = total_frames.max(1) as f64;
    let r0 = (f_start as f64 / denom).clamp(0.0, 1.0);
    let r1 = (f_end as f64 / denom).clamp(r0, 1.0);

    for blk in refs {
        match blk {
            RefBlock::Image { latent, lh, lw } => out.push(RefBlock::Image {
                latent: latent.clone(),
                lh: *lh,
                lw: *lw,
            }),
            RefBlock::Audio { audio_latent, rt } => out.push(RefBlock::Audio {
                audio_latent: audio_latent.clone(),
                rt: *rt,
            }),
            RefBlock::VideoAudio {
                latent,
                vt,
                lh,
                lw,
                audio_latent,
                rt,
            } => {
                // Align sliced ref video start to 5-latent-frame phase when vt >= 7
                let mut vs = ((*vt as f64 * r0).floor() as usize / 5) * 5;
                let mut ve = ((*vt as f64 * r1).ceil() as usize).clamp(vs + 1, *vt);
                if ve - vs > 2 {
                    // Align chunk length to 5k + 2 if possible without exceeding *vt
                    let k = (ve - vs).saturating_sub(2) / 5;
                    let aligned_len = (k * 5 + 2).max(2);
                    if vs + aligned_len <= *vt {
                        ve = vs + aligned_len;
                    } else if *vt >= aligned_len {
                        vs = ((*vt - aligned_len) / 5) * 5;
                        ve = (vs + aligned_len).min(*vt);
                    }
                }
                let sliced_vt = (ve - vs).max(1);
                let sliced_v = slice_video_latent(latent, *vt, lh * lw, vs, sliced_vt);
                let (sliced_a, sliced_rt) = if *rt > 0 {
                    if let Some(az) = audio_latent {
                        let a_s = ((*rt as f64 * r0).round() as usize).min(rt.saturating_sub(1));
                        let a_e = ((*rt as f64 * r1).round() as usize).clamp(a_s + 1, *rt);
                        let a_len = a_e - a_s;
                        (Some(slice_audio_latent(az, *rt, a_s, a_len)), a_len)
                    } else {
                        (None, 0)
                    }
                } else {
                    (None, 0)
                };
                out.push(RefBlock::VideoAudio {
                    latent: sliced_v,
                    vt: sliced_vt,
                    lh: *lh,
                    lw: *lw,
                    audio_latent: sliced_a,
                    rt: sliced_rt,
                });
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn even_grid_windows_align_exact_17k_plus_5() {
        // 4 windows = 170 * 3 + 209 = 719 frames (30.0s @ 24fps)
        let wins = plan_context_windows(719, 24, 209, 39, 22).unwrap();
        assert_eq!(wins.len(), 4);
        assert_eq!(wins[0].f_start, 0);
        assert_eq!(wins[0].f_end, 209);
        assert_eq!(wins[0].v_start, 0);
        assert_eq!(wins[0].v_len, 62);
        for (i, w) in wins.iter().enumerate() {
            assert_eq!(w.f_start % 17, 0);
            assert_eq!((w.f_end - w.f_start) % 17, 5);
            assert_eq!(w.v_start % 5, 0);
            assert_eq!(w.v_len, 62);
            if i > 0 {
                assert_eq!(w.ov_v_from_prev, 12);
                assert_eq!(w.carry_v_from_prev, 7);
                assert!(w.ov_a_from_prev > 0);
            }
        }
        assert_eq!(wins.last().unwrap().f_end, 719);
    }

    #[test]
    fn non_even_frame_count_clamps_last_window_cleanly() {
        // 447 = 17*26 + 5 (between 2 and 3 even windows)
        let wins = plan_context_windows(447, 24, 209, 39, 22).unwrap();
        assert_eq!(wins.len(), 3);
        assert_eq!(wins[2].f_end, 447);
        assert_eq!(wins[2].f_start % 17, 0);
        assert_eq!(wins[2].v_start % 5, 0);
        assert!(wins[2].ov_v_from_prev >= 12);
    }

    #[test]
    fn pyramid_fusion_reproduces_constant_signal_exactly() {
        let total_t = 112; // 2 windows of 62 with stride 50
        let hw = 4;
        let mut acc = vec![0.0f32; 24 * total_t * hw];
        let mut w_acc = vec![0.0f32; total_t];
        let wts = pyramid_weights(62);
        let win0 = vec![3.5f32; 24 * 62 * hw];
        let win1 = vec![3.5f32; 24 * 62 * hw];
        accumulate_video_weighted(&mut acc, &mut w_acc, total_t, hw, 0, &win0, 62, &wts);
        accumulate_video_weighted(&mut acc, &mut w_acc, total_t, hw, 50, &win1, 62, &wts);
        normalize_video_accum(&mut acc, &w_acc, total_t, hw);
        for v in acc {
            assert!((v - 3.5).abs() < 1e-5);
        }
    }

    #[test]
    fn video_and_audio_slice_copy_roundtrip() {
        let hw = 3;
        let total_t = 20;
        let src: Vec<f32> = (0..(24 * total_t * hw)).map(|i| i as f32 * 0.25).collect();
        let sub = slice_video_latent(&src, total_t, hw, 5, 10);
        let mut dst = vec![0.0f32; src.len()];
        copy_video_latent_range(&mut dst, total_t, 5, &sub, 10, 0, 10, hw);
        let sub2 = slice_video_latent(&dst, total_t, hw, 5, 10);
        assert_eq!(sub, sub2);

        let total_a = 40;
        let asrc: Vec<f32> = (0..(32 * 2 * total_a)).map(|i| i as f32 * 0.1).collect();
        let asub = slice_audio_latent(&asrc, total_a, 10, 15);
        let mut adst = vec![0.0f32; asrc.len()];
        copy_audio_latent_range(&mut adst, total_a, 10, &asub, 15, 0, 15);
        let asub2 = slice_audio_latent(&adst, total_a, 10, 15);
        assert_eq!(asub, asub2);
    }
}
