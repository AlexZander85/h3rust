//! Zero-dependency Phase 1 conditioning disk cache (`--cond-cache-dir` / `H3_COND_CACHE_DIR`).
//!
//! Two-level cache:
//! 1. Full `PreparedCut` cache (`cond_<sha256>.h3pc`):
//!    Keyed by prompt + all media file fingerprints + canvas/frames/fps + model fingerprints.
//!    Independent of seed / LoRA / steps / sigmas / attention flags -> retakes skip
//!    Video VAE Enc, Audio VAE Enc, AND Qwen3-VL-32B completely (Phase 1 < 0.2s)!
//! 2. Per-asset Video VAE latent cache (`media_<sha256>.h3ml`):
//!    Shared across cuts and prompt edits so character/room ref_images, keyframes, and
//!    long previz ref_videos are encoded by Video VAE only once!
//! 3. Deterministic silence Audio VAE latent cache (`silence_<sha256>.h3sa`):
//!    Shared across runs and prompts so `--silence` cuts skip Audio VAE encoder load on cache hit!

use crate::dit::{KeyframeCond, RefBlock};
use crate::pipeline::{CutRequest, ModelPaths};
use std::collections::HashMap;
use std::fs::{self, File};
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::time::UNIX_EPOCH;

const H3PC_MAGIC: &[u8; 8] = b"H3PC0001";
const H3ML_MAGIC: &[u8; 8] = b"H3ML0001";
const SILENCE_MAGIC: &[u8; 8] = b"H3SA_V1\0";

// ============================================================================
// Pure-Rust FIPS 180-4 SHA-256 (zero external crates)
// ============================================================================
pub struct Sha256 {
    state: [u32; 8],
    buf: [u8; 64],
    buf_len: usize,
    total_bits: u64,
}

const SHA256_K: [u32; 64] = [
    0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
    0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
    0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
    0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
    0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
    0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
    0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
    0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2,
];

impl Sha256 {
    pub fn new() -> Self {
        Self {
            state: [
                0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a,
                0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19,
            ],
            buf: [0u8; 64],
            buf_len: 0,
            total_bits: 0,
        }
    }

    fn compress(state: &mut [u32; 8], block: &[u8; 64]) {
        let mut w = [0u32; 64];
        for i in 0..16 {
            w[i] = u32::from_be_bytes([
                block[i * 4],
                block[i * 4 + 1],
                block[i * 4 + 2],
                block[i * 4 + 3],
            ]);
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16]
                .wrapping_add(s0)
                .wrapping_add(w[i - 7])
                .wrapping_add(s1);
        }
        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut h] = *state;
        for i in 0..64 {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ ((!e) & g);
            let t1 = h
                .wrapping_add(s1)
                .wrapping_add(ch)
                .wrapping_add(SHA256_K[i])
                .wrapping_add(w[i]);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let t2 = s0.wrapping_add(maj);

            h = g;
            g = f;
            f = e;
            e = d.wrapping_add(t1);
            d = c;
            c = b;
            b = a;
            a = t1.wrapping_add(t2);
        }
        state[0] = state[0].wrapping_add(a);
        state[1] = state[1].wrapping_add(b);
        state[2] = state[2].wrapping_add(c);
        state[3] = state[3].wrapping_add(d);
        state[4] = state[4].wrapping_add(e);
        state[5] = state[5].wrapping_add(f);
        state[6] = state[6].wrapping_add(g);
        state[7] = state[7].wrapping_add(h);
    }

    pub fn update(&mut self, mut data: &[u8]) {
        self.total_bits = self.total_bits.wrapping_add((data.len() as u64) * 8);
        if self.buf_len > 0 {
            let take = (64 - self.buf_len).min(data.len());
            self.buf[self.buf_len..self.buf_len + take].copy_from_slice(&data[..take]);
            self.buf_len += take;
            data = &data[take..];
            if self.buf_len == 64 {
                let blk = self.buf;
                Self::compress(&mut self.state, &blk);
                self.buf_len = 0;
            }
        }
        while data.len() >= 64 {
            let blk: [u8; 64] = data[..64].try_into().unwrap();
            Self::compress(&mut self.state, &blk);
            data = &data[64..];
        }
        if !data.is_empty() {
            self.buf[..data.len()].copy_from_slice(data);
            self.buf_len = data.len();
        }
    }

    pub fn update_u64(&mut self, v: u64) {
        self.update(&v.to_le_bytes());
    }

    pub fn update_str(&mut self, s: &str) {
        self.update_u64(s.len() as u64);
        self.update(s.as_bytes());
    }

    pub fn finalize_hex(mut self) -> String {
        let total_bits = self.total_bits;
        self.buf[self.buf_len] = 0x80;
        self.buf_len += 1;
        if self.buf_len > 56 {
            for b in &mut self.buf[self.buf_len..64] {
                *b = 0;
            }
            let blk = self.buf;
            Self::compress(&mut self.state, &blk);
            self.buf_len = 0;
        }
        for b in &mut self.buf[self.buf_len..56] {
            *b = 0;
        }
        self.buf[56..64].copy_from_slice(&total_bits.to_be_bytes());
        let blk = self.buf;
        Self::compress(&mut self.state, &blk);

        let mut hex = String::with_capacity(64);
        for word in self.state {
            hex.push_str(&format!("{:08x}", word));
        }
        hex
    }
}

/// Fast content + metadata fingerprint for an input media or model file:
/// hashes file size, mtime nanos, and first + last 64 KiB (or entire file if <= 128 KiB).
pub fn hash_file_fingerprint(h: &mut Sha256, path: &str) -> Result<(), String> {
    let meta = fs::metadata(path).map_err(|e| format!("stat '{}': {}", path, e))?;
    let len = meta.len();
    let mtime_ns = meta
        .modified()
        .ok()
        .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
        .map(|d| d.as_nanos() as u64)
        .unwrap_or(0);
    h.update_u64(len);
    h.update_u64(mtime_ns);

    let mut f = File::open(path).map_err(|e| format!("open '{}': {}", path, e))?;
    let mut buf = vec![0u8; 65536];
    if len <= 131072 {
        let mut all = Vec::with_capacity(len as usize);
        f.read_to_end(&mut all)
            .map_err(|e| format!("read '{}': {}", path, e))?;
        h.update(&all);
    } else {
        f.read_exact(&mut buf)
            .map_err(|e| format!("read head '{}': {}", path, e))?;
        h.update(&buf);
        f.seek(SeekFrom::End(-65536))
            .map_err(|e| format!("seek tail '{}': {}", path, e))?;
        f.read_exact(&mut buf)
            .map_err(|e| format!("read tail '{}': {}", path, e))?;
        h.update(&buf);
    }
    Ok(())
}

/// Hash a media reference: if it is a virtual `cut:<id>:<selector>` chain reference,
/// feed its precomputed in-memory RGB f32 SHA-256 hex (namespaced with `CHAIN_RGB_F32:`);
/// otherwise fall back to the exact filesystem `hash_file_fingerprint`.
pub fn hash_media_ref(
    h: &mut Sha256,
    path: &str,
    chain_hashes: Option<&HashMap<String, String>>,
) -> Result<(), String> {
    if path.starts_with("cut:") {
        let hex = chain_hashes
            .and_then(|m| m.get(path))
            .ok_or_else(|| format!("missing chain frame hash for virtual ref '{}'", path))?;
        h.update_str("CHAIN_RGB_F32:");
        h.update_str(hex);
        return Ok(());
    }
    hash_file_fingerprint(h, path)
}

/// Lightweight metadata-only fingerprint for large multi-GB model files (name + size + mtime).
fn hash_model_stat(h: &mut Sha256, path: &str) {
    let fname = Path::new(path)
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or(path);
    h.update_str(fname);
    if let Ok(meta) = fs::metadata(path) {
        h.update_u64(meta.len());
        let mtime_ns = meta
            .modified()
            .ok()
            .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
            .map(|d| d.as_nanos() as u64)
            .unwrap_or(0);
        h.update_u64(mtime_ns);
    }
}

/// Compute SHA-256 key for a full `PreparedCut` (seed/LoRA/steps/attn independent!).
pub fn prepared_cut_cache_key(
    models: &ModelPaths,
    req: &CutRequest,
    chain_hashes: Option<&HashMap<String, String>>,
) -> Result<String, String> {
    let mut h = Sha256::new();
    h.update_str("H3PC_V2");
    hash_model_stat(&mut h, &models.qwen_path);
    hash_model_stat(&mut h, &models.video_vae_path);
    hash_model_stat(&mut h, &models.audio_vae_path);
    h.update_str(&models.tokenizer_dir);

    h.update_str(&req.prompt);
    let has_cfg = req.cfg > 1.001;
    h.update_u64(has_cfg as u64);
    if has_cfg {
        h.update_str(req.negative_prompt.as_deref().unwrap_or(""));
    }
    h.update_u64(req.width as u64);
    h.update_u64(req.height as u64);
    h.update_u64(req.frames as u64);
    h.update_u64(req.fps as u64);
    h.update_str(&req.ref_image_size);
    if (req.ref_image_scale - 1.0).abs() > 1e-4 {
        h.update_str("ref_image_scale");
        h.update_u64((req.ref_image_scale * 10000.0).round() as u64);
    }
    if (req.previz_scale - 1.0).abs() > 1e-4 {
        h.update_str("previz_scale");
        h.update_u64((req.previz_scale * 10000.0).round() as u64);
    }
    h.update_u64(req.is_fl2va_mode as u64);
    h.update_u64(req.silence as u64);

    h.update_u64(req.ref_images.len() as u64);
    for p in &req.ref_images {
        hash_media_ref(&mut h, p, chain_hashes)?;
    }
    h.update_u64(req.ref_videos.len() as u64);
    for p in &req.ref_videos {
        hash_media_ref(&mut h, p, chain_hashes)?;
    }
    h.update_u64(req.ref_video_audios.len() as u64);
    for (idx, p) in &req.ref_video_audios {
        h.update_u64(*idx as u64);
        hash_file_fingerprint(&mut h, p)?;
    }
    h.update_u64(req.ref_audios.len() as u64);
    for p in &req.ref_audios {
        hash_file_fingerprint(&mut h, p)?;
    }
    h.update_u64(req.first_key.is_some() as u64);
    if let Some(ref p) = req.first_key {
        hash_media_ref(&mut h, p, chain_hashes)?;
    }
    h.update_u64(req.last_key.is_some() as u64);
    if let Some(ref p) = req.last_key {
        hash_media_ref(&mut h, p, chain_hashes)?;
    }
    h.update_u64(req.guide_keys.len() as u64);
    for (f_idx, p) in &req.guide_keys {
        h.update_u64(*f_idx as i64 as u64);
        hash_media_ref(&mut h, p, chain_hashes)?;
    }
    h.update_u64(req.dialogue_wav.is_some() as u64);
    if let Some(ref p) = req.dialogue_wav {
        hash_file_fingerprint(&mut h, p)?;
    }
    h.update_u64(req.lock_audio_wav.is_some() as u64);
    if let Some(ref p) = req.lock_audio_wav {
        hash_file_fingerprint(&mut h, p)?;
    }
    Ok(h.finalize_hex())
}

/// Compute SHA-256 key for a single Video VAE encoded media asset (ref_image / keyframe / ref_video).
pub fn media_latent_cache_key(
    video_vae_path: &str,
    media_path: &str,
    tag: &str,
    w: usize,
    h_px: usize,
    extra: usize,
    chain_hashes: Option<&HashMap<String, String>>,
) -> Result<String, String> {
    let mut h = Sha256::new();
    h.update_str("H3ML_V1");
    hash_model_stat(&mut h, video_vae_path);
    h.update_str(tag);
    h.update_u64(w as u64);
    h.update_u64(h_px as u64);
    h.update_u64(extra as u64);
    hash_media_ref(&mut h, media_path, chain_hashes)?;
    Ok(h.finalize_hex())
}

/// Compute SHA-256 key for the deterministic Audio VAE encoded silence latent `[32, 2, audio_t]`.
pub fn silence_latent_cache_key(audio_vae_path: &str, audio_t: usize) -> String {
    let mut h = Sha256::new();
    h.update_str("H3SA_V1");
    hash_model_stat(&mut h, audio_vae_path);
    h.update_u64(audio_t as u64);
    h.finalize_hex()
}

// ============================================================================
// Binary serialization helpers (little-endian, atomic write via .tmp + rename)
// ============================================================================
fn write_u64(w: &mut impl Write, v: u64) -> std::io::Result<()> {
    w.write_all(&v.to_le_bytes())
}

fn write_f32_vec(w: &mut impl Write, v: &[f32]) -> std::io::Result<()> {
    write_u64(w, v.len() as u64)?;
    if !v.is_empty() {
        let bytes = unsafe { std::slice::from_raw_parts(v.as_ptr() as *const u8, v.len() * 4) };
        w.write_all(bytes)?;
    }
    Ok(())
}

fn write_i32_vec(w: &mut impl Write, v: &[i32]) -> std::io::Result<()> {
    write_u64(w, v.len() as u64)?;
    if !v.is_empty() {
        let bytes = unsafe { std::slice::from_raw_parts(v.as_ptr() as *const u8, v.len() * 4) };
        w.write_all(bytes)?;
    }
    Ok(())
}

fn write_bytes(w: &mut impl Write, b: &[u8]) -> std::io::Result<()> {
    write_u64(w, b.len() as u64)?;
    w.write_all(b)
}

fn read_u64(r: &mut impl Read) -> std::io::Result<u64> {
    let mut b = [0u8; 8];
    r.read_exact(&mut b)?;
    Ok(u64::from_le_bytes(b))
}

fn read_f32_vec(r: &mut impl Read) -> std::io::Result<Vec<f32>> {
    let n = read_u64(r)? as usize;
    let mut v = vec![0.0f32; n];
    if n > 0 {
        let bytes = unsafe { std::slice::from_raw_parts_mut(v.as_mut_ptr() as *mut u8, n * 4) };
        r.read_exact(bytes)?;
    }
    Ok(v)
}

fn read_i32_vec(r: &mut impl Read) -> std::io::Result<Vec<i32>> {
    let n = read_u64(r)? as usize;
    let mut v = vec![0i32; n];
    if n > 0 {
        let bytes = unsafe { std::slice::from_raw_parts_mut(v.as_mut_ptr() as *mut u8, n * 4) };
        r.read_exact(bytes)?;
    }
    Ok(v)
}

fn read_bytes(r: &mut impl Read) -> std::io::Result<Vec<u8>> {
    let n = read_u64(r)? as usize;
    let mut v = vec![0u8; n];
    if n > 0 {
        r.read_exact(&mut v)?;
    }
    Ok(v)
}

fn atomic_write_file<F: FnOnce(&mut std::io::BufWriter<File>) -> std::io::Result<()>>(
    dst: &Path,
    writer: F,
) -> Result<(), String> {
    if let Some(parent) = dst.parent() {
        fs::create_dir_all(parent).map_err(|e| format!("create cache dir: {}", e))?;
    }
    let tmp = dst.with_extension(format!("tmp.{}", std::process::id()));
    {
        let f = File::create(&tmp).map_err(|e| format!("create {:?}: {}", tmp, e))?;
        let mut bw = std::io::BufWriter::with_capacity(1 << 20, f);
        writer(&mut bw).map_err(|e| format!("write {:?}: {}", tmp, e))?;
        bw.flush().map_err(|e| format!("flush {:?}: {}", tmp, e))?;
    }
    // Windows rename fails if dst already exists, so remove dst if present first
    let _ = fs::remove_file(dst);
    fs::rename(&tmp, dst).map_err(|e| format!("rename {:?} -> {:?}: {}", tmp, dst, e))?;
    Ok(())
}

/// Cached payload for a full `PreparedCut` (excluding seed-dependent `cond_video_rows` / `cond_audio_rows`).
pub struct CachedPreparedPayload {
    pub frame_count: usize,
    pub latent_t: usize,
    pub lat_h: usize,
    pub lat_w: usize,
    pub audio_t: usize,
    pub qwen_pos_bf16: Vec<u8>,
    pub text_len_pos: usize,
    pub tags_pos: Vec<i32>,
    pub qwen_neg_bf16: Option<Vec<u8>>,
    pub text_len_neg: usize,
    pub tags_neg: Vec<i32>,
    pub keyframes: Vec<KeyframeCond>,
    pub refs: Vec<RefBlock>,
    pub locked_audio_latent: Option<Vec<f32>>,
}

pub fn prepared_cut_cache_path(cache_dir: &str, key: &str) -> PathBuf {
    Path::new(cache_dir).join(format!("cond_{}.h3pc", key))
}

pub fn save_prepared_cut_cache(
    cache_dir: &str,
    key: &str,
    payload: &CachedPreparedPayload,
) -> Result<PathBuf, String> {
    let dst = prepared_cut_cache_path(cache_dir, key);
    atomic_write_file(&dst, |w| {
        w.write_all(H3PC_MAGIC)?;
        write_u64(w, payload.frame_count as u64)?;
        write_u64(w, payload.latent_t as u64)?;
        write_u64(w, payload.lat_h as u64)?;
        write_u64(w, payload.lat_w as u64)?;
        write_u64(w, payload.audio_t as u64)?;

        write_u64(w, payload.text_len_pos as u64)?;
        write_bytes(w, &payload.qwen_pos_bf16)?;
        write_i32_vec(w, &payload.tags_pos)?;

        write_u64(w, payload.qwen_neg_bf16.is_some() as u64)?;
        if let Some(ref neg) = payload.qwen_neg_bf16 {
            write_u64(w, payload.text_len_neg as u64)?;
            write_bytes(w, neg)?;
            write_i32_vec(w, &payload.tags_neg)?;
        }

        write_u64(w, payload.keyframes.len() as u64)?;
        for kf in &payload.keyframes {
            write_u64(w, kf.resolved_frame_index as u64)?;
            write_u64(w, kf.video_latent.is_some() as u64)?;
            if let Some((ref z, vt, lh, lw)) = kf.video_latent {
                write_u64(w, vt as u64)?;
                write_u64(w, lh as u64)?;
                write_u64(w, lw as u64)?;
                write_f32_vec(w, z)?;
            }
            write_u64(w, kf.audio_latent.is_some() as u64)?;
            if let Some((ref az, rt)) = kf.audio_latent {
                write_u64(w, rt as u64)?;
                write_f32_vec(w, az)?;
            }
        }

        write_u64(w, payload.refs.len() as u64)?;
        for blk in &payload.refs {
            match blk {
                RefBlock::Image { latent, lh, lw } => {
                    write_u64(w, 0)?;
                    write_u64(w, *lh as u64)?;
                    write_u64(w, *lw as u64)?;
                    write_f32_vec(w, latent)?;
                }
                RefBlock::Audio { audio_latent, rt } => {
                    write_u64(w, 1)?;
                    write_u64(w, *rt as u64)?;
                    write_f32_vec(w, audio_latent)?;
                }
                RefBlock::VideoAudio {
                    latent,
                    vt,
                    lh,
                    lw,
                    audio_latent,
                    rt,
                } => {
                    write_u64(w, 2)?;
                    write_u64(w, *vt as u64)?;
                    write_u64(w, *lh as u64)?;
                    write_u64(w, *lw as u64)?;
                    write_f32_vec(w, latent)?;
                    write_u64(w, *rt as u64)?;
                    write_u64(w, audio_latent.is_some() as u64)?;
                    if let Some(az) = audio_latent {
                        write_f32_vec(w, az)?;
                    }
                }
            }
        }

        write_u64(w, payload.locked_audio_latent.is_some() as u64)?;
        if let Some(ref la) = payload.locked_audio_latent {
            write_f32_vec(w, la)?;
        }
        Ok(())
    })?;
    Ok(dst)
}

pub fn load_prepared_cut_cache(cache_dir: &str, key: &str) -> Option<CachedPreparedPayload> {
    let path = prepared_cut_cache_path(cache_dir, key);
    let f = File::open(&path).ok()?;
    let mut r = std::io::BufReader::with_capacity(1 << 20, f);
    let mut magic = [0u8; 8];
    r.read_exact(&mut magic).ok()?;
    if &magic != H3PC_MAGIC {
        return None;
    }

    let frame_count = read_u64(&mut r).ok()? as usize;
    let latent_t = read_u64(&mut r).ok()? as usize;
    let lat_h = read_u64(&mut r).ok()? as usize;
    let lat_w = read_u64(&mut r).ok()? as usize;
    let audio_t = read_u64(&mut r).ok()? as usize;

    let text_len_pos = read_u64(&mut r).ok()? as usize;
    let qwen_pos_bf16 = read_bytes(&mut r).ok()?;
    let tags_pos = read_i32_vec(&mut r).ok()?;

    let has_neg = read_u64(&mut r).ok()? != 0;
    let (qwen_neg_bf16, text_len_neg, tags_neg) = if has_neg {
        let tl = read_u64(&mut r).ok()? as usize;
        let b = read_bytes(&mut r).ok()?;
        let t = read_i32_vec(&mut r).ok()?;
        (Some(b), tl, t)
    } else {
        (None, 0, Vec::new())
    };

    let n_kf = read_u64(&mut r).ok()? as usize;
    let mut keyframes = Vec::with_capacity(n_kf);
    for _ in 0..n_kf {
        let resolved_frame_index = read_u64(&mut r).ok()? as usize;
        let has_v = read_u64(&mut r).ok()? != 0;
        let video_latent = if has_v {
            let vt = read_u64(&mut r).ok()? as usize;
            let lh = read_u64(&mut r).ok()? as usize;
            let lw = read_u64(&mut r).ok()? as usize;
            let z = read_f32_vec(&mut r).ok()?;
            Some((z, vt, lh, lw))
        } else {
            None
        };
        let has_a = read_u64(&mut r).ok()? != 0;
        let audio_latent = if has_a {
            let rt = read_u64(&mut r).ok()? as usize;
            let az = read_f32_vec(&mut r).ok()?;
            Some((az, rt))
        } else {
            None
        };
        keyframes.push(KeyframeCond {
            resolved_frame_index,
            video_latent,
            audio_latent,
        });
    }

    let n_ref = read_u64(&mut r).ok()? as usize;
    let mut refs = Vec::with_capacity(n_ref);
    for _ in 0..n_ref {
        let kind = read_u64(&mut r).ok()?;
        match kind {
            0 => {
                let lh = read_u64(&mut r).ok()? as usize;
                let lw = read_u64(&mut r).ok()? as usize;
                let latent = read_f32_vec(&mut r).ok()?;
                refs.push(RefBlock::Image { latent, lh, lw });
            }
            1 => {
                let rt = read_u64(&mut r).ok()? as usize;
                let audio_latent = read_f32_vec(&mut r).ok()?;
                refs.push(RefBlock::Audio { audio_latent, rt });
            }
            2 => {
                let vt = read_u64(&mut r).ok()? as usize;
                let lh = read_u64(&mut r).ok()? as usize;
                let lw = read_u64(&mut r).ok()? as usize;
                let latent = read_f32_vec(&mut r).ok()?;
                let rt = read_u64(&mut r).ok()? as usize;
                let has_az = read_u64(&mut r).ok()? != 0;
                let audio_latent = if has_az {
                    Some(read_f32_vec(&mut r).ok()?)
                } else {
                    None
                };
                refs.push(RefBlock::VideoAudio {
                    latent,
                    vt,
                    lh,
                    lw,
                    audio_latent,
                    rt,
                });
            }
            _ => return None,
        }
    }

    let has_la = read_u64(&mut r).ok()? != 0;
    let locked_audio_latent = if has_la {
        Some(read_f32_vec(&mut r).ok()?)
    } else {
        None
    };

    Some(CachedPreparedPayload {
        frame_count,
        latent_t,
        lat_h,
        lat_w,
        audio_t,
        qwen_pos_bf16,
        text_len_pos,
        tags_pos,
        qwen_neg_bf16,
        text_len_neg,
        tags_neg,
        keyframes,
        refs,
        locked_audio_latent,
    })
}

/// Save per-asset Video VAE latent `(latent, zt, zh, zw)` to disk cache.
pub fn save_media_latent_cache(
    cache_dir: &str,
    key: &str,
    latent: &[f32],
    zt: usize,
    zh: usize,
    zw: usize,
) {
    let dst = Path::new(cache_dir).join(format!("media_{}.h3ml", key));
    let _ = atomic_write_file(&dst, |w| {
        w.write_all(H3ML_MAGIC)?;
        write_u64(w, zt as u64)?;
        write_u64(w, zh as u64)?;
        write_u64(w, zw as u64)?;
        write_f32_vec(w, latent)?;
        Ok(())
    });
}

/// Load per-asset Video VAE latent `(latent, zt, zh, zw)` from disk cache.
pub fn load_media_latent_cache(cache_dir: &str, key: &str) -> Option<(Vec<f32>, usize, usize, usize)> {
    let path = Path::new(cache_dir).join(format!("media_{}.h3ml", key));
    let f = File::open(&path).ok()?;
    let mut r = std::io::BufReader::with_capacity(1 << 20, f);
    let mut magic = [0u8; 8];
    r.read_exact(&mut magic).ok()?;
    if &magic != H3ML_MAGIC {
        return None;
    }
    let zt = read_u64(&mut r).ok()? as usize;
    let zh = read_u64(&mut r).ok()? as usize;
    let zw = read_u64(&mut r).ok()? as usize;
    let latent = read_f32_vec(&mut r).ok()?;
    Some((latent, zt, zh, zw))
}

fn silence_latent_cache_path(cache_dir: &str, key: &str) -> PathBuf {
    let prefix = &key[..key.len().min(24)];
    Path::new(cache_dir).join(format!("silence_{}.h3sa", prefix))
}

/// Save deterministic Audio VAE encoded silence latent `[32, 2, audio_t]` to disk cache.
pub fn save_silence_latent_cache(
    cache_dir: &str,
    key: &str,
    audio_t: usize,
    latent: &[f32],
) -> Result<PathBuf, String> {
    let dst = silence_latent_cache_path(cache_dir, key);
    atomic_write_file(&dst, |w| {
        w.write_all(SILENCE_MAGIC)?;
        write_u64(w, audio_t as u64)?;
        write_f32_vec(w, latent)?;
        Ok(())
    })?;
    Ok(dst)
}

/// Load deterministic Audio VAE encoded silence latent `[32, 2, audio_t]` from disk cache.
pub fn load_silence_latent_cache(
    cache_dir: &str,
    key: &str,
    expected_audio_t: usize,
) -> Option<Vec<f32>> {
    let expected_len = expected_audio_t.checked_mul(32 * 2)?;
    let path = silence_latent_cache_path(cache_dir, key);
    let f = File::open(&path).ok()?;
    let mut r = std::io::BufReader::with_capacity(1 << 16, f);
    let mut magic = [0u8; 8];
    r.read_exact(&mut magic).ok()?;
    if &magic != SILENCE_MAGIC {
        return None;
    }
    let cached_audio_t = read_u64(&mut r).ok()? as usize;
    if cached_audio_t != expected_audio_t {
        return None;
    }
    let n = read_u64(&mut r).ok()? as usize;
    if n != expected_len {
        return None;
    }
    let mut v = vec![0.0f32; n];
    if n > 0 {
        let bytes = unsafe { std::slice::from_raw_parts_mut(v.as_mut_ptr() as *mut u8, n * 4) };
        r.read_exact(bytes).ok()?;
    }
    Some(v)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sha256_matches_standard_vector() {
        let mut h = Sha256::new();
        h.update(b"abc");
        assert_eq!(
            h.finalize_hex(),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
    }

    #[test]
    fn silence_latent_cache_roundtrip_and_validation() {
        let test_dir = std::env::temp_dir().join(format!(
            "h3rust_silence_cache_test_{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&test_dir);
        let dir_str = test_dir.to_string_lossy().to_string();

        let audio_t = 10usize;
        let key1 = silence_latent_cache_key("minimax_h3_audio_vae_fp32.safetensors", audio_t);
        let key2 = silence_latent_cache_key("minimax_h3_audio_vae_fp32.safetensors", audio_t + 2);
        assert_ne!(key1, key2);

        let expected: Vec<f32> = (0..(32 * 2 * audio_t))
            .map(|i| (i as f32) * 0.0125 - 1.5)
            .collect();
        let saved = save_silence_latent_cache(&dir_str, &key1, audio_t, &expected).unwrap();
        assert!(saved.is_file());
        assert_eq!(saved.extension().and_then(|s| s.to_str()), Some("h3sa"));

        // Exact round-trip match
        let loaded = load_silence_latent_cache(&dir_str, &key1, audio_t).unwrap();
        assert_eq!(loaded, expected);

        // Reject mismatched expected_audio_t
        assert!(load_silence_latent_cache(&dir_str, &key1, audio_t + 1).is_none());

        // Reject corrupted magic bytes
        let mut raw = fs::read(&saved).unwrap();
        raw[0] ^= 0xFF;
        fs::write(&saved, &raw).unwrap();
        assert!(load_silence_latent_cache(&dir_str, &key1, audio_t).is_none());

        // Reject truncated file
        let saved2 = save_silence_latent_cache(&dir_str, &key1, audio_t, &expected).unwrap();
        let raw2 = fs::read(&saved2).unwrap();
        fs::write(&saved2, &raw2[..raw2.len() - 8]).unwrap();
        assert!(load_silence_latent_cache(&dir_str, &key1, audio_t).is_none());

        let _ = fs::remove_dir_all(&test_dir);
    }

    #[test]
    fn media_latent_cache_key_supports_virtual_chain_refs() {
        let mut hashes = HashMap::new();
        hashes.insert("cut:cut01:last".to_string(), "deadbeef".repeat(8));

        let k1 = media_latent_cache_key(
            "nonexistent_vae.safetensors",
            "cut:cut01:last",
            "keyframe",
            1280,
            704,
            1,
            Some(&hashes),
        )
        .unwrap();
        let k2 = media_latent_cache_key(
            "nonexistent_vae.safetensors",
            "cut:cut01:last",
            "keyframe",
            1280,
            704,
            1,
            Some(&hashes),
        )
        .unwrap();
        assert_eq!(k1, k2);

        hashes.insert("cut:cut01:last".to_string(), "cafebabe".repeat(8));
        let k3 = media_latent_cache_key(
            "nonexistent_vae.safetensors",
            "cut:cut01:last",
            "keyframe",
            1280,
            704,
            1,
            Some(&hashes),
        )
        .unwrap();
        assert_ne!(k1, k3);

        // Missing chain hash must return Err rather than trying fs::metadata("cut:...")
        assert!(
            media_latent_cache_key(
                "nonexistent_vae.safetensors",
                "cut:cut01:last",
                "keyframe",
                1280,
                704,
                1,
                None,
            )
            .is_err()
        );
    }

    #[test]
    fn cond_cache_key_unchanged_at_default_ref_image_scale() {
        let models = ModelPaths {
            dit_path: "ref2va.safetensors".to_string(),
            qwen_path: "nonexistent_qwen.safetensors".to_string(),
            video_vae_path: "nonexistent_vvae.safetensors".to_string(),
            audio_vae_path: "nonexistent_avae.safetensors".to_string(),
            tokenizer_dir: "tok_dir".to_string(),
        };
        let mut req = CutRequest::default();
        req.prompt = "test prompt".to_string();
        req.ref_image_scale = 1.0;

        // Recompute exact pre-PR SHA-256 baseline (without ref_image_scale field)
        let mut h = Sha256::new();
        h.update_str("H3PC_V2");
        hash_model_stat(&mut h, &models.qwen_path);
        hash_model_stat(&mut h, &models.video_vae_path);
        hash_model_stat(&mut h, &models.audio_vae_path);
        h.update_str(&models.tokenizer_dir);
        h.update_str(&req.prompt);
        h.update_u64((req.cfg > 1.001) as u64);
        h.update_u64(req.width as u64);
        h.update_u64(req.height as u64);
        h.update_u64(req.frames as u64);
        h.update_u64(req.fps as u64);
        h.update_str(&req.ref_image_size);
        if (req.previz_scale - 1.0).abs() > 1e-4 {
            h.update_str("previz_scale");
            h.update_u64((req.previz_scale * 10000.0).round() as u64);
        }
        h.update_u64(req.is_fl2va_mode as u64);
        h.update_u64(req.silence as u64);
        // Empty ref_images, ref_videos, ref_video_audios, ref_audios, first/last/guide_keys, dialogue/lock_audio
        for _ in 0..9 {
            h.update_u64(0);
        }
        let expected_legacy = h.finalize_hex();

        let key_default = prepared_cut_cache_key(&models, &req, None).unwrap();
        assert_eq!(key_default, expected_legacy);

        req.ref_image_scale = 0.5;
        let key_scaled = prepared_cut_cache_key(&models, &req, None).unwrap();
        assert_ne!(key_scaled, key_default);
    }
}
