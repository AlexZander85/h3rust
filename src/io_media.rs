#![allow(dead_code)]

use std::fs::File;
use std::io::{BufWriter, Read, Write};
use std::path::{Path, PathBuf};
use std::process::{Child, ChildStdin, Command, Stdio};

/// Resolve an external tool (`ffmpeg` / `ffprobe`) by checking next to `h3rust.exe` first
/// (`<exe_dir>\<name>.exe` and `<exe_dir>\bin\<name>.exe`) before falling back to `PATH`.
pub fn resolve_tool_bin(name: &str) -> PathBuf {
    if let Ok(exe) = std::env::current_exe() {
        if let Some(dir) = exe.parent() {
            let exe_name = if cfg!(windows) && !name.ends_with(".exe") {
                format!("{}.exe", name)
            } else {
                name.to_string()
            };
            let direct = dir.join(&exe_name);
            if direct.is_file() {
                return direct;
            }
            let in_bin = dir.join("bin").join(&exe_name);
            if in_bin.is_file() {
                return in_bin;
            }
        }
    }
    PathBuf::from(name)
}

/// Write stereo 32 kHz float32 PCM waveform ([2, num_samples]) to a 16-bit PCM WAV file.
pub fn write_wav_stereo_16bit<P: AsRef<Path>>(
    path: P,
    left: &[f32],
    right: &[f32],
    sample_rate: u32,
) -> Result<(), String> {
    assert_eq!(left.len(), right.len());
    let num_samples = left.len();
    let num_channels: u16 = 2;
    let bits_per_sample: u16 = 16;
    let byte_rate = sample_rate * num_channels as u32 * (bits_per_sample as u32 / 8);
    let block_align = num_channels * (bits_per_sample / 8);
    let data_bytes = (num_samples * num_channels as usize * 2) as u32;
    let riff_size = 36 + data_bytes;

    let file = File::create(path.as_ref()).map_err(|e| format!("create wav: {}", e))?;
    let mut w = BufWriter::new(file);
    let write_err = |res: std::io::Result<()>| res.map_err(|e| format!("write wav: {}", e));

    write_err(w.write_all(b"RIFF"))?;
    write_err(w.write_all(&riff_size.to_le_bytes()))?;
    write_err(w.write_all(b"WAVE"))?;
    write_err(w.write_all(b"fmt "))?;
    write_err(w.write_all(&16u32.to_le_bytes()))?; // PCM chunk size
    write_err(w.write_all(&1u16.to_le_bytes()))?; // PCM format
    write_err(w.write_all(&num_channels.to_le_bytes()))?;
    write_err(w.write_all(&sample_rate.to_le_bytes()))?;
    write_err(w.write_all(&byte_rate.to_le_bytes()))?;
    write_err(w.write_all(&block_align.to_le_bytes()))?;
    write_err(w.write_all(&bits_per_sample.to_le_bytes()))?;
    write_err(w.write_all(b"data"))?;
    write_err(w.write_all(&data_bytes.to_le_bytes()))?;

    let mut buf = Vec::with_capacity(num_samples * 4);
    for i in 0..num_samples {
        let l = (left[i].clamp(-1.0, 1.0) * 32767.0).round() as i16;
        let r = (right[i].clamp(-1.0, 1.0) * 32767.0).round() as i16;
        buf.extend_from_slice(&l.to_le_bytes());
        buf.extend_from_slice(&r.to_le_bytes());
    }
    write_err(w.write_all(&buf))?;
    write_err(w.flush())?;
    Ok(())
}

/// Decode an image file (PNG/JPG/WEBP/etc.) into RGB f32 [H, W, 3] in [0, 1] using FFmpeg,
/// optionally resizing with Lanczos (matching ComfyUI's _resize).
pub fn load_image_rgb_f32<P: AsRef<Path>>(
    path: P,
    target_w: Option<usize>,
    target_h: Option<usize>,
    cover_crop: bool,
) -> Result<(Vec<f32>, usize, usize), String> {
    let p_str = path.as_ref().to_string_lossy().to_string();
    let (w, h) = match (target_w, target_h) {
        (Some(tw), Some(th)) => (tw, th),
        _ => probe_image_size(&p_str)?,
    };

    let mut args = vec!["-v".to_string(), "error".to_string(), "-i".to_string(), p_str];
    if let (Some(tw), Some(th)) = (target_w, target_h) {
        let vf = if cover_crop {
            format!(
                "scale={}:{}:force_original_aspect_ratio=increase:flags=lanczos,crop={}:{}",
                tw, th, tw, th
            )
        } else {
            format!("scale={}:{}:flags=lanczos", tw, th)
        };
        args.push("-vf".to_string());
        args.push(vf);
    }
    args.extend([
        "-f".to_string(),
        "rawvideo".to_string(),
        "-pix_fmt".to_string(),
        "rgb24".to_string(),
        "-frames:v".to_string(),
        "1".to_string(),
        "-".to_string(),
    ]);

    let out = Command::new(resolve_tool_bin("ffmpeg"))
        .args(&args)
        .output()
        .map_err(|e| format!("spawn ffmpeg: {}", e))?;
    if !out.status.success() {
        return Err(format!(
            "ffmpeg image decode failed: {}",
            String::from_utf8_lossy(&out.stderr)
        ));
    }
    let expected = w * h * 3;
    if out.stdout.len() != expected {
        return Err(format!(
            "ffmpeg decoded {} bytes, expected {} ({}x{}x3)",
            out.stdout.len(),
            expected,
            w,
            h
        ));
    }
    let mut f32_buf = Vec::with_capacity(expected);
    for &b in &out.stdout {
        f32_buf.push(b as f32 / 255.0);
    }
    Ok((f32_buf, w, h))
}

/// Resize an in-memory RGB f32 `[src_h, src_w, 3]` image in `[0, 1]` to `(dst_w, dst_h)` using
/// FFmpeg Lanczos (100% parity with `load_image_rgb_f32`), returning `[dst_h, dst_w, 3]` in `[0, 1]`.
pub fn resize_rgb_f32_lanczos(
    rgb_hwc: &[f32],
    src_w: usize,
    src_h: usize,
    dst_w: usize,
    dst_h: usize,
    cover_crop: bool,
) -> Result<Vec<f32>, String> {
    let expected_in = src_w * src_h * 3;
    if rgb_hwc.len() != expected_in {
        return Err(format!(
            "resize_rgb_f32_lanczos input len {} != {}x{}x3 ({})",
            rgb_hwc.len(),
            src_w,
            src_h,
            expected_in
        ));
    }
    if src_w == dst_w && src_h == dst_h {
        return Ok(rgb_hwc.to_vec());
    }
    let mut raw_in = Vec::with_capacity(expected_in);
    for &v in rgb_hwc {
        raw_in.push((v.clamp(0.0, 1.0) * 255.0).round() as u8);
    }
    let vf = if cover_crop {
        format!(
            "scale={}:{}:force_original_aspect_ratio=increase:flags=lanczos,crop={}:{}",
            dst_w, dst_h, dst_w, dst_h
        )
    } else {
        format!("scale={}:{}:flags=lanczos", dst_w, dst_h)
    };
    let size_arg = format!("{}x{}", src_w, src_h);
    let args = [
        "-v",
        "error",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        &size_arg,
        "-i",
        "-",
        "-vf",
        &vf,
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-frames:v",
        "1",
        "-",
    ];
    let mut child = Command::new(resolve_tool_bin("ffmpeg"))
        .args(args)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .map_err(|e| format!("spawn ffmpeg resize: {}", e))?;
    let mut stdin = child
        .stdin
        .take()
        .ok_or_else(|| "ffmpeg resize missing stdin".to_string())?;
    let writer = std::thread::spawn(move || -> std::io::Result<()> {
        stdin.write_all(&raw_in)?;
        stdin.flush()?;
        Ok(())
    });
    let out = child
        .wait_with_output()
        .map_err(|e| format!("wait ffmpeg resize: {}", e))?;
    let write_res = writer
        .join()
        .map_err(|_| "ffmpeg resize stdin writer panicked".to_string())?;
    if !out.status.success() {
        return Err(format!(
            "ffmpeg Lanczos resize failed: {}",
            String::from_utf8_lossy(&out.stderr)
        ));
    }
    write_res.map_err(|e| format!("write ffmpeg resize stdin: {}", e))?;
    let expected_out = dst_w * dst_h * 3;
    if out.stdout.len() != expected_out {
        return Err(format!(
            "ffmpeg resize produced {} bytes, expected {} ({}x{}x3)",
            out.stdout.len(),
            expected_out,
            dst_w,
            dst_h
        ));
    }
    let mut f32_buf = Vec::with_capacity(expected_out);
    for &b in &out.stdout {
        f32_buf.push(b as f32 / 255.0);
    }
    Ok(f32_buf)
}

/// Write an in-memory RGB f32 `[height, width, 3]` image in `[0, 1]` to a lossless PNG file via FFmpeg.
pub fn write_png_from_rgb_f32<P: AsRef<Path>>(
    path: P,
    rgb_hwc: &[f32],
    width: usize,
    height: usize,
) -> Result<(), String> {
    let expected = width * height * 3;
    if rgb_hwc.len() != expected {
        return Err(format!(
            "write_png_from_rgb_f32 input len {} != {}x{}x3 ({})",
            rgb_hwc.len(),
            width,
            height,
            expected
        ));
    }
    if let Some(parent) = path.as_ref().parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent)
                .map_err(|e| format!("create png dir {:?}: {}", parent, e))?;
        }
    }
    let mut raw_in = Vec::with_capacity(expected);
    for &v in rgb_hwc {
        raw_in.push((v.clamp(0.0, 1.0) * 255.0).round() as u8);
    }
    let p_str = path.as_ref().to_string_lossy().to_string();
    let size_arg = format!("{}x{}", width, height);
    let args = [
        "-y",
        "-v",
        "error",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        &size_arg,
        "-i",
        "-",
        "-frames:v",
        "1",
        "-c:v",
        "png",
        &p_str,
    ];
    let mut child = Command::new(resolve_tool_bin("ffmpeg"))
        .args(args)
        .stdin(Stdio::piped())
        .stdout(Stdio::null())
        .stderr(Stdio::piped())
        .spawn()
        .map_err(|e| format!("spawn ffmpeg png encode: {}", e))?;
    let mut stdin = child
        .stdin
        .take()
        .ok_or_else(|| "ffmpeg png encode missing stdin".to_string())?;
    let writer = std::thread::spawn(move || -> std::io::Result<()> {
        stdin.write_all(&raw_in)?;
        stdin.flush()?;
        Ok(())
    });
    let out = child
        .wait_with_output()
        .map_err(|e| format!("wait ffmpeg png encode: {}", e))?;
    let write_res = writer
        .join()
        .map_err(|_| "ffmpeg png stdin writer panicked".to_string())?;
    if !out.status.success() {
        return Err(format!(
            "ffmpeg png encode failed for {}: {}",
            p_str,
            String::from_utf8_lossy(&out.stderr)
        ));
    }
    write_res.map_err(|e| format!("write ffmpeg png stdin: {}", e))?;
    Ok(())
}

pub fn probe_image_size(path: &str) -> Result<(usize, usize), String> {
    let out = Command::new(resolve_tool_bin("ffprobe"))
        .args([
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-show_entries",
            "stream=width,height",
            "-of",
            "csv=p=0:s=x",
            path,
        ])
        .output()
        .map_err(|e| format!("spawn ffprobe: {}", e))?;
    if !out.status.success() {
        return Err(format!(
            "ffprobe failed: {}",
            String::from_utf8_lossy(&out.stderr)
        ));
    }
    let s = String::from_utf8_lossy(&out.stdout).trim().to_string();
    let mut parts = s.split('x');
    let w: usize = parts
        .next()
        .ok_or("missing width")?
        .parse()
        .map_err(|_| format!("bad width in '{}'", s))?;
    let h: usize = parts
        .next()
        .ok_or("missing height")?
        .parse()
        .map_err(|_| format!("bad height in '{}'", s))?;
    Ok((w, h))
}

/// Decode a video file into RGB f32 [T, H, W, 3] in [0, 1] at 24 fps (or native).
pub fn load_video_rgb_f32<P: AsRef<Path>>(
    path: P,
    target_w: usize,
    target_h: usize,
    max_frames: usize,
) -> Result<(Vec<f32>, usize), String> {
    let p_str = path.as_ref().to_string_lossy().to_string();
    let vf = format!("scale={}:{}:flags=lanczos", target_w, target_h);
    let mut child = Command::new(resolve_tool_bin("ffmpeg"))
        .args([
            "-v",
            "error",
            "-i",
            &p_str,
            "-vf",
            &vf,
            "-frames:v",
            &max_frames.to_string(),
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-",
        ])
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .map_err(|e| format!("spawn ffmpeg video decode: {}", e))?;

    let mut raw = Vec::new();
    child
        .stdout
        .take()
        .unwrap()
        .read_to_end(&mut raw)
        .map_err(|e| format!("read ffmpeg stdout: {}", e))?;
    let status = child.wait().map_err(|e| format!("wait ffmpeg: {}", e))?;
    if !status.success() {
        return Err("ffmpeg video decode failed".to_string());
    }
    let frame_bytes = target_w * target_h * 3;
    let num_frames = raw.len() / frame_bytes;
    let mut f32_buf = Vec::with_capacity(num_frames * frame_bytes);
    for &b in &raw[..num_frames * frame_bytes] {
        f32_buf.push(b as f32 / 255.0);
    }
    Ok((f32_buf, num_frames))
}

/// Decode any video file at a specific fps (e.g., 24 fps for Ref2VA previz clips),
/// resizing to target_w x target_h with Lanczos (cover-crop optional).
pub fn load_video_rgb_f32_fps<P: AsRef<Path>>(
    path: P,
    target_w: usize,
    target_h: usize,
    fps: f64,
    max_frames: usize,
    cover_crop: bool,
) -> Result<(Vec<f32>, usize), String> {
    let p_str = path.as_ref().to_string_lossy().to_string();
    let vf = if cover_crop {
        format!(
            "fps={:.6},scale={}:{}:force_original_aspect_ratio=increase:flags=lanczos,crop={}:{}",
            fps, target_w, target_h, target_w, target_h
        )
    } else {
        format!("fps={:.6},scale={}:{}:flags=lanczos", fps, target_w, target_h)
    };
    let mut child = Command::new(resolve_tool_bin("ffmpeg"))
        .args([
            "-v",
            "error",
            "-i",
            &p_str,
            "-vf",
            &vf,
            "-frames:v",
            &max_frames.to_string(),
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-",
        ])
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .map_err(|e| format!("spawn ffmpeg video decode: {}", e))?;

    let mut raw = Vec::new();
    child
        .stdout
        .take()
        .unwrap()
        .read_to_end(&mut raw)
        .map_err(|e| format!("read ffmpeg stdout: {}", e))?;
    let status = child.wait().map_err(|e| format!("wait ffmpeg: {}", e))?;
    if !status.success() {
        return Err(format!("ffmpeg video decode failed for {}", p_str));
    }
    let frame_bytes = target_w * target_h * 3;
    let num_frames = raw.len() / frame_bytes;
    let mut f32_buf = Vec::with_capacity(num_frames * frame_bytes);
    for &b in &raw[..num_frames * frame_bytes] {
        f32_buf.push(b as f32 / 255.0);
    }
    Ok((f32_buf, num_frames))
}

/// Load any audio file (.wav, .mp3, .flac, .mp4 soundtrack) as stereo 32 kHz f32 in [-1, 1].
/// Optionally clamps or pads to `exact_samples` if provided.
pub fn load_audio_stereo_32khz<P: AsRef<Path>>(
    path: P,
    exact_samples: Option<usize>,
) -> Result<(Vec<f32>, Vec<f32>), String> {
    let p_str = path.as_ref().to_string_lossy().to_string();
    let out = Command::new(resolve_tool_bin("ffmpeg"))
        .args([
            "-v",
            "error",
            "-i",
            &p_str,
            "-vn",
            "-ac",
            "2",
            "-ar",
            "32000",
            "-f",
            "f32le",
            "-",
        ])
        .output()
        .map_err(|e| format!("spawn ffmpeg audio decode: {}", e))?;
    if !out.status.success() {
        return Err(format!(
            "ffmpeg audio decode failed for {}: {}",
            p_str,
            String::from_utf8_lossy(&out.stderr)
        ));
    }
    let total_pairs = out.stdout.len() / 8;
    let mut left = Vec::with_capacity(exact_samples.unwrap_or(total_pairs));
    let mut right = Vec::with_capacity(exact_samples.unwrap_or(total_pairs));
    for chunk in out.stdout.chunks_exact(8) {
        let l = f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]).clamp(-1.0, 1.0);
        let r = f32::from_le_bytes([chunk[4], chunk[5], chunk[6], chunk[7]]).clamp(-1.0, 1.0);
        left.push(l);
        right.push(r);
    }
    if let Some(target) = exact_samples {
        left.resize(target, 0.0);
        right.resize(target, 0.0);
    }
    Ok((left, right))
}

/// Generate exact stereo 32 kHz digital silence (used for non-dialogue cuts so mouth stays closed!).
pub fn make_silence_stereo_32khz(num_samples: usize) -> (Vec<f32>, Vec<f32>) {
    (vec![0.0f32; num_samples], vec![0.0f32; num_samples])
}

/// Load the last `tail_frames` RGB frames (at `fps`, cover-cropped to `target_w x target_h`)
/// and matching tail stereo 32 kHz audio (if the container has an audio track) from a video file.
/// Used for multi-frame video+audio continuation anchors (e.g. 22f = ~0.92s at 24fps).
pub fn load_video_tail_rgb_and_audio<P: AsRef<Path>>(
    path: P,
    target_w: usize,
    target_h: usize,
    fps: f64,
    tail_frames: usize,
) -> Result<(Vec<f32>, usize, Option<(Vec<f32>, Vec<f32>)>), String> {
    let p_str = path.as_ref().to_string_lossy().to_string();
    let fps = fps.max(1.0);
    // Decode at target fps (capped generously at 2400f = 100s) and slice the final `tail_frames`
    let (all_rgb, total_f) = load_video_rgb_f32_fps(&p_str, target_w, target_h, fps, 2400, true)?;
    if total_f == 0 {
        return Err(format!("guide video contains 0 frames: {}", p_str));
    }
    let keep = tail_frames.min(total_f);
    let start_f = total_f - keep;
    let frame_elems = target_w * target_h * 3;
    let tail_rgb = all_rgb[start_f * frame_elems..(start_f + keep) * frame_elems].to_vec();

    // Extract matching tail stereo 32kHz audio if present
    let target_samples = ((keep as f64 / fps) * 32000.0).round() as usize;
    let tail_audio = match load_audio_stereo_32khz(&p_str, None) {
        Ok((l, r)) if !l.is_empty() && target_samples > 0 => {
            let n = l.len().min(r.len());
            if n >= target_samples {
                Some((l[n - target_samples..n].to_vec(), r[n - target_samples..n].to_vec()))
            } else {
                let mut pl = vec![0.0f32; target_samples - n];
                let mut pr = vec![0.0f32; target_samples - n];
                pl.extend_from_slice(&l[..n]);
                pr.extend_from_slice(&r[..n]);
                Some((pl, pr))
            }
        }
        _ => None,
    };
    Ok((tail_rgb, keep, tail_audio))
}

/// Dual-stream FFmpeg video encoder pipe:
///   1) Master:  BT.709 10-bit YUV 4:4:4 -> HEVC (NVENC / libx265) CQ 12
///   2) Preview: BT.709  8-bit YUV 4:2:0 -> H.264 (NVENC / libx264) CQ 16
/// Accepts GPU-converted planar YUV444P10LE and YUV420P frames simultaneously.
pub struct DualFfmpegPipe {
    master_child: Option<Child>,
    master_stdin: Option<ChildStdin>,
    preview_child: Option<Child>,
    preview_stdin: Option<ChildStdin>,
}

impl DualFfmpegPipe {
    pub fn spawn(
        master_path: &Path,
        preview_path: Option<&Path>,
        wav_path: Option<&Path>,
        width: usize,
        height: usize,
        fps: u32,
        num_frames: usize,
        gpu_device_id: i32,
    ) -> Result<Self, String> {
        let size_arg = format!("{}x{}", width, height);
        let fps_arg = fps.to_string();
        let gpu_arg = gpu_device_id.to_string();
        let audio_af = format!("apad,atrim=0:{:.9}", num_frames as f64 / fps as f64);

        let enc_mode = std::env::var("H3_VIDEO_ENCODER")
            .unwrap_or_else(|_| "auto".to_string())
            .to_ascii_lowercase();
        let resolved_enc = if enc_mode == "auto" {
            if cfg!(feature = "hip") {
                if cfg!(windows) { "amf" } else { "cpu" }
            } else {
                "nvenc"
            }
        } else {
            enc_mode.as_str()
        };

        // Master: yuv444p10le -> HEVC CQ12 BT.709
        // Note: AMD AMF HEVC does not support 10-bit 4:4:4, so non-NVENC modes use libx265 for Master.
        let mut master_args: Vec<String> = vec![
            "-y".into(),
            "-v".into(),
            "error".into(),
            "-f".into(),
            "rawvideo".into(),
            "-pix_fmt".into(),
            "yuv444p10le".into(),
            "-s".into(),
            size_arg.clone(),
            "-r".into(),
            fps_arg.clone(),
            "-color_primaries".into(),
            "bt709".into(),
            "-color_trc".into(),
            "bt709".into(),
            "-colorspace".into(),
            "bt709".into(),
            "-color_range".into(),
            "tv".into(),
            "-i".into(),
            "-".into(),
        ];
        if let Some(wav) = wav_path {
            master_args.extend(["-i".into(), wav.to_string_lossy().to_string()]);
        }
        if resolved_enc == "nvenc" {
            master_args.extend([
                "-c:v".into(),
                "hevc_nvenc".into(),
                "-gpu".into(),
                gpu_arg.clone(),
                "-profile:v".into(),
                "rext".into(),
                "-pix_fmt".into(),
                "yuv444p16le".into(),
                "-rc".into(),
                "constqp".into(),
                "-qp".into(),
                "12".into(),
                "-preset".into(),
                "p5".into(),
            ]);
        } else {
            master_args.extend([
                "-c:v".into(),
                "libx265".into(),
                "-pix_fmt".into(),
                "yuv444p10le".into(),
                "-crf".into(),
                "12".into(),
                "-preset".into(),
                "fast".into(),
                "-x265-params".into(),
                "log-level=error".into(),
            ]);
        }
        master_args.extend([
            "-color_primaries".into(),
            "bt709".into(),
            "-color_trc".into(),
            "bt709".into(),
            "-colorspace".into(),
            "bt709".into(),
        ]);
        if wav_path.is_some() {
            master_args.extend([
                "-af".into(),
                audio_af.clone(),
                "-c:a".into(),
                "aac".into(),
                "-b:a".into(),
                "256k".into(),
            ]);
        }
        master_args.push(master_path.to_string_lossy().to_string());

        let mut master_child = Command::new(resolve_tool_bin("ffmpeg"))
            .args(&master_args)
            .stdin(Stdio::piped())
            .stderr(Stdio::inherit())
            .spawn()
            .map_err(|e| format!("spawn master ffmpeg: {}", e))?;
        let master_stdin = master_child.stdin.take();

        // Preview: yuv420p -> H.264 CQ16 BT.709
        let (preview_child, preview_stdin) = if let Some(prev_p) = preview_path {
            let mut prev_args: Vec<String> = vec![
                "-y".into(),
                "-v".into(),
                "error".into(),
                "-f".into(),
                "rawvideo".into(),
                "-pix_fmt".into(),
                "yuv420p".into(),
                "-s".into(),
                size_arg,
                "-r".into(),
                fps_arg,
                "-color_primaries".into(),
                "bt709".into(),
                "-color_trc".into(),
                "bt709".into(),
                "-colorspace".into(),
                "bt709".into(),
                "-color_range".into(),
                "tv".into(),
                "-i".into(),
                "-".into(),
            ];
            if let Some(wav) = wav_path {
                prev_args.extend(["-i".into(), wav.to_string_lossy().to_string()]);
            }
            match resolved_enc {
                "nvenc" => {
                    prev_args.extend([
                        "-c:v".into(),
                        "h264_nvenc".into(),
                        "-gpu".into(),
                        gpu_arg,
                        "-pix_fmt".into(),
                        "yuv420p".into(),
                        "-rc".into(),
                        "constqp".into(),
                        "-qp".into(),
                        "16".into(),
                        "-preset".into(),
                        "p4".into(),
                    ]);
                }
                "amf" => {
                    prev_args.extend([
                        "-c:v".into(),
                        "h264_amf".into(),
                        "-pix_fmt".into(),
                        "yuv420p".into(),
                        "-rc".into(),
                        "cqp".into(),
                        "-qp_i".into(),
                        "16".into(),
                        "-qp_p".into(),
                        "16".into(),
                        "-quality".into(),
                        "balanced".into(),
                    ]);
                }
                "vaapi" => {
                    prev_args.extend([
                        "-vaapi_device".into(),
                        "/dev/dri/renderD128".into(),
                        "-vf".into(),
                        "format=nv12,hwupload".into(),
                        "-c:v".into(),
                        "h264_vaapi".into(),
                        "-qp".into(),
                        "16".into(),
                    ]);
                }
                _ => {
                    prev_args.extend([
                        "-c:v".into(),
                        "libx264".into(),
                        "-pix_fmt".into(),
                        "yuv420p".into(),
                        "-crf".into(),
                        "16".into(),
                        "-preset".into(),
                        "fast".into(),
                    ]);
                }
            }
            prev_args.extend([
                "-color_primaries".into(),
                "bt709".into(),
                "-color_trc".into(),
                "bt709".into(),
                "-colorspace".into(),
                "bt709".into(),
                "-movflags".into(),
                "+faststart".into(),
            ]);
            if wav_path.is_some() {
                prev_args.extend([
                    "-af".into(),
                    audio_af,
                    "-c:a".into(),
                    "aac".into(),
                    "-b:a".into(),
                    "192k".into(),
                ]);
            }
            prev_args.push(prev_p.to_string_lossy().to_string());

            let mut child = Command::new(resolve_tool_bin("ffmpeg"))
                .args(&prev_args)
                .stdin(Stdio::piped())
                .stderr(Stdio::inherit())
                .spawn()
                .map_err(|e| format!("spawn preview ffmpeg: {}", e))?;
            let stdin = child.stdin.take();
            (Some(child), stdin)
        } else {
            (None, None)
        };

        Ok(Self {
            master_child: Some(master_child),
            master_stdin,
            preview_child,
            preview_stdin,
        })
    }

    pub fn write_frame(&mut self, yuv444p10le: &[u8], yuv420p: &[u8]) -> Result<(), String> {
        if let Some(ref mut sin) = self.master_stdin {
            sin.write_all(yuv444p10le)
                .map_err(|e| format!("write master frame: {}", e))?;
        }
        if let Some(ref mut sin) = self.preview_stdin {
            sin.write_all(yuv420p)
                .map_err(|e| format!("write preview frame: {}", e))?;
        }
        Ok(())
    }

    pub fn finish(mut self) -> Result<(), String> {
        drop(self.master_stdin.take());
        drop(self.preview_stdin.take());
        if let Some(mut c1) = self.master_child.take() {
            let st1 = c1
                .wait()
                .map_err(|e| format!("wait master ffmpeg: {}", e))?;
            if !st1.success() {
                return Err(format!("master ffmpeg exited with {:?}", st1.code()));
            }
        }
        if let Some(mut c2) = self.preview_child.take() {
            let st2 = c2
                .wait()
                .map_err(|e| format!("wait preview ffmpeg: {}", e))?;
            if !st2.success() {
                return Err(format!("preview ffmpeg exited with {:?}", st2.code()));
            }
        }
        Ok(())
    }
}

impl Drop for DualFfmpegPipe {
    fn drop(&mut self) {
        // Ensure child ffmpeg/NVENC processes are cleanly closed & reaped even on early error/panic!
        drop(self.master_stdin.take());
        drop(self.preview_stdin.take());
        if let Some(mut c1) = self.master_child.take() {
            let _ = c1.kill();
            let _ = c1.wait();
        }
        if let Some(mut c2) = self.preview_child.take() {
            let _ = c2.kill();
            let _ = c2.wait();
        }
    }
}

/// Configuration for native QC contact-sheet composition directly from decoded VAE RGB frames.
#[derive(Clone, Debug)]
pub struct QcSheetConfig {
    pub cols: usize,
    pub rows: usize,
    /// Width of each tile in pixels (0 = auto: `min(src_w, 480)`).
    pub tile_width: usize,
    /// Stamp `f<idx> <sec>s` 5x7 bitmap badge in the top-left corner of each tile.
    pub draw_labels: bool,
}

impl Default for QcSheetConfig {
    fn default() -> Self {
        Self {
            cols: 4,
            rows: 2,
            tile_width: 0,
            draw_labels: true,
        }
    }
}

/// Parse `<cols>x<rows>` (case-insensitive, e.g. `"4x2"` or `"3X3"`).
/// Enforces `1 <= cols <= 12`, `1 <= rows <= 12`, and `cols * rows <= 64`.
pub fn parse_qc_grid(s: &str) -> Result<(usize, usize), String> {
    let trimmed = s.trim();
    let mut parts = trimmed.split(['x', 'X']);
    let cols_str = parts
        .next()
        .ok_or_else(|| format!("invalid --qc-grid '{}' (expected <cols>x<rows>, e.g. 4x2)", s))?;
    let rows_str = parts
        .next()
        .ok_or_else(|| format!("invalid --qc-grid '{}' (expected <cols>x<rows>, e.g. 4x2)", s))?;
    if parts.next().is_some() || cols_str.is_empty() || rows_str.is_empty() {
        return Err(format!(
            "invalid --qc-grid '{}' (expected <cols>x<rows>, e.g. 4x2)",
            s
        ));
    }
    let cols: usize = cols_str
        .parse()
        .map_err(|_| format!("invalid cols in --qc-grid '{}'", s))?;
    let rows: usize = rows_str
        .parse()
        .map_err(|_| format!("invalid rows in --qc-grid '{}'", s))?;
    if !(1..=12).contains(&cols) || !(1..=12).contains(&rows) || cols * rows > 64 {
        return Err(format!(
            "invalid --qc-grid '{}' (cols and rows must be 1..=12 and cols*rows <= 64)",
            s
        ));
    }
    Ok((cols, rows))
}

/// Uniformly pick up to `count` frame indices in `[0, total_frames - 1]`.
/// When `total_frames >= count >= 2`, guarantees `idx[0] == 0`, `idx[count - 1] == total_frames - 1`,
/// and strictly monotonic spacing. When `total_frames < count`, returns `0..total_frames` without duplicates.
pub fn select_qc_frame_indices(total_frames: usize, count: usize) -> Vec<usize> {
    if total_frames == 0 || count == 0 {
        return Vec::new();
    }
    if count == 1 || total_frames == 1 {
        return vec![0];
    }
    if total_frames < count {
        return (0..total_frames).collect();
    }
    let denom = count - 1;
    let last = total_frames - 1;
    (0..count)
        .map(|i| (i * last + denom / 2) / denom)
        .collect()
}

/// 5x7 monochrome bitmap glyphs (bit 4 = leftmost pixel, bit 0 = rightmost pixel).
fn glyph_5x7(ch: char) -> [u8; 7] {
    match ch {
        '0' => [0b01110, 0b10001, 0b10011, 0b10101, 0b11001, 0b10001, 0b01110],
        '1' => [0b00100, 0b01100, 0b00100, 0b00100, 0b00100, 0b00100, 0b01110],
        '2' => [0b01110, 0b10001, 0b00001, 0b00110, 0b01000, 0b10000, 0b11111],
        '3' => [0b11110, 0b00001, 0b00001, 0b01110, 0b00001, 0b00001, 0b11110],
        '4' => [0b00010, 0b00110, 0b01010, 0b10010, 0b11111, 0b00010, 0b00010],
        '5' => [0b11111, 0b10000, 0b11110, 0b00001, 0b00001, 0b10001, 0b01110],
        '6' => [0b01110, 0b10000, 0b11110, 0b10001, 0b10001, 0b10001, 0b01110],
        '7' => [0b11111, 0b00001, 0b00010, 0b00100, 0b01000, 0b01000, 0b01000],
        '8' => [0b01110, 0b10001, 0b10001, 0b01110, 0b10001, 0b10001, 0b01110],
        '9' => [0b01110, 0b10001, 0b10001, 0b01111, 0b00001, 0b00010, 0b01100],
        'f' => [0b00110, 0b01001, 0b01000, 0b11100, 0b01000, 0b01000, 0b01000],
        's' => [0b00000, 0b00000, 0b01110, 0b10000, 0b01110, 0b00001, 0b11110],
        '.' => [0b00000, 0b00000, 0b00000, 0b00000, 0b00000, 0b01100, 0b01100],
        '/' => [0b00001, 0b00010, 0b00010, 0b00100, 0b01000, 0b01000, 0b10000],
        ':' => [0b00000, 0b01100, 0b01100, 0b00000, 0b01100, 0b01100, 0b00000],
        '-' => [0b00000, 0b00000, 0b00000, 0b11111, 0b00000, 0b00000, 0b00000],
        _ => [0b00000; 7],
    }
}

fn draw_qc_tile_label(
    rgb: &mut [u8],
    grid_w: usize,
    tile_x0: usize,
    tile_y0: usize,
    tile_w: usize,
    tile_h: usize,
    label: &str,
) {
    let chars: Vec<char> = label.chars().collect();
    if chars.is_empty() {
        return;
    }
    let scale = if tile_w >= 400 { 2usize } else { 1usize };
    let pad_x = 3 * scale;
    let pad_y = 2 * scale;
    let text_w = chars.len() * 6 * scale - scale;
    let text_h = 7 * scale;

    let tile_x1 = tile_x0 + tile_w;
    let tile_y1 = tile_y0 + tile_h;
    let bx0 = tile_x0 + 6;
    let by0 = tile_y0 + 6;
    if bx0 >= tile_x1 || by0 >= tile_y1 {
        return;
    }
    let bx1 = (bx0 + text_w + 2 * pad_x).min(tile_x1);
    let by1 = (by0 + text_h + 2 * pad_y).min(tile_y1);

    // Semi-transparent dark backdrop (alpha = 0.65 toward black).
    for py in by0..by1 {
        let row_off = py * grid_w * 3;
        for px in bx0..bx1 {
            let p = row_off + px * 3;
            rgb[p] = ((rgb[p] as u32 * 35 + 50) / 100) as u8;
            rgb[p + 1] = ((rgb[p + 1] as u32 * 35 + 50) / 100) as u8;
            rgb[p + 2] = ((rgb[p + 2] as u32 * 35 + 50) / 100) as u8;
        }
    }

    // Crisp white 5x7 glyphs strictly clipped to [bx0..bx1, by0..by1].
    let tx0 = bx0 + pad_x;
    let ty0 = by0 + pad_y;
    for (ci, &ch) in chars.iter().enumerate() {
        let glyph = glyph_5x7(ch);
        let gx_base = tx0 + ci * 6 * scale;
        for (gy, &row_bits) in glyph.iter().enumerate() {
            if row_bits == 0 {
                continue;
            }
            for gx in 0..5usize {
                if (row_bits & (1u8 << (4 - gx))) == 0 {
                    continue;
                }
                for sy in 0..scale {
                    let py = ty0 + gy * scale + sy;
                    if py >= by1 {
                        continue;
                    }
                    let row_off = py * grid_w * 3;
                    for sx in 0..scale {
                        let px = gx_base + gx * scale + sx;
                        if px >= bx1 {
                            continue;
                        }
                        let p = row_off + px * 3;
                        rgb[p] = 255;
                        rgb[p + 1] = 255;
                        rgb[p + 2] = 255;
                    }
                }
            }
        }
    }
}

/// Compose a QC contact sheet directly from planar decoded VAE RGB frames `[out_t, 3, out_h, out_w]`
/// in `[0.0, 1.0]`, returning packed `rgb24` bytes plus `(grid_w, grid_h)` (both guaranteed even).
pub fn compose_qc_sheet_rgb24(
    vid_tchw: &[f32],
    out_t: usize,
    out_h: usize,
    out_w: usize,
    fps: u32,
    cfg: &QcSheetConfig,
) -> Result<(Vec<u8>, usize, usize), String> {
    if out_t == 0 || out_h == 0 || out_w == 0 {
        return Err(format!(
            "cannot compose QC sheet from empty video ({}x{}x{})",
            out_t, out_w, out_h
        ));
    }
    if !(1..=12).contains(&cfg.cols)
        || !(1..=12).contains(&cfg.rows)
        || cfg.cols * cfg.rows > 64
    {
        return Err(format!(
            "invalid QC sheet grid {}x{} (cols/rows must be 1..=12, total <= 64)",
            cfg.cols, cfg.rows
        ));
    }
    let hw = out_h
        .checked_mul(out_w)
        .ok_or("QC sheet frame dimensions overflow")?;
    let frame_elems = hw
        .checked_mul(3)
        .ok_or("QC sheet frame element count overflow")?;
    let expected_len = out_t
        .checked_mul(frame_elems)
        .ok_or("QC sheet buffer size overflow")?;
    if vid_tchw.len() != expected_len {
        return Err(format!(
            "QC sheet vid_tchw len {} != expected {} ({}x3x{}x{})",
            vid_tchw.len(),
            expected_len,
            out_t,
            out_h,
            out_w
        ));
    }

    let raw_tile_w = if cfg.tile_width == 0 {
        out_w.min(480)
    } else {
        cfg.tile_width
    };
    let tile_w = (raw_tile_w & !1).max(2);
    let raw_tile_h = (out_h * tile_w + out_w / 2) / out_w;
    let tile_h = ((raw_tile_h + 1) & !1).max(2);

    let gutter = 2usize;
    let grid_w = cfg.cols * tile_w + (cfg.cols + 1) * gutter;
    let grid_h = cfg.rows * tile_h + (cfg.rows + 1) * gutter;
    let mut rgb = vec![24u8; grid_w * grid_h * 3];

    let indices = select_qc_frame_indices(out_t, cfg.cols * cfg.rows);
    let exact_size = tile_w == out_w && tile_h == out_h;

    let x_map: Vec<(usize, usize, f32)> = if exact_size {
        Vec::new()
    } else {
        let max_x = (out_w - 1) as f32;
        (0..tile_w)
            .map(|dx| {
                let sx = ((dx as f32 + 0.5) * (out_w as f32) / (tile_w as f32) - 0.5)
                    .clamp(0.0, max_x);
                let sx0 = sx.floor() as usize;
                let sx1 = (sx0 + 1).min(out_w - 1);
                (sx0, sx1, sx - sx0 as f32)
            })
            .collect()
    };

    let y_map: Vec<(usize, usize, f32)> = if exact_size {
        Vec::new()
    } else {
        let max_y = (out_h - 1) as f32;
        (0..tile_h)
            .map(|dy| {
                let sy = ((dy as f32 + 0.5) * (out_h as f32) / (tile_h as f32) - 0.5)
                    .clamp(0.0, max_y);
                let sy0 = sy.floor() as usize;
                let sy1 = (sy0 + 1).min(out_h - 1);
                (sy0, sy1, sy - sy0 as f32)
            })
            .collect()
    };

    let fps_f = fps.max(1) as f64;
    for (slot, &t) in indices.iter().enumerate() {
        let col = slot % cfg.cols;
        let row = slot / cfg.cols;
        let x0 = gutter + col * (tile_w + gutter);
        let y0 = gutter + row * (tile_h + gutter);

        let frame = &vid_tchw[t * frame_elems..(t + 1) * frame_elems];
        let r_plane = &frame[0..hw];
        let g_plane = &frame[hw..2 * hw];
        let b_plane = &frame[2 * hw..3 * hw];

        if exact_size {
            for dy in 0..tile_h {
                let src_row = dy * out_w;
                let dst_row = (y0 + dy) * grid_w * 3 + x0 * 3;
                for dx in 0..tile_w {
                    let sp = src_row + dx;
                    let dp = dst_row + dx * 3;
                    rgb[dp] = (r_plane[sp].clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
                    rgb[dp + 1] = (g_plane[sp].clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
                    rgb[dp + 2] = (b_plane[sp].clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
                }
            }
        } else {
            for (dy, &(sy0, sy1, fy)) in y_map.iter().enumerate() {
                let wy0 = 1.0 - fy;
                let wy1 = fy;
                let row0 = sy0 * out_w;
                let row1 = sy1 * out_w;
                let dst_row = (y0 + dy) * grid_w * 3 + x0 * 3;
                for (dx, &(sx0, sx1, fx)) in x_map.iter().enumerate() {
                    let wx0 = 1.0 - fx;
                    let wx1 = fx;
                    let w00 = wx0 * wy0;
                    let w10 = wx1 * wy0;
                    let w01 = wx0 * wy1;
                    let w11 = wx1 * wy1;
                    let i00 = row0 + sx0;
                    let i10 = row0 + sx1;
                    let i01 = row1 + sx0;
                    let i11 = row1 + sx1;
                    let r = r_plane[i00] * w00
                        + r_plane[i10] * w10
                        + r_plane[i01] * w01
                        + r_plane[i11] * w11;
                    let g = g_plane[i00] * w00
                        + g_plane[i10] * w10
                        + g_plane[i01] * w01
                        + g_plane[i11] * w11;
                    let b = b_plane[i00] * w00
                        + b_plane[i10] * w10
                        + b_plane[i01] * w01
                        + b_plane[i11] * w11;
                    let dp = dst_row + dx * 3;
                    rgb[dp] = (r.clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
                    rgb[dp + 1] = (g.clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
                    rgb[dp + 2] = (b.clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
                }
            }
        }

        if cfg.draw_labels {
            let label = format!("f{:03} {:.1}s", t, t as f64 / fps_f);
            draw_qc_tile_label(&mut rgb, grid_w, x0, y0, tile_w, tile_h, &label);
        }
    }

    Ok((rgb, grid_w, grid_h))
}

/// Encode a single packed `rgb24` image to `.jpg`/`.jpeg`, `.png`, or `.webp` via a single FFmpeg pipe.
pub fn write_rgb24_image_via_ffmpeg<P: AsRef<Path>>(
    path: P,
    rgb24: &[u8],
    width: usize,
    height: usize,
) -> Result<(), String> {
    let expected = width
        .checked_mul(height)
        .and_then(|px| px.checked_mul(3))
        .ok_or("rgb24 image dimensions overflow")?;
    if width == 0 || height == 0 || rgb24.len() != expected {
        return Err(format!(
            "rgb24 buffer len {} != expected {} ({}x{}x3)",
            rgb24.len(),
            expected,
            width,
            height
        ));
    }

    let out_path = path.as_ref();
    let ext = out_path
        .extension()
        .and_then(|e| e.to_str())
        .unwrap_or("")
        .to_ascii_lowercase();
    if ext.is_empty() {
        return Err(format!(
            "QC sheet output path {:?} must include an image extension (.jpg, .png, .webp)",
            out_path
        ));
    }
    if let Some(parent) = out_path.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent)
                .map_err(|e| format!("create qc sheet dir {:?}: {}", parent, e))?;
        }
    }

    let size_arg = format!("{}x{}", width, height);
    let mut args: Vec<String> = vec![
        "-y".into(),
        "-v".into(),
        "error".into(),
        "-f".into(),
        "rawvideo".into(),
        "-pix_fmt".into(),
        "rgb24".into(),
        "-s".into(),
        size_arg,
        "-i".into(),
        "-".into(),
        "-frames:v".into(),
        "1".into(),
    ];
    match ext.as_str() {
        "jpg" | "jpeg" => args.extend(["-q:v".into(), "2".into()]),
        "webp" => args.extend(["-quality".into(), "90".into()]),
        "png" => args.extend(["-compression_level".into(), "6".into()]),
        _ => {}
    }
    args.push(out_path.to_string_lossy().to_string());

    let mut child = Command::new(resolve_tool_bin("ffmpeg"))
        .args(&args)
        .stdin(Stdio::piped())
        .stdout(Stdio::null())
        .stderr(Stdio::piped())
        .spawn()
        .map_err(|e| format!("spawn ffmpeg qc sheet encoder: {}", e))?;

    if let Some(mut stdin) = child.stdin.take() {
        if let Err(e) = stdin.write_all(rgb24) {
            drop(stdin);
            let _ = child.kill();
            let _ = child.wait();
            return Err(format!("write qc sheet rgb24 to ffmpeg stdin: {}", e));
        }
    }

    let output = child
        .wait_with_output()
        .map_err(|e| format!("wait ffmpeg qc sheet encoder: {}", e))?;
    if !output.status.success() {
        return Err(format!(
            "ffmpeg qc sheet export failed ({:?}): {}",
            output.status.code(),
            String::from_utf8_lossy(&output.stderr).trim()
        ));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn make_solid_clip(colors: &[[f32; 3]], h: usize, w: usize) -> Vec<f32> {
        let hw = h * w;
        let mut out = Vec::with_capacity(colors.len() * 3 * hw);
        for &[r, g, b] in colors {
            out.extend(std::iter::repeat_n(r, hw));
            out.extend(std::iter::repeat_n(g, hw));
            out.extend(std::iter::repeat_n(b, hw));
        }
        out
    }

    fn pixel_at(rgb: &[u8], w: usize, x: usize, y: usize) -> [u8; 3] {
        let p = (y * w + x) * 3;
        [rgb[p], rgb[p + 1], rgb[p + 2]]
    }

    #[test]
    fn parse_qc_grid_valid_and_invalid() {
        assert_eq!(parse_qc_grid("4x2").unwrap(), (4, 2));
        assert_eq!(parse_qc_grid("3X3").unwrap(), (3, 3));
        assert_eq!(parse_qc_grid(" 1x1 ").unwrap(), (1, 1));
        assert_eq!(parse_qc_grid("8x8").unwrap(), (8, 8));
        assert_eq!(parse_qc_grid("12x5").unwrap(), (12, 5));

        assert!(parse_qc_grid("0x2").is_err());
        assert!(parse_qc_grid("2x0").is_err());
        assert!(parse_qc_grid("4x").is_err());
        assert!(parse_qc_grid("x2").is_err());
        assert!(parse_qc_grid("13x2").is_err());
        assert!(parse_qc_grid("2x13").is_err());
        assert!(parse_qc_grid("10x10").is_err());
        assert!(parse_qc_grid("4x2x1").is_err());
        assert!(parse_qc_grid("").is_err());
    }

    #[test]
    fn select_qc_frame_indices_uniform_and_edge_cases() {
        let idx = select_qc_frame_indices(124, 8);
        assert_eq!(idx.len(), 8);
        assert_eq!(idx[0], 0);
        assert_eq!(*idx.last().unwrap(), 123);
        assert!(idx.windows(2).all(|w| w[0] < w[1]));

        assert_eq!(select_qc_frame_indices(5, 8), vec![0, 1, 2, 3, 4]);
        assert_eq!(select_qc_frame_indices(1, 8), vec![0]);
        assert_eq!(select_qc_frame_indices(10, 1), vec![0]);
        assert!(select_qc_frame_indices(0, 8).is_empty());
        assert!(select_qc_frame_indices(10, 0).is_empty());
    }

    #[test]
    fn compose_qc_sheet_exact_copy_and_downscale() {
        let colors = [
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
            [1.0, 1.0, 1.0],
        ];
        let clip = make_solid_clip(&colors, 32, 64);

        // 1:1 copy (tile_width=64, 2x2 grid)
        let cfg = QcSheetConfig {
            cols: 2,
            rows: 2,
            tile_width: 64,
            draw_labels: false,
        };
        let (rgb, gw, gh) = compose_qc_sheet_rgb24(&clip, 4, 32, 64, 24, &cfg).unwrap();
        assert_eq!((gw, gh), (134, 70));
        assert_eq!(rgb.len(), 134 * 70 * 3);
        assert_eq!(pixel_at(&rgb, gw, 0, 0), [24, 24, 24]);
        assert_eq!(pixel_at(&rgb, gw, 66, 20), [24, 24, 24]);
        assert_eq!(pixel_at(&rgb, gw, 2 + 32, 2 + 16), [255, 0, 0]);
        assert_eq!(pixel_at(&rgb, gw, 2 + 64 + 2 + 32, 2 + 16), [0, 255, 0]);
        assert_eq!(pixel_at(&rgb, gw, 2 + 32, 2 + 32 + 2 + 16), [0, 0, 255]);
        assert_eq!(
            pixel_at(&rgb, gw, 2 + 64 + 2 + 32, 2 + 32 + 2 + 16),
            [255, 255, 255]
        );

        // 2x bilinear downscale (tile_width=32 -> tile 32x16)
        let cfg_half = QcSheetConfig {
            cols: 2,
            rows: 2,
            tile_width: 32,
            draw_labels: false,
        };
        let (rgb2, gw2, gh2) = compose_qc_sheet_rgb24(&clip, 4, 32, 64, 24, &cfg_half).unwrap();
        assert_eq!((gw2, gh2), (70, 38));
        assert_eq!(pixel_at(&rgb2, gw2, 0, 0), [24, 24, 24]);
        assert_eq!(pixel_at(&rgb2, gw2, 2 + 16, 2 + 8), [255, 0, 0]);
        assert_eq!(pixel_at(&rgb2, gw2, 2 + 32 + 2 + 16, 2 + 8), [0, 255, 0]);
        assert_eq!(pixel_at(&rgb2, gw2, 2 + 16, 2 + 16 + 2 + 8), [0, 0, 255]);
        assert_eq!(
            pixel_at(&rgb2, gw2, 2 + 32 + 2 + 16, 2 + 16 + 2 + 8),
            [255, 255, 255]
        );
    }

    #[test]
    fn compose_qc_sheet_labels_stamp_within_tile_bounds() {
        let colors = [
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
            [1.0, 1.0, 1.0],
        ];
        let clip = make_solid_clip(&colors, 32, 64);

        let cfg_plain = QcSheetConfig {
            cols: 2,
            rows: 2,
            tile_width: 64,
            draw_labels: false,
        };
        let cfg_labeled = QcSheetConfig {
            cols: 2,
            rows: 2,
            tile_width: 64,
            draw_labels: true,
        };
        let (plain, gw, gh) = compose_qc_sheet_rgb24(&clip, 4, 32, 64, 24, &cfg_plain).unwrap();
        let (labeled, gw_l, gh_l) =
            compose_qc_sheet_rgb24(&clip, 4, 32, 64, 24, &cfg_labeled).unwrap();
        assert_eq!((gw, gh), (gw_l, gh_l));

        // Every tile's label zone (x0+6..x0+40, y0+6..y0+16) must differ from the clean frame.
        let tile_origins = [(2usize, 2usize), (68, 2), (2, 36), (68, 36)];
        for &(x0, y0) in &tile_origins {
            let mut changed = 0usize;
            for py in (y0 + 6)..(y0 + 16) {
                for px in (x0 + 6)..(x0 + 40) {
                    if pixel_at(&labeled, gw, px, py) != pixel_at(&plain, gw, px, py) {
                        changed += 1;
                    }
                }
            }
            assert!(
                changed > 20,
                "expected label pixels to differ in tile ({}, {}), got {}",
                x0,
                y0,
                changed
            );
        }

        // All gutter pixels (outer border and inner dividers) must remain untouched [24, 24, 24].
        for py in 0..gh {
            for px in 0..gw {
                let in_gutter = px < 2
                    || px >= gw - 2
                    || (66..68).contains(&px)
                    || py < 2
                    || py >= gh - 2
                    || (34..36).contains(&py);
                if in_gutter {
                    assert_eq!(
                        pixel_at(&labeled, gw, px, py),
                        [24, 24, 24],
                        "label spilled into gutter at ({}, {})",
                        px,
                        py
                    );
                }
            }
        }
    }

    #[test]
    fn compose_qc_sheet_fewer_frames_leaves_tail_dark() {
        let clip = make_solid_clip(&[[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], 32, 64);
        let cfg = QcSheetConfig {
            cols: 2,
            rows: 2,
            tile_width: 64,
            draw_labels: false,
        };
        let (rgb, gw, _) = compose_qc_sheet_rgb24(&clip, 2, 32, 64, 24, &cfg).unwrap();
        assert_eq!(pixel_at(&rgb, gw, 2 + 32, 2 + 16), [255, 0, 0]);
        assert_eq!(pixel_at(&rgb, gw, 68 + 32, 2 + 16), [0, 255, 0]);
        assert_eq!(pixel_at(&rgb, gw, 2 + 32, 36 + 16), [24, 24, 24]);
        assert_eq!(pixel_at(&rgb, gw, 68 + 32, 36 + 16), [24, 24, 24]);
    }

    #[test]
    fn write_rgb24_image_via_ffmpeg_pipe_roundtrip() {
        let ffmpeg_ok = Command::new(resolve_tool_bin("ffmpeg"))
            .arg("-version")
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .status()
            .map(|s| s.success())
            .unwrap_or(false);
        if !ffmpeg_ok {
            return;
        }

        let clip = make_solid_clip(
            &[
                [1.0, 0.0, 0.0],
                [0.0, 1.0, 0.0],
                [0.0, 0.0, 1.0],
                [1.0, 1.0, 1.0],
            ],
            32,
            64,
        );
        let cfg = QcSheetConfig {
            cols: 2,
            rows: 2,
            tile_width: 64,
            draw_labels: true,
        };
        let (rgb, gw, gh) = compose_qc_sheet_rgb24(&clip, 4, 32, 64, 24, &cfg).unwrap();

        let dir = std::env::temp_dir().join(format!(
            "h3rust_qc_sheet_test_{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        let png_path = dir.join("nested").join("sheet.png");
        let jpg_path = dir.join("nested").join("sheet.jpg");

        let res = (|| -> Result<(), String> {
            write_rgb24_image_via_ffmpeg(&png_path, &rgb, gw, gh)?;
            write_rgb24_image_via_ffmpeg(&jpg_path, &rgb, gw, gh)?;

            let png_bytes =
                std::fs::read(&png_path).map_err(|e| format!("read png: {}", e))?;
            assert!(png_bytes.starts_with(&[0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A]));
            let jpg_bytes =
                std::fs::read(&jpg_path).map_err(|e| format!("read jpg: {}", e))?;
            assert!(jpg_bytes.starts_with(&[0xFF, 0xD8, 0xFF]));

            let (dec_f32, dw, dh) = load_image_rgb_f32(&png_path, Some(gw), Some(gh), false)?;
            assert_eq!((dw, dh), (gw, gh));
            assert_eq!(dec_f32.len(), rgb.len());
            for (i, (&orig, &dec)) in rgb.iter().zip(dec_f32.iter()).enumerate() {
                let dec_u8 = (dec * 255.0 + 0.5) as u8;
                assert_eq!(orig, dec_u8, "PNG pixel mismatch at byte {}", i);
            }
            Ok(())
        })();

        let _ = std::fs::remove_dir_all(&dir);
        res.unwrap();
    }
}
