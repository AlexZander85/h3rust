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
