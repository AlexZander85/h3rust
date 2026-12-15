use crate::config::AppConfig;
use crate::json::JsonValue;
use crate::store::{ProjectData, ProjectStore, RenderRecord, make_unique_id, now_unix_secs};
use std::collections::HashMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::{Mutex, OnceLock};
use std::time::UNIX_EPOCH;

#[derive(Debug, Clone)]
pub struct VideoProbe {
    pub width: usize,
    pub height: usize,
    pub fps: f64,
    pub duration_sec: f64,
    pub nb_frames: u64,
    pub has_video: bool,
    pub has_audio: bool,
    pub video_codec: String,
    pub pix_fmt: String,
}

#[derive(Default)]
struct StreamParseAcc {
    codec_type: String,
    codec_name: String,
    pix_fmt: String,
    width: usize,
    height: usize,
    fps: Option<f64>,
    nb_frames: u64,
    duration: Option<f64>,
}

fn commit_stream_acc(acc: &mut StreamParseAcc, res: &mut VideoProbe) {
    if acc.codec_type == "video" {
        if !res.has_video {
            res.has_video = true;
            if res.video_codec.is_empty() && !acc.codec_name.is_empty() {
                res.video_codec = acc.codec_name.clone();
            }
            if res.pix_fmt.is_empty() && !acc.pix_fmt.is_empty() {
                res.pix_fmt = acc.pix_fmt.clone();
            }
            if acc.width > 0 {
                res.width = acc.width;
            }
            if acc.height > 0 {
                res.height = acc.height;
            }
            if let Some(f) = acc.fps {
                res.fps = f;
            }
            if acc.nb_frames > 0 {
                res.nb_frames = acc.nb_frames;
            }
            if let Some(d) = acc.duration {
                res.duration_sec = d;
            }
        }
    } else if acc.codec_type == "audio" {
        res.has_audio = true;
        if res.duration_sec <= 0.0 {
            if let Some(d) = acc.duration {
                res.duration_sec = d;
            }
        }
    }
    *acc = StreamParseAcc::default();
}

pub(crate) fn parse_ffprobe_output(txt: &str, path: &Path) -> Result<VideoProbe, String> {
    let mut res = VideoProbe {
        width: 0,
        height: 0,
        fps: 24.0,
        duration_sec: 0.0,
        nb_frames: 0,
        has_video: false,
        has_audio: false,
        video_codec: String::new(),
        pix_fmt: String::new(),
    };
    let mut in_stream = false;
    let mut in_format = false;
    let mut acc = StreamParseAcc::default();
    let has_wrappers = txt.lines().any(|l| l.trim() == "[STREAM]" || l.trim() == "[FORMAT]");

    for raw in txt.lines() {
        let line = raw.trim();
        if line == "[STREAM]" {
            if in_stream {
                commit_stream_acc(&mut acc, &mut res);
            }
            in_stream = true;
            in_format = false;
            continue;
        }
        if line == "[/STREAM]" {
            if in_stream {
                commit_stream_acc(&mut acc, &mut res);
                in_stream = false;
            }
            continue;
        }
        if line == "[FORMAT]" {
            if in_stream {
                commit_stream_acc(&mut acc, &mut res);
                in_stream = false;
            }
            in_format = true;
            continue;
        }
        if line == "[/FORMAT]" {
            in_format = false;
            continue;
        }

        let Some((k, v)) = line.split_once('=') else {
            continue;
        };
        if has_wrappers && in_format {
            if k == "duration" {
                if let Ok(d) = v.parse::<f64>() {
                    if d > 0.0 && d.is_finite() {
                        res.duration_sec = d;
                    }
                }
            }
            continue;
        }
        // Stream fields (works both with [STREAM] wrappers and wrapperless fallback)
        if !has_wrappers && k == "codec_name" && !acc.codec_type.is_empty() {
            commit_stream_acc(&mut acc, &mut res);
        }
        match k {
            "codec_type" => {
                acc.codec_type = v.to_ascii_lowercase();
            }
            "codec_name" => {
                acc.codec_name = v.to_ascii_lowercase();
            }
            "pix_fmt" => {
                acc.pix_fmt = v.to_ascii_lowercase();
            }
            "width" => {
                if let Ok(n) = v.parse::<usize>() {
                    if n > 0 {
                        acc.width = n;
                    }
                }
            }
            "height" => {
                if let Ok(n) = v.parse::<usize>() {
                    if n > 0 {
                        acc.height = n;
                    }
                }
            }
            "r_frame_rate" => {
                if let Some((a, b)) = v.split_once('/') {
                    let num = a.parse::<f64>().unwrap_or(0.0);
                    let den = b.parse::<f64>().unwrap_or(0.0);
                    if den > 0.0 && num > 0.0 && num.is_finite() && den.is_finite() {
                        acc.fps = Some(num / den);
                    }
                }
            }
            "nb_frames" => {
                if let Ok(n) = v.parse::<u64>() {
                    if n > 0 {
                        acc.nb_frames = n;
                    }
                }
            }
            "duration" => {
                if let Ok(d) = v.parse::<f64>() {
                    if d > 0.0 && d.is_finite() {
                        if has_wrappers && in_stream {
                            acc.duration = Some(d);
                        } else {
                            acc.duration = Some(d);
                            res.duration_sec = d;
                        }
                    }
                }
            }
            _ => {}
        }
    }
    if in_stream || !acc.codec_type.is_empty() {
        commit_stream_acc(&mut acc, &mut res);
    }

    if !res.has_video || res.width == 0 || res.height == 0 {
        return Err(format!(
            "有効な映像ストリームが検出できません ({})",
            path.display()
        ));
    }
    if res.duration_sec <= 0.0 {
        if res.nb_frames > 0 && res.fps > 0.0 {
            res.duration_sec = res.nb_frames as f64 / res.fps;
        } else {
            return Err(format!("動画の尺を取得できません ({})", path.display()));
        }
    }
    if res.nb_frames == 0 && res.fps > 0.0 && res.duration_sec > 0.0 {
        let est = (res.duration_sec * res.fps).round() as u64;
        if est > 0 {
            res.nb_frames = est;
        }
    }
    Ok(res)
}

/// A13: Strict video probe that returns Err when ffprobe fails or no video stream exists
/// (prevents silent dummy fallback / silent audio replacement during sequence rendering).
pub fn probe_video_strict(cfg: &AppConfig, path: &Path) -> Result<VideoProbe, String> {
    if !path.is_file() {
        return Err(format!("動画ファイルが見つかりません: {}", path.display()));
    }
    let out = Command::new(&cfg.ffprobe_exe)
        .args([
            "-v",
            "error",
            "-show_entries",
            "stream=codec_type,codec_name,pix_fmt,width,height,r_frame_rate,nb_frames,duration:format=duration",
            "-of",
            "default=noprint_wrappers=0",
        ])
        .arg(path)
        .output()
        .map_err(|e| format!("ffprobe 起動失敗 ({}): {}", cfg.ffprobe_exe.display(), e))?;
    if !out.status.success() {
        let stderr = String::from_utf8_lossy(&out.stderr);
        return Err(format!(
            "ffprobe 解析失敗 ({}): {}",
            path.display(),
            stderr.trim()
        ));
    }
    let txt = String::from_utf8_lossy(&out.stdout);
    parse_ffprobe_output(&txt, path)
}

/// Cached probe for read-only Cut Editor overview (`build_sequence_edit_overview`).
/// Keyed by `(path, file_size, mtime_nanos)` so edits/replacements automatically invalidate.
/// Rendering (`render_cut_sequence_core`) always calls uncached `probe_video_strict`.
fn probe_video_overview_cached(cfg: &AppConfig, path: &Path) -> Result<VideoProbe, String> {
    static CACHE: OnceLock<Mutex<HashMap<(PathBuf, u64, u128), VideoProbe>>> = OnceLock::new();
    let meta = fs::metadata(path)
        .map_err(|e| format!("動画ファイル参照失敗 ({}): {}", path.display(), e))?;
    if !meta.is_file() || meta.len() == 0 {
        return Err(format!("動画ファイルが見つからないか空です: {}", path.display()));
    }
    let mtime_ns = meta
        .modified()
        .ok()
        .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    let key = (path.to_path_buf(), meta.len(), mtime_ns);
    let cache = CACHE.get_or_init(|| Mutex::new(HashMap::new()));
    if let Ok(guard) = cache.lock() {
        if let Some(hit) = guard.get(&key) {
            return Ok(hit.clone());
        }
    }
    let probed = probe_video_strict(cfg, path)?;
    if let Ok(mut guard) = cache.lock() {
        if guard.len() >= 4096 {
            guard.clear();
        }
        guard.insert(key, probed.clone());
    }
    Ok(probed)
}

pub fn probe_video(cfg: &AppConfig, path: &Path) -> VideoProbe {
    probe_video_strict(cfg, path).unwrap_or(VideoProbe {
        width: 1280,
        height: 704,
        fps: 24.0,
        duration_sec: 5.0,
        nb_frames: 120,
        has_video: false,
        has_audio: false,
        video_codec: String::new(),
        pix_fmt: String::new(),
    })
}

pub fn make_thumbnail(cfg: &AppConfig, src_video: &Path, dst_jpg: &Path) -> Result<(), String> {
    let out = Command::new(&cfg.ffmpeg_exe)
        .args(["-y", "-v", "error", "-i"])
        .arg(src_video)
        .args(["-vf", "scale=384:-2", "-frames:v", "1", "-q:v", "4"])
        .arg(dst_jpg)
        .output()
        .map_err(|e| format!("ffmpeg thumb: {}", e))?;
    if !out.status.success() {
        return Err(String::from_utf8_lossy(&out.stderr).to_string());
    }
    Ok(())
}

pub struct IngestedTakeVideo {
    pub master_name: String,
    pub preview_name: String,
    pub thumb_name: Option<String>,
    pub probe: VideoProbe,
}

/// Ingest an externally edited/corrected video into `out_dir` as a take:
/// preserves untouched master, creates a browser-playable 8-bit 4:2:0 H.264 preview, and extracts a thumbnail.
pub fn ingest_uploaded_take_video(
    cfg: &AppConfig,
    src_video: &Path,
    out_dir: &Path,
    take_id: &str,
    orig_ext: &str,
) -> Result<IngestedTakeVideo, String> {
    let probe = probe_video(cfg, src_video);
    if !probe.has_video || probe.width == 0 || probe.height == 0 {
        return Err("有効な動画ストリームが検出できませんでした（MP4 / MOV / WEBM / MKV 等を指定してください）".to_string());
    }
    fs::create_dir_all(out_dir).map_err(|e| format!("mkdir outputs: {}", e))?;

    let clean_ext = orig_ext
        .trim()
        .trim_start_matches('.')
        .to_ascii_lowercase();
    let master_ext = match clean_ext.as_str() {
        "mp4" | "mov" | "mkv" | "webm" | "avi" | "m4v" => clean_ext.as_str(),
        _ => "mp4",
    };
    let master_name = format!("{}_master.{}", take_id, master_ext);
    let master_path = out_dir.join(&master_name);
    fs::copy(src_video, &master_path).map_err(|e| format!("copy master video: {}", e))?;

    let preview_name = format!("{}_preview_8bit420.mp4", take_id);
    let preview_path = out_dir.join(&preview_name);
    let browser_safe_h264 = master_ext == "mp4"
        && probe.video_codec == "h264"
        && (probe.pix_fmt == "yuv420p" || probe.pix_fmt == "yuvj420p");

    let remux_ok = if browser_safe_h264 {
        Command::new(&cfg.ffmpeg_exe)
            .args(["-y", "-v", "error", "-i"])
            .arg(&master_path)
            .args(["-map", "0:v:0", "-map", "0:a:0?", "-c", "copy", "-movflags", "+faststart"])
            .arg(&preview_path)
            .output()
            .map(|o| o.status.success())
            .unwrap_or(false)
    } else {
        false
    };

    if !remux_ok {
        let mut cmd = Command::new(&cfg.ffmpeg_exe);
        cmd.args(["-y", "-v", "error", "-i"])
            .arg(&master_path)
            .args([
                "-map", "0:v:0",
                "-map", "0:a:0?",
                "-c:v", "libx264",
                "-pix_fmt", "yuv420p",
                "-crf", "18",
                "-preset", "veryfast",
                "-movflags", "+faststart",
            ]);
        if probe.has_audio {
            cmd.args(["-c:a", "aac", "-b:a", "192k"]);
        } else {
            cmd.arg("-an");
        }
        let out = cmd
            .arg(&preview_path)
            .output()
            .map_err(|e| format!("ffmpeg preview transcode: {}", e))?;
        if !out.status.success() {
            let _ = fs::remove_file(&master_path);
            let _ = fs::remove_file(&preview_path);
            return Err(format!(
                "プレビュー変換に失敗しました: {}",
                String::from_utf8_lossy(&out.stderr).trim()
            ));
        }
    }

    let thumb_file = format!("{}_thumb.jpg", take_id);
    let thumb_path = out_dir.join(&thumb_file);
    let thumb_name = if make_thumbnail(cfg, &preview_path, &thumb_path).is_ok() {
        Some(thumb_file)
    } else {
        None
    };

    Ok(IngestedTakeVideo {
        master_name,
        preview_name,
        thumb_name,
        probe,
    })
}

pub struct ExtractedFrame {
    pub png_bytes: Vec<u8>,
    pub point_sec: f64,
    pub point_frame: u64,
    pub is_last_frame: bool,
    pub total_duration_sec: f64,
}

/// Extract either the very last frame, a frame at `time_sec`, or an exact `frame_idx` as PNG bytes.
pub fn extract_frame_png(
    cfg: &AppConfig,
    src_video: &Path,
    mode: &str,
    time_sec: Option<f64>,
    frame_idx: Option<u64>,
) -> Result<ExtractedFrame, String> {
    let probe = probe_video(cfg, src_video);
    let tmp_png = std::env::temp_dir().join(format!("{}.png", make_unique_id("frame")));

    let (point_sec, point_frame, is_last_frame) = match mode {
        "first" => {
            let out = Command::new(&cfg.ffmpeg_exe)
                .args(["-y", "-v", "error", "-i"])
                .arg(src_video)
                .args(["-frames:v", "1", "-q:v", "1"])
                .arg(&tmp_png)
                .output()
                .map_err(|e| format!("ffmpeg extract first: {}", e))?;
            if !out.status.success() || !tmp_png.is_file() {
                return Err(format!(
                    "先頭フレーム抽出失敗: {}",
                    String::from_utf8_lossy(&out.stderr)
                ));
            }
            (0.0, 0, false)
        }
        "last" => {
            // Grab exact final frame reliably by seeking near EOF and updating single output image
            let out = Command::new(&cfg.ffmpeg_exe)
                .args(["-y", "-v", "error", "-sseof", "-0.5", "-i"])
                .arg(src_video)
                .args(["-update", "1", "-q:v", "1"])
                .arg(&tmp_png)
                .output()
                .map_err(|e| format!("ffmpeg extract last: {}", e))?;
            if !out.status.success() || !tmp_png.is_file() {
                // Fallback without -sseof for very short clips
                let out2 = Command::new(&cfg.ffmpeg_exe)
                    .args(["-y", "-v", "error", "-i"])
                    .arg(src_video)
                    .args(["-update", "1", "-q:v", "1"])
                    .arg(&tmp_png)
                    .output()
                    .map_err(|e| format!("ffmpeg extract last fallback: {}", e))?;
                if !out2.status.success() || !tmp_png.is_file() {
                    return Err(format!(
                        "最終フレーム抽出失敗: {}",
                        String::from_utf8_lossy(&out2.stderr)
                    ));
                }
            }
            let pf = probe.nb_frames.saturating_sub(1);
            (probe.duration_sec, pf, true)
        }
        "frame" => {
            let max_f = probe.nb_frames.saturating_sub(1);
            let f = frame_idx.unwrap_or(max_f).min(max_f);
            let t = f as f64 / probe.fps.max(1.0);
            let out = Command::new(&cfg.ffmpeg_exe)
                .args(["-y", "-v", "error", "-i"])
                .arg(src_video)
                .args(["-vf", &format!("select=eq(n\\,{})", f), "-frames:v", "1"])
                .arg(&tmp_png)
                .output()
                .map_err(|e| format!("ffmpeg extract frame: {}", e))?;
            if !out.status.success() || !tmp_png.is_file() {
                return Err(format!(
                    "フレーム {} 抽出失敗: {}",
                    f,
                    String::from_utf8_lossy(&out.stderr)
                ));
            }
            (t, f, f >= max_f)
        }
        _ => {
            // "time"
            let max_t = (probe.duration_sec - 0.001).max(0.0);
            let t = time_sec.unwrap_or(max_t).clamp(0.0, max_t);
            let pf = (t * probe.fps).round() as u64;
            let is_last = (probe.duration_sec - t) <= (1.5 / probe.fps.max(1.0));
            let out = Command::new(&cfg.ffmpeg_exe)
                .args(["-y", "-v", "error", "-ss", &format!("{:.4}", t), "-i"])
                .arg(src_video)
                .args(["-frames:v", "1"])
                .arg(&tmp_png)
                .output()
                .map_err(|e| format!("ffmpeg extract time: {}", e))?;
            if !out.status.success() || !tmp_png.is_file() {
                return Err(format!(
                    "時刻 {:.2}s フレーム抽出失敗: {}",
                    t,
                    String::from_utf8_lossy(&out.stderr)
                ));
            }
            (t, pf, is_last)
        }
    };

    let bytes = fs::read(&tmp_png).map_err(|e| format!("read extracted png: {}", e))?;
    let _ = fs::remove_file(&tmp_png);
    Ok(ExtractedFrame {
        png_bytes: bytes,
        point_sec: (point_sec * 1000.0).round() / 1000.0,
        point_frame,
        is_last_frame,
        total_duration_sec: probe.duration_sec,
    })
}

/// Options for sequence rendering.
#[derive(Debug, Clone)]
pub struct RenderSequenceOptions {
    pub out_overrides: HashMap<String, f64>, // optional cut_id -> explicit trim_end_sec
    pub include_inserts: bool,
    pub allow_unshot: bool,
    pub width_override: Option<usize>,
    pub height_override: Option<usize>,
    pub fps_override: Option<usize>,
}

impl Default for RenderSequenceOptions {
    fn default() -> Self {
        Self {
            out_overrides: HashMap::new(),
            include_inserts: true,
            allow_unshot: false,
            width_override: None,
            height_override: None,
            fps_override: None,
        }
    }
}

/// Build the FFmpeg video filter chain for a single segment (pure helper, unit-tested).
pub fn build_segment_video_filter(
    idx: usize,
    trim_start_sec: f64,
    trim_end_sec: f64,
    trimmed: bool,
    fit_mode: &str,
    target_w: usize,
    target_h: usize,
    target_fps: usize,
) -> String {
    let v_trim = if trimmed {
        format!(
            "trim=start={:.4}:end={:.4},setpts=PTS-STARTPTS,",
            trim_start_sec, trim_end_sec
        )
    } else {
        "setpts=PTS-STARTPTS,".to_string()
    };
    let fit = if crate::store::normalize_fit_mode(fit_mode) == "crop" {
        format!(
            "scale={w}:{h}:force_original_aspect_ratio=increase,crop={w}:{h}",
            w = target_w,
            h = target_h
        )
    } else {
        format!(
            "scale={w}:{h}:force_original_aspect_ratio=decrease,pad={w}:{h}:(ow-iw)/2:(oh-ih)/2:color=black",
            w = target_w,
            h = target_h
        )
    };
    format!(
        "[{i}:v]{vt}{fit},setsar=1,fps={fps},format=yuv420p[v{i}]",
        i = idx,
        vt = v_trim,
        fit = fit,
        fps = target_fps
    )
}

pub enum CutVideoResolve<'a> {
    Found {
        take: &'a crate::store::TakeRecord,
        video_path: PathBuf,
        source_kind: &'static str,
        source_file: String,
    },
    Unselected,
    MissingTake(String),
    WrongCutTake {
        take_id: String,
        owner_cut_id: String,
    },
    MissingMasterFile {
        take_id: String,
        file_name: String,
    },
    MissingVideoFile {
        take_id: String,
    },
}

fn is_non_empty_file(p: &Path) -> bool {
    fs::metadata(p).map(|m| m.is_file() && m.len() > 0).unwrap_or(false)
}

/// Strictly resolve a cut's adopted take video (A01, A02, A03):
/// - Requires explicit `cut.active_take_id` (no silent fallback to unselected takes).
/// - Requires the take to belong to `cut.id` (`t.cut_id == cut.id`).
/// - Refuses silent downgrade when `video_master` is recorded on the take but missing on disk.
pub fn resolve_cut_video_for_sequence_strict<'a>(
    proj: &'a ProjectData,
    odir: &Path,
    cut: &crate::store::CutRecord,
) -> CutVideoResolve<'a> {
    let Some(ref aid) = cut.active_take_id else {
        return CutVideoResolve::Unselected;
    };
    let Some(take) = proj.takes.iter().find(|t| t.id == *aid && t.status == "done") else {
        return CutVideoResolve::MissingTake(aid.clone());
    };
    if take.cut_id != cut.id {
        return CutVideoResolve::WrongCutTake {
            take_id: take.id.clone(),
            owner_cut_id: take.cut_id.clone(),
        };
    }
    if let Some(ref mp) = take.video_master {
        let p = odir.join(mp);
        if is_non_empty_file(&p) {
            return CutVideoResolve::Found {
                take,
                video_path: p,
                source_kind: "master",
                source_file: mp.clone(),
            };
        }
        return CutVideoResolve::MissingMasterFile {
            take_id: take.id.clone(),
            file_name: mp.clone(),
        };
    }
    if let Some(ref pp) = take.video_preview {
        let p2 = odir.join(pp);
        if is_non_empty_file(&p2) {
            return CutVideoResolve::Found {
                take,
                video_path: p2,
                source_kind: "preview",
                source_file: pp.clone(),
            };
        }
    }
    CutVideoResolve::MissingVideoFile {
        take_id: take.id.clone(),
    }
}

struct OverviewCutVideo<'a> {
    take: &'a crate::store::TakeRecord,
    probe_path: PathBuf,
    preview_name: String,
    source_warning: Option<&'static str>,
}

/// Lenient resolver for Cut Editor UI / read-only overview:
/// - Honors explicit `cut.active_take_id` (accepting legacy empty `take.cut_id` as well as exact `cut.id`).
/// - Prefers browser-playable `video_preview` when present (falling back to `video_master`).
/// - Never hides a playable preview just because `video_master` is missing on disk; instead attaches
///   a non-blocking `source_warning` so UI preview & trim editing keep working.
/// Final rendering (`render_cut_sequence_core`) uses `resolve_cut_video_for_sequence_strict`.
fn resolve_cut_video_for_overview<'a>(
    proj: &'a ProjectData,
    odir: &Path,
    cut: &crate::store::CutRecord,
) -> Option<OverviewCutVideo<'a>> {
    let aid = cut.active_take_id.as_deref()?;
    let take = proj.takes.iter().find(|t| {
        t.id == aid
            && t.status == "done"
            && (t.cut_id.is_empty() || t.cut_id == cut.id)
    })?;
    let master_ok = take
        .video_master
        .as_ref()
        .filter(|mp| is_non_empty_file(&odir.join(mp)))
        .cloned();
    let preview_ok = take
        .video_preview
        .as_ref()
        .filter(|pp| is_non_empty_file(&odir.join(pp)))
        .cloned();

    match (master_ok, preview_ok) {
        (Some(mp), Some(pp)) => Some(OverviewCutVideo {
            take,
            probe_path: odir.join(&mp),
            preview_name: pp,
            source_warning: None,
        }),
        (Some(mp), None) => Some(OverviewCutVideo {
            take,
            probe_path: odir.join(&mp),
            preview_name: mp,
            source_warning: None,
        }),
        (None, Some(pp)) => Some(OverviewCutVideo {
            take,
            probe_path: odir.join(&pp),
            preview_name: pp,
            source_warning: if take.video_master.is_some() {
                Some("master_missing")
            } else {
                None
            },
        }),
        (None, None) => None,
    }
}

fn fallback_probe_from_take(take: &crate::store::TakeRecord, proj: &ProjectData) -> VideoProbe {
    let fps = if take.fps > 0 {
        take.fps as f64
    } else {
        proj.default_fps.max(1) as f64
    };
    let frames = if take.aligned_frames > 0 {
        take.aligned_frames
    } else {
        take.frames
    };
    let dur = if take.duration_sec > 0.0 && take.duration_sec.is_finite() {
        take.duration_sec
    } else if frames > 0 {
        frames as f64 / fps
    } else {
        5.0
    };
    VideoProbe {
        width: if take.width > 0 {
            take.width
        } else {
            proj.default_width.max(64)
        },
        height: if take.height > 0 {
            take.height
        } else {
            proj.default_height.max(64)
        },
        fps,
        duration_sec: dur,
        nb_frames: frames as u64,
        has_video: true,
        has_audio: take.audio_wav.is_some(),
        video_codec: String::new(),
        pix_fmt: String::new(),
    }
}

/// Build overview JSON of cuts (with probed video duration + auto-trim hint) and external inserts for sequence editing.
/// Read/UI path: resilient and non-blocking (never fails the modal on a single cut's probe/master issue).
pub fn build_sequence_edit_overview(
    cfg: &AppConfig,
    store: &ProjectStore,
    proj: &ProjectData,
) -> Result<JsonValue, String> {
    let odir = store.outputs_dir(&proj.id)?;
    let mut sorted_cuts = proj.cuts.clone();
    sorted_cuts.sort_by_key(|c| c.number);

    struct CutProbeRow {
        cut: crate::store::CutRecord,
        take_id: Option<String>,
        preview_file: Option<String>,
        probe: Option<VideoProbe>,
        probe_warning: Option<String>,
        source_warning: Option<&'static str>,
        link_source: Option<crate::store::CutLinkSource>,
        auto_trim_end_sec: Option<f64>,
    }

    let mut rows: Vec<CutProbeRow> = Vec::with_capacity(sorted_cuts.len());
    for cut in sorted_cuts {
        if let Some(ov_vid) = resolve_cut_video_for_overview(proj, &odir, &cut) {
            let link_source = ov_vid
                .take
                .link_source
                .clone()
                .or_else(|| cut.link_source.clone());
            // Read/UI path: never hide a playable video or fail HTTP 500 when ffprobe fails;
            // fall back to TakeRecord metadata and attach non-blocking `probe_warning`.
            let (probe, probe_warning) = match probe_video_overview_cached(cfg, &ov_vid.probe_path) {
                Ok(p) => (p, None),
                Err(err) => (fallback_probe_from_take(ov_vid.take, proj), Some(err)),
            };
            rows.push(CutProbeRow {
                cut,
                take_id: Some(ov_vid.take.id.clone()),
                preview_file: Some(ov_vid.preview_name),
                probe: Some(probe),
                probe_warning,
                source_warning: ov_vid.source_warning,
                link_source,
                auto_trim_end_sec: None,
            });
        } else {
            rows.push(CutProbeRow {
                cut,
                take_id: None,
                preview_file: None,
                probe: None,
                probe_warning: None,
                source_warning: None,
                link_source: None,
                auto_trim_end_sec: None,
            });
        }
    }

    // Compute auto_trim_end_sec across adopted cuts with video (matching render_cut_sequence logic)
    let adopted_video_indices: Vec<usize> = rows
        .iter()
        .enumerate()
        .filter(|(_, r)| r.cut.adopted && r.probe.is_some())
        .map(|(i, _)| i)
        .collect();
    for pair in adopted_video_indices.windows(2) {
        let prev_i = pair[0];
        let next_i = pair[1];
        if let Some(ref link) = rows[next_i].link_source {
            let prev_take_id = rows[prev_i].take_id.as_deref().unwrap_or("");
            let matches_prev =
                link.source_cut_id == rows[prev_i].cut.id || link.source_take_id == prev_take_id;
            if matches_prev && !link.is_last_frame && link.point_sec > 0.05 {
                if let Some(ref pr) = rows[prev_i].probe {
                    let capped = (link.point_sec.min(pr.duration_sec) * 100.0).round() / 100.0;
                    rows[prev_i].auto_trim_end_sec = Some(capped);
                }
            }
        }
    }

    let mut cuts_arr = Vec::with_capacity(rows.len());
    for r in rows {
        let edit = proj.sequence_edit.cut_edits.get(&r.cut.id);
        let mut cm = JsonValue::obj();
        cm.insert("cut_id".into(), JsonValue::Str(r.cut.id.clone()));
        cm.insert("cut_number".into(), JsonValue::Number(r.cut.number as f64));
        cm.insert("cut_name".into(), JsonValue::Str(r.cut.name.clone()));
        cm.insert("adopted".into(), JsonValue::Bool(r.cut.adopted));
        cm.insert("has_video".into(), JsonValue::Bool(r.probe.is_some()));
        cm.insert(
            "take_id".into(),
            r.take_id.map(JsonValue::Str).unwrap_or(JsonValue::Null),
        );
        cm.insert(
            "video_url".into(),
            r.preview_file
                .map(|f| JsonValue::Str(format!("/api/projects/{}/outputs/{}", proj.id, f)))
                .unwrap_or(JsonValue::Null),
        );
        if let Some(pr) = r.probe {
            cm.insert(
                "duration_sec".into(),
                JsonValue::Number((pr.duration_sec * 100.0).round() / 100.0),
            );
            cm.insert("width".into(), JsonValue::Number(pr.width as f64));
            cm.insert("height".into(), JsonValue::Number(pr.height as f64));
            cm.insert(
                "fps".into(),
                JsonValue::Number((pr.fps * 100.0).round() / 100.0),
            );
            cm.insert("has_audio".into(), JsonValue::Bool(pr.has_audio));
        } else {
            cm.insert("duration_sec".into(), JsonValue::Null);
            cm.insert("width".into(), JsonValue::Null);
            cm.insert("height".into(), JsonValue::Null);
            cm.insert("fps".into(), JsonValue::Null);
            cm.insert("has_audio".into(), JsonValue::Null);
        }
        cm.insert(
            "auto_trim_end_sec".into(),
            r.auto_trim_end_sec
                .map(JsonValue::Number)
                .unwrap_or(JsonValue::Null),
        );
        cm.insert(
            "trim_start_sec".into(),
            edit.and_then(|e| e.trim_start_sec)
                .map(JsonValue::Number)
                .unwrap_or(JsonValue::Null),
        );
        cm.insert(
            "trim_end_sec".into(),
            edit.and_then(|e| e.trim_end_sec)
                .map(JsonValue::Number)
                .unwrap_or(JsonValue::Null),
        );
        cm.insert(
            "fit_mode".into(),
            JsonValue::Str(
                edit.map(|e| crate::store::normalize_fit_mode(&e.fit_mode))
                    .unwrap_or_else(|| "pad".to_string()),
            ),
        );
        if let Some(pwarn) = r.probe_warning {
            cm.insert("probe_warning".into(), JsonValue::Str(pwarn));
        }
        if let Some(swarn) = r.source_warning {
            cm.insert("source_warning".into(), JsonValue::Str(swarn.to_string()));
        }
        cuts_arr.push(JsonValue::from_obj(cm));
    }

    let mut inserts_arr = Vec::with_capacity(proj.sequence_edit.inserts.len());
    for ins in &proj.sequence_edit.inserts {
        let mut im = match ins.to_json() {
            JsonValue::Object(map) => map,
            _ => JsonValue::obj(),
        };
        if let Ok((apath, ameta)) = store.asset_file_path(proj, &ins.asset_id) {
            let exists = apath.is_file();
            im.insert("orig_name".into(), JsonValue::Str(ameta.orig_name));
            im.insert("exists".into(), JsonValue::Bool(exists));
            im.insert(
                "video_url".into(),
                JsonValue::Str(format!("/api/projects/{}/assets/{}", proj.id, ins.asset_id)),
            );
            if exists {
                match probe_video_overview_cached(cfg, &apath) {
                    Ok(pr) => {
                        im.insert(
                            "duration_sec".into(),
                            JsonValue::Number((pr.duration_sec * 100.0).round() / 100.0),
                        );
                        im.insert("width".into(), JsonValue::Number(pr.width as f64));
                        im.insert("height".into(), JsonValue::Number(pr.height as f64));
                        im.insert(
                            "fps".into(),
                            JsonValue::Number((pr.fps * 100.0).round() / 100.0),
                        );
                        im.insert("has_audio".into(), JsonValue::Bool(pr.has_audio));
                    }
                    Err(err) => {
                        im.insert("duration_sec".into(), JsonValue::Null);
                        im.insert("probe_warning".into(), JsonValue::Str(err));
                    }
                }
            } else {
                im.insert("duration_sec".into(), JsonValue::Null);
            }
        } else {
            im.insert("orig_name".into(), JsonValue::Str(String::new()));
            im.insert("exists".into(), JsonValue::Bool(false));
            im.insert("video_url".into(), JsonValue::Null);
            im.insert("duration_sec".into(), JsonValue::Null);
        }
        inserts_arr.push(JsonValue::from_obj(im));
    }

    let mut out = JsonValue::obj();
    out.insert("project_id".into(), JsonValue::Str(proj.id.clone()));
    out.insert(
        "render_width".into(),
        proj.render_width
            .map(|v| JsonValue::Number(v as f64))
            .unwrap_or(JsonValue::Null),
    );
    out.insert(
        "render_height".into(),
        proj.render_height
            .map(|v| JsonValue::Number(v as f64))
            .unwrap_or(JsonValue::Null),
    );
    out.insert(
        "render_fps".into(),
        proj.render_fps
            .map(|v| JsonValue::Number(v as f64))
            .unwrap_or(JsonValue::Null),
    );
    out.insert("default_width".into(), JsonValue::Number(proj.default_width as f64));
    out.insert("default_height".into(), JsonValue::Number(proj.default_height as f64));
    out.insert("default_fps".into(), JsonValue::Number(proj.default_fps as f64));
    out.insert("cuts".into(), JsonValue::Array(cuts_arr));
    out.insert("inserts".into(), JsonValue::Array(inserts_arr));
    Ok(JsonValue::from_obj(out))
}

/// Render a seamless stitched video from cuts in `[start_cut..=end_cut]` plus configured external inserts.
/// Honors persisted cut trims, fit_mode (`pad`/`crop`), project render size/FPS, and link auto-trim.
#[allow(dead_code)]
pub fn render_cut_sequence(
    cfg: &AppConfig,
    store: &ProjectStore,
    proj: &mut ProjectData,
    start_cut: i32,
    end_cut: i32,
    render_name: &str,
    opts: &RenderSequenceOptions,
) -> Result<RenderRecord, String> {
    render_cut_sequence_core(cfg, store, proj, start_cut, end_cut, render_name, opts, true)
}

/// A14: Execute sequence rendering WITHOUT holding the global ProjectStore mutex during
/// ffprobe/ffmpeg so concurrent GPU jobs on other projects never block on sequence encoding.
pub fn render_cut_sequence_unlocked(
    cfg: &AppConfig,
    store_lock: &std::sync::Arc<std::sync::Mutex<ProjectStore>>,
    project_id: &str,
    start_cut: i32,
    end_cut: i32,
    render_name: &str,
    opts: &RenderSequenceOptions,
) -> Result<RenderRecord, String> {
    let (mut snapshot_proj, store_handle, rdir) = {
        let st = store_lock.lock().unwrap();
        let proj = st.load_project(project_id)?;
        let rdir = st.renders_dir(&proj.id)?;
        let store_handle = ProjectStore::new(&cfg.data_dir)?;
        (proj, store_handle, rdir)
    };
    let rec = render_cut_sequence_core(
        cfg,
        &store_handle,
        &mut snapshot_proj,
        start_cut,
        end_cut,
        render_name,
        opts,
        false,
    )?;
    let out_mp4 = rdir.join(&rec.file_name);
    let st = store_lock.lock().unwrap();
    let mut latest_proj = match st.load_project(project_id) {
        Ok(p) => p,
        Err(e) => {
            let _ = fs::remove_file(&out_mp4);
            return Err(e);
        }
    };
    latest_proj.renders.push(rec.clone());
    latest_proj.touch_project(now_unix_secs());
    if let Err(e) = st.save_project(&latest_proj) {
        let _ = fs::remove_file(&out_mp4);
        return Err(e);
    }
    Ok(rec)
}

#[allow(clippy::too_many_arguments)]
fn render_cut_sequence_core(
    cfg: &AppConfig,
    store: &ProjectStore,
    proj: &mut ProjectData,
    start_cut: i32,
    end_cut: i32,
    render_name: &str,
    opts: &RenderSequenceOptions,
    persist_to_project: bool,
) -> Result<RenderRecord, String> {
    let (lo, hi) = if start_cut <= end_cut {
        (start_cut, end_cut)
    } else {
        (end_cut, start_cut)
    };

    // Collect cuts in range, sorted ascending by cut.number (gapped numbers naturally skipped!)
    let mut selected_cuts: Vec<_> = proj
        .cuts
        .iter()
        .filter(|c| c.number >= lo && c.number <= hi && c.adopted)
        .cloned()
        .collect();
    selected_cuts.sort_by_key(|c| c.number);

    let odir = store.outputs_dir(&proj.id)?;

    struct CutSegInfo {
        cut_id: String,
        cut_number: i32,
        cut_name: String,
        take_id: String,
        source_kind: &'static str,
        source_file: String,
        video_path: PathBuf,
        probe: VideoProbe,
        trim_start_sec: Option<f64>,
        trim_end_sec: Option<f64>,
        fit_mode: String,
        link_source: Option<crate::store::CutLinkSource>,
    }

    let mut cut_segs: Vec<CutSegInfo> = Vec::new();
    for cut in selected_cuts {
        let (take, vpath, source_kind, source_file) =
            match resolve_cut_video_for_sequence_strict(proj, &odir, &cut) {
                CutVideoResolve::Found {
                    take,
                    video_path,
                    source_kind,
                    source_file,
                    ..
                } => (take, video_path, source_kind, source_file),
                CutVideoResolve::Unselected => {
                    if opts.allow_unshot {
                        continue;
                    }
                    return Err(format!(
                        "Cut #{} ({}) は採用チェック ON ですが採用動画が未選択です。採用動画を選択するか、このカットの採用チェックを外してください。",
                        cut.number, cut.name
                    ));
                }
                CutVideoResolve::MissingTake(aid) => {
                    return Err(format!(
                        "Cut #{} ({}) の採用テイク '{}' が見つかりません（完了済みテイクではありません）。",
                        cut.number, cut.name, aid
                    ));
                }
                CutVideoResolve::WrongCutTake {
                    take_id,
                    owner_cut_id,
                } => {
                    return Err(format!(
                        "Cut #{} ({}) の採用テイク '{}' は別カット (cut_id={}) に属しているため連結できません。",
                        cut.number, cut.name, take_id, owner_cut_id
                    ));
                }
                CutVideoResolve::MissingMasterFile { take_id, file_name } => {
                    return Err(format!(
                        "Cut #{} ({}) の採用テイク '{}' の原本動画ファイル '{}' が欠損しています（プレビューへの無断降格を防止しました）。",
                        cut.number, cut.name, take_id, file_name
                    ));
                }
                CutVideoResolve::MissingVideoFile { take_id } => {
                    return Err(format!(
                        "Cut #{} ({}) の採用テイク '{}' の動画ファイルがディスク上に見つかりません。",
                        cut.number, cut.name, take_id
                    ));
                }
            };
        let probe = probe_video_strict(cfg, &vpath)?;
        let link_source = take.link_source.clone().or_else(|| cut.link_source.clone());
        let saved_edit = proj.sequence_edit.cut_edits.get(&cut.id);
        let trim_start_sec = saved_edit.and_then(|e| e.trim_start_sec);
        let trim_end_sec = opts
            .out_overrides
            .get(&cut.id)
            .copied()
            .or_else(|| saved_edit.and_then(|e| e.trim_end_sec));
        let fit_mode = saved_edit
            .map(|e| crate::store::normalize_fit_mode(&e.fit_mode))
            .unwrap_or_else(|| "pad".to_string());
        cut_segs.push(CutSegInfo {
            cut_id: cut.id.clone(),
            cut_number: cut.number,
            cut_name: cut.name.clone(),
            take_id: take.id.clone(),
            source_kind,
            source_file,
            video_path: vpath,
            probe,
            trim_start_sec,
            trim_end_sec,
            fit_mode,
            link_source,
        });
    }

    // Auto-trim cut[i] if cut[i+1] was started from a mid-point of cut[i] and no explicit trim_end was set.
    for i in 0..cut_segs.len().saturating_sub(1) {
        if cut_segs[i].trim_end_sec.is_some() {
            continue;
        }
        if let Some(ref link) = cut_segs[i + 1].link_source {
            let matches_prev = link.source_cut_id == cut_segs[i].cut_id
                || link.source_take_id == cut_segs[i].take_id;
            if matches_prev && !link.is_last_frame && link.point_sec > 0.05 {
                let capped = link.point_sec.min(cut_segs[i].probe.duration_sec);
                cut_segs[i].trim_end_sec = Some(capped);
            }
        }
    }

    enum TimelineSegKind {
        Cut {
            cut_id: String,
            cut_number: i32,
            cut_name: String,
            take_id: String,
            source_kind: &'static str,
            source_file: String,
        },
        Insert {
            insert_id: String,
            name: String,
            asset_id: String,
            position: String,
        },
    }

    struct TimelineSeg {
        kind: TimelineSegKind,
        label: String,
        video_path: PathBuf,
        probe: VideoProbe,
        trim_start_sec: Option<f64>,
        trim_end_sec: Option<f64>,
        fit_mode: String,
    }

    let resolve_insert_seg = |ins: &crate::store::SequenceInsertClip| -> Result<TimelineSeg, String> {
        let (apath, ameta) = store.asset_file_path(proj, &ins.asset_id)?;
        if !apath.is_file() {
            return Err(format!(
                "差し込み動画「{}」のファイルが見つかりません (asset_id={})",
                if ins.name.is_empty() { &ameta.orig_name } else { &ins.name },
                ins.asset_id
            ));
        }
        let probe = probe_video_strict(cfg, &apath)?;
        let disp_name = if ins.name.trim().is_empty() {
            ameta.orig_name.clone()
        } else {
            ins.name.clone()
        };
        Ok(TimelineSeg {
            kind: TimelineSegKind::Insert {
                insert_id: ins.id.clone(),
                name: disp_name.clone(),
                asset_id: ins.asset_id.clone(),
                position: ins.position.clone(),
            },
            label: format!("外部動画「{}」", disp_name),
            video_path: apath,
            probe,
            trim_start_sec: ins.trim_start_sec,
            trim_end_sec: ins.trim_end_sec,
            fit_mode: crate::store::normalize_fit_mode(&ins.fit_mode),
        })
    };

    let mut timeline: Vec<TimelineSeg> = Vec::new();
    let enabled_inserts: Vec<(usize, &crate::store::SequenceInsertClip)> = if opts.include_inserts {
        proj.sequence_edit
            .inserts
            .iter()
            .enumerate()
            .filter(|(_, ins)| ins.enabled)
            .collect()
    } else {
        Vec::new()
    };

    // 1. Opening inserts
    let mut openings: Vec<_> = enabled_inserts
        .iter()
        .filter(|(_, ins)| ins.position == "opening")
        .copied()
        .collect();
    openings.sort_by_key(|(idx, ins)| (ins.order, *idx));
    for (_, ins) in openings {
        timeline.push(resolve_insert_seg(ins)?);
    }

    // 2. Cuts interleaved with after_cut inserts
    for cseg in cut_segs {
        let cid = cseg.cut_id.clone();
        let cnum = cseg.cut_number;
        let label = if cseg.cut_name.trim().is_empty() {
            format!("Cut {}", cseg.cut_number)
        } else {
            format!("Cut {} ({})", cseg.cut_number, cseg.cut_name)
        };
        timeline.push(TimelineSeg {
            kind: TimelineSegKind::Cut {
                cut_id: cseg.cut_id,
                cut_number: cseg.cut_number,
                cut_name: cseg.cut_name,
                take_id: cseg.take_id,
                source_kind: cseg.source_kind,
                source_file: cseg.source_file,
            },
            label,
            video_path: cseg.video_path,
            probe: cseg.probe,
            trim_start_sec: cseg.trim_start_sec,
            trim_end_sec: cseg.trim_end_sec,
            fit_mode: cseg.fit_mode,
        });

        // A02: When after_cut_id is set, match strictly by cut_id (never fall back to a
        // recreated cut sharing the deleted cut's number).
        let mut afters: Vec<_> = enabled_inserts
            .iter()
            .filter(|(_, ins)| {
                if ins.position != "after_cut" {
                    return false;
                }
                if let Some(ref acid) = ins.after_cut_id.as_deref().filter(|s| !s.is_empty()) {
                    return *acid == cid.as_str();
                }
                ins.after_cut_number == Some(cnum)
            })
            .copied()
            .collect();
        afters.sort_by_key(|(idx, ins)| (ins.order, *idx));
        for (_, ins) in afters {
            timeline.push(resolve_insert_seg(ins)?);
        }
    }

    // 3. Ending inserts
    let mut endings: Vec<_> = enabled_inserts
        .iter()
        .filter(|(_, ins)| ins.position == "ending")
        .copied()
        .collect();
    endings.sort_by_key(|(idx, ins)| (ins.order, *idx));
    for (_, ins) in endings {
        timeline.push(resolve_insert_seg(ins)?);
    }

    if timeline.is_empty() {
        return Err(format!(
            "カット番号 {}〜{} の範囲に採用済み（採用チェックON）の生成済み動画および有効な外部動画が見つかりません。",
            lo, hi
        ));
    }

    // Resolve output resolution & FPS: request override -> project render settings -> first clip fallback
    let target_w = crate::store::normalize_render_dim(
        opts.width_override
            .or(proj.render_width)
            .unwrap_or(timeline[0].probe.width),
    );
    let target_h = crate::store::normalize_render_dim(
        opts.height_override
            .or(proj.render_height)
            .unwrap_or(timeline[0].probe.height),
    );
    let target_fps = opts
        .fps_override
        .or(proj.render_fps)
        .unwrap_or_else(|| timeline[0].probe.fps.round().max(1.0) as usize)
        .clamp(1, 120);

    let render_id = make_unique_id("render");
    let file_name = format!("{}.mp4", render_id);
    let rdir = store.renders_dir(&proj.id)?;
    fs::create_dir_all(&rdir).map_err(|e| format!("mkdir renders: {}", e))?;
    let tmp_mp4 = rdir.join(format!("{}.tmp.mp4", render_id));
    let out_mp4 = rdir.join(&file_name);

    let mut cmd = Command::new(&cfg.ffmpeg_exe);
    cmd.args(["-y", "-v", "error"]);
    for seg in &timeline {
        cmd.arg("-i").arg(&seg.video_path);
    }

    let mut filters = Vec::new();
    let mut concat_inputs = String::new();
    let mut seg_json_arr = Vec::new();

    for (idx, seg) in timeline.iter().enumerate() {
        let src_dur = seg.probe.duration_sec.max(0.05);
        let start = seg.trim_start_sec.unwrap_or(0.0).max(0.0);
        let end = seg.trim_end_sec.unwrap_or(src_dur).min(src_dur);
        if start >= src_dur - 0.05 {
            return Err(format!(
                "{} の開始時間 ({:.2}秒) が動画の長さ ({:.2}秒) を超えています。",
                seg.label, start, src_dur
            ));
        }
        if end <= start + 0.05 {
            return Err(format!(
                "{} の終了時間 ({:.2}秒) は開始時間 ({:.2}秒) より大きくしてください。",
                seg.label, end, start
            ));
        }
        let use_dur = (end - start).max(0.05);
        let trimmed = start > 0.001
            || end < src_dur - 0.001
            || seg.trim_start_sec.is_some()
            || seg.trim_end_sec.is_some();

        filters.push(build_segment_video_filter(
            idx,
            start,
            end,
            trimmed,
            &seg.fit_mode,
            target_w,
            target_h,
            target_fps,
        ));

        if seg.probe.has_audio {
            let a_trim = if trimmed {
                format!("atrim=start={:.4}:end={:.4},asetpts=PTS-STARTPTS,", start, end)
            } else {
                "asetpts=PTS-STARTPTS,".to_string()
            };
            filters.push(format!(
                "[{i}:a]{at}aresample=48000,aformat=channel_layouts=stereo[a{i}]",
                i = idx,
                at = a_trim
            ));
        } else {
            filters.push(format!(
                "anullsrc=r=48000:cl=stereo,atrim=0:{dur:.4},asetpts=PTS-STARTPTS[a{i}]",
                dur = use_dur,
                i = idx
            ));
        }
        concat_inputs.push_str(&format!("[v{i}][a{i}]", i = idx));

        let mut sm = JsonValue::obj();
        match &seg.kind {
            TimelineSegKind::Cut {
                cut_id,
                cut_number,
                cut_name,
                take_id,
                source_kind,
                source_file,
            } => {
                sm.insert("kind".into(), JsonValue::Str("cut".into()));
                sm.insert("cut_id".into(), JsonValue::Str(cut_id.clone()));
                sm.insert("cut_number".into(), JsonValue::Number(*cut_number as f64));
                sm.insert("cut_name".into(), JsonValue::Str(cut_name.clone()));
                sm.insert("take_id".into(), JsonValue::Str(take_id.clone()));
                sm.insert("source_kind".into(), JsonValue::Str((*source_kind).into()));
                sm.insert("source_file".into(), JsonValue::Str(source_file.clone()));
            }
            TimelineSegKind::Insert {
                insert_id,
                name,
                asset_id,
                position,
            } => {
                sm.insert("kind".into(), JsonValue::Str("insert".into()));
                sm.insert("insert_id".into(), JsonValue::Str(insert_id.clone()));
                sm.insert("name".into(), JsonValue::Str(name.clone()));
                sm.insert("asset_id".into(), JsonValue::Str(asset_id.clone()));
                sm.insert("position".into(), JsonValue::Str(position.clone()));
            }
        }
        sm.insert(
            "fit_mode".into(),
            JsonValue::Str(crate::store::normalize_fit_mode(&seg.fit_mode)),
        );
        sm.insert(
            "trim_start_sec".into(),
            JsonValue::Number((start * 100.0).round() / 100.0),
        );
        sm.insert(
            "trim_end_sec".into(),
            JsonValue::Number((end * 100.0).round() / 100.0),
        );
        sm.insert(
            "source_duration_sec".into(),
            JsonValue::Number((src_dur * 100.0).round() / 100.0),
        );
        sm.insert(
            "used_duration_sec".into(),
            JsonValue::Number((use_dur * 100.0).round() / 100.0),
        );
        sm.insert("trimmed".into(), JsonValue::Bool(trimmed));
        seg_json_arr.push(JsonValue::from_obj(sm));
    }

    filters.push(format!(
        "{}concat=n={}:v=1:a=1[vout][aout]",
        concat_inputs,
        timeline.len()
    ));
    let filter_complex = filters.join(";");

    let out = cmd
        .args([
            "-filter_complex",
            &filter_complex,
            "-map",
            "[vout]",
            "-map",
            "[aout]",
            "-c:v",
            "libx264",
            "-preset",
            "fast",
            "-crf",
            "16",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
            "-b:a",
            "192k",
            "-movflags",
            "+faststart",
        ])
        .arg(&tmp_mp4)
        .output()
        .map_err(|e| {
            let _ = fs::remove_file(&tmp_mp4);
            format!("ffmpeg concat 起動失敗: {}", e)
        })?;

    if !out.status.success() || !is_non_empty_file(&tmp_mp4) {
        let _ = fs::remove_file(&tmp_mp4);
        return Err(format!(
            "連続レンダリング失敗: {}",
            String::from_utf8_lossy(&out.stderr)
        ));
    }
    if let Err(e) = fs::rename(&tmp_mp4, &out_mp4) {
        let _ = fs::remove_file(&tmp_mp4);
        return Err(format!("レンダリング結果の確定移動に失敗: {}", e));
    }

    // A13: Use strictly probed actual output duration (never mask truncated renders via .max(total_dur))
    let final_probe = probe_video_strict(cfg, &out_mp4).map_err(|e| {
        let _ = fs::remove_file(&out_mp4);
        format!("出力動画の検証失敗: {}", e)
    })?;
    let now_ren = now_unix_secs();
    let rec = RenderRecord {
        id: render_id,
        name: if render_name.trim().is_empty() {
            format!("Cut {} 〜 Cut {}", lo, hi)
        } else {
            render_name.trim().to_string()
        },
        created_at: now_ren,
        start_cut: lo,
        end_cut: hi,
        file_name,
        duration_sec: (final_probe.duration_sec * 100.0).round() / 100.0,
        width: Some(target_w),
        height: Some(target_h),
        fps: Some(target_fps),
        segments: JsonValue::Array(seg_json_arr),
    };
    if persist_to_project {
        proj.renders.push(rec.clone());
        proj.touch_project(now_ren);
        if let Err(e) = store.save_project(proj) {
            proj.renders.pop();
            let _ = fs::remove_file(&out_mp4);
            return Err(e);
        }
    }
    Ok(rec)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::store::{CutRecord, ProjectStore, TakeRecord};

    #[test]
    fn parse_ffprobe_captures_codec_name_before_codec_type() {
        let sample = "\
[STREAM]
codec_name=h264
codec_type=video
width=1280
height=704
pix_fmt=yuv420p
r_frame_rate=24/1
duration=5.041667
nb_frames=121
[/STREAM]
[STREAM]
codec_name=aac
codec_type=audio
r_frame_rate=0/0
duration=5.041667
nb_frames=158
[/STREAM]
[FORMAT]
duration=5.041667
[/FORMAT]
";
        let pr = parse_ffprobe_output(sample, Path::new("sample.mp4")).expect("parse ok");
        assert!(pr.has_video);
        assert!(pr.has_audio);
        assert_eq!(pr.video_codec, "h264");
        assert_eq!(pr.pix_fmt, "yuv420p");
        assert_eq!(pr.width, 1280);
        assert_eq!(pr.height, 704);
        assert!((pr.fps - 24.0).abs() < 0.01);
        assert!((pr.duration_sec - 5.041667).abs() < 0.001);
        assert_eq!(pr.nb_frames, 121);
    }

    #[test]
    fn sequence_edit_overview_stays_playable_on_probe_failure_and_missing_master() {
        let tmp = std::env::temp_dir().join(format!(
            "h3_seq_ov_test_{}_{}",
            std::process::id(),
            now_unix_secs()
        ));
        let _ = fs::remove_dir_all(&tmp);
        fs::create_dir_all(&tmp).unwrap();
        let store = ProjectStore::new(&tmp).unwrap();
        let mut proj = store.create_project("SeqOverviewTest", 1280, 704, 24).unwrap();
        let now = now_unix_secs();
        let mut c1 = CutRecord::new("cut_unprobed_1".into(), 1, "UnprobedCut".into(), now);
        let mut c2 = CutRecord::new("cut_preview_only_2".into(), 2, "PreviewOnlyCut".into(), now);
        let c3 = CutRecord::new("cut_empty_3".into(), 3, "EmptyCut".into(), now);
        let odir = store.outputs_dir(&proj.id).unwrap();
        fs::create_dir_all(&odir).unwrap();

        // Cut 1: non-empty file where ffprobe fails -> overview MUST still keep has_video=true with fallback metadata + probe_warning
        let bad_mp4 = odir.join("unprobed_master.mp4");
        fs::write(&bad_mp4, b"not a real mp4 file").unwrap();
        let tid1 = "take_unprobed_1".to_string();
        c1.active_take_id = Some(tid1.clone());

        // Cut 2: video_master missing on disk, but video_preview exists -> overview MUST stay playable with source_warning="master_missing",
        // while strict render resolution still rejects MissingMasterFile!
        let prev_mp4 = odir.join("only_preview.mp4");
        fs::write(&prev_mp4, b"preview bytes").unwrap();
        let tid2 = "take_preview_only_2".to_string();
        c2.active_take_id = Some(tid2.clone());

        proj.cuts = vec![c1.clone(), c2.clone(), c3];

        let mut tm1 = JsonValue::obj();
        tm1.insert("id".into(), JsonValue::Str(tid1));
        tm1.insert("cut_id".into(), JsonValue::Str(c1.id.clone()));
        tm1.insert("cut_number".into(), JsonValue::Number(1.0));
        tm1.insert("cut_name".into(), JsonValue::Str("UnprobedCut".into()));
        tm1.insert("status".into(), JsonValue::Str("done".into()));
        tm1.insert("width".into(), JsonValue::Number(1280.0));
        tm1.insert("height".into(), JsonValue::Number(704.0));
        tm1.insert("fps".into(), JsonValue::Number(24.0));
        tm1.insert("aligned_frames".into(), JsonValue::Number(120.0));
        tm1.insert("video_master".into(), JsonValue::Str("unprobed_master.mp4".into()));
        proj.takes.push(TakeRecord::from_json(&JsonValue::from_obj(tm1)).unwrap());

        let mut tm2 = JsonValue::obj();
        tm2.insert("id".into(), JsonValue::Str(tid2));
        tm2.insert("cut_id".into(), JsonValue::Str(c2.id.clone()));
        tm2.insert("cut_number".into(), JsonValue::Number(2.0));
        tm2.insert("cut_name".into(), JsonValue::Str("PreviewOnlyCut".into()));
        tm2.insert("status".into(), JsonValue::Str("done".into()));
        tm2.insert("width".into(), JsonValue::Number(1280.0));
        tm2.insert("height".into(), JsonValue::Number(704.0));
        tm2.insert("fps".into(), JsonValue::Number(24.0));
        tm2.insert("duration_sec".into(), JsonValue::Number(4.5));
        tm2.insert("video_master".into(), JsonValue::Str("missing_master.mp4".into()));
        tm2.insert("video_preview".into(), JsonValue::Str("only_preview.mp4".into()));
        proj.takes.push(TakeRecord::from_json(&JsonValue::from_obj(tm2)).unwrap());

        let mut cfg = AppConfig::load();
        cfg.data_dir = tmp.clone();
        let ov = build_sequence_edit_overview(&cfg, &store, &proj)
            .expect("overview must succeed resiliently for UI");
        let cuts = ov.get("cuts").and_then(JsonValue::as_array).unwrap();
        assert_eq!(cuts.len(), 3);

        // Cut 1: still playable with fallback duration from aligned_frames/fps (120/24 = 5.0s)
        assert_eq!(cuts[0].get_bool("has_video"), Some(true));
        assert!(cuts[0].get_str("video_url").is_some());
        assert_eq!(cuts[0].get_f64("duration_sec"), Some(5.0));
        assert!(cuts[0].get_str("probe_warning").is_some());

        // Cut 2: still playable using preview_url + source_warning="master_missing"
        assert_eq!(cuts[1].get_bool("has_video"), Some(true));
        assert!(cuts[1].get_str("video_url").unwrap().ends_with("/only_preview.mp4"));
        assert_eq!(cuts[1].get_str("source_warning"), Some("master_missing"));
        // Strict render path MUST still reject missing master!
        assert!(matches!(
            resolve_cut_video_for_sequence_strict(&proj, &odir, &proj.cuts[1]),
            CutVideoResolve::MissingMasterFile { .. }
        ));

        // Cut 3: genuinely empty cut
        assert_eq!(cuts[2].get_bool("has_video"), Some(false));
        assert!(cuts[2].get_str("probe_warning").is_none());

        let _ = fs::remove_dir_all(&tmp);
    }
}
