//! Headless video & GIF export (`kukuri video`).
//!
//! Renders frames on the GPU offscreen renderer (with CPU fallback) and encodes:
//! - `.gif` natively via `image::codecs::gif` (no external tools required),
//! - PNG frame sequences into a directory (`--frames` or directory output),
//! - `.mp4` (H.264 yuv420p), `.webm` (VP9 with optional alpha), and `.mov`
//!   (lossless PNG-in-MOV with alpha) by streaming raw RGBA into `ffmpeg`.

use std::collections::BTreeMap;
use std::io::{BufWriter, Read, Write};
use std::path::{Path, PathBuf};
use std::process::{Child, ChildStdin, Command, Stdio};

use ayatsuri_core::{Puppet, anim};
use ayatsuri_format::{Animation, CurveTarget};
use serde::Deserialize;

use crate::doc::Doc;
use crate::render::{
    Bg, GpuOffscreen, ViewRect, apply_bg, apply_pose_spec, composite_over_bg_image, compute_view,
    draw_frame, load_bg_image_fitted, resolve_filter,
};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum VideoFormat {
    Mp4,
    Webm,
    Mov,
    Gif,
    PngSeq,
}

impl VideoFormat {
    pub fn infer(path: &Path, frames_dir: bool) -> Result<Self, String> {
        if frames_dir {
            return Ok(Self::PngSeq);
        }
        match path.extension().and_then(|e| e.to_str()).map(str::to_ascii_lowercase).as_deref() {
            Some("mp4" | "m4v") => Ok(Self::Mp4),
            Some("webm") => Ok(Self::Webm),
            Some("mov") => Ok(Self::Mov),
            Some("gif") => Ok(Self::Gif),
            None => Ok(Self::PngSeq),
            Some(other) => Err(format!(
                "unsupported video extension '.{other}' (use .mp4, .webm, .mov, .gif, or a directory)"
            )),
        }
    }

    pub fn default_bg(self) -> Bg {
        match self {
            Self::Mp4 => Bg::Color([255, 255, 255, 255]),
            Self::Webm | Self::Mov | Self::Gif | Self::PngSeq => Bg::Transparent,
        }
    }
}

#[derive(Debug, Clone, Deserialize)]
pub struct ScriptTimeline {
    #[serde(default)]
    pub duration: Option<f32>,
    #[serde(default)]
    pub fps: Option<u32>,
    #[serde(default = "default_interp")]
    pub interp: String,
    #[serde(default)]
    pub bg_image: Option<String>,
    pub keyframes: Vec<ScriptKey>,
}

fn default_interp() -> String {
    "smooth".into()
}

#[derive(Debug, Clone, Copy, Deserialize)]
pub struct CameraKey {
    #[serde(default)]
    pub zoom: Option<f32>,
    #[serde(default)]
    pub cx: Option<f32>,
    #[serde(default)]
    pub cy: Option<f32>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct ScriptKey {
    pub t: f32,
    #[serde(default)]
    pub params: BTreeMap<String, f32>,
    #[serde(default)]
    pub parts: BTreeMap<String, f32>,
    #[serde(default)]
    pub expr: Option<String>,
    #[serde(default)]
    pub camera: Option<CameraKey>,
}

pub enum MotionSource {
    /// Automatic: first embedded animation if present, else gentle showcase sweep.
    Auto,
    /// Named animation scene stored inside the `.aom` / loaded bundle.
    Anim(String),
    /// External `.motion3.json` file.
    MotionFile(PathBuf),
    /// Agent-authored JSON keyframe timeline.
    Script(ScriptTimeline),
    /// Inline semicolon-separated poses smoothly interpolated across duration.
    Poses(Vec<String>),
}

pub struct VideoOpts {
    pub out: PathBuf,
    pub frames_dir: bool,
    pub width: u32,
    pub fps: Option<u32>,
    pub duration: Option<f32>,
    pub params: Vec<(String, f32)>,
    pub expr: Option<String>,
    pub part: Option<String>,
    pub mesh: Option<String>,
    pub crop: bool,
    pub bg: Option<Bg>,
    pub bg_image: Option<PathBuf>,
    pub aa: usize,
    pub cpu: bool,
    pub audio: Option<PathBuf>,
    pub ffmpeg: Option<PathBuf>,
    pub source: MotionSource,
}

impl Default for VideoOpts {
    fn default() -> Self {
        Self {
            out: PathBuf::from("video.mp4"),
            frames_dir: false,
            width: 512,
            fps: None,
            duration: None,
            params: Vec::new(),
            expr: None,
            part: None,
            mesh: None,
            crop: false,
            bg: None,
            bg_image: None,
            aa: 2,
            cpu: false,
            audio: None,
            ffmpeg: None,
            source: MotionSource::Auto,
        }
    }
}

pub struct VideoResult {
    pub out: PathBuf,
    pub width: u32,
    pub height: u32,
    pub fps: u32,
    pub frames: u32,
    pub duration: f32,
    pub backend: &'static str,
}

#[derive(Clone, Copy)]
struct CamState {
    zoom: f32,
    cx: f32,
    cy: f32,
}

impl Default for CamState {
    fn default() -> Self {
        Self { zoom: 1.0, cx: 0.5, cy: 0.5 }
    }
}

enum Timeline {
    Anim(Animation),
    Keys {
        keys: Vec<(f32, Vec<f32>)>,
        part_keys: Vec<(f32, Vec<(usize, f32)>)>,
        cam_keys: Vec<(f32, CamState)>,
        interp: InterpMode,
    },
    Showcase,
}

#[derive(Clone, Copy)]
enum InterpMode {
    Smooth,
    Linear,
    Step,
}

impl InterpMode {
    fn parse(s: &str) -> Self {
        match s.trim().to_ascii_lowercase().as_str() {
            "linear" => Self::Linear,
            "step" | "stepped" => Self::Step,
            _ => Self::Smooth,
        }
    }
}

pub fn render_video(doc: &Doc, opts: &VideoOpts) -> Result<VideoResult, String> {
    let fmt = VideoFormat::infer(&opts.out, opts.frames_dir)?;
    let bg = opts.bg.unwrap_or_else(|| fmt.default_bg());
    let textures = doc.decode_textures()?;
    let keep = resolve_filter(doc, opts.part.as_deref(), opts.mesh.as_deref())?;

    let (timeline, default_dur, default_fps) = build_timeline(doc, opts)?;
    let fps = opts.fps.unwrap_or(default_fps).clamp(1, 120);
    let duration = opts.duration.unwrap_or(default_dur).clamp(0.05, 600.0);
    let total_frames = ((duration * fps as f32).round() as u32).max(1);
    let dt = 1.0 / fps as f32;

    let mut puppet = doc.puppet();
    let mut gpu = if opts.cpu { None } else { GpuOffscreen::new(textures.clone()) };
    let backend = if gpu.is_some() { "gpu" } else { "cpu" };

    // Determine stable base viewport rect from default/first frame so output dimensions stay constant.
    apply_frame_state(doc, &mut puppet, &timeline, opts, 0.0, duration, 0.0)?;
    let base_rect: ViewRect = compute_view(&puppet, keep.as_ref(), opts.crop)?;
    let first_rect = apply_camera(base_rect, sample_camera(&timeline, 0.0));
    let bg_img_path: Option<PathBuf> = opts.bg_image.clone().or_else(|| match &opts.source {
        MotionSource::Script(s) => s.bg_image.as_ref().map(PathBuf::from),
        _ => None,
    });
    let (w, h, mut first_px) =
        draw_frame(&mut gpu, &puppet, &textures, opts.width, first_rect, keep.as_ref(), opts.aa)?;
    let bg_fitted = match &bg_img_path {
        Some(p) => Some(load_bg_image_fitted(p, w, h)?),
        None => None,
    };
    if let Some(bg_px) = &bg_fitted {
        composite_over_bg_image(&mut first_px, bg_px);
    } else {
        apply_bg(&mut first_px, bg);
    }

    let mut sink = Sink::open(
        fmt,
        &opts.out,
        w,
        h,
        fps,
        matches!(bg, Bg::Transparent) && bg_fitted.is_none(),
        opts.audio.as_deref(),
        opts.ffmpeg.as_deref(),
    )?;
    sink.push(w, h, first_px)?;

    for frame_idx in 1..total_frames {
        let t = frame_idx as f32 * dt;
        apply_frame_state(doc, &mut puppet, &timeline, opts, t, duration, dt)?;
        let frame_rect = apply_camera(base_rect, sample_camera(&timeline, t));
        let (fw, fh, px) = render_one(
            &mut gpu,
            &puppet,
            &textures,
            opts.width,
            frame_rect,
            keep.as_ref(),
            opts.aa,
            bg,
            bg_fitted.as_deref(),
        )?;
        sink.push(fw, fh, px)?;
    }
    sink.finish()?;

    Ok(VideoResult {
        out: opts.out.clone(),
        width: w,
        height: h,
        fps,
        frames: total_frames,
        duration,
        backend,
    })
}

fn apply_camera(base: ViewRect, cam: CamState) -> ViewRect {
    let z = cam.zoom.clamp(0.25, 16.0);
    let rw = base.w / z;
    let rh = base.h / z;
    let center_x = base.x0 + base.w * cam.cx;
    let center_y = base.y0 + base.h * cam.cy;
    ViewRect { x0: center_x - rw * 0.5, y0: center_y - rh * 0.5, w: rw, h: rh }
}

fn sample_camera(timeline: &Timeline, t: f32) -> CamState {
    let Timeline::Keys { cam_keys, interp, .. } = timeline else {
        return CamState::default();
    };
    let Some((t0, c0)) = cam_keys.first() else {
        return CamState::default();
    };
    if cam_keys.len() == 1 || t <= *t0 {
        return *c0;
    }
    let idx = cam_keys.partition_point(|(kt, _)| *kt <= t);
    let Some((ta, ca)) = cam_keys.get(idx.saturating_sub(1)) else {
        return CamState::default();
    };
    let Some((tb, cb)) = cam_keys.get(idx) else {
        return *ca;
    };
    let span = (tb - ta).max(1e-6);
    let raw_u = ((t - ta) / span).clamp(0.0, 1.0);
    let u = match interp {
        InterpMode::Step => 0.0,
        InterpMode::Linear => raw_u,
        InterpMode::Smooth => 0.5 - 0.5 * (raw_u * std::f32::consts::PI).cos(),
    };
    CamState {
        zoom: ca.zoom + (cb.zoom - ca.zoom) * u,
        cx: ca.cx + (cb.cx - ca.cx) * u,
        cy: ca.cy + (cb.cy - ca.cy) * u,
    }
}

#[allow(clippy::too_many_arguments)]
fn render_one(
    gpu: &mut Option<GpuOffscreen>,
    puppet: &Puppet,
    textures: &[ayatsuri_render::TexData],
    width: u32,
    rect: ViewRect,
    keep: Option<&std::collections::HashSet<usize>>,
    aa: usize,
    bg: Bg,
    bg_image: Option<&[u8]>,
) -> Result<(u32, u32, Vec<u8>), String> {
    let (w, h, mut px) = draw_frame(gpu, puppet, textures, width, rect, keep, aa)?;
    if let Some(bg_px) = bg_image {
        composite_over_bg_image(&mut px, bg_px);
    } else {
        apply_bg(&mut px, bg);
    }
    Ok((w, h, px))
}

fn build_timeline(doc: &Doc, opts: &VideoOpts) -> Result<(Timeline, f32, u32), String> {
    match &opts.source {
        MotionSource::Auto => {
            if let Some(a) = doc.payload.animations.first() {
                let dur = if a.duration > 0.0 { a.duration } else { 3.0 };
                let fps = if a.fps > 0.0 { a.fps.round() as u32 } else { 30 };
                Ok((Timeline::Anim(a.clone()), dur, fps))
            } else {
                Ok((Timeline::Showcase, 3.0, 30))
            }
        }
        MotionSource::Anim(name) => {
            let a = doc
                .payload
                .animations
                .iter()
                .find(|a| a.name.eq_ignore_ascii_case(name))
                .ok_or_else(|| format!("no animation '{name}'"))?;
            let dur = if a.duration > 0.0 { a.duration } else { 3.0 };
            let fps = if a.fps > 0.0 { a.fps.round() as u32 } else { 30 };
            Ok((Timeline::Anim(a.clone()), dur, fps))
        }
        MotionSource::MotionFile(path) => {
            let bytes = std::fs::read(path).map_err(|e| format!("{}: {e}", path.display()))?;
            let stem = path.file_stem().and_then(|s| s.to_str()).unwrap_or("motion");
            let a = ayatsuri_import::from_motion3(&bytes, stem)
                .map_err(|e| format!("{}: {e}", path.display()))?;
            let dur = if a.duration > 0.0 { a.duration } else { 3.0 };
            let fps = if a.fps > 0.0 { a.fps.round() as u32 } else { 30 };
            Ok((Timeline::Anim(a), dur, fps))
        }
        MotionSource::Script(script) => {
            if script.keyframes.is_empty() {
                return Err("script has no keyframes".into());
            }
            let interp = InterpMode::parse(&script.interp);
            let mut keys: Vec<(f32, Vec<f32>)> = Vec::with_capacity(script.keyframes.len());
            let mut part_keys: Vec<(f32, Vec<(usize, f32)>)> = Vec::new();
            let mut cam_keys: Vec<(f32, CamState)> = Vec::new();
            let mut last_cam = CamState::default();
            let mut scratch = doc.puppet();
            for kf in &script.keyframes {
                if !kf.t.is_finite() || kf.t < 0.0 {
                    return Err(format!("invalid keyframe time {}", kf.t));
                }
                doc.reset_params(&mut scratch);
                if let Some(expr) = &opts.expr {
                    doc.apply_expression(&mut scratch, expr)?;
                }
                doc.apply_params(&mut scratch, &opts.params)?;
                if let Some(expr) = &kf.expr {
                    doc.apply_expression(&mut scratch, expr)?;
                }
                let pairs: Vec<(String, f32)> =
                    kf.params.iter().map(|(k, &v)| (k.clone(), v)).collect();
                doc.apply_params(&mut scratch, &pairs)?;
                let snap: Vec<f32> =
                    (0..doc.payload.model.parameters.len()).map(|i| scratch.value(i)).collect();
                keys.push((kf.t, snap));
                if !kf.parts.is_empty() {
                    let mut p_entries = Vec::with_capacity(kf.parts.len());
                    for (pid, &op) in &kf.parts {
                        let pi = doc.find_part(pid).ok_or_else(|| format!("no part '{pid}'"))?;
                        p_entries.push((pi, op.clamp(0.0, 1.0)));
                    }
                    part_keys.push((kf.t, p_entries));
                }
                if let Some(ck) = kf.camera {
                    let next_cam = CamState {
                        zoom: ck.zoom.unwrap_or(last_cam.zoom).clamp(0.25, 16.0),
                        cx: ck.cx.unwrap_or(last_cam.cx),
                        cy: ck.cy.unwrap_or(last_cam.cy),
                    };
                    last_cam = next_cam;
                    cam_keys.push((kf.t, next_cam));
                }
            }
            keys.sort_by(|a, b| a.0.total_cmp(&b.0));
            part_keys.sort_by(|a, b| a.0.total_cmp(&b.0));
            cam_keys.sort_by(|a, b| a.0.total_cmp(&b.0));
            let max_t = keys.last().map_or(3.0, |(t, _)| *t).max(0.1);
            let dur = script.duration.unwrap_or(max_t);
            let fps = script.fps.unwrap_or(30);
            Ok((Timeline::Keys { keys, part_keys, cam_keys, interp }, dur, fps))
        }
        MotionSource::Poses(specs) => {
            if specs.is_empty() {
                return Err("poses list is empty".into());
            }
            let dur = opts.duration.unwrap_or(3.0);
            let mut keys: Vec<(f32, Vec<f32>)> = Vec::with_capacity(specs.len());
            let mut scratch = doc.puppet();
            let denom = (specs.len().saturating_sub(1)).max(1) as f32;
            for (idx, spec) in specs.iter().enumerate() {
                doc.reset_params(&mut scratch);
                if let Some(expr) = &opts.expr {
                    doc.apply_expression(&mut scratch, expr)?;
                }
                doc.apply_params(&mut scratch, &opts.params)?;
                apply_pose_spec(doc, &mut scratch, spec)?;
                let snap: Vec<f32> =
                    (0..doc.payload.model.parameters.len()).map(|i| scratch.value(i)).collect();
                let t = dur * (idx as f32 / denom);
                keys.push((t, snap));
            }
            Ok((
                Timeline::Keys {
                    keys,
                    part_keys: Vec::new(),
                    cam_keys: Vec::new(),
                    interp: InterpMode::Smooth,
                },
                dur,
                30,
            ))
        }
    }
}

fn apply_frame_state(
    doc: &Doc,
    puppet: &mut Puppet,
    timeline: &Timeline,
    opts: &VideoOpts,
    t: f32,
    duration: f32,
    dt: f32,
) -> Result<(), String> {
    doc.reset_params(puppet);
    if let Some(expr) = &opts.expr {
        doc.apply_expression(puppet, expr)?;
    }
    doc.apply_params(puppet, &opts.params)?;

    match timeline {
        Timeline::Anim(a) => {
            for curve in &a.curves {
                let Some(v) = anim::sample(a, curve, t) else { continue };
                match curve.target {
                    CurveTarget::Parameter => {
                        if let Some(pi) = doc.find_param(&curve.id) {
                            puppet.set_value(pi, v);
                        }
                    }
                    CurveTarget::PartOpacity => {
                        if let Some(pi) = doc.find_part(&curve.id) {
                            puppet.set_part_opacity(pi, v);
                        }
                    }
                    CurveTarget::Model => {}
                }
            }
        }
        Timeline::Keys { keys, part_keys, interp, .. } => {
            sample_key_table(puppet, keys, t, *interp);
            if !part_keys.is_empty() {
                let idx = part_keys.partition_point(|(kt, _)| *kt <= t);
                let active = if idx == 0 { part_keys.first() } else { part_keys.get(idx - 1) };
                if let Some((_, entries)) = active {
                    for &(pi, op) in entries {
                        puppet.set_part_opacity(pi, op);
                    }
                }
            }
        }
        Timeline::Showcase => {
            apply_showcase_pose(doc, puppet, t, duration);
        }
    }

    if puppet.has_pose() {
        puppet.step_pose(if dt > 0.0 { dt } else { 10.0 });
    }
    if puppet.has_physics() && dt > 0.0 {
        puppet.step_physics(dt);
    }
    puppet.update();
    Ok(())
}

fn sample_key_table(puppet: &mut Puppet, keys: &[(f32, Vec<f32>)], t: f32, interp: InterpMode) {
    let Some((t0, v0)) = keys.first() else { return };
    if keys.len() == 1 || t <= *t0 {
        for (i, &v) in v0.iter().enumerate() {
            puppet.set_value(i, v);
        }
        return;
    }
    let idx = keys.partition_point(|(kt, _)| *kt <= t);
    let Some((ta, va)) = keys.get(idx.saturating_sub(1)) else { return };
    let Some((tb, vb)) = keys.get(idx) else {
        for (i, &v) in va.iter().enumerate() {
            puppet.set_value(i, v);
        }
        return;
    };
    let span = (tb - ta).max(1e-6);
    let raw_u = ((t - ta) / span).clamp(0.0, 1.0);
    let u = match interp {
        InterpMode::Step => 0.0,
        InterpMode::Linear => raw_u,
        InterpMode::Smooth => 0.5 - 0.5 * (raw_u * std::f32::consts::PI).cos(),
    };
    for (i, (&a, &b)) in va.iter().zip(vb.iter()).enumerate() {
        puppet.set_value(i, a + (b - a) * u);
    }
}

/// Smooth built-in showcase loop when no explicit animation/script/poses are given.
fn apply_showcase_pose(doc: &Doc, puppet: &mut Puppet, t: f32, duration: f32) {
    let phase = (t / duration.max(0.1)) * std::f32::consts::TAU;
    let set_norm = |puppet: &mut Puppet, id: &str, frac: f32| {
        if let Some(pi) = doc.find_param(id)
            && let Some(p) = doc.payload.model.parameters.get(pi)
        {
            let span = (p.max - p.min) * 0.5;
            let mid = (p.min + p.max) * 0.5;
            puppet.set_value(pi, (mid + span * frac).clamp(p.min, p.max));
        }
    };
    set_norm(puppet, "ParamAngleX", 0.7 * phase.sin());
    set_norm(puppet, "ParamAngleY", 0.45 * (phase * 2.0).sin());
    set_norm(puppet, "ParamAngleZ", 0.65 * (phase - 0.4).sin());
    set_norm(puppet, "ParamBodyAngleZ", 0.5 * phase.sin());
    set_norm(puppet, "ParamEyeBallX", 0.65 * phase.sin());
    set_norm(puppet, "ParamTailWag", 0.85 * (phase * 2.0).sin());
    set_norm(puppet, "ParamEarTwitch", 0.7 * (phase * 3.0).sin());

    // Natural brief blink around t = 45% of the loop
    let u = (t / duration.max(0.1)).fract();
    let blink = if (0.42..=0.52).contains(&u) {
        let local = (u - 0.42) / 0.10;
        let close = (local * std::f32::consts::PI).sin();
        (1.0 - close).clamp(0.0, 1.0)
    } else {
        1.0
    };
    for id in ["ParamEyeLOpen", "ParamEyeROpen"] {
        if let Some(pi) = doc.find_param(id) {
            puppet.set_value(pi, blink);
        }
    }
    // Cheerful mouth open pulse around t = 65%..85%
    if let Some(pi) = doc.find_param("ParamMouthOpenY") {
        let mouth = if (0.62..=0.86).contains(&u) {
            let local = (u - 0.62) / 0.24;
            (local * std::f32::consts::PI).sin().clamp(0.0, 1.0)
        } else {
            0.0
        };
        puppet.set_value(pi, mouth);
    }
}

// ---- Output Sinks (PNG sequence, native GIF, ffmpeg pipe) ------------------

enum Sink {
    PngSeq {
        dir: PathBuf,
        index: u32,
    },
    Gif {
        enc: image::codecs::gif::GifEncoder<BufWriter<std::fs::File>>,
        delay: image::Delay,
    },
    Ffmpeg {
        child: Child,
        stdin: Option<BufWriter<ChildStdin>>,
        stderr: std::thread::JoinHandle<String>,
    },
}

impl Sink {
    #[allow(clippy::too_many_arguments)]
    fn open(
        fmt: VideoFormat,
        out: &Path,
        w: u32,
        h: u32,
        fps: u32,
        transparent: bool,
        audio: Option<&Path>,
        ffmpeg_override: Option<&Path>,
    ) -> Result<Self, String> {
        match fmt {
            VideoFormat::PngSeq => {
                std::fs::create_dir_all(out).map_err(|e| format!("{}: {e}", out.display()))?;
                Ok(Self::PngSeq { dir: out.to_path_buf(), index: 0 })
            }
            VideoFormat::Gif => {
                if let Some(parent) = out.parent()
                    && !parent.as_os_str().is_empty()
                {
                    std::fs::create_dir_all(parent)
                        .map_err(|e| format!("{}: {e}", parent.display()))?;
                }
                let file =
                    std::fs::File::create(out).map_err(|e| format!("{}: {e}", out.display()))?;
                let mut enc =
                    image::codecs::gif::GifEncoder::new_with_speed(BufWriter::new(file), 10);
                enc.set_repeat(image::codecs::gif::Repeat::Infinite).map_err(|e| e.to_string())?;
                let delay = image::Delay::from_numer_denom_ms(1000, fps.max(1));
                Ok(Self::Gif { enc, delay })
            }
            VideoFormat::Mp4 | VideoFormat::Webm | VideoFormat::Mov => {
                if let Some(parent) = out.parent()
                    && !parent.as_os_str().is_empty()
                {
                    std::fs::create_dir_all(parent)
                        .map_err(|e| format!("{}: {e}", parent.display()))?;
                }
                let program = ffmpeg_override
                    .map(Path::to_path_buf)
                    .unwrap_or_else(|| PathBuf::from("ffmpeg"));
                let threads =
                    std::thread::available_parallelism().map_or(2, |n| n.get() / 2).max(1);
                let mut cmd = Command::new(&program);
                cmd.args(["-hide_banner", "-loglevel", "error", "-nostats"])
                    .args(["-y", "-f", "rawvideo", "-pix_fmt", "rgba"])
                    .arg("-s")
                    .arg(format!("{w}x{h}"))
                    .arg("-r")
                    .arg(fps.to_string())
                    .args(["-i", "-"]);
                if let Some(a) = audio {
                    cmd.arg("-i").arg(a);
                }
                match fmt {
                    VideoFormat::Mp4 => {
                        cmd.args([
                            "-vf",
                            "pad=ceil(iw/2)*2:ceil(ih/2)*2",
                            "-c:v",
                            "libx264",
                            "-preset",
                            "faster",
                            "-pix_fmt",
                            "yuv420p",
                            "-crf",
                            "18",
                            "-movflags",
                            "+faststart",
                        ]);
                    }
                    VideoFormat::Webm => {
                        let pix = if transparent { "yuva420p" } else { "yuv420p" };
                        cmd.args([
                            "-c:v",
                            "libvpx-vp9",
                            "-pix_fmt",
                            pix,
                            "-b:v",
                            "0",
                            "-crf",
                            "30",
                            "-row-mt",
                            "1",
                            "-cpu-used",
                            "3",
                        ]);
                    }
                    VideoFormat::Mov => {
                        cmd.args(["-c:v", "png"]);
                    }
                    _ => {}
                }
                if audio.is_some() {
                    match fmt {
                        VideoFormat::Webm => cmd.args(["-c:a", "libopus", "-b:a", "192k"]),
                        VideoFormat::Mov => cmd.args(["-c:a", "pcm_s16le"]),
                        _ => cmd.args(["-c:a", "aac", "-b:a", "192k"]),
                    };
                    cmd.arg("-shortest");
                }
                cmd.arg("-threads")
                    .arg(threads.to_string())
                    .arg(out)
                    .stdin(Stdio::piped())
                    .stdout(Stdio::null())
                    .stderr(Stdio::piped());

                let mut child = cmd.spawn().map_err(|e| {
                    format!(
                        "could not start {}: {e} (install ffmpeg for MP4/WebM/MOV, or use .gif / --frames)",
                        program.display()
                    )
                })?;
                let stdin = child.stdin.take().ok_or("ffmpeg: failed to open stdin")?;
                let stderr = child.stderr.take().ok_or("ffmpeg: failed to open stderr")?;
                let stderr_thread = std::thread::Builder::new()
                    .name("kukuri-ffmpeg-stderr".into())
                    .spawn(move || {
                        let mut buf = String::new();
                        let _ = std::io::BufReader::new(stderr).read_to_string(&mut buf);
                        buf
                    })
                    .map_err(|e| e.to_string())?;
                Ok(Self::Ffmpeg {
                    child,
                    stdin: Some(BufWriter::with_capacity(1 << 20, stdin)),
                    stderr: stderr_thread,
                })
            }
        }
    }

    fn push(&mut self, w: u32, h: u32, px: Vec<u8>) -> Result<(), String> {
        match self {
            Self::PngSeq { dir, index } => {
                *index += 1;
                let img = image::RgbaImage::from_raw(w, h, px).ok_or("frame buffer mismatch")?;
                let p = dir.join(format!("frame_{index:05}.png"));
                img.save(&p).map_err(|e| format!("{}: {e}", p.display()))
            }
            Self::Gif { enc, delay } => {
                let img = image::RgbaImage::from_raw(w, h, px).ok_or("frame buffer mismatch")?;
                enc.encode_frame(image::Frame::from_parts(img, 0, 0, *delay))
                    .map_err(|e| e.to_string())
            }
            Self::Ffmpeg { stdin, .. } => {
                if let Some(w_in) = stdin.as_mut() {
                    w_in.write_all(&px).map_err(|e| format!("ffmpeg write: {e}"))
                } else {
                    Err("ffmpeg stdin closed".into())
                }
            }
        }
    }

    fn finish(self) -> Result<(), String> {
        if let Self::Ffmpeg { mut child, mut stdin, stderr } = self {
            if let Some(mut w_in) = stdin.take() {
                let _ = w_in.flush();
            }
            let status = child.wait().map_err(|e| format!("ffmpeg wait: {e}"))?;
            let msg = stderr.join().unwrap_or_default();
            if !status.success() {
                let detail = msg.trim();
                return Err(if detail.is_empty() {
                    format!("ffmpeg exited with {status}")
                } else {
                    format!("ffmpeg failed: {detail}")
                });
            }
        }
        Ok(())
    }
}
