//! Automated headless rig & contour-alignment quality gate (`kukuri check`).
//!
//! Catches common low-quality Live2D rigging defects mathematically and via
//! isolated offscreen alpha contours in <1s with minimal token output:
//! - Eye/mouth closed-state sclera/cavity leaks (`eye-closed-leak`, `mouth-closed-leak`)
//! - Closed-eye / closed-mouth double-line, left-behind lower lash, & baked skin/blush residue
//!   (`eye-closed-double-line`, `mouth-closed-double-line`, `eye-closed-residue`,
//!   `eye-lower-lash-wrong-dir`, `eye-lash-not-closing`)
//! - Mid-blink / mid-speech eyelid & lip misalignment (`eye-upper-leak`, `eye-lower-leak`,
//!   `eye-line-gap`, `mouth-upper-leak`, `mouth-lower-leak`, `mouth-line-gap`)
//! - Anatomical seam / joint detachment at extreme head/body/hair poses (`joint-detach`)
//! - Inverted anatomical z-order such as `neck` painting over opaque collar/torso (`layer-order`)
//! - Pure-black `#000000` opaque sky leaks on light layers (`black-sky-leak`)
//! - Baked dark chin-outline ghosts on upper `Neck` mesh (`neck-chin-ghost`)
//! - Unsubdivided quad meshes inside curved Warp deformers (`low-subdiv`)
//! - Unclipped iris/pupil/highlight/tongue meshes (`missing-clip`)
//! - Non-finite deformer coordinates (`nan-deformer`) and missing hair physics (`no-physics`)
//! - Optional 1-shot auto-cropped face alignment contact sheet (`--sheet PATH`).

use std::collections::HashSet;
use std::path::PathBuf;

use ayatsuri_core::Puppet;
use ayatsuri_format::model::DeformerKind;
use ayatsuri_render::TexData;
use serde::Serialize;

use crate::doc::Doc;
use crate::render::{Bg, GpuOffscreen, ViewRect, apply_bg, apply_pose_spec, draw_frame};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum Severity {
    Error,
    Warn,
}

impl Severity {
    fn tag(self) -> &'static str {
        match self {
            Self::Error => "ERROR",
            Self::Warn => "WARN",
        }
    }
}

#[derive(Clone, Debug, Serialize)]
pub struct Finding {
    pub severity: Severity,
    pub code: &'static str,
    pub target: String,
    pub message: String,
}

#[derive(Clone, Debug, Serialize)]
pub struct CheckReport {
    pub model: String,
    pub errors: usize,
    pub warnings: usize,
    pub checked_groups: Vec<String>,
    pub findings: Vec<Finding>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub sheet: Option<String>,
}

pub struct CheckOpts {
    pub strict: bool,
    pub cpu: bool,
    pub json: bool,
    pub sheet: Option<PathBuf>,
    pub sheet_width: u32,
}

impl Default for CheckOpts {
    fn default() -> Self {
        Self { strict: false, cpu: false, json: false, sheet: None, sheet_width: 960 }
    }
}

struct ContourGroup {
    label: String,
    kind: GroupKind,
    cavity_mesh: usize,
    upper_mesh: Option<usize>,
    lower_mesh: Option<usize>,
    open_param: Option<String>,
    secondary_param: Option<String>,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum GroupKind {
    Eye,
    Mouth,
}

pub fn run_check(doc: &Doc, opts: &CheckOpts) -> Result<CheckReport, String> {
    let mut findings = Vec::new();

    // 1. Fast structural checks
    check_clipping_masks(doc, &mut findings);
    check_deformer_health(doc, &mut findings);
    check_physics(doc, &mut findings);

    // 2. Auto-discover eye & mouth contour groups
    let groups = discover_groups(doc);
    let checked_groups: Vec<String> = groups.iter().map(|g| g.label.clone()).collect();

    let textures = doc.decode_textures()?;
    let mut puppet = doc.puppet();
    doc.reset_params(&mut puppet);
    puppet.update();
    check_subdivision(doc, &puppet, &mut findings);
    let mut gpu = if opts.cpu { None } else { GpuOffscreen::new(textures.clone()) };

    // 3. Pixel-exact alpha contour alignment & leak checks across open/close/form states
    for g in &groups {
        check_contour_group(doc, &mut puppet, &mut gpu, &textures, g, &mut findings)?;
    }

    // 3b. Anatomical joint continuity & z-order checks
    check_joint_continuity(doc, &mut puppet, &mut findings)?;
    check_anatomical_layer_order(doc, &mut puppet, &mut gpu, &textures, &groups, &mut findings)?;

    // 3c. Motion quality gates: draw-order flicker, physics stability, and motion seam gaps
    check_draw_order_stability(doc, &mut puppet, &mut findings);
    check_physics_stability(doc, &mut findings);
    check_motion_seam_gaps(doc, &mut puppet, &mut gpu, &textures, &mut findings)?;

    // 3d. Layer hygiene gates: pure-black sky alpha leaks & baked chin outlines on Neck
    check_black_sky_leaks(doc, &mut puppet, &mut gpu, &textures, &mut findings)?;
    check_neck_chin_ghost(doc, &mut puppet, &mut gpu, &textures, &mut findings)?;

    // 4. Optional single compact auto-cropped face alignment sheet
    let sheet_out = if let Some(sheet_path) = &opts.sheet {
        render_alignment_sheet(
            doc,
            &mut puppet,
            &mut gpu,
            &textures,
            &groups,
            sheet_path,
            opts.sheet_width,
        )?;
        Some(sheet_path.display().to_string())
    } else {
        None
    };

    let errors = findings.iter().filter(|f| f.severity == Severity::Error).count();
    let warnings = findings.iter().filter(|f| f.severity == Severity::Warn).count();

    Ok(CheckReport {
        model: doc.name(),
        errors,
        warnings,
        checked_groups,
        findings,
        sheet: sheet_out,
    })
}

pub fn format_report(report: &CheckReport, as_json: bool) -> Result<String, String> {
    if as_json {
        return serde_json::to_string(report).map_err(|e| format!("json: {e}"));
    }
    let mut lines = Vec::with_capacity(report.findings.len() + 2);
    let status = if report.errors == 0 && report.warnings == 0 {
        "PASS"
    } else if report.errors == 0 {
        "WARN"
    } else {
        "FAIL"
    };
    let groups = if report.checked_groups.is_empty() {
        "none".to_string()
    } else {
        report.checked_groups.join(",")
    };
    lines.push(format!(
        "{status}\t{}\terrors={}\twarnings={}\tgroups={}",
        report.model, report.errors, report.warnings, groups
    ));
    for f in &report.findings {
        lines.push(format!("{}\t{}\t{}\t{}", f.severity.tag(), f.code, f.target, f.message));
    }
    if let Some(sheet) = &report.sheet {
        lines.push(format!("sheet\t{sheet}"));
    }
    Ok(lines.join("\n"))
}

// ---------------------------------------------------------------------------
// Structural Quality Checks
// ---------------------------------------------------------------------------

fn mesh_is_under_curved_warp(doc: &Doc, mesh_idx: usize) -> Option<String> {
    let m = &doc.payload.model;
    let mut cur = m.art_meshes.get(mesh_idx)?.parent_deformer;
    let mut hops = 0usize;
    while let Some(di) = cur {
        if hops > m.deformers.len() {
            break;
        }
        hops += 1;
        let Some(def) = m.deformers.get(di as usize) else {
            break;
        };
        if let DeformerKind::Warp(w) = &def.kind
            && (w.rows >= 2 || w.cols >= 2)
        {
            return Some(doc.deformer_name(di as usize).to_string());
        }
        cur = def.parent_deformer;
    }
    None
}

fn check_subdivision(doc: &Doc, puppet: &Puppet, out: &mut Vec<Finding>) {
    let m = &doc.payload.model;
    let ppu = m.canvas.pixels_per_unit;
    for (mi, mesh) in m.art_meshes.iter().enumerate() {
        let vcount = mesh.uvs.len() / 2;
        if vcount >= 9 {
            continue;
        }
        let Some(warp_name) = mesh_is_under_curved_warp(doc, mi) else {
            continue;
        };
        let name = doc.mesh_name(mi);
        let low = name.to_ascii_lowercase();
        let critical = is_eye_or_mouth_contour(&low);
        // Skip tiny rigid accents (<24px canvas extent, e.g. nose dot or eye sparkle) unless critical contour
        if !critical && evaluated_extent_px(puppet, mi, ppu) < 24.0 {
            continue;
        }
        out.push(Finding {
            severity: if critical { Severity::Error } else { Severity::Warn },
            code: "low-subdiv",
            target: name.to_string(),
            message: format!(
                "only {vcount} vertices under warp '{warp_name}' (cannot bend smoothly; run `subdivide`)"
            ),
        });
    }
}

fn evaluated_extent_px(puppet: &Puppet, mesh_idx: usize, ppu: f32) -> f32 {
    let Some(d) = puppet.drawables().find(|d| d.mesh == mesh_idx) else {
        return 0.0;
    };
    let (mut x0, mut y0, mut x1, mut y1) = (f32::MAX, f32::MAX, f32::MIN, f32::MIN);
    for p in d.positions.as_chunks::<2>().0 {
        x0 = x0.min(p[0]);
        y0 = y0.min(p[1]);
        x1 = x1.max(p[0]);
        y1 = y1.max(p[1]);
    }
    if x0 >= x1 || y0 >= y1 {
        return 0.0;
    }
    ((x1 - x0).max(y1 - y0)) * ppu
}

fn check_clipping_masks(doc: &Doc, out: &mut Vec<Finding>) {
    let m = &doc.payload.model;
    for (mi, mesh) in m.art_meshes.iter().enumerate() {
        let name = doc.mesh_name(mi);
        let low = name.to_ascii_lowercase();
        let needs_clip = low.contains("iris")
            || low.contains("pupil")
            || low.contains("eyehighlight")
            || low.contains("eye_highlight")
            || (low.contains("eye") && low.contains("highlight"))
            || low.contains("tongue");
        if needs_clip && mesh.masks.is_empty() {
            out.push(Finding {
                severity: Severity::Error,
                code: "missing-clip",
                target: name.to_string(),
                message:
                    "iris/highlight/tongue mesh has no clipping mask (will overflow sclera/mouth)"
                        .into(),
            });
        }
    }
}

fn check_deformer_health(doc: &Doc, out: &mut Vec<Finding>) {
    let m = &doc.payload.model;
    for (di, def) in m.deformers.iter().enumerate() {
        let name = doc.deformer_name(di);
        match &def.kind {
            DeformerKind::Warp(w) => {
                let bad = w.positions.iter().any(|v| !v.is_finite())
                    || w.opacities.iter().any(|v| !v.is_finite());
                if bad {
                    out.push(Finding {
                        severity: Severity::Error,
                        code: "nan-deformer",
                        target: name.to_string(),
                        message: "warp deformer contains non-finite vertex positions".into(),
                    });
                }
            }
            DeformerKind::Rotation(r) => {
                let bad = !r.base_angle.is_finite()
                    || r.angles.iter().any(|v| !v.is_finite())
                    || r.origins_x.iter().any(|v| !v.is_finite())
                    || r.origins_y.iter().any(|v| !v.is_finite())
                    || r.scales.iter().any(|v| !v.is_finite());
                if bad {
                    out.push(Finding {
                        severity: Severity::Error,
                        code: "nan-deformer",
                        target: name.to_string(),
                        message: "rotation deformer contains non-finite transform values".into(),
                    });
                }
            }
            DeformerKind::Bone(_) => {}
        }
    }
}

fn check_physics(doc: &Doc, out: &mut Vec<Finding>) {
    let m = &doc.payload.model;
    let has_hair_param = m.parameters.iter().any(|p| {
        let id = p.id.to_ascii_lowercase();
        id.starts_with("paramhair")
            || id.starts_with("paramribbon")
            || id.starts_with("paramwisteria")
            || id.starts_with("paramsleeve")
            || id.starts_with("paramskirt")
    });
    if has_hair_param && m.physics.is_none() {
        out.push(Finding {
            severity: Severity::Warn,
            code: "no-physics",
            target: "model".into(),
            message: "hair/ribbon sway parameters exist without physics (attach via `set-physics`)"
                .into(),
        });
    }
}

// ---------------------------------------------------------------------------
// Eye & Mouth Contour Group Discovery
// ---------------------------------------------------------------------------

fn is_eye_or_mouth_contour(low: &str) -> bool {
    low.contains("eyewhite")
        || low.contains("eye_white")
        || low.contains("sclera")
        || low.contains("upperlash")
        || low.contains("lowerlash")
        || low.contains("eyelash_upper")
        || low.contains("eyelash_lower")
        || low.contains("eyelid")
        || low.contains("mouthcavity")
        || low.contains("mouth_cavity")
        || low.contains("mouthinside")
        || low.contains("mouth_inside")
        || low.contains("mouthupperlip")
        || low.contains("mouth_upper_lip")
        || low.contains("mouthlowerlip")
        || low.contains("mouth_lower_lip")
        || low.contains("upperlip")
        || low.contains("lowerlip")
}

fn mesh_side(low: &str) -> Option<char> {
    if low.contains("left")
        || low.contains("_l_")
        || low.contains("eye_l")
        || low.contains("eyel_")
        || low.ends_with("_l")
        || low.ends_with("eyel")
        || low.ends_with("lashl")
        || low.ends_with("whitel")
    {
        Some('L')
    } else if low.contains("right")
        || low.contains("_r_")
        || low.contains("eye_r")
        || low.contains("eyer_")
        || low.ends_with("_r")
        || low.ends_with("eyer")
        || low.ends_with("lashr")
        || low.ends_with("whiter")
    {
        Some('R')
    } else if low.ends_with('l') && !low.ends_with("pupil") {
        Some('L')
    } else if low.ends_with('r') && !low.ends_with("upper") && !low.ends_with("lower") {
        Some('R')
    } else {
        None
    }
}

fn find_mesh_by_pred<F: Fn(&str) -> bool>(doc: &Doc, pred: F) -> Option<usize> {
    let m = &doc.payload.model;
    for mi in 0..m.art_meshes.len() {
        let name = doc.mesh_name(mi).to_ascii_lowercase();
        let id = m.art_meshes.get(mi).map(|x| x.id.to_ascii_lowercase()).unwrap_or_default();
        if pred(&name) || pred(&id) {
            return Some(mi);
        }
    }
    None
}

fn find_param_ci(doc: &Doc, candidates: &[&str]) -> Option<String> {
    for c in candidates {
        if let Some(p) = doc.payload.model.parameters.iter().find(|p| p.id.eq_ignore_ascii_case(c))
        {
            return Some(p.id.clone());
        }
    }
    None
}

fn discover_groups(doc: &Doc) -> Vec<ContourGroup> {
    let mut groups = Vec::new();

    for side in ['R', 'L'] {
        let s_low = side.to_ascii_lowercase();
        let cav = find_mesh_by_pred(doc, |n| {
            (n.contains("eyewhite") || n.contains("sclera") || n.contains("eye_white"))
                && mesh_side(n) == Some(side)
        });
        if let Some(cav_idx) = cav {
            let up = find_mesh_by_pred(doc, |n| {
                (n.contains("upperlash")
                    || n.contains("upper_lash")
                    || n.contains("eyelidupper")
                    || n.contains("eyelashupper")
                    || n.contains("eyelash_upper")
                    || n.contains("eyelid_up")
                    || (n.contains("eyelash") && !n.contains("lower")))
                    && mesh_side(n) == Some(side)
            });
            let lo = find_mesh_by_pred(doc, |n| {
                (n.contains("lowerlash")
                    || n.contains("lower_lash")
                    || n.contains("eyelidlower")
                    || n.contains("eyelashlower")
                    || n.contains("eyelash_lower")
                    || n.contains("eyelid_lo"))
                    && mesh_side(n) == Some(side)
            });
            let open_p = if s_low == 'l' {
                find_param_ci(doc, &["ParamEyeLOpen", "ParamEyeOpenL"])
            } else {
                find_param_ci(doc, &["ParamEyeROpen", "ParamEyeOpenR"])
            };
            let smile_p = if s_low == 'l' {
                find_param_ci(doc, &["ParamEyeLSmile", "ParamEyeSmileL"])
            } else {
                find_param_ci(doc, &["ParamEyeRSmile", "ParamEyeSmileR"])
            };
            groups.push(ContourGroup {
                label: format!("Eye{side}"),
                kind: GroupKind::Eye,
                cavity_mesh: cav_idx,
                upper_mesh: up,
                lower_mesh: lo,
                open_param: open_p,
                secondary_param: smile_p,
            });
        }
    }

    let mouth_cav = find_mesh_by_pred(doc, |n| {
        n.contains("mouthcavity")
            || n.contains("mouth_cavity")
            || n.contains("mouthinside")
            || n.contains("mouth_inside")
            || n.contains("mouthback")
    });
    if let Some(mc_idx) = mouth_cav {
        let up = find_mesh_by_pred(doc, |n| {
            n.contains("mouthupperlip")
                || n.contains("mouth_upper_lip")
                || n.contains("upperlip")
                || n.contains("upper_lip")
                || n.contains("lipupper")
        });
        let lo = find_mesh_by_pred(doc, |n| {
            n.contains("mouthlowerlip")
                || n.contains("mouth_lower_lip")
                || n.contains("lowerlip")
                || n.contains("lower_lip")
                || n.contains("liplower")
        });
        let open_p = find_param_ci(doc, &["ParamMouthOpenY", "ParamMouthOpen"]);
        let form_p = find_param_ci(doc, &["ParamMouthForm"]);
        groups.push(ContourGroup {
            label: "Mouth".into(),
            kind: GroupKind::Mouth,
            cavity_mesh: mc_idx,
            upper_mesh: up,
            lower_mesh: lo,
            open_param: open_p,
            secondary_param: form_p,
        });
    }

    groups
}

// ---------------------------------------------------------------------------
// Pixel-Exact Contour Alignment & Leak Measurement
// ---------------------------------------------------------------------------

fn mesh_canvas_bbox(puppet: &Puppet, meshes: &[usize]) -> Option<ViewRect> {
    let c = puppet.model().canvas;
    let (mut x0, mut y0, mut x1, mut y1) = (f32::MAX, f32::MAX, f32::MIN, f32::MIN);
    for d in puppet.drawables() {
        if !meshes.contains(&d.mesh) {
            continue;
        }
        let (pts, _) = d.positions.as_chunks::<2>();
        for p in pts {
            let px = c.origin_x + p[0] * c.pixels_per_unit;
            let py = c.origin_y + p[1] * c.pixels_per_unit;
            x0 = x0.min(px);
            y0 = y0.min(py);
            x1 = x1.max(px);
            y1 = y1.max(py);
        }
    }
    if x0 >= x1 || y0 >= y1 {
        return None;
    }
    let pad = ((x1 - x0).max(y1 - y0) * 0.25).max(10.0);
    Some(ViewRect {
        x0: x0 - pad,
        y0: y0 - pad,
        w: (x1 - x0) + 2.0 * pad,
        h: (y1 - y0) + 2.0 * pad,
    })
}

fn render_single_alpha(
    gpu: &mut Option<GpuOffscreen>,
    puppet: &Puppet,
    textures: &[TexData],
    rect: ViewRect,
    mesh_idx: usize,
    width: u32,
) -> Result<(u32, u32, Vec<u8>), String> {
    let mut keep = HashSet::with_capacity(1);
    keep.insert(mesh_idx);
    let (w, h, rgba) = draw_frame(gpu, puppet, textures, width, rect, Some(&keep), 1)?;
    let mut alpha = Vec::with_capacity((w as usize) * (h as usize));
    for px in rgba.as_chunks::<4>().0 {
        alpha.push(px[3]);
    }
    Ok((w, h, alpha))
}

#[derive(Default)]
struct PoseMetrics {
    closed_leak_px2: f32,
    closed_double_line_px: f32,
    upper_leak_px: f32,
    lower_leak_px: f32,
    upper_gap_px: f32,
    lower_gap_px: f32,
    upper_cy_px: Option<f32>,
    lower_cy_px: Option<f32>,
    cavity_height_px: f32,
}

fn alpha_centroid_y(w: u32, h: u32, px_scale: f32, alpha: &[u8], thresh: u8) -> Option<f32> {
    let wi = w as usize;
    let hi = h as usize;
    let mut sum_y = 0.0f64;
    let mut sum_w = 0.0f64;
    for y in 0..hi {
        for x in 0..wi {
            let a = alpha.get(y * wi + x).copied().unwrap_or(0);
            if a >= thresh {
                let wf = f64::from(a);
                sum_y += (y as f64) * wf;
                sum_w += wf;
            }
        }
    }
    if sum_w <= 0.0 { None } else { Some((sum_y / sum_w) as f32 * px_scale) }
}

fn measure_alpha_alignment(
    w: u32,
    h: u32,
    px_scale: f32,
    cav: &[u8],
    up: Option<&[u8]>,
    lo: Option<&[u8]>,
    is_closed: bool,
) -> PoseMetrics {
    let mut m = PoseMetrics::default();
    let wi = w as usize;
    let hi = h as usize;
    if wi == 0 || hi == 0 {
        return m;
    }

    // Track upper/lower vertical centroids even for delicate lashes (threshold 25 ~= 10% alpha)
    m.upper_cy_px = up.and_then(|a| alpha_centroid_y(w, h, px_scale, a, 25));
    m.lower_cy_px = lo.and_then(|a| alpha_centroid_y(w, h, px_scale, a, 25));

    // Track cavity vertical span
    let mut c_min_y = hi;
    let mut c_max_y = 0usize;
    for y in 0..hi {
        for x in 0..wi {
            if cav.get(y * wi + x).copied().unwrap_or(0) >= 90 {
                c_min_y = c_min_y.min(y);
                c_max_y = c_max_y.max(y);
            }
        }
    }
    if c_min_y < c_max_y {
        m.cavity_height_px = ((c_max_y - c_min_y) as f32) * px_scale;
    }

    if is_closed {
        let mut leak_count = 0usize;
        for idx in 0..(wi * hi) {
            let ca = cav.get(idx).copied().unwrap_or(0);
            if ca < 72 {
                continue;
            }
            let ua = up.and_then(|b| b.get(idx).copied()).unwrap_or(0);
            let la = lo.and_then(|b| b.get(idx).copied()).unwrap_or(0);
            if ua.max(la) < 90 {
                leak_count += 1;
            }
        }
        m.closed_leak_px2 = (leak_count as f32) * px_scale * px_scale;

        // Double-line / left-behind lower lash check: when closed, if lower lash/lip
        // remains visibly rendered (alpha >= 25, catching even ~12% ghost opacity) and
        // separated below upper lash/lip, record the separation distance.
        if let (Some(up_a), Some(lo_a)) = (up, lo)
            && let (Some(ucy), Some(lcy)) = (m.upper_cy_px, m.lower_cy_px)
        {
            let centroid_sep = (lcy - ucy).max(0.0);
            let mut max_uncovered_below = 0.0f32;
            for x in 0..wi {
                let mut up_bot: Option<usize> = None;
                for y in 0..hi {
                    if up_a.get(y * wi + x).copied().unwrap_or(0) >= 40 {
                        up_bot = Some(y);
                    }
                }
                let Some(ub) = up_bot else { continue };
                for y in (ub + 1)..hi {
                    let la = lo_a.get(y * wi + x).copied().unwrap_or(0);
                    let ua = up_a.get(y * wi + x).copied().unwrap_or(0);
                    if la >= 25 && ua < 25 {
                        let d = ((y - ub) as f32) * px_scale;
                        max_uncovered_below = max_uncovered_below.max(d);
                    }
                }
            }
            m.closed_double_line_px = centroid_sep.max(max_uncovered_below);
        }
        return m;
    }

    // Find horizontal span of visible cavity/sclera pixels
    let mut col_has_cav = vec![false; wi];
    let mut cav_min_x = wi;
    let mut cav_max_x = 0usize;
    for x in 0..wi {
        for y in 0..hi {
            if cav.get(y * wi + x).copied().unwrap_or(0) >= 90 {
                if let Some(slot) = col_has_cav.get_mut(x) {
                    *slot = true;
                }
                cav_min_x = cav_min_x.min(x);
                cav_max_x = cav_max_x.max(x);
                break;
            }
        }
    }
    if cav_min_x >= cav_max_x {
        return m;
    }
    // Check central 76% of columns to ignore natural tapered corner tips
    let span = (cav_max_x - cav_min_x) as f32;
    let x_lo = cav_min_x + (span * 0.12) as usize;
    let x_hi = cav_max_x.saturating_sub((span * 0.12) as usize);

    for x in x_lo..=x_hi {
        if !col_has_cav.get(x).copied().unwrap_or(false) {
            continue;
        }
        let mut cav_top: Option<usize> = None;
        let mut cav_bot: Option<usize> = None;
        for y in 0..hi {
            if cav.get(y * wi + x).copied().unwrap_or(0) >= 90 {
                if cav_top.is_none() {
                    cav_top = Some(y);
                }
                cav_bot = Some(y);
            }
        }
        let (Some(ct), Some(cb)) = (cav_top, cav_bot) else {
            continue;
        };

        if let Some(up_a) = up {
            let mut up_bot: Option<usize> = None;
            for y in 0..hi {
                if up_a.get(y * wi + x).copied().unwrap_or(0) >= 90 {
                    up_bot = Some(y);
                }
            }
            if let Some(ub) = up_bot {
                // Leak check: visible cavity pixels strictly above up_bot and uncovered by up_a
                for y in ct..ub {
                    let ca = cav.get(y * wi + x).copied().unwrap_or(0);
                    let ua = up_a.get(y * wi + x).copied().unwrap_or(0);
                    if ca >= 90 && ua < 64 {
                        let dist = (ub - y) as f32 * px_scale;
                        m.upper_leak_px = m.upper_leak_px.max(dist);
                        break;
                    }
                }
                // Gap check: upper lid bottom edge detached far above cavity top
                if ct > ub {
                    let gap = (ct - ub) as f32 * px_scale;
                    m.upper_gap_px = m.upper_gap_px.max(gap);
                }
            }
        }

        if let Some(lo_a) = lo {
            let mut lo_top: Option<usize> = None;
            for y in 0..hi {
                if lo_a.get(y * wi + x).copied().unwrap_or(0) >= 90 {
                    lo_top = Some(y);
                    break;
                }
            }
            if let Some(lt) = lo_top {
                // Leak check: visible cavity pixels strictly below lo_top and uncovered by lo_a
                for y in (lt + 1)..=cb {
                    let ca = cav.get(y * wi + x).copied().unwrap_or(0);
                    let la = lo_a.get(y * wi + x).copied().unwrap_or(0);
                    if ca >= 90 && la < 64 {
                        let dist = (y - lt) as f32 * px_scale;
                        m.lower_leak_px = m.lower_leak_px.max(dist);
                    }
                }
                // Gap check: lower lid top edge detached far below cavity bottom
                if lt > cb {
                    let gap = (lt - cb) as f32 * px_scale;
                    m.lower_gap_px = m.lower_gap_px.max(gap);
                }
            }
        }
    }

    m
}

fn check_contour_group(
    doc: &Doc,
    puppet: &mut Puppet,
    gpu: &mut Option<GpuOffscreen>,
    textures: &[TexData],
    group: &ContourGroup,
    out: &mut Vec<Finding>,
) -> Result<(), String> {
    let Some(open_p) = &group.open_param else {
        return Ok(());
    };
    if group.upper_mesh.is_none() && group.lower_mesh.is_none() {
        out.push(Finding {
            severity: Severity::Warn,
            code: "missing-lid-lip",
            target: group.label.clone(),
            message: "found sclera/cavity mesh without matching upper/lower lash or lip mesh"
                .into(),
        });
        return Ok(());
    }

    // Compute fixed crop rectangle in rest pose
    doc.reset_params(puppet);
    puppet.update();
    let mut group_meshes = vec![group.cavity_mesh];
    if let Some(u) = group.upper_mesh {
        group_meshes.push(u);
    }
    if let Some(l) = group.lower_mesh {
        group_meshes.push(l);
    }
    let Some(rect) = mesh_canvas_bbox(puppet, &group_meshes) else {
        return Ok(());
    };
    let sample_w = 140u32;
    let px_scale = rect.w / (sample_w as f32);

    struct CheckPose {
        label: String,
        params: Vec<(String, f32)>,
        is_closed: bool,
        open_val: f32,
        is_primary_sweep: bool,
    }
    let mut poses: Vec<CheckPose> = Vec::new();
    match group.kind {
        GroupKind::Eye => {
            // Order open -> closed so baseline (open=1.0) is measured first
            for &ov in &[1.0f32, 0.75, 0.5, 0.25, 0.0] {
                poses.push(CheckPose {
                    label: format!("{open_p}={ov}"),
                    params: vec![(open_p.clone(), ov)],
                    is_closed: ov <= 0.001,
                    open_val: ov,
                    is_primary_sweep: true,
                });
            }
            if let Some(sp) = &group.secondary_param {
                for &ov in &[1.0f32, 0.0] {
                    poses.push(CheckPose {
                        label: format!("{open_p}={ov},{sp}=1"),
                        params: vec![(open_p.clone(), ov), (sp.clone(), 1.0)],
                        is_closed: ov <= 0.001,
                        open_val: ov,
                        is_primary_sweep: false,
                    });
                }
            }
        }
        GroupKind::Mouth => {
            let forms: Vec<Option<f32>> = if group.secondary_param.is_some() {
                vec![Some(-1.0), Some(0.0), Some(1.0)]
            } else {
                vec![None]
            };
            for &ov in &[1.0f32, 0.85, 0.4, 0.0] {
                for &fv in &forms {
                    let mut kv = vec![(open_p.clone(), ov)];
                    let lbl = if let (Some(fp), Some(v)) = (&group.secondary_param, fv) {
                        kv.push((fp.clone(), v));
                        format!("{open_p}={ov},{fp}={v}")
                    } else {
                        format!("{open_p}={ov}")
                    };
                    poses.push(CheckPose {
                        label: lbl,
                        params: kv,
                        is_closed: ov <= 0.001,
                        open_val: ov,
                        is_primary_sweep: fv.is_none_or(|v| v.abs() < 0.01),
                    });
                }
            }
        }
    }

    let mut worst_closed = (0.0f32, String::new());
    let mut worst_double_line = (0.0f32, String::new());
    let mut worst_up_leak = (0.0f32, String::new());
    let mut worst_lo_leak = (0.0f32, String::new());
    let mut worst_up_gap = (0.0f32, String::new());
    let mut worst_lo_gap = (0.0f32, String::new());
    let mut worst_lo_wrong_dir = (0.0f32, String::new());
    let mut worst_up_wrong_dir = (0.0f32, String::new());

    let mut open_upper_cy: Option<f32> = None;
    let mut open_lower_cy: Option<f32> = None;
    let mut open_cav_h: f32 = 0.0;
    let mut closed_upper_cy: Option<f32> = None;

    for pose in poses {
        let (pose_lbl, kv, is_closed, open_val, is_primary) =
            (pose.label, pose.params, pose.is_closed, pose.open_val, pose.is_primary_sweep);
        doc.reset_params(puppet);
        doc.apply_params(puppet, &kv)?;
        puppet.update();

        let (w, h, cav_a) =
            render_single_alpha(gpu, puppet, textures, rect, group.cavity_mesh, sample_w)?;
        let up_a = match group.upper_mesh {
            Some(ui) => Some(render_single_alpha(gpu, puppet, textures, rect, ui, sample_w)?.2),
            None => None,
        };
        let lo_a = match group.lower_mesh {
            Some(li) => Some(render_single_alpha(gpu, puppet, textures, rect, li, sample_w)?.2),
            None => None,
        };

        let met = measure_alpha_alignment(
            w,
            h,
            px_scale,
            &cav_a,
            up_a.as_deref(),
            lo_a.as_deref(),
            is_closed,
        );
        if is_primary && open_val >= 0.99 {
            open_upper_cy = met.upper_cy_px;
            open_lower_cy = met.lower_cy_px;
            open_cav_h = met.cavity_height_px;
        }
        if is_primary && is_closed {
            closed_upper_cy = met.upper_cy_px;
        }
        if group.kind == GroupKind::Eye && is_primary && open_val < 0.99 {
            // While closing an eye, lower lash must NEVER drift downward (+Y) away from upper lash
            if let (Some(base_lo), Some(cur_lo)) = (open_lower_cy, met.lower_cy_px) {
                let downward_drift = cur_lo - base_lo;
                if downward_drift > worst_lo_wrong_dir.0 {
                    worst_lo_wrong_dir = (downward_drift, pose_lbl.clone());
                }
            }
            // While closing an eye, upper lash must NEVER move upward (-Y) away from closing line
            if let (Some(base_up), Some(cur_up)) = (open_upper_cy, met.upper_cy_px) {
                let upward_drift = base_up - cur_up;
                if upward_drift > worst_up_wrong_dir.0 {
                    worst_up_wrong_dir = (upward_drift, pose_lbl.clone());
                }
            }
        }
        if met.closed_leak_px2 > worst_closed.0 {
            worst_closed = (met.closed_leak_px2, pose_lbl.clone());
        }
        if met.closed_double_line_px > worst_double_line.0 {
            worst_double_line = (met.closed_double_line_px, pose_lbl.clone());
        }
        if met.upper_leak_px > worst_up_leak.0 {
            worst_up_leak = (met.upper_leak_px, pose_lbl.clone());
        }
        if met.lower_leak_px > worst_lo_leak.0 {
            worst_lo_leak = (met.lower_leak_px, pose_lbl.clone());
        }
        if met.upper_gap_px > worst_up_gap.0 {
            worst_up_gap = (met.upper_gap_px, pose_lbl.clone());
        }
        if met.lower_gap_px > worst_lo_gap.0 {
            worst_lo_gap = (met.lower_gap_px, pose_lbl);
        }
    }

    // Track closed full-composite under-eye residue (catches lower-lash shadow baked into cheek_blush/face_base!)
    if group.kind == GroupKind::Eye
        && let (Some(u_idx), Some(lo_open_y)) = (group.upper_mesh, open_lower_cy)
    {
        doc.reset_params(puppet);
        doc.apply_params(puppet, &[(open_p.clone(), 0.0)])?;
        puppet.update();
        if let Some(residue_drop) = measure_closed_under_eye_residue(
            doc, gpu, textures, puppet, rect, sample_w, px_scale, u_idx, lo_open_y,
        )? && residue_drop >= 14.0
        {
            out.push(Finding {
                severity: Severity::Error,
                code: "eye-closed-residue",
                target: group.label.clone(),
                message: format!(
                    "dark lower-lash/eye residue (luma drop -{residue_drop:.1}) remains visible below closed eye at {open_p}=0 (check cheek_blush / face_base for baked under-eye pixels)"
                ),
            });
        }
    }

    let prefix = match group.kind {
        GroupKind::Eye => "eye",
        GroupKind::Mouth => "mouth",
    };
    if worst_closed.0 > 4.0 {
        out.push(Finding {
            severity: Severity::Error,
            code: if group.kind == GroupKind::Eye {
                "eye-closed-leak"
            } else {
                "mouth-closed-leak"
            },
            target: group.label.clone(),
            message: format!(
                "{prefix} sclera/cavity leaks {:.1}px^2 while closed at {}",
                worst_closed.0, worst_closed.1
            ),
        });
    }
    if worst_double_line.0 > 4.5 {
        out.push(Finding {
            severity: Severity::Error,
            code: if group.kind == GroupKind::Eye {
                "eye-closed-double-line"
            } else {
                "mouth-closed-double-line"
            },
            target: group.label.clone(),
            message: format!(
                "{prefix} lower lash/lip left behind {:.1}px below upper line while closed at {} (converge to closing curve and fade opacity to 0)",
                worst_double_line.0, worst_double_line.1
            ),
        });
    }
    if group.kind == GroupKind::Eye && worst_lo_wrong_dir.0 > 2.0 {
        out.push(Finding {
            severity: Severity::Error,
            code: "eye-lower-lash-wrong-dir",
            target: group.label.clone(),
            message: format!(
                "lower lash drifted downward +{:.1}px while closing at {} (sign inverted; must move upward toward closing line)",
                worst_lo_wrong_dir.0, worst_lo_wrong_dir.1
            ),
        });
    }
    if group.kind == GroupKind::Eye && worst_up_wrong_dir.0 > 2.0 {
        out.push(Finding {
            severity: Severity::Error,
            code: "eye-upper-lash-wrong-dir",
            target: group.label.clone(),
            message: format!(
                "upper lash drifted upward -{:.1}px while closing at {} (must move downward toward closing line)",
                worst_up_wrong_dir.0, worst_up_wrong_dir.1
            ),
        });
    }
    if group.kind == GroupKind::Eye
        && open_cav_h >= 8.0
        && let (Some(u_open), Some(u_closed)) = (open_upper_cy, closed_upper_cy)
    {
        let drop_px = u_closed - u_open;
        let min_drop = (open_cav_h * 0.18).max(2.5);
        if drop_px < min_drop {
            out.push(Finding {
                severity: Severity::Error,
                code: "eye-lash-not-closing",
                target: group.label.clone(),
                message: format!(
                    "upper lash only dropped {:.1}px when closing (expected >= {:.1}px for {:.1}px open eye)",
                    drop_px, min_drop, open_cav_h
                ),
            });
        }
    }
    if worst_up_leak.0 > 3.0 {
        out.push(Finding {
            severity: Severity::Error,
            code: if group.kind == GroupKind::Eye { "eye-upper-leak" } else { "mouth-upper-leak" },
            target: group.label.clone(),
            message: format!(
                "{prefix} sclera/cavity protrudes {:.1}px above upper lash/lip at {}",
                worst_up_leak.0, worst_up_leak.1
            ),
        });
    }
    if worst_lo_leak.0 > 3.0 {
        out.push(Finding {
            severity: Severity::Error,
            code: if group.kind == GroupKind::Eye { "eye-lower-leak" } else { "mouth-lower-leak" },
            target: group.label.clone(),
            message: format!(
                "{prefix} sclera/cavity protrudes {:.1}px below lower lash/lip at {}",
                worst_lo_leak.0, worst_lo_leak.1
            ),
        });
    }
    if worst_up_gap.0 > 4.5 || worst_lo_gap.0 > 4.5 {
        let (gap, pose) =
            if worst_up_gap.0 >= worst_lo_gap.0 { worst_up_gap } else { worst_lo_gap };
        out.push(Finding {
            severity: Severity::Error,
            code: if group.kind == GroupKind::Eye { "eye-line-gap" } else { "mouth-line-gap" },
            target: group.label.clone(),
            message: format!(
                "{prefix} lash/lip line detaches {:.1}px from sclera/cavity at {pose}",
                gap
            ),
        });
    }

    Ok(())
}

/// Detect dark lower-lash / eye-shadow residue baked into non-eye layers (such as
/// `cheek_blush` or `face_base`) that stays visible below the closed eyelid at `open = 0`.
/// Renders the composite WITHOUT the eye's `upper_mesh` and compares the luminance along
/// the former open `lower_lash` band against clean skin right above/below it.
#[allow(clippy::too_many_arguments)]
fn measure_closed_under_eye_residue(
    doc: &Doc,
    gpu: &mut Option<GpuOffscreen>,
    textures: &[TexData],
    puppet: &Puppet,
    rect: ViewRect,
    sample_w: u32,
    px_scale: f32,
    upper_mesh: usize,
    open_lower_cy_px: f32,
) -> Result<Option<f32>, String> {
    let mut keep = HashSet::with_capacity(doc.payload.model.art_meshes.len());
    for mi in 0..doc.payload.model.art_meshes.len() {
        if mi != upper_mesh {
            keep.insert(mi);
        }
    }
    let (w, h, mut rgba) = draw_frame(gpu, puppet, textures, sample_w, rect, Some(&keep), 1)?;
    apply_bg(&mut rgba, Bg::Color([255, 255, 255, 255]));
    let wi = w as usize;
    let hi = h as usize;
    if wi < 12 || hi < 12 {
        return Ok(None);
    }

    // Center horizontal band (30%..70% of crop width) avoids outer jawline/hair borders
    let x0 = (wi * 3) / 10;
    let x1 = (wi * 7) / 10;
    let cy_row = (open_lower_cy_px / px_scale).round() as isize;
    let band_half = ((2.5 / px_scale).ceil() as isize).max(1);
    let ref_off = ((6.0 / px_scale).ceil() as isize).max(3);

    let row_luma = |y: isize| -> Option<f32> {
        if y < 0 || y >= hi as isize {
            return None;
        }
        let yu = y as usize;
        let mut vals = Vec::with_capacity(x1.saturating_sub(x0));
        for x in x0..x1 {
            let off = (yu * wi + x) * 4;
            let Some(px) = rgba.get(off..off + 4) else { continue };
            let r = f32::from(px.first().copied().unwrap_or(255));
            let g = f32::from(px.get(1).copied().unwrap_or(255));
            let b = f32::from(px.get(2).copied().unwrap_or(255));
            vals.push(0.299 * r + 0.587 * g + 0.114 * b);
        }
        if vals.is_empty() {
            return None;
        }
        // Use 20th-percentile luminance across the horizontal eye span to detect localized dark strokes
        vals.sort_by(f32::total_cmp);
        vals.get(vals.len() / 5).copied()
    };

    let mut min_band = f32::MAX;
    for y in (cy_row - band_half)..=(cy_row + band_half) {
        if let Some(l) = row_luma(y) {
            min_band = min_band.min(l);
        }
    }
    let Some(above) = row_luma(cy_row - ref_off) else { return Ok(None) };
    let Some(below) = row_luma(cy_row + ref_off) else { return Ok(None) };
    if !min_band.is_finite() {
        return Ok(None);
    }
    let skin_ref = above.min(below);
    let drop = (skin_ref - min_band).max(0.0);
    Ok(Some(drop))
}

// ---------------------------------------------------------------------------
// Anatomical Joint Continuity Check (`joint-detach`)
// ---------------------------------------------------------------------------

fn mesh_canvas_aabb(puppet: &Puppet, mesh_idx: usize) -> Option<[f32; 4]> {
    let c = puppet.model().canvas;
    let d = puppet.drawables().find(|d| d.mesh == mesh_idx)?;
    if d.opacity <= 0.01 {
        return None;
    }
    let (mut x0, mut y0, mut x1, mut y1) = (f32::MAX, f32::MAX, f32::MIN, f32::MIN);
    for p in d.positions.as_chunks::<2>().0 {
        let px = c.origin_x + p[0] * c.pixels_per_unit;
        let py = c.origin_y + p[1] * c.pixels_per_unit;
        x0 = x0.min(px);
        y0 = y0.min(py);
        x1 = x1.max(px);
        y1 = y1.max(py);
    }
    if x0 >= x1 || y0 >= y1 { None } else { Some([x0, y0, x1, y1]) }
}

fn aabb_gap_px(a: [f32; 4], b: [f32; 4]) -> f32 {
    let dx = (a[0] - b[2]).max(b[0] - a[2]).max(0.0);
    let dy = (a[1] - b[3]).max(b[1] - a[3]).max(0.0);
    (dx * dx + dy * dy).sqrt()
}

fn check_joint_continuity(
    doc: &Doc,
    puppet: &mut Puppet,
    out: &mut Vec<Finding>,
) -> Result<(), String> {
    let find_first = |pred: &dyn Fn(&str) -> bool| find_mesh_by_pred(doc, pred);

    let face = find_first(&|n| n.contains("face_base") || n == "facebase" || n == "meshface");
    let neck = find_first(&|n| n == "neck" || n.ends_with("_neck") || n == "meshneck");
    let torso = find_first(&|n| {
        n.contains("torso") || n == "bodytorso" || n == "body_torso" || n == "meshbody"
    });
    let obi = find_first(&|n| n.contains("obi") || n.contains("waist"));
    let skirt = find_first(&|n| n.contains("skirt_front") || n == "skirtfront");
    let side_in_r = find_first(&|n| n.contains("side_inner") && mesh_side(n) == Some('R'));
    let side_lo_r = find_first(&|n| n.contains("side_long") && mesh_side(n) == Some('R'));
    let side_in_l = find_first(&|n| n.contains("side_inner") && mesh_side(n) == Some('L'));
    let side_lo_l = find_first(&|n| n.contains("side_long") && mesh_side(n) == Some('L'));

    let mut pairs: Vec<(&'static str, usize, usize)> = Vec::new();
    if let (Some(a), Some(b)) = (neck, face) {
        pairs.push(("neck-face", a, b));
    }
    if let (Some(a), Some(b)) = (neck, torso) {
        pairs.push(("neck-torso", a, b));
    }
    if let (Some(a), Some(b)) = (torso, obi) {
        pairs.push(("torso-obi", a, b));
    }
    if let (Some(a), Some(b)) = (obi, skirt) {
        pairs.push(("obi-skirt", a, b));
    }
    if let (Some(a), Some(b)) = (side_in_r, side_lo_r) {
        pairs.push(("side-hair-R", a, b));
    }
    if let (Some(a), Some(b)) = (side_in_l, side_lo_l) {
        pairs.push(("side-hair-L", a, b));
    }
    if pairs.is_empty() {
        return Ok(());
    }

    // Filter to pairs that actually touch/overlap in rest pose
    doc.reset_params(puppet);
    puppet.update();
    let active_pairs: Vec<(&'static str, usize, usize)> = pairs
        .into_iter()
        .filter(|&(_, a, b)| {
            matches!(
                (mesh_canvas_aabb(puppet, a), mesh_canvas_aabb(puppet, b)),
                (Some(ba), Some(bb)) if aabb_gap_px(ba, bb) <= 1.0
            )
        })
        .collect();
    if active_pairs.is_empty() {
        return Ok(());
    }

    // Build extreme pose sweep from available head/body/hair parameters
    let sweep_ids = [
        "ParamAngleX",
        "ParamAngleY",
        "ParamAngleZ",
        "ParamBodyAngleX",
        "ParamBodyAngleZ",
        "ParamHairSide",
    ];
    let mut poses: Vec<(String, Vec<(String, f32)>)> = Vec::new();
    for id in sweep_ids {
        if let Some(p) = doc.payload.model.parameters.iter().find(|p| p.id.eq_ignore_ascii_case(id))
        {
            if (p.min - p.default).abs() > 1e-3 {
                poses.push((format!("{}={}", p.id, p.min), vec![(p.id.clone(), p.min)]));
            }
            if (p.max - p.default).abs() > 1e-3 {
                poses.push((format!("{}={}", p.id, p.max), vec![(p.id.clone(), p.max)]));
            }
        }
    }
    if poses.is_empty() {
        return Ok(());
    }

    let mut worst: Vec<(f32, String)> = vec![(0.0, String::new()); active_pairs.len()];
    for (lbl, kv) in &poses {
        doc.reset_params(puppet);
        doc.apply_params(puppet, kv)?;
        puppet.update();
        for (idx, &(_, a, b)) in active_pairs.iter().enumerate() {
            if let (Some(ba), Some(bb)) = (mesh_canvas_aabb(puppet, a), mesh_canvas_aabb(puppet, b))
            {
                let gap = aabb_gap_px(ba, bb);
                if let Some(slot) = worst.get_mut(idx)
                    && gap > slot.0
                {
                    *slot = (gap, lbl.clone());
                }
            }
        }
    }

    for ((label, _, _), (gap, pose)) in active_pairs.into_iter().zip(worst) {
        if gap > 2.5 {
            out.push(Finding {
                severity: Severity::Error,
                code: "joint-detach",
                target: label.into(),
                message: format!(
                    "coupled meshes separated by {gap:.1}px gap at {pose} (check parent hierarchy / shared C1 warp)"
                ),
            });
        }
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Anatomical Draw-Order Check (`layer-order`)
// ---------------------------------------------------------------------------

fn check_anatomical_layer_order(
    doc: &Doc,
    puppet: &mut Puppet,
    gpu: &mut Option<GpuOffscreen>,
    textures: &[TexData],
    groups: &[ContourGroup],
    out: &mut Vec<Finding>,
) -> Result<(), String> {
    doc.reset_params(puppet);
    puppet.update();

    let n = doc.payload.model.art_meshes.len();
    let mut rank: Vec<Option<usize>> = vec![None; n];
    for (r, d) in puppet.drawables().enumerate() {
        if let Some(slot) = rank.get_mut(d.mesh) {
            *slot = Some(r);
        }
    }
    let rank_of = |idx: usize| rank.get(idx).copied().flatten();

    let find_first = |pred: &dyn Fn(&str) -> bool| find_mesh_by_pred(doc, pred);
    let face = find_first(&|s| s.contains("face_base") || s == "facebase" || s == "meshface");
    let neck = find_first(&|s| s == "neck" || s.ends_with("_neck") || s == "meshneck");
    let torso = find_first(&|s| {
        s.contains("torso") || s == "bodytorso" || s == "body_torso" || s == "meshbody"
    });
    let hair_back =
        find_first(&|s| s.contains("hair_back_base") || s == "hair_back" || s == "backhair");
    let ear_r =
        find_first(&|s| s.contains("ear") && !s.contains("tear") && mesh_side(s) == Some('R'));
    let ear_l =
        find_first(&|s| s.contains("ear") && !s.contains("tear") && mesh_side(s) == Some('L'));

    let mut strict_pairs: Vec<(&'static str, usize, usize)> = Vec::new();
    if let (Some(b), Some(f)) = (neck, face) {
        strict_pairs.push(("neck-above-face", b, f));
    }
    if let (Some(b), Some(f)) = (ear_r, face) {
        strict_pairs.push(("earR-above-face", b, f));
    }
    if let (Some(b), Some(f)) = (ear_l, face) {
        strict_pairs.push(("earL-above-face", b, f));
    }
    if let (Some(b), Some(f)) = (hair_back, face) {
        strict_pairs.push(("hair-back-above-face", b, f));
    }
    if let (Some(b), Some(f)) = (hair_back, torso) {
        strict_pairs.push(("hair-back-above-torso", b, f));
    }
    for g in groups {
        if g.kind == GroupKind::Eye
            && let Some(u) = g.upper_mesh
        {
            strict_pairs.push(("sclera-above-upper-lash", g.cavity_mesh, u));
        }
    }

    for (code_lbl, back_idx, front_idx) in strict_pairs {
        let (Some(rb), Some(rf)) = (rank_of(back_idx), rank_of(front_idx)) else { continue };
        let overlap = matches!(
            (mesh_canvas_aabb(puppet, back_idx), mesh_canvas_aabb(puppet, front_idx)),
            (Some(ba), Some(bb)) if aabb_gap_px(ba, bb) <= 1.0
        );
        if overlap && rb > rf {
            out.push(Finding {
                severity: Severity::Error,
                code: "layer-order",
                target: code_lbl.into(),
                message: format!(
                    "`{}` (rank {rb}) renders in front of `{}` (rank {rf}); move it lower in draw order",
                    doc.mesh_name(back_idx),
                    doc.mesh_name(front_idx)
                ),
            });
        }
    }

    // Flag `neck` drawn in front of `torso` when opaque neck pixels cover >=20% of neck area
    // over opaque torso/collar pixels (avoids false positives on transparent V-neck cutouts).
    if let (Some(nk), Some(tr)) = (neck, torso)
        && let (Some(rn), Some(rt)) = (rank_of(nk), rank_of(tr))
        && rn > rt
        && let Some(rect) = mesh_canvas_bbox(puppet, &[nk])
    {
        let (w, h, nk_a) = render_single_alpha(gpu, puppet, textures, rect, nk, 96)?;
        let (_, _, tr_a) = render_single_alpha(gpu, puppet, textures, rect, tr, 96)?;
        let total_px = (w as usize) * (h as usize);
        let mut nk_opaque = 0usize;
        let mut both_opaque = 0usize;
        for i in 0..total_px {
            if nk_a.get(i).copied().unwrap_or(0) >= 128 {
                nk_opaque += 1;
                if tr_a.get(i).copied().unwrap_or(0) >= 128 {
                    both_opaque += 1;
                }
            }
        }
        if nk_opaque > 0 && (both_opaque as f32) / (nk_opaque as f32) >= 0.20 {
            let pct = 100.0 * (both_opaque as f32) / (nk_opaque as f32);
            out.push(Finding {
                severity: Severity::Error,
                code: "layer-order",
                target: "neck-above-torso".into(),
                message: format!(
                    "`{}` (rank {rn}) renders in front of `{}` (rank {rt}) covering {pct:.0}% of neck over opaque collar/torso; place neck behind torso",
                    doc.mesh_name(nk),
                    doc.mesh_name(tr)
                ),
            });
        }
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// 3c. Motion Quality Gates: Draw-Order Flicker, Physics Stability & Seam Gaps
// ---------------------------------------------------------------------------

fn check_draw_order_stability(doc: &Doc, puppet: &mut Puppet, out: &mut Vec<Finding>) {
    let params = &doc.payload.model.parameters;
    if params.is_empty() || doc.payload.model.art_meshes.len() < 2 {
        return;
    }
    let mut active_params: Vec<usize> = Vec::new();
    for id in ["ParamAngleX", "ParamAngleY", "ParamAngleZ", "ParamBodyAngleX", "ParamBodyAngleZ"] {
        if let Some(pi) = doc.find_param(id)
            && !active_params.contains(&pi)
        {
            active_params.push(pi);
            if active_params.len() == 3 {
                break;
            }
        }
    }
    if active_params.is_empty() {
        for pi in 0..params.len().min(3) {
            active_params.push(pi);
        }
    }

    let n_meshes = doc.payload.model.art_meshes.len();
    let mut prev_rank: Vec<Option<usize>> = vec![None; n_meshes];
    let mut prev_dir: Vec<i8> = vec![0; n_meshes];
    let mut reversals: Vec<u32> = vec![0; n_meshes];

    let steps = 24usize;
    for s in 0..steps {
        doc.reset_params(puppet);
        let u = (s as f32 + 0.37) / (steps as f32);
        for (k, &pi) in active_params.iter().enumerate() {
            if let Some(p) = params.get(pi) {
                let phase = (u + (k as f32) * 0.13) % 1.0;
                let v = p.min + (p.max - p.min) * (0.15 + 0.70 * phase);
                puppet.set_value(pi, v);
            }
        }
        puppet.update();
        let mut cur_rank: Vec<Option<usize>> = vec![None; n_meshes];
        for (rank, d) in puppet.drawables().enumerate() {
            if d.opacity > 0.01
                && let Some(slot) = cur_rank.get_mut(d.mesh)
            {
                *slot = Some(rank);
            }
        }
        if s > 0 {
            for mi in 0..n_meshes {
                let pr = prev_rank.get(mi).copied().flatten();
                let cr = cur_rank.get(mi).copied().flatten();
                if let (Some(pr), Some(cr)) = (pr, cr)
                    && pr != cr
                {
                    let dir = if cr > pr { 1i8 } else { -1i8 };
                    if let Some(pd) = prev_dir.get_mut(mi) {
                        if *pd != 0
                            && *pd != dir
                            && let Some(rv) = reversals.get_mut(mi)
                        {
                            *rv += 1;
                        }
                        *pd = dir;
                    }
                }
            }
        }
        prev_rank = cur_rank;
    }

    let mut flagged = 0usize;
    for (mi, &rev) in reversals.iter().enumerate() {
        if rev >= 3 {
            flagged += 1;
            if flagged <= 5 {
                out.push(Finding {
                    severity: Severity::Error,
                    code: "draw-order-flicker",
                    target: doc.mesh_name(mi).to_string(),
                    message: format!(
                        "draw order oscillated ({rev} reversals across smooth sweep); check draw-order keyforms or float rounding"
                    ),
                });
            }
        }
    }
    doc.reset_params(puppet);
    puppet.update();
}

fn check_physics_stability(doc: &Doc, out: &mut Vec<Finding>) {
    let mut puppet = doc.puppet();
    if !puppet.has_physics() {
        return;
    }
    let params = &doc.payload.model.parameters;
    let n_params = params.len();
    if n_params == 0 {
        return;
    }
    let input_params: Vec<usize> = ["ParamAngleX", "ParamAngleZ", "ParamBodyAngleX"]
        .iter()
        .filter_map(|id| doc.find_param(id))
        .collect();

    let mut prev_vals: Vec<f32> = vec![0.0; n_params];
    let mut prev_delta: Vec<f32> = vec![0.0; n_params];
    let mut nyquist_flips: Vec<u32> = vec![0; n_params];
    let mut nan_param: Option<usize> = None;

    let dt = 1.0 / 60.0;
    for step in 0..90usize {
        doc.reset_params(&mut puppet);
        let t = step as f32 * dt;
        let env = if t < 0.5 { (t / 0.5 * std::f32::consts::PI).sin() } else { 0.0 };
        for &pi in &input_params {
            if let Some(p) = params.get(pi) {
                let mid = (p.min + p.max) * 0.5;
                let half = (p.max - p.min) * 0.5;
                puppet.set_value(pi, mid + half * 0.8 * env);
            }
        }
        puppet.step_physics(dt);
        for (pi, p) in params.iter().enumerate() {
            let v = puppet.value(pi);
            if !v.is_finite() {
                nan_param = Some(pi);
                break;
            }
            if step > 0 {
                let prev = prev_vals.get(pi).copied().unwrap_or(0.0);
                let d = v - prev;
                let span = (p.max - p.min).abs().max(1e-4);
                let pd = prev_delta.get(pi).copied().unwrap_or(0.0);
                if step > 1
                    && (d * pd) < 0.0
                    && d.abs() >= span * 0.25
                    && let Some(fl) = nyquist_flips.get_mut(pi)
                {
                    *fl += 1;
                }
                if let Some(slot) = prev_delta.get_mut(pi) {
                    *slot = d;
                }
            }
            if let Some(slot) = prev_vals.get_mut(pi) {
                *slot = v;
            }
        }
        if nan_param.is_some() {
            break;
        }
    }

    if let Some(pi) = nan_param {
        out.push(Finding {
            severity: Severity::Error,
            code: "physics-stability",
            target: params.get(pi).map(|p| p.id.clone()).unwrap_or_else(|| format!("param#{pi}")),
            message: "physics simulation produced non-finite (NaN/inf) parameter value".into(),
        });
        return;
    }

    for (pi, &flips) in nyquist_flips.iter().enumerate() {
        if flips >= 12 {
            out.push(Finding {
                severity: Severity::Error,
                code: "physics-stability",
                target: params.get(pi).map(|p| p.id.clone()).unwrap_or_else(|| format!("param#{pi}")),
                message: format!(
                    "physics output oscillated violently ({flips} Nyquist reversals); reduce mobility/acceleration/scale"
                ),
            });
        }
    }
}

fn check_motion_seam_gaps(
    doc: &Doc,
    puppet: &mut Puppet,
    gpu: &mut Option<GpuOffscreen>,
    textures: &[TexData],
    out: &mut Vec<Finding>,
) -> Result<(), String> {
    let mut core_set = HashSet::new();
    for (mi, _) in doc.payload.model.art_meshes.iter().enumerate() {
        let name = doc.mesh_name(mi).to_ascii_lowercase();
        let is_core = (name.contains("face_base")
            || name.contains("facebase")
            || name == "face"
            || name.contains("neck")
            || name.contains("torso")
            || name.contains("kimono")
            || name.contains("obi")
            || name.contains("body"))
            && !name.contains("hair")
            && !name.contains("arm")
            && !name.contains("hand")
            && !name.contains("sleeve")
            && !name.contains("ribbon")
            && !name.contains("eye")
            && !name.contains("mouth")
            && !name.contains("shadow")
            && !name.contains("blush")
            && !name.contains("ear");
        if is_core {
            core_set.insert(mi);
        }
    }
    if core_set.len() < 2 {
        return Ok(());
    }

    let core_list: Vec<usize> = core_set.iter().copied().collect();
    doc.reset_params(puppet);
    puppet.update();
    let Some(rect) = mesh_canvas_bbox(puppet, &core_list) else {
        return Ok(());
    };
    let count_enclosed_holes = |rgba: &[u8], w: u32, h: u32| -> usize {
        let (wu, hu) = (w as usize, h as usize);
        let total = wu * hu;
        let solid: Vec<bool> =
            (0..total).map(|i| rgba.get(i * 4 + 3).copied().unwrap_or(0) >= 64).collect();
        let mut exterior = vec![false; total];
        let mut stack = Vec::with_capacity(wu * 2 + hu * 2);
        let try_seed = |idx: usize, ext: &mut [bool], st: &mut Vec<usize>| {
            if !solid.get(idx).copied().unwrap_or(true)
                && let Some(e) = ext.get_mut(idx)
                && !*e
            {
                *e = true;
                st.push(idx);
            }
        };
        for x in 0..wu {
            for y in [0, hu.saturating_sub(1)] {
                try_seed(y * wu + x, &mut exterior, &mut stack);
            }
        }
        for y in 0..hu {
            for x in [0, wu.saturating_sub(1)] {
                try_seed(y * wu + x, &mut exterior, &mut stack);
            }
        }
        while let Some(idx) = stack.pop() {
            let x = idx % wu;
            let y = idx / wu;
            for (nx, ny) in [(x.wrapping_sub(1), y), (x + 1, y), (x, y.wrapping_sub(1)), (x, y + 1)]
            {
                if nx < wu && ny < hu {
                    try_seed(ny * wu + nx, &mut exterior, &mut stack);
                }
            }
        }
        solid.iter().zip(exterior.iter()).filter(|&(&s, &e)| !s && !e).count()
    };

    let (w0, h0, rest_rgba) = draw_frame(gpu, puppet, textures, 220, rect, Some(&core_set), 1)?;
    let rest_holes = count_enclosed_holes(&rest_rgba, w0, h0);

    let has = |id: &str| doc.find_param(id).is_some();
    let mut poses: Vec<(&str, String)> = Vec::new();
    if has("ParamAngleX") || has("ParamAngleZ") {
        let mut left = Vec::new();
        let mut right = Vec::new();
        if has("ParamAngleX") {
            left.push("ParamAngleX=-28");
            right.push("ParamAngleX=28");
        }
        if has("ParamAngleZ") {
            left.push("ParamAngleZ=-20");
            right.push("ParamAngleZ=20");
        }
        if has("ParamBodyAngleZ") {
            left.push("ParamBodyAngleZ=-8");
            right.push("ParamBodyAngleZ=8");
        }
        poses.push(("motion-left", left.join(",")));
        poses.push(("motion-right", right.join(",")));
    }
    if has("ParamAngleY") {
        poses.push(("motion-up", "ParamAngleY=25".into()));
        poses.push(("motion-down", "ParamAngleY=-25".into()));
    }

    for (label, spec) in &poses {
        doc.reset_params(puppet);
        apply_pose_spec(doc, puppet, spec)?;
        puppet.update();
        let (wm, hm, rgba) = draw_frame(gpu, puppet, textures, 220, rect, Some(&core_set), 1)?;
        let holes = count_enclosed_holes(&rgba, wm, hm);
        if holes >= rest_holes.saturating_add(24) && holes >= rest_holes.saturating_mul(2).max(24) {
            out.push(Finding {
                severity: Severity::Error,
                code: "motion-seam-gap",
                target: (*label).into(),
                message: format!(
                    "core body silhouette opened an interior transparent seam gap during `{spec}` ({holes} hole px vs {rest_holes} at rest)"
                ),
            });
            break;
        }
    }
    doc.reset_params(puppet);
    puppet.update();
    Ok(())
}

// ---------------------------------------------------------------------------
// 3d. Layer Hygiene Gates: Pure-Black Sky Leaks & Baked Neck Chin Ghosts
// ---------------------------------------------------------------------------

/// Detect unintended pure-black (`#000000`) opaque pixel blobs/bars leaked onto light-colored
/// hair, skin, ribbon, or garment layers (typically caused by dilating alpha or running
/// `binary_fill_holes` across transparent sky pixels whose RGB is `(0, 0, 0)`).
fn check_black_sky_leaks(
    doc: &Doc,
    puppet: &mut Puppet,
    gpu: &mut Option<GpuOffscreen>,
    textures: &[TexData],
    out: &mut Vec<Finding>,
) -> Result<(), String> {
    doc.reset_params(puppet);
    puppet.update();
    let n_meshes = doc.payload.model.art_meshes.len();
    for mi in 0..n_meshes {
        let name = doc.mesh_name(mi);
        let low = name.to_ascii_lowercase();
        // Skip eyes, brows, lashes, outlines, shadows, and tiny accents
        if is_eye_or_mouth_contour(&low)
            || low.contains("iris")
            || low.contains("pupil")
            || low.contains("brow")
            || low.contains("nose")
            || low.contains("line")
            || low.contains("shadow")
            || low.contains("highlight")
        {
            continue;
        }
        let Some(rect) = mesh_canvas_bbox(puppet, &[mi]) else { continue };
        if rect.w.max(rect.h) < 36.0 {
            continue;
        }
        let mut keep = HashSet::with_capacity(1);
        keep.insert(mi);
        let (w, h, rgba) = draw_frame(gpu, puppet, textures, 140, rect, Some(&keep), 1)?;
        let total = (w as usize) * (h as usize);
        let mut lumas: Vec<u8> = Vec::new();
        let mut pure_black = 0usize;
        for idx in 0..total {
            let off = idx * 4;
            let Some(px) = rgba.get(off..off + 4) else { continue };
            let a = px.get(3).copied().unwrap_or(0);
            if a < 200 {
                continue;
            }
            let r = px.first().copied().unwrap_or(0);
            let g = px.get(1).copied().unwrap_or(0);
            let b = px.get(2).copied().unwrap_or(0);
            let l = ((u16::from(r) * 77 + u16::from(g) * 150 + u16::from(b) * 29) >> 8) as u8;
            lumas.push(l);
            if r <= 6 && g <= 6 && b <= 6 {
                pure_black += 1;
            }
        }
        if lumas.len() < 80 || pure_black < 18 {
            continue;
        }
        lumas.sort_unstable();
        let median_luma = lumas.get(lumas.len() / 2).copied().unwrap_or(0);
        // Only flag layers whose bulk color is light/pastel (median >= 120) so genuine black-haired models pass cleanly
        if median_luma >= 120 {
            out.push(Finding {
                severity: Severity::Error,
                code: "black-sky-leak",
                target: name.to_string(),
                message: format!(
                    "light layer (median luma {median_luma}) contains {pure_black} opaque pure-black (#000000) pixels (likely alpha dilation or binary_fill_holes over transparent sky)"
                ),
            });
        }
    }
    Ok(())
}

/// Detect dark horizontal/V-shaped chin outlines baked onto the upper half of an isolated `Neck`
/// mesh (becomes an unsightly double-chin outline whenever the head tilts or looks up).
fn check_neck_chin_ghost(
    doc: &Doc,
    puppet: &mut Puppet,
    gpu: &mut Option<GpuOffscreen>,
    textures: &[TexData],
    out: &mut Vec<Finding>,
) -> Result<(), String> {
    let find_first = |pred: &dyn Fn(&str) -> bool| find_mesh_by_pred(doc, pred);
    let Some(neck) = find_first(&|s| s == "neck" || s.ends_with("_neck") || s == "meshneck") else {
        return Ok(());
    };
    let Some(_face) =
        find_first(&|s| s.contains("face_base") || s == "facebase" || s == "meshface")
    else {
        return Ok(());
    };

    doc.reset_params(puppet);
    puppet.update();
    let Some(rect) = mesh_canvas_bbox(puppet, &[neck]) else {
        return Ok(());
    };
    let mut keep = HashSet::with_capacity(1);
    keep.insert(neck);
    let (w, h, mut rgba) = draw_frame(gpu, puppet, textures, 120, rect, Some(&keep), 1)?;
    let (wu, hu) = (w as usize, h as usize);
    if wu < 16 || hu < 16 {
        return Ok(());
    }

    // Find tight pixel bounds of opaque neck pixels
    let (mut x0, mut y0, mut x1, mut y1) = (wu, hu, 0usize, 0usize);
    for y in 0..hu {
        for x in 0..wu {
            let a = rgba.get((y * wu + x) * 4 + 3).copied().unwrap_or(0);
            if a >= 180 {
                x0 = x0.min(x);
                y0 = y0.min(y);
                x1 = x1.max(x);
                y1 = y1.max(y);
            }
        }
    }
    if x1 <= x0 + 8 || y1 <= y0 + 12 {
        return Ok(());
    }
    apply_bg(&mut rgba, Bg::Color([255, 255, 255, 255]));

    let nw = x1 - x0;
    let nh = y1 - y0;
    let cx0 = x0 + nw / 4;
    let cx1 = x1.saturating_sub(nw / 4);
    if cx1 <= cx0 + 4 {
        return Ok(());
    }

    let luma_at = |x: usize, y: usize| -> Option<f32> {
        let off = (y * wu + x) * 4;
        let px = rgba.get(off..off + 4)?;
        let r = f32::from(px.first().copied().unwrap_or(255));
        let g = f32::from(px.get(1).copied().unwrap_or(255));
        let b = f32::from(px.get(2).copied().unwrap_or(255));
        Some(0.299 * r + 0.587 * g + 0.114 * b)
    };

    // Baseline skin luminance from central lower-mid neck (`55%..85%` height)
    let mut base_lumas = Vec::new();
    let by0 = y0 + (nh * 55) / 100;
    let by1 = y0 + (nh * 85) / 100;
    for y in by0..by1.min(hu) {
        for x in cx0..cx1 {
            if let Some(l) = luma_at(x, y) {
                base_lumas.push(l);
            }
        }
    }
    if base_lumas.len() < 16 {
        return Ok(());
    }
    base_lumas.sort_by(f32::total_cmp);
    let skin_ref = base_lumas.get(base_lumas.len() / 2).copied().unwrap_or(220.0);
    if skin_ref < 140.0 {
        return Ok(());
    }

    // Scan upper central neck (`8%..48%` height) for a sharp dark chin-outline band
    // (drop >= 62 luma across >= 35% of central neck width — far darker than soft ~15-30 luma chin shadows)
    let uy0 = y0 + (nh * 8) / 100;
    let uy1 = y0 + (nh * 48) / 100;
    let span = (cx1 - cx0) as f32;
    let mut worst_ratio = 0.0f32;
    for y in uy0..uy1.min(hu) {
        let mut dark_cols = 0usize;
        for x in cx0..cx1 {
            if let Some(l) = luma_at(x, y)
                && (skin_ref - l) >= 62.0
            {
                dark_cols += 1;
            }
        }
        let ratio = (dark_cols as f32) / span;
        if ratio > worst_ratio {
            worst_ratio = ratio;
        }
    }
    if worst_ratio >= 0.35 {
        out.push(Finding {
            severity: Severity::Error,
            code: "neck-chin-ghost",
            target: doc.mesh_name(neck).to_string(),
            message: format!(
                "dark horizontal chin outline detected across {:.0}% of upper `{}` mesh (remove baked chin lineart from Neck so head turns/tilts never show a double chin)",
                worst_ratio * 100.0,
                doc.mesh_name(neck)
            ),
        });
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// 1-Shot Auto-Cropped Face Alignment Verification Sheet (`--sheet`)
// ---------------------------------------------------------------------------

fn render_alignment_sheet(
    doc: &Doc,
    puppet: &mut Puppet,
    gpu: &mut Option<GpuOffscreen>,
    textures: &[TexData],
    groups: &[ContourGroup],
    out_path: &PathBuf,
    total_w: u32,
) -> Result<(), String> {
    doc.reset_params(puppet);
    puppet.update();

    let mut focus_meshes = Vec::new();
    for g in groups {
        focus_meshes.push(g.cavity_mesh);
        if let Some(u) = g.upper_mesh {
            focus_meshes.push(u);
        }
        if let Some(l) = g.lower_mesh {
            focus_meshes.push(l);
        }
    }
    let rect = if let Some(r) = mesh_canvas_bbox(puppet, &focus_meshes) {
        r
    } else {
        let c = puppet.model().canvas;
        ViewRect { x0: 0.0, y0: 0.0, w: c.width.max(1.0), h: c.height.max(1.0) }
    };

    // Build 8 high-signal alignment poses automatically from available params
    let has = |id: &str| doc.find_param(id).is_some();
    let mut poses = vec!["default".to_string()];
    if has("ParamEyeLOpen") && has("ParamEyeROpen") {
        poses.push("ParamEyeLOpen=0.5,ParamEyeROpen=0.5".into());
        poses.push("ParamEyeLOpen=0.25,ParamEyeROpen=0.25".into());
        poses.push("ParamEyeLOpen=0,ParamEyeROpen=0".into());
        if has("ParamEyeLSmile") && has("ParamEyeRSmile") {
            poses.push("ParamEyeLOpen=0,ParamEyeROpen=0,ParamEyeLSmile=1,ParamEyeRSmile=1".into());
        }
    }
    if has("ParamMouthOpenY") {
        if has("ParamMouthForm") {
            poses.push("ParamMouthOpenY=0,ParamMouthForm=1".into());
            poses.push("ParamMouthOpenY=0,ParamMouthForm=-1".into());
            poses.push("ParamMouthOpenY=0.7,ParamMouthForm=-0.5".into());
        } else {
            poses.push("ParamMouthOpenY=0".into());
            poses.push("ParamMouthOpenY=0.5".into());
            poses.push("ParamMouthOpenY=1".into());
        }
    }

    let cols = 4u32.min(poses.len().max(1) as u32);
    let rows = (poses.len() as u32).div_ceil(cols);
    let pad = 4u32;
    let total_w = total_w.clamp(128, 2048);
    let tile_w = ((total_w.saturating_sub(pad * cols.saturating_sub(1))) / cols).max(64);

    let mut tiles = Vec::with_capacity(poses.len());
    for spec in &poses {
        doc.reset_params(puppet);
        apply_pose_spec(doc, puppet, spec)?;
        puppet.update();
        let (tw, th, mut rgba) = draw_frame(gpu, puppet, textures, tile_w, rect, None, 2)?;
        apply_bg(&mut rgba, Bg::Color([255, 255, 255, 255]));
        tiles.push((tw, th, rgba));
    }

    let cell_w = tiles.iter().map(|t| t.0).max().unwrap_or(tile_w);
    let cell_h = tiles.iter().map(|t| t.1).max().unwrap_or(tile_w);
    let out_w = cols * cell_w + pad * cols.saturating_sub(1);
    let out_h = rows * cell_h + pad * rows.saturating_sub(1);
    let mut canvas = vec![255u8; (out_w as usize) * (out_h as usize) * 4];

    for (idx, (tw, th, tpx)) in tiles.into_iter().enumerate() {
        let col = (idx as u32) % cols;
        let row = (idx as u32) / cols;
        let ox = (col * (cell_w + pad)) as usize;
        let oy = (row * (cell_h + pad)) as usize;
        for y in 0..(th as usize) {
            let src_off = y * (tw as usize) * 4;
            let dst_off = ((oy + y) * (out_w as usize) + ox) * 4;
            let row_bytes = (tw as usize) * 4;
            if let (Some(src), Some(dst)) = (
                tpx.get(src_off..src_off + row_bytes),
                canvas.get_mut(dst_off..dst_off + row_bytes),
            ) {
                dst.copy_from_slice(src);
            }
        }
    }

    if let Some(parent) = out_path.parent()
        && !parent.as_os_str().is_empty()
    {
        std::fs::create_dir_all(parent).map_err(|e| format!("{}: {e}", parent.display()))?;
    }
    let img = image::RgbaImage::from_raw(out_w, out_h, canvas)
        .ok_or_else(|| "internal sheet buffer error".to_string())?;
    img.save(out_path).map_err(|e| format!("{}: {e}", out_path.display()))
}
