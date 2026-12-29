//! Automated headless rig & contour-alignment quality gate (`kukuri check`).
//!
//! Catches common low-quality Live2D rigging defects mathematically and via
//! isolated offscreen alpha contours in <1s with minimal token output:
//! - Eye/mouth closed-state sclera/cavity leaks (`eye-closed-leak`, `mouth-closed-leak`)
//! - Mid-blink / mid-speech eyelid & lip misalignment (`eye-upper-leak`, `eye-lower-leak`,
//!   `eye-line-gap`, `mouth-upper-leak`, `mouth-lower-leak`, `mouth-line-gap`)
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
        id.starts_with("paramhair") || id.starts_with("paramribbon")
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
        || low.contains("sclera")
        || low.contains("upperlash")
        || low.contains("lowerlash")
        || low.contains("eyelid")
        || low.contains("mouthcavity")
        || low.contains("mouthinside")
        || low.contains("mouthupperlip")
        || low.contains("mouthlowerlip")
        || low.contains("upperlip")
        || low.contains("lowerlip")
}

fn mesh_side(low: &str) -> Option<char> {
    if low.ends_with('l') || low.ends_with("_l") || low.contains("left") {
        Some('L')
    } else if low.ends_with('r') || low.ends_with("_r") || low.contains("right") {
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
                    || n.contains("eyelid_up")
                    || (n.contains("eyelash") && !n.contains("lower")))
                    && mesh_side(n) == Some(side)
            });
            let lo = find_mesh_by_pred(doc, |n| {
                (n.contains("lowerlash")
                    || n.contains("lower_lash")
                    || n.contains("eyelidlower")
                    || n.contains("eyelashlower")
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
    upper_leak_px: f32,
    lower_leak_px: f32,
    upper_gap_px: f32,
    lower_gap_px: f32,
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
    }
    let mut poses: Vec<CheckPose> = Vec::new();
    match group.kind {
        GroupKind::Eye => {
            for &ov in &[0.0f32, 0.25, 0.5, 0.75, 1.0] {
                poses.push(CheckPose {
                    label: format!("{open_p}={ov}"),
                    params: vec![(open_p.clone(), ov)],
                    is_closed: ov <= 0.001,
                });
            }
            if let Some(sp) = &group.secondary_param {
                for &ov in &[0.0f32, 1.0] {
                    poses.push(CheckPose {
                        label: format!("{open_p}={ov},{sp}=1"),
                        params: vec![(open_p.clone(), ov), (sp.clone(), 1.0)],
                        is_closed: ov <= 0.001,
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
            for &ov in &[0.0f32, 0.4, 0.85, 1.0] {
                for &fv in &forms {
                    let mut kv = vec![(open_p.clone(), ov)];
                    let lbl = if let (Some(fp), Some(v)) = (&group.secondary_param, fv) {
                        kv.push((fp.clone(), v));
                        format!("{open_p}={ov},{fp}={v}")
                    } else {
                        format!("{open_p}={ov}")
                    };
                    poses.push(CheckPose { label: lbl, params: kv, is_closed: ov <= 0.001 });
                }
            }
        }
    }

    let mut worst_closed = (0.0f32, String::new());
    let mut worst_up_leak = (0.0f32, String::new());
    let mut worst_lo_leak = (0.0f32, String::new());
    let mut worst_up_gap = (0.0f32, String::new());
    let mut worst_lo_gap = (0.0f32, String::new());

    for pose in poses {
        let (pose_lbl, kv, is_closed) = (pose.label, pose.params, pose.is_closed);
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
        if met.closed_leak_px2 > worst_closed.0 {
            worst_closed = (met.closed_leak_px2, pose_lbl.clone());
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
