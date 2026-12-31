//! Part editing, rigging, batch JSON patching, and export operations.
//!
//! Both direct CLI subcommands (`part`, `rig`) and batch `patch` execute
//! through the same `Op` enum so agents can either run one-liners or bundle
//! dozens of edits into a single CLI call.

use std::collections::BTreeMap;
use std::path::Path;

use ayatsuri_core::edit::{self, ColorKind, NewDeformer, Target};
use ayatsuri_core::keyform;
use ayatsuri_core::palette::{self, Drop as PaletteDrop, Row};
use ayatsuri_format::model::{DeformerKind, flags};
use ayatsuri_import::{Cmo3Export, ExportVersion};
use serde::Deserialize;
use serde_json::{Value, json};

use crate::doc::Doc;

#[derive(Debug, Clone, Deserialize)]
#[serde(tag = "op", rename_all = "kebab-case")]
pub enum Op {
    // ---- Part & Mesh editing ----
    CreatePart {
        id: String,
        #[serde(default)]
        name: Option<String>,
        #[serde(default)]
        parent: Option<String>,
        #[serde(default)]
        children: Vec<String>,
        #[serde(default)]
        order: Option<f32>,
    },
    DeletePart {
        target: String,
        #[serde(default)]
        with_meshes: bool,
    },
    DeleteMesh {
        targets: Vec<String>,
    },
    MovePart {
        target: String,
        /// Destination part id/name, or null/empty for top-level root.
        #[serde(default)]
        to: Option<String>,
    },
    Rename {
        target: String,
        #[serde(default)]
        id: Option<String>,
        #[serde(default)]
        name: Option<String>,
    },
    Show {
        target: String,
    },
    Hide {
        target: String,
    },
    SetOpacity {
        target: String,
        opacity: f32,
        #[serde(default)]
        params: Option<BTreeMap<String, f32>>,
    },
    SetOrder {
        target: String,
        #[serde(default)]
        order: Option<f32>,
        #[serde(default)]
        delta: Option<f32>,
        #[serde(default)]
        params: Option<BTreeMap<String, f32>>,
    },
    SpreadOrders {
        #[serde(default)]
        interval: Option<f32>,
    },
    SetMasks {
        mesh: String,
        #[serde(default)]
        masks: Vec<String>,
        #[serde(default)]
        invert: Option<bool>,
    },
    SetColor {
        target: String,
        #[serde(default)]
        multiply: Option<String>,
        #[serde(default)]
        screen: Option<String>,
        #[serde(default)]
        params: Option<BTreeMap<String, f32>>,
    },
    SetOffscreen {
        part: String,
        enabled: bool,
    },

    // ---- Rigging ----
    CreateParam {
        id: String,
        min: f32,
        default: f32,
        max: f32,
        #[serde(default)]
        name: Option<String>,
    },
    DeleteParam {
        target: String,
    },
    CreateDeformer {
        kind: String,
        id: String,
        objects: Vec<String>,
        #[serde(default)]
        rows: Option<u32>,
        #[serde(default)]
        cols: Option<u32>,
        #[serde(default)]
        pivot: Option<[f32; 2]>,
        #[serde(default)]
        bounds: Option<[f32; 4]>,
        #[serde(default)]
        name: Option<String>,
    },
    DeleteDeformer {
        target: String,
    },
    SetParent {
        target: String,
        #[serde(default)]
        parent: Option<String>,
    },
    AddKeys {
        target: String,
        param: String,
        #[serde(default)]
        keys: Option<Vec<f32>>,
    },
    DeleteKey {
        target: String,
        param: String,
        value: f32,
    },
    Translate {
        target: String,
        dx: f32,
        dy: f32,
        #[serde(default)]
        params: Option<BTreeMap<String, f32>>,
    },
    Rotate {
        target: String,
        deg: f32,
        #[serde(default)]
        params: Option<BTreeMap<String, f32>>,
    },
    Scale {
        target: String,
        factor: f32,
        #[serde(default)]
        params: Option<BTreeMap<String, f32>>,
    },
    Subdivide {
        target: String,
        #[serde(default = "default_subdivide_times")]
        times: u32,
    },
    DeformWarp {
        target: String,
        #[serde(default)]
        scale_x: Option<f32>,
        #[serde(default)]
        scale_y: Option<f32>,
        #[serde(default)]
        pivot_x: Option<f32>,
        #[serde(default)]
        pivot_y: Option<f32>,
        #[serde(default)]
        bend_y: Option<f32>,
        #[serde(default)]
        skew_x: Option<f32>,
        #[serde(default)]
        dx: Option<f32>,
        #[serde(default)]
        dy: Option<f32>,
        #[serde(default)]
        points: Vec<WarpPointMove>,
        #[serde(default)]
        params: Option<BTreeMap<String, f32>>,
    },
    SetPhysics {
        #[serde(default)]
        file: Option<String>,
        #[serde(default)]
        json: Option<Value>,
    },
    /// Cubism-style skinning: cut a long mesh along `path` (root-to-tip in
    /// model units), chain rotation deformers, glue the cuts, and create
    /// per-joint angle parameters.
    Skin {
        target: String,
        path: Vec<[f32; 2]>,
        #[serde(default = "default_skin_range")]
        range: f32,
        #[serde(default)]
        param_prefix: Option<String>,
        #[serde(default)]
        parent: Option<String>,
    },
}

fn default_subdivide_times() -> u32 {
    2
}

fn default_skin_range() -> f32 {
    35.0
}

#[derive(Debug, Clone, Deserialize)]
pub struct WarpPointMove {
    pub row: u32,
    pub col: u32,
    #[serde(default)]
    pub dx: f32,
    #[serde(default)]
    pub dy: f32,
    #[serde(default)]
    pub x: Option<f32>,
    #[serde(default)]
    pub y: Option<f32>,
}

#[derive(Deserialize)]
#[serde(untagged)]
enum PatchFile {
    List(Vec<Op>),
    Wrapped { ops: Vec<Op> },
}

pub fn parse_ops(json_text: &str) -> Result<Vec<Op>, String> {
    let parsed: PatchFile =
        serde_json::from_str(json_text).map_err(|e| format!("invalid patch JSON: {e}"))?;
    Ok(match parsed {
        PatchFile::List(ops) => ops,
        PatchFile::Wrapped { ops } => ops,
    })
}

/// Apply one edit operation to `doc`, returning a short description of what changed.
pub fn apply_op(doc: &mut Doc, op: &Op) -> Result<String, String> {
    match op {
        Op::CreatePart { id, name, parent, children, order } => {
            let id = id.trim();
            if id.is_empty() {
                return Err("part id cannot be empty".into());
            }
            if doc.payload.model.parts.iter().any(|p| p.id == id) {
                return Err(format!("part '{id}' already exists"));
            }
            let parent_idx = match parent.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
                Some(pk) => Some(doc.find_part(pk).ok_or_else(|| format!("no part '{pk}'"))?),
                None => None,
            };
            let mut rows = Vec::with_capacity(children.len());
            for ck in children {
                if let Some(mi) = doc.find_mesh(ck) {
                    rows.push(Row::Mesh(mi));
                } else if let Some(pi) = doc.find_part(ck) {
                    rows.push(Row::Part(pi));
                } else {
                    return Err(format!("child '{ck}' not found (mesh or part)"));
                }
            }
            let draw_order = order.unwrap_or(500.0).clamp(0.0, 1000.0);
            let idx = palette::new_part(&mut doc.payload.model, id, parent_idx, draw_order, &rows);
            let label = name.as_deref().map(str::trim).filter(|s| !s.is_empty()).unwrap_or(id);
            let part_count = doc.payload.model.parts.len();
            let disp = doc.display_mut();
            disp.part_names.resize(part_count, String::new());
            if let Some(slot) = disp.part_names.get_mut(idx) {
                *slot = label.to_string();
            }
            Ok(format!("create-part {id}"))
        }
        Op::DeletePart { target, with_meshes } => {
            let pi = doc.find_part(target).ok_or_else(|| format!("no part '{target}'"))?;
            let id = doc
                .payload
                .model
                .parts
                .get(pi)
                .map(|p| p.id.clone())
                .unwrap_or_else(|| target.clone());
            let old_part_ids: Vec<String> =
                doc.payload.model.parts.iter().map(|p| p.id.clone()).collect();
            let old_mesh_ids: Vec<String> =
                doc.payload.model.art_meshes.iter().map(|m| m.id.clone()).collect();
            let old_def_ids: Vec<String> =
                doc.payload.model.deformers.iter().map(|d| d.id.clone()).collect();
            let ok = palette::delete_parts(&mut doc.payload.model, &[pi], !with_meshes);
            if !ok {
                return Err(format!("could not delete part '{target}'"));
            }
            remap_display_after_structural(doc, &old_part_ids, &old_mesh_ids, &old_def_ids);
            Ok(format!("delete-part {id}"))
        }
        Op::DeleteMesh { targets } => {
            if targets.is_empty() {
                return Err("delete-mesh requires at least one target".into());
            }
            let mut indices = Vec::with_capacity(targets.len());
            for tk in targets {
                indices.push(doc.find_mesh(tk).ok_or_else(|| format!("no mesh '{tk}'"))?);
            }
            let old_part_ids: Vec<String> =
                doc.payload.model.parts.iter().map(|p| p.id.clone()).collect();
            let old_mesh_ids: Vec<String> =
                doc.payload.model.art_meshes.iter().map(|m| m.id.clone()).collect();
            let old_def_ids: Vec<String> =
                doc.payload.model.deformers.iter().map(|d| d.id.clone()).collect();
            if !edit::delete_art_meshes(&mut doc.payload.model, &indices) {
                return Err("no meshes deleted".into());
            }
            remap_display_after_structural(doc, &old_part_ids, &old_mesh_ids, &old_def_ids);
            Ok(format!("delete-mesh ({})", indices.len()))
        }
        Op::MovePart { target, to } => {
            let dest_key = to
                .as_deref()
                .map(str::trim)
                .filter(|s| !s.is_empty() && !s.eq_ignore_ascii_case("root"));
            let dest_part = match dest_key {
                Some(pk) => Some(doc.find_part(pk).ok_or_else(|| format!("no part '{pk}'"))?),
                None => None,
            };

            if let Some(mi) = doc.find_mesh(target) {
                if let Some(dp) = dest_part {
                    let old_mesh_ids: Vec<String> =
                        doc.payload.model.art_meshes.iter().map(|m| m.id.clone()).collect();
                    let old_part_ids: Vec<String> =
                        doc.payload.model.parts.iter().map(|p| p.id.clone()).collect();
                    let old_def_ids: Vec<String> =
                        doc.payload.model.deformers.iter().map(|d| d.id.clone()).collect();
                    palette::move_rows(
                        &mut doc.payload.model,
                        &[Row::Mesh(mi)],
                        PaletteDrop::Into(dp),
                    );
                    remap_display_after_structural(doc, &old_part_ids, &old_mesh_ids, &old_def_ids);
                } else if let Some(m) = doc.payload.model.art_meshes.get_mut(mi) {
                    m.parent_part = None;
                }
                return Ok(format!("move {target} -> {}", dest_key.unwrap_or("root")));
            }
            if let Some(pi) = doc.find_part(target) {
                if let Some(dp) = dest_part {
                    if palette::within(&doc.payload.model, dp, pi) {
                        return Err(format!("cannot move part '{target}' inside itself"));
                    }
                    let old_mesh_ids: Vec<String> =
                        doc.payload.model.art_meshes.iter().map(|m| m.id.clone()).collect();
                    let old_part_ids: Vec<String> =
                        doc.payload.model.parts.iter().map(|p| p.id.clone()).collect();
                    let old_def_ids: Vec<String> =
                        doc.payload.model.deformers.iter().map(|d| d.id.clone()).collect();
                    palette::move_rows(
                        &mut doc.payload.model,
                        &[Row::Part(pi)],
                        PaletteDrop::Into(dp),
                    );
                    remap_display_after_structural(doc, &old_part_ids, &old_mesh_ids, &old_def_ids);
                } else if let Some(p) = doc.payload.model.parts.get_mut(pi) {
                    p.parent_part = None;
                }
                return Ok(format!("move {target} -> {}", dest_key.unwrap_or("root")));
            }
            if let Some(di) = doc.find_deformer(target) {
                if let Some(d) = doc.payload.model.deformers.get_mut(di) {
                    d.parent_part = dest_part.map(|p| p as u32);
                }
                return Ok(format!("move {target} -> {}", dest_key.unwrap_or("root")));
            }
            Err(format!("no part, mesh, or deformer '{target}'"))
        }
        Op::Rename { target, id, name } => {
            if id.is_none() && name.is_none() {
                return Err("rename requires new id and/or display name".into());
            }
            if let Some(pi) = doc.find_part(target) {
                if let Some(new_id) = id.as_deref()
                    && !edit::rename_part(&mut doc.payload.model, pi, new_id)
                {
                    return Err(format!("could not rename part id to '{new_id}'"));
                }
                if let Some(new_name) = name.as_deref() {
                    let count = doc.payload.model.parts.len();
                    let disp = doc.display_mut();
                    disp.part_names.resize(count, String::new());
                    if let Some(slot) = disp.part_names.get_mut(pi) {
                        *slot = new_name.to_string();
                    }
                }
                return Ok(format!("rename part {target}"));
            }
            if let Some(mi) = doc.find_mesh(target) {
                if let Some(new_id) = id.as_deref()
                    && !edit::rename_art_mesh(&mut doc.payload.model, mi, new_id)
                {
                    return Err(format!("could not rename mesh id to '{new_id}'"));
                }
                if let Some(new_name) = name.as_deref() {
                    let count = doc.payload.model.art_meshes.len();
                    let disp = doc.display_mut();
                    disp.mesh_names.resize(count, String::new());
                    if let Some(slot) = disp.mesh_names.get_mut(mi) {
                        *slot = new_name.to_string();
                    }
                }
                return Ok(format!("rename mesh {target}"));
            }
            if let Some(di) = doc.find_deformer(target) {
                if let Some(new_id) = id.as_deref()
                    && !edit::rename_deformer(&mut doc.payload.model, di, new_id)
                {
                    return Err(format!("could not rename deformer id to '{new_id}'"));
                }
                if let Some(new_name) = name.as_deref() {
                    let count = doc.payload.model.deformers.len();
                    let disp = doc.display_mut();
                    disp.deformer_names.resize(count, String::new());
                    if let Some(slot) = disp.deformer_names.get_mut(di) {
                        *slot = new_name.to_string();
                    }
                }
                return Ok(format!("rename deformer {target}"));
            }
            if let Some(pi) = doc.find_param(target) {
                let new_label = name.as_deref().or(id.as_deref()).unwrap_or("");
                if new_label.trim().is_empty() {
                    return Err("parameter name cannot be empty".into());
                }
                let count = doc.payload.model.parameters.len();
                let disp = doc.display_mut();
                disp.param_names.resize(count, String::new());
                if let Some(slot) = disp.param_names.get_mut(pi) {
                    *slot = new_label.to_string();
                }
                return Ok(format!("rename param {target}"));
            }
            Err(format!("object '{target}' not found"))
        }
        Op::Show { target } => set_visibility(doc, target, true),
        Op::Hide { target } => set_visibility(doc, target, false),
        Op::SetOpacity { target, opacity, params } => {
            if !opacity.is_finite() {
                return Err("opacity must be finite".into());
            }
            let opa = opacity.clamp(0.0, 1.0);
            let t = find_target(doc, target)?;
            if let Target::Part(pi) = t
                && doc.payload.model.parts.get(pi).is_some_and(|p| p.offscreen.is_none())
            {
                // Non-offscreen part: enable offscreen so part opacity has a channel.
                edit::set_offscreen(&mut doc.payload.model, pi, true);
            }
            let kfs = resolve_keyforms(doc, t, params.as_ref())?;
            for kf in kfs {
                edit::set_opacity(&mut doc.payload.model, t, kf, opa);
            }
            Ok(format!("opacity {target}={opa:.2}"))
        }
        Op::SetOrder { target, order, delta, params } => {
            let t = find_target(doc, target)?;
            if matches!(t, Target::Deformer(_)) {
                return Err("draw order applies to meshes or parts, not deformers".into());
            }
            if let Some(d) = delta {
                if !d.is_finite() {
                    return Err("delta must be finite".into());
                }
                edit::shift_draw_orders(&mut doc.payload.model, t, *d);
                return Ok(format!("order {target} {d:+.0}"));
            }
            let val = order.ok_or("order or delta is required")?;
            if !val.is_finite() {
                return Err("order must be finite".into());
            }
            let kfs = resolve_keyforms(doc, t, params.as_ref())?;
            for kf in kfs {
                edit::set_draw_order(&mut doc.payload.model, t, kf, val);
            }
            Ok(format!("order {target}={val:.0}"))
        }
        Op::SpreadOrders { interval } => {
            palette::spread_draw_orders(&mut doc.payload.model, *interval);
            Ok("spread-orders".into())
        }
        Op::SetMasks { mesh, masks, invert } => {
            let mi = doc.find_mesh(mesh).ok_or_else(|| format!("no mesh '{mesh}'"))?;
            let mut mask_indices = Vec::with_capacity(masks.len());
            for mk in masks {
                let k = doc.find_mesh(mk).ok_or_else(|| format!("no mask mesh '{mk}'"))?;
                mask_indices.push(k as u32);
            }
            edit::set_masks(&mut doc.payload.model, mi, &mask_indices);
            if let Some(inv) = invert
                && let Some(m) = doc.payload.model.art_meshes.get_mut(mi)
            {
                if *inv {
                    m.flags |= flags::INVERTED_MASK;
                } else {
                    m.flags &= !flags::INVERTED_MASK;
                }
            }
            Ok(format!("mask {mesh} ({} mask(s))", masks.len()))
        }
        Op::SetColor { target, multiply, screen, params } => {
            if multiply.is_none() && screen.is_none() {
                return Err("set-color requires multiply and/or screen (#RRGGBB)".into());
            }
            let t = find_target(doc, target)?;
            if matches!(t, Target::Part(_)) {
                return Err("color tint applies to meshes or deformers, not parts".into());
            }
            let kfs = resolve_keyforms(doc, t, params.as_ref())?;
            if let Some(hex) = multiply {
                let rgb = parse_hex_rgb(hex)?;
                for &kf in &kfs {
                    edit::set_color(&mut doc.payload.model, t, kf, ColorKind::Multiply, rgb);
                }
            }
            if let Some(hex) = screen {
                let rgb = parse_hex_rgb(hex)?;
                for &kf in &kfs {
                    edit::set_color(&mut doc.payload.model, t, kf, ColorKind::Screen, rgb);
                }
            }
            Ok(format!("color {target}"))
        }
        Op::SetOffscreen { part, enabled } => {
            let pi = doc.find_part(part).ok_or_else(|| format!("no part '{part}'"))?;
            edit::set_offscreen(&mut doc.payload.model, pi, *enabled);
            Ok(format!("offscreen {part}={}", if *enabled { "on" } else { "off" }))
        }
        Op::CreateParam { id, min, default, max, name } => {
            let idx =
                edit::create_parameter(&mut doc.payload.model, id.clone(), *min, *default, *max)
                    .ok_or_else(|| {
                        format!("could not create param '{id}' (duplicate id or invalid range)")
                    })?;
            let label = name.as_deref().map(str::trim).filter(|s| !s.is_empty()).unwrap_or(id);
            let count = doc.payload.model.parameters.len();
            let disp = doc.display_mut();
            disp.param_names.resize(count, String::new());
            if let Some(slot) = disp.param_names.get_mut(idx) {
                *slot = label.to_string();
            }
            Ok(format!("add-param {id}"))
        }
        Op::DeleteParam { target } => {
            let pi = doc.find_param(target).ok_or_else(|| format!("no param '{target}'"))?;
            let old_ids: Vec<String> =
                doc.payload.model.parameters.iter().map(|p| p.id.clone()).collect();
            if !edit::delete_parameter(&mut doc.payload.model, pi) {
                return Err(format!("could not delete param '{target}'"));
            }
            remap_param_display(doc, &old_ids);
            Ok(format!("del-param {target}"))
        }
        Op::CreateDeformer { kind, id, objects, rows, cols, pivot, bounds, name } => {
            if objects.is_empty() && bounds.is_none() {
                return Err("add-deformer requires at least one object or bounds".into());
            }
            let mut children = Vec::with_capacity(objects.len());
            for ok in objects {
                children.push(doc.find_child(ok)?);
            }
            let new_kind = match kind.as_str() {
                "warp" => NewDeformer::Warp {
                    rows: rows.unwrap_or(5).clamp(1, 64),
                    cols: cols.unwrap_or(5).clamp(1, 64),
                },
                "rotation" | "rot" => {
                    if let Some([px, py]) = pivot
                        && (!px.is_finite() || !py.is_finite())
                    {
                        return Err("pivot coordinates must be finite".into());
                    }
                    NewDeformer::Rotation { origin: pivot.map(|[x, y]| (x, y)) }
                }
                other => {
                    return Err(format!(
                        "deformer kind must be 'warp' or 'rotation', not '{other}'"
                    ));
                }
            };
            let old_part_ids: Vec<String> =
                doc.payload.model.parts.iter().map(|p| p.id.clone()).collect();
            let old_mesh_ids: Vec<String> =
                doc.payload.model.art_meshes.iter().map(|m| m.id.clone()).collect();
            let old_def_ids: Vec<String> =
                doc.payload.model.deformers.iter().map(|d| d.id.clone()).collect();
            let idx = if let Some([x0, y0, x1, y1]) = bounds {
                if !x0.is_finite()
                    || !y0.is_finite()
                    || !x1.is_finite()
                    || !y1.is_finite()
                    || x1 <= x0
                    || y1 <= y0
                {
                    return Err(
                        "bounds must be finite [x0, y0, x1, y1] with x1 > x0, y1 > y0".into()
                    );
                }
                let shared_parent = children.first().and_then(|&c| match c {
                    edit::Child::Mesh(m) => {
                        doc.payload.model.art_meshes.get(m).and_then(|x| x.parent_deformer)
                    }
                    edit::Child::Deformer(d) => {
                        doc.payload.model.deformers.get(d).and_then(|x| x.parent_deformer)
                    }
                });
                let first_part = children.first().and_then(|&c| match c {
                    edit::Child::Mesh(m) => {
                        doc.payload.model.art_meshes.get(m).and_then(|x| x.parent_part)
                    }
                    edit::Child::Deformer(d) => {
                        doc.payload.model.deformers.get(d).and_then(|x| x.parent_part)
                    }
                });
                // Compensate for create_deformer's 5% padding on each side (1.1x total)
                // so grid endpoints land exactly on [x0, y0, x1, y1].
                let (cx, cy) = ((x0 + x1) * 0.5, (y0 + y1) * 0.5);
                let (hw, hh) = ((x1 - x0) / 2.2, (y1 - y0) / 2.2);
                let created = edit::create_deformer(
                    &mut doc.payload.model,
                    new_kind,
                    &[],
                    shared_parent,
                    (cx - hw, cy - hh, cx + hw, cy + hh),
                    first_part,
                    id.clone(),
                )
                .ok_or_else(|| {
                    format!("could not create deformer '{id}' (check unique id and bounds)")
                })?;
                for ok in objects {
                    let child = doc.find_child(ok)?;
                    let di = doc
                        .find_deformer(id)
                        .ok_or_else(|| format!("created deformer '{id}' missing"))?;
                    if edit::set_parent(&mut doc.payload.model, child, Some(di)).is_none() {
                        return Err(format!("could not parent '{ok}' into '{id}'"));
                    }
                }
                doc.find_deformer(id).unwrap_or(created)
            } else {
                edit::create_deformer(
                    &mut doc.payload.model,
                    new_kind,
                    &children,
                    None,
                    (0.0, 0.0, 0.0, 0.0),
                    None,
                    id.clone(),
                )
                .ok_or_else(|| {
                    format!("could not create deformer '{id}' (check unique id and valid objects)")
                })?
            };
            remap_display_after_structural(doc, &old_part_ids, &old_mesh_ids, &old_def_ids);
            if let Some(label) = name.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
                let count = doc.payload.model.deformers.len();
                let disp = doc.display_mut();
                disp.deformer_names.resize(count, String::new());
                if let Some(slot) = disp.deformer_names.get_mut(idx) {
                    *slot = label.to_string();
                }
            }
            Ok(format!("add-deformer {id}"))
        }
        Op::DeleteDeformer { target } => {
            let di = doc.find_deformer(target).ok_or_else(|| format!("no deformer '{target}'"))?;
            let old_part_ids: Vec<String> =
                doc.payload.model.parts.iter().map(|p| p.id.clone()).collect();
            let old_mesh_ids: Vec<String> =
                doc.payload.model.art_meshes.iter().map(|m| m.id.clone()).collect();
            let old_def_ids: Vec<String> =
                doc.payload.model.deformers.iter().map(|d| d.id.clone()).collect();
            if !edit::delete_deformer(&mut doc.payload.model, di) {
                return Err(format!("could not delete deformer '{target}'"));
            }
            remap_display_after_structural(doc, &old_part_ids, &old_mesh_ids, &old_def_ids);
            Ok(format!("del-deformer {target}"))
        }
        Op::SetParent { target, parent } => {
            let child = doc.find_child(target)?;
            let parent_key = parent
                .as_deref()
                .map(str::trim)
                .filter(|s| !s.is_empty() && !s.eq_ignore_ascii_case("root"));
            let parent_idx = match parent_key {
                Some(pk) => {
                    Some(doc.find_deformer(pk).ok_or_else(|| format!("no deformer '{pk}'"))?)
                }
                None => None,
            };
            let old_part_ids: Vec<String> =
                doc.payload.model.parts.iter().map(|p| p.id.clone()).collect();
            let old_mesh_ids: Vec<String> =
                doc.payload.model.art_meshes.iter().map(|m| m.id.clone()).collect();
            let old_def_ids: Vec<String> =
                doc.payload.model.deformers.iter().map(|d| d.id.clone()).collect();
            if edit::set_parent(&mut doc.payload.model, child, parent_idx).is_none() {
                return Err(format!("could not reparent '{target}' (cycle or no change)"));
            }
            remap_display_after_structural(doc, &old_part_ids, &old_mesh_ids, &old_def_ids);
            Ok(format!("parent {target} -> {}", parent_key.unwrap_or("root")))
        }
        Op::AddKeys { target, param, keys } => {
            let t = find_target(doc, target)?;
            let pi = doc.find_param(param).ok_or_else(|| format!("no param '{param}'"))?;
            let ks = match keys {
                Some(v) if !v.is_empty() => v.clone(),
                _ => doc
                    .payload
                    .model
                    .parameters
                    .get(pi)
                    .map(|p| vec![p.min, p.default, p.max])
                    .unwrap_or_default(),
            };
            if ks.is_empty() {
                return Err("keys list is empty".into());
            }
            edit::add_keys(&mut doc.payload.model, t, pi, &ks);
            Ok(format!("add-keys {target} on {param}"))
        }
        Op::DeleteKey { target, param, value } => {
            let t = find_target(doc, target)?;
            let pi = doc.find_param(param).ok_or_else(|| format!("no param '{param}'"))?;
            if !edit::delete_key(&mut doc.payload.model, t, pi, *value) {
                return Err(format!("no key {value} on {param} for '{target}'"));
            }
            Ok(format!("del-key {target} {param}={value}"))
        }
        Op::Translate { target, dx, dy, params } => {
            if !dx.is_finite() || !dy.is_finite() {
                return Err("dx and dy must be finite".into());
            }
            if let Some(mi) = doc.find_mesh(target) {
                let count = doc
                    .payload
                    .model
                    .art_meshes
                    .get(mi)
                    .map(|m| m.vertex_count as usize)
                    .unwrap_or(0);
                let moves: Vec<(usize, f32, f32)> = (0..count).map(|v| (v, *dx, *dy)).collect();
                let kf = match params {
                    Some(p) => Some(resolve_single_keyform(doc, Target::ArtMesh(mi), p)?),
                    None => None,
                };
                edit::move_vertices_in(&mut doc.payload.model, mi, kf, &moves);
                return Ok(format!("translate {target} ({dx},{dy})"));
            }
            if let Some(di) = doc.find_deformer(target) {
                let kf = match params {
                    Some(p) => Some(resolve_single_keyform(doc, Target::Deformer(di), p)?),
                    None => None,
                };
                let kind = doc.payload.model.deformers.get(di).map(|d| match &d.kind {
                    DeformerKind::Warp(w) => (true, w.grid_points()),
                    DeformerKind::Rotation(_) | DeformerKind::Bone(_) => (false, 0),
                });
                match kind {
                    Some((true, pts)) => {
                        let moves: Vec<(usize, f32, f32)> =
                            (0..pts).map(|v| (v, *dx, *dy)).collect();
                        edit::move_warp_points(&mut doc.payload.model, di, kf, &moves);
                    }
                    Some((false, _)) => match kf {
                        Some(k) => {
                            edit::move_rotation_origin_in(&mut doc.payload.model, di, k, *dx, *dy);
                        }
                        None => {
                            edit::move_rotation_origin(&mut doc.payload.model, di, *dx, *dy);
                        }
                    },
                    None => return Err(format!("no deformer '{target}'")),
                }
                return Ok(format!("translate {target} ({dx},{dy})"));
            }
            Err(format!("no mesh or deformer '{target}'"))
        }
        Op::Rotate { target, deg, params } => {
            if !deg.is_finite() {
                return Err("deg must be finite".into());
            }
            let di = doc.find_deformer(target).ok_or_else(|| format!("no deformer '{target}'"))?;
            let ok = match params {
                Some(p) => {
                    let kf = resolve_single_keyform(doc, Target::Deformer(di), p)?;
                    edit::rotate_rotation_at(&mut doc.payload.model, di, kf, *deg)
                }
                None => edit::rotate_rotation(&mut doc.payload.model, di, *deg),
            };
            if !ok {
                return Err(format!("'{target}' is not a rotation/bone deformer"));
            }
            Ok(format!("rotate {target} {deg:+}deg"))
        }
        Op::Scale { target, factor, params } => {
            if !factor.is_finite() || *factor <= 0.0 {
                return Err("scale factor must be positive and finite".into());
            }
            let di = doc.find_deformer(target).ok_or_else(|| format!("no deformer '{target}'"))?;
            let kfs = resolve_keyforms(doc, Target::Deformer(di), params.as_ref())?;
            let mut any = false;
            for kf in kfs {
                any |= edit::scale_rotation_in(&mut doc.payload.model, di, kf, *factor);
            }
            if !any {
                return Err(format!("'{target}' is not a rotation/bone deformer"));
            }
            Ok(format!("scale {target} x{factor}"))
        }
        Op::Subdivide { target, times } => {
            let mi = doc.find_mesh(target).ok_or_else(|| format!("no mesh '{target}'"))?;
            let n = (*times).clamp(1, 4);
            for _ in 0..n {
                if !edit::subdivide4(&mut doc.payload.model, mi) {
                    return Err(format!("could not subdivide mesh '{target}'"));
                }
            }
            let verts = doc.payload.model.art_meshes.get(mi).map_or(0, |m| m.vertex_count);
            Ok(format!("subdivide {target} x{n} (v={verts})"))
        }
        Op::DeformWarp {
            target,
            scale_x,
            scale_y,
            pivot_x,
            pivot_y,
            bend_y,
            skew_x,
            dx,
            dy,
            points,
            params,
        } => {
            let di = doc.find_deformer(target).ok_or_else(|| format!("no deformer '{target}'"))?;
            let (rows, cols, grid_pts) = match doc.payload.model.deformers.get(di).map(|d| &d.kind)
            {
                Some(DeformerKind::Warp(w)) => (w.rows, w.cols, w.grid_points()),
                _ => return Err(format!("'{target}' is not a warp deformer")),
            };
            let kfs = resolve_keyforms(doc, Target::Deformer(di), params.as_ref())?;
            let sx = scale_x.unwrap_or(1.0);
            let sy = scale_y.unwrap_or(1.0);
            let px_frac = pivot_x.unwrap_or(0.5).clamp(0.0, 1.0);
            let py_frac = pivot_y.unwrap_or(0.5).clamp(0.0, 1.0);
            let bend = bend_y.unwrap_or(0.0);
            let skew = skew_x.unwrap_or(0.0);
            let shift_x = dx.unwrap_or(0.0);
            let shift_y = dy.unwrap_or(0.0);
            for v in [sx, sy, bend, skew, shift_x, shift_y] {
                if !v.is_finite() {
                    return Err("warp parameters must be finite".into());
                }
            }
            let stride = grid_pts * 2;
            let row_stride = (cols as usize) + 1;
            for kf in kfs {
                let mut moves: Vec<(usize, f32, f32)> = Vec::new();
                if let Some(DeformerKind::Warp(w)) =
                    doc.payload.model.deformers.get(di).map(|d| &d.kind)
                    && let Some(form) = w.positions.get(kf * stride..(kf + 1) * stride)
                {
                    let (mut min_x, mut max_x, mut min_y, mut max_y) =
                        (f32::MAX, f32::MIN, f32::MAX, f32::MIN);
                    let (pairs, _) = form.as_chunks::<2>();
                    for p in pairs {
                        min_x = min_x.min(p[0]);
                        max_x = max_x.max(p[0]);
                        min_y = min_y.min(p[1]);
                        max_y = max_y.max(p[1]);
                    }
                    let piv_x = min_x + (max_x - min_x) * px_frac;
                    let piv_y = min_y + (max_y - min_y) * py_frac;
                    for r in 0..=rows {
                        let v_norm = if rows > 0 { r as f32 / rows as f32 } else { 0.5 };
                        for c in 0..=cols {
                            let u_norm = if cols > 0 { c as f32 / cols as f32 } else { 0.5 };
                            let idx = (r as usize) * row_stride + (c as usize);
                            let Some(cur) = pairs.get(idx) else { continue };
                            let new_x =
                                piv_x + (cur[0] - piv_x) * sx + skew * (v_norm - py_frac) + shift_x;
                            let arch = 1.0 - (2.0 * u_norm - 1.0).powi(2);
                            let new_y = piv_y + (cur[1] - piv_y) * sy + bend * arch + shift_y;
                            let ddx = new_x - cur[0];
                            let ddy = new_y - cur[1];
                            if ddx.abs() > 1e-7 || ddy.abs() > 1e-7 {
                                moves.push((idx, ddx, ddy));
                            }
                        }
                    }
                    for pm in points {
                        if pm.row <= rows && pm.col <= cols {
                            let idx = (pm.row as usize) * row_stride + (pm.col as usize);
                            let cur = pairs.get(idx).copied().unwrap_or([0.0, 0.0]);
                            let ddx = match pm.x {
                                Some(tx) if tx.is_finite() => tx - cur[0],
                                _ => pm.dx,
                            };
                            let ddy = match pm.y {
                                Some(ty) if ty.is_finite() => ty - cur[1],
                                _ => pm.dy,
                            };
                            if ddx.is_finite() && ddy.is_finite() {
                                moves.push((idx, ddx, ddy));
                            }
                        }
                    }
                }
                if !moves.is_empty() {
                    edit::move_warp_points(&mut doc.payload.model, di, Some(kf), &moves);
                }
            }
            Ok(format!("deform-warp {target}"))
        }
        Op::SetPhysics { file, json } => {
            let bytes = if let Some(path) = file {
                std::fs::read(path).map_err(|e| format!("{path}: {e}"))?
            } else if let Some(val) = json {
                serde_json::to_vec(val).map_err(|e| format!("invalid physics JSON: {e}"))?
            } else {
                return Err("set-physics requires 'file' or 'json'".into());
            };
            let rig =
                ayatsuri_import::from_physics3(&bytes).map_err(|e| format!("physics3: {e}"))?;
            let groups = rig.groups.len();
            doc.payload.model.physics = Some(rig);
            Ok(format!("set-physics ({groups} groups)"))
        }
        Op::Skin { target, path, range, param_prefix, parent } => {
            let mi = doc.find_mesh(target).ok_or_else(|| format!("no mesh '{target}'"))?;
            if path.len() < 2 {
                return Err("skin requires at least 2 path points".into());
            }
            let prefix =
                param_prefix.clone().unwrap_or_else(|| format!("ParamSkin_{}_", doc.mesh_name(mi)));
            let sk = ayatsuri_core::skin::skin(
                &mut doc.payload.model,
                mi,
                path,
                range.abs().max(1.0),
                &prefix,
            )
            .map_err(|e| format!("skin {target}: {e:?}"))?;
            if let Some(par_name) = parent
                && let Some(&root_def) = sk.deformers.first()
            {
                let p_opt = if par_name.is_empty() || par_name.eq_ignore_ascii_case("root") {
                    None
                } else {
                    Some(
                        doc.find_deformer(par_name)
                            .ok_or_else(|| format!("no deformer '{par_name}'"))?,
                    )
                };
                edit::set_parent(&mut doc.payload.model, edit::Child::Deformer(root_def), p_opt);
            }
            // Register human-readable names for created params in display info
            for &pi in &sk.params {
                if let Some(param) = doc.payload.model.parameters.get(pi) {
                    let id = param.id.clone();
                    let names = &mut doc.display_mut().param_names;
                    if names.len() <= pi {
                        names.resize(pi + 1, String::new());
                    }
                    if let Some(slot) = names.get_mut(pi)
                        && slot.is_empty()
                    {
                        *slot = id;
                    }
                }
            }
            Ok(format!(
                "skin {target} ({} pieces, {} joints, {} params)",
                sk.pieces.len(),
                sk.deformers.len(),
                sk.params.len()
            ))
        }
    }
}

fn set_visibility(doc: &mut Doc, target: &str, show: bool) -> Result<String, String> {
    let verb = if show { "show" } else { "hide" };
    if let Some(pi) = doc.find_part(target) {
        if let Some(p) = doc.payload.model.parts.get_mut(pi) {
            p.visible = show;
        }
        let disp = doc.display_mut();
        let idx = pi as u32;
        if show {
            disp.hidden_parts.retain(|&x| x != idx);
        } else if !disp.hidden_parts.contains(&idx) {
            disp.hidden_parts.push(idx);
        }
        return Ok(format!("{verb} part {target}"));
    }
    if let Some(mi) = doc.find_mesh(target) {
        if let Some(m) = doc.payload.model.art_meshes.get_mut(mi) {
            m.visible = show;
        }
        let disp = doc.display_mut();
        let idx = mi as u32;
        if show {
            disp.hidden_meshes.retain(|&x| x != idx);
        } else if !disp.hidden_meshes.contains(&idx) {
            disp.hidden_meshes.push(idx);
        }
        return Ok(format!("{verb} mesh {target}"));
    }
    if let Some(di) = doc.find_deformer(target) {
        if let Some(d) = doc.payload.model.deformers.get_mut(di) {
            d.visible = show;
        }
        let disp = doc.display_mut();
        let idx = di as u32;
        if show {
            disp.hidden_deformers.retain(|&x| x != idx);
        } else if !disp.hidden_deformers.contains(&idx) {
            disp.hidden_deformers.push(idx);
        }
        return Ok(format!("{verb} deformer {target}"));
    }
    Err(format!("no part, mesh, or deformer '{target}'"))
}

fn find_target(doc: &Doc, key: &str) -> Result<Target, String> {
    doc.find_mesh(key)
        .map(Target::ArtMesh)
        .or_else(|| doc.find_deformer(key).map(Target::Deformer))
        .or_else(|| doc.find_part(key).map(Target::Part))
        .ok_or_else(|| format!("no mesh, deformer, or part '{key}'"))
}

fn resolve_single_keyform(
    doc: &Doc,
    target: Target,
    params: &BTreeMap<String, f32>,
) -> Result<usize, String> {
    let m = &doc.payload.model;
    let mut vals: Vec<f32> = m.parameters.iter().map(|p| p.default).collect();
    for (k, &v) in params {
        let pi = doc.find_param(k).ok_or_else(|| format!("unknown parameter '{k}'"))?;
        if let Some(slot) = vals.get_mut(pi) {
            *slot = v;
        }
    }
    keyform::keyform_at(m, target, &vals).ok_or_else(|| {
        "parameter values do not sit on an existing keyform (use add-keys first or match key values)"
            .into()
    })
}

fn resolve_keyforms(
    doc: &Doc,
    target: Target,
    params: Option<&BTreeMap<String, f32>>,
) -> Result<Vec<usize>, String> {
    if let Some(p) = params {
        return Ok(vec![resolve_single_keyform(doc, target, p)?]);
    }
    let count = match target {
        Target::ArtMesh(i) => {
            doc.payload.model.art_meshes.get(i).map(|m| m.binding.keyform_count()).unwrap_or(1)
        }
        Target::Deformer(i) => {
            doc.payload.model.deformers.get(i).map(|d| d.binding.keyform_count()).unwrap_or(1)
        }
        Target::Part(i) => {
            doc.payload.model.parts.get(i).map(|p| p.binding.keyform_count()).unwrap_or(1)
        }
    };
    Ok((0..count.max(1)).collect())
}

fn parse_hex_rgb(spec: &str) -> Result<[f32; 3], String> {
    let hex = spec.trim().strip_prefix('#').unwrap_or(spec.trim());
    if hex.len() != 6 {
        return Err(format!("invalid hex color '{spec}' (expected #RRGGBB)"));
    }
    let byte = |range: std::ops::Range<usize>| -> Result<f32, String> {
        let s = hex.get(range).ok_or_else(|| format!("invalid hex color '{spec}'"))?;
        let v = u8::from_str_radix(s, 16).map_err(|_| format!("invalid hex color '{spec}'"))?;
        Ok(f32::from(v) / 255.0)
    };
    Ok([byte(0..2)?, byte(2..4)?, byte(4..6)?])
}

/// Keep DisplayInfo name lists and hidden indices aligned when parts, meshes,
/// or deformers are inserted, reordered, or deleted.
fn remap_display_after_structural(
    doc: &mut Doc,
    old_part_ids: &[String],
    old_mesh_ids: &[String],
    old_def_ids: &[String],
) {
    let Some(disp) = doc.payload.display.as_mut() else { return };
    let new_part_ids: Vec<String> = doc.payload.model.parts.iter().map(|p| p.id.clone()).collect();
    let new_mesh_ids: Vec<String> =
        doc.payload.model.art_meshes.iter().map(|m| m.id.clone()).collect();
    let new_def_ids: Vec<String> =
        doc.payload.model.deformers.iter().map(|d| d.id.clone()).collect();

    remap_names(&mut disp.part_names, old_part_ids, &new_part_ids);
    remap_names(&mut disp.mesh_names, old_mesh_ids, &new_mesh_ids);
    remap_names(&mut disp.deformer_names, old_def_ids, &new_def_ids);
    remap_hidden(&mut disp.hidden_parts, old_part_ids, &new_part_ids);
    remap_hidden(&mut disp.hidden_meshes, old_mesh_ids, &new_mesh_ids);
    remap_hidden(&mut disp.hidden_deformers, old_def_ids, &new_def_ids);
}

fn remap_param_display(doc: &mut Doc, old_param_ids: &[String]) {
    let Some(disp) = doc.payload.display.as_mut() else { return };
    let new_ids: Vec<String> = doc.payload.model.parameters.iter().map(|p| p.id.clone()).collect();
    remap_names(&mut disp.param_names, old_param_ids, &new_ids);
}

fn remap_names(names: &mut Vec<String>, old_ids: &[String], new_ids: &[String]) {
    if names.is_empty() {
        return;
    }
    let old_map: BTreeMap<&str, &str> = old_ids
        .iter()
        .enumerate()
        .filter_map(|(i, id)| Some((id.as_str(), names.get(i)?.as_str())))
        .collect();
    *names = new_ids
        .iter()
        .map(|id| old_map.get(id.as_str()).copied().unwrap_or(id.as_str()).to_string())
        .collect();
}

fn remap_hidden(hidden: &mut Vec<u32>, old_ids: &[String], new_ids: &[String]) {
    if hidden.is_empty() {
        return;
    }
    let hidden_ids: Vec<&str> =
        hidden.iter().filter_map(|&i| old_ids.get(i as usize).map(String::as_str)).collect();
    *hidden = new_ids
        .iter()
        .enumerate()
        .filter_map(|(i, id)| hidden_ids.contains(&id.as_str()).then_some(i as u32))
        .collect();
}

// ---- Export ----------------------------------------------------------------

pub fn run_export(
    doc: &Doc,
    out: &Path,
    format: Option<&str>,
    version: &str,
    stem: Option<&str>,
) -> Result<Vec<String>, String> {
    let fmt =
        format.map(str::to_ascii_lowercase).unwrap_or_else(|| infer_export_format(out).to_string());

    match fmt.as_str() {
        "aom" => {
            doc.save_aom(out)?;
            Ok(vec![out.display().to_string()])
        }
        "cmo3" => {
            let name = stem.map(str::to_string).unwrap_or_else(|| doc.name());
            let tex_vecs: Vec<Vec<u8>> =
                doc.payload.textures.iter().map(|b| b.as_ref().to_vec()).collect();
            let empty_strings: Vec<String> = Vec::new();
            let empty_groups: Vec<(String, Vec<u32>)> = Vec::new();
            let disp = doc.payload.display.as_ref();
            let exp = Cmo3Export {
                name: &name,
                model: &doc.payload.model,
                textures: &tex_vecs,
                param_names: disp.map_or(&empty_strings, |d| &d.param_names),
                part_names: disp.map_or(&empty_strings, |d| &d.part_names),
                mesh_names: disp.map_or(&empty_strings, |d| &d.mesh_names),
                deformer_names: disp.map_or(&empty_strings, |d| &d.deformer_names),
                param_groups: disp.map_or(&empty_groups, |d| &d.groups),
                editing: Default::default(),
            };
            let bytes = ayatsuri_import::to_cmo3(&exp).map_err(|e| e.to_string())?;
            if let Some(parent) = out.parent()
                && !parent.as_os_str().is_empty()
            {
                std::fs::create_dir_all(parent)
                    .map_err(|e| format!("{}: {e}", parent.display()))?;
            }
            std::fs::write(out, bytes).map_err(|e| format!("{}: {e}", out.display()))?;
            Ok(vec![out.display().to_string()])
        }
        "moc3" => export_moc3_bundle(doc, out, version, stem),
        other => Err(format!("unknown export format '{other}' (use aom, moc3, or cmo3)")),
    }
}

fn infer_export_format(out: &Path) -> &'static str {
    match out.extension().and_then(|e| e.to_str()).map(str::to_ascii_lowercase).as_deref() {
        Some("aom") => "aom",
        Some("cmo3") => "cmo3",
        _ => "moc3",
    }
}

fn export_moc3_bundle(
    doc: &Doc,
    dir: &Path,
    version: &str,
    stem: Option<&str>,
) -> Result<Vec<String>, String> {
    let ver = match version {
        "3.0" => ExportVersion::V3_00,
        "3.3" => ExportVersion::V3_03,
        "4.0" => ExportVersion::V4_00,
        "4.2" => ExportVersion::V4_02,
        "5.3" => ExportVersion::V5_03,
        _ => ExportVersion::V5_00,
    };
    let name = safe_stem(&stem.map(str::to_string).unwrap_or_else(|| doc.name()));
    std::fs::create_dir_all(dir).map_err(|e| format!("{}: {e}", dir.display()))?;

    let mut model = doc.payload.model.clone();
    for i in edit::culled_meshes(&model) {
        if let Some(m) = model.art_meshes.get_mut(i) {
            m.flags |= flags::DOUBLE_SIDED;
        }
    }

    let mut written = Vec::new();
    let moc_name = format!("{name}.moc3");
    let moc_bytes = ayatsuri_import::to_moc3(&model, ver).map_err(|e| e.to_string())?;
    write_file(&dir.join(&moc_name), &moc_bytes, &mut written)?;

    let tex_dir_name = format!("{name}.textures");
    let tex_dir = dir.join(&tex_dir_name);
    let mut tex_refs = Vec::new();
    for (i, png) in doc.payload.textures.iter().enumerate() {
        let file = format!("texture_{i:02}.png");
        write_file(&tex_dir.join(&file), png.as_ref(), &mut written)?;
        tex_refs.push(format!("{tex_dir_name}/{file}"));
    }

    let mut refs = serde_json::Map::new();
    refs.insert("Moc".into(), json!(moc_name));
    refs.insert("Textures".into(), json!(tex_refs));

    if let Some(rig) = &model.physics {
        let file = format!("{name}.physics3.json");
        write_file(&dir.join(&file), &ayatsuri_import::to_physics3(rig), &mut written)?;
        refs.insert("Physics".into(), json!(file));
    }

    if let Some(pose) = &model.pose {
        let file = format!("{name}.pose3.json");
        write_file(&dir.join(&file), &ayatsuri_import::to_pose3(pose), &mut written)?;
        refs.insert("Pose".into(), json!(file));
    }

    let groups_meta = doc.payload.display.as_ref().map(|d| d.groups.as_slice()).unwrap_or_default();
    let combined =
        doc.payload.display.as_ref().and_then(|d| d.combined.as_deref()).unwrap_or_default();
    let cdi = json!({
        "Version": 3,
        "Parameters": model.parameters.iter().enumerate().map(|(i, p)| {
            let group = groups_meta
                .iter()
                .position(|(gname, members)| members.contains(&(i as u32)) && !gname.is_empty())
                .map(|gi| format!("ParamGroup{gi}"))
                .unwrap_or_default();
            json!({ "Id": p.id, "GroupId": group, "Name": doc.param_name(i) })
        }).collect::<Vec<_>>(),
        "ParameterGroups": groups_meta.iter().enumerate().filter(|(_, (g, _))| !g.is_empty()).map(|(gi, (g, _))| {
            json!({ "Id": format!("ParamGroup{gi}"), "GroupId": "", "Name": g })
        }).collect::<Vec<_>>(),
        "Parts": model.parts.iter().enumerate().map(|(i, p)| {
            json!({ "Id": p.id, "Name": doc.part_name(i) })
        }).collect::<Vec<_>>(),
        "CombinedParameters": combined.iter().filter_map(|&(a, b)| {
            Some(json!([model.parameters.get(a as usize)?.id, model.parameters.get(b as usize)?.id]))
        }).collect::<Vec<_>>(),
    });
    let cdi_file = format!("{name}.cdi3.json");
    write_file(&dir.join(&cdi_file), &ayatsuri_import::cubism_json(&cdi), &mut written)?;
    refs.insert("DisplayInfo".into(), json!(cdi_file));

    if !doc.payload.expressions.is_empty() {
        let edir = dir.join("expressions");
        let mut list = Vec::new();
        for e in &doc.payload.expressions {
            let file = format!(
                "{}.exp3.json",
                safe_stem(if e.name.is_empty() { "expression" } else { &e.name })
            );
            write_file(&edir.join(&file), &ayatsuri_import::to_exp3(e), &mut written)?;
            list.push(json!({ "Name": e.name, "File": format!("expressions/{file}") }));
        }
        refs.insert("Expressions".into(), json!(list));
    }

    if !doc.payload.animations.is_empty() {
        let mdir = dir.join("motions");
        let mut group = Vec::new();
        for a in &doc.payload.animations {
            let file = format!(
                "{}.motion3.json",
                safe_stem(if a.name.is_empty() { "motion" } else { &a.name })
            );
            write_file(&mdir.join(&file), &ayatsuri_import::to_motion3(a), &mut written)?;
            group.push(json!({ "File": format!("motions/{file}") }));
        }
        refs.insert("Motions".into(), json!({ "Idle": group }));
    }

    let model_groups: Vec<Value> = doc
        .payload
        .display
        .as_ref()
        .and_then(|d| d.model_groups.as_ref())
        .map(|gs| {
            gs.iter()
                .map(|(target, gname, ids)| json!({ "Target": target, "Name": gname, "Ids": ids }))
                .collect()
        })
        .unwrap_or_default();

    let model3 = json!({
        "Version": 3,
        "FileReferences": refs,
        "Groups": model_groups,
    });
    let model3_file = format!("{name}.model3.json");
    write_file(&dir.join(&model3_file), &ayatsuri_import::cubism_json(&model3), &mut written)?;
    Ok(written)
}

fn write_file(path: &Path, bytes: &[u8], written: &mut Vec<String>) -> Result<(), String> {
    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        std::fs::create_dir_all(parent).map_err(|e| format!("{}: {e}", parent.display()))?;
    }
    std::fs::write(path, bytes).map_err(|e| format!("{}: {e}", path.display()))?;
    written.push(path.display().to_string());
    Ok(())
}

fn safe_stem(raw: &str) -> String {
    let s: String = raw
        .chars()
        .map(|c| if c.is_ascii_alphanumeric() || matches!(c, '_' | '-') { c } else { '_' })
        .collect();
    if s.trim_matches('_').is_empty() { "model".into() } else { s }
}
