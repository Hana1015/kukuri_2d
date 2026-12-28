//! Token-efficient model inspection (`info` and `list`).
//!
//! Default output is compact single-line TSV capped by `--limit` so large
//! models (hundreds of meshes/deformers) never flood an agent's context.

use ayatsuri_core::palette::{self, Row};
use ayatsuri_format::model::DeformerKind;
use serde_json::{Value, json};

use crate::doc::Doc;

pub struct ListOpts {
    pub part: Option<String>,
    pub search: Option<String>,
    pub limit: usize,
    pub tree: bool,
    pub json: bool,
}

impl Default for ListOpts {
    fn default() -> Self {
        Self { part: None, search: None, limit: 80, tree: false, json: false }
    }
}

pub fn run_info(doc: &Doc, json_out: bool) -> Result<String, String> {
    let m = &doc.payload.model;
    let c = &m.canvas;
    let name = doc.name();
    if json_out {
        let v = json!({
            "name": name,
            "format": doc.source_format,
            "path": doc.source_path.display().to_string(),
            "canvas": {
                "width": c.width,
                "height": c.height,
                "origin_x": c.origin_x,
                "origin_y": c.origin_y,
                "pixels_per_unit": c.pixels_per_unit,
            },
            "counts": {
                "parts": m.parts.len(),
                "meshes": m.art_meshes.len(),
                "deformers": m.deformers.len(),
                "parameters": m.parameters.len(),
                "animations": doc.payload.animations.len(),
                "expressions": doc.payload.expressions.len(),
                "textures": doc.payload.textures.len(),
            },
            "physics": m.physics.is_some(),
            "pose": m.pose.is_some(),
        });
        return serde_json::to_string_pretty(&v).map_err(|e| e.to_string());
    }
    Ok(format!(
        "model: {name} ({})  canvas: {:.0}x{:.0} ppu={:.0}\n\
         parts={} meshes={} deformers={} params={} anims={} exprs={} textures={} physics={} pose={}",
        doc.source_format,
        c.width,
        c.height,
        c.pixels_per_unit,
        m.parts.len(),
        m.art_meshes.len(),
        m.deformers.len(),
        m.parameters.len(),
        doc.payload.animations.len(),
        doc.payload.expressions.len(),
        doc.payload.textures.len(),
        if m.physics.is_some() { "yes" } else { "no" },
        if m.pose.is_some() { "yes" } else { "no" },
    ))
}

pub fn run_list(doc: &Doc, kind: &str, opt: &ListOpts) -> Result<String, String> {
    match kind {
        "parts" | "part" => list_parts(doc, opt),
        "meshes" | "mesh" => list_meshes(doc, opt),
        "deformers" | "deformer" | "defs" => list_deformers(doc, opt),
        "params" | "param" | "parameters" => list_params(doc, opt),
        "animations" | "anims" | "anim" => list_animations(doc, opt),
        "expressions" | "exprs" | "expr" => list_expressions(doc, opt),
        other => Err(format!(
            "unknown list target '{other}' (expected: parts, meshes, deformers, params, anims, exprs)"
        )),
    }
}

fn matches_query(opt: &ListOpts, fields: &[&str]) -> bool {
    let Some(q) = opt.search.as_deref().map(str::trim).filter(|s| !s.is_empty()) else {
        return true;
    };
    let ql = q.to_lowercase();
    fields.iter().any(|f| f.to_lowercase().contains(&ql))
}

fn cap_vec<T>(mut items: Vec<T>, limit: usize) -> (Vec<T>, usize) {
    let total = items.len();
    if limit > 0 && items.len() > limit {
        items.truncate(limit);
    }
    (items, total)
}

fn finish_table(label: &str, lines: Vec<String>, total: usize) -> String {
    let shown = lines.len();
    let mut out = format!("# {label} ({shown}/{total})");
    for line in lines {
        out.push('\n');
        out.push_str(&line);
    }
    if shown < total {
        out.push_str(&format!("\n... (+{} more; use --part/--search/--limit)", total - shown));
    }
    out
}

fn list_parts(doc: &Doc, opt: &ListOpts) -> Result<String, String> {
    let m = &doc.payload.model;

    if opt.tree && !opt.json {
        let mut lines = Vec::new();
        for (row, depth) in palette::rows(m) {
            let indent = "  ".repeat(depth);
            match row {
                Row::Part(pi) => {
                    let Some(p) = m.parts.get(pi) else { continue };
                    let name = doc.part_name(pi);
                    if !matches_query(opt, &[&p.id, name]) {
                        continue;
                    }
                    let vis = if doc.is_part_visible(pi) { "" } else { " [hidden]" };
                    let off = if p.offscreen.is_some() { " [offscreen]" } else { "" };
                    let label =
                        if name != p.id { format!("{} ({name})", p.id) } else { p.id.clone() };
                    lines.push(format!("{indent}P {label}{vis}{off}"));
                }
                Row::Mesh(mi) => {
                    let Some(mesh) = m.art_meshes.get(mi) else { continue };
                    let name = doc.mesh_name(mi);
                    if !matches_query(opt, &[&mesh.id, name]) {
                        continue;
                    }
                    let vis = if doc.is_mesh_visible(mi) { "" } else { " [hidden]" };
                    let ord = mesh.draw_orders.first().copied().unwrap_or(0.0);
                    let label = if name != mesh.id {
                        format!("{} ({name})", mesh.id)
                    } else {
                        mesh.id.clone()
                    };
                    lines.push(format!("{indent}M {label} ord={ord:.0}{vis}"));
                }
            }
        }
        let (shown, total) = cap_vec(lines, opt.limit);
        return Ok(finish_table("tree", shown, total));
    }

    let mut mesh_counts = vec![0usize; m.parts.len()];
    for mesh in &m.art_meshes {
        if let Some(pi) = mesh.parent_part
            && let Some(slot) = mesh_counts.get_mut(pi as usize)
        {
            *slot += 1;
        }
    }

    let part_filter = match &opt.part {
        Some(k) => Some(doc.find_part(k).ok_or_else(|| format!("no part '{k}'"))?),
        None => None,
    };

    let mut entries = Vec::new();
    for (i, p) in m.parts.iter().enumerate() {
        if let Some(pf) = part_filter
            && !palette::within(m, i, pf)
        {
            continue;
        }
        let name = doc.part_name(i);
        if !matches_query(opt, &[&p.id, name]) {
            continue;
        }
        let parent = p.parent_part.and_then(|pi| m.parts.get(pi as usize)).map(|pp| pp.id.as_str());
        let vis = doc.is_part_visible(i);
        let mc = mesh_counts.get(i).copied().unwrap_or(0);
        entries.push((
            i,
            p.id.clone(),
            name.to_string(),
            parent.map(str::to_string),
            vis,
            p.offscreen.is_some(),
            mc,
        ));
    }

    let (shown, total) = cap_vec(entries, opt.limit);
    if opt.json {
        let arr: Vec<Value> = shown
            .into_iter()
            .map(|(i, id, name, parent, vis, off, mc)| {
                json!({
                    "index": i,
                    "id": id,
                    "name": name,
                    "parent": parent,
                    "visible": vis,
                    "offscreen": off,
                    "meshes": mc,
                })
            })
            .collect();
        return serde_json::to_string_pretty(&json!({ "total": total, "items": arr }))
            .map_err(|e| e.to_string());
    }

    let lines = shown
        .into_iter()
        .map(|(i, id, name, parent, vis, off, mc)| {
            let par = parent.as_deref().unwrap_or("-");
            let vis_s = if vis { "1" } else { "0" };
            let off_s = if off { "\toffscreen=1" } else { "" };
            let label = if name != id { format!("{id}\t{name}") } else { id };
            format!("{i}\t{label}\tparent={par}\tvis={vis_s}\tmeshes={mc}{off_s}")
        })
        .collect();
    Ok(finish_table("parts", lines, total))
}

fn list_meshes(doc: &Doc, opt: &ListOpts) -> Result<String, String> {
    let m = &doc.payload.model;
    let part_filter = match &opt.part {
        Some(k) => Some(doc.find_part(k).ok_or_else(|| format!("no part '{k}'"))?),
        None => None,
    };

    let mut items = Vec::new();
    for (i, mesh) in m.art_meshes.iter().enumerate() {
        if let Some(pf) = part_filter {
            let in_part = mesh.parent_part.is_some_and(|pi| palette::within(m, pi as usize, pf));
            if !in_part {
                continue;
            }
        }
        let name = doc.mesh_name(i);
        if !matches_query(opt, &[&mesh.id, name]) {
            continue;
        }
        let part = mesh.parent_part.and_then(|pi| m.parts.get(pi as usize)).map(|p| p.id.clone());
        let def =
            mesh.parent_deformer.and_then(|di| m.deformers.get(di as usize)).map(|d| d.id.clone());
        let ord = mesh.draw_orders.first().copied().unwrap_or(0.0);
        let opa = mesh.opacities.first().copied().unwrap_or(1.0);
        let vis = doc.is_mesh_visible(i);
        let keyed: Vec<String> = mesh
            .binding
            .axes
            .iter()
            .filter_map(|a| m.parameters.get(a.parameter as usize).map(|p| p.id.clone()))
            .collect();
        items.push((
            i,
            mesh.id.clone(),
            name.to_string(),
            part,
            def,
            mesh.vertex_count,
            ord,
            opa,
            vis,
            mesh.masks.len(),
            keyed,
        ));
    }

    let (shown, total) = cap_vec(items, opt.limit);
    if opt.json {
        let arr: Vec<Value> = shown
            .into_iter()
            .map(|(i, id, name, part, def, verts, ord, opa, vis, masks, keyed)| {
                json!({
                    "index": i,
                    "id": id,
                    "name": name,
                    "part": part,
                    "deformer": def,
                    "vertices": verts,
                    "order": ord,
                    "opacity": opa,
                    "visible": vis,
                    "masks": masks,
                    "keyed_on": keyed,
                })
            })
            .collect();
        return serde_json::to_string_pretty(&json!({ "total": total, "items": arr }))
            .map_err(|e| e.to_string());
    }

    let lines = shown
        .into_iter()
        .map(|(i, id, name, part, def, verts, ord, opa, vis, masks, keyed)| {
            let par = part.as_deref().unwrap_or("-");
            let df = def.as_deref().unwrap_or("-");
            let vis_s = if vis { "1" } else { "0" };
            let keys = if keyed.is_empty() { "-".to_string() } else { keyed.join(",") };
            let label = if name != id { format!("{id}\t{name}") } else { id };
            format!(
                "{i}\t{label}\tpart={par}\tdef={df}\tord={ord:.0}\topa={opa:.2}\tvis={vis_s}\tv={verts}\tmasks={masks}\tkeys={keys}"
            )
        })
        .collect();
    Ok(finish_table("meshes", lines, total))
}

fn list_deformers(doc: &Doc, opt: &ListOpts) -> Result<String, String> {
    let m = &doc.payload.model;
    let part_filter = match &opt.part {
        Some(k) => Some(doc.find_part(k).ok_or_else(|| format!("no part '{k}'"))?),
        None => None,
    };

    if opt.tree && !opt.json {
        let mut children: Vec<Vec<usize>> = vec![Vec::new(); m.deformers.len() + 1];
        let root_slot = m.deformers.len();
        for (i, d) in m.deformers.iter().enumerate() {
            let slot = d
                .parent_deformer
                .map(|p| p as usize)
                .filter(|&p| p < m.deformers.len())
                .unwrap_or(root_slot);
            if let Some(c) = children.get_mut(slot) {
                c.push(i);
            }
        }
        let mut lines = Vec::new();
        let mut stack: Vec<(usize, usize)> = children
            .get(root_slot)
            .map(|r| r.iter().rev().map(|&i| (i, 0)).collect())
            .unwrap_or_default();
        let mut seen = vec![false; m.deformers.len()];
        while let Some((di, depth)) = stack.pop() {
            if seen.get(di).copied().unwrap_or(true) {
                continue;
            }
            if let Some(s) = seen.get_mut(di) {
                *s = true;
            }
            if let Some(d) = m.deformers.get(di) {
                let name = doc.deformer_name(di);
                if matches_query(opt, &[&d.id, name]) {
                    let kind = deformer_kind_str(&d.kind);
                    let indent = "  ".repeat(depth);
                    let label =
                        if name != d.id { format!("{} ({name})", d.id) } else { d.id.clone() };
                    lines.push(format!("{indent}[{kind}] {label}"));
                }
            }
            if let Some(kids) = children.get(di) {
                stack.extend(kids.iter().rev().map(|&k| (k, depth + 1)));
            }
        }
        let (shown, total) = cap_vec(lines, opt.limit);
        return Ok(finish_table("deformers", shown, total));
    }

    let mut items = Vec::new();
    for (i, d) in m.deformers.iter().enumerate() {
        if let Some(pf) = part_filter {
            let in_part = d.parent_part.is_some_and(|pi| palette::within(m, pi as usize, pf));
            if !in_part {
                continue;
            }
        }
        let name = doc.deformer_name(i);
        if !matches_query(opt, &[&d.id, name]) {
            continue;
        }
        let kind = deformer_kind_str(&d.kind);
        let parent =
            d.parent_deformer.and_then(|pi| m.deformers.get(pi as usize)).map(|p| p.id.clone());
        let part = d.parent_part.and_then(|pi| m.parts.get(pi as usize)).map(|p| p.id.clone());
        let keyed: Vec<String> = d
            .binding
            .axes
            .iter()
            .filter_map(|a| m.parameters.get(a.parameter as usize).map(|p| p.id.clone()))
            .collect();
        let vis = doc.is_deformer_visible(i);
        items.push((i, d.id.clone(), name.to_string(), kind, parent, part, vis, keyed));
    }

    let (shown, total) = cap_vec(items, opt.limit);
    if opt.json {
        let arr: Vec<Value> = shown
            .into_iter()
            .map(|(i, id, name, kind, parent, part, vis, keyed)| {
                json!({
                    "index": i,
                    "id": id,
                    "name": name,
                    "kind": kind,
                    "parent": parent,
                    "part": part,
                    "visible": vis,
                    "keyed_on": keyed,
                })
            })
            .collect();
        return serde_json::to_string_pretty(&json!({ "total": total, "items": arr }))
            .map_err(|e| e.to_string());
    }

    let lines = shown
        .into_iter()
        .map(|(i, id, name, kind, parent, part, vis, keyed)| {
            let par = parent.as_deref().unwrap_or("-");
            let pt = part.as_deref().unwrap_or("-");
            let vis_s = if vis { "1" } else { "0" };
            let keys = if keyed.is_empty() { "-".to_string() } else { keyed.join(",") };
            let label = if name != id { format!("{id}\t{name}") } else { id };
            format!("{i}\t{label}\tkind={kind}\tparent={par}\tpart={pt}\tvis={vis_s}\tkeys={keys}")
        })
        .collect();
    Ok(finish_table("deformers", lines, total))
}

fn deformer_kind_str(k: &DeformerKind) -> &'static str {
    match k {
        DeformerKind::Warp(_) => "warp",
        DeformerKind::Rotation(_) => "rotation",
        DeformerKind::Bone(_) => "bone",
    }
}

fn list_params(doc: &Doc, opt: &ListOpts) -> Result<String, String> {
    let m = &doc.payload.model;
    let groups = doc.payload.display.as_ref().map(|d| d.groups.as_slice()).unwrap_or_default();

    let mut items = Vec::new();
    for (i, p) in m.parameters.iter().enumerate() {
        let name = doc.param_name(i);
        if !matches_query(opt, &[&p.id, name]) {
            continue;
        }
        let group = groups
            .iter()
            .find(|(_, members)| members.contains(&(i as u32)))
            .map(|(g, _)| g.clone());
        items.push((
            i,
            p.id.clone(),
            name.to_string(),
            p.min,
            p.default,
            p.max,
            p.blend_shape,
            group,
        ));
    }

    let (shown, total) = cap_vec(items, opt.limit);
    if opt.json {
        let arr: Vec<Value> = shown
            .into_iter()
            .map(|(i, id, name, min, def, max, bs, group)| {
                json!({
                    "index": i,
                    "id": id,
                    "name": name,
                    "min": min,
                    "default": def,
                    "max": max,
                    "blend_shape": bs,
                    "group": group,
                })
            })
            .collect();
        return serde_json::to_string_pretty(&json!({ "total": total, "items": arr }))
            .map_err(|e| e.to_string());
    }

    let lines = shown
        .into_iter()
        .map(|(i, id, name, min, def, max, bs, group)| {
            let grp = group.as_deref().unwrap_or("-");
            let bs_s = if bs { "\tblend_shape=1" } else { "" };
            let label = if name != id { format!("{id}\t{name}") } else { id };
            format!("{i}\t{label}\t[{min}..{def}..{max}]\tgroup={grp}{bs_s}")
        })
        .collect();
    Ok(finish_table("params", lines, total))
}

fn list_animations(doc: &Doc, opt: &ListOpts) -> Result<String, String> {
    let items: Vec<_> = doc
        .payload
        .animations
        .iter()
        .enumerate()
        .filter(|(_, a)| matches_query(opt, &[&a.name]))
        .collect();
    let (shown, total) = cap_vec(items, opt.limit);
    if opt.json {
        let arr: Vec<Value> = shown
            .into_iter()
            .map(|(i, a)| {
                json!({
                    "index": i,
                    "name": a.name,
                    "duration": a.duration,
                    "fps": a.fps,
                    "looped": a.looped,
                    "curves": a.curves.len(),
                })
            })
            .collect();
        return serde_json::to_string_pretty(&json!({ "total": total, "items": arr }))
            .map_err(|e| e.to_string());
    }
    let lines = shown
        .into_iter()
        .map(|(i, a)| {
            format!(
                "{i}\t{}\tdur={:.2}s\tfps={:.0}\tcurves={}",
                a.name,
                a.duration,
                a.fps,
                a.curves.len()
            )
        })
        .collect();
    Ok(finish_table("anims", lines, total))
}

fn list_expressions(doc: &Doc, opt: &ListOpts) -> Result<String, String> {
    let items: Vec<_> = doc
        .payload
        .expressions
        .iter()
        .enumerate()
        .filter(|(_, e)| matches_query(opt, &[&e.name]))
        .collect();
    let (shown, total) = cap_vec(items, opt.limit);
    if opt.json {
        let arr: Vec<Value> = shown
            .into_iter()
            .map(|(i, e)| {
                json!({
                    "index": i,
                    "name": e.name,
                    "params": e.params.len(),
                })
            })
            .collect();
        return serde_json::to_string_pretty(&json!({ "total": total, "items": arr }))
            .map_err(|e| e.to_string());
    }
    let lines = shown
        .into_iter()
        .map(|(i, e)| format!("{i}\t{}\tparams={}", e.name, e.params.len()))
        .collect();
    Ok(finish_table("exprs", lines, total))
}
