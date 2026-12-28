//! Headless document loading, saving, and object lookup for `kukuri`.
//!
//! Opens `.aom`, `.model3.json`, `.moc3`, `.cmo3`, paint documents (`.psd`,
//! `.kra`, `.clip`), and plain images (`.png`, `.jpg`) without any UI toolkit.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use ayatsuri_core::Puppet;
use ayatsuri_core::edit::Child;
use ayatsuri_format::{AomPayload, DisplayInfo, ExpressionBlend, Meta};
use ayatsuri_render::TexData;
use serde::Deserialize;

/// A loaded model document ready for inspection, rendering, or editing.
pub struct Doc {
    pub payload: AomPayload,
    pub source_format: &'static str,
    pub source_path: PathBuf,
    pub is_aom: bool,
}

#[derive(Deserialize)]
#[serde(rename_all = "PascalCase")]
struct Model3 {
    file_references: FileReferences,
    #[serde(default)]
    groups: Vec<Group3>,
}

#[derive(Deserialize)]
#[serde(rename_all = "PascalCase")]
struct Group3 {
    #[serde(default)]
    target: String,
    #[serde(default)]
    name: String,
    #[serde(default)]
    ids: Vec<String>,
}

#[derive(Deserialize)]
#[serde(rename_all = "PascalCase")]
struct FileReferences {
    moc: Option<String>,
    #[serde(default)]
    textures: Vec<String>,
    display_info: Option<String>,
    physics: Option<String>,
    pose: Option<String>,
    #[serde(default)]
    expressions: Vec<ExpRef>,
    #[serde(default)]
    motions: BTreeMap<String, Vec<MotionRef>>,
}

#[derive(Deserialize)]
#[serde(rename_all = "PascalCase")]
struct MotionRef {
    file: String,
}

#[derive(Deserialize)]
#[serde(rename_all = "PascalCase")]
struct ExpRef {
    name: String,
    file: String,
}

#[derive(Deserialize)]
#[serde(rename_all = "PascalCase")]
struct Cdi3 {
    #[serde(default)]
    parameters: Vec<Cdi3Entry>,
    #[serde(default)]
    parameter_groups: Vec<Cdi3Entry>,
    #[serde(default)]
    parts: Vec<Cdi3Entry>,
    #[serde(default)]
    combined_parameters: Vec<Vec<String>>,
}

#[derive(Deserialize)]
#[serde(rename_all = "PascalCase")]
struct Cdi3Entry {
    id: String,
    #[serde(default)]
    group_id: String,
    #[serde(default)]
    name: String,
}

struct Bundle {
    moc: PathBuf,
    textures: Vec<PathBuf>,
    display_info: Option<PathBuf>,
    physics: Option<PathBuf>,
    pose: Option<PathBuf>,
    groups: Option<Vec<(String, String, Vec<String>)>>,
    expressions: Vec<(String, PathBuf)>,
    motions: Vec<PathBuf>,
}

impl Doc {
    /// Load any supported model/project/artwork file into an `AomPayload`.
    pub fn load(path: &Path) -> Result<Self, String> {
        if !path.is_file() {
            return Err(format!("file not found: {}", path.display()));
        }
        let ext = path
            .extension()
            .and_then(|e| e.to_str())
            .map(str::to_ascii_lowercase)
            .unwrap_or_default();
        let file_name = path
            .file_name()
            .and_then(|n| n.to_str())
            .map(str::to_ascii_lowercase)
            .unwrap_or_default();

        if ext == "aom" {
            let bytes = std::fs::read(path).map_err(|e| format!("{}: {e}", path.display()))?;
            let payload =
                ayatsuri_format::read(&bytes).map_err(|e| format!("{}: {e}", path.display()))?;
            return Ok(Self {
                payload,
                source_format: "aom",
                source_path: path.to_path_buf(),
                is_aom: true,
            });
        }

        if ext == "moc3" || file_name.ends_with(".model3.json") || ext == "json" {
            let payload = load_moc3_bundle(path)?;
            return Ok(Self {
                payload,
                source_format: "moc3",
                source_path: path.to_path_buf(),
                is_aom: false,
            });
        }

        if ext == "cmo3" {
            let bytes = std::fs::read(path).map_err(|e| format!("{}: {e}", path.display()))?;
            let name = file_stem(path);
            let cmo = ayatsuri_import::from_cmo3(&bytes, &name)
                .map_err(|e| format!("{}: {e}", path.display()))?;
            let [hidden_meshes, hidden_parts, hidden_deformers] = cmo.hidden;
            let display = DisplayInfo {
                param_names: cmo.param_names,
                groups: cmo.param_groups,
                part_names: cmo.imported.part_names,
                mesh_names: cmo.imported.mesh_names,
                deformer_names: cmo.deformer_names,
                combined: (!cmo.combined.is_empty()).then_some(cmo.combined),
                hidden_meshes,
                hidden_parts,
                hidden_deformers,
                ..DisplayInfo::default()
            };
            let payload = AomPayload {
                meta: Meta { name, tool: "kukuri".into(), ..Meta::default() },
                model: cmo.imported.model,
                textures: cmo
                    .imported
                    .textures
                    .into_iter()
                    .map(serde_bytes::ByteBuf::from)
                    .collect(),
                display: Some(display),
                ..AomPayload::default()
            };
            return Ok(Self {
                payload,
                source_format: "cmo3",
                source_path: path.to_path_buf(),
                is_aom: false,
            });
        }

        if ayatsuri_import::is_paint_ext(&ext) {
            let bytes = std::fs::read(path).map_err(|e| format!("{}: {e}", path.display()))?;
            let imp = ayatsuri_import::from_paint(&bytes, &ext)
                .map_err(|e| format!("{}: {e}", path.display()))?;
            let name = file_stem(path);
            let display = DisplayInfo {
                part_names: imp.part_names,
                mesh_names: imp.mesh_names,
                ..DisplayInfo::default()
            };
            let payload = AomPayload {
                meta: Meta { name, tool: "kukuri".into(), ..Meta::default() },
                model: imp.model,
                textures: imp.textures.into_iter().map(serde_bytes::ByteBuf::from).collect(),
                display: Some(display),
                ..AomPayload::default()
            };
            let fmt = match ext.as_str() {
                "psd" => "psd",
                "kra" => "kra",
                _ => "clip",
            };
            return Ok(Self {
                payload,
                source_format: fmt,
                source_path: path.to_path_buf(),
                is_aom: false,
            });
        }

        if ayatsuri_import::is_image_ext(&ext) {
            let bytes = std::fs::read(path).map_err(|e| format!("{}: {e}", path.display()))?;
            let name = file_stem(path);
            let imp = ayatsuri_import::from_image(&bytes, &name, None)
                .map_err(|e| format!("{}: {e}", path.display()))?;
            let display = DisplayInfo {
                part_names: imp.part_names,
                mesh_names: imp.mesh_names,
                ..DisplayInfo::default()
            };
            let payload = AomPayload {
                meta: Meta { name, tool: "kukuri".into(), ..Meta::default() },
                model: imp.model,
                textures: imp.textures.into_iter().map(serde_bytes::ByteBuf::from).collect(),
                display: Some(display),
                ..AomPayload::default()
            };
            return Ok(Self {
                payload,
                source_format: "image",
                source_path: path.to_path_buf(),
                is_aom: false,
            });
        }

        Err(format!("unsupported format: {}", path.display()))
    }

    /// Save as `.aom` file.
    pub fn save_aom(&self, path: &Path) -> Result<(), String> {
        if let Some(parent) = path.parent()
            && !parent.as_os_str().is_empty()
        {
            std::fs::create_dir_all(parent).map_err(|e| format!("{}: {e}", parent.display()))?;
        }
        let bytes = ayatsuri_format::write(&self.payload)
            .map_err(|e| format!("encode {}: {e}", path.display()))?;
        std::fs::write(path, bytes).map_err(|e| format!("write {}: {e}", path.display()))
    }

    /// Resolve output path for an edit command.
    pub fn resolve_save_path(&self, out: Option<&Path>) -> Result<PathBuf, String> {
        if let Some(p) = out {
            return Ok(p.to_path_buf());
        }
        if self.is_aom {
            return Ok(self.source_path.clone());
        }
        Err(format!(
            "input is {} (read-only in-place); pass -o <out.aom> to save edits",
            self.source_format
        ))
    }

    /// Project name (meta name or file stem).
    pub fn name(&self) -> String {
        if !self.payload.meta.name.is_empty() {
            self.payload.meta.name.clone()
        } else {
            file_stem(&self.source_path)
        }
    }

    /// Decode embedded texture PNGs/JPEGs into RGBA `TexData`.
    pub fn decode_textures(&self) -> Result<Vec<TexData>, String> {
        let mut out = Vec::with_capacity(self.payload.textures.len());
        for (i, bytes) in self.payload.textures.iter().enumerate() {
            if bytes.is_empty() {
                out.push(TexData { width: 1, height: 1, rgba: vec![0, 0, 0, 0] });
                continue;
            }
            let img = image::load_from_memory(bytes)
                .map_err(|e| format!("texture {i}: {e}"))?
                .into_rgba8();
            out.push(TexData { width: img.width(), height: img.height(), rgba: img.into_raw() });
        }
        Ok(out)
    }

    /// Build a live `Puppet` with display-level visibility applied.
    pub fn puppet(&self) -> Puppet {
        let mut p = Puppet::new(self.payload.model.clone());
        if let Some(d) = &self.payload.display {
            for &mi in &d.hidden_meshes {
                p.set_mesh_visible(mi as usize, false);
            }
            for &di in &d.hidden_deformers {
                p.set_deformer_visible(di as usize, false);
            }
            for &pi in &d.hidden_parts {
                p.set_part_opacity(pi as usize, 0.0);
            }
        }
        p
    }

    pub fn display_mut(&mut self) -> &mut DisplayInfo {
        self.payload.display.get_or_insert_with(DisplayInfo::default)
    }

    pub fn part_name(&self, idx: usize) -> &str {
        self.payload
            .display
            .as_ref()
            .and_then(|d| d.part_names.get(idx))
            .filter(|s| !s.is_empty())
            .map(String::as_str)
            .or_else(|| self.payload.model.parts.get(idx).map(|p| p.id.as_str()))
            .unwrap_or("")
    }

    pub fn mesh_name(&self, idx: usize) -> &str {
        self.payload
            .display
            .as_ref()
            .and_then(|d| d.mesh_names.get(idx))
            .filter(|s| !s.is_empty())
            .map(String::as_str)
            .or_else(|| self.payload.model.art_meshes.get(idx).map(|m| m.id.as_str()))
            .unwrap_or("")
    }

    pub fn deformer_name(&self, idx: usize) -> &str {
        self.payload
            .display
            .as_ref()
            .and_then(|d| d.deformer_names.get(idx))
            .filter(|s| !s.is_empty())
            .map(String::as_str)
            .or_else(|| self.payload.model.deformers.get(idx).map(|d| d.id.as_str()))
            .unwrap_or("")
    }

    pub fn param_name(&self, idx: usize) -> &str {
        self.payload
            .display
            .as_ref()
            .and_then(|d| d.param_names.get(idx))
            .filter(|s| !s.is_empty())
            .map(String::as_str)
            .or_else(|| self.payload.model.parameters.get(idx).map(|p| p.id.as_str()))
            .unwrap_or("")
    }

    pub fn find_part(&self, key: &str) -> Option<usize> {
        let m = &self.payload.model;
        m.parts
            .iter()
            .position(|p| p.id == key)
            .or_else(|| (0..m.parts.len()).find(|&i| self.part_name(i) == key))
    }

    pub fn find_mesh(&self, key: &str) -> Option<usize> {
        let m = &self.payload.model;
        m.art_meshes
            .iter()
            .position(|x| x.id == key)
            .or_else(|| (0..m.art_meshes.len()).find(|&i| self.mesh_name(i) == key))
    }

    pub fn find_deformer(&self, key: &str) -> Option<usize> {
        let m = &self.payload.model;
        m.deformers
            .iter()
            .position(|d| d.id == key)
            .or_else(|| (0..m.deformers.len()).find(|&i| self.deformer_name(i) == key))
    }

    pub fn find_param(&self, key: &str) -> Option<usize> {
        let m = &self.payload.model;
        m.parameters
            .iter()
            .position(|p| p.id == key)
            .or_else(|| (0..m.parameters.len()).find(|&i| self.param_name(i) == key))
    }

    pub fn find_child(&self, key: &str) -> Result<Child, String> {
        self.find_mesh(key)
            .map(Child::Mesh)
            .or_else(|| self.find_deformer(key).map(Child::Deformer))
            .ok_or_else(|| format!("no mesh or deformer '{key}'"))
    }

    pub fn reset_params(&self, puppet: &mut Puppet) {
        for (i, p) in self.payload.model.parameters.iter().enumerate() {
            puppet.set_value(i, p.default);
        }
    }

    pub fn apply_expression(&self, puppet: &mut Puppet, name: &str) -> Result<(), String> {
        let expr = self
            .payload
            .expressions
            .iter()
            .find(|e| e.name.eq_ignore_ascii_case(name))
            .ok_or_else(|| format!("no expression '{name}'"))?;
        for ep in &expr.params {
            if let Some(pi) = self.find_param(&ep.id) {
                let cur = puppet.value(pi);
                let next = match ep.blend {
                    ExpressionBlend::Add => cur + ep.value,
                    ExpressionBlend::Multiply => cur * ep.value,
                    ExpressionBlend::Overwrite => ep.value,
                };
                puppet.set_value(pi, next);
            }
        }
        Ok(())
    }

    pub fn apply_params(&self, puppet: &mut Puppet, pairs: &[(String, f32)]) -> Result<(), String> {
        for (id, val) in pairs {
            let pi = self.find_param(id).ok_or_else(|| format!("unknown parameter '{id}'"))?;
            puppet.set_value(pi, *val);
        }
        Ok(())
    }

    /// Whether a part is effectively hidden (either `visible == false` or in `display.hidden_parts`).
    pub fn is_part_visible(&self, idx: usize) -> bool {
        let model_vis = self.payload.model.parts.get(idx).is_some_and(|p| p.visible);
        let disp_hidden =
            self.payload.display.as_ref().is_some_and(|d| d.hidden_parts.contains(&(idx as u32)));
        model_vis && !disp_hidden
    }

    /// Whether a mesh is effectively visible.
    pub fn is_mesh_visible(&self, idx: usize) -> bool {
        let model_vis = self.payload.model.art_meshes.get(idx).is_some_and(|m| m.visible);
        let disp_hidden =
            self.payload.display.as_ref().is_some_and(|d| d.hidden_meshes.contains(&(idx as u32)));
        model_vis && !disp_hidden
    }

    /// Whether a deformer is effectively visible.
    pub fn is_deformer_visible(&self, idx: usize) -> bool {
        let model_vis = self.payload.model.deformers.get(idx).is_some_and(|d| d.visible);
        let disp_hidden = self
            .payload
            .display
            .as_ref()
            .is_some_and(|d| d.hidden_deformers.contains(&(idx as u32)));
        model_vis && !disp_hidden
    }
}

fn file_stem(path: &Path) -> String {
    let name = path.file_name().and_then(|s| s.to_str()).unwrap_or("model");
    if let Some(stem) = name.strip_suffix(".model3.json") {
        return stem.to_string();
    }
    path.file_stem().and_then(|s| s.to_str()).map(str::to_string).unwrap_or_else(|| "model".into())
}

fn load_moc3_bundle(path: &Path) -> Result<AomPayload, String> {
    let bundle = resolve_bundle(path)?;
    let bytes = std::fs::read(&bundle.moc).map_err(|e| format!("{}: {e}", bundle.moc.display()))?;
    let mut model =
        ayatsuri_import::from_moc3(&bytes).map_err(|e| format!("{}: {e}", bundle.moc.display()))?;

    let physics_path = bundle.physics.clone().or_else(|| {
        let stem = bundle.moc.file_stem()?.to_string_lossy().into_owned();
        let sibling = bundle.moc.with_file_name(format!("{stem}.physics3.json"));
        sibling.exists().then_some(sibling)
    });
    if let Some(pp) = physics_path
        && let Ok(b) = std::fs::read(&pp)
        && let Ok(rig) = ayatsuri_import::from_physics3(&b)
    {
        model.physics = Some(rig);
    }

    let pose_path = bundle.pose.clone().or_else(|| {
        let stem = bundle.moc.file_stem()?.to_string_lossy().into_owned();
        let sibling = bundle.moc.with_file_name(format!("{stem}.pose3.json"));
        sibling.exists().then_some(sibling)
    });
    if let Some(pp) = pose_path
        && let Ok(b) = std::fs::read(&pp)
        && let Ok(rig) = ayatsuri_import::from_pose3(&b)
    {
        model.pose = Some(rig);
    }

    let mut textures = Vec::with_capacity(bundle.textures.len());
    for p in &bundle.textures {
        let data = std::fs::read(p).map_err(|e| format!("texture {}: {e}", p.display()))?;
        textures.push(serde_bytes::ByteBuf::from(data));
    }

    let mut display = DisplayInfo { model_groups: bundle.groups, ..DisplayInfo::default() };
    if let Some(cdi_path) = bundle.display_info
        && let Ok(b) = std::fs::read(&cdi_path)
        && let Ok(cdi) = serde_json::from_slice::<Cdi3>(&b)
    {
        apply_cdi3(&model, &cdi, &mut display);
    }

    let mut expressions = Vec::new();
    for (ename, epath) in &bundle.expressions {
        if let Ok(b) = std::fs::read(epath)
            && let Ok(e) = ayatsuri_import::from_exp3(&b, ename)
        {
            expressions.push(e);
        }
    }

    let mut animations = Vec::new();
    for mpath in &bundle.motions {
        let mname = mpath
            .file_name()
            .and_then(|n| n.to_str())
            .and_then(|n| n.strip_suffix(".motion3.json"))
            .unwrap_or("motion");
        if let Ok(b) = std::fs::read(mpath)
            && let Ok(a) = ayatsuri_import::from_motion3(&b, mname)
        {
            animations.push(a);
        }
    }

    let name = file_stem(&bundle.moc);
    Ok(AomPayload {
        meta: Meta { name, tool: "kukuri".into(), ..Meta::default() },
        model,
        textures,
        display: Some(display),
        animations,
        expressions,
        ..AomPayload::default()
    })
}

fn apply_cdi3(model: &ayatsuri_format::Model, cdi: &Cdi3, display: &mut DisplayInfo) {
    display.param_names = model
        .parameters
        .iter()
        .map(|p| {
            cdi.parameters
                .iter()
                .find(|e| e.id == p.id && !e.name.is_empty())
                .map(|e| e.name.clone())
                .unwrap_or_else(|| p.id.clone())
        })
        .collect();

    display.part_names = model
        .parts
        .iter()
        .map(|p| {
            cdi.parts
                .iter()
                .find(|e| e.id == p.id && !e.name.is_empty())
                .map(|e| e.name.clone())
                .unwrap_or_else(|| p.id.clone())
        })
        .collect();

    let mut groups: Vec<(String, Vec<u32>)> = Vec::new();
    for g in &cdi.parameter_groups {
        let members: Vec<u32> = model
            .parameters
            .iter()
            .enumerate()
            .filter_map(|(i, p)| {
                cdi.parameters.iter().find(|e| e.id == p.id && e.group_id == g.id).map(|_| i as u32)
            })
            .collect();
        if !members.is_empty() {
            let label = if g.name.is_empty() { g.id.clone() } else { g.name.clone() };
            groups.push((label, members));
        }
    }
    display.groups = groups;

    let combined: Vec<(u32, u32)> = cdi
        .combined_parameters
        .iter()
        .filter_map(|pair| {
            let a = pair.first()?;
            let b = pair.get(1)?;
            let ia = model.parameters.iter().position(|p| &p.id == a)? as u32;
            let ib = model.parameters.iter().position(|p| &p.id == b)? as u32;
            Some((ia, ib))
        })
        .collect();
    if !combined.is_empty() {
        display.combined = Some(combined);
    }
}

fn resolve_bundle(path: &Path) -> Result<Bundle, String> {
    let from_json = |json_path: &Path| -> Result<Bundle, String> {
        let dir = json_path.parent().unwrap_or(Path::new("."));
        let bytes =
            std::fs::read(json_path).map_err(|e| format!("{}: {e}", json_path.display()))?;
        let m: Model3 =
            serde_json::from_slice(&bytes).map_err(|e| format!("{}: {e}", json_path.display()))?;
        let moc = m
            .file_references
            .moc
            .ok_or_else(|| format!("{}: missing FileReferences.Moc", json_path.display()))?;
        Ok(Bundle {
            moc: dir.join(moc),
            textures: m.file_references.textures.iter().map(|t| dir.join(t)).collect(),
            display_info: m.file_references.display_info.map(|d| dir.join(d)),
            physics: m.file_references.physics.map(|d| dir.join(d)),
            pose: m.file_references.pose.map(|d| dir.join(d)),
            groups: Some(m.groups.into_iter().map(|g| (g.target, g.name, g.ids)).collect()),
            expressions: find_beside(
                dir,
                m.file_references
                    .expressions
                    .into_iter()
                    .map(|e| (e.name, dir.join(e.file)))
                    .collect(),
                ".exp3.json",
            ),
            motions: find_beside(
                dir,
                m.file_references
                    .motions
                    .into_values()
                    .flatten()
                    .map(|r| (String::new(), dir.join(r.file)))
                    .collect(),
                ".motion3.json",
            )
            .into_iter()
            .map(|(_, p)| p)
            .collect(),
        })
    };

    if path.extension().is_some_and(|e| e.eq_ignore_ascii_case("json")) {
        return from_json(path);
    }

    let dir = path.parent().unwrap_or(Path::new("."));
    let file_name = path.file_name().map(|s| s.to_string_lossy().into_owned()).unwrap_or_default();
    if let Ok(entries) = std::fs::read_dir(dir) {
        for entry in entries.flatten() {
            let p = entry.path();
            if p.file_name().is_some_and(|n| n.to_string_lossy().ends_with(".model3.json"))
                && let Ok(b) = from_json(&p)
                && b.moc.file_name().is_some_and(|n| n.to_string_lossy() == file_name)
            {
                return Ok(b);
            }
        }
    }

    Ok(Bundle {
        moc: path.to_path_buf(),
        textures: Vec::new(),
        display_info: None,
        physics: None,
        pose: None,
        groups: None,
        expressions: find_beside(dir, Vec::new(), ".exp3.json"),
        motions: find_beside(dir, Vec::new(), ".motion3.json")
            .into_iter()
            .map(|(_, p)| p)
            .collect(),
    })
}

fn find_beside(
    dir: &Path,
    mut listed: Vec<(String, PathBuf)>,
    suffix: &str,
) -> Vec<(String, PathBuf)> {
    listed.retain(|(_, p)| p.starts_with(dir) && p.is_file());
    let mut seen: Vec<PathBuf> = listed.iter().map(|(_, p)| p.clone()).collect();
    let mut found = Vec::new();
    let mut scan = |d: &Path, acc: &mut Vec<(String, PathBuf)>| {
        let Ok(entries) = std::fs::read_dir(d) else { return };
        let mut paths: Vec<PathBuf> = entries.flatten().map(|e| e.path()).collect();
        paths.sort();
        for p in paths {
            let file = p.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
            if let Some(stem) = file.strip_suffix(suffix)
                && p.is_file()
                && !seen.contains(&p)
            {
                seen.push(p.clone());
                acc.push((stem.to_string(), p));
            }
        }
    };
    scan(dir, &mut found);
    if let Ok(entries) = std::fs::read_dir(dir) {
        let mut subdirs: Vec<PathBuf> =
            entries.flatten().map(|e| e.path()).filter(|p| p.is_dir()).collect();
        subdirs.sort();
        for sub in subdirs {
            scan(&sub, &mut found);
        }
    }
    listed.extend(found);
    listed.truncate(256);
    listed
}
