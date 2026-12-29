//! Standalone headless screenshot renderer: GPU offscreen (`ayatsuri-render`
//! with MSAA) plus multi-threaded CPU supersampled fallback.
//!
//! Supports full-canvas renders, isolated `--part` / `--mesh` renders with
//! optional `--crop`, background fills, and `--poses` + `--grid` contact sheets.

use std::collections::HashSet;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use ayatsuri_core::{Puppet, palette};
use ayatsuri_format::model::{Blend, Canvas, ColorBlend, flags};
use ayatsuri_render::{
    BlendMode, Cmd, GpuRenderer, MaskMode, NO_CLIP, Packet, TexData, Vertex, supported_samples,
    wgpu,
};

use crate::doc::Doc;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Bg {
    Transparent,
    Color([u8; 4]),
}

impl Bg {
    pub fn parse(spec: &str) -> Result<Self, String> {
        let s = spec.trim().to_ascii_lowercase();
        match s.as_str() {
            "" | "transparent" | "none" | "clear" => Ok(Self::Transparent),
            "white" => Ok(Self::Color([255, 255, 255, 255])),
            "black" => Ok(Self::Color([0, 0, 0, 255])),
            "checker" | "gray" | "grey" => Ok(Self::Color([42, 42, 46, 255])),
            _ => {
                let hex = s.strip_prefix('#').unwrap_or(&s);
                let byte = |range: std::ops::Range<usize>| -> Result<u8, String> {
                    let part = hex.get(range).ok_or_else(|| bad_bg(spec))?;
                    u8::from_str_radix(part, 16).map_err(|_| bad_bg(spec))
                };
                if hex.len() == 6 {
                    Ok(Self::Color([byte(0..2)?, byte(2..4)?, byte(4..6)?, 255]))
                } else if hex.len() == 8 {
                    Ok(Self::Color([byte(0..2)?, byte(2..4)?, byte(4..6)?, byte(6..8)?]))
                } else {
                    Err(bad_bg(spec))
                }
            }
        }
    }
}

fn bad_bg(spec: &str) -> String {
    format!("invalid --bg '{spec}' (use transparent, white, black, or #RRGGBB)")
}

pub struct ShotOpts {
    pub width: u32,
    pub params: Vec<(String, f32)>,
    pub expr: Option<String>,
    pub part: Option<String>,
    pub mesh: Option<String>,
    pub crop: bool,
    pub bg: Bg,
    pub bg_image: Option<PathBuf>,
    pub aa: usize,
    pub cpu: bool,
    pub poses: Vec<String>,
    pub grid: Option<u32>,
}

impl Default for ShotOpts {
    fn default() -> Self {
        Self {
            width: 512,
            params: Vec::new(),
            expr: None,
            part: None,
            mesh: None,
            crop: false,
            bg: Bg::Transparent,
            bg_image: None,
            aa: 2,
            cpu: false,
            poses: Vec::new(),
            grid: None,
        }
    }
}

pub struct RenderedImage {
    pub width: u32,
    pub height: u32,
    pub rgba: Vec<u8>,
    pub backend: &'static str,
    pub tiles: usize,
}

#[derive(Clone, Copy)]
pub(crate) struct ViewRect {
    pub(crate) x0: f32,
    pub(crate) y0: f32,
    pub(crate) w: f32,
    pub(crate) h: f32,
}

pub fn render_shot(doc: &Doc, opts: &ShotOpts) -> Result<RenderedImage, String> {
    let textures = doc.decode_textures()?;
    let keep = resolve_filter(doc, opts.part.as_deref(), opts.mesh.as_deref())?;
    let mut puppet = doc.puppet();

    let mut gpu = if opts.cpu { None } else { GpuOffscreen::new(textures.clone()) };
    let backend = if gpu.is_some() { "gpu" } else { "cpu" };

    if opts.poses.is_empty() {
        doc.reset_params(&mut puppet);
        if let Some(expr) = &opts.expr {
            doc.apply_expression(&mut puppet, expr)?;
        }
        doc.apply_params(&mut puppet, &opts.params)?;
        if puppet.has_pose() {
            puppet.step_pose(10.0);
        }
        puppet.update();

        let rect = compute_view(&puppet, keep.as_ref(), opts.crop)?;
        let (w, h, mut rgba) =
            draw_frame(&mut gpu, &puppet, &textures, opts.width, rect, keep.as_ref(), opts.aa)?;
        if let Some(bg_path) = &opts.bg_image {
            let bg_px = load_bg_image_fitted(bg_path, w, h)?;
            composite_over_bg_image(&mut rgba, &bg_px);
        } else {
            apply_bg(&mut rgba, opts.bg);
        }
        return Ok(RenderedImage { width: w, height: h, rgba, backend, tiles: 1 });
    }

    // Contact sheet mode: render multiple poses into one compact PNG grid.
    let tile_count = opts.poses.len();
    let cols = opts
        .grid
        .unwrap_or_else(|| (tile_count as f32).sqrt().ceil() as u32)
        .clamp(1, tile_count as u32);
    let rows = (tile_count as u32).div_ceil(cols);
    let pad = 4u32;
    let total_w = opts.width.clamp(64, 4096);
    let tile_w = ((total_w.saturating_sub(pad * (cols.saturating_sub(1)))) / cols).max(32);

    let mut tiles: Vec<(u32, u32, Vec<u8>)> = Vec::with_capacity(tile_count);
    let mut fixed_rect: Option<ViewRect> = None;

    for pose_spec in &opts.poses {
        doc.reset_params(&mut puppet);
        if let Some(expr) = &opts.expr {
            doc.apply_expression(&mut puppet, expr)?;
        }
        doc.apply_params(&mut puppet, &opts.params)?;
        apply_pose_spec(doc, &mut puppet, pose_spec)?;
        if puppet.has_pose() {
            puppet.step_pose(10.0);
        }
        puppet.update();

        let rect = match fixed_rect {
            Some(r) => r,
            None => {
                let r = compute_view(&puppet, keep.as_ref(), opts.crop)?;
                fixed_rect = Some(r);
                r
            }
        };
        let (tw, th, mut px) =
            draw_frame(&mut gpu, &puppet, &textures, tile_w, rect, keep.as_ref(), opts.aa)?;
        apply_bg(&mut px, opts.bg);
        tiles.push((tw, th, px));
    }

    let cell_w = tiles.iter().map(|t| t.0).max().unwrap_or(tile_w);
    let cell_h = tiles.iter().map(|t| t.1).max().unwrap_or(tile_w);
    let out_w = cols * cell_w + pad * cols.saturating_sub(1);
    let out_h = rows * cell_h + pad * rows.saturating_sub(1);
    let bg_px = match opts.bg {
        Bg::Transparent => [0, 0, 0, 0],
        Bg::Color(c) => c,
    };
    let mut canvas = vec![0u8; (out_w as usize) * (out_h as usize) * 4];
    for px in canvas.as_chunks_mut::<4>().0 {
        *px = bg_px;
    }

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

    Ok(RenderedImage { width: out_w, height: out_h, rgba: canvas, backend, tiles: tile_count })
}

pub fn parse_param_pair(spec: &str) -> Result<(String, f32), String> {
    let (k, v) = spec.split_once('=').ok_or_else(|| format!("expected ID=VALUE, got '{spec}'"))?;
    let val: f32 = v.trim().parse().map_err(|_| format!("invalid number in '{spec}'"))?;
    if !val.is_finite() {
        return Err(format!("non-finite number in '{spec}'"));
    }
    Ok((k.trim().to_string(), val))
}

pub(crate) fn apply_pose_spec(doc: &Doc, puppet: &mut Puppet, spec: &str) -> Result<(), String> {
    let s = spec.trim();
    if s.is_empty() || s.eq_ignore_ascii_case("default") || s.eq_ignore_ascii_case("rest") {
        return Ok(());
    }
    for token in s.split(',') {
        let token = token.trim();
        if token.is_empty() {
            continue;
        }
        if let Some(expr_name) = token.strip_prefix("expr:") {
            doc.apply_expression(puppet, expr_name.trim())?;
        } else {
            let pair = parse_param_pair(token)?;
            doc.apply_params(puppet, &[pair])?;
        }
    }
    Ok(())
}

pub(crate) fn resolve_filter(
    doc: &Doc,
    part: Option<&str>,
    mesh: Option<&str>,
) -> Result<Option<HashSet<usize>>, String> {
    if part.is_none() && mesh.is_none() {
        return Ok(None);
    }
    let m = &doc.payload.model;
    let mut set = HashSet::new();
    if let Some(pk) = part {
        let pi = doc.find_part(pk).ok_or_else(|| format!("no part '{pk}'"))?;
        for (mi, mesh) in m.art_meshes.iter().enumerate() {
            if mesh.parent_part.is_some_and(|mp| palette::within(m, mp as usize, pi)) {
                set.insert(mi);
            }
        }
    }
    if let Some(mk) = mesh {
        let mi = doc.find_mesh(mk).ok_or_else(|| format!("no mesh '{mk}'"))?;
        set.insert(mi);
    }
    if set.is_empty() {
        return Err("filter matched no meshes".into());
    }
    Ok(Some(set))
}

pub(crate) fn compute_view(
    puppet: &Puppet,
    keep: Option<&HashSet<usize>>,
    crop: bool,
) -> Result<ViewRect, String> {
    let c = puppet.model().canvas;
    let full = ViewRect { x0: 0.0, y0: 0.0, w: c.width.max(1.0), h: c.height.max(1.0) };
    if !crop {
        return Ok(full);
    }
    let (mut x0, mut y0, mut x1, mut y1) = (f32::MAX, f32::MAX, f32::MIN, f32::MIN);
    for d in puppet.drawables() {
        if d.opacity <= 0.0 {
            continue;
        }
        if let Some(set) = keep
            && !set.contains(&d.mesh)
        {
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
    if x0 > x1 || y0 > y1 {
        return Ok(full);
    }
    let pad = ((x1 - x0).max(y1 - y0) * 0.04).max(4.0);
    let x0 = x0 - pad;
    let y0 = y0 - pad;
    let w = (x1 - x0 + pad).max(1.0);
    let h = (y1 - y0 + pad).max(1.0);
    Ok(ViewRect { x0, y0, w, h })
}

pub(crate) fn draw_frame(
    gpu: &mut Option<GpuOffscreen>,
    puppet: &Puppet,
    textures: &[TexData],
    width: u32,
    rect: ViewRect,
    keep: Option<&HashSet<usize>>,
    aa: usize,
) -> Result<(u32, u32, Vec<u8>), String> {
    let w = width.clamp(16, 4096);
    if let Some(g) = gpu.as_mut()
        && let Some(out) = g.draw(puppet, w, rect, keep)
    {
        return Ok(out);
    }
    Ok(render_cpu(puppet, textures, w, rect, keep, aa))
}

pub(crate) fn load_bg_image_fitted(
    path: &Path,
    target_w: u32,
    target_h: u32,
) -> Result<Vec<u8>, String> {
    let img = image::open(path).map_err(|e| format!("{}: {e}", path.display()))?.into_rgba8();
    let (sw, sh) = (img.width().max(1), img.height().max(1));
    let scale = (target_w as f64 / sw as f64).max(target_h as f64 / sh as f64);
    let nw = ((sw as f64 * scale).ceil() as u32).max(target_w);
    let nh = ((sh as f64 * scale).ceil() as u32).max(target_h);
    let resized = image::imageops::resize(&img, nw, nh, image::imageops::FilterType::Triangle);
    let ox = (nw - target_w) / 2;
    let oy = (nh - target_h) / 2;
    let cropped = image::imageops::crop_imm(&resized, ox, oy, target_w, target_h).to_image();
    Ok(cropped.into_raw())
}

pub(crate) fn composite_over_bg_image(rgba: &mut [u8], bg_rgba: &[u8]) {
    for ([fr, fg_c, fb, fa], &[br, bg_c, bb, ba]) in
        rgba.as_chunks_mut::<4>().0.iter_mut().zip(bg_rgba.as_chunks::<4>().0.iter())
    {
        let sa = f32::from(*fa) / 255.0;
        let baf = f32::from(ba) / 255.0;
        let out_a = sa + baf * (1.0 - sa);
        if out_a <= 1e-6 {
            *fr = 0;
            *fg_c = 0;
            *fb = 0;
            *fa = 0;
            continue;
        }
        let blend = |sc: u8, bc: u8| -> u8 {
            let v = (f32::from(sc) * sa + f32::from(bc) * baf * (1.0 - sa)) / out_a;
            v.round().clamp(0.0, 255.0) as u8
        };
        *fr = blend(*fr, br);
        *fg_c = blend(*fg_c, bg_c);
        *fb = blend(*fb, bb);
        *fa = (out_a * 255.0).round().clamp(0.0, 255.0) as u8;
    }
}

pub(crate) fn apply_bg(rgba: &mut [u8], bg: Bg) {
    let Bg::Color([br, bg_c, bb, ba]) = bg else { return };
    let baf = f32::from(ba) / 255.0;
    for [r, g, b, a] in rgba.as_chunks_mut::<4>().0 {
        let sa = f32::from(*a) / 255.0;
        let out_a = sa + baf * (1.0 - sa);
        if out_a <= 1e-6 {
            *r = 0;
            *g = 0;
            *b = 0;
            *a = 0;
            continue;
        }
        let blend_c = |sc: u8, bc: u8| -> u8 {
            let v = (f32::from(sc) * sa + f32::from(bc) * baf * (1.0 - sa)) / out_a;
            v.round().clamp(0.0, 255.0) as u8
        };
        *r = blend_c(*r, br);
        *g = blend_c(*g, bg_c);
        *b = blend_c(*b, bb);
        *a = (out_a * 255.0).round().clamp(0.0, 255.0) as u8;
    }
}

// ---- GPU offscreen renderer ------------------------------------------------

pub(crate) struct GpuOffscreen {
    device: wgpu::Device,
    queue: wgpu::Queue,
    renderer: GpuRenderer,
    textures: Option<Arc<Vec<TexData>>>,
    max_side: u32,
}

impl GpuOffscreen {
    pub(crate) fn new(textures: Vec<TexData>) -> Option<Self> {
        let instance = wgpu::Instance::default();
        let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            ..Default::default()
        }))
        .ok()?;
        let limits = adapter.limits();
        let max_side = limits.max_texture_dimension_2d;
        let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            label: Some("kukuri-cli"),
            required_limits: limits,
            ..Default::default()
        }))
        .ok()?;
        let samples = supported_samples(&adapter, &device, 4);
        let renderer =
            GpuRenderer::with_samples(&device, &queue, wgpu::TextureFormat::Rgba8Unorm, samples);
        Some(Self { device, queue, renderer, textures: Some(Arc::new(textures)), max_side })
    }

    fn draw(
        &mut self,
        puppet: &Puppet,
        width: u32,
        rect: ViewRect,
        keep: Option<&HashSet<usize>>,
    ) -> Option<(u32, u32, Vec<u8>)> {
        let w = width.max(1).min(self.max_side);
        let h = ((rect.h * (w as f32 / rect.w.max(1.0))).round() as u32).clamp(1, self.max_side);
        let sx = 2.0 / rect.w.max(1.0);
        let sy = -2.0 / rect.h.max(1.0);
        let ox = -1.0 - rect.x0 * sx;
        let oy = 1.0 - rect.y0 * sy;
        let mut packet = build_packet(puppet, w, h, [sx, sy, ox, oy], keep);
        packet.textures = self.textures.take();
        let mut enc = self.device.create_command_encoder(&Default::default());
        self.renderer.prepare(&self.device, &self.queue, &mut enc, &packet);
        self.queue.submit([enc.finish()]);
        let mut px = self.renderer.read_frame(&self.device, &self.queue)?;
        unpremultiply(&mut px);
        Some((w, h, px))
    }
}

fn unpremultiply(px: &mut [u8]) {
    for p in px.as_chunks_mut::<4>().0 {
        let a = u32::from(p[3]);
        if a == 0 || a == 255 {
            continue;
        }
        for c in p.iter_mut().take(3) {
            *c = ((u32::from(*c) * 255 + a / 2) / a).min(255) as u8;
        }
    }
}

fn blend_mode(b: Blend) -> BlendMode {
    match b.color {
        ColorBlend::AddCompatible => BlendMode::Additive,
        ColorBlend::MultiplyCompatible => BlendMode::Multiplicative,
        _ if b.is_simple() => BlendMode::Normal,
        _ => BlendMode::Advanced { color: b.color.code(), alpha: b.alpha.code() },
    }
}

fn push_mesh(
    verts: &mut Vec<Vertex>,
    indices: &mut Vec<u32>,
    c: &Canvas,
    positions: &[f32],
    uvs: &[f32],
    tris: &[u16],
    color: [f32; 4],
    screen: [f32; 3],
) -> std::ops::Range<u32> {
    let base = verts.len() as u32;
    let start = indices.len() as u32;
    let (pos_pairs, _) = positions.as_chunks::<2>();
    let (uv_pairs, _) = uvs.as_chunks::<2>();
    for (xy, uv) in pos_pairs.iter().zip(uv_pairs) {
        verts.push(Vertex {
            pos: [c.origin_x + xy[0] * c.pixels_per_unit, c.origin_y + xy[1] * c.pixels_per_unit],
            uv: [uv[0], uv[1]],
            color,
            clip: NO_CLIP,
            screen: [screen[0], screen[1], screen[2], 0.0],
        });
    }
    indices.extend(tris.iter().map(|&i| base + u32::from(i)));
    start..indices.len() as u32
}

struct FrameBuilder<'a> {
    puppet: &'a Puppet,
    c: Canvas,
    to_ndc: [f32; 4],
    verts: Vec<Vertex>,
    indices: Vec<u32>,
    cmds: Vec<Cmd>,
    last_masks: Option<(Vec<u32>, Vec<Vec<u32>>)>,
}

impl FrameBuilder<'_> {
    fn mask_set(&mut self, masks: &[u32], and: &[Vec<u32>]) {
        if self.last_masks.as_ref().is_some_and(|(m, a)| m == masks && a == and) {
            return;
        }
        self.last_masks = Some((masks.to_vec(), and.to_vec()));
        let shapes = self.mask_shapes(masks);
        let and = and.iter().map(|set| self.mask_shapes(set)).collect();
        self.cmds.push(Cmd::MaskSet { shapes, and });
    }

    fn mask_shapes(&mut self, masks: &[u32]) -> Vec<(std::ops::Range<u32>, u32)> {
        let mut shapes = Vec::new();
        for &src in masks {
            if let Some(g) = self.puppet.mesh_geometry(src as usize) {
                let range = push_mesh(
                    &mut self.verts,
                    &mut self.indices,
                    &self.c,
                    g.positions,
                    g.uvs,
                    g.indices,
                    [1.0; 4],
                    [0.0; 3],
                );
                shapes.push((range, g.texture));
            }
        }
        shapes
    }

    fn land(&mut self, part: u32) {
        let Some(layer) = self.puppet.layer(part as usize) else { return };
        let mut mask = MaskMode::None;
        if !layer.masks.is_empty() {
            self.mask_set(layer.masks, &[]);
            mask = if layer.inverted { MaskMode::Inverted } else { MaskMode::Normal };
        }
        let [sx, sy, ox, oy] = self.to_ndc;
        let base = self.verts.len() as u32;
        let color = [1.0, 1.0, 1.0, layer.opacity];
        let corners = [
            ([-1.0, 1.0], [0.0, 0.0]),
            ([1.0, 1.0], [1.0, 0.0]),
            ([1.0, -1.0], [1.0, 1.0]),
            ([-1.0, -1.0], [0.0, 1.0]),
        ];
        for ([nx, ny], uv) in corners {
            self.verts.push(Vertex {
                pos: [(nx - ox) / sx, (ny - oy) / sy],
                uv,
                color,
                clip: NO_CLIP,
                screen: [0.0; 4],
            });
        }
        let start = self.indices.len() as u32;
        self.indices.extend([0, 1, 2, 0, 2, 3].map(|i| base + i));
        self.cmds.push(Cmd::EndLayer {
            indices: start..self.indices.len() as u32,
            blend: blend_mode(layer.blend),
            mask,
        });
    }
}

fn build_packet(
    puppet: &Puppet,
    w: u32,
    h: u32,
    to_ndc: [f32; 4],
    keep: Option<&HashSet<usize>>,
) -> Packet {
    let mut f = FrameBuilder {
        puppet,
        c: puppet.model().canvas,
        to_ndc,
        verts: Vec::new(),
        indices: Vec::new(),
        cmds: Vec::new(),
        last_masks: None,
    };
    let mut open: Vec<u32> = Vec::new();

    for d in puppet.drawables() {
        if d.opacity <= 0.0 || d.indices.is_empty() {
            continue;
        }
        if let Some(set) = keep
            && !set.contains(&d.mesh)
        {
            continue;
        }
        let chain = puppet.layers_of(d.mesh);
        let shared = open.iter().zip(chain).take_while(|(a, b)| a == b).count();
        while open.len() > shared {
            let Some(part) = open.pop() else { break };
            f.land(part);
        }
        for &part in chain.get(shared..).unwrap_or_default() {
            f.cmds.push(Cmd::BeginLayer);
            open.push(part);
        }
        let mut mask = MaskMode::None;
        if !d.masks.is_empty() {
            f.mask_set(d.masks, d.clip_and);
            mask = if d.flags & flags::INVERTED_MASK != 0 {
                MaskMode::Inverted
            } else {
                MaskMode::Normal
            };
        }
        let [mr, mg, mb] = d.color.multiply;
        let color = [mr, mg, mb, d.opacity];
        let range = push_mesh(
            &mut f.verts,
            &mut f.indices,
            &f.c,
            d.positions,
            d.uvs,
            d.indices,
            color,
            d.color.screen,
        );
        f.cmds.push(Cmd::Draw {
            indices: range,
            texture: d.texture,
            blend: blend_mode(d.blend),
            mask,
        });
    }
    while let Some(part) = open.pop() {
        f.land(part);
    }

    Packet {
        vertices: f.verts,
        indices: f.indices,
        cmds: f.cmds,
        to_ndc,
        width: w,
        height: h,
        textures: None,
        uploaded: None,
        pages: None,
        pages_uploaded: None,
        drop_pages: None,
    }
}

// ---- Multi-threaded CPU fallback rasterizer --------------------------------

const BAND_PX: usize = 4 << 20;

fn texel(t: &TexData, x: i64, y: i64) -> [f32; 4] {
    let x = x.clamp(0, i64::from(t.width).saturating_sub(1)) as usize;
    let y = y.clamp(0, i64::from(t.height).saturating_sub(1)) as usize;
    let at = (y * (t.width as usize) + x) * 4;
    let px = t.rgba.get(at..at + 4).unwrap_or(&[0, 0, 0, 0]);
    [
        f32::from(px.first().copied().unwrap_or(0)) / 255.0,
        f32::from(px.get(1).copied().unwrap_or(0)) / 255.0,
        f32::from(px.get(2).copied().unwrap_or(0)) / 255.0,
        f32::from(px.get(3).copied().unwrap_or(0)) / 255.0,
    ]
}

fn sample(t: &TexData, u: f32, v: f32) -> [f32; 4] {
    let x = u * t.width as f32 - 0.5;
    let y = v * t.height as f32 - 0.5;
    let (x0, y0) = (x.floor(), y.floor());
    let (fx, fy) = (x - x0, y - y0);
    let (x0, y0) = (x0 as i64, y0 as i64);
    let mut out = [0.0f32; 4];
    for (dx, dy, w) in [
        (0, 0, (1.0 - fx) * (1.0 - fy)),
        (1, 0, fx * (1.0 - fy)),
        (0, 1, (1.0 - fx) * fy),
        (1, 1, fx * fy),
    ] {
        let p = texel(t, x0 + dx, y0 + dy);
        let wa = w * p[3];
        out[0] += p[0] * wa;
        out[1] += p[1] * wa;
        out[2] += p[2] * wa;
        out[3] += wa;
    }
    if out[3] > 0.0 {
        out[0] /= out[3];
        out[1] /= out[3];
        out[2] /= out[3];
    }
    out
}

struct Raster {
    w: usize,
    h: usize,
    sx: f32,
    sy_off: f32,
    origin_x: f32,
    origin_y: f32,
    ppu: f32,
}

impl Raster {
    fn screen(&self, x: f32, y: f32) -> (f32, f32) {
        (
            (self.origin_x + x * self.ppu) * self.sx,
            (self.origin_y + y * self.ppu) * self.sx + self.sy_off,
        )
    }

    fn tris<F: FnMut(usize, usize, f32, f32, f32, [&[f32; 2]; 3])>(
        &self,
        positions: &[f32],
        uvs: &[f32],
        indices: &[u16],
        mut f: F,
    ) {
        let (pos, _) = positions.as_chunks::<2>();
        let (uv, _) = uvs.as_chunks::<2>();
        let (tris, _) = indices.as_chunks::<3>();
        for &[i0, i1, i2] in tris {
            let (Some(p0), Some(p1), Some(p2)) =
                (pos.get(i0 as usize), pos.get(i1 as usize), pos.get(i2 as usize))
            else {
                continue;
            };
            let (Some(t0), Some(t1), Some(t2)) =
                (uv.get(i0 as usize), uv.get(i1 as usize), uv.get(i2 as usize))
            else {
                continue;
            };
            let (x0, y0) = self.screen(p0[0], p0[1]);
            let (x1, y1) = self.screen(p1[0], p1[1]);
            let (x2, y2) = self.screen(p2[0], p2[1]);
            let minx = x0.min(x1).min(x2).floor().max(0.0) as usize;
            let maxx = (x0.max(x1).max(x2).ceil() as usize).min(self.w.saturating_sub(1));
            let miny = y0.min(y1).min(y2).floor().max(0.0) as usize;
            let maxy = (y0.max(y1).max(y2).ceil() as usize).min(self.h.saturating_sub(1));
            let den = (y1 - y2) * (x0 - x2) + (x2 - x1) * (y0 - y2);
            if den.abs() < 1e-9 {
                continue;
            }
            for py in miny..=maxy {
                for px in minx..=maxx {
                    let (fx, fy) = (px as f32 + 0.5, py as f32 + 0.5);
                    let w0 = ((y1 - y2) * (fx - x2) + (x2 - x1) * (fy - y2)) / den;
                    let w1 = ((y2 - y0) * (fx - x2) + (x0 - x2) * (fy - y2)) / den;
                    let w2 = 1.0 - w0 - w1;
                    let neg = w0 < -0.002 || w1 < -0.002 || w2 < -0.002;
                    let pos_ = w0 > 0.002 || w1 > 0.002 || w2 > 0.002;
                    if neg && pos_ {
                        continue;
                    }
                    f(px, py, w0, w1, w2, [t0, t1, t2]);
                }
            }
        }
    }
}

fn put_pixel(dst: &mut [f32], src: [f32; 4], blend: Blend) {
    let [r, g, b, a] = src;
    let da = dst.get(3).copied().unwrap_or(0.0);
    let d = |i: usize| dst.get(i).copied().unwrap_or(0.0) * da;
    let out = ayatsuri_core::compose::over(blend, [r * a, g * a, b * a, a], [d(0), d(1), d(2), da]);
    let oa = out[3];
    for (i, v) in out.iter().enumerate() {
        if let Some(slot) = dst.get_mut(i) {
            *slot = if i == 3 {
                oa
            } else if oa > 1e-6 {
                (v / oa).clamp(0.0, 1.0)
            } else {
                0.0
            };
        }
    }
}

fn render_cpu(
    puppet: &Puppet,
    textures: &[TexData],
    width: u32,
    rect: ViewRect,
    keep: Option<&HashSet<usize>>,
    aa: usize,
) -> (u32, u32, Vec<u8>) {
    let c = puppet.model().canvas;
    let ss = aa.clamp(1, 4);
    let width = (width as usize).max(1);
    let scale = width as f32 / rect.w.max(1.0);
    let height = ((rect.h.max(1.0) * scale).round() as usize).max(1);
    let threads = std::thread::available_parallelism().map_or(4, |n| n.get()).clamp(1, 16);
    let band =
        (BAND_PX / (width * ss * ss).max(1)).min(height.div_ceil(threads * 4)).clamp(4, height);
    let mut out = vec![0u8; width * height * 4];
    std::thread::scope(|scope| {
        for (k, rows_out) in out.chunks_mut(band * width * 4).enumerate() {
            let y0 = k * band;
            scope.spawn(move || {
                let rows = rows_out.len() / (width * 4);
                let r = Raster {
                    w: width * ss,
                    h: rows * ss,
                    sx: scale * ss as f32,
                    sy_off: -((y0 * ss) as f32),
                    origin_x: c.origin_x - rect.x0,
                    origin_y: c.origin_y - rect.y0,
                    ppu: c.pixels_per_unit,
                };
                let fb = draw_cpu_band(&r, puppet, textures, keep);
                resolve_band(&fb, r.w, ss, rows_out);
            });
        }
    });
    (width as u32, height as u32, out)
}

fn draw_cpu_band(
    r: &Raster,
    puppet: &Puppet,
    textures: &[TexData],
    keep: Option<&HashSet<usize>>,
) -> Vec<f32> {
    let (width, height) = (r.w, r.h);
    let mut fb = vec![0.0f32; width * height * 4];
    let mut coverage = vec![0.0f32; width * height];
    let mut coverage_for: Vec<u32> = Vec::new();

    for d in puppet.drawables() {
        if d.opacity <= 0.0 {
            continue;
        }
        if let Some(set) = keep
            && !set.contains(&d.mesh)
        {
            continue;
        }
        let Some(tex) = textures.get(d.texture as usize) else { continue };
        let inverted = d.flags & flags::INVERTED_MASK != 0;
        let masked = !d.masks.is_empty();
        if masked && coverage_for != d.masks {
            coverage_for = d.masks.to_vec();
            coverage.iter_mut().for_each(|cv| *cv = 0.0);
            for &src in d.masks {
                let Some(g) = puppet.mesh_geometry(src as usize) else { continue };
                let Some(mt) = textures.get(g.texture as usize) else { continue };
                r.tris(g.positions, g.uvs, g.indices, |px, py, w0, w1, w2, uv| {
                    let u = uv[0][0] * w0 + uv[1][0] * w1 + uv[2][0] * w2;
                    let v = uv[0][1] * w0 + uv[1][1] * w1 + uv[2][1] * w2;
                    let a = sample(mt, u, v)[3];
                    if let Some(cv) = coverage.get_mut(py * width + px) {
                        *cv = cv.max(a);
                    }
                });
            }
        }
        let (opacity, tint) = (d.opacity, d.color);
        r.tris(d.positions, d.uvs, d.indices, |px, py, w0, w1, w2, uv| {
            let u = uv[0][0] * w0 + uv[1][0] * w1 + uv[2][0] * w2;
            let v = uv[0][1] * w0 + uv[1][1] * w1 + uv[2][1] * w2;
            let mut src = sample(tex, u, v);
            if !tint.is_neutral() {
                let [rr, gg, bb] = tint.apply([src[0], src[1], src[2]]);
                src[0] = rr;
                src[1] = gg;
                src[2] = bb;
            }
            let mut a = src[3] * opacity;
            if masked {
                let cv = coverage.get(py * width + px).copied().unwrap_or(0.0);
                a *= if inverted { 1.0 - cv } else { cv };
            }
            if a <= 0.004 {
                return;
            }
            src[3] = a;
            let at = (py * width + px) * 4;
            if let Some(dst) = fb.get_mut(at..at + 4) {
                put_pixel(dst, src, d.blend);
            }
        });
    }
    fb
}

fn resolve_band(fb: &[f32], fw: usize, ss: usize, rows_out: &mut [u8]) {
    let width = fw / ss.max(1);
    let n = (ss * ss) as f32;
    let to8 = |v: f32| (v * 255.0).clamp(0.0, 255.0) as u8;
    for (y, row) in rows_out.chunks_mut(width * 4).enumerate() {
        for (x, dst) in row.chunks_mut(4).enumerate() {
            let (mut sa, mut sr, mut sg, mut sb) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
            for j in 0..ss {
                for i in 0..ss {
                    let at = ((y * ss + j) * fw + x * ss + i) * 4;
                    if let Some(p) = fb.get(at..at + 4) {
                        let a = p.get(3).copied().unwrap_or(0.0);
                        sa += a;
                        sr += p.first().copied().unwrap_or(0.0) * a;
                        sg += p.get(1).copied().unwrap_or(0.0) * a;
                        sb += p.get(2).copied().unwrap_or(0.0) * a;
                    }
                }
            }
            let px = [
                if sa > 0.0 { to8(sr / sa) } else { 0 },
                if sa > 0.0 { to8(sg / sa) } else { 0 },
                if sa > 0.0 { to8(sb / sa) } else { 0 },
                to8(sa / n),
            ];
            dst.copy_from_slice(&px);
        }
    }
}
