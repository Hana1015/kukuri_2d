//! `kukuri` — minimal, token-efficient headless CLI for AI agents working with
//! 2D puppet models (`.aom`, `.moc3`/`.model3.json`, `.cmo3`, `.psd`/`.kra`/`.clip`).

#![forbid(unsafe_code)]

mod check;
mod doc;
mod inspect;
mod ops;
mod render;
#[cfg(test)]
mod tests;
mod video;

use std::collections::BTreeMap;
use std::io::Read;
use std::path::PathBuf;

use serde_json::json;

use crate::check::CheckOpts;
use crate::doc::Doc;
use crate::inspect::ListOpts;
use crate::ops::Op;
use crate::render::{Bg, ShotOpts};
use crate::video::{MotionSource, ScriptTimeline, VideoOpts};

const HELP_MAIN: &str = "\
kukuri — minimal headless CLI for 2D puppet models (.aom/.moc3/.cmo3/.psd)

Usage:
  kukuri info   <model> [--json]
  kukuri list   <model> <parts|meshes|deformers|params|anims|exprs> [--part ID] [--search Q] [--limit N] [--tree] [--json]
  kukuri check  <model> [--strict] [--sheet OUT.png] [-w PX] [--cpu] [--json]
  kukuri shot   <model> [-o OUT.png] [-w PX] [--param ID=VAL]... [--expr NAME] [--part ID] [--mesh ID] [--crop] [--bg COLOR] [--poses SPEC --grid N] [--cpu]
  kukuri video  <model> [-o OUT.mp4|gif|webm|mov] [-w PX] [--fps N] [--duration SEC] [--anim NAME|--motion FILE|--script JSON|--poses SPEC] [--bg COLOR] [--audio FILE] [--cpu]
  kukuri part   <model> <create|delete|delete-mesh|move|rename|show|hide|opacity|order|spread-orders|mask|color|offscreen> ... [-o OUT.aom]
  kukuri rig    <model> <add-param|del-param|add-deformer|del-deformer|parent|add-keys|del-key|translate|rotate|scale> ... [-o OUT.aom]
  kukuri patch  <model> <ops.json|-> [-o OUT.aom] [--json]
  kukuri export <model> <out> [--format aom|moc3|cmo3] [--version 5.0] [--name STEM]

Run `kukuri <cmd> --help` for concise options.";

const HELP_VIDEO: &str = "\
Usage: kukuri video <model> [options]
  -o, --out PATH        Output file (.mp4, .webm, .mov, .gif) or dir for PNG frames (default: video.mp4)
  --frames              Write numbered PNG frames into -o directory (no ffmpeg needed)
  -w, --width PX        Output width in pixels (default: 512)
  --fps N               Frames per second (default: animation fps or 30)
  --duration SEC        Duration in seconds (default: animation/script duration or 3.0)
  --anim NAME           Play an embedded animation scene
  --motion FILE         Play an external .motion3.json file
  --script FILE|-       Play a JSON keyframe timeline (file or stdin '-')
  --poses SPEC          Smoothly transition semicolon-separated poses across --duration
  --param ID=VAL        Base parameter override (repeatable)
  --expr NAME           Base expression override
  --part ID | --mesh ID Isolate a part or mesh (combine with --crop)
  --crop                Crop tightly to visible/filtered bounds
  --bg COLOR            Background (default: white for .mp4, transparent otherwise)
  --bg-image PATH       Composite over a background PNG/JPEG image (cover-fitted)
  --audio FILE          Mux audio track into .mp4/.webm/.mov
  --ffmpeg PATH         Path to ffmpeg binary (default: ffmpeg on PATH)
  --aa 1..4 | --cpu     CPU supersampling factor / force CPU rasterizer
  --json                Emit compact JSON metadata";

const HELP_SHOT: &str = "\
Usage: kukuri shot <model> [options]
  -o, --out PATH        Output PNG path (default: shot.png)
  -w, --width PX        Output width in pixels (default: 512)
  --param ID=VAL        Set parameter value (repeatable)
  --expr NAME           Apply expression before rendering
  --part ID             Isolate meshes inside part (includes sub-parts)
  --mesh ID             Isolate a single mesh
  --crop                Crop tightly to visible/filtered bounds
  --bg COLOR            Background: transparent (default), white, black, #RRGGBB
  --bg-image PATH       Composite over a background PNG/JPEG image (cover-fitted)
  --poses SPEC          Semicolon-separated poses for contact sheet (e.g. 'default;ParamAngleX=-30;ParamAngleX=30')
  --grid COLS           Columns for --poses contact sheet
  --aa 1..4             CPU supersampling factor (default: 2)
  --cpu                 Force CPU rasterizer instead of GPU
  --json                Emit compact JSON metadata";

const HELP_PART: &str = "\
Usage: kukuri part <model> <action> ... [-o OUT.aom] [--json]
  create <id> [--name N] [--parent P] [--children A,B] [--order N]
  delete <part> [--with-meshes]
  delete-mesh <mesh...>
  move <part|mesh|def> --to <part|root>
  rename <target> [--id NEW_ID] [--name NEW_NAME]
  show <target>  |  hide <target>
  opacity <target> <0..1> [--param ID=VAL]...
  order <target> <0..1000|+D|-D> [--param ID=VAL]...
  spread-orders [--interval N]
  mask <mesh> [--set M1,M2 | --clear] [--invert on|off]
  color <target> [--multiply #RRGGBB] [--screen #RRGGBB] [--param ID=VAL]...
  offscreen <part> <on|off>";

const HELP_RIG: &str = "\
Usage: kukuri rig <model> <action> ... [-o OUT.aom] [--json]
  add-param <id> --min N --default N --max N [--name N]
  del-param <param>
  add-deformer <warp|rotation> <id> --objects A,B [--rows 5] [--cols 5] [--name N]
  del-deformer <deformer>
  parent <obj> <deformer|root>
  add-keys <obj> <param> [--keys V1,V2,...]
  del-key <obj> <param> <value>
  subdivide <mesh> [--times 2]
  skin <mesh> --path x0,y0;x1,y1;... [--range 35] [--prefix P] [--parent DEF]
  translate <obj> --dx X --dy Y [--param ID=VAL]...
  rotate <deformer> --deg DEG [--param ID=VAL]...
  scale <deformer> --factor S [--param ID=VAL]...
  deform-warp <warp> [--sx N] [--sy N] [--px 0..1] [--py 0..1] [--bend-y N] [--skew-x N] [--dx N] [--dy N] [--param ID=VAL]...";

const HELP_PATCH: &str = "\
Usage: kukuri patch <model> <ops.json|-> [-o OUT.aom] [--json]
  Applies a JSON array of ops (or {\"ops\": [...]}) in one load/save pass.
  Supported ops: create-part, delete-part, delete-mesh, move-part, rename,
  show, hide, set-opacity, set-order, spread-orders, set-masks, set-color,
  set-offscreen, create-param, delete-param, create-deformer, delete-deformer,
  set-parent, add-keys, del-key, subdivide, skin, translate, rotate, scale, deform-warp, set-physics.";

const HELP_EXPORT: &str = "\
Usage: kukuri export <model> <out> [options]
  --format aom|moc3|cmo3   Output format (inferred from extension; dir -> moc3)
  --version 3.0..5.3       moc3 version (default: 5.0)
  --name STEM              Output file stem (default: model name)
  --json                   Emit compact JSON metadata";

const HELP_CHECK: &str = "\
Usage: kukuri check <model> [options]
  Automated rig & contour quality gate (eye/mouth alignment, closed leaks,
  closed double-line / lower-lash drift, joint detachment, mesh subdivision,
  clipping masks, deformer health, hair physics).
  --strict              Fail (exit 1) on warnings as well as errors
  --sheet PATH          Save 1-shot auto-cropped face alignment PNG sheet
  -w, --width PX        Sheet width in pixels (default: 960)
  --cpu                 Force CPU rasterizer instead of GPU
  --json                Emit compact JSON report";

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    match run(&args) {
        Ok(out) => {
            if !out.is_empty() {
                println!("{out}");
            }
        }
        Err(e) => {
            eprintln!("kukuri: {e}");
            std::process::exit(1);
        }
    }
}

pub(crate) fn run(args: &[String]) -> Result<String, String> {
    let Some(cmd) = args.first().map(String::as_str) else {
        return Ok(HELP_MAIN.into());
    };
    if matches!(cmd, "-h" | "--help" | "help") {
        return Ok(HELP_MAIN.into());
    }
    if matches!(cmd, "-V" | "--version") {
        return Ok(format!("kukuri {}", env!("CARGO_PKG_VERSION")));
    }
    let rest = args.get(1..).unwrap_or_default();
    match cmd {
        "info" => cmd_info(rest),
        "list" | "ls" => cmd_list(rest),
        "check" | "lint" => cmd_check(rest),
        "shot" | "render" => cmd_shot(rest),
        "video" | "vid" => cmd_video(rest),
        "part" => cmd_part(rest),
        "rig" => cmd_rig(rest),
        "patch" => cmd_patch(rest),
        "export" => cmd_export(rest),
        other => Err(format!("unknown command '{other}' (run `kukuri --help`)")),
    }
}

fn has_help(args: &[String]) -> bool {
    args.iter().any(|a| a == "-h" || a == "--help")
}

fn next_val<'a>(args: &'a [String], i: &mut usize, flag: &str) -> Result<&'a str, String> {
    *i += 1;
    args.get(*i).map(String::as_str).ok_or_else(|| format!("{flag} requires a value"))
}

fn parse_f32(raw: &str, name: &str) -> Result<f32, String> {
    let v: f32 = raw.parse().map_err(|_| format!("invalid {name} '{raw}'"))?;
    if !v.is_finite() {
        return Err(format!("{name} must be finite"));
    }
    Ok(v)
}

fn parse_bool_flag(raw: &str, name: &str) -> Result<bool, String> {
    match raw.to_ascii_lowercase().as_str() {
        "1" | "true" | "on" | "yes" => Ok(true),
        "0" | "false" | "off" | "no" => Ok(false),
        _ => Err(format!("invalid {name} '{raw}' (use on|off)")),
    }
}

fn cmd_info(args: &[String]) -> Result<String, String> {
    if args.is_empty() || has_help(args) {
        return Ok("Usage: kukuri info <model> [--json]".into());
    }
    let mut path: Option<PathBuf> = None;
    let mut json_out = false;
    for a in args {
        match a.as_str() {
            "--json" => json_out = true,
            s if s.starts_with('-') => return Err(format!("unknown flag '{s}'")),
            s => {
                if path.is_none() {
                    path = Some(PathBuf::from(s));
                } else {
                    return Err(format!("unexpected argument '{s}'"));
                }
            }
        }
    }
    let path = path.ok_or("model path is required")?;
    let doc = Doc::load(&path)?;
    inspect::run_info(&doc, json_out)
}

fn cmd_list(args: &[String]) -> Result<String, String> {
    if args.is_empty() || has_help(args) {
        return Ok(
            "Usage: kukuri list <model> <parts|meshes|deformers|params|anims|exprs> [--part ID] [--search Q] [--limit N] [--tree] [--json]"
                .into(),
        );
    }
    let mut pos: Vec<&str> = Vec::new();
    let mut opt = ListOpts::default();
    let mut i = 0;
    while i < args.len() {
        let Some(a) = args.get(i).map(String::as_str) else { break };
        match a {
            "--part" => opt.part = Some(next_val(args, &mut i, "--part")?.to_string()),
            "--search" | "-q" => opt.search = Some(next_val(args, &mut i, "--search")?.to_string()),
            "--limit" | "-n" => {
                let v = next_val(args, &mut i, "--limit")?;
                opt.limit = v.parse().map_err(|_| format!("invalid --limit '{v}'"))?;
            }
            "--tree" => opt.tree = true,
            "--json" => opt.json = true,
            s if s.starts_with('-') => return Err(format!("unknown flag '{s}'")),
            s => pos.push(s),
        }
        i += 1;
    }
    let path = pos.first().ok_or("model path is required")?;
    let kind = pos.get(1).copied().unwrap_or("parts");
    let doc = Doc::load(&PathBuf::from(path))?;
    inspect::run_list(&doc, kind, &opt)
}

fn cmd_shot(args: &[String]) -> Result<String, String> {
    if args.is_empty() || has_help(args) {
        return Ok(HELP_SHOT.into());
    }
    let mut model_path: Option<PathBuf> = None;
    let mut out_path = PathBuf::from("shot.png");
    let mut json_out = false;
    let mut opts = ShotOpts::default();
    let mut i = 0;
    while i < args.len() {
        let Some(a) = args.get(i).map(String::as_str) else { break };
        match a {
            "-o" | "--out" => out_path = PathBuf::from(next_val(args, &mut i, "-o")?),
            "-w" | "--width" => {
                let v = next_val(args, &mut i, "-w")?;
                opts.width = v.parse().map_err(|_| format!("invalid --width '{v}'"))?;
            }
            "--param" | "-p" => {
                let v = next_val(args, &mut i, "--param")?;
                opts.params.push(render::parse_param_pair(v)?);
            }
            "--expr" => opts.expr = Some(next_val(args, &mut i, "--expr")?.to_string()),
            "--part" => opts.part = Some(next_val(args, &mut i, "--part")?.to_string()),
            "--mesh" => opts.mesh = Some(next_val(args, &mut i, "--mesh")?.to_string()),
            "--crop" => opts.crop = true,
            "--bg" => opts.bg = Bg::parse(next_val(args, &mut i, "--bg")?)?,
            "--bg-image" => {
                opts.bg_image = Some(PathBuf::from(next_val(args, &mut i, "--bg-image")?));
            }
            "--aa" => {
                let v = next_val(args, &mut i, "--aa")?;
                opts.aa = v.parse().map_err(|_| format!("invalid --aa '{v}'"))?;
            }
            "--cpu" => opts.cpu = true,
            "--poses" => {
                let v = next_val(args, &mut i, "--poses")?;
                for p in v.split(';') {
                    let t = p.trim();
                    if !t.is_empty() {
                        opts.poses.push(t.to_string());
                    }
                }
            }
            "--pose" => {
                opts.poses.push(next_val(args, &mut i, "--pose")?.to_string());
            }
            "--grid" => {
                let v = next_val(args, &mut i, "--grid")?;
                opts.grid = Some(v.parse().map_err(|_| format!("invalid --grid '{v}'"))?);
            }
            "--json" => json_out = true,
            s if s.starts_with('-') => return Err(format!("unknown flag '{s}'")),
            s => {
                if model_path.is_none() {
                    model_path = Some(PathBuf::from(s));
                } else {
                    return Err(format!("unexpected argument '{s}'"));
                }
            }
        }
        i += 1;
    }

    let model_path = model_path.ok_or("model path is required")?;
    let doc = Doc::load(&model_path)?;
    let img = render::render_shot(&doc, &opts)?;

    if let Some(parent) = out_path.parent()
        && !parent.as_os_str().is_empty()
    {
        std::fs::create_dir_all(parent).map_err(|e| format!("{}: {e}", parent.display()))?;
    }
    image::RgbaImage::from_raw(img.width, img.height, img.rgba)
        .ok_or("render buffer size mismatch")?
        .save(&out_path)
        .map_err(|e| format!("{}: {e}", out_path.display()))?;

    if json_out {
        return serde_json::to_string(&json!({
            "out": out_path.display().to_string(),
            "width": img.width,
            "height": img.height,
            "backend": img.backend,
            "tiles": img.tiles,
        }))
        .map_err(|e| e.to_string());
    }
    if img.tiles > 1 {
        Ok(format!(
            "wrote {} ({}x{}, {}, {} poses)",
            out_path.display(),
            img.width,
            img.height,
            img.backend,
            img.tiles
        ))
    } else {
        Ok(format!("wrote {} ({}x{}, {})", out_path.display(), img.width, img.height, img.backend))
    }
}

fn cmd_video(args: &[String]) -> Result<String, String> {
    if args.is_empty() || has_help(args) {
        return Ok(HELP_VIDEO.into());
    }
    let mut model_path: Option<PathBuf> = None;
    let mut json_out = false;
    let mut opts = VideoOpts::default();
    let mut poses: Vec<String> = Vec::new();
    let mut i = 0;
    while i < args.len() {
        let Some(a) = args.get(i).map(String::as_str) else { break };
        match a {
            "-o" | "--out" => opts.out = PathBuf::from(next_val(args, &mut i, "-o")?),
            "--frames" => opts.frames_dir = true,
            "-w" | "--width" => {
                let v = next_val(args, &mut i, "-w")?;
                opts.width = v.parse().map_err(|_| format!("invalid --width '{v}'"))?;
            }
            "--fps" => {
                let v = next_val(args, &mut i, "--fps")?;
                opts.fps = Some(v.parse().map_err(|_| format!("invalid --fps '{v}'"))?);
            }
            "--duration" | "-d" => {
                opts.duration = Some(parse_f32(next_val(args, &mut i, "--duration")?, "duration")?);
            }
            "--anim" => {
                opts.source = MotionSource::Anim(next_val(args, &mut i, "--anim")?.to_string());
            }
            "--motion" => {
                opts.source =
                    MotionSource::MotionFile(PathBuf::from(next_val(args, &mut i, "--motion")?));
            }
            "--script" => {
                let src = next_val(args, &mut i, "--script")?;
                let text = if src == "-" {
                    let mut buf = String::new();
                    std::io::stdin().read_to_string(&mut buf).map_err(|e| format!("stdin: {e}"))?;
                    buf
                } else {
                    std::fs::read_to_string(src).map_err(|e| format!("{src}: {e}"))?
                };
                let parsed: ScriptTimeline =
                    serde_json::from_str(&text).map_err(|e| format!("invalid script JSON: {e}"))?;
                opts.source = MotionSource::Script(parsed);
            }
            "--poses" => {
                let v = next_val(args, &mut i, "--poses")?;
                for p in v.split(';') {
                    let t = p.trim();
                    if !t.is_empty() {
                        poses.push(t.to_string());
                    }
                }
            }
            "--pose" => {
                poses.push(next_val(args, &mut i, "--pose")?.to_string());
            }
            "--param" | "-p" => {
                let v = next_val(args, &mut i, "--param")?;
                opts.params.push(render::parse_param_pair(v)?);
            }
            "--expr" => opts.expr = Some(next_val(args, &mut i, "--expr")?.to_string()),
            "--part" => opts.part = Some(next_val(args, &mut i, "--part")?.to_string()),
            "--mesh" => opts.mesh = Some(next_val(args, &mut i, "--mesh")?.to_string()),
            "--crop" => opts.crop = true,
            "--bg" => opts.bg = Some(Bg::parse(next_val(args, &mut i, "--bg")?)?),
            "--bg-image" => {
                opts.bg_image = Some(PathBuf::from(next_val(args, &mut i, "--bg-image")?));
            }
            "--audio" => opts.audio = Some(PathBuf::from(next_val(args, &mut i, "--audio")?)),
            "--ffmpeg" => opts.ffmpeg = Some(PathBuf::from(next_val(args, &mut i, "--ffmpeg")?)),
            "--aa" => {
                let v = next_val(args, &mut i, "--aa")?;
                opts.aa = v.parse().map_err(|_| format!("invalid --aa '{v}'"))?;
            }
            "--cpu" => opts.cpu = true,
            "--json" => json_out = true,
            s if s.starts_with('-') => return Err(format!("unknown flag '{s}'")),
            s => {
                if model_path.is_none() {
                    model_path = Some(PathBuf::from(s));
                } else {
                    return Err(format!("unexpected argument '{s}'"));
                }
            }
        }
        i += 1;
    }

    if !poses.is_empty() {
        opts.source = MotionSource::Poses(poses);
    }

    let model_path = model_path.ok_or("model path is required")?;
    let doc = Doc::load(&model_path)?;
    let res = video::render_video(&doc, &opts)?;

    if json_out {
        return serde_json::to_string(&json!({
            "out": res.out.display().to_string(),
            "width": res.width,
            "height": res.height,
            "fps": res.fps,
            "frames": res.frames,
            "duration": res.duration,
            "backend": res.backend,
        }))
        .map_err(|e| e.to_string());
    }
    Ok(format!(
        "wrote {} ({}x{}, {} fps, {} frames, {:.2}s, {})",
        res.out.display(),
        res.width,
        res.height,
        res.fps,
        res.frames,
        res.duration,
        res.backend
    ))
}

fn cmd_part(args: &[String]) -> Result<String, String> {
    if args.is_empty() || has_help(args) {
        return Ok(HELP_PART.into());
    }
    let model_path = PathBuf::from(args.first().ok_or("model path is required")?);
    let action = args.get(1).map(String::as_str).ok_or("part action is required")?;
    let rest = args.get(2..).unwrap_or_default();

    let (op, out_path, json_out) = parse_part_op(action, rest)?;
    let mut doc = Doc::load(&model_path)?;
    let summary = ops::apply_op(&mut doc, &op)?;
    let save_to = doc.resolve_save_path(out_path.as_deref())?;
    doc.save_aom(&save_to)?;

    if json_out {
        return serde_json::to_string(&json!({
            "ok": true,
            "summary": summary,
            "saved": save_to.display().to_string(),
        }))
        .map_err(|e| e.to_string());
    }
    Ok(format!("ok: {summary} -> saved {}", save_to.display()))
}

fn parse_part_op(action: &str, args: &[String]) -> Result<(Op, Option<PathBuf>, bool), String> {
    let mut out: Option<PathBuf> = None;
    let mut json_out = false;
    let mut pos: Vec<String> = Vec::new();
    let mut params: BTreeMap<String, f32> = BTreeMap::new();

    let mut name: Option<String> = None;
    let mut new_id: Option<String> = None;
    let mut parent: Option<String> = None;
    let mut to: Option<String> = None;
    let mut children: Vec<String> = Vec::new();
    let mut order: Option<f32> = None;
    let mut interval: Option<f32> = None;
    let mut with_meshes = false;
    let mut masks: Vec<String> = Vec::new();
    let mut masks_clear = false;
    let mut invert: Option<bool> = None;
    let mut multiply: Option<String> = None;
    let mut screen: Option<String> = None;

    let mut i = 0;
    while i < args.len() {
        let Some(a) = args.get(i).map(String::as_str) else { break };
        match a {
            "-o" | "--out" => out = Some(PathBuf::from(next_val(args, &mut i, "-o")?)),
            "--json" => json_out = true,
            "--name" => name = Some(next_val(args, &mut i, "--name")?.to_string()),
            "--id" => new_id = Some(next_val(args, &mut i, "--id")?.to_string()),
            "--parent" => parent = Some(next_val(args, &mut i, "--parent")?.to_string()),
            "--to" => to = Some(next_val(args, &mut i, "--to")?.to_string()),
            "--children" => {
                for item in next_val(args, &mut i, "--children")?.split(',') {
                    let t = item.trim();
                    if !t.is_empty() {
                        children.push(t.to_string());
                    }
                }
            }
            "--order" => order = Some(parse_f32(next_val(args, &mut i, "--order")?, "order")?),
            "--interval" => {
                interval = Some(parse_f32(next_val(args, &mut i, "--interval")?, "interval")?)
            }
            "--with-meshes" => with_meshes = true,
            "--set" => {
                for item in next_val(args, &mut i, "--set")?.split(',') {
                    let t = item.trim();
                    if !t.is_empty() {
                        masks.push(t.to_string());
                    }
                }
            }
            "--clear" => masks_clear = true,
            "--invert" => {
                invert = Some(parse_bool_flag(next_val(args, &mut i, "--invert")?, "--invert")?)
            }
            "--multiply" => multiply = Some(next_val(args, &mut i, "--multiply")?.to_string()),
            "--screen" => screen = Some(next_val(args, &mut i, "--screen")?.to_string()),
            "--param" | "-p" => {
                let (k, v) = render::parse_param_pair(next_val(args, &mut i, "--param")?)?;
                params.insert(k, v);
            }
            s if s.starts_with('-')
                && s.len() > 1
                && !s.chars().nth(1).is_some_and(|c| c.is_ascii_digit()) =>
            {
                return Err(format!("unknown flag '{s}'"));
            }
            s => pos.push(s.to_string()),
        }
        i += 1;
    }

    let params_opt = (!params.is_empty()).then_some(params);
    let op = match action {
        "create" => Op::CreatePart {
            id: pos.first().cloned().ok_or("create requires <id>")?,
            name,
            parent,
            children,
            order,
        },
        "delete" => Op::DeletePart {
            target: pos.first().cloned().ok_or("delete requires <part>")?,
            with_meshes,
        },
        "delete-mesh" => Op::DeleteMesh { targets: pos },
        "move" => Op::MovePart {
            target: pos.first().cloned().ok_or("move requires <target>")?,
            to: to.or_else(|| pos.get(1).cloned()),
        },
        "rename" => Op::Rename {
            target: pos.first().cloned().ok_or("rename requires <target>")?,
            id: new_id.or_else(|| pos.get(1).cloned()),
            name,
        },
        "show" => Op::Show { target: pos.first().cloned().ok_or("show requires <target>")? },
        "hide" => Op::Hide { target: pos.first().cloned().ok_or("hide requires <target>")? },
        "opacity" => Op::SetOpacity {
            target: pos.first().cloned().ok_or("opacity requires <target> <0..1>")?,
            opacity: parse_f32(
                pos.get(1).map(String::as_str).ok_or("opacity value required")?,
                "opacity",
            )?,
            params: params_opt,
        },
        "order" => {
            let target = pos.first().cloned().ok_or("order requires <target> <val|+d|-d>")?;
            let raw = pos.get(1).map(String::as_str).ok_or("order value required")?;
            let (ord, delta) = if raw.starts_with('+') || raw.starts_with('-') {
                (None, Some(parse_f32(raw, "delta")?))
            } else {
                (Some(parse_f32(raw, "order")?), None)
            };
            Op::SetOrder { target, order: ord, delta, params: params_opt }
        }
        "spread-orders" => Op::SpreadOrders { interval },
        "mask" => {
            let mesh = pos.first().cloned().ok_or("mask requires <mesh>")?;
            if masks_clear {
                masks.clear();
            }
            Op::SetMasks { mesh, masks, invert }
        }
        "color" => Op::SetColor {
            target: pos.first().cloned().ok_or("color requires <target>")?,
            multiply,
            screen,
            params: params_opt,
        },
        "offscreen" => {
            let part = pos.first().cloned().ok_or("offscreen requires <part> <on|off>")?;
            let enabled = parse_bool_flag(
                pos.get(1).map(String::as_str).ok_or("offscreen requires on|off")?,
                "offscreen",
            )?;
            Op::SetOffscreen { part, enabled }
        }
        other => return Err(format!("unknown part action '{other}' (run `kukuri part --help`)")),
    };

    Ok((op, out, json_out))
}

fn cmd_rig(args: &[String]) -> Result<String, String> {
    if args.is_empty() || has_help(args) {
        return Ok(HELP_RIG.into());
    }
    let model_path = PathBuf::from(args.first().ok_or("model path is required")?);
    let action = args.get(1).map(String::as_str).ok_or("rig action is required")?;
    let rest = args.get(2..).unwrap_or_default();

    let (op, out_path, json_out) = parse_rig_op(action, rest)?;
    let mut doc = Doc::load(&model_path)?;
    let summary = ops::apply_op(&mut doc, &op)?;
    let save_to = doc.resolve_save_path(out_path.as_deref())?;
    doc.save_aom(&save_to)?;

    if json_out {
        return serde_json::to_string(&json!({
            "ok": true,
            "summary": summary,
            "saved": save_to.display().to_string(),
        }))
        .map_err(|e| e.to_string());
    }
    Ok(format!("ok: {summary} -> saved {}", save_to.display()))
}

fn parse_rig_op(action: &str, args: &[String]) -> Result<(Op, Option<PathBuf>, bool), String> {
    let mut out: Option<PathBuf> = None;
    let mut json_out = false;
    let mut pos: Vec<String> = Vec::new();
    let mut params: BTreeMap<String, f32> = BTreeMap::new();

    let mut name: Option<String> = None;
    let mut min: Option<f32> = None;
    let mut default: Option<f32> = None;
    let mut max: Option<f32> = None;
    let mut objects: Vec<String> = Vec::new();
    let mut rows: Option<u32> = None;
    let mut cols: Option<u32> = None;
    let mut keys: Option<Vec<f32>> = None;
    let mut dx: Option<f32> = None;
    let mut dy: Option<f32> = None;
    let mut deg: Option<f32> = None;
    let mut factor: Option<f32> = None;
    let mut times: Option<u32> = None;
    let mut sx: Option<f32> = None;
    let mut sy: Option<f32> = None;
    let mut px: Option<f32> = None;
    let mut py: Option<f32> = None;
    let mut bend_y: Option<f32> = None;
    let mut skew_x: Option<f32> = None;
    let mut skin_path: Vec<[f32; 2]> = Vec::new();
    let mut skin_range: Option<f32> = None;
    let mut skin_prefix: Option<String> = None;
    let mut skin_parent: Option<String> = None;

    let mut i = 0;
    while i < args.len() {
        let Some(a) = args.get(i).map(String::as_str) else { break };
        match a {
            "-o" | "--out" => out = Some(PathBuf::from(next_val(args, &mut i, "-o")?)),
            "--json" => json_out = true,
            "--name" => name = Some(next_val(args, &mut i, "--name")?.to_string()),
            "--min" => min = Some(parse_f32(next_val(args, &mut i, "--min")?, "min")?),
            "--default" => {
                default = Some(parse_f32(next_val(args, &mut i, "--default")?, "default")?)
            }
            "--max" => max = Some(parse_f32(next_val(args, &mut i, "--max")?, "max")?),
            "--objects" => {
                for item in next_val(args, &mut i, "--objects")?.split(',') {
                    let t = item.trim();
                    if !t.is_empty() {
                        objects.push(t.to_string());
                    }
                }
            }
            "--rows" => {
                let v = next_val(args, &mut i, "--rows")?;
                rows = Some(v.parse().map_err(|_| format!("invalid --rows '{v}'"))?);
            }
            "--cols" => {
                let v = next_val(args, &mut i, "--cols")?;
                cols = Some(v.parse().map_err(|_| format!("invalid --cols '{v}'"))?);
            }
            "--keys" => {
                let mut ks = Vec::new();
                for item in next_val(args, &mut i, "--keys")?.split(',') {
                    let t = item.trim();
                    if !t.is_empty() {
                        ks.push(parse_f32(t, "key")?);
                    }
                }
                keys = Some(ks);
            }
            "--dx" => dx = Some(parse_f32(next_val(args, &mut i, "--dx")?, "dx")?),
            "--dy" => dy = Some(parse_f32(next_val(args, &mut i, "--dy")?, "dy")?),
            "--deg" => deg = Some(parse_f32(next_val(args, &mut i, "--deg")?, "deg")?),
            "--factor" => factor = Some(parse_f32(next_val(args, &mut i, "--factor")?, "factor")?),
            "--times" => {
                let v = next_val(args, &mut i, "--times")?;
                times = Some(v.parse().map_err(|_| format!("invalid --times '{v}'"))?);
            }
            "--sx" => sx = Some(parse_f32(next_val(args, &mut i, "--sx")?, "sx")?),
            "--sy" => sy = Some(parse_f32(next_val(args, &mut i, "--sy")?, "sy")?),
            "--px" => px = Some(parse_f32(next_val(args, &mut i, "--px")?, "px")?),
            "--py" => py = Some(parse_f32(next_val(args, &mut i, "--py")?, "py")?),
            "--bend-y" => bend_y = Some(parse_f32(next_val(args, &mut i, "--bend-y")?, "bend-y")?),
            "--skew-x" => skew_x = Some(parse_f32(next_val(args, &mut i, "--skew-x")?, "skew-x")?),
            "--path" => {
                for item in next_val(args, &mut i, "--path")?.split(';') {
                    let t = item.trim();
                    if t.is_empty() {
                        continue;
                    }
                    let (xs, ys) = t
                        .split_once(',')
                        .ok_or_else(|| format!("expected x,y in --path, got '{t}'"))?;
                    skin_path.push([parse_f32(xs.trim(), "x")?, parse_f32(ys.trim(), "y")?]);
                }
            }
            "--range" => skin_range = Some(parse_f32(next_val(args, &mut i, "--range")?, "range")?),
            "--prefix" => skin_prefix = Some(next_val(args, &mut i, "--prefix")?.to_string()),
            "--parent" => skin_parent = Some(next_val(args, &mut i, "--parent")?.to_string()),
            "--param" | "-p" => {
                let (k, v) = render::parse_param_pair(next_val(args, &mut i, "--param")?)?;
                params.insert(k, v);
            }
            s if s.starts_with('-')
                && s.len() > 1
                && !s.chars().nth(1).is_some_and(|c| c.is_ascii_digit()) =>
            {
                return Err(format!("unknown flag '{s}'"));
            }
            s => pos.push(s.to_string()),
        }
        i += 1;
    }

    let params_opt = (!params.is_empty()).then_some(params);
    let op = match action {
        "add-param" => Op::CreateParam {
            id: pos.first().cloned().ok_or("add-param requires <id>")?,
            min: min.ok_or("--min is required")?,
            default: default.ok_or("--default is required")?,
            max: max.ok_or("--max is required")?,
            name,
        },
        "del-param" => {
            Op::DeleteParam { target: pos.first().cloned().ok_or("del-param requires <param>")? }
        }
        "add-deformer" => Op::CreateDeformer {
            kind: pos.first().cloned().ok_or("add-deformer requires <warp|rotation> <id>")?,
            id: pos.get(1).cloned().ok_or("add-deformer requires <id>")?,
            objects,
            rows,
            cols,
            pivot: None,
            bounds: None,
            name,
        },
        "del-deformer" => Op::DeleteDeformer {
            target: pos.first().cloned().ok_or("del-deformer requires <deformer>")?,
        },
        "parent" => Op::SetParent {
            target: pos.first().cloned().ok_or("parent requires <obj> <deformer|root>")?,
            parent: pos.get(1).cloned(),
        },
        "add-keys" => Op::AddKeys {
            target: pos.first().cloned().ok_or("add-keys requires <obj> <param>")?,
            param: pos.get(1).cloned().ok_or("add-keys requires <param>")?,
            keys,
        },
        "del-key" => Op::DeleteKey {
            target: pos.first().cloned().ok_or("del-key requires <obj> <param> <value>")?,
            param: pos.get(1).cloned().ok_or("del-key requires <param>")?,
            value: parse_f32(
                pos.get(2).map(String::as_str).ok_or("del-key requires <value>")?,
                "value",
            )?,
        },
        "translate" => Op::Translate {
            target: pos.first().cloned().ok_or("translate requires <obj>")?,
            dx: dx.unwrap_or(0.0),
            dy: dy.unwrap_or(0.0),
            params: params_opt,
        },
        "rotate" => Op::Rotate {
            target: pos.first().cloned().ok_or("rotate requires <deformer>")?,
            deg: deg.ok_or("--deg is required")?,
            params: params_opt,
        },
        "scale" => Op::Scale {
            target: pos.first().cloned().ok_or("scale requires <deformer>")?,
            factor: factor.ok_or("--factor is required")?,
            params: params_opt,
        },
        "subdivide" => Op::Subdivide {
            target: pos.first().cloned().ok_or("subdivide requires <mesh>")?,
            times: times.unwrap_or(2),
        },
        "skin" => Op::Skin {
            target: pos.first().cloned().ok_or("skin requires <mesh>")?,
            path: skin_path,
            range: skin_range.unwrap_or(35.0),
            param_prefix: skin_prefix,
            parent: skin_parent,
        },
        "deform-warp" => Op::DeformWarp {
            target: pos.first().cloned().ok_or("deform-warp requires <warp>")?,
            scale_x: sx,
            scale_y: sy,
            pivot_x: px,
            pivot_y: py,
            bend_y,
            skew_x,
            dx,
            dy,
            points: Vec::new(),
            params: params_opt,
        },
        other => return Err(format!("unknown rig action '{other}' (run `kukuri rig --help`)")),
    };

    Ok((op, out, json_out))
}

fn cmd_patch(args: &[String]) -> Result<String, String> {
    if args.is_empty() || has_help(args) {
        return Ok(HELP_PATCH.into());
    }
    let mut pos: Vec<&str> = Vec::new();
    let mut out_path: Option<PathBuf> = None;
    let mut json_out = false;
    let mut i = 0;
    while i < args.len() {
        let Some(a) = args.get(i).map(String::as_str) else { break };
        match a {
            "-o" | "--out" => out_path = Some(PathBuf::from(next_val(args, &mut i, "-o")?)),
            "--json" => json_out = true,
            s if s.starts_with('-') && s != "-" => return Err(format!("unknown flag '{s}'")),
            s => pos.push(s),
        }
        i += 1;
    }
    let model_path = PathBuf::from(pos.first().ok_or("model path is required")?);
    let patch_src = pos.get(1).copied().ok_or("patch JSON path (or '-') is required")?;
    let text = if patch_src == "-" {
        let mut buf = String::new();
        std::io::stdin().read_to_string(&mut buf).map_err(|e| format!("stdin: {e}"))?;
        buf
    } else {
        std::fs::read_to_string(patch_src).map_err(|e| format!("{patch_src}: {e}"))?
    };

    let op_list = ops::parse_ops(&text)?;
    let mut doc = Doc::load(&model_path)?;
    let mut summaries = Vec::with_capacity(op_list.len());
    for (idx, op) in op_list.iter().enumerate() {
        let s = ops::apply_op(&mut doc, op).map_err(|e| format!("op[{idx}]: {e}"))?;
        summaries.push(s);
    }
    let save_to = doc.resolve_save_path(out_path.as_deref())?;
    doc.save_aom(&save_to)?;

    if json_out {
        return serde_json::to_string(&json!({
            "ok": true,
            "applied": summaries.len(),
            "ops": summaries,
            "saved": save_to.display().to_string(),
        }))
        .map_err(|e| e.to_string());
    }
    Ok(format!("ok: {} op(s) applied -> saved {}", summaries.len(), save_to.display()))
}

fn cmd_export(args: &[String]) -> Result<String, String> {
    if args.is_empty() || has_help(args) {
        return Ok(HELP_EXPORT.into());
    }
    let mut pos: Vec<&str> = Vec::new();
    let mut format: Option<String> = None;
    let mut version = String::from("5.0");
    let mut stem: Option<String> = None;
    let mut json_out = false;
    let mut i = 0;
    while i < args.len() {
        let Some(a) = args.get(i).map(String::as_str) else { break };
        match a {
            "--format" | "-f" => format = Some(next_val(args, &mut i, "--format")?.to_string()),
            "--version" => version = next_val(args, &mut i, "--version")?.to_string(),
            "--name" => stem = Some(next_val(args, &mut i, "--name")?.to_string()),
            "--json" => json_out = true,
            s if s.starts_with('-') => return Err(format!("unknown flag '{s}'")),
            s => pos.push(s),
        }
        i += 1;
    }
    let model_path = PathBuf::from(pos.first().ok_or("model path is required")?);
    let out_path = PathBuf::from(pos.get(1).ok_or("output path is required")?);
    let doc = Doc::load(&model_path)?;
    let files = ops::run_export(&doc, &out_path, format.as_deref(), &version, stem.as_deref())?;

    if json_out {
        return serde_json::to_string(&json!({
            "ok": true,
            "files": files,
        }))
        .map_err(|e| e.to_string());
    }
    Ok(format!("exported {} file(s) -> {}", files.len(), out_path.display()))
}

fn cmd_check(args: &[String]) -> Result<String, String> {
    if args.is_empty() || has_help(args) {
        return Ok(HELP_CHECK.into());
    }
    let mut model_path: Option<PathBuf> = None;
    let mut opts = CheckOpts::default();
    let mut i = 0;
    while i < args.len() {
        let Some(a) = args.get(i).map(String::as_str) else { break };
        match a {
            "--strict" => opts.strict = true,
            "--cpu" => opts.cpu = true,
            "--json" => opts.json = true,
            "--sheet" => opts.sheet = Some(PathBuf::from(next_val(args, &mut i, "--sheet")?)),
            "-w" | "--width" => {
                let raw = next_val(args, &mut i, "-w")?;
                opts.sheet_width = raw.parse().map_err(|_| format!("invalid width '{raw}'"))?;
            }
            s if s.starts_with('-') => return Err(format!("unknown flag '{s}'")),
            s => {
                if model_path.is_some() {
                    return Err(format!("unexpected argument '{s}'"));
                }
                model_path = Some(PathBuf::from(s));
            }
        }
        i += 1;
    }
    let model_path = model_path.ok_or("model path is required")?;
    let doc = Doc::load(&model_path)?;
    let report = check::run_check(&doc, &opts)?;
    let text = check::format_report(&report, opts.json)?;
    if report.errors > 0 || (opts.strict && report.warnings > 0) {
        return Err(text);
    }
    Ok(text)
}
