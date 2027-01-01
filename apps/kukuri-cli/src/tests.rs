use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};

use ayatsuri_format::model::{ArtMesh, Binding, Canvas, Model, Parameter, Part};
use ayatsuri_format::{
    AomPayload, DisplayInfo, Expression, ExpressionBlend, ExpressionParam, Meta,
};
use serde_json::Value;

use crate::run;

static COUNTER: AtomicU64 = AtomicU64::new(0);

fn temp_dir(tag: &str) -> PathBuf {
    let n = COUNTER.fetch_add(1, Ordering::Relaxed);
    let base = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../target/kukuri_cli_tests");
    let dir = base.join(format!("kukuri_cli_{tag}_{}_{n}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

fn s(items: &[&str]) -> Vec<String> {
    items.iter().map(|x| (*x).to_string()).collect()
}

/// 4x4 atlas: top-left red, top-right green, bottom-left blue, bottom-right yellow.
fn sample_atlas_png() -> Vec<u8> {
    let mut img = image::RgbaImage::new(4, 4);
    for y in 0..4 {
        for x in 0..4 {
            let px = match (x < 2, y < 2) {
                (true, true) => [220, 40, 40, 255],
                (false, true) => [40, 200, 60, 255],
                (true, false) => [40, 80, 230, 255],
                (false, false) => [240, 210, 40, 255],
            };
            img.put_pixel(x, y, image::Rgba(px));
        }
    }
    let mut buf = std::io::Cursor::new(Vec::new());
    img.write_to(&mut buf, image::ImageFormat::Png).unwrap();
    buf.into_inner()
}

fn quad_mesh(
    id: &str,
    part: Option<u32>,
    rect: [f32; 4],
    uv_rect: [f32; 4],
    order: f32,
) -> ArtMesh {
    let [x0, y0, x1, y1] = rect;
    let [u0, v0, u1, v1] = uv_rect;
    ArtMesh {
        id: id.into(),
        parent_part: part,
        parent_deformer: None,
        visible: true,
        enabled: true,
        texture: 0,
        flags: 0,
        blend: Default::default(),
        vertex_count: 4,
        uvs: vec![u0, v0, u1, v0, u1, v1, u0, v1],
        indices: vec![0, 1, 2, 0, 2, 3],
        masks: Vec::new(),
        binding: Binding::default(),
        opacities: vec![1.0],
        draw_orders: vec![order],
        positions: vec![x0, y0, x1, y0, x1, y1, x0, y1],
        blend_shapes: Vec::new(),
        clip_group: None,
        clip_inherit: false,
        multiply: Vec::new(),
        screen: Vec::new(),
        skin: None,
    }
}

fn fixture_aom(dir: &std::path::Path) -> PathBuf {
    let mut model = Model {
        canvas: Canvas {
            width: 100.0,
            height: 100.0,
            origin_x: 0.0,
            origin_y: 0.0,
            pixels_per_unit: 1.0,
        },
        ..Model::default()
    };
    model.parameters.push(Parameter {
        id: "ParamAngleX".into(),
        min: -30.0,
        max: 30.0,
        default: 0.0,
        repeat: false,
        decimals: 1,
        blend_shape: false,
    });
    model.parts.push(Part {
        id: "PartBody".into(),
        parent_part: None,
        visible: true,
        enabled: true,
        binding: Binding::default(),
        draw_orders: vec![100.0],
        offscreen: None,
        blend_shapes: Vec::new(),
    });
    model.parts.push(Part {
        id: "PartHead".into(),
        parent_part: None,
        visible: true,
        enabled: true,
        binding: Binding::default(),
        draw_orders: vec![200.0],
        offscreen: None,
        blend_shapes: Vec::new(),
    });
    // Body (red): bottom half (y=50..95)
    model.art_meshes.push(quad_mesh(
        "MeshBody",
        Some(0),
        [10.0, 50.0, 90.0, 95.0],
        [0.05, 0.05, 0.45, 0.45],
        100.0,
    ));
    // Face (green): upper center (x=25..75, y=15..55)
    model.art_meshes.push(quad_mesh(
        "MeshFace",
        Some(1),
        [25.0, 15.0, 75.0, 55.0],
        [0.55, 0.05, 0.95, 0.45],
        200.0,
    ));
    // Hair (blue): top strip (x=20..80, y=5..25)
    model.art_meshes.push(quad_mesh(
        "MeshHair",
        Some(1),
        [20.0, 5.0, 80.0, 25.0],
        [0.05, 0.55, 0.45, 0.95],
        300.0,
    ));

    let payload = AomPayload {
        meta: Meta { name: "Sample".into(), tool: "test".into(), ..Meta::default() },
        model,
        textures: vec![serde_bytes::ByteBuf::from(sample_atlas_png())],
        display: Some(DisplayInfo {
            param_names: vec!["Angle X".into()],
            part_names: vec!["Body".into(), "Head".into()],
            mesh_names: vec!["Body Mesh".into(), "Face Mesh".into(), "Hair Mesh".into()],
            ..DisplayInfo::default()
        }),
        expressions: vec![Expression {
            name: "Tilt".into(),
            fade_in: None,
            fade_out: None,
            params: vec![ExpressionParam {
                id: "ParamAngleX".into(),
                value: 20.0,
                blend: ExpressionBlend::Overwrite,
            }],
        }],
        ..AomPayload::default()
    };

    let path = dir.join("sample.aom");
    let bytes = ayatsuri_format::write(&payload).unwrap();
    std::fs::write(&path, bytes).unwrap();
    path
}

#[test]
fn help_is_compact_for_agent_context() {
    let out = run(&s(&["--help"])).unwrap();
    assert!(out.lines().count() <= 15, "help too verbose:\n{out}");
    assert!(out.contains("kukuri shot"));
    assert!(out.contains("kukuri part"));
    assert!(out.contains("kukuri patch"));
}

#[test]
fn info_and_list_with_filters_tree_and_json() {
    let dir = temp_dir("inspect");
    let model = fixture_aom(&dir);
    let m = model.to_str().unwrap();

    let info = run(&s(&["info", m])).unwrap();
    assert!(info.contains("parts=2 meshes=3"));

    let info_j: Value = serde_json::from_str(&run(&s(&["info", m, "--json"])).unwrap()).unwrap();
    assert_eq!(info_j["counts"]["parts"], 2);
    assert_eq!(info_j["counts"]["meshes"], 3);
    assert_eq!(info_j["counts"]["expressions"], 1);

    let head_meshes = run(&s(&["list", m, "meshes", "--part", "PartHead"])).unwrap();
    assert!(head_meshes.contains("MeshFace"));
    assert!(head_meshes.contains("MeshHair"));
    assert!(!head_meshes.contains("MeshBody"));

    let limited = run(&s(&["list", m, "meshes", "--limit", "1"])).unwrap();
    assert!(limited.contains("# meshes (1/3)"));
    assert!(limited.contains("(+2 more"));

    let tree = run(&s(&["list", m, "parts", "--tree"])).unwrap();
    assert!(tree.contains("P PartHead (Head)"));
    assert!(tree.contains("  M MeshHair"));

    let search = run(&s(&["list", m, "params", "--search", "angle"])).unwrap();
    assert!(search.contains("ParamAngleX"));

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn shot_renders_full_isolated_cropped_and_pose_grid() {
    let dir = temp_dir("shot");
    let model = fixture_aom(&dir);
    let m = model.to_str().unwrap();

    // Full render on white background (CPU deterministic)
    let full = dir.join("full.png");
    let msg =
        run(&s(&["shot", m, "-o", full.to_str().unwrap(), "-w", "100", "--bg", "white", "--cpu"]))
            .unwrap();
    assert!(msg.contains("100x100"));
    let img = image::open(&full).unwrap().into_rgba8();
    // Body (red) around (50, 75), Face (green) around (50, 35), Hair (blue) around (50, 12)
    let body_px = img.get_pixel(50, 75).0;
    let face_px = img.get_pixel(50, 35).0;
    let hair_px = img.get_pixel(50, 12).0;
    assert!(body_px[0] > 180 && body_px[1] < 80, "expected red body, got {body_px:?}");
    assert!(face_px[1] > 160 && face_px[0] < 80, "expected green face, got {face_px:?}");
    assert!(hair_px[2] > 180 && hair_px[0] < 80, "expected blue hair, got {hair_px:?}");

    // Isolated part + tight crop (PartHead only -> no red body pixels)
    let head = dir.join("head.png");
    run(&s(&[
        "shot",
        m,
        "-o",
        head.to_str().unwrap(),
        "-w",
        "80",
        "--part",
        "PartHead",
        "--crop",
        "--cpu",
    ]))
    .unwrap();
    let head_img = image::open(&head).unwrap().into_rgba8();
    assert_eq!(head_img.width(), 80);
    // Head bounds are ~60x50, so cropped height should be less than width
    assert!(head_img.height() < 80, "expected cropped height < 80, got {}", head_img.height());
    let has_red = head_img.pixels().any(|p| p.0[3] > 200 && p.0[0] > 180 && p.0[1] < 80);
    assert!(!has_red, "isolated PartHead shot should not include red body");

    // Multi-pose contact sheet
    let sheet = dir.join("sheet.png");
    let smsg = run(&s(&[
        "shot",
        m,
        "-o",
        sheet.to_str().unwrap(),
        "-w",
        "200",
        "--poses",
        "default;ParamAngleX=-30;expr:Tilt",
        "--grid",
        "3",
        "--cpu",
    ]))
    .unwrap();
    assert!(smsg.contains("3 poses"));
    let sheet_img = image::open(&sheet).unwrap().into_rgba8();
    assert!(sheet_img.width() > sheet_img.height() * 2);

    // Default backend (GPU offscreen when available, else CPU fallback)
    let auto = dir.join("auto.png");
    let amsg =
        run(&s(&["shot", m, "-o", auto.to_str().unwrap(), "-w", "100", "--bg", "white"])).unwrap();
    assert!(amsg.contains("100x100"));
    let auto_img = image::open(&auto).unwrap().into_rgba8();
    let auto_body = auto_img.get_pixel(50, 75).0;
    assert!(auto_body[0] > 180 && auto_body[1] < 80, "expected red body, got {auto_body:?}");

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn part_editing_visibility_structure_and_properties() {
    let dir = temp_dir("part");
    let model = fixture_aom(&dir);
    let m = model.to_str().unwrap();

    // Create a sub-part and move MeshHair into it
    run(&s(&["part", m, "create", "PartAcc", "--name", "Accessory", "--parent", "PartHead"]))
        .unwrap();
    run(&s(&["part", m, "move", "MeshHair", "--to", "PartAcc"])).unwrap();
    let list = run(&s(&["list", m, "meshes", "--part", "PartAcc"])).unwrap();
    assert!(list.contains("MeshHair"));

    // Hide PartBody -> verify body disappears from screenshot
    run(&s(&["part", m, "hide", "PartBody"])).unwrap();
    let shot = dir.join("hidden.png");
    run(&s(&["shot", m, "-o", shot.to_str().unwrap(), "-w", "100", "--cpu"])).unwrap();
    let img = image::open(&shot).unwrap().into_rgba8();
    assert_eq!(img.get_pixel(50, 75).0[3], 0, "hidden PartBody should be transparent");

    // Show PartBody again
    run(&s(&["part", m, "show", "PartBody"])).unwrap();
    run(&s(&["shot", m, "-o", shot.to_str().unwrap(), "-w", "100", "--cpu"])).unwrap();
    let img = image::open(&shot).unwrap().into_rgba8();
    assert!(img.get_pixel(50, 75).0[3] > 200, "shown PartBody should render again");

    // Opacity, order, mask, color, rename, offscreen, delete
    run(&s(&["part", m, "opacity", "MeshFace", "0.5"])).unwrap();
    run(&s(&["part", m, "order", "MeshFace", "+50"])).unwrap();
    run(&s(&["part", m, "mask", "MeshHair", "--set", "MeshFace", "--invert", "on"])).unwrap();
    run(&s(&["part", m, "color", "MeshBody", "--multiply", "#ff8800"])).unwrap();
    run(&s(&["part", m, "offscreen", "PartHead", "on"])).unwrap();
    run(&s(&["part", m, "rename", "PartAcc", "--id", "PartHairGroup", "--name", "Hair Group"]))
        .unwrap();

    let meshes_j: Value =
        serde_json::from_str(&run(&s(&["list", m, "meshes", "--json"])).unwrap()).unwrap();
    let face =
        meshes_j["items"].as_array().unwrap().iter().find(|x| x["id"] == "MeshFace").unwrap();
    assert!((face["opacity"].as_f64().unwrap() - 0.5).abs() < 1e-3);
    assert!((face["order"].as_f64().unwrap() - 250.0).abs() < 1e-3);

    // Delete part keeping children -> MeshHair returns to PartHead
    run(&s(&["part", m, "delete", "PartHairGroup"])).unwrap();
    let head_meshes = run(&s(&["list", m, "meshes", "--part", "PartHead"])).unwrap();
    assert!(head_meshes.contains("MeshHair"));

    // Delete a mesh cleanly
    run(&s(&["part", m, "delete-mesh", "MeshHair"])).unwrap();
    let info_j: Value = serde_json::from_str(&run(&s(&["info", m, "--json"])).unwrap()).unwrap();
    assert_eq!(info_j["counts"]["meshes"], 2);

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn rig_and_batch_patch_and_export_round_trip() {
    let dir = temp_dir("rig_patch");
    let model = fixture_aom(&dir);
    let m = model.to_str().unwrap();

    // Batch patch: create param, wrap Face+Hair in a rotation deformer, add keys, rotate at +30, hide body
    let patch_path = dir.join("ops.json");
    std::fs::write(
        &patch_path,
        r#"{
          "ops": [
            { "op": "create-param", "id": "ParamBlink", "min": 0, "default": 1, "max": 1, "name": "Blink" },
            { "op": "subdivide", "target": "MeshFace", "times": 2 },
            { "op": "create-deformer", "kind": "warp", "id": "WarpFace", "objects": ["MeshFace"], "rows": 4, "cols": 4, "bounds": [-30.0, -30.0, 30.0, 30.0] },
            { "op": "add-keys", "target": "WarpFace", "param": "ParamBlink", "keys": [0, 1] },
            { "op": "deform-warp", "target": "WarpFace", "scale_y": 0.1, "pivot_y": 0.7, "bend_y": -2.0, "params": { "ParamBlink": 0 } },
            { "op": "deform-warp", "target": "WarpFace", "points": [{ "row": 0, "col": 2, "x": 0.0, "y": 5.0 }], "params": { "ParamBlink": 0 } },
            { "op": "create-deformer", "kind": "rotation", "id": "RotHead", "objects": ["WarpFace", "MeshHair"], "pivot": [0.0, 20.0] },
            { "op": "add-keys", "target": "RotHead", "param": "ParamAngleX", "keys": [-30, 0, 30] },
            { "op": "rotate", "target": "RotHead", "deg": 15.0, "params": { "ParamAngleX": 30 } },
            { "op": "translate", "target": "RotHead", "dx": 5.0, "dy": -2.0, "params": { "ParamAngleX": 30 } },
            { "op": "scale", "target": "RotHead", "factor": 1.1, "params": { "ParamAngleX": 30 } },
            { "op": "set-physics", "json": {
              "Version": 3,
              "Meta": { "PhysicsSettingCount": 1, "TotalInputCount": 1, "TotalOutputCount": 1, "VertexCount": 2, "Fps": 60, "EffectiveForces": { "Gravity": { "X": 0, "Y": -1 }, "Wind": { "X": 0, "Y": 0 } }, "PhysicsDictionary": [{ "Id": "PhysicsSetting1", "Name": "Sway" }] },
              "PhysicsSettings": [{
                "Id": "PhysicsSetting1",
                "Input": [{ "Source": { "Target": "Parameter", "Id": "ParamAngleX" }, "Weight": 100, "Type": "X", "Reflect": false }],
                "Output": [{ "Destination": { "Target": "Parameter", "Id": "ParamBlink" }, "VertexIndex": 1, "Scale": 1.0, "Weight": 100, "Type": "Angle", "Reflect": false }],
                "Vertices": [
                  { "Position": { "X": 0.0, "Y": 0.0 }, "Mobility": 1.0, "Delay": 1.0, "Acceleration": 1.0, "Radius": 0.0 },
                  { "Position": { "X": 0.0, "Y": 10.0 }, "Mobility": 0.95, "Delay": 0.8, "Acceleration": 1.2, "Radius": 10.0 }
                ],
                "Normalization": { "Position": { "Minimum": -10, "Default": 0, "Maximum": 10 }, "Angle": { "Minimum": -10, "Default": 0, "Maximum": 10 } }
              }]
            }}
          ]
        }"#,
    )
    .unwrap();
    let out_aom = dir.join("rigged.aom");
    let pmsg =
        run(&s(&["patch", m, patch_path.to_str().unwrap(), "-o", out_aom.to_str().unwrap()]))
            .unwrap();
    assert!(pmsg.contains("12 op(s) applied"));

    let defs = run(&s(&["list", out_aom.to_str().unwrap(), "deformers"])).unwrap();
    assert!(defs.contains("RotHead"));
    assert!(defs.contains("WarpFace"));
    assert!(defs.contains("ParamAngleX"));

    // Export to moc3 bundle and reload via .model3.json
    let moc_dir = dir.join("export_moc3");
    let emsg = run(&s(&[
        "export",
        out_aom.to_str().unwrap(),
        moc_dir.to_str().unwrap(),
        "--format",
        "moc3",
        "--version",
        "5.0",
        "--name",
        "kukuri_sample",
    ]))
    .unwrap();
    assert!(emsg.contains("exported"));
    let model3 = moc_dir.join("kukuri_sample.model3.json");
    assert!(model3.is_file());

    let reloaded = run(&s(&["info", model3.to_str().unwrap()])).unwrap();
    assert!(reloaded.contains("parts=2 meshes=3 deformers=2 params=2"));

    // Render directly from exported .model3.json
    let from_moc = dir.join("from_moc.png");
    run(&s(&[
        "shot",
        model3.to_str().unwrap(),
        "-o",
        from_moc.to_str().unwrap(),
        "-w",
        "100",
        "--param",
        "ParamAngleX=30",
        "--cpu",
    ]))
    .unwrap();
    assert!(from_moc.is_file());

    // Export to .cmo3 and reload
    let cmo = dir.join("kukuri_sample.cmo3");
    run(&s(&["export", out_aom.to_str().unwrap(), cmo.to_str().unwrap()])).unwrap();
    assert!(cmo.is_file());
    let cmo_info = run(&s(&["info", cmo.to_str().unwrap()])).unwrap();
    assert!(cmo_info.contains("(cmo3)"));

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn video_renders_gif_png_frames_and_script_timeline() {
    let dir = temp_dir("video");
    let model = fixture_aom(&dir);
    let m = model.to_str().unwrap();

    // Native GIF via inline poses (no ffmpeg dependency)
    let gif = dir.join("demo.gif");
    let gmsg = run(&s(&[
        "video",
        m,
        "-o",
        gif.to_str().unwrap(),
        "-w",
        "64",
        "--fps",
        "10",
        "--duration",
        "0.5",
        "--poses",
        "default;ParamAngleX=25;default",
        "--bg",
        "white",
        "--cpu",
    ]))
    .unwrap();
    assert!(gmsg.contains("5 frames"), "unexpected msg: {gmsg}");
    let gif_bytes = std::fs::read(&gif).unwrap();
    assert!(gif_bytes.starts_with(b"GIF89a"), "not a valid GIF89a");

    // PNG sequence via JSON script timeline with animated camera zoom/pan
    let script = dir.join("timeline.json");
    std::fs::write(
        &script,
        r#"{
          "duration": 0.4,
          "fps": 10,
          "interp": "smooth",
          "keyframes": [
            { "t": 0.0, "camera": { "zoom": 2.0, "cx": 0.5, "cy": 0.35 }, "params": { "ParamAngleX": -20 } },
            { "t": 0.2, "camera": { "zoom": 1.0, "cx": 0.5, "cy": 0.5 }, "params": { "ParamAngleX": 20 } },
            { "t": 0.4, "params": { "ParamAngleX": 0 } }
          ]
        }"#,
    )
    .unwrap();
    let frames_dir = dir.join("frames");
    let fmsg = run(&s(&[
        "video",
        m,
        "-o",
        frames_dir.to_str().unwrap(),
        "--frames",
        "-w",
        "64",
        "--script",
        script.to_str().unwrap(),
        "--cpu",
    ]))
    .unwrap();
    assert!(fmsg.contains("4 frames"));
    assert!(frames_dir.join("frame_00001.png").is_file());
    assert!(frames_dir.join("frame_00004.png").is_file());

    // Auto showcase mode with JSON output
    let auto_gif = dir.join("auto.gif");
    let jmsg = run(&s(&[
        "video",
        m,
        "-o",
        auto_gif.to_str().unwrap(),
        "-w",
        "64",
        "--fps",
        "5",
        "--duration",
        "0.4",
        "--json",
        "--cpu",
    ]))
    .unwrap();
    let v: Value = serde_json::from_str(&jmsg).unwrap();
    assert_eq!(v["frames"], 2);
    assert_eq!(v["fps"], 5);
    assert!(auto_gif.is_file());

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn check_catches_misaligned_eye_and_passes_aligned_rig() {
    let dir = temp_dir("check");
    let mut model = Model {
        canvas: Canvas {
            width: 100.0,
            height: 100.0,
            origin_x: 0.0,
            origin_y: 0.0,
            pixels_per_unit: 1.0,
        },
        ..Model::default()
    };
    model.parameters.push(Parameter {
        id: "ParamEyeLOpen".into(),
        min: 0.0,
        max: 1.0,
        default: 1.0,
        repeat: false,
        decimals: 2,
        blend_shape: false,
    });
    model.parts.push(Part {
        id: "PartEyeL".into(),
        parent_part: None,
        visible: true,
        enabled: true,
        binding: Binding::default(),
        draw_orders: vec![100.0],
        offscreen: None,
        blend_shapes: Vec::new(),
    });
    // EyeWhiteL (y=30..60), IrisL (unclipped initially!), UpperLashL (y=24..34), LowerLashL (y=56..64)
    model.art_meshes.push(quad_mesh(
        "EyeWhiteL",
        Some(0),
        [20.0, 30.0, 80.0, 60.0],
        [0.05, 0.05, 0.45, 0.45],
        100.0,
    ));
    model.art_meshes.push(quad_mesh(
        "IrisL",
        Some(0),
        [35.0, 35.0, 65.0, 55.0],
        [0.55, 0.05, 0.95, 0.45],
        110.0,
    ));
    model.art_meshes.push(quad_mesh(
        "UpperLashL",
        Some(0),
        [18.0, 24.0, 82.0, 34.0],
        [0.05, 0.55, 0.45, 0.95],
        120.0,
    ));
    model.art_meshes.push(quad_mesh(
        "LowerLashL",
        Some(0),
        [18.0, 56.0, 82.0, 64.0],
        [0.55, 0.55, 0.95, 0.95],
        120.0,
    ));
    let payload = AomPayload {
        meta: Meta { name: "eye_check".into(), tool: "test".into(), ..Meta::default() },
        model,
        textures: vec![serde_bytes::ByteBuf::from(sample_atlas_png())],
        ..AomPayload::default()
    };
    let bad_path = dir.join("bad_eye.aom");
    std::fs::write(&bad_path, ayatsuri_format::write(&payload).unwrap()).unwrap();
    let bm = bad_path.to_str().unwrap();

    // Create a Warp on unsubdivided EyeWhiteL without closing it at ParamEyeLOpen=0
    run(&s(&[
        "rig",
        bm,
        "add-deformer",
        "warp",
        "WarpEyeWhiteL",
        "--objects",
        "EyeWhiteL",
        "--rows",
        "2",
        "--cols",
        "4",
    ]))
    .unwrap();
    let bad_err = run(&s(&["check", bm, "--cpu"])).unwrap_err();
    assert!(bad_err.contains("low-subdiv"), "expected low-subdiv in: {bad_err}");
    assert!(bad_err.contains("missing-clip"), "expected missing-clip in: {bad_err}");
    assert!(bad_err.contains("eye-closed-leak"), "expected eye-closed-leak in: {bad_err}");
    assert!(bad_err.contains("eye-closed-double-line"), "expected double-line in: {bad_err}");
    assert!(bad_err.contains("eye-lash-not-closing"), "expected lash-not-closing in: {bad_err}");

    // Test inverted-sign lower lash bug (drifting downward while closing)
    let bad_dir_ops = dir.join("bad_dir.json");
    std::fs::write(
        &bad_dir_ops,
        r#"{
          "ops": [
            { "op": "subdivide", "target": "EyeWhiteL", "times": 2 },
            { "op": "subdivide", "target": "UpperLashL", "times": 2 },
            { "op": "subdivide", "target": "LowerLashL", "times": 2 },
            { "op": "set-masks", "mesh": "IrisL", "masks": ["EyeWhiteL"] },
            { "op": "add-keys", "target": "EyeWhiteL", "param": "ParamEyeLOpen", "keys": [0.0, 0.1, 1.0] },
            { "op": "set-opacity", "target": "EyeWhiteL", "opacity": 0.0, "params": { "ParamEyeLOpen": 0.0 } },
            { "op": "create-deformer", "kind": "warp", "id": "WarpUpL", "objects": ["UpperLashL"], "rows": 2, "cols": 2 },
            { "op": "add-keys", "target": "WarpUpL", "param": "ParamEyeLOpen", "keys": [0.0, 1.0] },
            { "op": "deform-warp", "target": "WarpUpL", "dy": 22.0, "params": { "ParamEyeLOpen": 0.0 } },
            { "op": "create-deformer", "kind": "warp", "id": "WarpLoL", "objects": ["LowerLashL"], "rows": 2, "cols": 2 },
            { "op": "add-keys", "target": "WarpLoL", "param": "ParamEyeLOpen", "keys": [0.0, 1.0] },
            { "op": "deform-warp", "target": "WarpLoL", "dy": 10.0, "params": { "ParamEyeLOpen": 0.0 } }
          ]
        }"#,
    )
    .unwrap();
    let bad_dir_path = dir.join("bad_dir_eye.aom");
    run(&s(&["patch", bm, bad_dir_ops.to_str().unwrap(), "-o", bad_dir_path.to_str().unwrap()]))
        .unwrap();
    let dir_err = run(&s(&["check", bad_dir_path.to_str().unwrap(), "--cpu"])).unwrap_err();
    assert!(
        dir_err.contains("eye-lower-lash-wrong-dir"),
        "expected eye-lower-lash-wrong-dir in: {dir_err}"
    );
    assert!(
        dir_err.contains("eye-closed-double-line"),
        "expected eye-closed-double-line in: {dir_err}"
    );

    // Now fix all defects: subdivide, clip IrisL, move UpperLashL down + LowerLashL up onto closing line and fade both sclera & lower lash at Open=0
    let fix_ops = dir.join("fix.json");
    std::fs::write(
        &fix_ops,
        r#"{
          "ops": [
            { "op": "subdivide", "target": "EyeWhiteL", "times": 2 },
            { "op": "subdivide", "target": "UpperLashL", "times": 2 },
            { "op": "subdivide", "target": "LowerLashL", "times": 2 },
            { "op": "set-masks", "mesh": "IrisL", "masks": ["EyeWhiteL"] },
            { "op": "add-keys", "target": "EyeWhiteL", "param": "ParamEyeLOpen", "keys": [0.0, 0.1, 1.0] },
            { "op": "set-opacity", "target": "EyeWhiteL", "opacity": 0.0, "params": { "ParamEyeLOpen": 0.0 } },
            { "op": "add-keys", "target": "WarpEyeWhiteL", "param": "ParamEyeLOpen", "keys": [0.0, 1.0] },
            { "op": "deform-warp", "target": "WarpEyeWhiteL", "scale_y": 0.05, "pivot_y": 0.72, "params": { "ParamEyeLOpen": 0.0 } },
            { "op": "create-deformer", "kind": "warp", "id": "WarpUpL", "objects": ["UpperLashL"], "rows": 2, "cols": 2 },
            { "op": "add-keys", "target": "WarpUpL", "param": "ParamEyeLOpen", "keys": [0.0, 1.0] },
            { "op": "deform-warp", "target": "WarpUpL", "dy": 22.0, "params": { "ParamEyeLOpen": 0.0 } },
            { "op": "create-deformer", "kind": "warp", "id": "WarpLoL", "objects": ["LowerLashL"], "rows": 2, "cols": 2 },
            { "op": "add-keys", "target": "WarpLoL", "param": "ParamEyeLOpen", "keys": [0.0, 1.0] },
            { "op": "deform-warp", "target": "WarpLoL", "dy": -8.0, "params": { "ParamEyeLOpen": 0.0 } },
            { "op": "add-keys", "target": "LowerLashL", "param": "ParamEyeLOpen", "keys": [0.0, 0.2, 1.0] },
            { "op": "set-opacity", "target": "LowerLashL", "opacity": 0.0, "params": { "ParamEyeLOpen": 0.0 } }
          ]
        }"#,
    )
    .unwrap();
    let good_path = dir.join("good_eye.aom");
    run(&s(&["patch", bm, fix_ops.to_str().unwrap(), "-o", good_path.to_str().unwrap()])).unwrap();

    let sheet = dir.join("verify_sheet.png");
    let ok = run(&s(&[
        "check",
        good_path.to_str().unwrap(),
        "--strict",
        "--cpu",
        "--sheet",
        sheet.to_str().unwrap(),
    ]))
    .unwrap();
    assert!(ok.starts_with("PASS\t"), "expected PASS, got: {ok}");
    assert!(sheet.is_file(), "expected auto-cropped alignment sheet to exist");

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn check_discovers_underscore_eye_names_and_catches_joint_detach() {
    let dir = temp_dir("check_joints");
    let mut model = Model {
        canvas: Canvas {
            width: 100.0,
            height: 100.0,
            origin_x: 0.0,
            origin_y: 0.0,
            pixels_per_unit: 1.0,
        },
        ..Model::default()
    };
    model.parameters.push(Parameter {
        id: "ParamAngleX".into(),
        min: -30.0,
        max: 30.0,
        default: 0.0,
        repeat: false,
        decimals: 1,
        blend_shape: false,
    });
    model.parameters.push(Parameter {
        id: "ParamEyeLOpen".into(),
        min: 0.0,
        max: 1.0,
        default: 1.0,
        repeat: false,
        decimals: 2,
        blend_shape: false,
    });
    model.parts.push(Part {
        id: "PartAll".into(),
        parent_part: None,
        visible: true,
        enabled: true,
        binding: Binding::default(),
        draw_orders: vec![100.0],
        offscreen: None,
        blend_shapes: Vec::new(),
    });
    // Neck (y=40..60) overlapping face_base (y=15..45)
    model.art_meshes.push(quad_mesh(
        "neck",
        Some(0),
        [40.0, 40.0, 60.0, 60.0],
        [0.05, 0.05, 0.45, 0.45],
        100.0,
    ));
    model.art_meshes.push(quad_mesh(
        "face_base",
        Some(0),
        [30.0, 15.0, 70.0, 45.0],
        [0.55, 0.05, 0.95, 0.45],
        110.0,
    ));
    // Underscore-style eye naming (like NanoBanana PSD exports)
    model.art_meshes.push(quad_mesh(
        "eye_L_sclera",
        Some(0),
        [55.0, 22.0, 68.0, 34.0],
        [0.05, 0.05, 0.45, 0.45],
        120.0,
    ));
    model.art_meshes.push(quad_mesh(
        "eye_L_highlight",
        Some(0),
        [58.0, 24.0, 62.0, 28.0],
        [0.55, 0.55, 0.95, 0.95],
        130.0,
    ));
    model.art_meshes.push(quad_mesh(
        "eye_L_eyelash_upper",
        Some(0),
        [54.0, 20.0, 69.0, 24.0],
        [0.05, 0.55, 0.45, 0.95],
        140.0,
    ));

    let payload = AomPayload {
        meta: Meta { name: "joint_check".into(), tool: "test".into(), ..Meta::default() },
        model,
        textures: vec![serde_bytes::ByteBuf::from(sample_atlas_png())],
        ..AomPayload::default()
    };
    let path = dir.join("joint.aom");
    std::fs::write(&path, ayatsuri_format::write(&payload).unwrap()).unwrap();
    let p = path.to_str().unwrap();

    // Move face_base wildly away from neck at ParamAngleX=30 so they detach
    let ops = dir.join("detach.json");
    std::fs::write(
        &ops,
        r#"{
          "ops": [
            { "op": "create-deformer", "kind": "rotation", "id": "RotFaceOnly", "objects": ["face_base"] },
            { "op": "add-keys", "target": "RotFaceOnly", "param": "ParamAngleX", "keys": [-30, 0, 30] },
            { "op": "translate", "target": "RotFaceOnly", "dx": 45.0, "dy": -20.0, "params": { "ParamAngleX": 30 } }
          ]
        }"#,
    )
    .unwrap();
    run(&s(&["patch", p, ops.to_str().unwrap()])).unwrap();

    let err = run(&s(&["check", p, "--cpu"])).unwrap_err();
    assert!(err.contains("groups=EyeL"), "underscore eye_L naming should be discovered: {err}");
    assert!(err.contains("missing-clip\teye_L_highlight"), "eye_L_highlight clip check: {err}");
    assert!(err.contains("joint-detach\tneck-face"), "expected neck-face detach in: {err}");

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn check_catches_baked_under_eye_residue_in_non_lash_layer() {
    let dir = temp_dir("check_residue");
    // 16x16 atlas: white skin (0..8, 0..8), dark purple residue band (8..16, 0..8)
    let mut img = image::RgbaImage::new(16, 16);
    for y in 0..16 {
        for x in 0..16 {
            let px = if x < 8 { [252, 236, 226, 255] } else { [110, 75, 105, 160] };
            img.put_pixel(x, y, image::Rgba(px));
        }
    }
    let mut buf = std::io::Cursor::new(Vec::new());
    img.write_to(&mut buf, image::ImageFormat::Png).unwrap();
    let tex = buf.into_inner();

    let mut model = Model {
        canvas: Canvas {
            width: 100.0,
            height: 100.0,
            origin_x: 0.0,
            origin_y: 0.0,
            pixels_per_unit: 1.0,
        },
        ..Model::default()
    };
    model.parameters.push(Parameter {
        id: "ParamEyeLOpen".into(),
        min: 0.0,
        max: 1.0,
        default: 1.0,
        repeat: false,
        decimals: 2,
        blend_shape: false,
    });
    model.parts.push(Part {
        id: "PartFace".into(),
        parent_part: None,
        visible: true,
        enabled: true,
        binding: Binding::default(),
        draw_orders: vec![100.0],
        offscreen: None,
        blend_shapes: Vec::new(),
    });
    // Clean skin face_base + contaminated cheek_blush strip right at lower lash Y=58..62
    model.art_meshes.push(quad_mesh(
        "face_base",
        Some(0),
        [5.0, 5.0, 95.0, 95.0],
        [0.05, 0.05, 0.45, 0.45],
        50.0,
    ));
    model.art_meshes.push(quad_mesh(
        "cheek_blush_L",
        Some(0),
        [22.0, 58.0, 78.0, 62.0],
        [0.55, 0.05, 0.95, 0.45],
        60.0,
    ));
    model.art_meshes.push(quad_mesh(
        "eye_L_sclera",
        Some(0),
        [25.0, 34.0, 75.0, 58.0],
        [0.05, 0.05, 0.45, 0.45],
        100.0,
    ));
    model.art_meshes.push(quad_mesh(
        "eye_L_eyelash_upper",
        Some(0),
        [22.0, 28.0, 78.0, 36.0],
        [0.55, 0.05, 0.95, 0.45],
        120.0,
    ));
    model.art_meshes.push(quad_mesh(
        "eye_L_eyelash_lower",
        Some(0),
        [25.0, 57.0, 75.0, 61.0],
        [0.55, 0.05, 0.95, 0.45],
        115.0,
    ));

    let payload = AomPayload {
        meta: Meta { name: "residue_check".into(), tool: "test".into(), ..Meta::default() },
        model,
        textures: vec![serde_bytes::ByteBuf::from(tex)],
        ..AomPayload::default()
    };
    let path = dir.join("residue.aom");
    std::fs::write(&path, ayatsuri_format::write(&payload).unwrap()).unwrap();
    let p = path.to_str().unwrap();

    // Properly close sclera, upper lash, and lower lash (fade lower lash to 0) — yet baked cheek_blush residue remains!
    let ops = dir.join("close.json");
    std::fs::write(
        &ops,
        r#"{
          "ops": [
            { "op": "subdivide", "target": "eye_L_sclera", "times": 2 },
            { "op": "subdivide", "target": "eye_L_eyelash_upper", "times": 2 },
            { "op": "subdivide", "target": "eye_L_eyelash_lower", "times": 2 },
            { "op": "add-keys", "target": "eye_L_sclera", "param": "ParamEyeLOpen", "keys": [0.0, 0.1, 1.0] },
            { "op": "set-opacity", "target": "eye_L_sclera", "opacity": 0.0, "params": { "ParamEyeLOpen": 0.0 } },
            { "op": "add-keys", "target": "eye_L_eyelash_lower", "param": "ParamEyeLOpen", "keys": [0.0, 0.2, 1.0] },
            { "op": "set-opacity", "target": "eye_L_eyelash_lower", "opacity": 0.0, "params": { "ParamEyeLOpen": 0.0 } },
            { "op": "create-deformer", "kind": "warp", "id": "WarpUpL", "objects": ["eye_L_eyelash_upper"], "rows": 2, "cols": 2 },
            { "op": "add-keys", "target": "WarpUpL", "param": "ParamEyeLOpen", "keys": [0.0, 1.0] },
            { "op": "deform-warp", "target": "WarpUpL", "dy": 18.0, "params": { "ParamEyeLOpen": 0.0 } }
          ]
        }"#,
    )
    .unwrap();
    run(&s(&["patch", p, ops.to_str().unwrap()])).unwrap();

    let err = run(&s(&["check", p, "--cpu"])).unwrap_err();
    assert!(err.contains("eye-closed-residue"), "expected eye-closed-residue in: {err}");

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn check_catches_inverted_anatomical_layer_order() {
    let dir = temp_dir("check_layer_order");
    let mut model = Model {
        canvas: Canvas {
            width: 100.0,
            height: 100.0,
            origin_x: 0.0,
            origin_y: 0.0,
            pixels_per_unit: 1.0,
        },
        ..Model::default()
    };
    model.parts.push(Part {
        id: "PartAll".into(),
        parent_part: None,
        visible: true,
        enabled: true,
        binding: Binding::default(),
        draw_orders: vec![100.0],
        offscreen: None,
        blend_shapes: Vec::new(),
    });
    // Torso (ord=100) then Neck (ord=120 -> BUG: neck apron paints on top of opaque torso!)
    model.art_meshes.push(quad_mesh(
        "torso_kimono_upper",
        Some(0),
        [20.0, 40.0, 80.0, 90.0],
        [0.05, 0.05, 0.45, 0.45],
        100.0,
    ));
    model.art_meshes.push(quad_mesh(
        "neck",
        Some(0),
        [38.0, 30.0, 62.0, 65.0],
        [0.55, 0.05, 0.95, 0.45],
        120.0,
    ));
    model.art_meshes.push(quad_mesh(
        "face_base",
        Some(0),
        [25.0, 5.0, 75.0, 38.0],
        [0.05, 0.55, 0.45, 0.95],
        130.0,
    ));

    let payload = AomPayload {
        meta: Meta { name: "order_check".into(), tool: "test".into(), ..Meta::default() },
        model,
        textures: vec![serde_bytes::ByteBuf::from(sample_atlas_png())],
        ..AomPayload::default()
    };
    let path = dir.join("order.aom");
    std::fs::write(&path, ayatsuri_format::write(&payload).unwrap()).unwrap();
    let p = path.to_str().unwrap();

    let err = run(&s(&["check", p, "--cpu"])).unwrap_err();
    assert!(
        err.contains("layer-order\tneck-above-torso"),
        "expected layer-order neck-above-torso in: {err}"
    );

    // Fix draw order so neck renders behind torso -> PASS
    run(&s(&["part", p, "order", "neck", "90"])).unwrap();
    let ok = run(&s(&["check", p, "--cpu"])).unwrap();
    assert!(ok.starts_with("PASS\t"), "expected PASS after fixing neck order, got: {ok}");

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn skin_op_creates_glued_chain_and_exports_moc3() {
    let dir = temp_dir("skin_op");
    let model = fixture_aom(&dir);
    let m = model.to_str().unwrap();

    // Subdivide MeshHair so cutting along a 4-point chain produces non-empty pieces
    let patch_path = dir.join("skin_ops.json");
    std::fs::write(
        &patch_path,
        r#"{
          "ops": [
            { "op": "subdivide", "target": "MeshHair", "times": 3 },
            { "op": "create-deformer", "kind": "rotation", "id": "RotHead", "objects": ["MeshFace", "MeshHair"], "pivot": [0.0, 0.0] },
            { "op": "skin", "target": "MeshHair", "path": [[25.0, 15.0], [42.0, 15.0], [58.0, 15.0], [75.0, 15.0]], "range": 30.0, "param_prefix": "ParamHairChain_", "parent": "RotHead" }
          ]
        }"#,
    )
    .unwrap();
    let out_aom = dir.join("skinned.aom");
    let msg = run(&s(&["patch", m, patch_path.to_str().unwrap(), "-o", out_aom.to_str().unwrap()]))
        .unwrap();
    assert!(msg.contains("3 op(s) applied"), "unexpected patch msg: {msg}");

    let params = run(&s(&["list", out_aom.to_str().unwrap(), "params"])).unwrap();
    assert!(params.contains("ParamHairChain_1"));
    assert!(params.contains("ParamHairChain_2"));
    assert!(params.contains("ParamHairChain_3"));

    // Export skinned model to moc3 and reload cleanly
    let moc_dir = dir.join("moc3");
    run(&s(&[
        "export",
        out_aom.to_str().unwrap(),
        moc_dir.to_str().unwrap(),
        "--format",
        "moc3",
        "--version",
        "5.0",
        "--name",
        "skinned",
    ]))
    .unwrap();
    let model3 = moc_dir.join("skinned.model3.json");
    assert!(model3.is_file());
    let info = run(&s(&["info", model3.to_str().unwrap()])).unwrap();
    assert!(info.contains("params=4"), "expected 1 original + 3 skin params: {info}");

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn video_script_switches_part_opacities() {
    let dir = temp_dir("video_parts");
    let model = fixture_aom(&dir);
    let m = model.to_str().unwrap();
    let script = dir.join("parts_timeline.json");
    std::fs::write(
        &script,
        r#"{
          "duration": 0.2,
          "fps": 10,
          "keyframes": [
            { "t": 0.0, "params": { "ParamAngleX": 0.0 }, "parts": { "PartHead": 1.0 } },
            { "t": 0.1, "params": { "ParamAngleX": 10.0 }, "parts": { "PartHead": 0.0 } }
          ]
        }"#,
    )
    .unwrap();
    let frames_dir = dir.join("frames");
    run(&s(&[
        "video",
        m,
        "--script",
        script.to_str().unwrap(),
        "--frames",
        "-o",
        frames_dir.to_str().unwrap(),
        "-w",
        "64",
        "--cpu",
    ]))
    .unwrap();
    let f1 = image::open(frames_dir.join("frame_00001.png")).unwrap().into_rgba8();
    let f2 = image::open(frames_dir.join("frame_00002.png")).unwrap().into_rgba8();
    let solid1 = f1.pixels().filter(|p| p[3] > 200).count();
    let solid2 = f2.pixels().filter(|p| p[3] > 200).count();
    assert!(
        solid1 > solid2,
        "expected PartHead opacity=0 on frame 2 to reduce solid pixels ({solid1} vs {solid2})"
    );

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn check_detects_black_sky_leak_and_neck_chin_ghost() {
    let dir = temp_dir("check_hygiene");
    // Build a 64x64 atlas:
    // - Left half (x=0..32): light pastel pink hair (#F5CFC8) with a pure-black (#000000) sky-leak bar at top!
    // - Right half (x=32..64): warm peach neck skin (#F2CEC2) with a dark horizontal chin line across upper-mid!
    let mut img = image::RgbaImage::new(64, 64);
    for y in 0..64 {
        for x in 0..64 {
            let px = if x < 32 {
                if y < 8 { [0, 0, 0, 255] } else { [245, 207, 200, 255] }
            } else if (16..=19).contains(&y) && (36..60).contains(&x) {
                [65, 40, 40, 255]
            } else {
                [242, 206, 194, 255]
            };
            img.put_pixel(x, y, image::Rgba(px));
        }
    }
    let mut buf = std::io::Cursor::new(Vec::new());
    img.write_to(&mut buf, image::ImageFormat::Png).unwrap();

    let mut model = Model {
        canvas: Canvas {
            width: 120.0,
            height: 120.0,
            origin_x: 0.0,
            origin_y: 0.0,
            pixels_per_unit: 1.0,
        },
        ..Model::default()
    };
    model.parts.push(Part {
        id: "PartAll".into(),
        parent_part: None,
        visible: true,
        enabled: true,
        binding: Binding::default(),
        draw_orders: vec![100.0],
        offscreen: None,
        blend_shapes: Vec::new(),
    });
    model.art_meshes.push(quad_mesh(
        "BackHairMid",
        Some(0),
        [10.0, 10.0, 70.0, 90.0],
        [0.02, 0.02, 0.48, 0.98],
        100.0,
    ));
    model.art_meshes.push(quad_mesh(
        "Neck",
        Some(0),
        [35.0, 50.0, 85.0, 110.0],
        [0.52, 0.02, 0.98, 0.98],
        150.0,
    ));
    model.art_meshes.push(quad_mesh(
        "FaceBase",
        Some(0),
        [25.0, 10.0, 95.0, 70.0],
        [0.52, 0.55, 0.98, 0.98],
        200.0,
    ));

    let payload = AomPayload {
        meta: Meta { name: "HygieneBug".into(), tool: "test".into(), ..Meta::default() },
        model,
        textures: vec![serde_bytes::ByteBuf::from(buf.into_inner())],
        display: Some(DisplayInfo {
            part_names: vec!["All".into()],
            mesh_names: vec!["BackHairMid".into(), "Neck".into(), "FaceBase".into()],
            ..DisplayInfo::default()
        }),
        ..AomPayload::default()
    };
    let path = dir.join("hygiene_bug.aom");
    std::fs::write(&path, ayatsuri_format::write(&payload).unwrap()).unwrap();

    let out = run(&s(&["check", path.to_str().unwrap(), "--cpu", "--json"])).unwrap_err();
    let j: Value = serde_json::from_str(&out).unwrap();
    let codes: Vec<&str> =
        j["findings"].as_array().unwrap().iter().filter_map(|f| f["code"].as_str()).collect();
    assert!(codes.contains(&"black-sky-leak"), "expected black-sky-leak, got {codes:?}");
    assert!(codes.contains(&"neck-chin-ghost"), "expected neck-chin-ghost, got {codes:?}");

    let _ = std::fs::remove_dir_all(&dir);
}
