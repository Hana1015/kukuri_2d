# `kukuri` — Agent-Friendly Headless CLI

`kukuri` (`apps/kukuri-cli`) is a minimal, token-efficient headless CLI for inspecting, screenshotting, and editing 2D puppet models (`.aom`, `.moc3`/`.model3.json`, `.cmo3`, `.psd`/`.kra`/`.clip`, `.png`/`.jpg`) without launching the GUI editor.

Designed to keep AI agent context clean:
- **9 top-level commands** and a compact `--help`.
- **Capped, single-line TSV output** by default (`--limit 80`, `--part`, `--search`, `--tree`) with optional `--json`.
- **Zero-vision-token quality gate (`kukuri check`)** that detects eyelid/lip contour mismatches, closed sclera/cavity leaks, unsubdivided warp quads, unclipped irises/tongues, and missing hair physics before rendering videos — plus optional `--sheet OUT.png` for a single auto-cropped face alignment check.
- **Single-call batch edits** (`kukuri patch`) to apply many part/rig operations in one pass.
- **GPU offscreen screenshots & video/GIF** (`ayatsuri-render` + MSAA) with automatic multi-threaded CPU fallback, **isolated `--part`/`--mesh` + `--crop`**, **multi-pose contact sheets (`--poses` + `--grid`)**, and **headless `.mp4`/`.webm`/`.mov`/`.gif`/PNG-sequence rendering** (`kukuri video`).

## Build

```sh
cargo build --release -p kukuri-cli
# Binary: target/release/kukuri (or target/release/kukuri.exe)
```

## Quick Examples

```sh
# 1. Compact summary & filtered inspection
kukuri info model.aom
kukuri list model.aom parts --tree
kukuri list model.aom meshes --part PartHead --limit 40
kukuri list model.aom params --search Angle

# 2. Screenshots: full, isolated cropped part, or multi-pose contact sheet
kukuri shot model.aom -o full.png -w 512 --bg white
kukuri shot model.aom -o head.png -w 512 --part PartHead --crop
kukuri shot model.aom -o poses.png -w 1024 \
  --poses "default;ParamAngleX=-30;ParamAngleX=30;ParamEyeLOpen=0,ParamEyeROpen=0" --grid 2

# 2b. Video / GIF: auto showcase, inline poses, JSON keyframe script, or embedded anim
kukuri video model.aom -o demo.mp4 -w 640 --fps 30 --duration 3.0
kukuri video model.aom -o demo.gif -w 480 --fps 20 \
  --poses "default;ParamAngleZ=20,ParamEyeLOpen=0;ParamAngleX=-25;default" --duration 3.0
kukuri video model.aom -o clip.webm --script timeline.json --bg transparent
kukuri video model.aom -o showcase.mp4 --script timeline.json --bg-image backdrop.png
kukuri video model.aom -o idle.mp4 --anim Idle --audio voice.wav

# 3. Part & mesh editing (saves .aom in place, or pass -o out.aom)
kukuri part model.aom create PartAcc --name "Accessory" --parent PartHead
kukuri part model.aom move MeshRibbon --to PartAcc
kukuri part model.aom hide PartGlasses
kukuri part model.aom opacity MeshBlush 0.6 --param ParamBlush=1
kukuri part model.aom order MeshHair +20
kukuri part model.aom mask MeshIris --set MeshEyeWhite

# 4. Rigging (deformers, mesh subdivision, exact warp grids, physics)
kukuri rig model.aom add-param ParamTilt --min -30 --default 0 --max 30
kukuri rig model.aom subdivide EyeWhiteL --times 3
kukuri rig model.aom add-deformer warp WarpEyeL --objects EyeWhiteL --rows 4 --cols 8 --bounds -0.1,-0.1,0.1,0.1
kukuri rig model.aom add-keys WarpEyeL ParamEyeLOpen --keys 0,0.5,1
kukuri rig model.aom deform-warp WarpEyeL --sy 0.02 --py 0.72 --param ParamEyeLOpen=0
kukuri rig model.aom add-deformer rotation RotHead --objects MeshFace,MeshHair --pivot 0.0,0.02
kukuri rig model.aom add-keys RotHead ParamAngleX --keys -30,0,30
kukuri rig model.aom rotate RotHead --deg 15 --param ParamAngleX=30
kukuri rig model.aom set-physics physics.physics3.json

# 5. Batch JSON patch (file or stdin '-')
kukuri patch model.aom ops.json -o edited.aom

# 5b. Automated rig & eyelid/mouth alignment quality gate (run BEFORE rendering video!)
kukuri check model.aom --strict
kukuri check model.aom --strict --sheet face_verify.png

# 6. Convert / export (.aom, .moc3 bundle, .cmo3)
kukuri export artwork.psd model.aom
kukuri export model.aom dist/vts_model --format moc3 --version 5.0
kukuri export model.aom project.cmo3
```

## Batch Patch Format (`kukuri patch`)

Accepts either a top-level JSON array `[...]` or `{ "ops": [...] }`:

```json
{
  "ops": [
    { "op": "create-part", "id": "PartExtra", "name": "Extra", "parent": "PartHead" },
    { "op": "move-part", "target": "MeshRibbon", "to": "PartExtra" },
    { "op": "hide", "target": "PartGlasses" },
    { "op": "set-opacity", "target": "MeshBlush", "opacity": 0.7 },
    { "op": "set-order", "target": "MeshHair", "delta": 10 },
    { "op": "create-deformer", "kind": "rotation", "id": "RotHead", "objects": ["MeshFace"], "pivot": [0.0, 0.02] },
    { "op": "create-deformer", "kind": "warp", "id": "WarpEyeL", "objects": ["EyeWhiteL"], "rows": 4, "cols": 8, "bounds": [-0.1, -0.1, 0.1, 0.1] },
    { "op": "add-keys", "target": "RotHead", "param": "ParamAngleX", "keys": [-30, 0, 30] },
    { "op": "rotate", "target": "RotHead", "deg": 12.0, "params": { "ParamAngleX": 30 } },
    { "op": "deform-warp", "target": "WarpEyeL", "points": [{ "row": 0, "col": 0, "x": -0.1, "y": -0.05 }], "params": { "ParamEyeLOpen": 0 } },
    { "op": "set-physics", "file": "physics.physics3.json" }
  ]
}
```
