# `kukuri` — Agent-Friendly Headless CLI

`kukuri` (`apps/kukuri-cli`) is a minimal, token-efficient headless CLI for inspecting, screenshotting, and editing 2D puppet models (`.aom`, `.moc3`/`.model3.json`, `.cmo3`, `.psd`/`.kra`/`.clip`, `.png`/`.jpg`) without launching the GUI editor.

Designed to keep AI agent context clean:
- **7 top-level commands** and a **12-line `--help`**.
- **Capped, single-line TSV output** by default (`--limit 80`, `--part`, `--search`, `--tree`) with optional `--json`.
- **Single-call batch edits** (`kukuri patch`) to apply many part/rig operations in one pass.
- **GPU offscreen screenshots** (`ayatsuri-render` + MSAA) with automatic multi-threaded CPU fallback, **isolated `--part`/`--mesh` + `--crop`**, and **multi-pose contact sheets (`--poses` + `--grid`)** so agents can inspect multiple poses in one image.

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

# 3. Part & mesh editing (saves .aom in place, or pass -o out.aom)
kukuri part model.aom create PartAcc --name "Accessory" --parent PartHead
kukuri part model.aom move MeshRibbon --to PartAcc
kukuri part model.aom hide PartGlasses
kukuri part model.aom opacity MeshBlush 0.6 --param ParamBlush=1
kukuri part model.aom order MeshHair +20
kukuri part model.aom mask MeshIris --set MeshEyeWhite

# 4. Rigging
kukuri rig model.aom add-param ParamTilt --min -30 --default 0 --max 30
kukuri rig model.aom add-deformer rotation RotHead --objects MeshFace,MeshHair
kukuri rig model.aom add-keys RotHead ParamAngleX --keys -30,0,30
kukuri rig model.aom rotate RotHead --deg 15 --param ParamAngleX=30

# 5. Batch JSON patch (file or stdin '-')
kukuri patch model.aom ops.json -o edited.aom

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
    { "op": "create-deformer", "kind": "rotation", "id": "RotHead", "objects": ["MeshFace"] },
    { "op": "add-keys", "target": "RotHead", "param": "ParamAngleX", "keys": [-30, 0, 30] },
    { "op": "rotate", "target": "RotHead", "deg": 12.0, "params": { "ParamAngleX": 30 } }
  ]
}
```
