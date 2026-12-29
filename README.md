<div align="center">

# 括り2D · kukuri_2d

**An AI-agent-friendly headless CLI & rigging fork of [Ayatsuri2D](https://github.com/Ayatsuri2D/ayatsuri_2d).**<br>
Inspect, rig, validate, render screenshots & videos, and export Live2D-compatible models (`.aom`, `.moc3`, `.cmo3`) from the command line without bloating agent context — alongside the full open-source 2D puppet editor.

[![License: GPL-3.0](https://img.shields.io/badge/license-GPL--3.0-blue)](LICENSING.md)
[![Fork of Ayatsuri2D](https://img.shields.io/badge/fork%20of-Ayatsuri2D-e85d8a)](https://github.com/Ayatsuri2D/ayatsuri_2d)
![moc3](https://img.shields.io/badge/moc3-3.0%20to%205.3-brightgreen)
[![Rust](https://img.shields.io/badge/Rust-2024-orange?logo=rust&logoColor=white)](https://www.rust-lang.org/)

[Why kukuri_2d?](#why-kukuri_2d) · [`kukuri` CLI](#kukuri-cli) · [Quick Start](#quick-start) · [Quality Gate](#automated-quality-gate-kukuri-check) · [Editor & Runtime](#ayatsuri2d-editor--runtime) · [Docs](#documentation) · [Licensing](#upstream--licensing)

</div>

---

## Why `kukuri_2d`?

`kukuri_2d` is forked from [**Ayatsuri2D**](https://github.com/Ayatsuri2D/ayatsuri_2d) to add a first-class, **headless CLI (`kukuri`)** tailored for AI coding agents and automated rigging pipelines:

- **Token-efficient by design**: 9 focused commands, compact `--help`, and capped single-line TSV output (`--limit`, `--part`, `--search`, `--tree`) with optional `--json` — keeping agent context windows clean.
- **Zero-vision-token quality gate (`kukuri check`)**: mechanically catches misaligned eyelids/mouth contours, closed-eye/mouth leaks, unsubdivided warp quads, missing clipping masks, NaN deformers, and missing hair physics in `<1s` **before** spending vision tokens on screenshots or video renders.
- **Precision batch rigging (`kukuri patch`)**: apply entire rig specs in one pass — mesh subdivision, exact rotation pivots, exact warp deformer bounds and absolute control-point coordinates, keyforms, opacity/order/masking, and Live2D `.physics3.json` pendulums.
- **Headless GPU rendering (`kukuri shot` & `kukuri video`)**: offscreen GPU MSAA rendering (`ayatsuri-render`) with automatic multi-threaded CPU fallback. Generate isolated `--part`/`--mesh` crops, multi-pose `--poses`/`--grid` contact sheets, and `.mp4`/`.webm`/`.mov`/`.gif`/PNG-sequence videos with real physics stepping and audio.
- **Full ecosystem compatibility**: reads `.aom`, `.moc3`/`.model3.json` (3.0–5.3), `.cmo3`, `.psd`, `.kra`, `.clip`, `.png`/`.jpg`; exports `.aom`, VTube Studio–ready `.moc3` bundles, and `.cmo3` projects.

## `kukuri` CLI

| Command | Purpose |
|---|---|
| `kukuri info` | Compact model summary (parts, meshes, deformers, parameters, physics, canvas size) |
| `kukuri list` | Filtered single-line TSV/JSON listing of `parts`, `meshes`, `params`, `deformers`, `anims`, `expressions` (`--tree`, `--part`, `--search`, `--limit`) |
| `kukuri check` | Zero-vision-token rig & contour alignment validator (`--strict`, optional 1-shot auto-cropped face `--sheet OUT.png`) |
| `kukuri shot` | Headless PNG/JPEG screenshots: full model, isolated `--part`/`--mesh` + `--crop`, custom `--param`, or multi-pose `--poses`/`--grid` contact sheets |
| `kukuri video` | Headless `.mp4`/`.webm`/`.mov`/`.gif`/PNG-sequence rendering with `--script` JSON timelines (including animated `camera` zoom/pan), `--bg-image`, `--poses`, embedded `--anim`, `.motion3.json`, `--audio`, and live `.physics3.json` simulation |
| `kukuri part` | Create/rename/move/hide/show parts & meshes, set opacity (base or keyed), draw order, and clipping masks |
| `kukuri rig` | Add parameters, subdivide meshes, create rotation/warp deformers (`--pivot`, `--bounds`), add keyforms, deform warps, rotate deformers, and attach `.physics3.json` |
| `kukuri patch` | Apply a batch JSON array (file or stdin `-`) of part, rig, exact warp-coordinate, and physics operations in a single call |
| `kukuri export` | Convert between `.psd`/`.kra`/`.clip`, `.aom`, `.moc3` bundle (`--version 3.0..5.3`), and `.cmo3` |

See [`docs/cli.md`](docs/cli.md) for the complete command reference & JSON patch schema, and [`AGENTS.md`](AGENTS.md) for the recommended low-token agent rigging workflow.

## Quick Start

### Build from source

Requires a recent stable [Rust](https://rustup.rs) toolchain (and `ffmpeg` on `PATH` if exporting MP4/WebM/MOV via `kukuri video`; GIF and PNG frames need no external tools).

```sh
git clone https://github.com/Hana1015/kukuri_2d.git
cd kukuri_2d

# Build the headless agent CLI
cargo build --release -p kukuri-cli
# Binary: target/release/kukuri (or target/release/kukuri.exe on Windows)

# Run CLI unit tests
cargo test -p kukuri-cli
```

### Example agent workflow

```sh
# 1. Convert layered artwork (.psd / .kra / .clip) into an .aom model
kukuri export character.psd character.aom

# 2. Inspect parts & meshes with compact TSV output
kukuri info character.aom
kukuri list character.aom meshes --limit 40

# 3. Apply full rig + exact eye/mouth warp curves + .physics3.json in one pass
kukuri patch character.aom rig_ops.json -o character_rigged.aom

# 4. Run zero-vision-token quality gate and render 1 auto-cropped face sheet
kukuri check character_rigged.aom --strict --sheet face_verify.png

# 5. Render a multi-pose contact sheet and a physics-driven showcase video / GIF
kukuri shot character_rigged.aom -o poses.png -w 1024 \
  --poses "default;ParamAngleX=-25;ParamAngleX=25;ParamEyeLOpen=0,ParamEyeROpen=0" --grid 2
kukuri video character_rigged.aom -o showcase.mp4 -w 720 --fps 30 --script timeline.json

# 6. Export a VTube Studio–ready moc3 bundle (and optional Cubism .cmo3)
kukuri export character_rigged.aom dist/vts_model --format moc3 --version 5.0
kukuri export character_rigged.aom dist/character.cmo3
```

## Automated Quality Gate (`kukuri check`)

When AI agents rig eyes and mouths from layered artwork, independent squash factors often leave visible sclera/mouth-cavity leaks or detached eyelid/lip lines across blink and speech frames. `kukuri check` evaluates the actual deformed mesh geometry across intermediate blink/speech keyframes (`0.0`, `0.25`, `0.5`, `0.75`, `1.0`) and flags issues in plain text:

- `eye-closed-leak` / `mouth-closed-leak` — sclera or mouth cavity remains visible at `open = 0.0`
- `eye-closed-double-line` / `mouth-closed-double-line` / `eye-closed-residue` — lower lash/lip left behind visibly (`alpha >= 25`) below the upper line while closed, or dark under-eye lash residue baked into `cheek_blush`/`face_base`
- `eye-lower-lash-wrong-dir` / `eye-upper-lash-wrong-dir` / `eye-lash-not-closing` — inverted-sign lower lash drifting downward instead of upward when closing, or static eyelids when only sclera fades
- `eye-upper-leak` / `eye-lower-leak` / `eye-line-gap` & `mouth-*` — sclera/cavity protruding past or separating from lash/lip contours at intermediate frames
- `joint-detach` — coupled anatomical meshes (`neck-face`, `neck-torso`, `torso-obi`, `obi-skirt`, `side-hair-R/L`) detaching into a gap at extreme poses
- `low-subdiv` — unsubdivided quad meshes (`< 9` vertices) inside curved warp deformers
- `missing-clip` — unclipped iris, eye highlight, or tongue meshes
- `nan-deformer` / `no-physics` — invalid deformer coordinates or hair/wisteria/sleeve sway parameters without `.physics3.json`

Use `--strict` to exit non-zero on warnings as well as errors, and `--sheet OUT.png` to generate a single auto-cropped 2x3 face contact sheet only after all geometric checks pass. Detailed rigging rules live in [`AGENTS.md`](AGENTS.md).

## Ayatsuri2D Editor & Runtime

`kukuri_2d` retains the full upstream **Ayatsuri2D** GUI editor, safe runtime, and C ABI:

- **GUI Editor**: mesh editing, auto-mesh, glue, clipping masks, warp & rotation deformers, blend shapes, bones (experimental), live pendulum physics, animation timeline with audio mixer, expressions, and Cubism External Application Integration API.
- **Safe & predictable runtime**: bounds-checked `.moc3` loader (`openmoc3`), zero-allocation frame evaluation, and embeddable C ABI (`ayatsuri-capi`) with Unity & Godot bindings in [`sdk/`](sdk).
- **Prebuilt GUI installers**: for official Ayatsuri2D desktop releases, website, and community support, see the upstream [**Ayatsuri2D releases**](https://github.com/Ayatsuri2D/ayatsuri_2d/releases) and [**ayatsuri-2d.org**](https://ayatsuri-2d.org).

```sh
# Build & run the GUI editor from this repo
cargo run --release -p ayatsuri-launcher   # launcher + editor
cargo run --release -p ayatsuri            # editor directly
cargo xtask ci                             # full workspace checks
```

<details>
<summary><b>Project layout</b></summary>

```
apps/kukuri-cli                       headless agent CLI (`kukuri` binary)
apps/ayatsuri                         GUI editor application
apps/ayatsuri-launcher                GUI launcher and splash
crates/format       ayatsuri-format   model types and the .aom format
crates/core         ayatsuri-core     deformation, physics, masking, animation,
                                      draw order, editing; no I/O, no renderer
crates/import       ayatsuri-import   moc3, model3/physics3/motion3/exp3 JSON,
                                      PSD, Krita, Clip Studio and cmo3 in;
                                      moc3 and cmo3 out
crates/openmoc3     openmoc3          standalone safe reader for .moc3 files
crates/render       ayatsuri-render   GPU offscreen & realtime renderer
crates/editor       ayatsuri-editor   editor panels, canvas, windows, API
crates/capi         ayatsuri-capi     C ABI: ayatsuri.h, shared and static libs
packaging/                            Windows, macOS and Linux packages
xtask                                 cargo xtask ci | layers | credits | capi
```

</details>

## Documentation

| Document | Contents |
|---|---|
| [`docs/cli.md`](docs/cli.md) | `kukuri` headless CLI reference, examples, and JSON patch format |
| [`AGENTS.md`](AGENTS.md) | Agent rigging rules & low-token `kukuri check` workflow |
| [`docs/goals.md`](docs/goals.md) | Safety and performance guarantees |
| [`docs/architecture.md`](docs/architecture.md) | Crate layout and layer rules |
| [`docs/format.md`](docs/format.md) | Model format and `.moc3` compatibility |
| [`docs/aom-format.md`](docs/aom-format.md) | Normative `.aom` file format specification |
| [`docs/physics.md`](docs/physics.md) | Pendulum physics specification |
| [`docs/integration.md`](docs/integration.md) | Runtime embedding and integration API |
| [`docs/provenance.md`](docs/provenance.md) | Clean-room provenance statement |

## Upstream & Licensing

`kukuri_2d` is a fork of [**Ayatsuri2D**](https://github.com/Ayatsuri2D/ayatsuri_2d) and preserves its licensing structure (see [`LICENSING.md`](LICENSING.md)):

- **Repository / GUI Editor / `kukuri-cli`**: **GPL-3.0** ([`LICENSE`](LICENSE))
- **Runtime (`ayatsuri-core`, `ayatsuri-format`, `ayatsuri-import`) & `openmoc3`**: **MIT**
- **C ABI (`ayatsuri-capi`)**: **Apache-2.0**

### Artwork & Provenance

Sample screenshots in `docs/media/` contain artwork by **PuruPuru_San** and **マパ\*MAPA** ([pixiv ID 99163365](https://www.pixiv.net/users/99163365)), used in upstream Ayatsuri2D with permission; the artwork remains theirs and is not covered by this repository's licenses.

No Live2D software has been installed, disassembled, or decompiled, and no Live2D SDK source has been read or ported. See [`docs/provenance.md`](docs/provenance.md).

---

<sub>`kukuri_2d` is forked from **Ayatsuri2D** and maintained independently. Neither `kukuri_2d` nor Ayatsuri2D is affiliated with, endorsed by, or sponsored by Live2D Inc. Live2D and Cubism are trademarks of Live2D Inc., named only to describe file format compatibility.</sub>
