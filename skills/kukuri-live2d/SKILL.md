---
name: kukuri-live2d
description: End-to-end high-quality Live2D model creation pipeline using kukuri_2d and kukuri-pipe. Supports two input routes: Route A (separated PSD / layer PNGs) and Route B (single PNG faithful vector reconstruction via VTracer 4-stage pipeline), followed by automated cleaning, Hiyori-Pro-grade 2.5D rigging with Cubism skinning physics, strict mechanical quality gates, self-repair, and 60fps showcase + VTube Studio (.moc3/.cmo3) export.
---

# `kukuri-live2d` — High-Quality Live2D Production Workflow

Use this skill whenever the user wants to create, rig, verify, or animate a Live2D model from either a **PSD** (Route A) or a **single PNG illustration** (Route B).

## Tool Paths
- Rust CLI binary: `kukuri_2d/target/release/kukuri.exe` (build with `cargo build --release -p kukuri-cli` if missing)
- Python pipeline (`uv`): `uv run --project kukuri_2d/pipeline kukuri-pipe <command>`

## Input Routing (Strictly 2 Routes)

### Route A: Separated PSD (or Layer PNG Directory)
1. Audit layer completeness and anatomical overlap margins before rigging:
   ```sh
   uv run --project kukuri_2d/pipeline kukuri-pipe audit-layers <input.psd|layers_dir>
   ```
2. Run the full clean → auto-rig → self-repair → showcase & `.moc3`/`.cmo3` pipeline:
   ```sh
   uv run --project kukuri_2d/pipeline kukuri-pipe build <input.psd|layers_dir> -o <out_dir> --name <stem>
   ```

### Route B: Single PNG → Faithful Vector Reconstruction (4-Stage Pipeline)
Never rely on lossy image-AI redraws that drift colors or lineart. Follow the deterministic 4-stage vector workflow:
1. **Stage 1–3 (Preprocess → VTracer → Optional SVGO → Canonical SVG Layers)**:
   ```sh
   uv run --project kukuri_2d/pipeline kukuri-pipe vector-init <source.png> -o <work_dir> \
     --hierarchical cutout --filter-speckle 6 --color-precision 6 --gradient-step 16 --simplify 1.5
   ```
   - Prints only a compact JSON summary (`engine`, `svg_bytes`, `path_count`, `color_count`, `fidelity.ssim`, `fidelity.psnr_db`, `fidelity.preview_png`, `fidelity.compare_png`).
   - Inspect `compare_vector_vs_ref.png` (single compact image). If tiny eye highlights are missing or thin hair edges have gaps, re-run `vector-init` with tuned `--filter-speckle 2..4 --color-precision 7 --gradient-step 10`.
   - **Optional Heavy VLM-to-SVG Fallback**: If an illustration requires semantic occlusion reasoning (e.g., Unlimited-SVG / InternSVG), run that model via **WSL Google Colab CLI** (`wsl` + Colab), not local GPU, and save the resulting SVGs into `<work_dir>/layers_svg/`.
2. **Stage 4 (Refine Layer SVGs → Rasterize → Fidelity Check → Audit)**:
   - Ensure under-layers extend cleanly behind overlaps (`neck` tucked behind `torso`/`collar`, `face_base` solid behind eyes/mouth, `hair_back_main` solid behind shoulders).
   - Rasterize & score fidelity against the original PNG:
     ```sh
     uv run --project kukuri_2d/pipeline kukuri-pipe vector-build <work_dir> --ref <source.png>
     uv run --project kukuri_2d/pipeline kukuri-pipe audit-layers <work_dir>/layers_png
     ```
3. Feed `<work_dir>/layers_png` into Route A's `kukuri-pipe build`:
   ```sh
   uv run --project kukuri_2d/pipeline kukuri-pipe build <work_dir>/layers_png -o <out_dir> --name <stem>
   ```

## Mandatory Quality Gate & Motion-Test Repair Loop

1. Always verify with **zero-vision-token mechanical gates first**:
   ```sh
   kukuri check <stem>_rigged.aom --strict --sheet face_verify.png
   ```
   Checks enforced automatically:
   - Eye/mouth shared-curve alignment, closed leaks, double-lines, under-eye blush residue, wrong-direction lashes
   - Anatomical z-order (`neck` behind `torso`, `sclera` behind lashes, etc.)
   - `draw-order-flicker` (multi-axis draw-order stability)
   - `physics-stability` (90-frame impulse NaN / Nyquist oscillation test)
   - `joint-detach` & `motion-seam-gap` (core silhouette interior transparent tear detection across extreme poses)
2. `kukuri-pipe build` automatically loops up to 3 repair iterations (scrubbing residue, tucking sclera, damping unstable physics, tightening parallax).
3. Only after `kukuri check --strict` returns `PASS`, inspect **at most 2 images**:
   - `face_verify.png` (blink / smile / mouth contour alignment)
   - `preview_video_strip.png` (12 frames across Face Close-up → Head Orbit → Expressions → Full-Body)
4. If the motion strip reveals any remaining seam gap or visual artifact, fix the exact source SVG/layer or rig parameter and re-run `kukuri-pipe build`.

## Deliverables
- `<out_dir>/<stem>_rigged.aom` (editable Kukuri/Ayatsuri project)
- `<out_dir>/export_moc3/<stem>.model3.json` (Cubism 5.0 VTube Studio ready bundle with `.physics3.json`)
- `<out_dir>/<stem>.cmo3` (Live2D Cubism Editor project)
- `<out_dir>/<stem>_showcase.mp4` (60fps 4-part showcase) & `<stem>_showcase.gif`
