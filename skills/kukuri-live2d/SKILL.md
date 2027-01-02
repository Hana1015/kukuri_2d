---
name: kukuri-live2d
description: End-to-end high-quality Live2D model creation pipeline using kukuri_2d and kukuri-pipe. Supports two input routes — Route A (PSD) and Route B (single PNG -> AI occluded under-layer generation + VTracer SVG path-level assist -> PSD) — where AI-driven visual authoring, bespoke rigging, and iterative zoomed QA defect fixing are MANDATORY in both routes.
---

# `kukuri-live2d` — High-Quality Live2D Production Workflow

Use this skill whenever creating, rigging, verifying, or animating a Live2D model from either a **PSD** (Route A) or a **single PNG illustration** (Route B).

> **Golden Principle — Machines Assist, Never Replace Visual Authoring**:
> Mechanical splitting alone (polygon masks, RGB thresholds, difference-matting, or heuristic SVG rules) **cannot conjure artwork hidden behind moving parts** and inevitably creates **jagged hair cutouts ("ギザギザ"), tiny color-threshold pinholes ("細かい穴"), and unnatural garment cuts**!
> - **All Major Moving Hair & Garment Layers MUST Be Visually Authored**: Either by a human illustrator (Route A PSD) OR **Image-Generation AI / Layer-Decomposition Models** (Route B: Nano Banana / `image-generator` or open-source layer-decomposition models such as Qwen-Image-Layered / LayerDiffuse via WSL Google Colab CLI) — generating clean, complete, un-occluded isolated layers for **every** major moving part (`FrontBangs`, `SideHair`, `BackHair`, `FaceBase`, `Neck+Torso`, `Capelet/Jacket`, `Arms`, `Skirt`, `Legs`).
> - **Mechanical Tools (`kukuri_2d` / `kukuri-pipe`) Serve Strictly as Precision Assistants**:
>   - `align-underlayer`: border-connected studio-white cutout with **zero-erosion exact closed-form white-matte inverse** (`C_obs = a * C_ink + (1 - a) * 255`, preserving 100% of thin 1.2–2px dark anime outlines!) + optional pre-alpha enclosed hair-loop pocket matting (`--punch-pockets-below-y`, `246/8` pure-white threshold preserving silver highlights!) + **10px Live2D Cubism RGB texture dilation** (`defringe_white_matte`, preventing GPU bilinear white-halo bleeding "白線") + universal `--region auto` multi-scale RGB `TM_SQDIFF` + sub-pixel ECC registration (full-precision smooth raster by default so VTracer never introduces pointillism "点描")!
>   - `kukuri patch`: deterministic mesh subdivision, deformer hierarchy, skinning, shared-curve eye/mouth locks, damped physics
>   - `kukuri check --strict` & `kukuri-pipe qa-sheets`: zero-vision-token mechanical gates + high-res zoomed QA sheets against contrasting sky `#d8ecff`!

## Tool Paths
- Rust CLI binary: `kukuri_2d/target/release/kukuri.exe` (build with `cargo build --release -p kukuri-cli` if missing)
- Python toolkit (`uv`): `uv run --project kukuri_2d/pipeline kukuri-pipe <command>`

## Input Routing (Unified Convergence at PSD)

```text
Route A:                                                                         PSD ─▶ AI Layer Review/Fix ─▶ AI Rigging ─▶ kukuri check --strict ─▶ QA Sheets Loop ─▶ Live2D (.aom/.moc3/.cmo3/.mp4)
                                                                                  ▲
Route B: PNG ─▶ Image-Gen AI Under-Layers (align-underlayer) + VTracer svg-split ─┘
```

### Route B: Single PNG Input → AI Isolated Per-Part Layers → Layered PSD
1. **Generate Clean Isolated Per-Part Layers with Image-Generation AI (Mandatory for Zero-Jagged, Gap-Free Motion)**:
   - Use an image-editing AI (built-in `image-generator` / Nano Banana, or open-source layer-decomposition/inpainting models via **WSL Google Colab CLI**) on pure flat `#FFFFFF` white background preserving exact original framing, scale, and pixel coordinates:
     - **Head & Hair**: `FaceBase` (eyes/mouth/nose/bangs cleanly removed, intact jawline), `FrontHair` (isolated bangs + cheek-framing side locks on white), `BackHair` (continuous back hair behind head/neck/shoulders).
     - **Body & Outfit**: Separate isolated un-occluded layers for every independently moving garment (`Capelet/Jacket`, `Torso/Blouse`, `Skirt`, `Arms` extended cleanly into shoulders, `Legs` extending cleanly above skirt hem, plus chin-free `Neck`).
   - Cut out, align, and apply 10px RGB texture dilation cleanly via `--region auto` (passing `--punch-pockets-below-y <Y>` on `FrontHair` when lower side-hair loops enclose studio-white pockets):
     ```sh
     uv run --project kukuri_2d/pipeline kukuri-pipe align-underlayer <ai_fronthair.jpg> --ref <source.png> -o ai_fronthair_aligned.png --region auto --punch-pockets-below-y 245
     uv run --project kukuri_2d/pipeline kukuri-pipe align-underlayer <ai_capelet.jpg>   --ref <source.png> -o ai_capelet_aligned.png   --region auto
     uv run --project kukuri_2d/pipeline kukuri-pipe align-underlayer <ai_torso.jpg>     --ref <source.png> -o ai_torso_aligned.png     --region auto
     uv run --project kukuri_2d/pipeline kukuri-pipe align-underlayer <ai_skirt.jpg>     --ref <source.png> -o ai_skirt_aligned.png     --region auto
     uv run --project kukuri_2d/pipeline kukuri-pipe align-underlayer <ai_arms.jpg>      --ref <source.png> -o ai_arms_aligned.png      --region auto
     uv run --project kukuri_2d/pipeline kukuri-pipe align-underlayer <ai_legs.jpg>      --ref <source.png> -o ai_legs_aligned.png      --region auto
     ```
2. **Optional VTracer v1.1 SVG Export** (`--svg-out`, keeping `rasterize_svg=False` so smooth anime gradients are never posterized into pointillism).
3. **Assemble Canonical Layered PSD + `landmarks.json`** (combining AI isolated layers + unified multi-column wave-warped `FrontBangs` + shared-curve contour-locked eyes & mouth), then **converge directly into Route A**!

### Route A: PSD Input (AI Layer Review/Fix → AI Rigging → Quality Gate → Zoomed QA Loop)
1. Inspect the PSD layers (names, visual contents, z-order, overlaps) and run pre-audit:
   ```sh
   uv run --project kukuri_2d/pipeline kukuri-pipe audit-layers <input.psd>
   ```
2. **Ignore Original Flat Boundaries (従来の境界は無視せよ)**:
   - `Neck` must have ZERO baked chin outline and tuck behind both `FaceBase` and `BodyTorso`.
   - `BackHair` / `Twintails` / `SideHair` must stay unbroken (never cut mid-strand or hard-clipped into horizontal shelves).
   - Moving hands/wrists must sit cleanly inside/over an AI-completed outfit with continuous forearm/cuff joints.
   - Anchor bottom torso (`WarpTorsoFloor`) below the viewport floor during `BodyAngleZ` / `Breath` sway so no background wedge opens at the bottom edge.
3. **Mandatory AI Rigging Design**:
   - Keep continuous regions under C1-continuous parents; lock skinned/warped hair roots to the matching 2.5D head parallax warp; build shared-curve exact eye/mouth warps; attach damped `.physics3.json` via `kukuri patch`.

## Mandatory Quality Gate & Zoomed QA Defect Loop (Both Routes)

1. **Zero-Vision-Token Mechanical Gate First**:
   ```sh
   kukuri check <stem>_rigged.aom --strict --sheet face_verify.png
   ```
   Must pass `errors=0, warnings=0` across:
   - Eye/mouth shared-curve alignment, closed leaks, double-lines, under-eye residue, wrong-direction lashes
   - Anatomical `layer-order`, `joint-detach`, `motion-seam-gap`
   - Layer hygiene `black-sky-leak` (opaque `#000000` sky leaks on light layers) & `neck-chin-ghost` (baked chin outline on `Neck`)
   - `draw-order-flicker`, `physics-stability`, `missing-clip`, `low-subdiv`, `nan-deformer`, `no-physics`
2. **Zoomed Multi-Zone QA Sheet Loop (Mandatory)**:
   ```sh
   uv run --project kukuri_2d/pipeline kukuri-pipe qa-sheets <stem>_rigged.aom -o qa --mp4 <stem>_showcase.mp4
   ```
   Inspect `debug_layers_isolated.png`, `face_verify.png`, `qa/qa_chin_neck.png`, `qa/qa_hair_sway.png`, `qa/qa_hand_body.png`, and `qa/qa_video_24frames.png` (rendered on contrasting sky `#d8ecff` so every gap, white pocket, black leak, or seam pops immediately). Fix every visible defect and repeat until clean!
3. **Final Deliverables**:
   - `<stem>_rigged.aom`, `export_moc3/<stem>.model3.json` (Cubism 5.0 VTube Studio ready), `<stem>.cmo3`, `<stem>_showcase.mp4` (60fps), `<stem>_showcase.gif`.
