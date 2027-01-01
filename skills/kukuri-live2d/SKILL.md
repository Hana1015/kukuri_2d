---
name: kukuri-live2d
description: End-to-end high-quality Live2D model creation pipeline using kukuri_2d and kukuri-pipe. Supports two input routes — Route A (PSD) and Route B (single PNG -> AI occluded under-layer generation + VTracer SVG path-level assist -> PSD) — where AI-driven visual authoring, bespoke rigging, and iterative zoomed QA defect fixing are MANDATORY in both routes.
---

# `kukuri-live2d` — High-Quality Live2D Production Workflow

Use this skill whenever creating, rigging, verifying, or animating a Live2D model from either a **PSD** (Route A) or a **single PNG illustration** (Route B).

> **Golden Principle — Machines Assist, Never Replace Visual Authoring**:
> Mechanical splitting alone (polygon masks, RGB thresholds, or heuristic SVG rules) **cannot conjure artwork hidden behind moving parts** (behind bangs, side hair, raised hands, face/chin, or twintail roots) and inevitably creates seam gaps or color bleed.
> - **Visual Layer Authoring & Occluded Under-Layers**: Performed by a human illustrator (Route A PSD) OR **Image-Generation AI** (Route B: Nano Banana / `image-generator` or WSL Google Colab CLI inpainting/layer-decomposition) to paint clean occluded under-layers (`Body+Neck` with hands/hair removed, continuous `BackHair` strands behind neck/shoulders, spotless blank `FaceBase` + hair roots).
> - **Mechanical Tools (`kukuri_2d` / `kukuri-pipe`) Serve Strictly as Precision Assistants**:
>   - `align-underlayer`: border-connected white-bg cutout + enclosed white-pocket punching + sub-pixel ECC alignment + optional VTracer vectorization
>   - `svg-split`: SVG `<path>`-level foreground routing + native `stroke-width="0.45"` VTracer `cutout` crack sealing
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

### Route B: Single PNG Input → AI Occluded Under-Layers + VTracer SVG Foreground → Layered PSD
1. **Generate True Occluded Under-Layers with Image-Generation AI (Mandatory for Gap-Free Motion)**:
   - Use an image-editing AI (built-in `image-generator` / Nano Banana, or open-source inpainting/layer models via **WSL Google Colab CLI**) on pure white `#FFFFFF` background preserving the exact 3:4 framing & art style:
     - **Clean Body + Neck**: remove raised hands/cuffs and hair covering shoulders/collar/chest; extend neck cleanly upward with **zero chin outline**.
     - **Continuous Back Hair**: remove face, neck, outfit, ribbons, and bangs; paint continuous flowing back-hair strands behind head, neck, and shoulders.
     - **Clean Blank FaceBase + Hair Crown**: remove eyes, lashes, brows, mouth, nose, bangs, and cheek-overlapping hair; keep exact jawline & cheek blush.
   - Align, cut out, punch enclosed white hair pockets, and vectorize each AI under-layer cleanly:
     ```sh
     uv run --project kukuri_2d/pipeline kukuri-pipe align-underlayer <ai_body.jpg> --ref <source.png> -o ai_body_aligned.png --region body --svg-out ai_body_aligned.svg
     uv run --project kukuri_2d/pipeline kukuri-pipe align-underlayer <ai_backhair.jpg> --ref <source.png> -o ai_backhair_aligned.png --region backhair --svg-out ai_backhair_aligned.svg
     uv run --project kukuri_2d/pipeline kukuri-pipe align-underlayer <ai_face.jpg> --ref <source.png> -o ai_face_aligned.png --region face --svg-out ai_face_aligned.svg
     ```
2. **Trace Foreground Parts with VTracer v1.1 + SVG `<path>`-Level Assist (`svg-split`)**:
   ```sh
   uv run --project kukuri_2d/pipeline kukuri-pipe vector-init <source.png> -o <work_dir> \
     --hierarchical cutout --filter-speckle 4 --color-precision 7 --gradient-step 12 --simplify 1.0
   uv run --project kukuri_2d/pipeline kukuri-pipe svg-split <work_dir>/traced_full.svg -o <work_dir> --spec split_spec.json --ref <source.png>
   ```
   - Never use `binary_fill_holes` blindly over the whole alpha silhouette (it turns enclosed twintail sky loops into solid `#000000`!). Seal VTracer `cutout` 1px interior cracks natively in SVG via `stroke="{fill}" stroke-width="0.45"`, and fill only tiny `<600px` rembg holes in `ref_alpha`.
3. **Assemble Canonical Layered PSD + `landmarks.json`** (combining AI under-layers + SVG foreground + shared-curve contour-locked eyes & mouth), then **converge directly into Route A**!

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
