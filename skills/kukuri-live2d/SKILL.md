---
name: kukuri-live2d
description: End-to-end high-quality Live2D model creation pipeline using kukuri_2d and kukuri-pipe. Supports two input routes — Route A (PSD) and Route B (single PNG faithful VTracer vector reconstruction) — where AI-driven semantic layer splitting/verification, AI-authored rigging, and iterative motion-video defect fixing are MANDATORY in both routes.
---

# `kukuri-live2d` — High-Quality Live2D Production Workflow

Use this skill whenever creating, rigging, verifying, or animating a Live2D model from either a **PSD** (Route A) or a **single PNG illustration** (Route B).

> **Core Rule (Both Routes A & B)**: Never trust blind regex auto-grouping or one-shot heuristic splitting/rigging. In **BOTH Route A and Route B**, the AI agent MUST:
> 1. Visually inspect the character and every layer's actual boundaries/roles,
> 2. Perform or fix semantic layer splitting & under-layer inpainting,
> 3. Author/verify the deformer hierarchy, skinning chains, and shared eye/mouth curves specifically for that character, and
> 4. Run a **motion-video test → inspect for gaps/misalignment/flicker → fix** loop until clean.

## Tool Paths
- Rust CLI binary: `kukuri_2d/target/release/kukuri.exe` (build with `cargo build --release -p kukuri-cli` if missing)
- Python toolkit (`uv`): `uv run --project kukuri_2d/pipeline kukuri-pipe <command>`

## Input Routing (Unified Convergence at PSD — AI Split + AI Rig Mandatory)

```text
Route A:                                         PSD ─▶ AI Layer Review/Fix ─▶ AI Rigging ─▶ kukuri check --strict ─▶ Motion Video Fix Loop ─▶ Live2D (.aom/.moc3/.cmo3/.mp4)
                                                  ▲
Route B: PNG ─▶ VTracer v1.1 ─▶ AI Vector Split ─┘
```

### Route B: Single PNG Input → VTracer Faithful Vector → Layered PSD (Converges into Route A!)
1. **Preprocess → VTracer v1.1.0 → Optional SVGO → `resvg-py` Master**:
   ```sh
   uv run --project kukuri_2d/pipeline kukuri-pipe vector-init <source.png> -o <work_dir> \
     --hierarchical cutout --filter-speckle 4 --color-precision 7 --gradient-step 12 --simplify 1.0
   ```
   - Inspect `compare_vector_vs_ref.png` (compact JSON summary only on stdout). Tune VTracer parameters if eye highlights or thin lines are lost.
   - *(Optional heavy VLM-to-SVG fallback for complex semantic occlusion)*: Run Unlimited-SVG / InternSVG via **WSL Google Colab CLI** (`wsl` + Colab), not local GPU.
2. **Mandatory AI Semantic Layer Splitting into Clean Layered PSD**:
   - **Never use naive `(x, y)` bounding-box bucketing directly for rigging.**
   - Measure exact character landmarks on the VTracer vector master, semantically split into clean Live2D layers with **bright-interior inpainted under-layers** (`FaceBase` solid behind eyes/mouth/bangs, `Neck` tucked behind `BodyTorso`/collar, `BodyTorso` solid behind raised hands/curls, `BackHair` solid behind shoulders), and assemble a canonical `.psd` + `landmarks.json`.
   - From this `.psd`, **converge directly into Route A** below!

### Route A: PSD Input (AI Layer Review/Fix → AI Rigging → Quality Gate → Motion Video Loop)
1. Inspect the PSD layers (names, visual contents, z-order, overlaps) and run pre-audit:
   ```sh
   uv run --project kukuri_2d/pipeline kukuri-pipe audit-layers <input.psd>
   ```
2. **Mandatory AI Layer Hygiene & Split Fix**:
   - Verify no layer merges parts that must move independently (e.g., bangs + crown, arm + sleeve, side hair + ribbons, static mouth, baked lash residue on cheek blush, `Neck` painting over collar).
   - Fix splits/z-order/inpainting and export `landmarks.json` + enhanced `.psd`.
3. **Mandatory AI Rigging Design**:
   - Review every layer's `rig_group`, deformer hierarchy, and skinning eligibility — keep continuous regions (`hair_side_inner` + `hair_side_long`, `torso` + `obi` + `skirt`) under C1-continuous parents, and lock skinned hair/tassel roots to the matching 2.5D head parallax warp.
   - Build character-tailored `rig_ops.json` + damped `physics.physics3.json`, apply with `kukuri patch`.

## Mandatory Quality Gate & Motion-Video Self-Repair Loop (Both Routes)

1. **Zero-Vision-Token Mechanical Gate First**:
   ```sh
   kukuri check <stem>_rigged.aom --strict --sheet face_verify.png
   ```
   Must pass `errors=0, warnings=0` across:
   - Eye/mouth shared-curve alignment, closed leaks, double-lines, under-eye residue, wrong-direction lashes
   - Anatomical `layer-order`, `joint-detach`, `motion-seam-gap`
   - `draw-order-flicker` & `physics-stability`
   - `missing-clip`, `low-subdiv`, `nan-deformer`, `no-physics`
2. **Motion Video Test & Visual Defect Loop (Mandatory)**:
   - Render 4-part 60fps showcase video (`顔アップ → 首ぐりぐり＆髪物理 → 表情色々 → 全身フィナーレ`) + 12-frame `preview_video_strip.png`.
   - Inspect `face_verify.png` AND `preview_video_strip.png` (plus consecutive-frame diff check if flicker is suspected).
   - If ANY seam gap, hair detachment, floating ornament, unmoving sleeve, or contour mismatch appears during motion, **go back and fix the split/under-layer/rig** and re-render until clean.
3. **Final Deliverables**:
   - `<stem>_rigged.aom`, `export_moc3/<stem>.model3.json` (Cubism 5.0 VTube Studio ready), `<stem>.cmo3`, `<stem>_showcase.mp4` (60fps), `<stem>_showcase.gif`.
