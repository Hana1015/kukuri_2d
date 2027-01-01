# kukuri_2d Agent Rigging & Quality-Gate Rules

Follow this compact workflow when creating or rigging 2D Live2D models with `kukuri` so you spend minimal tokens and never ship misaligned eyelids, misaligned mouths, ghost chin lines, black sky leaks, or seam gaps.

## 1. Mandatory Quality Gate (Zero-Vision-Token First)

Always run `kukuri check <model.aom> --strict` **before** rendering screenshots or videos:

```sh
kukuri check model_rigged.aom --strict --sheet face_verify.png
```

`kukuri check` mechanically verifies in <1s without spending image tokens:
- `eye-closed-leak` / `mouth-closed-leak`: sclera or mouth cavity leaking while closed (`open = 0.0`)
- `eye-closed-double-line` / `mouth-closed-double-line` / `eye-closed-residue`: lower lash/lip left behind visibly (`alpha >= 25`) below the upper line while closed, or dark under-eye lash/shadow residue baked into `cheek_blush`/`face_base` remaining visible below a closed eye
- `eye-lower-lash-wrong-dir` / `eye-upper-lash-wrong-dir` / `eye-lash-not-closing`: inverted-sign lower lash drifting downward instead of upward toward the closing curve, or static eyelids when closing
- `eye-upper-leak` / `eye-lower-leak` / `eye-line-gap` & `mouth-*`: sclera/cavity protruding past or detaching from `UpperLash`/`LowerLash`/`MouthUpperLip`/`MouthLowerLip` across intermediate blink/speech steps (`0.25`, `0.5`, `0.75`, `1.0`)
- `joint-detach`: coupled anatomical meshes (`neck-face`, `neck-torso`, `torso-obi`, `obi-skirt`, `side-hair-R/L`) separating into a visible gap at extreme head/body/hair poses
- `layer-order`: inverted anatomical z-order (e.g., `neck` painting an extended under-collar apron on top of opaque `torso`, `neck`/`ear`/`hair_back` drawn in front of `face_base`, or `sclera` drawn in front of `eyelash_upper`)
- `black-sky-leak`: unintended opaque pure-black (`#000000`) pixels leaked onto light-colored hair/skin/garment layers (e.g., from dilating alpha or running `binary_fill_holes` across transparent sky loops)
- `neck-chin-ghost`: dark horizontal chin outline baked into the upper half of `Neck` behind `FaceBase`
- `draw-order-flicker`: multi-parameter draw-order bucket oscillation across smooth fractional sweeps
- `physics-stability`: non-finite values or violent Nyquist oscillation in `.physics3.json` pendulums
- `motion-seam-gap`: interior transparent seam tears opening in core body/neck/head silhouette during extreme motion
- `low-subdiv`: unsubdivided quad meshes (`< 9` vertices) inside curved Warp deformers
- `missing-clip`: unclipped `Iris*` / `Eye*Highlight*` / `MouthTongue` meshes
- `nan-deformer` / `no-physics`: broken coordinates or hair/wisteria/sleeve sway parameters without `.physics3.json`

Only inspect QA sheets once `kukuri check --strict` returns `PASS`.

## 1b. Integrated Production Pipeline (`kukuri-pipe`) — AI Authoring + Mechanical Assist

> **Core Architecture Rule**: Mechanical splitting (`svg-split`, masks, color rules) is an **assistant**, NOT a replacement for visual layer authoring. For a single flat PNG (Route B), hidden occluded artwork behind moving parts (hands, bangs, side hair, face/chin, shoulders) does not exist in the input and **must be generated with an image-generation AI** (Nano Banana / `image-generator` or WSL Google Colab CLI), then aligned/vectorized mechanically via `kukuri-pipe align-underlayer`.

- **Route A (PSD)**: `kukuri-pipe audit-layers <psd>` → AI inspects & fixes layer splits/z-order/under-layers → AI authors character-specific rig & physics → `kukuri check --strict` → `kukuri-pipe qa-sheets` iterative fix loop.
- **Route B (Single PNG → AI Under-Layers + VTracer SVG Foreground → PSD)**:
  1. Generate clean occluded under-layers (`Body+Neck`, continuous `BackHair`, spotless blank `FaceBase+Crown`) with image-generation AI on `#FFFFFF`.
  2. Align, punch enclosed white hair pockets, and vectorize via `kukuri-pipe align-underlayer <ai_img> --ref <source.png> -o <out.png> --region body|backhair|face --svg-out <out.svg>`.
  3. Trace & route foreground `<path>` elements via `kukuri-pipe vector-init` + `kukuri-pipe svg-split` (sealing VTracer `cutout` 1px cracks natively in SVG with `stroke-width="0.45"`, never `binary_fill_holes` across sky loops).
  4. Assemble canonical `.psd` and converge into Route A!
- For long hair/ribbons/sleeves, use real Cubism skinning (`{"op": "skin", ...}` in `kukuri patch`) or C1-continuous warps with roots locked to the matching 2.5D head parallax warp, wired to damped `.physics3.json` chains.

## 2. Exact Shared-Curve Eye & Mouth Rigging (Prevent Line Mismatch)

Never rig sclera/mouth cavity and eyelashes/lips with independent ad-hoc squash factors (`--sy`). Instead:
1. Export one shared mathematical curve definition (`landmarks.json`) for `y_up(x)` and `y_lo(x)` used by both PSD separation and rigging.
2. Tuck `EyeWhite` / `MouthCavity` 1.5–3px behind `UpperLash`/`LowerLash`/`MouthUpperLip`/`MouthLowerLip`, keeping tight 2.5–3px lip-edge tucks (avoid wide 18–20px feathered skin aprons on lips that darken under warped premultiplied compositing).
3. Subdivide eye/mouth contour meshes (`subdivide --times 3` or `4`) and drive `WarpEyeWhite`, `WarpUpperLash`, `WarpLowerLash` (cols >= 10) and `WarpMouth*` (cols >= 8) with **exact `bounds` and absolute warp grid coordinates (`x`, `y`)** from the exact same `target_curves(x, open, smile/form)` function.
4. Build eye/mouth leaf warps **bottom-up in root space** first (before wrapping in `WarpFaceFeatures` → `RotHead` → `RotBody`), fade `EyeWhite` / `MouthCavity` opacity to `0.0` at `open = 0.0`, and converge `LowerLash` / `MouthLowerLip` **upward** onto the exact closing curve while fading its opacity to `0.0` at `open = 0.0` (prevents double-line / left-behind lower lash).
5. Put continuous multi-piece regions under **one shared C1-continuous warp/parent deformer**, and anchor the bottom row of `BodyTorso` below the viewport floor during `BodyAngleZ`/`Breath` sway (`WarpTorsoFloor`) so no sky wedge opens at the bottom edge.

## 3. Token-Efficient Verification Order

1. `kukuri patch base.aom rig_ops.json -o rigged.aom` (bundle all rig + `set-physics` ops into 1 call)
2. `kukuri check rigged.aom --strict --sheet face_verify.png` (fix all mechanical errors before inspecting images)
3. Render video & zoomed QA sheets: `kukuri-pipe qa-sheets rigged.aom -o qa --mp4 showcase.mp4`
4. Inspect `debug_layers_isolated.png`, `face_verify.png`, `qa/qa_chin_neck.png`, `qa/qa_hair_sway.png`, `qa/qa_hand_body.png`, `qa/qa_video_24frames.png` (delegate bulk multi-image QA to a read-only subagent to keep main context fast!) and iterate until zero defects.
5. Export final VTube Studio bundle (`kukuri export ... --format moc3 --version 5.0` and `.cmo3`).
