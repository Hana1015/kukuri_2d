# kukuri_2d Agent Rigging & Quality-Gate Rules

Follow this compact workflow when creating or rigging 2D Live2D models with `kukuri` so you spend minimal tokens and never ship misaligned eyelids, misaligned mouths, or seam gaps.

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
- `draw-order-flicker`: multi-parameter draw-order bucket oscillation across smooth fractional sweeps
- `physics-stability`: non-finite values or violent Nyquist oscillation in `.physics3.json` pendulums
- `motion-seam-gap`: interior transparent seam tears opening in core body/neck/head silhouette during extreme motion
- `low-subdiv`: unsubdivided quad meshes (`< 9` vertices) inside curved Warp deformers
- `missing-clip`: unclipped `Iris*` / `Eye*Highlight*` / `MouthTongue` meshes
- `nan-deformer` / `no-physics`: broken coordinates or hair/wisteria/sleeve sway parameters without `.physics3.json`

Only inspect the single auto-cropped `--sheet` PNG once `kukuri check --strict` returns `PASS`.

## 1b. Integrated Production Pipeline (`kukuri-pipe`) — Mandatory AI Split & Rigging

Use `uv run --project pipeline kukuri-pipe` (documented in `skills/kukuri-live2d/SKILL.md`) for the 2 input routes. **In BOTH routes, AI-driven semantic layer inspection/splitting, character-tailored rigging, and motion-video defect fixing are mandatory** (never ship blind heuristic auto-splits or unreviewed auto-rigs):
- **Route A (PSD)**: `kukuri-pipe audit-layers <psd>` → AI inspects & fixes layer splits/groupings/z-order/inpainting → AI authors/verifies character-specific rig & physics → `kukuri check --strict` → motion-video inspection & fix loop.
- **Route B (Single PNG → VTracer SVG)**: `kukuri-pipe vector-init <png> -o <work>` → inspect `compare_vector_vs_ref.png` → AI semantically splits vector layers + inpaints clean under-layers → AI authors character-specific rig & physics → `kukuri check --strict` → motion-video inspection & fix loop.
- For long hair/ribbons/sleeves, use real Cubism skinning (`{"op": "skin", ...}` in `kukuri patch`) or C1-continuous warps with roots locked to the matching 2.5D head parallax warp, wired to damped `.physics3.json` chains.

## 2. Exact Shared-Curve Eye & Mouth Rigging (Prevent Line Mismatch)

Never rig sclera/mouth cavity and eyelashes/lips with independent ad-hoc squash factors (`--sy`). Instead:
1. Export one shared mathematical curve definition (`landmarks.json`) for `y_up(x)` and `y_lo(x)` used by both PSD separation and rigging.
2. Tuck `EyeWhite` / `MouthCavity` 1.5–3px behind `UpperLash`/`LowerLash`/`MouthUpperLip`/`MouthLowerLip`, and attach feathered skin-colored eyelid/lip aprons to the lash/lip layers.
3. Subdivide eye/mouth contour meshes (`subdivide --times 3` or `4`) and drive `WarpEyeWhite`, `WarpUpperLash`, `WarpLowerLash` (cols >= 10) and `WarpMouth*` (cols >= 8) with **exact `bounds` and absolute warp grid coordinates (`x`, `y`)** from the exact same `target_curves(x, open, smile/form)` function.
4. Build eye/mouth leaf warps **bottom-up in root space** first (before wrapping in `WarpFaceFeatures` → `RotHead` → `RotBody`), fade `EyeWhite` / `MouthCavity` opacity to `0.0` at `open = 0.0`, and converge `LowerLash` / `MouthLowerLip` **upward** onto the exact closing curve while fading its opacity to `0.0` at `open = 0.0` (prevents double-line / left-behind lower lash).
5. Put continuous multi-piece regions (e.g. `hair_side_inner` + `hair_side_long`, `torso` + `obi` + `skirt_front`) under **one shared C1-continuous warp/parent deformer** so joints never tear apart under extreme poses.
6. Inpaint clean solid colors behind moving layers (`FaceBase` under eyes/brows/mouth/bangs, `BackHair` behind shoulders, `Twintail` behind ribbons, `BodyTorso` behind hands) using **bright interior pixels only** (exclude dark lineart borders from inpaint seeds).

## 3. Token-Efficient Verification Order

1. `kukuri patch base.aom rig_ops.json -o rigged.aom` (bundle all rig + `set-physics` ops into 1 call)
2. `kukuri check rigged.aom --strict --sheet face_verify.png` (fix all text errors before inspecting images)
3. Inspect only `face_verify.png` (1 compact image) + 1 full-body `--poses` contact sheet
4. Render final `kukuri video` (`.mp4` / `.gif`) and `kukuri export` (`.moc3` / `.cmo3`)
