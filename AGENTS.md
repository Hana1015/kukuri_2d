# kukuri_2d Agent Rigging & Quality-Gate Rules

Follow this compact workflow when creating or rigging 2D Live2D models with `kukuri` so you spend minimal tokens and never ship misaligned eyelids, misaligned mouths, or seam gaps.

## 1. Mandatory Quality Gate (Zero-Vision-Token First)

Always run `kukuri check <model.aom> --strict` **before** rendering screenshots or videos:

```sh
kukuri check model_rigged.aom --strict --sheet face_verify.png
```

`kukuri check` mechanically verifies in <1s without spending image tokens:
- `eye-closed-leak` / `mouth-closed-leak`: sclera or mouth cavity leaking while closed (`open = 0.0`)
- `eye-upper-leak` / `eye-lower-leak` / `eye-line-gap` & `mouth-*`: sclera/cavity protruding past or detaching from `UpperLash`/`LowerLash`/`MouthUpperLip`/`MouthLowerLip` across intermediate blink/speech steps (`0.25`, `0.5`, `0.75`, `1.0`)
- `low-subdiv`: unsubdivided quad meshes (`< 9` vertices) inside curved Warp deformers
- `missing-clip`: unclipped `Iris*` / `EyeHighlight*` / `MouthTongue` meshes
- `nan-deformer` / `no-physics`: broken coordinates or hair sway parameters without `.physics3.json`

Only inspect the single auto-cropped `--sheet` PNG once `kukuri check --strict` returns `PASS`.

## 2. Exact Shared-Curve Eye & Mouth Rigging (Prevent Line Mismatch)

Never rig sclera/mouth cavity and eyelashes/lips with independent ad-hoc squash factors (`--sy`). Instead:
1. Export one shared mathematical curve definition (`landmarks.json`) for `y_up(x)` and `y_lo(x)` used by both PSD separation and rigging.
2. Tuck `EyeWhite` / `MouthCavity` 1.5–3px behind `UpperLash`/`LowerLash`/`MouthUpperLip`/`MouthLowerLip`, and attach feathered skin-colored eyelid/lip aprons to the lash/lip layers.
3. Subdivide eye/mouth contour meshes (`subdivide --times 3` or `4`) and drive `WarpEyeWhite`, `WarpUpperLash`, `WarpLowerLash` (cols >= 10) and `WarpMouth*` (cols >= 8) with **exact `bounds` and absolute warp grid coordinates (`x`, `y`)** from the exact same `target_curves(x, open, smile/form)` function.
4. Build eye/mouth leaf warps **bottom-up in root space** first (before wrapping in `WarpFaceFeatures` → `RotHead` → `RotBody`), and fade `EyeWhite` / `MouthCavity` opacity to `0.0` at `open = 0.0`.
5. Inpaint clean solid colors behind moving layers (`FaceBase` under eyes/brows/mouth/bangs, `BackHair` behind shoulders, `Twintail` behind ribbons, `BodyTorso` behind hands) using **bright interior pixels only** (exclude dark lineart borders from inpaint seeds).

## 3. Token-Efficient Verification Order

1. `kukuri patch base.aom rig_ops.json -o rigged.aom` (bundle all rig + `set-physics` ops into 1 call)
2. `kukuri check rigged.aom --strict --sheet face_verify.png` (fix all text errors before inspecting images)
3. Inspect only `face_verify.png` (1 compact image) + 1 full-body `--poses` contact sheet
4. Render final `kukuri video` (`.mp4` / `.gif`) and `kukuri export` (`.moc3` / `.cmo3`)
