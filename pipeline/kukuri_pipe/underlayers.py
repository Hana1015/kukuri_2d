"""AI-Generated Occluded Under-Layer Alignment, Cutout & Vectorization (`kukuri-pipe align-underlayer`).

Bridges image-generation AI (Nano Banana / WSL Google Colab inpainting / layer-decomposition)
into the Route B SVG-path-split Live2D pipeline:
  1. Flood-fill removes pure studio-white (`#FFFFFF`) exterior background while preserving 100%
     opaque interior white clothing (lace collars, cream blouses, sclera).
  2. Sub-pixel ECC registration (`cv2.findTransformECC`) locks the AI-generated under-layer onto
     the reference illustration's unoccluded anchor regions (e.g. unoccluded right vest/collar
     for `body`, jawline for `face`, outer hair silhouette for `backhair`) so slight framing
     drift from image generation never misaligns moving parts.
  3. Optionally vectorizes the aligned under-layer via VTracer v1.1 with `seam_stroke=0.45` so
     under-layers match the crisp vector aesthetic of SVG-path-split foreground layers.
"""

from __future__ import annotations

import json
import xml.etree.ElementTree as ET
from io import BytesIO
from pathlib import Path

import cv2
import numpy as np
import resvg_py
from PIL import Image

from .vectorize import _ensure_viewbox, run_vtracer


def cutout_white_background(rgb: np.ndarray, *, bg_thresh: float = 16.0) -> np.ndarray:
    """Border-connected studio-white (`#FFFFFF`) background removal preserving interior white lace/blouse."""
    h, w = rgb.shape[:2]
    # Compute distance from pure white (255, 255, 255)
    dist = np.linalg.norm(255.0 - rgb.astype(np.float32), axis=2)
    is_bg_cand = (dist <= bg_thresh).astype(np.uint8) * 255

    # Flood-fill strictly from all 4 image borders so interior white collars/blouses stay foreground!
    mask = np.zeros((h + 2, w + 2), dtype=np.uint8)
    work = is_bg_cand.copy()
    for x in range(w):
        if work[0, x] == 255:
            cv2.floodFill(work, mask, (x, 0), 128)
        if work[h - 1, x] == 255:
            cv2.floodFill(work, mask, (x, h - 1), 128)
    for y in range(h):
        if work[y, 0] == 255:
            cv2.floodFill(work, mask, (0, y), 128)
        if work[y, w - 1] == 255:
            cv2.floodFill(work, mask, (w - 1, y), 128)

    ext_bg = work == 128
    # Anti-aliased soft alpha transition strictly on 2px exterior rim (never darkening interior!)
    fg_u8 = (~ext_bg).astype(np.uint8) * 255
    # Erode 1px to avoid JPEG white fringe along silhouette
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    fg_eroded = cv2.erode(fg_u8, kernel, iterations=1)
    alpha = cv2.GaussianBlur(fg_eroded, (3, 3), 0.7)
    # Keep strictly interior pixels 100% opaque 255
    fg_core = cv2.erode(fg_u8, kernel, iterations=2) > 127
    alpha = np.where(fg_core, 255, alpha).astype(np.uint8)
    return alpha


def punch_interior_white_pockets(
    rgba: np.ndarray,
    *,
    min_channel: int = 242,
    max_chroma: int = 12,
    min_pocket_px: int = 30,
) -> np.ndarray:
    """Remove enclosed pure-white (`#FFFFFF`) studio background pockets trapped inside hair loops
    (e.g. between side-hair and twintails on AI-generated back hair) without touching warm hair highlights."""
    out = rgba.copy()
    rgb = out[:, :, :3].astype(np.int16)
    is_pure_white = (
        (out[:, :, 3] > 20)
        & (rgb[:, :, 0] >= min_channel)
        & (rgb[:, :, 1] >= min_channel)
        & (rgb[:, :, 2] >= min_channel)
        & ((rgb.max(axis=2) - rgb.min(axis=2)) <= max_chroma)
    )
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(is_pure_white.astype(np.uint8), connectivity=8)
    if num_labels <= 1:
        return out
    kill = np.zeros(out.shape[:2], dtype=np.uint8)
    for lbl in range(1, num_labels):
        if int(stats[lbl, cv2.CC_STAT_AREA]) >= min_pocket_px:
            kill[labels == lbl] = 255
    if np.any(kill):
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        kill = cv2.dilate(kill, kernel, iterations=1)
        out[:, :, 3] = np.where(kill > 0, 0, out[:, :, 3])
    return out


def align_image_to_reference(
    ai_rgba: np.ndarray,
    ref_rgba: np.ndarray,
    *,
    anchor_mask: np.ndarray | None = None,
    motion_mode: str = "affine",
) -> tuple[np.ndarray, dict]:
    """Sub-pixel ECC alignment of `ai_rgba` to `ref_rgba` using edge/luminance features
    restricted to unoccluded `anchor_mask` pixels. Returns `(aligned_rgba, metrics)`."""
    h, w = ref_rgba.shape[:2]
    if ai_rgba.shape[:2] != (h, w):
        ai_rgba = cv2.resize(ai_rgba, (w, h), interpolation=cv2.INTER_LANCZOS4)

    def _to_edge_gray(rgba: np.ndarray) -> np.ndarray:
        a = rgba[:, :, 3:4].astype(np.float32) / 255.0
        comp = rgba[:, :, :3].astype(np.float32) * a + 255.0 * (1.0 - a)
        gray = cv2.cvtColor(np.clip(comp, 0, 255).astype(np.uint8), cv2.COLOR_RGB2GRAY)
        return gray.astype(np.float32) / 255.0

    ref_g = _to_edge_gray(ref_rgba)
    ai_g = _to_edge_gray(ai_rgba)

    # Downscale 2x for fast, robust global convergence, then scale warp back to full-res
    sw, sh = w // 2, h // 2
    ref_s = cv2.resize(ref_g, (sw, sh), interpolation=cv2.INTER_AREA)
    ai_s = cv2.resize(ai_g, (sw, sh), interpolation=cv2.INTER_AREA)
    mask_s = None
    if anchor_mask is not None:
        mask_s = cv2.resize((anchor_mask > 0).astype(np.uint8) * 255, (sw, sh), interpolation=cv2.INTER_NEAREST)

    warp = np.eye(2, 3, dtype=np.float32)
    mode = cv2.MOTION_AFFINE if motion_mode == "affine" else cv2.MOTION_EUCLIDEAN
    criteria = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 150, 1e-5)

    cc_before = float(np.corrcoef(ref_s.ravel(), ai_s.ravel())[0, 1])
    aligned_ok = False
    cc_after = cc_before
    try:
        cc_after, warp = cv2.findTransformECC(
            ref_s, ai_s, warp, mode, criteria, inputMask=mask_s, gaussFiltSize=5
        )
        # Sanity check: reject crazy divergent warps (>6% scale drift or >45px shift)
        sx = float(np.hypot(warp[0, 0], warp[1, 0]))
        sy = float(np.hypot(warp[0, 1], warp[1, 1]))
        tx = float(warp[0, 2]) * 2.0
        ty = float(warp[1, 2]) * 2.0
        if (
            cc_after > cc_before + 0.005
            and 0.92 <= sx <= 1.08
            and 0.92 <= sy <= 1.08
            and abs(tx) <= 48.0
            and abs(ty) <= 48.0
        ):
            aligned_ok = True
        else:
            warp = np.eye(2, 3, dtype=np.float32)
            cc_after = cc_before
    except cv2.error:
        warp = np.eye(2, 3, dtype=np.float32)

    warp_full = warp.copy()
    warp_full[0, 2] *= 2.0
    warp_full[1, 2] *= 2.0

    # Warp RGB and alpha cleanly (premultiplied-safe border=white/transparent)
    if aligned_ok:
        warped_rgb = cv2.warpAffine(
            ai_rgba[:, :, :3],
            warp_full,
            (w, h),
            flags=cv2.INTER_LANCZOS4 | cv2.WARP_INVERSE_MAP,
            borderMode=cv2.BORDER_REPLICATE,
        )
        warped_a = cv2.warpAffine(
            ai_rgba[:, :, 3],
            warp_full,
            (w, h),
            flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=0,
        )
        out = np.dstack([warped_rgb, warped_a])
    else:
        out = ai_rgba.copy()

    return out, {
        "aligned": aligned_ok,
        "cc_before": round(cc_before, 4),
        "cc_after": round(float(cc_after), 4),
        "tx_px": round(float(warp_full[0, 2]), 2),
        "ty_px": round(float(warp_full[1, 2]), 2),
        "scale_x": round(float(np.hypot(warp_full[0, 0], warp_full[1, 0])), 4),
        "scale_y": round(float(np.hypot(warp_full[0, 1], warp_full[1, 1])), 4),
    }


def vectorize_aligned_underlayer(
    aligned_png: Path,
    out_svg: Path,
    *,
    seam_stroke: float = 0.45,
    filter_speckle: int = 4,
    color_precision: int = 7,
    gradient_step: int = 12,
    simplify: float = 1.0,
) -> Path:
    """Trace an aligned AI under-layer PNG into a crisp VTracer SVG with interior cutout seams sealed."""
    im = Image.open(aligned_png).convert("RGBA")
    w, h = im.size
    run_vtracer(
        aligned_png,
        out_svg,
        hierarchical="cutout",
        filter_speckle=filter_speckle,
        color_precision=color_precision,
        gradient_step=gradient_step,
        simplify=simplify,
    )
    _ensure_viewbox(out_svg, w, h)
    # Seal 1px cutout cracks & drop `#808080` border noise natively in SVG
    ET.register_namespace("", "http://www.w3.org/2000/svg")
    tree = ET.parse(out_svg)
    root = tree.getroot()
    alpha = np.asarray(im)[:, :, 3] > 24
    from .svg_split import _sample_svg_path

    to_remove = []
    for elem in list(root):
        if elem.tag.split("}")[-1].lower() != "path":
            continue
        fill = elem.attrib.get("fill", "").strip()
        d = elem.attrib.get("d", "")
        _, samples = _sample_svg_path(d)
        if not samples:
            to_remove.append(elem)
            continue
        hits = sum(
            1
            for px, py in samples
            if alpha[min(h - 1, max(0, int(round(py)))), min(w - 1, max(0, int(round(px))))]
        )
        if hits / len(samples) < 0.25 or (fill.lower() in ("#808080", "#808000") and hits / len(samples) < 0.8):
            to_remove.append(elem)
            continue
        if seam_stroke > 0.0 and fill and fill.lower() not in ("none", "transparent"):
            elem.attrib["stroke"] = fill
            elem.attrib["stroke-width"] = f"{seam_stroke:.2f}"
            elem.attrib["stroke-linejoin"] = "round"
    for elem in to_remove:
        root.remove(elem)
    tree.write(out_svg, encoding="utf-8", xml_declaration=True)
    return out_svg


def prepare_ai_underlayer(
    ai_img_path: Path,
    ref_png_path: Path,
    out_png_path: Path,
    *,
    region: str = "full",
    vectorize_svg: Path | None = None,
) -> dict:
    """Cut out white background, sub-pixel align to reference illustration, and optionally vectorize."""
    ref_rgba = np.array(Image.open(ref_png_path).convert("RGBA"), dtype=np.uint8)
    h, w = ref_rgba.shape[:2]

    ai_im = Image.open(ai_img_path).convert("RGBA")
    if ai_im.size != (w, h):
        ai_im = ai_im.resize((w, h), Image.Resampling.LANCZOS)
    ai_arr = np.array(ai_im, dtype=np.uint8)
    if ai_arr[:, :, 3].min() >= 250:
        ai_arr[:, :, 3] = cutout_white_background(ai_arr[:, :, :3])

    # Build region-specific unoccluded anchor mask for rock-solid ECC registration
    yy, xx = np.mgrid[0:h, 0:w]
    anchor = np.ones((h, w), dtype=np.uint8)
    if region == "body":
        # Viewer-right half of torso/vest/collar/sleeve is 100% unoccluded in both ref & AI body!
        anchor = ((xx >= int(w * 0.42)) & (yy >= int(h * 0.56))).astype(np.uint8)
    elif region == "face":
        # Lower jawline & cheeks
        anchor = ((xx >= int(w * 0.30)) & (xx <= int(w * 0.70)) & (yy >= int(h * 0.38)) & (yy <= int(h * 0.54))).astype(np.uint8)
    elif region == "backhair":
        # Outer left & right twintails / back-hair silhouette
        anchor = (((xx <= int(w * 0.28)) | (xx >= int(w * 0.72))) & (yy >= int(h * 0.14)) & (yy <= int(h * 0.86))).astype(np.uint8)
    elif region == "fronthair":
        # Foreground bangs & hairpins region
        anchor = ((xx >= int(w * 0.26)) & (xx <= int(w * 0.74)) & (yy >= int(h * 0.10)) & (yy <= int(h * 0.36))).astype(np.uint8)

    aligned, metrics = align_image_to_reference(ai_arr, ref_rgba, anchor_mask=anchor)
    if region in ("backhair", "fronthair"):
        aligned = punch_interior_white_pockets(aligned)
    out_png_path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(aligned, "RGBA").save(out_png_path)

    result = {
        "input": str(ai_img_path),
        "out_png": str(out_png_path),
        "region": region,
        "alignment": metrics,
    }
    if vectorize_svg is not None:
        vectorize_aligned_underlayer(out_png_path, vectorize_svg)
        # Re-rasterize crisp vector underlayer onto out_png_path so style matches 100%!
        png_bytes = resvg_py.svg_to_bytes(svg_path=str(vectorize_svg), width=w, height=h, skip_system_fonts=True)
        Image.open(BytesIO(png_bytes)).convert("RGBA").save(out_png_path)
        result["out_svg"] = str(vectorize_svg)
    return result
