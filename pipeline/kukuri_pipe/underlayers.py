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
from scipy.ndimage import distance_transform_edt

from .vectorize import _ensure_viewbox, run_vtracer


def cutout_white_background(
    rgb: np.ndarray,
    *,
    bg_thresh: float = 18.0,
    punch_pockets_below_y: int | None = None,
    pocket_min_channel: int = 246,
    pocket_max_chroma: int = 8,
    pocket_min_px: int = 12,
) -> np.ndarray:
    """Border-connected studio-white (`#FFFFFF`) background removal preserving 100% of crisp
    anime dark ink outlines (ZERO outline erosion!) via exact analytical white-matte projection.

    When `punch_pockets_below_y` is provided (e.g. for isolated `FrontHair` / `BackHair` layers with
    enclosed white studio background pockets trapped inside lower hair loops), those enclosed pockets
    are merged into `ext_bg` BEFORE computing `d_in` and analytical white-matte alpha so interior loop
    boundaries retain the exact same crisp dark anime outlines as the exterior silhouette!
    """
    h, w = rgb.shape[:2]
    rgb_f = rgb.astype(np.float32)
    dist = np.linalg.norm(255.0 - rgb_f, axis=2)
    chroma = rgb_f.max(axis=2) - rgb_f.min(axis=2)
    # Tight pure-white exterior seed so we stop strictly OUTSIDE the anti-aliased anime ink outline!
    is_bg_cand = ((dist <= bg_thresh) & (chroma <= 14.0)).astype(np.uint8) * 255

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

    # Optionally merge enclosed pure-white studio pockets strictly below `punch_pockets_below_y` into `ext_bg`
    # BEFORE computing `d_in` and analytical alpha -> ZERO white loops AND ZERO blurry ghost lobes!
    if punch_pockets_below_y is not None and punch_pockets_below_y < h:
        rgb_i = rgb.astype(np.int16)
        cand_p = (
            (~ext_bg)
            & (rgb_i.min(axis=2) >= pocket_min_channel)
            & ((rgb_i.max(axis=2) - rgb_i.min(axis=2)) <= pocket_max_chroma)
        )
        cand_p[: max(0, punch_pockets_below_y), :] = False
        num_l, lbls, stats, _ = cv2.connectedComponentsWithStats(cand_p.astype(np.uint8), connectivity=8)
        for li in range(1, num_l):
            if int(stats[li, cv2.CC_STAT_AREA]) >= pocket_min_px:
                ext_bg |= (lbls == li)

    # Exact Euclidean distance from exterior/pocket pure-white background into foreground
    d_in = distance_transform_edt(~ext_bg).astype(np.float32)

    # `d_in >= 1.45` lands SMACK on thin 1.2-2.0px anime ink outlines (NEVER skipping past the outline
    # into pale silver hair fill!). Strictly inside the 1.45px anti-aliased fringe, solve exact
    # closed-form white-matte alpha: C_obs = a * C_ink + (1 - a) * 255!
    solid_ink = d_in >= 1.45
    if not np.any(solid_ink):
        return np.where(~ext_bg, 255, 0).astype(np.uint8)

    _, (iy, ix) = distance_transform_edt(~solid_ink, return_indices=True)
    alpha_f = np.where(solid_ink, 1.0, 0.0).astype(np.float32)
    rim = (d_in > 0.0) & (~solid_ink)
    if np.any(rim):
        c_obs = rgb_f[rim]
        c_ink = rgb_f[iy[rim], ix[rim]]
        v_obs = 255.0 - c_obs
        v_ink = 255.0 - c_ink
        denom = np.sum(v_ink * v_ink, axis=1)
        a_proj = np.where(denom > 64.0, np.sum(v_obs * v_ink, axis=1) / np.maximum(denom, 1.0), 0.0)
        a_clean = np.clip((a_proj - 0.10) / 0.85, 0.0, 1.0)
        alpha_f[rim] = a_clean
    return np.clip(np.round(alpha_f * 255.0), 0, 255).astype(np.uint8)


def defringe_white_matte(rgba: np.ndarray, *, rim_px: int = 3, bleed_px: int = 10) -> np.ndarray:
    """Exact closed-form white-matte color decontamination + Live2D Cubism RGB texture dilation!

    1. Preserves 100% of solid (`alpha >= 246`) artist-drawn anime ink outlines intact (ZERO erosion!).
    2. Replaces white-contaminated RGB on semi-transparent AA boundary pixels (`0 < alpha < 246`) with
       their exact nearest opaque outline/interior color `C_ink` (matching the exact `C_obs = a*C_ink + (1-a)*255`
       inverse so compositing over dark navy fabric produces ZERO milky-white halo and ZERO sawtooth!).
    3. Bleeds `C_ink` outward across `bleed_px` transparent (`alpha == 0`) exterior pixels so GPU bilinear
       filtering under zoom, rotation, or mesh warp NEVER averages `(255,255,255,0)` white into edges!
    """
    out = rgba.copy()
    alpha = out[:, :, 3]
    fg = alpha > 8
    if not np.any(fg) or np.all(fg):
        return out

    # Solid interior/outline pixels (`alpha >= 246`) are our exact clean color seeds `C_ink`
    solid_mask = alpha >= 246
    if not np.any(solid_mask):
        return out

    rgb_f = out[:, :, :3].astype(np.float32)
    lum = 0.299 * rgb_f[:, :, 0] + 0.587 * rgb_f[:, :, 1] + 0.114 * rgb_f[:, :, 2]
    chroma = rgb_f.max(axis=2) - rgb_f.min(axis=2)

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    eroded_1 = cv2.erode(solid_mask.astype(np.uint8) * 255, kernel, iterations=1) > 127
    # Exclude ONLY genuine exterior pure-white matte dust right on the outermost 1px of solid_mask
    # (NEVER treat dark ink outlines as fringe — keep 100% of dark outlines as clean seeds!)
    outer_solid_white = solid_mask & (~eroded_1) & (lum > 236.0) & (chroma < 16.0)
    clean_seeds = solid_mask & (~outer_solid_white)
    if not np.any(clean_seeds):
        clean_seeds = solid_mask

    dist_seed, (src_y, src_x) = distance_transform_edt(~clean_seeds, return_indices=True)

    # 1. Decontaminate ALL semi-transparent AA pixels (`0 < alpha < 246`) + outer pure-white dust
    #    by assigning exact un-blended `C_ink` (since alpha ALREADY holds the exact coverage `a`!)
    fix_fg = ((alpha > 0) & (alpha < 246)) | outer_solid_white
    if np.any(fix_fg):
        out[:, :, :3][fix_fg] = out[:, :, :3][src_y[fix_fg], src_x[fix_fg]]

    # 2. Live2D Cubism Texture Dilation: bleed `C_ink` outward into transparent (`alpha == 0`) pixels
    #    within `bleed_px` so GPU bilinear filtering NEVER bleeds `(255,255,255)` white halos!
    bleed_zone = (alpha == 0) & (dist_seed <= float(bleed_px))
    if np.any(bleed_zone):
        out[:, :, :3][bleed_zone] = out[:, :, :3][src_y[bleed_zone], src_x[bleed_zone]]
    return out


def punch_interior_white_pockets(
    rgba: np.ndarray,
    *,
    min_channel: int = 236,
    max_chroma: int = 16,
    min_pocket_px: int = 24,
) -> np.ndarray:
    """Remove enclosed pure-white (`#FFFFFF`) studio background pockets trapped inside hair loops
    (e.g. between side-hair and twintails on AI-generated back hair) and defringe their boundaries."""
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
        return defringe_white_matte(out)
    kill = np.zeros(out.shape[:2], dtype=np.uint8)
    for lbl in range(1, num_labels):
        if int(stats[lbl, cv2.CC_STAT_AREA]) >= min_pocket_px:
            kill[labels == lbl] = 255
    if np.any(kill):
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        kill = cv2.dilate(kill, kernel, iterations=1)
        out[:, :, 3] = np.where(kill > 0, 0, out[:, :, 3])
    return defringe_white_matte(out)


def align_image_to_reference(
    ai_rgba: np.ndarray,
    ref_rgba: np.ndarray,
    *,
    anchor_mask: np.ndarray | None = None,
    motion_mode: str = "affine",
    part_mode: bool = False,
) -> tuple[np.ndarray, dict]:
    """Sub-pixel ECC alignment of `ai_rgba` to `ref_rgba` using edge/luminance features.

    When `part_mode=True` (for isolated AI parts such as FrontHair, Capelet, Skirt, Arms, Legs),
    ECC sets `template=ai` and `input=ref` with `inputMask` on the opaque pixels of `ai` itself.
    This prevents background/other-part leakage and supports coarse-to-fine convergence even for
    small isolated parts inside a full-body canvas. Returns `(aligned_rgba, metrics)`.
    """
    h, w = ref_rgba.shape[:2]
    if ai_rgba.shape[:2] != (h, w):
        ai_rgba = cv2.resize(ai_rgba, (w, h), interpolation=cv2.INTER_LANCZOS4)

    def _to_edge_gray(rgba: np.ndarray) -> np.ndarray:
        a = rgba[:, :, 3:4].astype(np.float32) / 255.0
        comp = rgba[:, :, :3].astype(np.float32) * a + 255.0 * (1.0 - a)
        gray = cv2.cvtColor(np.clip(comp, 0, 255).astype(np.uint8), cv2.COLOR_RGB2GRAY)
        return gray.astype(np.float32) / 255.0

    def _to_comp_rgb(rgba: np.ndarray) -> np.ndarray:
        a = rgba[:, :, 3:4].astype(np.float32) / 255.0
        return (rgba[:, :, :3].astype(np.float32) * a + 255.0 * (1.0 - a)) / 255.0

    ref_g = _to_edge_gray(ref_rgba)
    ai_g = _to_edge_gray(ai_rgba)
    ref_rgb = _to_comp_rgb(ref_rgba)
    ai_rgb = _to_comp_rgb(ai_rgba)

    # Stage 1: Coarse initialization
    sw, sh = w // 2, h // 2
    ref_s = cv2.resize(ref_g, (sw, sh), interpolation=cv2.INTER_AREA)
    ai_s = cv2.resize(ai_g, (sw, sh), interpolation=cv2.INTER_AREA)

    mask_full = (anchor_mask > 0).astype(np.uint8) * 255 if anchor_mask is not None else None
    mask_s = cv2.resize(mask_full, (sw, sh), interpolation=cv2.INTER_NEAREST) if mask_full is not None else None

    tmpl_s, inp_s = (ai_s, ref_s) if part_mode else (ref_s, ai_s)

    # Measure baseline on the EXACT SAME pixel set that post-warp validation uses!
    if part_mode:
        sel_before = ai_rgba[:, :, 3] > 160
    elif mask_full is not None:
        sel_before = mask_full > 0
    else:
        sel_before = np.ones((h, w), dtype=bool)
    if int(np.count_nonzero(sel_before)) >= 64 and np.std(ai_g[sel_before]) > 1e-6 and np.std(ref_g[sel_before]) > 1e-6:
        cc_before = float(np.corrcoef(ai_g[sel_before], ref_g[sel_before])[0, 1])
        mae_before = float(np.abs(ai_rgb[sel_before] - ref_rgb[sel_before]).mean())
    else:
        cc_before = float(np.corrcoef(tmpl_s.ravel(), inp_s.ravel())[0, 1])
        mae_before = float(np.abs(ai_rgb - ref_rgb).mean())

    warp = np.eye(2, 3, dtype=np.float32)
    mode = cv2.MOTION_AFFINE if motion_mode == "affine" else cv2.MOTION_EUCLIDEAN
    criteria_fine = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 180, 1e-5)

    max_shift = max(80.0, 0.12 * max(w, h))
    aligned_ok = False
    cc_after = cc_before
    s_init = 1.0

    if part_mode and mask_full is not None and int(np.count_nonzero(mask_full)) >= 128:
        # Global optimum search via multi-scale 3-channel RGB masked TM_SQDIFF at 4x downscale
        sc_ds = 0.25
        ref_c = cv2.resize(ref_rgb, None, fx=sc_ds, fy=sc_ds, interpolation=cv2.INTER_AREA)
        ai_c = cv2.resize(ai_rgb, None, fx=sc_ds, fy=sc_ds, interpolation=cv2.INTER_AREA)
        fg_full = (ai_rgba[:, :, 3] > 160).astype(np.uint8) * 255
        mask_c = cv2.resize(fg_full, (ai_c.shape[1], ai_c.shape[0]), interpolation=cv2.INTER_NEAREST)
        ys, xs = np.where(mask_c > 0)
        if len(ys) >= 16:
            y0, y1, x0, x1 = int(ys.min()), int(ys.max()) + 1, int(xs.min()), int(xs.max()) + 1
            tmpl0 = ai_c[y0:y1, x0:x1]
            tmask0 = (mask_c[y0:y1, x0:x1] > 0).astype(np.float32)
            best = (1e18, 1.0, 0.0, 0.0)
            rh, rw = ref_c.shape[:2]
            max_dc = max(20, int(round(max_shift * sc_ds)))
            for s in np.linspace(0.92, 1.08, 17):
                tw = max(4, int(round(tmpl0.shape[1] * s)))
                th = max(4, int(round(tmpl0.shape[0] * s)))
                if tw >= rw or th >= rh:
                    continue
                t_s = cv2.resize(tmpl0, (tw, th), interpolation=cv2.INTER_AREA)
                m_s = (cv2.resize(tmask0, (tw, th), interpolation=cv2.INTER_NEAREST) > 0.5).astype(np.float32)
                m_sum = float(m_s.sum())
                if m_sum < 16.0:
                    continue
                m_s3 = np.repeat(m_s[:, :, None], 3, axis=2)
                cx0 = max(0, min(rw - tw, int(round(x0 + (tmpl0.shape[1] - tw) * 0.5))))
                cy0 = max(0, min(rh - th, int(round(y0 + (tmpl0.shape[0] - th) * 0.5))))
                rx0, rx1 = max(0, cx0 - max_dc), min(rw, cx0 + tw + max_dc)
                ry0, ry1 = max(0, cy0 - max_dc), min(rh, cy0 + th + max_dc)
                roi = ref_c[ry0:ry1, rx0:rx1]
                if roi.shape[0] < th or roi.shape[1] < tw:
                    continue
                res = cv2.matchTemplate(roi, t_s, cv2.TM_SQDIFF, mask=m_s3)
                min_val, _, min_loc, _ = cv2.minMaxLoc(res)
                mse = float(min_val) / (m_sum * 3.0)
                if mse < best[0]:
                    tx_c = (rx0 + min_loc[0]) - s * x0
                    ty_c = (ry0 + min_loc[1]) - s * y0
                    best = (mse, float(s), float(tx_c), float(ty_c))
            if best[0] < 1e17:
                _, s_init, tx_c, ty_c = best
                warp = np.array([[s_init, 0.0, tx_c * 2.0], [0.0, s_init, ty_c * 2.0]], dtype=np.float32)

    try:
        # Stage 2: Fine 2x affine/euclidean registration from Stage 1 optimum
        warp_ecc = warp.copy()
        try:
            cc_ecc, warp_ecc = cv2.findTransformECC(
                tmpl_s, inp_s, warp_ecc, mode, criteria_fine, inputMask=mask_s, gaussFiltSize=5
            )
            sx_e = float(np.hypot(warp_ecc[0, 0], warp_ecc[1, 0]))
            sy_e = float(np.hypot(warp_ecc[0, 1], warp_ecc[1, 1]))
            if 0.88 <= sx_e <= 1.12 and 0.88 <= sy_e <= 1.12:
                warp = warp_ecc
                cc_after = float(cc_ecc)
        except cv2.error:
            pass

        # Measure actual masked correlation & RGB MAE on the EXACT SAME pixel set as baseline!
        warp_full_cand = warp.copy()
        warp_full_cand[0, 2] *= 2.0
        warp_full_cand[1, 2] *= 2.0
        inv_flag = 0 if part_mode else cv2.WARP_INVERSE_MAP
        test_g = cv2.warpAffine(ai_g, warp_full_cand, (w, h), flags=cv2.INTER_LINEAR | inv_flag, borderMode=cv2.BORDER_CONSTANT, borderValue=1.0)
        test_rgb = cv2.warpAffine(ai_rgb, warp_full_cand, (w, h), flags=cv2.INTER_LINEAR | inv_flag, borderMode=cv2.BORDER_CONSTANT, borderValue=(1.0, 1.0, 1.0))
        test_a = cv2.warpAffine(ai_rgba[:, :, 3], warp_full_cand, (w, h), flags=cv2.INTER_NEAREST | inv_flag, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        if part_mode:
            sel_f = test_a > 160
        elif mask_full is not None:
            sel_f = mask_full > 0
        else:
            sel_f = np.ones((h, w), dtype=bool)
        if int(np.count_nonzero(sel_f)) >= 64 and np.std(test_g[sel_f]) > 1e-6 and np.std(ref_g[sel_f]) > 1e-6:
            cc_meas = float(np.corrcoef(test_g[sel_f], ref_g[sel_f])[0, 1])
            mae_after = float(np.abs(test_rgb[sel_f] - ref_rgb[sel_f]).mean())
        else:
            cc_meas = cc_after
            mae_after = mae_before

        sx = float(np.hypot(warp[0, 0], warp[1, 0]))
        sy = float(np.hypot(warp[0, 1], warp[1, 1]))
        if mask_full is not None and int(np.count_nonzero(mask_full)) >= 64:
            ys_f, xs_f = np.where(mask_full > 0)
            cx_m, cy_m = float(xs_f.mean()), float(ys_f.mean())
            dx_c = (warp_full_cand[0, 0] * cx_m + warp_full_cand[0, 1] * cy_m + warp_full_cand[0, 2]) - cx_m
            dy_c = (warp_full_cand[1, 0] * cx_m + warp_full_cand[1, 1] * cy_m + warp_full_cand[1, 2]) - cy_m
        else:
            dx_c = float(warp_full_cand[0, 2])
            dy_c = float(warp_full_cand[1, 2])

        improved = (cc_meas > cc_before + 0.002) or (mae_after < mae_before - 0.003 and cc_meas >= cc_before - 0.01)
        if (
            improved
            and 0.88 <= sx <= 1.12
            and 0.88 <= sy <= 1.12
            and abs(dx_c) <= max_shift
            and abs(dy_c) <= max_shift
        ):
            aligned_ok = True
            cc_after = cc_meas
        else:
            warp = np.eye(2, 3, dtype=np.float32)
            cc_after = cc_before
    except cv2.error:
        warp = np.eye(2, 3, dtype=np.float32)

    warp_full = warp.copy()
    warp_full[0, 2] *= 2.0
    warp_full[1, 2] *= 2.0

    # Warp RGB and alpha cleanly:
    # - When part_mode=False: warp maps ref -> ai, so WARP_INVERSE_MAP warps ai -> ref.
    # - When part_mode=True:  warp maps ai -> ref, so forward warpAffine (no WARP_INVERSE_MAP) warps ai -> ref!
    if aligned_ok:
        inv_flag = 0 if part_mode else cv2.WARP_INVERSE_MAP
        warped_rgb = cv2.warpAffine(
            ai_rgba[:, :, :3],
            warp_full,
            (w, h),
            flags=cv2.INTER_LANCZOS4 | inv_flag,
            borderMode=cv2.BORDER_REPLICATE,
        )
        warped_a = cv2.warpAffine(
            ai_rgba[:, :, 3],
            warp_full,
            (w, h),
            flags=cv2.INTER_LINEAR | inv_flag,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=0,
        )
        out = np.dstack([warped_rgb, warped_a])
    else:
        out = ai_rgba.copy()

    return out, {
        "aligned": aligned_ok,
        "part_mode": part_mode,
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
    # Drop white-halo sliver paths on the exterior rim when tracing on white-cutout RGBA!
    alpha = np.asarray(im)[:, :, 3] > 24
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    inner_core = cv2.erode(alpha.astype(np.uint8) * 255, kernel, iterations=2) > 127
    from .svg_split import _sample_svg_path, parse_hex_rgb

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
        core_hits = sum(
            1
            for px, py in samples
            if inner_core[min(h - 1, max(0, int(round(py)))), min(w - 1, max(0, int(round(px))))]
        )
        r, g, b = parse_hex_rgb(fill)
        is_white_rim_sliver = (
            (core_hits / len(samples) < 0.25)
            and (min(r, g, b) >= 220)
            and (max(r, g, b) - min(r, g, b) <= 22)
        )
        if hits / len(samples) < 0.30 or is_white_rim_sliver or (fill.lower() in ("#808080", "#808000") and hits / len(samples) < 0.8):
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
    region: str = "auto",
    vectorize_svg: Path | None = None,
    rasterize_svg: bool = False,
    punch_pockets_below_y: int | None = None,
) -> dict:
    """Cut out white background, sub-pixel align to reference illustration, defringe, and optionally export SVG.

    - `region="auto"` (recommended for ANY isolated AI part — FrontHair, Capelet, Torso, Skirt, Arms, Legs, etc.):
      automatically anchors ECC registration on the opaque foreground pixels of `ai_img` itself (`part_mode=True`),
      working universally across bust-up AND full-body framings without hardcoded bounding boxes!
    - By default (`rasterize_svg=False`), `out_png_path` keeps the full-precision silky-smooth aligned
      AI raster so soft anime gradients and fine hair shading are NEVER posterized into pointillism ("点描").
    """
    ref_rgba = np.array(Image.open(ref_png_path).convert("RGBA"), dtype=np.uint8)
    h, w = ref_rgba.shape[:2]

    ai_im = Image.open(ai_img_path).convert("RGBA")
    if ai_im.size != (w, h):
        ai_im = ai_im.resize((w, h), Image.Resampling.LANCZOS)
    ai_arr = np.array(ai_im, dtype=np.uint8)
    if ai_arr[:, :, 3].min() >= 250:
        ai_arr[:, :, 3] = cutout_white_background(
            ai_arr[:, :, :3], punch_pockets_below_y=punch_pockets_below_y
        )

    # Build region-specific unoccluded anchor mask for rock-solid ECC registration
    yy, xx = np.mgrid[0:h, 0:w]
    part_mode = False
    anchor = np.ones((h, w), dtype=np.uint8)
    if region == "auto":
        # Universal isolated-part anchor: lock strictly onto the isolated AI part's own foreground pixels (+3px edge ring)
        fg_u8 = (ai_arr[:, :, 3] > 160).astype(np.uint8) * 255
        if int(np.count_nonzero(fg_u8)) >= 200:
            kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
            anchor = (cv2.dilate(fg_u8, kernel, iterations=1) > 127).astype(np.uint8)
            part_mode = True
    elif region == "body":
        anchor = ((xx >= int(w * 0.42)) & (yy >= int(h * 0.56))).astype(np.uint8)
    elif region == "face":
        anchor = ((xx >= int(w * 0.30)) & (xx <= int(w * 0.70)) & (yy >= int(h * 0.38)) & (yy <= int(h * 0.54))).astype(np.uint8)
    elif region == "backhair":
        anchor = (((xx <= int(w * 0.28)) | (xx >= int(w * 0.72))) & (yy >= int(h * 0.14)) & (yy <= int(h * 0.86))).astype(np.uint8)
    elif region == "fronthair":
        # Use universal auto foreground mask so fronthair works on BOTH bust-up AND full-body framings!
        fg_u8 = (ai_arr[:, :, 3] > 160).astype(np.uint8) * 255
        if int(np.count_nonzero(fg_u8)) >= 200:
            kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
            anchor = (cv2.dilate(fg_u8, kernel, iterations=1) > 127).astype(np.uint8)
            part_mode = True

    aligned, metrics = align_image_to_reference(ai_arr, ref_rgba, anchor_mask=anchor, part_mode=part_mode)
    # Never auto-punch interior bright white highlights on silver/light hair — only defringe exterior white matte!
    aligned = defringe_white_matte(aligned, rim_px=3)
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
        if rasterize_svg:
            png_bytes = resvg_py.svg_to_bytes(svg_path=str(vectorize_svg), width=w, height=h, skip_system_fonts=True)
            vec_arr = np.array(Image.open(BytesIO(png_bytes)).convert("RGBA"), dtype=np.uint8)
            vec_arr = defringe_white_matte(vec_arr, rim_px=2)
            Image.fromarray(vec_arr, "RGBA").save(out_png_path)
        result["out_svg"] = str(vectorize_svg)
    return result
