"""Stage 2: Asset hygiene, bright-interior inpainting, residue scrubbing, shared
mathematical eye/mouth curve extraction, and enhanced PSD assembly.
"""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw

from .schema import LayerImage, enforce_anatomical_z_order, load_layers_from_source, write_psd


def eval_poly2(c: list[float], u: float) -> float:
    return c[0] * u * u + c[1] * u + c[2]


def eye_rest_curves(eye: dict, x: float) -> tuple[float, float]:
    u = max(-1.15, min(1.15, (x - eye["xc"]) / max(eye["hw"], 1.0)))
    yu = eval_poly2(eye["c_up"], u)
    yl = eval_poly2(eye["c_lo"], u)
    if yl < yu + 2.0:
        mid = 0.5 * (yu + yl)
        yu, yl = mid - 1.0, mid + 1.0
    return yu, yl


def eye_target_curves(eye: dict, x: float, open_v: float, smile_v: float) -> tuple[float, float]:
    """Single shared curve for sclera, upper/lower lash, crease, and eyelid_skin."""
    u = max(-1.15, min(1.15, (x - eye["xc"]) / max(eye["hw"], 1.0)))
    yu_rest, yl_rest = eye_rest_curves(eye, x)
    eye_h = max(4.0, yl_rest - yu_rest)
    arch = max(0.0, 1.0 - u * u)
    smile_lift = 0.30 * eye_h * smile_v * arch
    y_close = 0.30 * yu_rest + 0.70 * yl_rest + 0.05 * eye_h * (1.0 - arch) - smile_lift

    if open_v >= 1.0:
        extra = open_v - 1.0
        yu = yu_rest - 0.50 * eye_h * extra * (0.4 + 0.6 * arch)
        yl = yl_rest + 0.25 * eye_h * extra * (0.4 + 0.6 * arch) - 0.20 * eye_h * smile_v * arch
        return yu, yl

    t = max(0.0, min(1.0, open_v))
    yu = y_close + (yu_rest - y_close) * t
    yl_open = yl_rest - 0.20 * eye_h * smile_v * arch
    yl = y_close + (yl_open - y_close) * (t**0.85)
    return yu, yl


def mouth_rest_curves(mouth: dict, x: float) -> tuple[float, float]:
    u = max(-1.15, min(1.15, (x - mouth["xc"]) / max(mouth["hw"], 1.0)))
    dome = max(0.0, 1.0 - u * u)
    h_rest = mouth["h_open"]
    y_up = mouth["y_mid"] - 0.22 * h_rest - 0.10 * h_rest * dome
    y_lo = y_up + h_rest * (dome**0.78)
    return y_up, y_lo


def mouth_target_curves(mouth: dict, x: float, open_v: float, form_v: float) -> tuple[float, float, float]:
    u = max(-1.15, min(1.15, (x - mouth["xc"]) / max(mouth["hw"], 1.0)))
    dome = max(0.0, 1.0 - u * u)
    h_base = mouth["h_open"]

    w_scale = 1.0 + 0.08 * form_v - (0.36 * open_v if form_v < 0 else 0.0) * (-form_v)
    if open_v < 0.05:
        w_scale = 0.84 + 0.14 * form_v
    tx = mouth["xc"] + (x - mouth["xc"]) * w_scale

    corner_lift = -0.16 * h_base * form_v * (u * u)
    center_dip = 0.10 * h_base * form_v * dome
    y_closed = mouth["y_mid"] + center_dip + corner_lift

    if open_v <= 0.001:
        return tx, y_closed, y_closed

    h_open = h_base * (1.0 + 0.12 * max(0.0, form_v) + 0.15 * max(0.0, -form_v)) * open_v
    y_up = y_closed - 0.25 * h_base * open_v * (0.45 + 0.55 * dome)
    y_lo = y_up + h_open * (dome**0.78)
    return tx, y_up, y_lo


def _measure_eye(side: str, by_slot: dict[str, LayerImage], h: int) -> dict | None:
    sc_l = by_slot.get(f"eye_{side}_sclera")
    up_l = by_slot.get(f"eye_{side}_eyelash_upper")
    if sc_l is None or up_l is None:
        return None
    sc = sc_l.rgba
    up = up_l.rgba
    sk_l = by_slot.get(f"eye_{side}_eyelid_skin")
    lo_l = by_slot.get(f"eye_{side}_eyelash_lower")

    sc_xs = np.where(sc[:, :, 3].max(axis=0) > 60)[0]
    if len(sc_xs) < 6:
        return None
    x_min, x_max = int(sc_xs.min()), int(sc_xs.max())
    up_xs = np.where(up[:, :, 3].max(axis=0) > 30)[0]
    xs_all = [x_min, x_max]
    if len(up_xs):
        xs_all.extend([int(up_xs.min()), int(up_xs.max())])
    for extra in (sk_l, lo_l):
        if extra is not None:
            ex = np.where(extra.rgba[:, :, 3].max(axis=0) > 30)[0]
            if len(ex):
                xs_all.extend([int(ex.min()), int(ex.max())])

    bx0 = min(xs_all) - 4
    bx1 = max(xs_all) + 4

    xs_fit, y_up_fit, y_lo_fit = [], [], []
    for x in range(x_min + 2, x_max - 1):
        sc_ys = np.where(sc[:, x, 3] > 60)[0]
        if len(sc_ys) < 4:
            continue
        xs_fit.append(float(x))
        y_up_fit.append(float(sc_ys.min()))
        y_lo_fit.append(float(sc_ys.max()))
    if len(xs_fit) < 4:
        return None

    xc = 0.5 * (x_min + x_max)
    hw = max(1.0, 0.5 * (x_max - x_min))
    u_arr = (np.array(xs_fit) - xc) / hw
    c_up = np.polyfit(u_arr, np.array(y_up_fit), 2).tolist()
    c_lo = np.polyfit(u_arr, np.array(y_lo_fit), 2).tolist()

    # Vertical bounds encompassing crease + eyelid_skin + lashes
    ys_all = [min(y_up_fit), max(y_lo_fit)]
    for l_item in (up_l, lo_l, sk_l, by_slot.get(f"eye_{side}_eyelid_crease")):
        if l_item is not None:
            ey = np.where(l_item.rgba[:, :, 3].max(axis=1) > 25)[0]
            if len(ey):
                ys_all.extend([int(ey.min()), int(ey.max())])
    by0 = max(0.0, float(min(ys_all)) - 6.0)
    by1 = min(float(h - 1), float(max(ys_all)) + 6.0)

    return {
        "side": side,
        "xc": float(xc),
        "hw": float(hw),
        "x_min": x_min,
        "x_max": x_max,
        "bx0": float(bx0),
        "bx1": float(bx1),
        "by0": by0,
        "by1": by1,
        "c_up": c_up,
        "c_lo": c_lo,
    }


def _clean_cheek_blush(blush: np.ndarray, eye: dict, scrub_pad: int = 8) -> np.ndarray:
    """Remove dark lower-eyelash / shadow residue baked onto cheek_blush under the eye."""
    out = blush.copy()
    h, w = out.shape[:2]
    x0 = max(0, int(eye["bx0"]) - 4)
    x1 = min(w, int(eye["bx1"]) + 4)
    for x in range(x0, x1):
        _, yl = eye_rest_curves(eye, float(x))
        y0 = max(0, int(yl) - 4)
        y1 = min(h, int(yl) + scrub_pad)
        for y in range(y0, y1):
            a = int(out[y, x, 3])
            if a == 0:
                continue
            r, g, b = int(out[y, x, 0]), int(out[y, x, 1]), int(out[y, x, 2])
            luma = 0.299 * r + 0.587 * g + 0.114 * b
            # Blush is warm/bright peach-pink; lash/shadow residue is darker or cool-purple
            if luma < 185 or (r < g + 10 and luma < 220):
                out[y, x, 3] = 0
    return out


def _clean_eyelid_skin(eyelid: np.ndarray, eye: dict) -> np.ndarray:
    """Scrub isolated dark lineart specks on outer temple edges of eyelid_skin."""
    out = eyelid.copy()
    h, w = out.shape[:2]
    x0 = max(0, int(eye["bx0"]) - 8)
    x1 = min(w, int(eye["bx1"]) + 8)
    y0 = max(0, int(eye["by0"]) - 6)
    y1 = min(h, int(eye["by1"]) + 6)
    sub = out[y0:y1, x0:x1]
    luma = 0.299 * sub[:, :, 0] + 0.587 * sub[:, :, 1] + 0.114 * sub[:, :, 2]
    dark = (sub[:, :, 3] > 15) & (luma < 150)
    sub[:, :, 3][dark] = 0
    out[y0:y1, x0:x1] = sub
    return out


def _polish_sclera_tuck(sclera: np.ndarray, eye: dict, tuck_px: float = 1.5) -> np.ndarray:
    """Tuck sclera slightly inside the shared upper/lower curves so zero white leaks past lashes."""
    out = sclera.copy()
    h, w = out.shape[:2]
    for x in range(max(0, int(eye["bx0"])), min(w, int(eye["bx1"]) + 1)):
        yu, yl = eye_rest_curves(eye, float(x))
        ys = np.where(out[:, x, 3] > 0)[0]
        if len(ys) == 0:
            continue
        top_cut = int(round(yu + tuck_px))
        bot_cut = int(round(yl - tuck_px))
        out[: max(0, top_cut), x, 3] = 0
        if bot_cut < h:
            out[max(0, bot_cut + 1) :, x, 3] = 0
    return out


def _sample_skin_color(face_base: np.ndarray) -> np.ndarray:
    a = face_base[:, :, 3] > 220
    if not a.any():
        return np.array([252.0, 232.0, 220.0], dtype=np.float32)
    rgb = face_base[:, :, :3][a].astype(np.float32)
    luma = 0.299 * rgb[:, 0] + 0.587 * rgb[:, 1] + 0.114 * rgb[:, 2]
    bright = rgb[luma >= np.percentile(luma, 50)]
    return np.median(bright, axis=0) if len(bright) else np.median(rgb, axis=0)


def _inpaint_face_holes(face_base: np.ndarray, eyes: dict[str, dict]) -> np.ndarray:
    """Fill any transparent eye/mouth holes on face_base using bright interior skin pixels only."""
    out = face_base.copy()
    h, w = out.shape[:2]
    skin = _sample_skin_color(out)
    for eye in eyes.values():
        x0 = max(0, int(eye["x_min"]) - 2)
        x1 = min(w, int(eye["x_max"]) + 3)
        y0 = max(0, int(eye["by0"]))
        y1 = min(h, int(eye["by1"]) + 1)
        patch = out[y0:y1, x0:x1]
        holes = patch[:, :, 3] < 245
        if holes.any():
            patch[holes, 0] = int(round(skin[0]))
            patch[holes, 1] = int(round(skin[1]))
            patch[holes, 2] = int(round(skin[2]))
            patch[holes, 3] = 255
            out[y0:y1, x0:x1] = patch
    return out


def _synthesize_4layer_mouth(
    w: int,
    h: int,
    mouth: dict,
    skin_rgb: np.ndarray,
    lip_rgb: tuple[int, int, int] = (152, 92, 96),
) -> dict[str, np.ndarray]:
    """Synthesize a clean 4-layer shared-curve mouth (cavity, tongue, upper_lip, lower_lip) at 4x SS."""
    ss = 4
    bx0, by0 = max(0, int(mouth["bx0"]) - 4), max(0, int(mouth["by0"]) - 4)
    bx1, by1 = min(w, int(mouth["bx1"]) + 4), min(h, int(mouth["by1"]) + 4)
    lw, lh = max(16, bx1 - bx0), max(16, by1 - by0)
    sw, sh = lw * ss, lh * ss

    xs = np.linspace(mouth["xc"] - mouth["hw"], mouth["xc"] + mouth["hw"], 49)
    up_pts = []
    lo_pts = []
    for x in xs:
        yu, yl = mouth_rest_curves(mouth, float(x))
        up_pts.append(((x - bx0) * ss, (yu - by0) * ss))
        lo_pts.append(((x - bx0) * ss, (yl - by0) * ss))
    poly = up_pts + lo_pts[::-1]

    def finish(im_hi: Image.Image) -> np.ndarray:
        arr = np.array(im_hi, dtype=np.uint8)
        af = arr[:, :, 3:4].astype(np.float32) / 255.0
        premul = np.concatenate([arr[:, :, :3].astype(np.float32) * af, arr[:, :, 3:4].astype(np.float32)], axis=2)
        down = cv2.resize(premul, (lw, lh), interpolation=cv2.INTER_AREA)
        da = np.maximum(down[:, :, 3:4] / 255.0, 1e-6)
        unpremul = np.where(down[:, :, 3:4] > 0.5, down[:, :, :3] / da, 0.0)
        canvas = np.zeros((h, w, 4), dtype=np.uint8)
        canvas[by0:by1, bx0:bx1, :3] = np.clip(np.round(unpremul), 0, 255).astype(np.uint8)
        canvas[by0:by1, bx0:bx1, 3] = np.clip(np.round(down[:, :, 3]), 0, 255).astype(np.uint8)
        return canvas

    # Cavity + subtle upper teeth strip
    cav = Image.new("RGBA", (sw, sh), (0, 0, 0, 0))
    dc = ImageDraw.Draw(cav)
    dc.polygon(poly, fill=(196, 108, 112, 255))
    teeth_lo = [(x, y + mouth["h_open"] * 0.24 * ss) for x, y in up_pts]
    dc.polygon(up_pts + teeth_lo[::-1], fill=(255, 250, 248, 255))

    # Tongue
    tng = Image.new("RGBA", (sw, sh), (0, 0, 0, 0))
    dt = ImageDraw.Draw(tng)
    txc = (mouth["xc"] - bx0) * ss
    tyc = (mouth["y_mid"] + mouth["h_open"] * 0.42 - by0) * ss
    trx = mouth["hw"] * 0.72 * ss
    try_ = mouth["h_open"] * 0.42 * ss
    dt.ellipse((txc - trx, tyc - try_, txc + trx, tyc + try_), fill=(232, 138, 144, 255))

    # Upper lip with feathered skin apron above
    skin_u8 = tuple(int(np.clip(round(c), 0, 255)) for c in skin_rgb)
    up_im = Image.new("RGBA", (sw, sh), (0, 0, 0, 0))
    du = ImageDraw.Draw(up_im)
    apron_top = [(x, y - 5.0 * ss) for x, y in up_pts]
    du.polygon(apron_top + up_pts[::-1], fill=(*skin_u8, 255))
    du.line(up_pts, fill=(*lip_rgb, 255), width=max(3, int(round(1.7 * ss))), joint="curve")

    # Lower lip with feathered skin apron below
    lo_im = Image.new("RGBA", (sw, sh), (0, 0, 0, 0))
    dl = ImageDraw.Draw(lo_im)
    apron_bot = [(x, y + 4.5 * ss) for x, y in lo_pts]
    dl.polygon(lo_pts + apron_bot[::-1], fill=(*skin_u8, 255))
    lo_col = (min(255, lip_rgb[0] + 32), min(255, lip_rgb[1] + 28), min(255, lip_rgb[2] + 26))
    dl.line(lo_pts, fill=(*lo_col, 240), width=max(2, int(round(1.2 * ss))), joint="curve")

    return {
        "mouth_cavity": finish(cav),
        "mouth_tongue": finish(tng),
        "mouth_upper_lip": finish(up_im),
        "mouth_lower_lip": finish(lo_im),
    }


def _estimate_mouth(by_slot: dict[str, LayerImage], eyes: dict[str, dict], w: int, h: int) -> dict:
    m_layer = by_slot.get("mouth_cavity") or by_slot.get("mouth_closed") or by_slot.get("mouth_upper_lip")
    if m_layer is not None:
        ys, xs = np.where(m_layer.rgba[:, :, 3] > 35)
        if len(xs) > 10:
            xc = 0.5 * (float(xs.min()) + float(xs.max()))
            hw = max(8.0, 0.5 * (float(xs.max()) - float(xs.min())))
            ym = 0.5 * (float(ys.min()) + float(ys.max()))
            h_open = max(hw * 0.85, float(ys.max()) - float(ys.min()))
            return {
                "xc": xc,
                "hw": hw,
                "y_mid": ym,
                "h_open": h_open,
                "bx0": xc - hw * 1.45,
                "bx1": xc + hw * 1.45,
                "by0": ym - h_open * 0.95,
                "by1": ym + h_open * 1.35,
            }
    # Fallback from eye geometry
    if "R" in eyes and "L" in eyes:
        xc = 0.5 * (eyes["R"]["xc"] + eyes["L"]["xc"])
        span = abs(eyes["L"]["xc"] - eyes["R"]["xc"])
        eye_y = 0.5 * (eyes["R"]["by1"] + eyes["L"]["by1"])
        hw = max(8.0, span * 0.24)
        ym = eye_y + span * 0.42
        h_open = hw * 0.95
        return {
            "xc": xc,
            "hw": hw,
            "y_mid": ym,
            "h_open": h_open,
            "bx0": xc - hw * 1.45,
            "bx1": xc + hw * 1.45,
            "by0": ym - h_open * 0.95,
            "by1": ym + h_open * 1.35,
        }
    return {
        "xc": w * 0.5,
        "hw": w * 0.02,
        "y_mid": h * 0.22,
        "h_open": w * 0.018,
        "bx0": w * 0.47,
        "bx1": w * 0.53,
        "by0": h * 0.20,
        "by1": h * 0.24,
    }


def clean_and_build_psd(
    source: Path,
    out_dir: Path,
    *,
    stem: str = "model",
    blush_scrub_pad: int = 10,
    sclera_tuck_px: float = 1.5,
    synthesize_mouth: bool = True,
) -> tuple[Path, Path, dict]:
    """Stage 2 entrypoint: Clean assets, enforce anatomical z-order, extract shared curves,
    and write `<stem>_enhanced.psd` + `landmarks.json`."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    w, h, layers = load_layers_from_source(source)
    layers = enforce_anatomical_z_order(layers, sort_by_canonical=not (Path(source).is_file() and Path(source).suffix.lower() == ".psd"))
    by_slot = {l.slot: l for l in layers if l.slot is not None}

    eyes: dict[str, dict] = {}
    for side in ("R", "L"):
        measured = _measure_eye(side, by_slot, h)
        if measured is not None:
            eyes[side] = measured

    # Automated defect scrubbing
    for side, eye in eyes.items():
        if f"eye_{side}_sclera" in by_slot:
            by_slot[f"eye_{side}_sclera"].rgba = _polish_sclera_tuck(
                by_slot[f"eye_{side}_sclera"].rgba, eye, tuck_px=sclera_tuck_px
            )
        if f"cheek_blush_{side}" in by_slot:
            by_slot[f"cheek_blush_{side}"].rgba = _clean_cheek_blush(
                by_slot[f"cheek_blush_{side}"].rgba, eye, scrub_pad=blush_scrub_pad
            )
        if "cheek_blush" in by_slot:
            by_slot["cheek_blush"].rgba = _clean_cheek_blush(
                by_slot["cheek_blush"].rgba, eye, scrub_pad=blush_scrub_pad
            )
        if f"eye_{side}_eyelid_skin" in by_slot:
            by_slot[f"eye_{side}_eyelid_skin"].rgba = _clean_eyelid_skin(
                by_slot[f"eye_{side}_eyelid_skin"].rgba, eye
            )

    skin_rgb = np.array([252.0, 232.0, 220.0], dtype=np.float32)
    if "face_base" in by_slot:
        skin_rgb = _sample_skin_color(by_slot["face_base"].rgba)
        by_slot["face_base"].rgba = _inpaint_face_holes(by_slot["face_base"].rgba, eyes)

    mouth = _estimate_mouth(by_slot, eyes, w, h)
    has_4layer_mouth = all(k in by_slot for k in ("mouth_cavity", "mouth_upper_lip", "mouth_lower_lip"))
    if synthesize_mouth and not has_4layer_mouth:
        # Remove static closed mouth and replace with clean 4-layer shared-curve mouth
        lip_rgb = (152, 92, 96)
        if "mouth_closed" in by_slot:
            mc = by_slot["mouth_closed"].rgba
            m_px = mc[mc[:, :, 3] > 120][:, :3]
            if len(m_px):
                med = np.median(m_px, axis=0)
                lip_rgb = (int(med[0]), int(med[1]), int(med[2]))
            layers = [l for l in layers if l.slot != "mouth_closed"]
        synth = _synthesize_4layer_mouth(w, h, mouth, skin_rgb, lip_rgb=lip_rgb)
        for slot_name, z_val in (
            ("mouth_cavity", 450),
            ("mouth_tongue", 455),
            ("mouth_upper_lip", 460),
            ("mouth_lower_lip", 462),
        ):
            layers.append(
                LayerImage(
                    name=slot_name,
                    slot=slot_name,
                    category="mouth",
                    z_order=z_val,
                    rgba=synth[slot_name],
                    rig_group="mouth",
                )
            )
        layers = enforce_anatomical_z_order(layers, sort_by_canonical=False)

    # Record per-layer metadata (bbox, skin centerline candidates) for autorig
    layer_meta: list[dict] = []
    for l in layers:
        ys, xs = np.where(l.rgba[:, :, 3] > 24)
        if len(xs) == 0:
            continue
        bbox = [int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())]
        centerline = _trace_skin_centerline(l.rgba) if l.skin_candidate else None
        layer_meta.append(
            {
                "name": l.name,
                "slot": l.slot,
                "category": l.category,
                "rig_group": l.rig_group,
                "z_order": l.z_order,
                "bbox": bbox,
                "skin_candidate": bool(l.skin_candidate and centerline is not None),
                "skin_centerline_px": centerline,
            }
        )

    psd_path = out_dir / f"{stem}_enhanced.psd"
    write_psd(psd_path, w, h, [(l.name, l.rgba) for l in layers])

    landmarks = {
        "canvas": {"width": w, "height": h, "ppu": float(max(w, h)), "ox": w * 0.5, "oy": h * 0.5},
        "skin_rgb": [round(float(c), 1) for c in skin_rgb],
        "eyes": eyes,
        "mouth": mouth,
        "layers": layer_meta,
    }
    lm_path = out_dir / "landmarks.json"
    lm_path.write_text(json.dumps(landmarks, indent=2, ensure_ascii=False), encoding="utf-8")
    return psd_path, lm_path, landmarks


def _trace_skin_centerline(rgba: np.ndarray, segments: int = 5) -> list[list[float]] | None:
    """Extract a smooth root-to-tip centerline (in pixels) for long hair/ribbon/sleeve meshes."""
    mask = rgba[:, :, 3] > 40
    ys, xs = np.where(mask)
    if len(xs) < 120:
        return None
    y0, y1 = int(ys.min()), int(ys.max())
    x0, x1 = int(xs.min()), int(xs.max())
    span_y = y1 - y0
    span_x = x1 - x0
    if span_y < 60 or span_y < span_x * 1.15:
        return None
    pts: list[list[float]] = []
    for i in range(segments + 1):
        frac = 0.06 + 0.88 * (i / segments)
        yc = y0 + frac * span_y
        band_y0 = max(y0, int(yc - span_y * 0.05))
        band_y1 = min(y1 + 1, int(yc + span_y * 0.05) + 1)
        bx = np.where(mask[band_y0:band_y1, :])[1]
        if len(bx) == 0:
            xc = 0.5 * (x0 + x1)
        else:
            xc = float(np.median(bx))
        pts.append([round(xc, 2), round(yc, 2)])
    return pts
