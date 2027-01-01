"""Route B: Single-PNG faithful vector reconstruction using the 4-stage pipeline:
  1. Preprocess: transparent background cutout + gentle JPEG/noise cleanup
  2. Vectorize: VTracer (CLI v1.1 watershed/cutout/simplify if available, else Python `vtracer` Rust crate)
  3. Optimize: Optional SVGO v4 preserving IDs, paths, groups, and viewBox for animation
  4. Partition & Verify: Auto-assign traced paths into canonical Live2D SVG layers, rasterize preview,
     and emit a compact JSON fidelity summary (file size, path count, color count, PSNR/SSIM, preview path).
"""

from __future__ import annotations

import json
import math
import re
import shutil
import subprocess
import xml.etree.ElementTree as ET
from pathlib import Path

import cv2
import numpy as np
import vtracer
from PIL import Image

from .schema import composite_layers, load_layers_from_source

VECTOR_CORE_SLOTS: tuple[str, ...] = (
    "hair_back_main",
    "legs",
    "skirt_front",
    "arm_R",
    "arm_L",
    "neck",
    "torso",
    "collar",
    "ear_R",
    "ear_L",
    "face_base",
    "cheek_blush_R",
    "cheek_blush_L",
    "nose",
    "mouth_cavity",
    "mouth_tongue",
    "mouth_upper_lip",
    "mouth_lower_lip",
    "eye_R_sclera",
    "eye_R_iris",
    "eye_R_highlight",
    "eye_R_eyelid_skin",
    "eye_R_eyelash_lower",
    "eye_R_eyelash_upper",
    "eye_R_eyelid_crease",
    "eye_L_sclera",
    "eye_L_iris",
    "eye_L_highlight",
    "eye_L_eyelid_skin",
    "eye_L_eyelash_lower",
    "eye_L_eyelash_upper",
    "eye_L_eyelid_crease",
    "brow_R",
    "brow_L",
    "hair_side_R_long",
    "hair_side_L_long",
    "hair_front_center",
)


def _rgb_hex(rgb: np.ndarray) -> str:
    r, g, b = [int(np.clip(round(float(c)), 0, 255)) for c in rgb]
    return f"#{r:02x}{g:02x}{b:02x}"


def _foreground_mask(rgba: np.ndarray) -> np.ndarray:
    alpha = rgba[:, :, 3]
    if alpha.min() < 245:
        return alpha > 24
    border = np.concatenate(
        [rgba[0, :, :3], rgba[-1, :, :3], rgba[:, 0, :3], rgba[:, -1, :3]], axis=0
    )
    bg = np.median(border, axis=0).astype(np.float32)
    dist = np.linalg.norm(rgba[:, :, :3].astype(np.float32) - bg, axis=2)
    raw = (dist > 16.0).astype(np.uint8)
    # Flood-fill border-connected background only so white sclera/shirts inside character stay foreground!
    h, w = raw.shape
    bg_mask = np.zeros((h + 2, w + 2), dtype=np.uint8)
    inv = (1 - raw) * 255
    for x in range(w):
        if inv[0, x] == 255 and bg_mask[1, x + 1] == 0:
            cv2.floodFill(inv, bg_mask, (x, 0), 128)
        if inv[h - 1, x] == 255 and bg_mask[h, x + 1] == 0:
            cv2.floodFill(inv, bg_mask, (x, h - 1), 128)
    for y in range(h):
        if inv[y, 0] == 255 and bg_mask[y + 1, 1] == 0:
            cv2.floodFill(inv, bg_mask, (0, y), 128)
        if inv[y, w - 1] == 255 and bg_mask[y + 1, w] == 0:
            cv2.floodFill(inv, bg_mask, (w - 1, y), 128)
    return inv != 128


def preprocess_raster(png_path: Path, out_clean_png: Path, denoise: bool = True) -> tuple[int, int, np.ndarray]:
    """Stage 1: Cut out studio background to alpha=0 and lightly denoise to prevent mosquito-noise paths."""
    im = Image.open(png_path).convert("RGBA")
    w, h = im.size
    rgba = np.array(im, dtype=np.uint8)
    fg = _foreground_mask(rgba)

    rgb = rgba[:, :, :3].copy()
    if denoise:
        # Edge-preserving bilateral filter removes JPEG ringing while keeping crisp anime lineart
        rgb = cv2.bilateralFilter(rgb, d=5, sigmaColor=24, sigmaSpace=24)

    alpha = rgba[:, :, 3].copy()
    if alpha.min() >= 245:
        # Smooth alpha boundary slightly around foreground cutout
        alpha = (fg.astype(np.uint8)) * 255
        alpha = cv2.GaussianBlur(alpha, (3, 3), 0.6)
        alpha = np.where(fg, np.maximum(alpha, 200), np.where(alpha > 40, alpha, 0)).astype(np.uint8)

    out = np.dstack([rgb, alpha])
    out_clean_png.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(out, mode="RGBA").save(out_clean_png)
    return w, h, out


def run_vtracer(
    input_png: Path,
    out_svg: Path,
    *,
    clustering: str = "color-cluster",
    hierarchical: str = "cutout",
    filter_speckle: int = 6,
    color_precision: int = 6,
    gradient_step: int = 16,
    corner_threshold: int = 60,
    length_threshold: float = 4.0,
    splice_threshold: int = 45,
    simplify: float = 1.5,
) -> str:
    """Stage 2: Vectorize raster PNG with VTracer (v1.1 Python Rust crate or CLI)."""
    out_svg.parent.mkdir(parents=True, exist_ok=True)
    if hasattr(vtracer, "Config") and hasattr(vtracer, "convert_file"):
        cfg = vtracer.Config(
            clustering=clustering,
            hierarchical=hierarchical,
            mode="spline",
            filter_speckle=filter_speckle,
            color_precision=color_precision,
            layer_difference=gradient_step,
            corner_threshold=corner_threshold,
            length_threshold=length_threshold,
            max_iterations=10,
            splice_threshold=splice_threshold,
            simplify=simplify if simplify and simplify > 0 else None,
            path_precision=3,
        )
        vtracer.convert_file(str(input_png), str(out_svg), config=cfg)
        return f"vtracer-py-{getattr(vtracer, '__version__', '1.1')}"

    cli = shutil.which("vtracer")
    if cli:
        cmd = [
            cli,
            "--input", str(input_png),
            "--output", str(out_svg),
            "--colormode", "color",
            "--hierarchical", hierarchical,
            "--mode", "spline",
            "--filter_speckle", str(filter_speckle),
            "--color_precision", str(color_precision),
            "--gradient_step", str(gradient_step),
            "--corner_threshold", str(corner_threshold),
            "--segment_length", str(length_threshold),
            "--splice_threshold", str(splice_threshold),
        ]
        res = subprocess.run(cmd, capture_output=True, text=True)
        if res.returncode == 0 and out_svg.is_file():
            return "vtracer-cli"

    vtracer.convert_image_to_svg_py(
        str(input_png),
        str(out_svg),
        colormode="color",
        hierarchical=hierarchical,
        mode="spline",
        filter_speckle=filter_speckle,
        color_precision=color_precision,
        layer_difference=gradient_step,
        corner_threshold=corner_threshold,
        length_threshold=length_threshold,
        max_iterations=10,
        splice_threshold=splice_threshold,
        path_precision=3,
    )
    return "vtracer-py-legacy"


def optimize_svg_svgo(svg_path: Path, work_dir: Path) -> bool:
    """Stage 3: Optimize SVG via SVGO v4 if installed, keeping IDs, groups, paths, and viewBox intact."""
    svgo = shutil.which("svgo")
    if not svgo:
        return False
    cfg = work_dir / "svgo.live2d.config.mjs"
    if not cfg.exists():
        cfg.write_text(
            "export default {\n"
            "  multipass: true,\n"
            "  plugins: [\n"
            "    {\n"
            "      name: 'preset-default',\n"
            "      params: {\n"
            "        overrides: {\n"
            "          cleanupIds: false,\n"
            "          mergePaths: false,\n"
            "          collapseGroups: false,\n"
            "          removeViewBox: false,\n"
            "        },\n"
            "      },\n"
            "    },\n"
            "  ],\n"
            "};\n",
            encoding="utf-8",
        )
    res = subprocess.run(
        [svgo, "--config", str(cfg), "-i", str(svg_path), "-o", str(svg_path)],
        capture_output=True,
        text=True,
    )
    return res.returncode == 0


def _ensure_viewbox(svg_path: Path, w: int, h: int) -> tuple[int, int]:
    """Ensure traced SVG carries explicit width, height, and viewBox; return (path_count, color_count)."""
    ET.register_namespace("", "http://www.w3.org/2000/svg")
    tree = ET.parse(svg_path)
    root = tree.getroot()
    if "viewBox" not in root.attrib:
        root.attrib["viewBox"] = f"0 0 {w} {h}"
    root.attrib["width"] = str(w)
    root.attrib["height"] = str(h)
    paths = [e for e in root.iter() if e.tag.split("}")[-1].lower() == "path"]
    colors = {e.attrib.get("fill", "").lower() for e in paths if e.attrib.get("fill")}
    tree.write(svg_path, encoding="utf-8", xml_declaration=True)
    return len(paths), len(colors)


def _extract_palette(rgb: np.ndarray, mask: np.ndarray, k: int = 10) -> list[dict]:
    pts = rgb[mask].reshape(-1, 3).astype(np.float32)
    if len(pts) < k:
        return []
    step = max(1, len(pts) // 25000)
    sample = pts[::step]
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 25, 0.5)
    _, labels, centers = cv2.kmeans(sample, k, None, criteria, 3, cv2.KMEANS_PP_CENTERS)
    counts = np.bincount(labels.flatten(), minlength=k)
    order = np.argsort(counts)[::-1]
    total = float(counts.sum())
    return [
        {
            "hex": _rgb_hex(centers[i]),
            "rgb": [int(round(c)) for c in centers[i]],
            "ratio": round(float(counts[i] / total), 4),
        }
        for i in order
    ]


def _path_bbox(d: str, tx: float = 0.0, ty: float = 0.0) -> tuple[float, float, float, float] | None:
    from .svg_split import _sample_svg_path

    bbox, samples = _sample_svg_path(d, tx, ty)
    return bbox if samples else None


def _parse_translate(transform: str | None) -> tuple[float, float]:
    if not transform:
        return 0.0, 0.0
    m = re.search(r"translate\(\s*([-+]?\d*\.?\d+)(?:[\s,]+([-+]?\d*\.?\d+))?\s*\)", transform)
    if not m:
        return 0.0, 0.0
    return float(m.group(1)), float(m.group(2) or 0.0)


def _assign_path_to_slot(
    cx: float,
    cy: float,
    bw: float,
    bh: float,
    fill_rgb: tuple[int, int, int] | None,
    face_box: dict,
    fg_box: dict,
    skin_rgb: np.ndarray,
) -> str:
    """Heuristically classify a VTracer path into an initial Live2D canonical layer slot."""
    fx0, fy0, fx1, fy1 = face_box["x0"], face_box["y0"], face_box["x1"], face_box["y1"]
    fw = max(1.0, fx1 - fx0)
    fh = max(1.0, fy1 - fy0)
    fcx = 0.5 * (fx0 + fx1)

    rgb = np.array(fill_rgb if fill_rgb else (128, 128, 128), dtype=np.float32)
    skin_dist = float(np.linalg.norm(rgb - skin_rgb))
    luma = float(0.299 * rgb[0] + 0.587 * rgb[1] + 0.114 * rgb[2])

    # Below chin -> neck, torso, arms, skirt, legs
    if cy > fy1 + fh * 0.05:
        body_h = max(1.0, fg_box["y1"] - fy1)
        rel_y = (cy - fy1) / body_h
        if rel_y < 0.14 and abs(cx - fcx) < fw * 0.42 and skin_dist < 55:
            return "neck"
        if rel_y < 0.18 and abs(cx - fcx) < fw * 0.75:
            return "collar"
        if rel_y > 0.65:
            return "legs"
        if rel_y > 0.42:
            return "skirt_front"
        if abs(cx - fcx) > fw * 0.95:
            return "arm_R" if cx < fcx else "arm_L"
        return "torso"

    # Inside face horizontal/vertical bounds
    in_face_x = fx0 - fw * 0.06 <= cx <= fx1 + fw * 0.06
    in_face_y = fy0 <= cy <= fy1 + fh * 0.06

    if in_face_x and in_face_y:
        ry = (cy - fy0) / fh
        # Eyes band
        if 0.30 <= ry <= 0.66 and abs(cx - fcx) >= fw * 0.10:
            side = "R" if cx < fcx else "L"
            if luma > 238 and max(bw, bh) < fw * 0.16:
                return f"eye_{side}_highlight"
            if luma > 220 and skin_dist > 28:
                return f"eye_{side}_sclera"
            if luma < 95 and bh < fh * 0.14:
                return f"eye_{side}_eyelash_upper" if ry < 0.48 else f"eye_{side}_eyelash_lower"
            if skin_dist > 45:
                return f"eye_{side}_iris"
        # Eyebrow band
        if 0.18 <= ry < 0.36 and abs(cx - fcx) >= fw * 0.12 and luma < 150 and bh < fh * 0.10:
            return "brow_R" if cx < fcx else "brow_L"
        # Mouth band
        if 0.68 <= ry <= 0.92 and abs(cx - fcx) <= fw * 0.24:
            if rgb[0] > rgb[2] + 15 and skin_dist > 28:
                return "mouth_cavity"
            if luma < 145:
                return "mouth_upper_lip"
        # Cheek blush
        if 0.58 <= ry <= 0.78 and fw * 0.18 <= abs(cx - fcx) <= fw * 0.46 and rgb[0] > rgb[1] + 18 and skin_dist < 65:
            return "cheek_blush_R" if cx < fcx else "cheek_blush_L"
        if skin_dist < 52:
            return "face_base"
        if ry < 0.42:
            return "hair_front_center"

    # Outside face bounds in upper half -> ears, side hair, front hair, back hair
    if fy0 + fh * 0.32 <= cy <= fy0 + fh * 0.78 and fw * 0.46 <= abs(cx - fcx) <= fw * 0.78 and skin_dist < 55:
        return "ear_R" if cx < fcx else "ear_L"
    if cy < fy0 + fh * 0.35 and abs(cx - fcx) < fw * 0.70:
        return "hair_front_center"
    if abs(cx - fcx) <= fw * 1.15 and cy <= fy1 + fh * 0.85:
        return "hair_side_R_long" if cx < fcx else "hair_side_L_long"
    return "hair_back_main"


def _compute_ssim(img_a: np.ndarray, img_b: np.ndarray) -> float:
    """Fast luminance SSIM matching standard 11x11 Gaussian window."""
    a = cv2.cvtColor(img_a, cv2.COLOR_RGB2GRAY).astype(np.float32)
    b = cv2.cvtColor(img_b, cv2.COLOR_RGB2GRAY).astype(np.float32)
    c1, c2 = (0.01 * 255) ** 2, (0.03 * 255) ** 2
    mu_a = cv2.GaussianBlur(a, (11, 11), 1.5)
    mu_b = cv2.GaussianBlur(b, (11, 11), 1.5)
    sig_a2 = cv2.GaussianBlur(a * a, (11, 11), 1.5) - mu_a * mu_a
    sig_b2 = cv2.GaussianBlur(b * b, (11, 11), 1.5) - mu_b * mu_b
    sig_ab = cv2.GaussianBlur(a * b, (11, 11), 1.5) - mu_a * mu_b
    num = (2 * mu_a * mu_b + c1) * (2 * sig_ab + c2)
    den = (mu_a * mu_a + mu_b * mu_b + c1) * (sig_a2 + sig_b2 + c2)
    return float(np.mean(num / np.maximum(den, 1e-6)))


def vector_init(
    png_path: Path,
    out_dir: Path,
    *,
    hierarchical: str = "cutout",
    filter_speckle: int = 6,
    color_precision: int = 6,
    gradient_step: int = 16,
    simplify: float = 1.5,
) -> dict:
    """Route B Stage 1-4: Preprocess PNG -> VTracer faithful SVG -> optional SVGO ->
    partition into canonical Live2D layer SVGs -> rasterize preview + compact JSON summary."""
    png_path = Path(png_path)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    svg_dir = out_dir / "layers_svg"
    svg_dir.mkdir(parents=True, exist_ok=True)

    # Stage 1: Clean raster preprocessing
    clean_png = out_dir / "preprocessed.png"
    w, h, rgba = preprocess_raster(png_path, clean_png, denoise=True)
    fg = rgba[:, :, 3] > 24
    ys, xs = np.where(fg)
    bbox = [int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())] if len(xs) else [0, 0, w, h]

    # Estimate face region & skin palette
    rgb = rgba[:, :, :3]
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    skin_mask = fg & (hsv[:, :, 0] <= 26) & (hsv[:, :, 1] >= 12) & (hsv[:, :, 1] <= 115) & (hsv[:, :, 2] >= 155)
    upper_skin = skin_mask.copy()
    upper_skin[int(bbox[1] + (bbox[3] - bbox[1]) * 0.48):, :] = False
    sy, sx = np.where(upper_skin)
    if len(sx) > 200:
        fx0, fx1 = int(np.percentile(sx, 5)), int(np.percentile(sx, 95))
        fy0, fy1 = int(np.percentile(sy, 5)), int(np.percentile(sy, 95))
        skin_rgb = np.median(rgb[upper_skin], axis=0).astype(np.float32)
    else:
        cx = 0.5 * (bbox[0] + bbox[2])
        bw, bh = bbox[2] - bbox[0], bbox[3] - bbox[1]
        fx0, fx1 = int(cx - bw * 0.18), int(cx + bw * 0.18)
        fy0, fy1 = int(bbox[1] + bh * 0.12), int(bbox[1] + bh * 0.34)
        skin_rgb = np.array([253.0, 230.0, 216.0], dtype=np.float32)
    skin_hex = _rgb_hex(skin_rgb)

    # Stage 2: Faithful full-character VTracer SVG
    traced_svg = out_dir / "traced_full.svg"
    engine = run_vtracer(
        clean_png,
        traced_svg,
        hierarchical=hierarchical,
        filter_speckle=filter_speckle,
        color_precision=color_precision,
        gradient_step=gradient_step,
        simplify=simplify,
    )
    # Stage 3: Optional SVGO v4 optimization (animation-safe)
    svgo_used = optimize_svg_svgo(traced_svg, out_dir)
    path_count, color_count = _ensure_viewbox(traced_svg, w, h)

    # Auto-partition traced SVG paths into canonical Live2D layer SVGs
    face_box = {"x0": fx0, "y0": fy0, "x1": fx1, "y1": fy1}
    fg_box = {"x0": bbox[0], "y0": bbox[1], "x1": bbox[2], "y1": bbox[3]}
    ET.register_namespace("", "http://www.w3.org/2000/svg")
    full_tree = ET.parse(traced_svg)
    full_root = full_tree.getroot()
    slot_buckets: dict[str, list[ET.Element]] = {s: [] for s in VECTOR_CORE_SLOTS}
    for elem in full_root.iter():
        if elem.tag.split("}")[-1].lower() != "path":
            continue
        d = elem.attrib.get("d", "")
        tx, ty = _parse_translate(elem.attrib.get("transform"))
        pb = _path_bbox(d, tx, ty)
        if pb is None:
            continue
        px0, py0, px1, py1 = pb
        pcx, pcy = 0.5 * (px0 + px1), 0.5 * (py0 + py1)
        col = _parse_color(elem.attrib.get("fill"))
        slot = _assign_path_to_slot(pcx, pcy, px1 - px0, py1 - py0, col, face_box, fg_box, skin_rgb)
        slot_buckets.setdefault(slot, []).append(elem)

    populated_slots: list[str] = []
    for idx, slot_name in enumerate(VECTOR_CORE_SLOTS, start=1):
        svg_file = svg_dir / f"{idx:02d}_{slot_name}.svg"
        root = ET.Element(
            "{http://www.w3.org/2000/svg}svg",
            {"width": str(w), "height": str(h), "viewBox": f"0 0 {w} {h}"},
        )
        g = ET.SubElement(root, "{http://www.w3.org/2000/svg}g", {"id": slot_name})
        for pe in slot_buckets.get(slot_name, []):
            fill = pe.attrib.get("fill", "").strip()
            # Seal VTracer cutout 1px interior seam cracks at pure vector level
            if fill and fill.lower() not in ("none", "transparent") and "stroke" not in pe.attrib:
                pe.attrib["stroke"] = fill
                pe.attrib["stroke-width"] = "0.45"
                pe.attrib["stroke-linejoin"] = "round"
            g.append(pe)
        if len(g) > 0:
            populated_slots.append(slot_name)
        ET.ElementTree(root).write(svg_file, encoding="utf-8", xml_declaration=True)

    # Stage 4: Rasterize 1024px preview of traced_full.svg + fidelity metrics vs reference
    prev_h = max(64, int(round(1024 * h / max(w, 1))))
    prev_w = 1024 if w >= h else max(64, int(round(1024 * w / max(h, 1))))
    if h > w:
        prev_h = 1024
    preview_png = out_dir / "preview_vector.png"
    rasterize_svg(traced_svg, preview_png, prev_w, prev_h, ss=2)

    ref_s = np.array(Image.open(clean_png).convert("RGBA").resize((prev_w, prev_h), Image.Resampling.LANCZOS), dtype=np.uint8)
    vec_s = np.array(Image.open(preview_png).convert("RGBA").resize((prev_w, prev_h), Image.Resampling.LANCZOS), dtype=np.uint8)

    def over_white(a: np.ndarray) -> np.ndarray:
        af = a[:, :, 3:4].astype(np.float32) / 255.0
        return np.clip(a[:, :, :3].astype(np.float32) * af + 255.0 * (1.0 - af), 0, 255).astype(np.uint8)

    r_rgb = over_white(ref_s)
    v_rgb = over_white(vec_s)
    diff = np.abs(r_rgb.astype(np.float32) - v_rgb.astype(np.float32))
    mse = float((diff * diff).mean())
    psnr = 99.0 if mse < 1e-6 else float(10.0 * math.log10((255.0 * 255.0) / mse))
    ssim = _compute_ssim(r_rgb, v_rgb)

    compare_png = out_dir / "compare_vector_vs_ref.png"
    side = np.concatenate([r_rgb, v_rgb, np.clip(diff * 3.0, 0, 255).astype(np.uint8)], axis=1)
    Image.fromarray(side).save(compare_png)

    palette = _extract_palette(rgb, fg, k=10)
    spec = {
        "reference_png": str(png_path.resolve()),
        "preprocessed_png": str(clean_png),
        "traced_full_svg": str(traced_svg),
        "engine": engine,
        "svgo_optimized": svgo_used,
        "svg_bytes": traced_svg.stat().st_size,
        "path_count": path_count,
        "color_count": color_count,
        "fidelity": {
            "ssim": round(ssim, 4),
            "psnr_db": round(psnr, 2),
            "mae": round(float(diff.mean()), 2),
            "preview_png": str(preview_png),
            "compare_png": str(compare_png),
        },
        "canvas": {"width": w, "height": h},
        "foreground_bbox": fg_box,
        "estimated_face_bbox": face_box,
        "estimated_skin_hex": skin_hex,
        "palette": palette,
        "svg_dir": str(svg_dir),
        "populated_slots": populated_slots,
        "vtracer_params": {
            "hierarchical": hierarchical,
            "filter_speckle": filter_speckle,
            "color_precision": color_precision,
            "gradient_step": gradient_step,
            "simplify": simplify,
        },
    }
    (out_dir / "vector_spec.json").write_text(json.dumps(spec, indent=2, ensure_ascii=False), encoding="utf-8")
    return spec


# ---------------------------------------------------------------------------
# SVG Rasterizer (`resvg` CLI when present, else supersampled OpenCV fallback)
# ---------------------------------------------------------------------------


def _parse_color(col: str | None) -> tuple[int, int, int] | None:
    if not col:
        return None
    c = col.strip().lower()
    if c in ("none", "transparent"):
        return None
    if c.startswith("#"):
        hx = c[1:]
        if len(hx) == 3:
            hx = "".join(ch * 2 for ch in hx)
        if len(hx) == 6:
            return int(hx[0:2], 16), int(hx[2:4], 16), int(hx[4:6], 16)
    m = re.match(r"rgb\(\s*(\d+)\s*,\s*(\d+)\s*,\s*(\d+)\s*\)", c)
    if m:
        return int(m.group(1)), int(m.group(2)), int(m.group(3))
    return {"black": (0, 0, 0), "white": (255, 255, 255)}.get(c)


def _sample_cubic(p0, p1, p2, p3, n: int = 12) -> list[tuple[float, float]]:
    pts = []
    for i in range(1, n + 1):
        t = i / n
        mt = 1.0 - t
        x = mt**3 * p0[0] + 3 * mt**2 * t * p1[0] + 3 * mt * t**2 * p2[0] + t**3 * p3[0]
        y = mt**3 * p0[1] + 3 * mt**2 * t * p1[1] + 3 * mt * t**2 * p2[1] + t**3 * p3[1]
        pts.append((x, y))
    return pts


def _sample_quad(p0, p1, p2, n: int = 10) -> list[tuple[float, float]]:
    pts = []
    for i in range(1, n + 1):
        t = i / n
        mt = 1.0 - t
        x = mt**2 * p0[0] + 2 * mt * t * p1[0] + t**2 * p2[0]
        y = mt**2 * p0[1] + 2 * mt * t * p1[1] + t**2 * p2[1]
        pts.append((x, y))
    return pts


def _parse_svg_path(d: str) -> list[tuple[list[tuple[float, float]], bool]]:
    tokens = re.findall(r"[MmLlHhVvCcQqZz]|[-+]?(?:\d*\.\d+|\d+)(?:[eE][-+]?\d+)?", d)
    subpaths: list[tuple[list[tuple[float, float]], bool]] = []
    cur: list[tuple[float, float]] = []
    cx = cy = sx = sy = 0.0
    cmd = ""
    i = 0

    def next_f() -> float:
        nonlocal i
        v = float(tokens[i])
        i += 1
        return v

    while i < len(tokens):
        tok = tokens[i]
        if re.match(r"^[MmLlHhVvCcQqZz]$", tok):
            cmd = tok
            i += 1
            if cmd in ("Z", "z"):
                if cur:
                    subpaths.append((cur, True))
                    cur = []
                cx, cy = sx, sy
                continue
        if cmd in ("M", "m"):
            if cur:
                subpaths.append((cur, False))
                cur = []
            x, y = next_f(), next_f()
            if cmd == "m":
                x, y = cx + x, cy + y
            cx, cy = sx, sy = x, y
            cur.append((cx, cy))
            cmd = "L" if cmd == "M" else "l"
        elif cmd in ("L", "l"):
            x, y = next_f(), next_f()
            if cmd == "l":
                x, y = cx + x, cy + y
            cx, cy = x, y
            cur.append((cx, cy))
        elif cmd in ("H", "h"):
            x = next_f()
            cx = cx + x if cmd == "h" else x
            cur.append((cx, cy))
        elif cmd in ("V", "v"):
            y = next_f()
            cy = cy + y if cmd == "v" else y
            cur.append((cx, cy))
        elif cmd in ("C", "c"):
            x1, y1, x2, y2, x, y = next_f(), next_f(), next_f(), next_f(), next_f(), next_f()
            if cmd == "c":
                x1, y1, x2, y2, x, y = cx + x1, cy + y1, cx + x2, cy + y2, cx + x, cy + y
            cur.extend(_sample_cubic((cx, cy), (x1, y1), (x2, y2), (x, y)))
            cx, cy = x, y
        elif cmd in ("Q", "q"):
            x1, y1, x, y = next_f(), next_f(), next_f(), next_f()
            if cmd == "q":
                x1, y1, x, y = cx + x1, cy + y1, cx + x, cy + y
            cur.extend(_sample_quad((cx, cy), (x1, y1), (x, y)))
            cx, cy = x, y
        else:
            i += 1
    if cur:
        subpaths.append((cur, False))
    return subpaths


def rasterize_svg(svg_path: Path, out_png: Path, width: int, height: int, ss: int = 2) -> bool:
    """Rasterize an SVG to RGBA PNG using native Rust `resvg-py` (or `resvg` CLI / OpenCV fallback)."""
    out_png.parent.mkdir(parents=True, exist_ok=True)
    try:
        import resvg_py  # type: ignore

        png_bytes = resvg_py.svg_to_bytes(
            svg_path=str(svg_path),
            width=width,
            height=height,
            skip_system_fonts=True,
        )
        out_png.write_bytes(png_bytes)
        arr = np.array(Image.open(out_png).convert("RGBA"), dtype=np.uint8)
        return bool(arr[:, :, 3].max() > 0)
    except Exception:
        pass

    resvg = shutil.which("resvg")
    if resvg:
        res = subprocess.run(
            [resvg, str(svg_path), str(out_png), "--width", str(width), "--height", str(height)],
            capture_output=True,
        )
        if res.returncode == 0 and out_png.is_file():
            arr = np.array(Image.open(out_png).convert("RGBA"), dtype=np.uint8)
            return bool(arr[:, :, 3].max() > 0)

    tree = ET.parse(svg_path)
    root = tree.getroot()
    sw, sh = width * ss, height * ss
    canvas = np.zeros((sh, sw, 4), dtype=np.float32)

    vb = root.attrib.get("viewBox")
    if vb:
        parts = [float(x) for x in re.split(r"[\s,]+", vb.strip()) if x]
        vx0, vy0, vw, vh = parts if len(parts) == 4 else (0.0, 0.0, float(width), float(height))
    else:
        vx0, vy0, vw, vh = 0.0, 0.0, float(width), float(height)
    sx = sw / max(vw, 1e-6)
    sy = sh / max(vh, 1e-6)

    def to_px(pts: list[tuple[float, float]], tx: float, ty: float) -> np.ndarray:
        return np.array(
            [[int(round((x + tx - vx0) * sx)), int(round((y + ty - vy0) * sy))] for x, y in pts],
            dtype=np.int32,
        )

    def paint_mask(mask_u8: np.ndarray, rgb: tuple[int, int, int], alpha: float) -> None:
        a = (mask_u8.astype(np.float32) / 255.0) * float(np.clip(alpha, 0.0, 1.0))
        if a.max() <= 1e-6:
            return
        sa = a[:, :, None]
        da = canvas[:, :, 3:4]
        out_a = sa + da * (1.0 - sa)
        safe = np.where(out_a > 1e-6, out_a, 1.0)
        sc = np.array(rgb, dtype=np.float32)[None, None, :]
        canvas[:, :, :3] = (sc * sa + canvas[:, :, :3] * da * (1.0 - sa)) / safe
        canvas[:, :, 3:4] = out_a

    def parse_style(elem) -> dict[str, str]:
        st: dict[str, str] = {}
        for part in elem.attrib.get("style", "").split(";"):
            if ":" in part:
                k, v = part.split(":", 1)
                st[k.strip().lower()] = v.strip()
        for k in ("fill", "stroke", "stroke-width", "opacity", "fill-opacity", "stroke-opacity"):
            if k in elem.attrib:
                st[k] = elem.attrib[k]
        return st

    def draw_elem(elem, parent_opacity: float = 1.0, ptx: float = 0.0, pty: float = 0.0) -> None:
        tag = elem.tag.split("}")[-1].lower()
        st = parse_style(elem)
        op = parent_opacity * float(st.get("opacity", "1.0"))
        etx, ety = _parse_translate(elem.attrib.get("transform"))
        tx, ty = ptx + etx, pty + ety
        if tag in ("svg", "g"):
            for child in elem:
                draw_elem(child, op, tx, ty)
            return

        fill = _parse_color(st.get("fill", "#000000" if "stroke" not in st else "none"))
        stroke = _parse_color(st.get("stroke", "none"))
        fill_op = op * float(st.get("fill-opacity", "1.0"))
        stroke_op = op * float(st.get("stroke-opacity", "1.0"))
        sw_px = max(1, int(round(float(st.get("stroke-width", "1.5")) * 0.5 * (sx + sy))))

        polys: list[tuple[np.ndarray, bool]] = []
        if tag == "path" and "d" in elem.attrib:
            for pts, closed in _parse_svg_path(elem.attrib["d"]):
                if len(pts) >= 2:
                    polys.append((to_px(pts, tx, ty), closed))
        elif tag == "polygon" and "points" in elem.attrib:
            nums = [float(x) for x in re.findall(r"[-+]?(?:\d*\.\d+|\d+)", elem.attrib["points"])]
            pts = list(zip(nums[0::2], nums[1::2]))
            if len(pts) >= 3:
                polys.append((to_px(pts, tx, ty), True))
        elif tag == "polyline" and "points" in elem.attrib:
            nums = [float(x) for x in re.findall(r"[-+]?(?:\d*\.\d+|\d+)", elem.attrib["points"])]
            pts = list(zip(nums[0::2], nums[1::2]))
            if len(pts) >= 2:
                polys.append((to_px(pts, tx, ty), False))
        elif tag == "rect":
            x = float(elem.attrib.get("x", "0"))
            y = float(elem.attrib.get("y", "0"))
            rw = float(elem.attrib.get("width", "0"))
            rh = float(elem.attrib.get("height", "0"))
            polys.append((to_px([(x, y), (x + rw, y), (x + rw, y + rh), (x, y + rh)], tx, ty), True))
        elif tag in ("circle", "ellipse"):
            cx = float(elem.attrib.get("cx", "0"))
            cy = float(elem.attrib.get("cy", "0"))
            rx = float(elem.attrib.get("r" if tag == "circle" else "rx", "0"))
            ry = float(elem.attrib.get("r" if tag == "circle" else "ry", "0"))
            pts = [
                (cx + rx * math.cos(2 * math.pi * k / 48), cy + ry * math.sin(2 * math.pi * k / 48))
                for k in range(48)
            ]
            polys.append((to_px(pts, tx, ty), True))

        if fill is not None and polys:
            valid = [pts_arr for pts_arr, _ in polys if len(pts_arr) >= 3]
            if valid:
                m = np.zeros((sh, sw), dtype=np.uint8)
                cv2.fillPoly(m, valid, 255, lineType=cv2.LINE_AA)
                paint_mask(m, fill, fill_op)
        if stroke is not None and polys:
            m = np.zeros((sh, sw), dtype=np.uint8)
            for pts_arr, closed in polys:
                cv2.polylines(m, [pts_arr], closed, 255, thickness=sw_px, lineType=cv2.LINE_AA)
            paint_mask(m, stroke, stroke_op)

    draw_elem(root, 1.0, 0.0, 0.0)
    out = np.clip(np.round(canvas), 0, 255).astype(np.uint8)
    out[:, :, 3] = np.clip(np.round(canvas[:, :, 3] * 255.0), 0, 255).astype(np.uint8)
    a_f = out[:, :, 3:4].astype(np.float32) / 255.0
    premul = np.concatenate(
        [out[:, :, :3].astype(np.float32) * a_f, out[:, :, 3:4].astype(np.float32)], axis=2
    )
    down = cv2.resize(premul, (width, height), interpolation=cv2.INTER_AREA)
    da = np.maximum(down[:, :, 3:4] / 255.0, 1e-6)
    unpremul = np.where(down[:, :, 3:4] > 0.5, down[:, :, :3] / da, 0.0)
    final = np.zeros((height, width, 4), dtype=np.uint8)
    final[:, :, :3] = np.clip(np.round(unpremul), 0, 255).astype(np.uint8)
    final[:, :, 3] = np.clip(np.round(down[:, :, 3]), 0, 255).astype(np.uint8)
    Image.fromarray(final, mode="RGBA").save(out_png)
    return bool(final[:, :, 3].max() > 0)


def vector_build(work_dir: Path, ref_png: Path | None = None) -> dict:
    """Rasterize layers_svg/*.svg -> layers_png/*.png and compute SSIM/PSNR fidelity vs reference PNG."""
    work_dir = Path(work_dir)
    spec_path = work_dir / "vector_spec.json"
    spec = json.loads(spec_path.read_text(encoding="utf-8")) if spec_path.is_file() else {}
    w = int(spec.get("canvas", {}).get("width", 1024))
    h = int(spec.get("canvas", {}).get("height", 1536))
    if ref_png is None and "reference_png" in spec:
        cand = Path(spec["reference_png"])
        if cand.is_file():
            ref_png = cand

    svg_dir = work_dir / "layers_svg"
    png_dir = work_dir / "layers_png"
    png_dir.mkdir(parents=True, exist_ok=True)
    svgs = sorted(svg_dir.glob("*.svg"))
    if not svgs:
        raise ValueError(f"No SVGs found in {svg_dir}")

    rendered_layers: list[tuple[str, np.ndarray]] = []
    non_empty = 0
    for svg in svgs:
        out_p = png_dir / f"{svg.stem}.png"
        has_px = rasterize_svg(svg, out_p, w, h, ss=2)
        if has_px:
            non_empty += 1
            arr = np.array(Image.open(out_p).convert("RGBA"), dtype=np.uint8)
            rendered_layers.append((svg.stem, arr))

    comp = composite_layers(w, h, rendered_layers)
    comp_path = work_dir / "vector_composite.png"
    Image.fromarray(comp, mode="RGBA").save(comp_path)

    report: dict = {
        "work_dir": str(work_dir),
        "svg_count": len(svgs),
        "non_empty_layers": non_empty,
        "layers_png_dir": str(png_dir),
        "composite": str(comp_path),
    }

    if ref_png is not None and ref_png.is_file():
        ref = np.array(
            Image.open(ref_png).convert("RGBA").resize((w, h), Image.Resampling.LANCZOS),
            dtype=np.uint8,
        )

        def over_white(a: np.ndarray) -> np.ndarray:
            af = a[:, :, 3:4].astype(np.float32) / 255.0
            return np.clip(a[:, :, :3].astype(np.float32) * af + 255.0 * (1.0 - af), 0, 255).astype(np.uint8)

        r_rgb = over_white(ref)
        c_rgb = over_white(comp)
        diff = np.abs(r_rgb.astype(np.float32) - c_rgb.astype(np.float32))
        mae = float(diff.mean())
        mse = float((diff * diff).mean())
        psnr = 99.0 if mse < 1e-6 else float(10.0 * math.log10((255.0 * 255.0) / mse))
        ssim = _compute_ssim(r_rgb, c_rgb)

        fg_ref = _foreground_mask(ref)
        fg_vec = comp[:, :, 3] > 24
        inter = float((fg_ref & fg_vec).sum())
        union = float((fg_ref | fg_vec).sum())
        iou = inter / union if union > 0 else 0.0

        side = np.concatenate([r_rgb, c_rgb, np.clip(diff * 3.0, 0, 255).astype(np.uint8)], axis=1)
        cmp_path = work_dir / "compare_layers_vs_ref.png"
        tw = min(1500, side.shape[1])
        th = max(64, int(round(tw * h / side.shape[1])))
        Image.fromarray(side).resize((tw, th), Image.Resampling.LANCZOS).save(cmp_path)

        report["fidelity"] = {
            "ssim": round(ssim, 4),
            "psnr_db": round(psnr, 2),
            "mae": round(mae, 2),
            "silhouette_iou": round(iou, 4),
            "compare_image": str(cmp_path),
        }

    (work_dir / "vector_report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    return report


def audit_layers(source: Path) -> dict:
    """Audit a PSD or PNG layer directory for missing core parts and anatomical overlaps."""
    w, h, layers = load_layers_from_source(source)
    by_slot = {l.slot: l for l in layers if l.slot is not None}
    issues: list[dict] = []

    for req in ("face_base", "neck", "torso"):
        if req not in by_slot:
            issues.append(
                {
                    "severity": "error",
                    "code": "missing-slot",
                    "slot": req,
                    "message": f"Missing required core slot `{req}`",
                }
            )

    for side in ("R", "L"):
        for req_eye in (f"eye_{side}_sclera", f"eye_{side}_iris", f"eye_{side}_eyelash_upper"):
            if req_eye not in by_slot:
                issues.append(
                    {
                        "severity": "warn",
                        "code": "missing-eye-slot",
                        "slot": req_eye,
                        "message": f"Missing `{req_eye}` (eye rigging fidelity reduced)",
                    }
                )

    overlap_checks = [
        ("neck", "torso", "neck should tuck behind torso/collar with solid overlap"),
        ("face_base", "neck", "face chin should overlap upper neck to prevent head-tilt gaps"),
    ]
    for a_name, b_name, hint in overlap_checks:
        if a_name in by_slot and b_name in by_slot:
            ma = by_slot[a_name].rgba[:, :, 3] >= 64
            mb = by_slot[b_name].rgba[:, :, 3] >= 64
            ov = int((ma & mb).sum())
            if ov < 40:
                issues.append(
                    {
                        "severity": "error",
                        "code": "insufficient-overlap",
                        "slot": f"{a_name}+{b_name}",
                        "message": f"Only {ov} px overlap between `{a_name}` and `{b_name}`; {hint}",
                    }
                )

    skin_candidates = [l.name for l in layers if l.skin_candidate]
    return {
        "source": str(source),
        "canvas": {"width": w, "height": h},
        "total_layers": len(layers),
        "matched_slots": sorted(by_slot.keys()),
        "skin_candidates": skin_candidates,
        "errors": sum(1 for i in issues if i["severity"] == "error"),
        "warnings": sum(1 for i in issues if i["severity"] == "warn"),
        "issues": issues,
    }
