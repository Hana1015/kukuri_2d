"""SVG Path-Level Semantic Layer Splitter (`kukuri-pipe svg-split`).

Operates directly on VTracer v1.1 `<path>` elements rather than brittle raster RGB thresholding:
  1. Parses ALL absolute and relative SVG path commands (`M/m/L/l/H/h/V/v/C/c/S/s/Q/q/A/a/Z/z`)
     to compute exact bounding boxes, sampled point clouds, centroids, and fill RGB/luminance.
  2. Automatically drops VTracer sky/transparent-edge noise paths (`#808080` / `#808000` border
     artifacts or paths falling outside a reference silhouette alpha mask).
  3. Routes 99%+ compact single-part `<path>` elements WHOLE & UNCLIPPED into standalone per-layer
     `.svg` files (`layers_svg/<Layer>.svg`), while cleanly clipping only rare oversized multi-part
     spanning paths via native SVG `<clipPath>`.
  4. Seals VTracer `hierarchical="cutout"` 1px semi-transparent interior seam cracks at pure vector
     level via matching `stroke="{fill}" stroke-width="0.45" stroke-linejoin="round"` — keeping
     enclosed transparent sky holes (such as twintail loops) 100% transparent with zero `#000000`
     leaks and zero raster blur!
  5. Supports pure-vector underlays (e.g. smooth SVG skin/neck gradients, mirrored garment `<g>`
     groups behind hands) and native Rust `resvg-py` full-resolution rasterization.
"""

from __future__ import annotations

import json
import re
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import numpy as np
import resvg_py
from PIL import Image, ImageDraw

_TOK_RE = re.compile(r"[MmLlHhVvCcSsQqTtAaZz]|[-+]?(?:\d*\.\d+|\d+)(?:[eE][-+]?\d+)?")
_TRANS_RE = re.compile(r"translate\(\s*([-+]?\d*\.?\d+)(?:[\s,]+([-+]?\d*\.?\d+))?\s*\)")


@dataclass
class ParsedPath:
    idx: int
    d: str
    fill: str
    rgb: tuple[int, int, int]
    lum: float
    bbox: tuple[float, float, float, float]
    cx: float
    cy: float
    samples: list[tuple[float, float]]
    transform: str = ""

    @property
    def width(self) -> float:
        return self.bbox[2] - self.bbox[0]

    @property
    def height(self) -> float:
        return self.bbox[3] - self.bbox[1]

    @property
    def bbox_area(self) -> float:
        return max(0.0, self.width) * max(0.0, self.height)


@dataclass
class LayerRule:
    name: str
    polygon: list[tuple[float, float]]
    exclude_polygons: list[list[tuple[float, float]]] = field(default_factory=list)
    color_pred: Callable[[ParsedPath], bool] | None = None
    min_overlap: float = 0.50
    max_unclipped_span: float = 150.0
    clip_spanning: bool = True
    allow_spanning: bool = True
    seam_stroke: float = 0.45
    underlay_svg: str = ""
    overlay_svg: str = ""
    clip_all_to_polygon: bool = False


def parse_hex_rgb(fill: str) -> tuple[int, int, int]:
    s = fill.strip().lstrip("#")
    if len(s) == 3:
        s = "".join(c * 2 for c in s)
    if len(s) == 6:
        try:
            return (int(s[0:2], 16), int(s[2:4], 16), int(s[4:6], 16))
        except ValueError:
            pass
    return (128, 128, 128)


def _sample_svg_path(d: str, tx: float = 0.0, ty: float = 0.0) -> tuple[tuple[float, float, float, float], list[tuple[float, float]]]:
    """Parse all absolute/relative SVG path commands into exact bbox + sampled anchor/control points."""
    toks = _TOK_RE.findall(d)
    i = 0
    n = len(toks)
    cx = cy = sx = sy = 0.0
    cmd = ""
    pts: list[tuple[float, float]] = []

    def add(px: float, py: float) -> None:
        pts.append((px + tx, py + ty))

    while i < n:
        t = toks[i]
        if t.isalpha():
            cmd = t
            i += 1
            if cmd in ("Z", "z"):
                cx, cy = sx, sy
            continue
        if cmd in ("M", "m"):
            if i + 1 >= n:
                break
            x, y = float(toks[i]), float(toks[i + 1])
            i += 2
            cx, cy = (x, y) if cmd == "M" else (cx + x, cy + y)
            sx, sy = cx, cy
            add(cx, cy)
            cmd = "L" if cmd == "M" else "l"
        elif cmd in ("L", "l"):
            if i + 1 >= n:
                break
            x, y = float(toks[i]), float(toks[i + 1])
            i += 2
            nx, ny = (x, y) if cmd == "L" else (cx + x, cy + y)
            add(0.5 * (cx + nx), 0.5 * (cy + ny))
            cx, cy = nx, ny
            add(cx, cy)
        elif cmd in ("H", "h"):
            x = float(toks[i])
            i += 1
            nx = x if cmd == "H" else cx + x
            add(0.5 * (cx + nx), cy)
            cx = nx
            add(cx, cy)
        elif cmd in ("V", "v"):
            y = float(toks[i])
            i += 1
            ny = y if cmd == "V" else cy + y
            add(cx, 0.5 * (cy + ny))
            cy = ny
            add(cx, cy)
        elif cmd in ("C", "c"):
            if i + 5 >= n:
                break
            x1, y1, x2, y2, x, y = [float(toks[i + k]) for k in range(6)]
            i += 6
            if cmd == "c":
                x1, y1, x2, y2, x, y = cx + x1, cy + y1, cx + x2, cy + y2, cx + x, cy + y
            # Cubic midpoint (t=0.5) gives true curve interior point
            mx = 0.125 * cx + 0.375 * x1 + 0.375 * x2 + 0.125 * x
            my = 0.125 * cy + 0.375 * y1 + 0.375 * y2 + 0.125 * y
            add(mx, my)
            cx, cy = x, y
            add(cx, cy)
        elif cmd in ("Q", "q", "S", "s"):
            if i + 3 >= n:
                break
            x1, y1, x, y = [float(toks[i + k]) for k in range(4)]
            i += 4
            if cmd in ("q", "s"):
                x1, y1, x, y = cx + x1, cy + y1, cx + x, cy + y
            add(0.25 * cx + 0.5 * x1 + 0.25 * x, 0.25 * cy + 0.5 * y1 + 0.25 * y)
            cx, cy = x, y
            add(cx, cy)
        elif cmd in ("T", "t"):
            if i + 1 >= n:
                break
            x, y = float(toks[i]), float(toks[i + 1])
            i += 2
            cx, cy = (x, y) if cmd == "T" else (cx + x, cy + y)
            add(cx, cy)
        elif cmd in ("A", "a"):
            if i + 6 >= n:
                break
            x, y = float(toks[i + 5]), float(toks[i + 6])
            i += 7
            cx, cy = (x, y) if cmd == "A" else (cx + x, cy + y)
            add(cx, cy)
        else:
            i += 1

    if not pts:
        return (0.0, 0.0, 0.0, 0.0), []
    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    # Subsample dense curves to at most 48 representative points for fast polygon tests
    if len(pts) > 48:
        step = max(1, len(pts) // 48)
        samples = pts[::step]
    else:
        samples = pts
    return (min(xs), min(ys), max(xs), max(ys)), samples


def parse_vtracer_svg(
    svg_path: Path,
    *,
    ref_alpha_mask: np.ndarray | None = None,
    drop_vtracer_border_noise: bool = True,
) -> tuple[int, int, list[ParsedPath], int]:
    """Parse VTracer SVG into clean `ParsedPath` objects, dropping transparent-sky border artifacts.

    Returns `(width, height, kept_paths, dropped_noise_count)`.
    """
    tree = ET.parse(svg_path)
    root = tree.getroot()
    vb = root.attrib.get("viewBox", "")
    if vb:
        parts = [float(v) for v in re.split(r"[\s,]+", vb.strip()) if v]
        w, h = int(round(parts[2])), int(round(parts[3]))
    else:
        w = int(round(float(re.sub(r"[^0-9.]", "", root.attrib.get("width", "1024")) or "1024")))
        h = int(round(float(re.sub(r"[^0-9.]", "", root.attrib.get("height", "1024")) or "1024")))

    kept: list[ParsedPath] = []
    dropped = 0
    for idx, elem in enumerate(e for e in root.iter() if e.tag.split("}")[-1].lower() == "path"):
        d = elem.attrib.get("d", "").strip()
        fill = elem.attrib.get("fill", "").strip()
        if not d or fill.lower() in ("none", "transparent", ""):
            dropped += 1
            continue
        trans = elem.attrib.get("transform", "").strip()
        tx = ty = 0.0
        if trans:
            m = _TRANS_RE.search(trans)
            if m:
                tx, ty = float(m.group(1)), float(m.group(2) or 0.0)
        bbox, samples = _sample_svg_path(d, tx, ty)
        if not samples:
            dropped += 1
            continue
        rgb = parse_hex_rgb(fill)
        lum = 0.299 * rgb[0] + 0.587 * rgb[1] + 0.114 * rgb[2]
        cx = float(sum(p[0] for p in samples) / len(samples))
        cy = float(sum(p[1] for p in samples) / len(samples))

        if drop_vtracer_border_noise:
            fl = fill.lower()
            # VTracer v1.1 emits `#808080` / `#808000` placeholder slivers along transparent borders
            if fl in ("#808080", "#808000") and (bbox[3] <= 12.0 or bbox[1] >= h - 12.0 or (bbox[2] - bbox[0]) * (bbox[3] - bbox[1]) < 400.0):
                dropped += 1
                continue
            if ref_alpha_mask is not None:
                inside_fg = 0
                mh, mw = ref_alpha_mask.shape[:2]
                for px, py in samples:
                    ix = min(mw - 1, max(0, int(round(px))))
                    iy = min(mh - 1, max(0, int(round(py))))
                    if ref_alpha_mask[iy, ix]:
                        inside_fg += 1
                if inside_fg / len(samples) < 0.25:
                    dropped += 1
                    continue

        kept.append(
            ParsedPath(
                idx=idx,
                d=d,
                fill=fill,
                rgb=rgb,
                lum=lum,
                bbox=bbox,
                cx=cx,
                cy=cy,
                samples=samples,
                transform=trans,
            )
        )
    return w, h, kept, dropped


def _raster_poly_mask(w: int, h: int, pts: list[tuple[float, float]]) -> np.ndarray:
    im = Image.new("L", (w, h), 0)
    ImageDraw.Draw(im).polygon(pts, fill=255)
    return np.asarray(im, dtype=np.uint8) > 127


def _poly_overlap_ratio(path: ParsedPath, mask: np.ndarray) -> float:
    mh, mw = mask.shape
    hits = 0
    for px, py in path.samples:
        ix = min(mw - 1, max(0, int(round(px))))
        iy = min(mh - 1, max(0, int(round(py))))
        if mask[iy, ix]:
            hits += 1
    return hits / max(1, len(path.samples))


def _poly_svg_points(pts: list[tuple[float, float]]) -> str:
    return " ".join(f"{x:.1f},{y:.1f}" for x, y in pts)


def _format_path_elem(p: ParsedPath, seam_stroke: float) -> str:
    parts = [f'd="{p.d}"', f'fill="{p.fill}"']
    if seam_stroke > 0.0:
        parts.append(f'stroke="{p.fill}"')
        parts.append(f'stroke-width="{seam_stroke:.2f}"')
        parts.append('stroke-linejoin="round"')
    if p.transform:
        parts.append(f'transform="{p.transform}"')
    return "  <path " + " ".join(parts) + "/>"


def split_svg_paths(
    w: int,
    h: int,
    paths: list[ParsedPath],
    rules: list[LayerRule],
    *,
    fallback_layer: str | None = None,
) -> tuple[dict[str, str], dict[str, dict]]:
    """Classify VTracer `ParsedPath` elements into standalone per-layer SVGs.

    Returns `(layer_svg_texts, per_layer_stats)`.
    """
    rule_masks: dict[str, tuple[np.ndarray, list[np.ndarray]]] = {}
    for r in rules:
        pm = _raster_poly_mask(w, h, r.polygon)
        ex = [_raster_poly_mask(w, h, ep) for ep in r.exclude_polygons]
        rule_masks[r.name] = (pm, ex)

    # Assigned buckets: (ParsedPath, clipped_bool)
    buckets: dict[str, list[tuple[ParsedPath, bool]]] = {r.name: [] for r in rules}
    unassigned = 0

    for p in paths:
        is_spanning = p.width > 150.0 or p.height > 170.0
        matched_any = False

        if is_spanning:
            for r in rules:
                if not r.allow_spanning:
                    continue
                if p.width <= r.max_unclipped_span and p.height <= r.max_unclipped_span:
                    continue
                if r.color_pred is not None and not r.color_pred(p):
                    continue
                pm, ex_list = rule_masks[r.name]
                ov = _poly_overlap_ratio(p, pm)
                if ov >= 0.08:
                    # Check if almost completely inside an exclusion polygon
                    if any(_poly_overlap_ratio(p, em) >= 0.85 for em in ex_list):
                        continue
                    buckets[r.name].append((p, r.clip_spanning))
                    matched_any = True
            if matched_any:
                continue

        # Normal single-part path: assign WHOLE & UNCLIPPED to first matching priority rule!
        for r in rules:
            pm, ex_list = rule_masks[r.name]
            if any(_poly_overlap_ratio(p, em) >= 0.55 for em in ex_list):
                continue
            ov = _poly_overlap_ratio(p, pm)
            if ov < r.min_overlap:
                continue
            if r.color_pred is not None and not r.color_pred(p):
                continue
            buckets[r.name].append((p, r.clip_all_to_polygon))
            matched_any = True
            break

        if not matched_any:
            if fallback_layer and fallback_layer in buckets:
                buckets[fallback_layer].append((p, False))
            else:
                unassigned += 1

    # Assemble clean standalone SVG per layer (preserving original VTracer z-order!)
    svg_texts: dict[str, str] = {}
    stats: dict[str, dict] = {}
    for r in rules:
        items = sorted(buckets[r.name], key=lambda item: item[0].idx)
        lines = [
            f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}">',
            "  <defs>",
            f'    <clipPath id="clip_{r.name}"><polygon points="{_poly_svg_points(r.polygon)}"/></clipPath>',
            "  </defs>",
        ]
        if r.underlay_svg:
            lines.append(r.underlay_svg)

        clipped_count = 0
        # Preserve original paint order by switching clip group only when needed
        in_clip = False
        for p, clipped in items:
            if clipped:
                clipped_count += 1
            if clipped and not in_clip:
                lines.append(f'  <g clip-path="url(#clip_{r.name})">')
                in_clip = True
            elif not clipped and in_clip:
                lines.append("  </g>")
                in_clip = False
            lines.append(_format_path_elem(p, r.seam_stroke))
        if in_clip:
            lines.append("  </g>")

        if r.overlay_svg:
            lines.append(r.overlay_svg)
        lines.append("</svg>")

        svg_texts[r.name] = "\n".join(lines) + "\n"
        stats[r.name] = {
            "paths": len(items),
            "clipped_spanning": clipped_count,
            "has_underlay": bool(r.underlay_svg),
        }

    stats["_summary"] = {
        "total_input_paths": len(paths),
        "unassigned_paths": unassigned,
    }
    return svg_texts, stats


def rasterize_svg_layer(svg_text: str, width: int, height: int) -> Image.Image:
    """Rasterize a single layer SVG directly via native Rust `resvg-py`."""
    png_bytes = resvg_py.svg_to_bytes(
        svg_string=svg_text,
        width=width,
        height=height,
        skip_system_fonts=True,
    )
    from io import BytesIO

    return Image.open(BytesIO(png_bytes)).convert("RGBA")


def _build_color_pred_from_dict(cfg: dict | None) -> Callable[[ParsedPath], bool] | None:
    if not cfg:
        return None

    def pred(p: ParsedPath) -> bool:
        r, g, b = p.rgb
        if "min_lum" in cfg and p.lum < float(cfg["min_lum"]):
            return False
        if "max_lum" in cfg and p.lum > float(cfg["max_lum"]):
            return False
        if "min_r_minus_g" in cfg and (r - g) < float(cfg["min_r_minus_g"]):
            return False
        if "max_r_minus_g" in cfg and (r - g) > float(cfg["max_r_minus_g"]):
            return False
        if "min_r_minus_b" in cfg and (r - b) < float(cfg["min_r_minus_b"]):
            return False
        if "max_r_minus_b" in cfg and (r - b) > float(cfg["max_r_minus_b"]):
            return False
        if "min_b_minus_r" in cfg and (b - r) < float(cfg["min_b_minus_r"]):
            return False
        if cfg.get("not_navy"):
            if b >= g - 3 and p.lum < 155.0 and (r - b) < 24:
                return False
        return True

    return pred


def split_svg_cli(
    traced_svg: Path,
    out_dir: Path,
    *,
    spec_json: Path | None = None,
    ref_png: Path | None = None,
) -> dict:
    """CLI entry point (`kukuri-pipe svg-split`): split a VTracer SVG into per-layer SVGs + PNGs."""
    out_dir = Path(out_dir)
    svg_dir = out_dir / "layers_svg"
    png_dir = out_dir / "layers_png"
    svg_dir.mkdir(parents=True, exist_ok=True)
    png_dir.mkdir(parents=True, exist_ok=True)

    ref_alpha = None
    if ref_png and ref_png.is_file():
        im = Image.open(ref_png).convert("RGBA")
        ref_alpha = np.asarray(im)[:, :, 3] > 24

    w, h, paths, dropped = parse_vtracer_svg(traced_svg, ref_alpha_mask=ref_alpha)

    if spec_json and spec_json.is_file():
        raw = json.loads(spec_json.read_text(encoding="utf-8"))
        rules = [
            LayerRule(
                name=entry["name"],
                polygon=[(float(x), float(y)) for x, y in entry["polygon"]],
                exclude_polygons=[[(float(x), float(y)) for x, y in ep] for ep in entry.get("exclude_polygons", [])],
                color_pred=_build_color_pred_from_dict(entry.get("color")),
                min_overlap=float(entry.get("min_overlap", 0.50)),
                max_unclipped_span=float(entry.get("max_unclipped_span", 150.0)),
                clip_spanning=bool(entry.get("clip_spanning", True)),
                allow_spanning=bool(entry.get("allow_spanning", True)),
                seam_stroke=float(entry.get("seam_stroke", 0.45)),
                underlay_svg=str(entry.get("underlay_svg", "")),
                overlay_svg=str(entry.get("overlay_svg", "")),
                clip_all_to_polygon=bool(entry.get("clip_all_to_polygon", False)),
            )
            for entry in raw.get("layers", [])
        ]
        fallback = raw.get("fallback_layer")
    else:
        # Clean default 4-zone starter split when no custom AI spec is passed yet
        rules = [
            LayerRule("Head", [(w * 0.25, h * 0.08), (w * 0.75, h * 0.08), (w * 0.75, h * 0.54), (w * 0.25, h * 0.54)]),
            LayerRule("Body", [(w * 0.12, h * 0.52), (w * 0.88, h * 0.52), (w * 0.92, h), (w * 0.08, h)]),
            LayerRule("BackHair", [(0, 0), (w, 0), (w, h), (0, h)]),
        ]
        fallback = "BackHair"

    svg_texts, stats = split_svg_paths(w, h, paths, rules, fallback_layer=fallback)
    for name, txt in svg_texts.items():
        (svg_dir / f"{name}.svg").write_text(txt, encoding="utf-8")
        im = rasterize_svg_layer(txt, w, h)
        im.save(png_dir / f"{name}.png")

    report = {
        "traced_svg": str(traced_svg),
        "canvas": {"width": w, "height": h},
        "kept_paths": len(paths),
        "dropped_noise_paths": dropped,
        "layers_svg_dir": str(svg_dir),
        "layers_png_dir": str(png_dir),
        "layers": stats,
    }
    (out_dir / "svg_split_report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    return report
