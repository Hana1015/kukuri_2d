"""Stage 5: One-command 4-part 60fps showcase video, GIF, verification strip,
and VTube Studio ready `.moc3` + `.cmo3` export.
"""

from __future__ import annotations

import json
import math
import subprocess
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

from .repair import find_kukuri_bin, run_kukuri


def generate_studio_backdrop(path: Path, width: int = 1080, height: int = 1516) -> None:
    """Premultiplied-safe sunlit pastel studio backdrop (zero dark bokeh halo rings)."""
    yy = np.linspace(0.0, 1.0, height, dtype=np.float32)[:, None]
    xx = np.linspace(0.0, 1.0, width, dtype=np.float32)[None, :]

    top_col = np.array([220.0, 234.0, 250.0], dtype=np.float32)
    mid_col = np.array([247.0, 244.0, 242.0], dtype=np.float32)
    bot_col = np.array([246.0, 232.0, 226.0], dtype=np.float32)

    w_top = np.clip(1.0 - yy / 0.58, 0.0, 1.0) ** 1.25
    w_bot = np.clip((yy - 0.42) / 0.58, 0.0, 1.0) ** 1.35
    w_mid = np.clip(1.0 - w_top - w_bot, 0.0, 1.0)
    norm = np.maximum(w_top + w_mid + w_bot, 1e-6)
    img = np.broadcast_to(
        (w_top[:, :, None] * top_col + w_mid[:, :, None] * mid_col + w_bot[:, :, None] * bot_col) / norm[:, :, None],
        (height, width, 3),
    ).copy()

    dx = (xx - 0.50) * 1.15
    dy = (yy - 0.34) * 1.05
    img += (np.exp(-(dx * dx + dy * dy) / 0.24) * 14.0)[:, :, None]

    base = Image.fromarray(np.clip(img, 0, 255).astype(np.uint8), mode="RGB").convert("RGBA")
    rng = np.random.default_rng(20261231)
    for col in ((255, 255, 255), (255, 244, 232), (222, 238, 255), (255, 228, 236)):
        mask = Image.new("L", (width, height), 0)
        draw = ImageDraw.Draw(mask)
        for _ in range(7):
            cx = float(rng.uniform(0.05, 0.95) * width)
            cy = float(rng.uniform(0.05, 0.90) * height)
            if abs(cx - width * 0.5) < width * 0.18 and abs(cy - height * 0.24) < height * 0.14:
                continue
            r = float(rng.uniform(26.0, 98.0))
            draw.ellipse((cx - r, cy - r, cx + r, cy + r), fill=int(rng.uniform(32, 72)))
        mask = mask.filter(ImageFilter.GaussianBlur(radius=22))
        layer = Image.new("RGBA", (width, height), (*col, 255))
        layer.putalpha(mask)
        base = Image.alpha_composite(base, layer)

    path.parent.mkdir(parents=True, exist_ok=True)
    base.convert("RGB").save(path, format="PNG")


def _filter_params(raw: dict[str, float], available: set[str]) -> dict[str, float]:
    return {k: v for k, v in raw.items() if k in available}


def build_standard_timeline(bg_path: Path, available_params: set[str], face_cy: float = 0.20, fps: int = 60) -> dict:
    """Build the 18s 4-part Live2D showcase (Face Close-up, Head Orbit, Expressions, Full-Body)."""
    def kf(t: float, overrides: dict[str, float] | None = None, camera: dict[str, float] | None = None) -> dict:
        base = {
            "ParamAngleX": 0.0,
            "ParamAngleY": 0.0,
            "ParamAngleZ": 0.0,
            "ParamBodyAngleX": 0.0,
            "ParamBodyAngleY": 0.0,
            "ParamBodyAngleZ": 0.0,
            "ParamBreath": round(0.5 + 0.45 * math.sin(t * 2.1), 3),
            "ParamEyeLOpen": 1.0,
            "ParamEyeROpen": 1.0,
            "ParamEyeLSmile": 0.0,
            "ParamEyeRSmile": 0.0,
            "ParamEyeBallX": 0.0,
            "ParamEyeBallY": 0.0,
            "ParamBrowLY": 0.0,
            "ParamBrowRY": 0.0,
            "ParamBrowLAngle": 0.0,
            "ParamBrowRAngle": 0.0,
            "ParamCheek": 0.35,
            "ParamMouthOpenY": 0.0,
            "ParamMouthForm": 0.35,
        }
        if overrides:
            base.update(overrides)
        out: dict = {"t": round(t, 4), "params": _filter_params(base, available_params)}
        if camera:
            out["camera"] = camera
        return out

    cam_face = {"zoom": 3.0, "cx": 0.50, "cy": round(face_cy, 3)}
    cam_bust = {"zoom": 1.85, "cx": 0.50, "cy": round(min(0.45, face_cy + 0.08), 3)}
    cam_expr = {"zoom": 2.35, "cx": 0.50, "cy": round(face_cy + 0.02, 3)}
    cam_full = {"zoom": 1.0, "cx": 0.50, "cy": 0.50}

    keys = [
        # Part 1: Face Close-up (0.0 - 4.5s)
        kf(0.0, {"ParamAngleZ": -3.0}, camera=cam_face),
        kf(0.8, {"ParamAngleX": -7.0, "ParamEyeBallX": -0.65, "ParamEyeBallY": 0.15}),
        kf(1.2, {"ParamAngleX": -3.0, "ParamEyeLOpen": 0.0, "ParamEyeROpen": 0.0}),
        kf(1.4, {"ParamAngleX": 0.0, "ParamEyeLOpen": 1.0, "ParamEyeROpen": 1.0, "ParamEyeBallX": 0.35}),
        kf(2.0, {"ParamAngleX": 5.0, "ParamAngleY": 4.0, "ParamMouthOpenY": 0.75, "ParamMouthForm": 0.9, "ParamCheek": 0.55}),
        kf(2.4, {"ParamAngleX": -2.0, "ParamMouthOpenY": 0.25, "ParamMouthForm": 0.1}),
        kf(2.8, {"ParamAngleX": -4.0, "ParamMouthOpenY": 0.85, "ParamMouthForm": 1.0, "ParamEyeLSmile": 0.4, "ParamEyeRSmile": 0.4}),
        kf(3.4, {"ParamAngleX": 8.0, "ParamAngleZ": 9.0, "ParamEyeLOpen": 0.0, "ParamEyeLSmile": 1.0, "ParamEyeROpen": 1.05, "ParamMouthOpenY": 0.5, "ParamMouthForm": 1.0, "ParamCheek": 0.95}),
        kf(4.3, {"ParamAngleX": 0.0, "ParamAngleZ": 0.0}, camera=cam_face),
        # Part 2: 2.5D Head & Body Orbit + Physics (4.5 - 9.5s)
        kf(4.9, {"ParamAngleX": -26.0, "ParamAngleY": 12.0, "ParamAngleZ": -16.0, "ParamBodyAngleX": -7.0, "ParamBodyAngleZ": -5.0, "ParamEyeBallX": -0.6}, camera=cam_bust),
        kf(5.7, {"ParamAngleX": 0.0, "ParamAngleY": 24.0, "ParamAngleZ": -4.0, "ParamBodyAngleY": 6.0, "ParamEyeBallY": 0.5, "ParamMouthOpenY": 0.35}),
        kf(6.5, {"ParamAngleX": 26.0, "ParamAngleY": 12.0, "ParamAngleZ": 18.0, "ParamBodyAngleX": 7.5, "ParamBodyAngleZ": 5.5, "ParamEyeBallX": 0.65}),
        kf(7.3, {"ParamAngleX": 14.0, "ParamAngleY": -22.0, "ParamAngleZ": 10.0, "ParamBodyAngleX": 4.0, "ParamBodyAngleY": -6.0, "ParamEyeLOpen": 0.0, "ParamEyeROpen": 0.0}),
        kf(7.55, {"ParamAngleX": 6.0, "ParamAngleY": -22.0, "ParamAngleZ": 4.0, "ParamEyeLOpen": 1.0, "ParamEyeROpen": 1.0, "ParamEyeBallY": -0.45}),
        kf(8.3, {"ParamAngleX": -24.0, "ParamAngleY": -16.0, "ParamAngleZ": -18.0, "ParamBodyAngleX": -7.0, "ParamBodyAngleZ": -6.0}),
        kf(9.1, {"ParamAngleX": 12.0, "ParamAngleY": 10.0, "ParamAngleZ": 12.0, "ParamBodyAngleX": 4.0, "ParamBodyAngleZ": 4.0}, camera=cam_bust),
        # Part 3: Expressions Variety (9.5 - 15.0s)
        kf(9.9, {"ParamAngleZ": -8.0, "ParamEyeLOpen": 0.0, "ParamEyeROpen": 0.0, "ParamEyeLSmile": 1.0, "ParamEyeRSmile": 1.0, "ParamBrowLY": 0.5, "ParamBrowRY": 0.5, "ParamCheek": 1.0, "ParamMouthOpenY": 0.75, "ParamMouthForm": 1.0}, camera=cam_expr),
        kf(11.1, {"ParamAngleY": 10.0, "ParamEyeLOpen": 1.2, "ParamEyeROpen": 1.2, "ParamBrowLY": 1.0, "ParamBrowRY": 1.0, "ParamMouthOpenY": 0.9, "ParamMouthForm": -0.4}),
        kf(12.3, {"ParamAngleX": -14.0, "ParamAngleZ": 10.0, "ParamEyeBallX": 0.65, "ParamBrowLY": -0.8, "ParamBrowRY": -0.8, "ParamBrowLAngle": -1.0, "ParamBrowRAngle": -1.0, "ParamCheek": 0.85, "ParamMouthOpenY": 0.0, "ParamMouthForm": -1.0}),
        kf(13.6, {"ParamAngleX": 8.0, "ParamAngleY": -16.0, "ParamAngleZ": -10.0, "ParamEyeLOpen": 0.6, "ParamEyeROpen": 0.6, "ParamBrowLY": -0.7, "ParamBrowRY": -0.7, "ParamBrowLAngle": 1.0, "ParamBrowRAngle": 1.0, "ParamMouthOpenY": 0.15, "ParamMouthForm": -0.8}),
        kf(14.7, {"ParamAngleX": -8.0, "ParamAngleZ": 10.0, "ParamEyeLOpen": 1.05, "ParamEyeROpen": 0.0, "ParamEyeRSmile": 1.0, "ParamCheek": 0.9, "ParamMouthOpenY": 0.55, "ParamMouthForm": 1.0}, camera=cam_expr),
        # Part 4: Full-Body Pull-back & Finale (15.0 - 18.0s)
        kf(15.8, {"ParamAngleX": 12.0, "ParamAngleZ": 12.0, "ParamBodyAngleX": 7.0, "ParamBodyAngleZ": 6.5, "ParamEyeLSmile": 0.5, "ParamEyeRSmile": 0.5, "ParamMouthOpenY": 0.65, "ParamMouthForm": 1.0, "ParamCheek": 0.8}, camera=cam_full),
        kf(16.8, {"ParamAngleX": -10.0, "ParamAngleZ": -10.0, "ParamBodyAngleX": -6.0, "ParamBodyAngleZ": -5.5, "ParamEyeLOpen": 0.0, "ParamEyeROpen": 0.0, "ParamEyeLSmile": 1.0, "ParamEyeRSmile": 1.0, "ParamMouthOpenY": 0.65, "ParamMouthForm": 1.0, "ParamCheek": 0.95}),
        kf(18.0, {"ParamAngleX": 0.0, "ParamAngleZ": -2.0, "ParamBodyAngleX": 0.0, "ParamBodyAngleZ": 0.0, "ParamCheek": 0.4, "ParamMouthOpenY": 0.0, "ParamMouthForm": 0.5}, camera=cam_full),
    ]
    return {"duration": 18.0, "fps": fps, "interp": "smooth", "bg_image": str(bg_path), "keyframes": keys}


def render_showcase_and_exports(
    model_path: Path,
    out_dir: Path,
    *,
    stem: str = "model",
    kukuri_bin: Path | None = None,
    width: int = 720,
    fps: int = 60,
    render_gif: bool = True,
    export_vts: bool = True,
    landmarks: dict | None = None,
) -> dict:
    """Render 4-part showcase MP4, optional GIF, 12-frame preview strip, and export .moc3 + .cmo3."""
    kukuri = find_kukuri_bin(kukuri_bin)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Query available model parameters so timeline never references missing params
    plist = json.loads(run_kukuri(kukuri, ["list", str(model_path), "params", "--limit", "200", "--json"]).stdout)
    avail = {item["id"] for item in plist.get("items", [])}

    # Estimate face vertical center for close-up framing
    face_cy = 0.20
    if landmarks and landmarks.get("eyes"):
        ys = [0.5 * (e["by0"] + e["by1"]) for e in landmarks["eyes"].values()]
        h = float(landmarks["canvas"]["height"])
        face_cy = max(0.12, min(0.42, (sum(ys) / len(ys)) / max(h, 1.0) + 0.015))

    bg_path = out_dir / f"{stem}_bg.png"
    generate_studio_backdrop(bg_path)

    timeline = build_standard_timeline(bg_path, avail, face_cy=face_cy, fps=fps)
    tl_path = out_dir / "showcase_timeline.json"
    tl_path.write_text(json.dumps(timeline, indent=2, ensure_ascii=False), encoding="utf-8")

    mp4_path = out_dir / f"{stem}_showcase.mp4"
    res_mp4 = json.loads(
        run_kukuri(kukuri, ["video", str(model_path), "--script", str(tl_path), "-o", str(mp4_path), "-w", str(width), "--fps", str(fps), "--json"]).stdout
    )

    out_meta: dict = {"mp4": res_mp4, "timeline": str(tl_path), "bg": str(bg_path)}

    if render_gif:
        gif_path = out_dir / f"{stem}_showcase.gif"
        res_gif = json.loads(
            run_kukuri(kukuri, ["video", str(model_path), "--script", str(tl_path), "-o", str(gif_path), "-w", str(max(240, width // 2)), "--fps", "15", "--json"]).stdout
        )
        out_meta["gif"] = res_gif

    # 4x3 verification contact strip (12 evenly spaced frames)
    strip_path = out_dir / "preview_video_strip.png"
    step = max(1, int(round(res_mp4["frames"] / 12)))
    subprocess.run(
        [
            "ffmpeg", "-y", "-v", "error",
            "-i", str(mp4_path),
            "-vf", f"select='not(mod(n,{step}))',scale=320:-1,tile=4x3",
            "-frames:v", "1",
            str(strip_path),
        ],
        check=True,
    )
    out_meta["preview_strip"] = str(strip_path)

    if export_vts:
        moc_dir = out_dir / "export_moc3"
        run_kukuri(kukuri, ["export", str(model_path), str(moc_dir), "--format", "moc3", "--version", "5.0", "--name", stem])
        cmo_path = out_dir / f"{stem}.cmo3"
        run_kukuri(kukuri, ["export", str(model_path), str(cmo_path)])
        out_meta["moc3_dir"] = str(moc_dir)
        out_meta["cmo3"] = str(cmo_path)

    return out_meta
