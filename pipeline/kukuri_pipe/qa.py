"""High-resolution zoomed visual QA sheet generator and video flicker auditor (`kukuri-pipe qa-sheets`).

Generates targeted close-up contact sheets across extreme motion poses so an AI agent
can systematically detect and eliminate:
  1. Ghost chin outlines / neck-collar gaps (`qa_chin_neck.png`)
  2. Mid-strand hair cuts / crown tears / behind-shoulder gaps (`qa_hair_sway.png`)
  3. Wrist/elbow cuts & ghost hand outlines on torso (`qa_hand_body.png`)
  4. 24-frame full-video timeline strip (`qa_video_24frames.png`)
  5. Numeric frame-to-frame flicker & stability metrics (`qa_report.json`)
"""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from .repair import find_kukuri_bin, run_kukuri


def _available_params(kukuri: Path, model_path: Path) -> set[str]:
    res = run_kukuri(kukuri, ["list", str(model_path), "params", "--limit", "200", "--json"])
    data = json.loads(res.stdout)
    return {item["id"] for item in data.get("items", [])}


def _filter_pose(pairs: list[tuple[str, float]], avail: set[str]) -> str:
    kept = [f"{k}={v}" for k, v in pairs if k in avail]
    return ",".join(kept) if kept else "default"


def _render_zoomed_sheet(
    kukuri: Path,
    model_path: Path,
    out_png: Path,
    poses: list[tuple[str, str]],
    crop_norm: tuple[float, float, float, float],
    *,
    cols: int = 4,
    tile_w: int = 320,
    bg: str = "#e8f2ff",
) -> None:
    """Render each pose at high resolution, crop to `crop_norm=(x0,y0,x1,y1)` in [0..1],
    label each tile cleanly, and assemble a crisp QA contact sheet."""
    x0n, y0n, x1n, y1n = crop_norm
    tmp_dir = out_png.parent / f".tmp_{out_png.stem}"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    # Render wide enough so the cropped region stays >= tile_w px sharp
    render_w = int(round(tile_w / max(0.15, x1n - x0n)))
    render_w = max(512, min(1400, render_w))

    tiles: list[Image.Image] = []
    for idx, (label, spec) in enumerate(poses):
        tmp_p = tmp_dir / f"p_{idx:02d}.png"
        args = ["shot", str(model_path), "-o", str(tmp_p), "-w", str(render_w), "--bg", bg]
        if spec and spec != "default":
            for tok in spec.split(","):
                tok = tok.strip()
                if "=" in tok:
                    args.extend(["--param", tok])
        run_kukuri(kukuri, args)
        im = Image.open(tmp_p).convert("RGB")
        iw, ih = im.size
        box = (
            max(0, int(round(x0n * iw))),
            max(0, int(round(y0n * ih))),
            min(iw, int(round(x1n * iw))),
            min(ih, int(round(y1n * ih))),
        )
        crop = im.crop(box)
        ch = max(32, int(round(tile_w * crop.height / max(1, crop.width))))
        crop = crop.resize((tile_w, ch), Image.Resampling.LANCZOS)
        d = ImageDraw.Draw(crop)
        d.rectangle((0, 0, tile_w, 20), fill=(24, 30, 44))
        d.text((6, 4), label, fill=(255, 255, 255))
        tiles.append(crop)
        tmp_p.unlink(missing_ok=True)
    try:
        tmp_dir.rmdir()
    except OSError:
        pass

    if not tiles:
        return
    rows = (len(tiles) + cols - 1) // cols
    tw, th = tiles[0].size
    pad = 4
    sheet = Image.new("RGB", (cols * tw + pad * (cols - 1), rows * th + pad * (rows - 1)), (255, 255, 255))
    for i, t_im in enumerate(tiles):
        r, c = divmod(i, cols)
        sheet.paste(t_im, (c * (tw + pad), r * (th + pad)))
    out_png.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out_png)


def audit_video_stability(mp4_path: Path, strip_out: Path) -> dict:
    """Extract 24 evenly spaced frames into a 6x4 QA strip and compute frame-to-frame flicker stats."""
    probe = subprocess.check_output(
        [
            "ffprobe", "-v", "error", "-select_streams", "v:0",
            "-show_entries", "stream=width,height,nb_frames,r_frame_rate",
            "-of", "json", str(mp4_path),
        ],
        text=True,
    )
    st = json.loads(probe)["streams"][0]
    w, h = int(st["width"]), int(st["height"])
    n_frames = int(st.get("nb_frames") or 0)
    step = max(1, n_frames // 24) if n_frames else 30
    subprocess.run(
        [
            "ffmpeg", "-y", "-v", "error",
            "-i", str(mp4_path),
            "-vf", f"select='not(mod(n,{step}))',scale=280:-1,tile=6x4",
            "-frames:v", "1",
            str(strip_out),
        ],
        check=True,
    )

    # Sample at half-res to measure consecutive-frame diffs & rapid sign-flip flicker fast
    sw = max(180, (w // 2) & ~1)
    sh = max(180, (h // 2) & ~1)
    raw = subprocess.check_output(
        [
            "ffmpeg", "-v", "error", "-i", str(mp4_path),
            "-vf", f"scale={sw}:{sh}",
            "-f", "rawvideo", "-pix_fmt", "rgb24", "-",
        ]
    )
    arr = np.frombuffer(raw, dtype=np.uint8).reshape(-1, sh, sw, 3).astype(np.int16)
    d1 = arr[1:] - arr[:-1]
    d1_abs = np.abs(d1).mean(axis=(1, 2, 3))
    # Ignore zoom transitions by tracking dark-pixel count 2nd derivative stability
    dark = (arr.mean(axis=3) < 140).sum(axis=(1, 2)).astype(np.float64)
    d2_rel = np.abs(dark[2:] - 2 * dark[1:-1] + dark[:-2]) / np.maximum(dark[1:-1], 1.0)
    return {
        "frames": int(len(arr)),
        "mean_frame_diff": round(float(d1_abs.mean()), 3),
        "max_frame_diff": round(float(d1_abs.max()), 3),
        "max_dark_px_spike_ratio": round(float(d2_rel.max()) if len(d2_rel) else 0.0, 4),
        "strip_24": str(strip_out),
    }


def generate_qa_sheets(
    model_path: Path,
    out_dir: Path,
    *,
    mp4_path: Path | None = None,
    kukuri_bin: Path | None = None,
    chin_crop: tuple[float, float, float, float] = (0.28, 0.36, 0.72, 0.68),
    hair_crop: tuple[float, float, float, float] = (0.0, 0.05, 1.0, 0.88),
    hand_crop: tuple[float, float, float, float] = (0.12, 0.56, 0.88, 1.0),
) -> dict:
    """Render zoomed QA contact sheets for chin/neck, hair/twintails, hand/body, and video."""
    kukuri = find_kukuri_bin(kukuri_bin)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    avail = _available_params(kukuri, model_path)

    chin_poses = [
        ("rest", "default"),
        ("AngleX=-28", _filter_pose([("ParamAngleX", -28)], avail)),
        ("AngleX=+28", _filter_pose([("ParamAngleX", 28)], avail)),
        ("AngleY=+28 (up)", _filter_pose([("ParamAngleY", 28)], avail)),
        ("AngleY=-28 (down)", _filter_pose([("ParamAngleY", -28)], avail)),
        ("AngleZ=-24 (tiltL)", _filter_pose([("ParamAngleZ", -24)], avail)),
        ("AngleZ=+24 (tiltR)", _filter_pose([("ParamAngleZ", 24)], avail)),
        ("X+25 Y+22 Z+20", _filter_pose([("ParamAngleX", 25), ("ParamAngleY", 22), ("ParamAngleZ", 20)], avail)),
    ]
    chin_png = out_dir / "qa_chin_neck.png"
    _render_zoomed_sheet(kukuri, model_path, chin_png, chin_poses, chin_crop, cols=4, tile_w=300, bg="#d8ecff")

    hair_poses = [
        ("rest", "default"),
        ("X-28 Z-20 Hair-1", _filter_pose([("ParamAngleX", -28), ("ParamAngleZ", -20), ("ParamHairFront", -1), ("ParamHairSide", -1), ("ParamHairBack", -1)], avail)),
        ("X+28 Z+20 Hair+1", _filter_pose([("ParamAngleX", 28), ("ParamAngleZ", 20), ("ParamHairFront", 1), ("ParamHairSide", 1), ("ParamHairBack", 1)], avail)),
        ("Y+25 HairBack-1", _filter_pose([("ParamAngleY", 25), ("ParamHairBack", -1), ("ParamHairSide", -1)], avail)),
        ("Y-25 HairBack+1", _filter_pose([("ParamAngleY", -25), ("ParamHairBack", 1), ("ParamHairSide", 1)], avail)),
        ("Z-24 BodyZ-10", _filter_pose([("ParamAngleZ", -24), ("ParamBodyAngleZ", -10), ("ParamHairSide", -1), ("ParamHairBack", -1)], avail)),
        ("Z+24 BodyZ+10", _filter_pose([("ParamAngleZ", 24), ("ParamBodyAngleZ", 10), ("ParamHairSide", 1), ("ParamHairBack", 1)], avail)),
        ("X-25 Y-20 Hair+1", _filter_pose([("ParamAngleX", -25), ("ParamAngleY", -20), ("ParamHairFront", 1), ("ParamHairSide", 1), ("ParamHairBack", 1)], avail)),
    ]
    hair_png = out_dir / "qa_hair_sway.png"
    _render_zoomed_sheet(kukuri, model_path, hair_png, hair_poses, hair_crop, cols=4, tile_w=320, bg="#d8ecff")

    hand_poses = [
        ("rest", "default"),
        ("Arm/Hand -1", _filter_pose([("ParamHandR", -1.0), ("ParamArmRA", -8.0), ("ParamArmSwing", -1.0), ("ParamSkirt", -1.0)], avail)),
        ("Arm/Hand +1", _filter_pose([("ParamHandR", 1.0), ("ParamArmRA", 8.0), ("ParamArmSwing", 1.0), ("ParamSkirt", 1.0)], avail)),
        ("BodyX-10 Z-10", _filter_pose([("ParamBodyAngleX", -10), ("ParamBodyAngleZ", -10), ("ParamHandR", -1.0), ("ParamArmSwing", -1.0), ("ParamSkirt", -1.0)], avail)),
        ("BodyX+10 Z+10", _filter_pose([("ParamBodyAngleX", 10), ("ParamBodyAngleZ", 10), ("ParamHandR", 1.0), ("ParamArmSwing", 1.0), ("ParamSkirt", 1.0)], avail)),
        ("Breath=1 Tilt", _filter_pose([("ParamBreath", 1.0), ("ParamBodyAngleZ", 8), ("ParamHandR", 1.0), ("ParamArmSwing", 0.8)], avail)),
    ]
    hand_png = out_dir / "qa_hand_body.png"
    _render_zoomed_sheet(kukuri, model_path, hand_png, hand_poses, hand_crop, cols=3, tile_w=360, bg="#d8ecff")

    report: dict = {
        "model": str(model_path),
        "qa_chin_neck": str(chin_png),
        "qa_hair_sway": str(hair_png),
        "qa_hand_body": str(hand_png),
    }
    if mp4_path and mp4_path.is_file():
        report["video_audit"] = audit_video_stability(mp4_path, out_dir / "qa_video_24frames.png")

    (out_dir / "qa_report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    return report
