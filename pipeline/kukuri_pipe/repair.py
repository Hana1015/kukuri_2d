"""Stage 4: Automated kukuri check -> self-repair loop + motion flicker audit."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

from .autorig import build_rig_and_physics
from .clean import clean_and_build_psd


def find_kukuri_bin(explicit: Path | None = None) -> Path:
    if explicit and explicit.is_file():
        return explicit
    # Relative to kukuri_2d/pipeline/kukuri_pipe/repair.py -> kukuri_2d/target/release/kukuri.exe
    repo_root = Path(__file__).resolve().parents[2]
    for cand in (
        repo_root / "target" / "release" / "kukuri.exe",
        repo_root / "target" / "release" / "kukuri",
        repo_root / "target" / "debug" / "kukuri.exe",
        repo_root / "target" / "debug" / "kukuri",
    ):
        if cand.is_file():
            return cand
    raise FileNotFoundError("kukuri binary not found; build with `cargo build --release -p kukuri-cli`")


def run_kukuri(kukuri: Path, args: list[str], allow_fail: bool = False) -> subprocess.CompletedProcess:
    cmd = [str(kukuri), *args]
    res = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
    if res.returncode != 0 and not allow_fail:
        raise RuntimeError(f"kukuri failed ({res.returncode}): {' '.join(cmd)}\n{res.stdout}\n{res.stderr}")
    return res


def build_with_self_repair(
    source: Path,
    out_dir: Path,
    *,
    stem: str = "model",
    kukuri_bin: Path | None = None,
    max_iters: int = 3,
    enable_skinning: bool = True,
) -> dict:
    """Run clean -> export .aom -> autorig -> patch -> kukuri check --strict,
    automatically repairing detected issues up to `max_iters` rounds."""
    kukuri = find_kukuri_bin(kukuri_bin)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    blush_scrub_pad = 10
    sclera_tuck_px = 1.5
    physics_damping = 1.0
    parallax_scale = 1.0
    use_skin = enable_skinning
    history: list[dict] = []

    rigged_aom = out_dir / f"{stem}_rigged.aom"
    face_sheet = out_dir / "face_verify.png"
    last_report: dict = {}

    for iteration in range(1, max_iters + 1):
        psd_path, lm_path, landmarks = clean_and_build_psd(
            source,
            out_dir,
            stem=stem,
            blush_scrub_pad=blush_scrub_pad,
            sclera_tuck_px=sclera_tuck_px,
        )
        base_aom = out_dir / f"{stem}_base.aom"
        run_kukuri(kukuri, ["export", str(psd_path), str(base_aom)])

        # Sync exact canvas PPU & origin from imported .aom so coordinates are 100% exact
        info_res = run_kukuri(kukuri, ["info", str(base_aom), "--json"])
        info = json.loads(info_res.stdout)
        canvas = info.get("canvas", {})
        if canvas:
            landmarks["canvas"]["ppu"] = float(canvas.get("ppu", landmarks["canvas"]["ppu"]))
            landmarks["canvas"]["ox"] = float(canvas.get("width", landmarks["canvas"]["width"])) * 0.5
            landmarks["canvas"]["oy"] = float(canvas.get("height", landmarks["canvas"]["height"])) * 0.5
            lm_path.write_text(json.dumps(landmarks, indent=2, ensure_ascii=False), encoding="utf-8")

        ops_path, phys_path, rig_meta = build_rig_and_physics(
            landmarks,
            out_dir,
            enable_skinning=use_skin,
            physics_damping_scale=physics_damping,
            parallax_scale=parallax_scale,
        )
        patch_res = run_kukuri(kukuri, ["patch", str(base_aom), str(ops_path), "-o", str(rigged_aom)], allow_fail=True)
        if patch_res.returncode != 0 and use_skin and "EmptyPiece" in (patch_res.stderr + patch_res.stdout):
            # Fallback cleanly if a thin strand could not be cut into skin pieces
            use_skin = False
            ops_path, phys_path, rig_meta = build_rig_and_physics(
                landmarks,
                out_dir,
                enable_skinning=False,
                physics_damping_scale=physics_damping,
                parallax_scale=parallax_scale,
            )
            run_kukuri(kukuri, ["patch", str(base_aom), str(ops_path), "-o", str(rigged_aom)])
        elif patch_res.returncode != 0:
            raise RuntimeError(f"kukuri patch failed:\n{patch_res.stdout}\n{patch_res.stderr}")

        chk = run_kukuri(
            kukuri,
            ["check", str(rigged_aom), "--strict", "--json", "--sheet", str(face_sheet)],
            allow_fail=True,
        )
        raw_json = chk.stdout.strip()
        if not raw_json and chk.stderr.strip():
            err_txt = chk.stderr.strip()
            if err_txt.startswith("kukuri:"):
                err_txt = err_txt[len("kukuri:") :].strip()
            raw_json = err_txt
        try:
            report = json.loads(raw_json)
        except json.JSONDecodeError:
            report = {"errors": 1, "warnings": 0, "findings": [{"code": "parse-error", "message": chk.stdout + chk.stderr}]}
        last_report = report
        codes = {f.get("code", "") for f in report.get("findings", [])}
        history.append({"iter": iteration, "errors": report.get("errors", 0), "warnings": report.get("warnings", 0), "codes": sorted(codes)})

        if chk.returncode == 0 and report.get("errors", 0) == 0 and report.get("warnings", 0) == 0:
            break

        # Deterministic self-repair rules driven by check findings
        repaired = False
        if "eye-closed-residue" in codes:
            blush_scrub_pad += 8
            repaired = True
        if codes & {"eye-upper-leak", "eye-lower-leak", "eye-closed-leak"}:
            sclera_tuck_px += 1.0
            repaired = True
        if "physics-stability" in codes:
            physics_damping *= 1.35
            repaired = True
        if codes & {"joint-detach", "motion-seam-gap"}:
            parallax_scale *= 0.80
            repaired = True
        if not repaired:
            break

    return {
        "rigged_aom": str(rigged_aom),
        "face_verify": str(face_sheet),
        "passed": last_report.get("errors", 1) == 0 and last_report.get("warnings", 1) == 0,
        "iterations": history,
        "check_report": last_report,
    }
