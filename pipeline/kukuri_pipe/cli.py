"""Compact agent-friendly CLI for kukuri-pipe (2 input routes: PSD or PNG->Vector)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .qa import generate_qa_sheets
from .repair import build_with_self_repair
from .showcase import render_showcase_and_exports
from .svg_split import split_svg_cli
from .underlayers import prepare_ai_underlayer
from .vectorize import audit_layers, vector_build, vector_init


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(
        prog="kukuri-pipe",
        description="High-quality Live2D pipeline for kukuri_2d (Route A: PSD, Route B: PNG -> VTracer SVG).",
    )
    sub = p.add_subparsers(dest="cmd", required=True)

    # Route B: PNG -> VTracer 4-stage vector reconstruction
    vi = sub.add_parser("vector-init", help="Preprocess PNG, trace via VTracer, partition into Live2D SVGs, and score fidelity")
    vi.add_argument("png", type=Path)
    vi.add_argument("-o", "--out", type=Path, required=True)
    vi.add_argument("--hierarchical", default="cutout", choices=("cutout", "stacked"))
    vi.add_argument("--filter-speckle", type=int, default=6)
    vi.add_argument("--color-precision", type=int, default=6)
    vi.add_argument("--gradient-step", type=int, default=16)
    vi.add_argument("--simplify", type=float, default=1.5)

    vb = sub.add_parser("vector-build", help="Rasterize layers_svg/*.svg -> layers_png/*.png and measure fidelity vs ref PNG")
    vb.add_argument("work_dir", type=Path)
    vb.add_argument("--ref", type=Path, default=None)

    ss = sub.add_parser("svg-split", help="Classify VTracer SVG <path> elements directly into per-layer SVGs + PNGs (zero raster threshold slicing)")
    ss.add_argument("svg", type=Path)
    ss.add_argument("-o", "--out", type=Path, required=True)
    ss.add_argument("--spec", type=Path, default=None, help="AI-authored layer split spec JSON")
    ss.add_argument("--ref", type=Path, default=None, help="Optional reference PNG for silhouette alpha noise filtering")

    au_l = sub.add_parser("align-underlayer", help="Cut out white bg, sub-pixel ECC-align AI-generated occluded under-layer to reference PNG, and optionally vectorize")
    au_l.add_argument("ai_img", type=Path)
    au_l.add_argument("--ref", type=Path, required=True)
    au_l.add_argument("-o", "--out", type=Path, required=True)
    au_l.add_argument("--region", default="auto", choices=("auto", "full", "body", "face", "backhair", "fronthair"))
    au_l.add_argument("--punch-pockets-below-y", type=int, default=None)
    au_l.add_argument("--svg-out", type=Path, default=None)

    # Both routes: Pre-rig layer audit
    au = sub.add_parser("audit-layers", help="Audit PSD or PNG layer directory for missing slots and anatomical overlaps")
    au.add_argument("source", type=Path)

    # Full build: Clean -> AutoRig -> kukuri check --strict + self-repair -> Showcase & moc3/cmo3
    bd = sub.add_parser("build", help="Clean, auto-rig, self-repair via kukuri check --strict, and optionally render showcase + exports")
    bd.add_argument("source", type=Path, help="Input .psd file or separated layer PNG directory")
    bd.add_argument("-o", "--out", type=Path, required=True)
    bd.add_argument("--name", default="model")
    bd.add_argument("--kukuri", type=Path, default=None)
    bd.add_argument("--max-iters", type=int, default=3)
    bd.add_argument("--no-skin", action="store_true")
    bd.add_argument("--no-video", action="store_true")
    bd.add_argument("--no-gif", action="store_true")
    bd.add_argument("--width", type=int, default=720)
    bd.add_argument("--fps", type=int, default=60)

    # Standalone showcase + export for an existing .aom/.model3.json
    sc = sub.add_parser("showcase", help="Render 4-part 60fps showcase video and export moc3/cmo3")
    sc.add_argument("model", type=Path)
    sc.add_argument("-o", "--out", type=Path, required=True)
    sc.add_argument("--name", default="model")
    sc.add_argument("--kukuri", type=Path, default=None)
    sc.add_argument("--width", type=int, default=720)
    sc.add_argument("--fps", type=int, default=60)
    sc.add_argument("--no-gif", action="store_true")
    sc.add_argument("--no-export", action="store_true")

    # Zoomed visual QA sheets + video stability audit
    qa = sub.add_parser("qa-sheets", help="Render zoomed chin/neck, hair/twintail, hand/body, and 24-frame video QA sheets")
    qa.add_argument("model", type=Path)
    qa.add_argument("-o", "--out", type=Path, required=True)
    qa.add_argument("--mp4", type=Path, default=None)
    qa.add_argument("--kukuri", type=Path, default=None)

    args = p.parse_args(argv)

    if args.cmd == "vector-init":
        spec = vector_init(
            args.png,
            args.out,
            hierarchical=args.hierarchical,
            filter_speckle=args.filter_speckle,
            color_precision=args.color_precision,
            gradient_step=args.gradient_step,
            simplify=args.simplify,
        )
        # Emit compact JSON summary to keep agent context clean
        summary = {
            "engine": spec["engine"],
            "svgo_optimized": spec["svgo_optimized"],
            "svg_bytes": spec["svg_bytes"],
            "path_count": spec["path_count"],
            "color_count": spec["color_count"],
            "fidelity": spec["fidelity"],
            "populated_slots": len(spec["populated_slots"]),
            "svg_dir": spec["svg_dir"],
            "spec": str(args.out / "vector_spec.json"),
        }
        print(json.dumps(summary, ensure_ascii=False))
        return 0

    if args.cmd == "vector-build":
        rep = vector_build(args.work_dir, ref_png=args.ref)
        print(json.dumps(rep, ensure_ascii=False))
        return 0

    if args.cmd == "svg-split":
        rep = split_svg_cli(args.svg, args.out, spec_json=args.spec, ref_png=args.ref)
        print(json.dumps(rep, ensure_ascii=False))
        return 0

    if args.cmd == "align-underlayer":
        rep = prepare_ai_underlayer(
            args.ai_img,
            args.ref,
            args.out,
            region=args.region,
            vectorize_svg=args.svg_out,
            punch_pockets_below_y=args.punch_pockets_below_y,
        )
        print(json.dumps(rep, ensure_ascii=False))
        return 0

    if args.cmd == "audit-layers":
        rep = audit_layers(args.source)
        print(json.dumps(rep, ensure_ascii=False))
        return 0 if rep["errors"] == 0 else 1

    if args.cmd == "build":
        res = build_with_self_repair(
            args.source,
            args.out,
            stem=args.name,
            kukuri_bin=args.kukuri,
            max_iters=args.max_iters,
            enable_skinning=not args.no_skin,
        )
        out: dict = {"build": res}
        if not args.no_video:
            lm_path = args.out / "landmarks.json"
            lm = json.loads(lm_path.read_text(encoding="utf-8")) if lm_path.is_file() else None
            out["deliverables"] = render_showcase_and_exports(
                Path(res["rigged_aom"]),
                args.out,
                stem=args.name,
                kukuri_bin=args.kukuri,
                width=args.width,
                fps=args.fps,
                render_gif=not args.no_gif,
                export_vts=True,
                landmarks=lm,
            )
        print(json.dumps(out, ensure_ascii=False))
        return 0 if res["passed"] else 1

    if args.cmd == "showcase":
        out = render_showcase_and_exports(
            args.model,
            args.out,
            stem=args.name,
            kukuri_bin=args.kukuri,
            width=args.width,
            fps=args.fps,
            render_gif=not args.no_gif,
            export_vts=not args.no_export,
        )
        print(json.dumps(out, ensure_ascii=False))
        return 0

    if args.cmd == "qa-sheets":
        out = generate_qa_sheets(args.model, args.out, mp4_path=args.mp4, kukuri_bin=args.kukuri)
        print(json.dumps(out, ensure_ascii=False))
        return 0

    return 1


if __name__ == "__main__":
    sys.exit(main())
