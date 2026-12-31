"""Stage 3: Hiyori-Pro-grade 2.5D auto-rigging, shared-curve eye/mouth warps,
9-corner Head XY parallax, C1-continuous body hierarchy, Cubism `skin` chains,
and damped multi-chain `.physics3.json` generation.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

from .clean import eye_rest_curves, eye_target_curves, mouth_rest_curves, mouth_target_curves


def _make_warp_points(
    rows: int,
    cols: int,
    bx0: float,
    by0: float,
    bx1: float,
    by1: float,
    map_fn,
    px_to_model,
) -> list[dict]:
    pts = []
    for r in range(rows + 1):
        v = r / rows
        y = by0 + (by1 - by0) * v
        for c in range(cols + 1):
            u = c / cols
            x = bx0 + (bx1 - bx0) * u
            tx, ty = map_fn(x, y, u, v)
            mx, my = px_to_model(tx, ty)
            pts.append({"row": r, "col": c, "x": round(mx, 6), "y": round(my, 6)})
    return pts


def _union_bbox(layers: list[dict], pad: float = 8.0, w: float = 1024.0, h: float = 1536.0) -> tuple[float, float, float, float]:
    x0 = min(l["bbox"][0] for l in layers) - pad
    y0 = min(l["bbox"][1] for l in layers) - pad
    x1 = max(l["bbox"][2] for l in layers) + pad
    y1 = max(l["bbox"][3] for l in layers) + pad
    return max(0.0, x0), max(0.0, y0), min(w, x1), min(h, y1)


def _bounds_model(bx0: float, by0: float, bx1: float, by1: float, px_to_model) -> list[float]:
    mx0, my0 = px_to_model(bx0, by0)
    mx1, my1 = px_to_model(bx1, by1)
    return [round(mx0, 6), round(my0, 6), round(mx1, 6), round(my1, 6)]


def build_rig_and_physics(
    landmarks: dict,
    out_dir: Path,
    *,
    enable_skinning: bool = True,
    physics_damping_scale: float = 1.0,
    parallax_scale: float = 1.0,
) -> tuple[Path, Path, dict]:
    """Generate `rig_ops.json` and `physics.physics3.json` from `landmarks.json`."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    cv = landmarks["canvas"]
    w = float(cv["width"])
    h = float(cv["height"])
    ppu = float(cv.get("ppu", max(w, h)))
    ox = float(cv.get("ox", w * 0.5))
    oy = float(cv.get("oy", h * 0.5))

    def px_to_model(x: float, y: float) -> tuple[float, float]:
        return (x - ox) / ppu, (y - oy) / ppu

    layers: list[dict] = landmarks["layers"]
    by_slot: dict[str, list[dict]] = {}
    for l in layers:
        if l.get("slot"):
            by_slot.setdefault(l["slot"], []).append(l)

    def slot_names(slot: str) -> list[str]:
        return [x["name"] for x in by_slot.get(slot, [])]

    def first_name(slot: str) -> str | None:
        xs = by_slot.get(slot)
        return xs[0]["name"] if xs else None

    ops: list[dict] = []

    # ------------------------------------------------------------------
    # 1. Standard Live2D Cubism Parameters
    # ------------------------------------------------------------------
    std_params = [
        ("ParamAngleX", -30.0, 0.0, 30.0, "Angle X"),
        ("ParamAngleY", -30.0, 0.0, 30.0, "Angle Y"),
        ("ParamAngleZ", -30.0, 0.0, 30.0, "Angle Z"),
        ("ParamEyeLOpen", 0.0, 1.0, 1.2, "EyeL Open"),
        ("ParamEyeROpen", 0.0, 1.0, 1.2, "EyeR Open"),
        ("ParamEyeLSmile", 0.0, 0.0, 1.0, "EyeL Smile"),
        ("ParamEyeRSmile", 0.0, 0.0, 1.0, "EyeR Smile"),
        ("ParamEyeBallX", -1.0, 0.0, 1.0, "Eyeball X"),
        ("ParamEyeBallY", -1.0, 0.0, 1.0, "Eyeball Y"),
        ("ParamEyeHighlightSway", -1.0, 0.0, 1.0, "Eye Highlight Sway"),
        ("ParamBrowLY", -1.0, 0.0, 1.0, "BrowL Y"),
        ("ParamBrowRY", -1.0, 0.0, 1.0, "BrowR Y"),
        ("ParamBrowLAngle", -1.0, 0.0, 1.0, "BrowL Angle"),
        ("ParamBrowRAngle", -1.0, 0.0, 1.0, "BrowR Angle"),
        ("ParamMouthForm", -1.0, 0.25, 1.0, "Mouth Form"),
        ("ParamMouthOpenY", 0.0, 0.0, 1.0, "Mouth Open"),
        ("ParamCheek", 0.0, 0.35, 1.0, "Cheek"),
        ("ParamBodyAngleX", -10.0, 0.0, 10.0, "Body X"),
        ("ParamBodyAngleY", -10.0, 0.0, 10.0, "Body Y"),
        ("ParamBodyAngleZ", -10.0, 0.0, 10.0, "Body Z"),
        ("ParamBreath", 0.0, 0.0, 1.0, "Breath"),
        ("ParamHairFront", -1.0, 0.0, 1.0, "Hair Front Sway"),
        ("ParamHairSide", -1.0, 0.0, 1.0, "Hair Side Sway"),
        ("ParamHairBack", -1.0, 0.0, 1.0, "Hair Back Sway"),
        ("ParamSkirt", -1.0, 0.0, 1.0, "Skirt Sway"),
    ]
    for pid, mn, df, mx, pname in std_params:
        ops.append({"op": "create-param", "id": pid, "min": mn, "default": df, "max": mx, "name": pname})

    # ------------------------------------------------------------------
    # 2. Clipping Masks & Mesh Subdivision
    # ------------------------------------------------------------------
    for side in ("R", "L"):
        sc = first_name(f"eye_{side}_sclera")
        if sc:
            for child_slot in (f"eye_{side}_iris", f"eye_{side}_highlight"):
                for cname in slot_names(child_slot):
                    ops.append({"op": "set-masks", "mesh": cname, "masks": [sc]})
    mcav = first_name("mouth_cavity")
    if mcav:
        for tname in slot_names("mouth_tongue"):
            ops.append({"op": "set-masks", "mesh": tname, "masks": [mcav]})

    # Subdivide all animated/curved meshes so warp deformers and skinning cuts never show jagged quads
    for l in layers:
        subdiv_times = 3 if l["category"] in ("eye_R", "eye_L", "mouth", "hair_side", "hair_front", "hair_back", "face") else 2
        if l.get("skin_candidate"):
            subdiv_times = 3
        ops.append({"op": "subdivide", "target": l["name"], "times": subdiv_times})

    # ------------------------------------------------------------------
    # 3. Exact Shared-Curve Eye Leaf Warps (built bottom-up in root space)
    # ------------------------------------------------------------------
    face_feature_objs: list[str] = []
    eyes = landmarks.get("eyes", {})
    for side in ("R", "L"):
        eye = eyes.get(side)
        if not eye:
            continue
        p_open = f"ParamEye{side}Open"
        p_smile = f"ParamEye{side}Smile"
        bx0, by0, bx1, by1 = eye["bx0"], eye["by0"], eye["bx1"], eye["by1"]
        b_mod = _bounds_model(bx0, by0, bx1, by1, px_to_model)

        eye_parts: list[tuple[str, str, str]] = []
        for role, suffix in (
            ("sclera", "sclera"),
            ("upper", "eyelash_upper"),
            ("lower", "eyelash_lower"),
            ("crease", "eyelid_crease"),
            ("skin", "eyelid_skin"),
        ):
            mname = first_name(f"eye_{side}_{suffix}")
            if mname:
                eye_parts.append((role, suffix, mname))

        def map_eye(role: str, open_v: float, smile_v: float):
            def _fn(x: float, y: float, _u: float, _v: float) -> tuple[float, float]:
                yu0, yl0 = eye_rest_curves(eye, x)
                yu1, yl1 = eye_target_curves(eye, x, open_v, smile_v)
                h0 = max(2.0, yl0 - yu0)
                if role == "sclera":
                    frac = (y - yu0) / h0
                    if frac <= 0.0:
                        return x, yu1 + (y - yu0)
                    if frac >= 1.0:
                        return x, yl1 + (y - yl0)
                    return x, yu1 + frac * (yl1 - yu1)
                if role in ("upper", "crease"):
                    dy = yu1 - yu0
                    return x, y + dy
                if role == "lower":
                    dy = yl1 - yl0
                    return x, y + dy
                # eyelid_skin tracks upper lash cleanly with soft vertical stretch above eye
                if y <= yu0:
                    return x, y + (yu1 - yu0) * max(0.0, 1.0 - (yu0 - y) / max(12.0, h0))
                return x, y + (yu1 - yu0)
            return _fn

        for role, _, mname in eye_parts:
            wid = f"WarpEye{side}_{role}"
            ops.append({
                "op": "create-deformer",
                "kind": "warp",
                "id": wid,
                "objects": [mname],
                "rows": 4,
                "cols": 10,
                "bounds": b_mod,
            })
            ops.append({"op": "add-keys", "target": wid, "param": p_open, "keys": [0.0, 0.25, 0.5, 0.75, 1.0, 1.2]})
            ops.append({"op": "add-keys", "target": wid, "param": p_smile, "keys": [0.0, 1.0]})
            for sv in (0.0, 1.0):
                for ov in (0.0, 0.25, 0.5, 0.75, 1.0, 1.2):
                    if ov == 1.0 and sv == 0.0:
                        continue
                    pts = _make_warp_points(4, 10, bx0, by0, bx1, by1, map_eye(role, ov, sv), px_to_model)
                    ops.append({
                        "op": "deform-warp",
                        "target": wid,
                        "points": pts,
                        "params": {p_open: ov, p_smile: sv},
                    })
            face_feature_objs.append(wid)

            # Fade sclera & lower lash to 0 at closed eye to prevent leaks and double-lines
            if role in ("sclera", "lower"):
                ops.append({"op": "add-keys", "target": mname, "param": p_open, "keys": [0.0, 0.15, 1.0]})
                ops.append({"op": "set-opacity", "target": mname, "opacity": 0.0, "params": {p_open: 0.0}})
                ops.append({"op": "set-opacity", "target": mname, "opacity": 0.85 if role == "lower" else 1.0, "params": {p_open: 0.15}})

        # Iris + Highlight gaze tracking & physics highlight sway
        iris_name = first_name(f"eye_{side}_iris")
        hl_name = first_name(f"eye_{side}_highlight")
        gaze_objs = [x for x in (iris_name, hl_name) if x]
        if gaze_objs:
            if hl_name:
                hl_id = f"RotEye{side}_Highlight"
                hx, hy = px_to_model(eye["xc"], 0.5 * (by0 + by1))
                ops.append({"op": "create-deformer", "kind": "rotation", "id": hl_id, "objects": [hl_name], "pivot": [round(hx, 6), round(hy, 6)]})
                ops.append({"op": "add-keys", "target": hl_id, "param": "ParamEyeHighlightSway", "keys": [-1.0, 0.0, 1.0]})
                amp = 2.2 / ppu
                ops.append({"op": "translate", "target": hl_id, "dx": -amp, "dy": amp * 0.5, "params": {"ParamEyeHighlightSway": -1.0}})
                ops.append({"op": "translate", "target": hl_id, "dx": amp, "dy": -amp * 0.5, "params": {"ParamEyeHighlightSway": 1.0}})
                gaze_objs = [x for x in (iris_name, hl_id) if x]
            gid = f"RotEye{side}_Gaze"
            gx, gy = px_to_model(eye["xc"], 0.5 * (by0 + by1))
            ops.append({"op": "create-deformer", "kind": "rotation", "id": gid, "objects": gaze_objs, "pivot": [round(gx, 6), round(gy, 6)]})
            ops.append({"op": "add-keys", "target": gid, "param": "ParamEyeBallX", "keys": [-1.0, 0.0, 1.0]})
            ops.append({"op": "add-keys", "target": gid, "param": "ParamEyeBallY", "keys": [-1.0, 0.0, 1.0]})
            gx_shift = (eye["hw"] * 0.28) / ppu
            gy_shift = ((by1 - by0) * 0.14) / ppu
            for ex in (-1.0, 0.0, 1.0):
                for ey in (-1.0, 0.0, 1.0):
                    if ex == 0.0 and ey == 0.0:
                        continue
                    ops.append({
                        "op": "translate",
                        "target": gid,
                        "dx": round(ex * gx_shift, 6),
                        "dy": round(-ey * gy_shift, 6),
                        "params": {"ParamEyeBallX": ex, "ParamEyeBallY": ey},
                    })
            face_feature_objs.append(gid)

    # ------------------------------------------------------------------
    # 4. Exact Shared-Curve Mouth Leaf Warps (5-vowel + smile/pout)
    # ------------------------------------------------------------------
    mouth = landmarks.get("mouth")
    if mouth:
        mbx0, mby0, mbx1, mby1 = mouth["bx0"], mouth["by0"], mouth["bx1"], mouth["by1"]
        mb_mod = _bounds_model(mbx0, mby0, mbx1, mby1, px_to_model)
        mouth_roles = [
            ("cavity", [x for s in ("mouth_cavity", "mouth_tongue") for x in slot_names(s)]),
            ("upper", slot_names("mouth_upper_lip")),
            ("lower", slot_names("mouth_lower_lip")),
        ]

        def map_mouth(role: str, open_v: float, form_v: float):
            def _fn(x: float, y: float, _u: float, _v: float) -> tuple[float, float]:
                yu0, yl0 = mouth_rest_curves(mouth, x)
                tx, yu1, yl1 = mouth_target_curves(mouth, x, open_v, form_v)
                h0 = max(2.0, yl0 - yu0)
                if role == "cavity":
                    frac = (y - yu0) / h0
                    if frac <= 0.0:
                        return tx, yu1 + (y - yu0)
                    if frac >= 1.0:
                        return tx, yl1 + (y - yl0)
                    return tx, yu1 + frac * (yl1 - yu1)
                if role == "upper":
                    return tx, y + (yu1 - yu0)
                return tx, y + (yl1 - yl0)
            return _fn

        for role, mobjs in mouth_roles:
            if not mobjs:
                continue
            wid = f"WarpMouth_{role}"
            ops.append({
                "op": "create-deformer",
                "kind": "warp",
                "id": wid,
                "objects": mobjs,
                "rows": 4,
                "cols": 8,
                "bounds": mb_mod,
            })
            ops.append({"op": "add-keys", "target": wid, "param": "ParamMouthOpenY", "keys": [0.0, 0.25, 0.5, 0.75, 1.0]})
            ops.append({"op": "add-keys", "target": wid, "param": "ParamMouthForm", "keys": [-1.0, 0.25, 1.0]})
            for fv in (-1.0, 0.25, 1.0):
                for ov in (0.0, 0.25, 0.5, 0.75, 1.0):
                    pts = _make_warp_points(4, 8, mbx0, mby0, mbx1, mby1, map_mouth(role, ov, fv), px_to_model)
                    ops.append({
                        "op": "deform-warp",
                        "target": wid,
                        "points": pts,
                        "params": {"ParamMouthOpenY": ov, "ParamMouthForm": fv},
                    })
            face_feature_objs.append(wid)

            if role in ("cavity", "lower"):
                for mn in mobjs:
                    ops.append({"op": "add-keys", "target": mn, "param": "ParamMouthOpenY", "keys": [0.0, 0.08, 1.0]})
                    ops.append({"op": "set-opacity", "target": mn, "opacity": 0.0, "params": {"ParamMouthOpenY": 0.0}})
                    ops.append({"op": "set-opacity", "target": mn, "opacity": 1.0, "params": {"ParamMouthOpenY": 0.08}})

    # ------------------------------------------------------------------
    # 5. Eyebrows, Cheek Blush, and Nose
    # ------------------------------------------------------------------
    for side in ("R", "L"):
        bname = first_name(f"brow_{side}")
        if bname:
            bl = by_slot[f"brow_{side}"][0]
            bx0, by0, bx1, by1 = bl["bbox"]
            bcx, bcy = px_to_model(0.5 * (bx0 + bx1), 0.5 * (by0 + by1))
            bid = f"RotBrow_{side}"
            ops.append({"op": "create-deformer", "kind": "rotation", "id": bid, "objects": [bname], "pivot": [round(bcx, 6), round(bcy, 6)]})
            p_by = f"ParamBrow{side}Y"
            p_ba = f"ParamBrow{side}Angle"
            ops.append({"op": "add-keys", "target": bid, "param": p_by, "keys": [-1.0, 0.0, 1.0]})
            ops.append({"op": "add-keys", "target": bid, "param": p_ba, "keys": [-1.0, 0.0, 1.0]})
            dy = max(6.0, (by1 - by0) * 0.75) / ppu
            ang_sign = 1.0 if side == "R" else -1.0
            for byv in (-1.0, 0.0, 1.0):
                for bav in (-1.0, 0.0, 1.0):
                    if byv == 0.0 and bav == 0.0:
                        continue
                    if byv != 0.0:
                        ops.append({"op": "translate", "target": bid, "dx": 0.0, "dy": round(-byv * dy, 6), "params": {p_by: byv, p_ba: bav}})
                    if bav != 0.0:
                        ops.append({"op": "rotate", "target": bid, "deg": round(bav * 14.0 * ang_sign, 4), "params": {p_by: byv, p_ba: bav}})
            face_feature_objs.append(bid)

    for bslot in ("cheek_blush_R", "cheek_blush_L", "cheek_blush"):
        for bn in slot_names(bslot):
            ops.append({"op": "add-keys", "target": bn, "param": "ParamCheek", "keys": [0.0, 0.35, 1.0]})
            ops.append({"op": "set-opacity", "target": bn, "opacity": 0.0, "params": {"ParamCheek": 0.0}})
            ops.append({"op": "set-opacity", "target": bn, "opacity": 0.45, "params": {"ParamCheek": 0.35}})
            ops.append({"op": "set-opacity", "target": bn, "opacity": 1.0, "params": {"ParamCheek": 1.0}})
            face_feature_objs.append(bn)
    for nn in slot_names("nose"):
        face_feature_objs.append(nn)

    # ------------------------------------------------------------------
    # 6. Hiyori-Pro 9-Corner 2.5D Head XY Parallax + RotHead
    # ------------------------------------------------------------------
    face_layers = [l for l in layers if l["slot"] == "face_base"]
    if face_layers:
        fx0, fy0, fx1, fy1 = _union_bbox(face_layers, pad=18.0, w=w, h=h)
    else:
        fx0, fy0, fx1, fy1 = w * 0.35, h * 0.08, w * 0.65, h * 0.30
    fw = max(40.0, fx1 - fx0)
    fh = max(40.0, fy1 - fy0)
    fcx, fcy = 0.5 * (fx0 + fx1), 0.5 * (fy0 + fy1)

    head_children: list[str] = []

    def add_9corner_parallax_warp(
        wid: str,
        objs: list[str],
        bx0: float,
        by0: float,
        bx1: float,
        by1: float,
        sx_px: float,
        sy_px: float,
        foreshorten: float = 0.08,
        extra_sway_param: str | None = None,
        sway_px: float = 0.0,
    ) -> None:
        if not objs:
            return
        ops.append({
            "op": "create-deformer",
            "kind": "warp",
            "id": wid,
            "objects": objs,
            "rows": 3,
            "cols": 3,
            "bounds": _bounds_model(bx0, by0, bx1, by1, px_to_model),
        })
        ops.append({"op": "add-keys", "target": wid, "param": "ParamAngleX", "keys": [-30.0, 0.0, 30.0]})
        ops.append({"op": "add-keys", "target": wid, "param": "ParamAngleY", "keys": [-30.0, 0.0, 30.0]})
        sway_vals = (-1.0, 0.0, 1.0) if extra_sway_param else (0.0,)
        if extra_sway_param:
            ops.append({"op": "add-keys", "target": wid, "param": extra_sway_param, "keys": [-1.0, 0.0, 1.0]})

        for ax in (-30.0, 0.0, 30.0):
            for ay in (-30.0, 0.0, 30.0):
                for sw in sway_vals:
                    if ax == 0.0 and ay == 0.0 and sw == 0.0:
                        continue
                    nx = (ax / 30.0) * parallax_scale
                    ny = (ay / 30.0) * parallax_scale

                    def _m(x: float, y: float, u: float, v: float) -> tuple[float, float]:
                        du = (u - 0.5) * 2.0
                        dv = (v - 0.5) * 2.0
                        # 2.5D spherical foreshortening + lateral/vertical shift
                        tx = x + nx * sx_px * (1.0 - foreshorten * abs(du)) - abs(nx) * foreshorten * 0.5 * (x - fcx)
                        ty = y - ny * sy_px + nx * ny * 0.14 * sy_px * du - abs(ny) * 0.03 * (y - fcy)
                        # Soft bottom-weighted sway for hair layers
                        if extra_sway_param:
                            tx += sw * sway_px * (v ** 1.6)
                            ty += abs(sw) * sway_px * 0.06 * (v ** 1.6)
                        return tx, ty

                    pts = _make_warp_points(3, 3, bx0, by0, bx1, by1, _m, px_to_model)
                    pdict = {"ParamAngleX": ax, "ParamAngleY": ay}
                    if extra_sway_param:
                        pdict[extra_sway_param] = sw
                    ops.append({"op": "deform-warp", "target": wid, "points": pts, "params": pdict})
        head_children.append(wid)

    # Face features (strong foreground 2.5D parallax)
    add_9corner_parallax_warp("WarpFaceFeatures", face_feature_objs, fx0, fy0, fx1, fy1, fw * 0.14, fh * 0.11, 0.10)
    # Face base (moderate parallax -> eyes/mouth shift across cheek contour naturally)
    add_9corner_parallax_warp("WarpFaceBase", slot_names("face_base"), fx0, fy0, fx1, fy1, fw * 0.06, fh * 0.06, 0.06)
    # Ears (opposite X parallax!)
    ear_layers = [l for l in layers if l["slot"] in ("ear_R", "ear_L")]
    if ear_layers:
        ex0, ey0, ex1, ey1 = _union_bbox(ear_layers, pad=12.0, w=w, h=h)
        add_9corner_parallax_warp("WarpEars", [l["name"] for l in ear_layers], ex0, ey0, ex1, ey1, -fw * 0.07, fh * 0.04, 0.04)

    # Front hair & front ornaments (strong foreground parallax + physics sway)
    hf_layers = [l for l in layers if l["rig_group"] == "hair_front" and not l.get("skin_candidate")]
    if hf_layers:
        hfx0, hfy0, hfx1, hfy1 = _union_bbox(hf_layers, pad=14.0, w=w, h=h)
        add_9corner_parallax_warp(
            "WarpHairFront",
            [l["name"] for l in hf_layers],
            hfx0,
            hfy0,
            hfx1,
            hfy1,
            fw * 0.16,
            fh * 0.12,
            0.08,
            extra_sway_param="ParamHairFront",
            sway_px=fw * 0.14,
        )

    # Back hair (opposite background parallax + physics sway)
    hb_layers = [l for l in layers if l["rig_group"] == "hair_back" and not l.get("skin_candidate")]
    if hb_layers:
        hbx0, hby0, hbx1, hby1 = _union_bbox(hb_layers, pad=16.0, w=w, h=h)
        add_9corner_parallax_warp(
            "WarpHairBack",
            [l["name"] for l in hb_layers],
            hbx0,
            hby0,
            hbx1,
            hby1,
            -fw * 0.11,
            -fh * 0.07,
            0.04,
            extra_sway_param="ParamHairBack",
            sway_px=fw * 0.22,
        )

    # Side hair non-skinned fallback (or all side hair if skinning disabled)
    hs_warp_layers = [
        l for l in layers
        if l["rig_group"] in ("hair_side_R", "hair_side_L") and not (enable_skinning and l.get("skin_candidate"))
    ]
    if hs_warp_layers:
        hsx0, hsy0, hsx1, hsy1 = _union_bbox(hs_warp_layers, pad=14.0, w=w, h=h)
        add_9corner_parallax_warp(
            "WarpHairSide",
            [l["name"] for l in hs_warp_layers],
            hsx0,
            hsy0,
            hsx1,
            hsy1,
            fw * 0.08,
            fh * 0.07,
            0.05,
            extra_sway_param="ParamHairSide",
            sway_px=fw * 0.20,
        )

    # Head rotation deformer anchored at chin/neck pivot
    neck_layers = [l for l in layers if l["category"] == "neck"]
    if neck_layers:
        head_pivot_px = (fcx, float(neck_layers[0]["bbox"][1]) + 0.25 * (neck_layers[0]["bbox"][3] - neck_layers[0]["bbox"][1]))
    else:
        head_pivot_px = (fcx, fy1 + fh * 0.05)
    hpx, hpy = px_to_model(*head_pivot_px)
    ops.append({
        "op": "create-deformer",
        "kind": "rotation",
        "id": "RotHead",
        "objects": head_children,
        "pivot": [round(hpx, 6), round(hpy, 6)],
    })
    ops.append({"op": "add-keys", "target": "RotHead", "param": "ParamAngleZ", "keys": [-30.0, 0.0, 30.0]})
    ops.append({"op": "rotate", "target": "RotHead", "deg": -22.0, "params": {"ParamAngleZ": -30.0}})
    ops.append({"op": "rotate", "target": "RotHead", "deg": 22.0, "params": {"ParamAngleZ": 30.0}})

    # ------------------------------------------------------------------
    # 7. Real Cubism Skinning (`op: "skin"`) for Eligible Long Strands
    # ------------------------------------------------------------------
    skin_chains: list[dict] = []
    if enable_skinning:
        for l in layers:
            if not l.get("skin_candidate") or not l.get("skin_centerline_px"):
                continue
            path_mod = [[round(px_to_model(px, py)[0], 6), round(px_to_model(px, py)[1], 6)] for px, py in l["skin_centerline_px"]]
            prefix = f"ParamSkin_{l['name']}_"
            parent_def = None
            if l["rig_group"] == "hair_front":
                parent_def = "WarpHairFront" if hf_layers else "RotHead"
            elif l["rig_group"] in ("hair_side_R", "hair_side_L"):
                parent_def = "WarpFaceBase" if face_layers else "RotHead"
            elif l["rig_group"] == "hair_back":
                parent_def = "WarpHairBack" if hb_layers else "RotHead"
            skin_op: dict = {
                "op": "skin",
                "target": l["name"],
                "path": path_mod,
                "range": 28.0,
                "param_prefix": prefix,
            }
            if parent_def:
                skin_op["parent"] = parent_def
            ops.append(skin_op)
            skin_chains.append({
                "mesh": l["name"],
                "prefix": prefix,
                "joints": len(path_mod) - 1,
                "is_head": parent_def == "RotHead",
            })

    # ------------------------------------------------------------------
    # 8. C1-Continuous Body, Neck, Skirt & Breathing Hierarchy (Zero Gaps)
    # ------------------------------------------------------------------
    body_layers = [
        l for l in layers
        if l["category"] in ("body", "clothing", "neck", "custom")
        and not (enable_skinning and l.get("skin_candidate"))
    ]
    body_children: list[str] = ["RotHead"]
    if body_layers:
        bx0, by0, bx1, by1 = _union_bbox(body_layers, pad=16.0, w=w, h=h)
        bw, bh = max(40.0, bx1 - bx0), max(40.0, by1 - by0)
        ops.append({
            "op": "create-deformer",
            "kind": "warp",
            "id": "WarpBody",
            "objects": [l["name"] for l in body_layers],
            "rows": 4,
            "cols": 3,
            "bounds": _bounds_model(bx0, by0, bx1, by1, px_to_model),
        })
        ops.append({"op": "add-keys", "target": "WarpBody", "param": "ParamBodyAngleX", "keys": [-10.0, 0.0, 10.0]})
        ops.append({"op": "add-keys", "target": "WarpBody", "param": "ParamBreath", "keys": [0.0, 1.0]})
        ops.append({"op": "add-keys", "target": "WarpBody", "param": "ParamSkirt", "keys": [-1.0, 0.0, 1.0]})

        for bax in (-10.0, 0.0, 10.0):
            for br in (0.0, 1.0):
                for sk in (-1.0, 0.0, 1.0):
                    if bax == 0.0 and br == 0.0 and sk == 0.0:
                        continue
                    nbx = bax / 10.0

                    def _mb(x: float, y: float, u: float, v: float) -> tuple[float, float]:
                        # Keep feet/bottom grounded (v=1 -> 0 lateral shift); upper torso shifts smoothly
                        top_w = max(0.0, 1.0 - v) ** 1.15
                        tx = x + nbx * (bw * 0.045) * top_w
                        # Gentle chest expansion with breathing (peaks near v=0.25)
                        chest_w = math.exp(-((v - 0.25) ** 2) / 0.06)
                        ty = y - br * (bh * 0.012) * top_w
                        tx += br * (bw * 0.012) * chest_w * (u - 0.5) * 2.0
                        # Skirt sway peaks in lower-mid band without lifting feet
                        skirt_w = math.exp(-((v - 0.65) ** 2) / 0.05)
                        tx += sk * (bw * 0.065) * skirt_w
                        return tx, ty

                    pts = _make_warp_points(4, 3, bx0, by0, bx1, by1, _mb, px_to_model)
                    ops.append({
                        "op": "deform-warp",
                        "target": "WarpBody",
                        "points": pts,
                        "params": {"ParamBodyAngleX": bax, "ParamBreath": br, "ParamSkirt": sk},
                    })
        body_children.append("WarpBody")

    # Root body rotation anchored near feet so character stays grounded
    foot_y = max((l["bbox"][3] for l in layers), default=h * 0.94)
    bpx, bpy = px_to_model(fcx, float(foot_y))
    ops.append({
        "op": "create-deformer",
        "kind": "rotation",
        "id": "RotBody",
        "objects": body_children,
        "pivot": [round(bpx, 6), round(bpy, 6)],
    })
    ops.append({"op": "add-keys", "target": "RotBody", "param": "ParamBodyAngleZ", "keys": [-10.0, 0.0, 10.0]})
    ops.append({"op": "rotate", "target": "RotBody", "deg": -5.5, "params": {"ParamBodyAngleZ": -10.0}})
    ops.append({"op": "rotate", "target": "RotBody", "deg": 5.5, "params": {"ParamBodyAngleZ": 10.0}})

    # ------------------------------------------------------------------
    # 9. Damped Multi-Chain Physics (.physics3.json)
    # ------------------------------------------------------------------
    phys = _build_physics3(skin_chains, damping_scale=physics_damping_scale)
    phys_path = out_dir / "physics.physics3.json"
    phys_path.write_text(json.dumps(phys, indent=2, ensure_ascii=False), encoding="utf-8")
    ops.append({"op": "set-physics", "file": str(phys_path)})

    ops_path = out_dir / "rig_ops.json"
    ops_path.write_text(json.dumps({"ops": ops}, indent=2, ensure_ascii=False), encoding="utf-8")
    return ops_path, phys_path, {"op_count": len(ops), "skin_chains": skin_chains}


def _build_physics3(skin_chains: list[dict], damping_scale: float = 1.0) -> dict:
    """Build a stable, damped 60fps Live2D physics3.json covering hair, skirt, highlights, and skin chains."""
    settings = []
    dictionary = []

    def add_group(
        gid: str,
        name: str,
        inputs: list[tuple[str, float, str]],
        outputs: list[tuple[str, int, float]],
        n_verts: int,
        mobility: float,
        delay: float,
        accel: float,
        radius: float = 12.0,
    ) -> None:
        mob = max(0.55, min(0.92, mobility / max(0.5, damping_scale)))
        acc = max(0.5, min(1.4, accel / max(0.5, damping_scale)))
        verts = [{"Position": {"X": 0.0, "Y": 0.0}, "Mobility": 1.0, "Delay": 1.0, "Acceleration": 1.0, "Radius": 0.0}]
        for i in range(1, n_verts):
            verts.append({
                "Position": {"X": 0.0, "Y": float(i * radius)},
                "Mobility": round(mob, 3),
                "Delay": round(delay, 3),
                "Acceleration": round(acc, 3),
                "Radius": radius,
            })
        settings.append({
            "Id": gid,
            "Input": [
                {"Source": {"Target": "Parameter", "Id": p}, "Weight": w, "Type": k, "Reflect": False}
                for p, w, k in inputs
            ],
            "Output": [
                {
                    "Destination": {"Target": "Parameter", "Id": p},
                    "VertexIndex": vi,
                    "Scale": round(sc / max(0.5, damping_scale), 3),
                    "Weight": 100.0,
                    "Type": "Angle",
                    "Reflect": False,
                }
                for p, vi, sc in outputs
            ],
            "Vertices": verts,
            "Normalization": {
                "Position": {"Minimum": -10.0, "Default": 0.0, "Maximum": 10.0},
                "Angle": {"Minimum": -10.0, "Default": 0.0, "Maximum": 10.0},
            },
        })
        dictionary.append({"Id": gid, "Name": name})

    head_in = [("ParamAngleX", 60.0, "X"), ("ParamAngleZ", 60.0, "Angle"), ("ParamBodyAngleX", 40.0, "X"), ("ParamBodyAngleZ", 40.0, "Angle")]
    body_in = [("ParamBodyAngleX", 60.0, "X"), ("ParamBodyAngleZ", 60.0, "Angle"), ("ParamAngleX", 30.0, "X")]

    add_group("PhysicsSetting1", "HairFront", head_in, [("ParamHairFront", 1, 1.4)], 2, 0.86, 0.85, 1.15, 10.0)
    add_group("PhysicsSetting2", "HairSide", head_in, [("ParamHairSide", 2, 1.6)], 3, 0.88, 0.85, 1.10, 12.0)
    add_group("PhysicsSetting3", "HairBack", head_in, [("ParamHairBack", 2, 1.8)], 3, 0.88, 0.82, 1.05, 14.0)
    add_group("PhysicsSetting4", "Skirt", body_in, [("ParamSkirt", 2, 1.5)], 3, 0.86, 0.85, 1.10, 14.0)
    add_group("PhysicsSetting5", "EyeHighlight", head_in, [("ParamEyeHighlightSway", 1, 1.2)], 2, 0.84, 0.90, 1.25, 8.0)

    # Wire every Cubism-skinned multi-joint chain into its own damped multi-vertex pendulum!
    for idx, ch in enumerate(skin_chains, start=6):
        joints = ch["joints"]
        outs = [
            (f"{ch['prefix']}{j + 1}", j + 1, 6.0 + j * 3.0)
            for j in range(joints)
        ]
        add_group(
            f"PhysicsSetting{idx}",
            f"Skin_{ch['mesh']}",
            head_in if ch["is_head"] else body_in,
            outs,
            joints + 1,
            0.86,
            0.85,
            1.10,
            14.0,
        )

    return {
        "Version": 3,
        "Meta": {
            "PhysicsSettingCount": len(settings),
            "TotalInputCount": sum(len(s["Input"]) for s in settings),
            "TotalOutputCount": sum(len(s["Output"]) for s in settings),
            "VertexCount": sum(len(s["Vertices"]) for s in settings),
            "Fps": 60,
            "EffectiveForces": {"Gravity": {"X": 0.0, "Y": -1.0}, "Wind": {"X": 0.0, "Y": 0.0}},
            "PhysicsDictionary": dictionary,
        },
        "PhysicsSettings": settings,
    }
