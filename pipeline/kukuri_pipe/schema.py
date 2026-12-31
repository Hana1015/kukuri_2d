"""Canonical Live2D layer schema, alias mapping, anatomical z-order, and PSD I/O."""

from __future__ import annotations

import re
import struct
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image
from psd_tools import PSDImage


@dataclass(frozen=True)
class LayerSlot:
    slot: str
    category: str
    z_order: int
    patterns: tuple[str, ...]
    required: bool = False
    skin_candidate: bool = False
    rig_group: str = "body"


# Canonical bottom-to-top anatomical z-order (lower z_order draws first / behind).
# Key invariant: neck (250) MUST always render BEHIND torso/collar (280) and BEHIND face_base (400).
CANONICAL_SLOTS: tuple[LayerSlot, ...] = (
    # Back hair & back accessories
    LayerSlot("hair_back_outer", "hair_back", 40, (r"hair.*back.*outer", r"back.*hair.*outer", r"後ろ髪.*外"), rig_group="hair_back"),
    LayerSlot("hair_back_main", "hair_back", 60, (r"hair.*back", r"back.*hair", r"後ろ髪", r"twintail.*back"), rig_group="hair_back"),
    LayerSlot("hair_twintail_R", "hair_back", 75, (r"twintail.*_r(?:_|$)", r"twin.*right", r"sideup.*_r(?:_|$)", r"ツインテ.*右"), skin_candidate=True, rig_group="hair_back"),
    LayerSlot("hair_twintail_L", "hair_back", 78, (r"twintail.*_l(?:_|$)", r"twin.*left", r"sideup.*_l(?:_|$)", r"ツインテ.*左"), skin_candidate=True, rig_group="hair_back"),
    LayerSlot("hair_ribbon_back", "accessory", 90, (r"ribbon.*back", r"hair.*ribbon.*back"), rig_group="hair_back"),
    LayerSlot("wisteria_back", "accessory", 95, (r"wisteria.*back", r"flower.*back", r"藤.*後"), skin_candidate=True, rig_group="hair_back"),
    # Legs, shoes, skirts, sleeves (back)
    LayerSlot("sleeve_back_R", "clothing", 130, (r"sleeve.*back.*_r(?:_|$)", r"sleeve.*_r(?:_|$).*back"), skin_candidate=True, rig_group="body"),
    LayerSlot("sleeve_back_L", "clothing", 132, (r"sleeve.*back.*_l(?:_|$)", r"sleeve.*_l(?:_|$).*back"), skin_candidate=True, rig_group="body"),
    LayerSlot("skirt_back", "clothing", 145, (r"skirt.*back", r"スカート.*後"), rig_group="body"),
    LayerSlot("legs", "body", 160, (r"\bleg(?:s|_l|_r)?(?:_|$)", r"foot|feet|shoe|靴|脚|足"), rig_group="body"),
    LayerSlot("arm_R", "body", 180, (r"arm.*_r(?:_|$)", r"right.*arm", r"右腕"), rig_group="arm_R"),
    LayerSlot("arm_L", "body", 182, (r"arm.*_l(?:_|$)", r"left.*arm", r"左腕"), rig_group="arm_L"),
    LayerSlot("sleeve_R", "clothing", 195, (r"sleeve.*_r(?:_|$)", r"右袖"), skin_candidate=True, rig_group="arm_R"),
    LayerSlot("sleeve_L", "clothing", 198, (r"sleeve.*_l(?:_|$)", r"左袖"), skin_candidate=True, rig_group="arm_L"),
    LayerSlot("skirt_front", "clothing", 215, (r"skirt", r"スカート"), rig_group="body"),
    LayerSlot("obi_tail", "clothing", 225, (r"obi.*tail", r"sash.*tail", r"垂れ"), skin_candidate=True, rig_group="body"),
    # Neck MUST sit behind torso/collar so extended neck aprons never paint over clothing
    LayerSlot("neck", "neck", 250, (r"\bneck\b", r"首"), required=True, rig_group="neck"),
    LayerSlot("torso", "body", 280, (r"torso", r"kimono.*upper", r"body.*upper", r"chest", r"shirt", r"cardigan", r"胴|体|上半身"), required=True, rig_group="body"),
    LayerSlot("obi", "clothing", 300, (r"\bobi(?:_|$)", r"waist", r"ribbon.*chest", r"帯"), rig_group="body"),
    LayerSlot("collar", "clothing", 315, (r"collar", r"襟", r"necktie", r"bowtie"), rig_group="body"),
    # Head & ears
    LayerSlot("ear_R", "face", 360, (r"ear.*_r(?:_|$)", r"right.*ear", r"右耳"), rig_group="ear"),
    LayerSlot("ear_L", "face", 362, (r"ear.*_l(?:_|$)", r"left.*ear", r"左耳"), rig_group="ear"),
    LayerSlot("face_base", "face", 400, (r"face.*base", r"^face$", r"head.*base", r"顔.*ベース", r"^顔$"), required=True, rig_group="face_base"),
    LayerSlot("cheek_blush_R", "face", 420, (r"(cheek|blush).*_r(?:_|$)", r"頬.*右"), rig_group="face_features"),
    LayerSlot("cheek_blush_L", "face", 422, (r"(cheek|blush).*_l(?:_|$)", r"頬.*左"), rig_group="face_features"),
    LayerSlot("cheek_blush", "face", 424, (r"cheek|blush|照れ|頬",), rig_group="face_features"),
    LayerSlot("nose", "face", 435, (r"\bnose\b", r"鼻"), rig_group="face_features"),
    # Mouth (4-layer shared-curve stack)
    LayerSlot("mouth_cavity", "mouth", 450, (r"mouth.*(cavity|inside|inner)", r"口内"), rig_group="mouth"),
    LayerSlot("mouth_tongue", "mouth", 455, (r"mouth.*tongue", r"\btongue\b", r"舌"), rig_group="mouth"),
    LayerSlot("mouth_upper_lip", "mouth", 460, (r"mouth.*upper", r"upper.*lip", r"上唇"), rig_group="mouth"),
    LayerSlot("mouth_lower_lip", "mouth", 462, (r"mouth.*lower", r"lower.*lip", r"下唇"), rig_group="mouth"),
    LayerSlot("mouth_closed", "mouth", 465, (r"mouth.*closed", r"^mouth$", r"口"), rig_group="mouth"),
    # Eyes R (character right = viewer left)
    LayerSlot("eye_R_sclera", "eye_R", 500, (r"eye.*_r_.*(sclera|white)", r"eyewhite.*_r(?:_|$)", r"右.*白目"), rig_group="eye_R"),
    LayerSlot("eye_R_iris", "eye_R", 505, (r"eye.*_r_.*(iris|pupil)", r"iris.*_r(?:_|$)", r"右.*虹彩|右.*瞳"), rig_group="eye_R"),
    LayerSlot("eye_R_highlight", "eye_R", 510, (r"eye.*_r_.*highlight", r"highlight.*_r(?:_|$)", r"右.*ハイライト"), rig_group="eye_R"),
    LayerSlot("eye_R_eyelid_skin", "eye_R", 515, (r"eye.*_r_.*eyelid.*skin", r"eyelid.*skin.*_r(?:_|$)"), rig_group="eye_R"),
    LayerSlot("eye_R_eyelash_lower", "eye_R", 520, (r"eye.*_r_.*(lash.*lower|lower.*lash)", r"lower.*lash.*_r(?:_|$)", r"右.*下まつ"), rig_group="eye_R"),
    LayerSlot("eye_R_eyelash_upper", "eye_R", 525, (r"eye.*_r_.*(lash.*upper|upper.*lash)", r"upper.*lash.*_r(?:_|$)", r"右.*上まつ"), rig_group="eye_R"),
    LayerSlot("eye_R_eyelid_crease", "eye_R", 530, (r"eye.*_r_.*(crease|double)", r"crease.*_r(?:_|$)", r"右.*二重"), rig_group="eye_R"),
    # Eyes L (character left = viewer right)
    LayerSlot("eye_L_sclera", "eye_L", 540, (r"eye.*_l_.*(sclera|white)", r"eyewhite.*_l(?:_|$)", r"左.*白目"), rig_group="eye_L"),
    LayerSlot("eye_L_iris", "eye_L", 545, (r"eye.*_l_.*(iris|pupil)", r"iris.*_l(?:_|$)", r"左.*虹彩|左.*瞳"), rig_group="eye_L"),
    LayerSlot("eye_L_highlight", "eye_L", 550, (r"eye.*_l_.*highlight", r"highlight.*_l(?:_|$)", r"左.*ハイライト"), rig_group="eye_L"),
    LayerSlot("eye_L_eyelid_skin", "eye_L", 555, (r"eye.*_l_.*eyelid.*skin", r"eyelid.*skin.*_l(?:_|$)"), rig_group="eye_L"),
    LayerSlot("eye_L_eyelash_lower", "eye_L", 560, (r"eye.*_l_.*(lash.*lower|lower.*lash)", r"lower.*lash.*_l(?:_|$)", r"左.*下まつ"), rig_group="eye_L"),
    LayerSlot("eye_L_eyelash_upper", "eye_L", 565, (r"eye.*_l_.*(lash.*upper|upper.*lash)", r"upper.*lash.*_l(?:_|$)", r"左.*上まつ"), rig_group="eye_L"),
    LayerSlot("eye_L_eyelid_crease", "eye_L", 570, (r"eye.*_l_.*(crease|double)", r"crease.*_l(?:_|$)", r"左.*二重"), rig_group="eye_L"),
    # Eyebrows
    LayerSlot("brow_R", "brow", 600, (r"(eyebrow|brow).*_r(?:_|$)", r"右.*眉"), rig_group="brow_R"),
    LayerSlot("brow_L", "brow", 602, (r"(eyebrow|brow).*_l(?:_|$)", r"左.*眉"), rig_group="brow_L"),
    # Side hair & front hair (long strands are skinning candidates)
    LayerSlot("hair_side_R_inner", "hair_side", 650, (r"hair.*side.*inner.*_r(?:_|$)", r"hair.*side.*_r_.*inner", r"side.*inner.*_r(?:_|$)"), skin_candidate=True, rig_group="hair_side_R"),
    LayerSlot("hair_side_L_inner", "hair_side", 652, (r"hair.*side.*inner.*_l(?:_|$)", r"hair.*side.*_l_.*inner", r"side.*inner.*_l(?:_|$)"), skin_candidate=True, rig_group="hair_side_L"),
    LayerSlot("hair_side_R_long", "hair_side", 660, (r"hair.*side.*_r(?:_|$)", r"side.*hair.*_r(?:_|$)", r"横髪.*右"), skin_candidate=True, rig_group="hair_side_R"),
    LayerSlot("hair_side_L_long", "hair_side", 662, (r"hair.*side.*_l(?:_|$)", r"side.*hair.*_l(?:_|$)", r"横髪.*左"), skin_candidate=True, rig_group="hair_side_L"),
    LayerSlot("hair_front_R", "hair_front", 700, (r"(hair.*front|bangs).*_r(?:_|$)", r"前髪.*右"), rig_group="hair_front"),
    LayerSlot("hair_front_L", "hair_front", 702, (r"(hair.*front|bangs).*_l(?:_|$)", r"前髪.*左"), rig_group="hair_front"),
    LayerSlot("hair_front_center", "hair_front", 708, (r"(hair.*front|bangs).*(center|mid|main)", r"hair.*top", r"hair.*crown", r"hair.*front", r"bangs", r"前髪"), rig_group="hair_front"),
    LayerSlot("hair_ahoge", "hair_front", 720, (r"ahoge", r"アホ毛"), rig_group="hair_front"),
    # Front hair ornaments & tassels
    LayerSlot("hair_tassel_R", "accessory", 755, (r"(tassel|房).*_r(?:_|$)",), skin_candidate=True, rig_group="hair_front"),
    LayerSlot("hair_tassel_L", "accessory", 757, (r"(tassel|房).*_l(?:_|$)",), skin_candidate=True, rig_group="hair_front"),
    LayerSlot("hair_ornament_R", "accessory", 760, (r"(ornament|clip|pin|ribbon|flower|kanzashi|wisteria).*_r(?:_|$)",), rig_group="hair_front"),
    LayerSlot("hair_ornament_L", "accessory", 762, (r"(ornament|clip|pin|ribbon|flower|kanzashi|wisteria).*_l(?:_|$)",), rig_group="hair_front"),
    LayerSlot("hair_tassel", "accessory", 780, (r"tassel", r"タッセル", r"房"), skin_candidate=True, rig_group="hair_front"),
)

SLOT_BY_NAME: dict[str, LayerSlot] = {s.slot.lower(): s for s in CANONICAL_SLOTS}


def clean_raw_name(name: str) -> str:
    """Strip leading numeric prefixes like '01_' or folder paths and normalize."""
    stem = Path(name).stem
    stem = re.sub(r"^\d+[_-]+", "", stem)
    return stem.strip()


def classify_layer(raw_name: str) -> LayerSlot | None:
    """Match a layer name to a canonical Live2D slot, or None if custom/unknown."""
    low = clean_raw_name(raw_name).lower()
    if low in SLOT_BY_NAME:
        return SLOT_BY_NAME[low]
    for slot in CANONICAL_SLOTS:
        for pat in slot.patterns:
            if re.search(pat, low, re.IGNORECASE):
                return slot
    return None


@dataclass
class LayerImage:
    name: str
    slot: str | None
    category: str
    z_order: int
    rgba: np.ndarray
    skin_candidate: bool = False
    rig_group: str = "body"


def load_layers_from_source(source: Path) -> tuple[int, int, list[LayerImage]]:
    """Load RGBA layers in bottom-to-top order from either a `.psd` file or a directory of PNGs."""
    source = Path(source)
    if source.is_file() and source.suffix.lower() == ".psd":
        return _load_psd(source)
    if source.is_dir():
        return _load_png_dir(source)
    raise ValueError(f"Unsupported layer source (expected .psd or directory): {source}")


def _load_psd(psd_path: Path) -> tuple[int, int, list[LayerImage]]:
    psd = PSDImage.open(psd_path)
    w, h = psd.width, psd.height
    raw_layers: list[tuple[str, np.ndarray]] = []

    def walk(group) -> None:
        for layer in group:
            if not layer.visible:
                continue
            if layer.is_group():
                walk(layer)
                continue
            img = layer.topil()
            if img is None:
                continue
            canvas = Image.new("RGBA", (w, h), (0, 0, 0, 0))
            canvas.paste(img.convert("RGBA"), (layer.left, layer.top))
            arr = np.array(canvas, dtype=np.uint8)
            if arr[:, :, 3].max() == 0:
                continue
            raw_layers.append((layer.name, arr))

    walk(psd)
    return w, h, _wrap_layers(raw_layers, preserve_order=True)


def _load_png_dir(dir_path: Path) -> tuple[int, int, list[LayerImage]]:
    pngs = sorted(
        p for p in dir_path.rglob("*.png")
        if not p.name.startswith(("preview_", "debug_", "face_verify", "poses_verify", "compare_"))
        and "reference" not in p.name.lower()
        and "ref_" not in p.name.lower()
        and "bg" != p.stem.lower()
    )
    if not pngs:
        raise ValueError(f"No layer PNGs found in {dir_path}")
    first = Image.open(pngs[0]).convert("RGBA")
    w, h = first.size
    raw_layers: list[tuple[str, np.ndarray]] = []
    for p in pngs:
        im = Image.open(p).convert("RGBA")
        if im.size != (w, h):
            im = im.resize((w, h), Image.Resampling.LANCZOS)
        arr = np.array(im, dtype=np.uint8)
        if arr[:, :, 3].max() == 0:
            continue
        raw_layers.append((p.stem, arr))
    return w, h, _wrap_layers(raw_layers, preserve_order=False)


def _wrap_layers(raw_layers: list[tuple[str, np.ndarray]], preserve_order: bool) -> list[LayerImage]:
    out: list[LayerImage] = []
    used_names: dict[str, int] = {}
    for idx, (raw_name, arr) in enumerate(raw_layers):
        spec = classify_layer(raw_name)
        base_name = clean_raw_name(raw_name)
        if not base_name:
            base_name = f"layer_{idx:02d}"
        # Keep unique ASCII-safe layer IDs
        safe = re.sub(r"[^A-Za-z0-9_]", "_", base_name)
        cnt = used_names.get(safe, 0)
        used_names[safe] = cnt + 1
        final_name = safe if cnt == 0 else f"{safe}_{cnt}"

        if spec is not None:
            z = spec.z_order
            # When coming from an authored PSD, trust its relative order EXCEPT critical anatomical invariants
            if preserve_order:
                z = idx * 10
            out.append(
                LayerImage(
                    name=final_name,
                    slot=spec.slot,
                    category=spec.category,
                    z_order=z,
                    rgba=arr,
                    skin_candidate=spec.skin_candidate,
                    rig_group=spec.rig_group,
                )
            )
        else:
            out.append(
                LayerImage(
                    name=final_name,
                    slot=None,
                    category="custom",
                    z_order=(idx * 10) if preserve_order else (320 + idx),
                    rgba=arr,
                    skin_candidate=False,
                    rig_group="body",
                )
            )
    return out


def enforce_anatomical_z_order(layers: list[LayerImage], sort_by_canonical: bool = True) -> list[LayerImage]:
    """Ensure anatomical z-order invariants hold (e.g. neck < torso < face_base < sclera < lash)."""
    if sort_by_canonical:
        layers = sorted(layers, key=lambda l: (l.z_order, l.name))

    def move_before(src_pred, dst_pred) -> None:
        nonlocal layers
        src_idxs = [i for i, l in enumerate(layers) if src_pred(l)]
        dst_idxs = [i for i, l in enumerate(layers) if dst_pred(l)]
        if not src_idxs or not dst_idxs:
            return
        min_dst = min(dst_idxs)
        to_move = [layers[i] for i in src_idxs if i > min_dst]
        if not to_move:
            return
        move_ids = {id(x) for x in to_move}
        remaining = [l for l in layers if id(l) not in move_ids]
        insert_at = min(i for i, l in enumerate(remaining) if dst_pred(l))
        layers = remaining[:insert_at] + to_move + remaining[insert_at:]

    # Invariant 1: neck behind torso/kimono/collar
    move_before(lambda l: l.slot == "neck" or l.category == "neck", lambda l: l.slot in ("torso", "collar"))
    # Invariant 2: neck & ears & back hair behind face_base
    move_before(lambda l: l.category in ("neck", "hair_back") or l.slot in ("ear_R", "ear_L"), lambda l: l.slot == "face_base")
    # Invariant 3: sclera behind iris, highlight, and upper/lower lashes
    for side in ("R", "L"):
        move_before(
            lambda l, s=side: l.slot == f"eye_{s}_sclera",
            lambda l, s=side: l.slot in (f"eye_{s}_iris", f"eye_{s}_highlight", f"eye_{s}_eyelash_upper", f"eye_{s}_eyelash_lower"),
        )
        move_before(
            lambda l, s=side: l.slot == f"eye_{s}_iris",
            lambda l, s=side: l.slot in (f"eye_{s}_highlight", f"eye_{s}_eyelash_upper", f"eye_{s}_eyelash_lower"),
        )
    # Invariant 4: mouth cavity behind tongue and lips
    move_before(
        lambda l: l.slot == "mouth_cavity",
        lambda l: l.slot in ("mouth_tongue", "mouth_upper_lip", "mouth_lower_lip"),
    )

    for idx, l in enumerate(layers):
        l.z_order = (idx + 1) * 10
    return layers


def composite_layers(width: int, height: int, layers: list[tuple[str, np.ndarray]]) -> np.ndarray:
    """Premultiplied-safe Porter-Duff over composite of bottom-to-top RGBA layers."""
    comp = np.zeros((height, width, 4), dtype=np.float32)
    for _, arr in layers:
        sa = arr[:, :, 3:4].astype(np.float32) / 255.0
        sc = arr[:, :, :3].astype(np.float32)
        da = comp[:, :, 3:4]
        out_a = sa + da * (1.0 - sa)
        safe = np.where(out_a > 1e-6, out_a, 1.0)
        comp[:, :, :3] = (sc * sa + comp[:, :, :3] * da * (1.0 - sa)) / safe
        comp[:, :, 3:4] = out_a
    out = np.clip(np.round(comp), 0, 255).astype(np.uint8)
    out[:, :, 3] = np.clip(np.round(comp[:, :, 3] * 255.0), 0, 255).astype(np.uint8)
    return out


def write_psd(out_path: Path | str, width: int, height: int, layers: list[tuple[str, np.ndarray]]) -> None:
    """Write a valid 8-bit uncompressed RGBA PSD (bottom-to-top layer order)."""
    comp_u8 = composite_layers(width, height, layers)
    records = bytearray()
    channel_data = bytearray()

    for name, arr in layers:
        alpha = arr[:, :, 3]
        ys, xs = np.where(alpha > 0)
        if len(xs) == 0:
            top = left = bottom = right = 0
            crop = np.zeros((0, 0, 4), dtype=np.uint8)
        else:
            top, bottom = int(ys.min()), int(ys.max()) + 1
            left, right = int(xs.min()), int(xs.max()) + 1
            crop = arr[top:bottom, left:right]

        lh, lw = bottom - top, right - left
        ch_order = [(-1, 3), (0, 0), (1, 1), (2, 2)]
        ch_blobs = []
        for cid, ci in ch_order:
            raw = crop[:, :, ci].tobytes() if (lw > 0 and lh > 0) else b""
            blob = struct.pack(">H", 0) + raw
            ch_blobs.append((cid, blob))

        records += struct.pack(">iiii", top, left, bottom, right)
        records += struct.pack(">H", len(ch_blobs))
        for cid, blob in ch_blobs:
            records += struct.pack(">hI", cid, len(blob))
        records += b"8BIMnorm"
        records += struct.pack(">BBBB", 255, 0, 0, 0)

        name_bytes = name.encode("ascii", errors="replace")[:255]
        pascal = struct.pack(">B", len(name_bytes)) + name_bytes
        while len(pascal) % 4 != 0:
            pascal += b"\x00"
        extra = struct.pack(">II", 0, 0) + pascal
        records += struct.pack(">I", len(extra)) + extra

        for _, blob in ch_blobs:
            channel_data += blob

    layer_info = struct.pack(">h", len(layers)) + bytes(records) + bytes(channel_data)
    if len(layer_info) % 2 != 0:
        layer_info += b"\x00"
    layer_and_mask = struct.pack(">I", len(layer_info)) + layer_info + struct.pack(">I", 0)

    merged = (
        struct.pack(">H", 0)
        + comp_u8[:, :, 0].tobytes()
        + comp_u8[:, :, 1].tobytes()
        + comp_u8[:, :, 2].tobytes()
        + comp_u8[:, :, 3].tobytes()
    )

    header = struct.pack(">4sH6sHIIHH", b"8BPS", 1, b"\x00" * 6, 4, height, width, 8, 3)
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "wb") as f:
        f.write(header)
        f.write(struct.pack(">I", 0))
        f.write(struct.pack(">I", 0))
        f.write(struct.pack(">I", len(layer_and_mask)))
        f.write(layer_and_mask)
        f.write(merged)
