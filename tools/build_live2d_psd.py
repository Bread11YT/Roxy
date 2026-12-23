"""Build a Live2D Cubism-ready multi-layer PSD and VTube Studio starter kit for Roxy."""

from __future__ import annotations

import json
import struct
import sys
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools.build_assets import (  # noqa: E402
    RAW_BASE,
    RAW_EXPR,
    align_expression_panels,
    alpha_over,
    color_match_patch,
    extract_studio_rgba,
    poly_mask,
)

LIVE2D_DIR = ROOT / "assets" / "live2d"
LIVE2D_LAYERS_DIR = LIVE2D_DIR / "layers"
PSD_PATH = LIVE2D_DIR / "Roxy_Live2D.psd"
VTS_TEMPLATE_PATH = LIVE2D_DIR / "roxy.vtube.json"
GUIDE_PATH = LIVE2D_DIR / "README_LIVE2D.md"
VERIFY_DIR = ROOT / "_verify"


@dataclass
class PsdLayer:
    """Represents a single layer or folder marker in a PSD document."""

    name: str
    rgba: np.ndarray | None = None  # Full-canvas or cropped RGBA image; None for folders
    rect: tuple[int, int, int, int] = (0, 0, 0, 0)  # (top, left, bottom, right)
    visible: bool = True
    opacity: int = 255
    section_type: int = 0  # 0=normal layer, 1=open folder, 2=closed folder, 3=end divider


def _packbits_row(row: bytes) -> bytes:
    """Compress a single scanline using Apple/Adobe PackBits RLE."""
    n = len(row)
    if n == 0:
        return b""
    out = bytearray()
    i = 0
    while i < n:
        # Check for run of identical bytes (min 3 to be worthwhile, or 2 at end)
        run_len = 1
        while i + run_len < n and row[i + run_len] == row[i] and run_len < 128:
            run_len += 1
        if run_len >= 3:
            out.append((257 - run_len) & 0xFF)
            out.append(row[i])
            i += run_len
            continue

        # Literal run
        lit_start = i
        lit_len = 0
        while i < n and lit_len < 128:
            r = 1
            while i + r < n and row[i + r] == row[i] and r < 3:
                r += 1
            if r >= 3 and lit_len > 0:
                break
            i += 1
            lit_len += 1
        out.append(lit_len - 1)
        out.extend(row[lit_start : lit_start + lit_len])
    return bytes(out)


def _encode_channel_packbits(plane: np.ndarray) -> bytes:
    """Encode a 2D uint8 channel plane with PSD PackBits (compression=1)."""
    h, w = plane.shape
    if h == 0 or w == 0:
        return struct.pack(">H", 0)
    rows = [_packbits_row(plane[y].tobytes()) for y in range(h)]
    counts = b"".join(struct.pack(">H", len(r)) for r in rows)
    return struct.pack(">H", 1) + counts + b"".join(rows)


def _pad4(data: bytes) -> bytes:
    rem = len(data) % 4
    return data if rem == 0 else data + b"\x00" * (4 - rem)


def _pad2(data: bytes) -> bytes:
    return data if len(data) % 2 == 0 else data + b"\x00"


def _build_luni_block(name: str) -> bytes:
    """Build Adobe 'luni' Unicode layer name additional info block."""
    utf16 = name.encode("utf-16-be")
    payload = struct.pack(">I", len(name)) + utf16
    if len(payload) % 4 != 0:
        payload += b"\x00" * (4 - (len(payload) % 4))
    return b"8BIMluni" + struct.pack(">I", len(payload)) + payload


def _build_lsct_block(section_type: int) -> bytes:
    """Build Adobe 'lsct' section divider block for layer groups."""
    payload = struct.pack(">I", section_type) + b"8BIMnorm"
    return b"8BIMlsct" + struct.pack(">I", len(payload)) + payload


def write_psd(
    path: Path,
    width: int,
    height: int,
    layers_top_to_bottom: list[PsdLayer],
    merged_rgba: np.ndarray,
) -> None:
    """Write an 8-bit RGBA PSD file with PackBits compression and folder hierarchy."""
    # PSD stores Layer Records in bottom-to-top order
    layers_bottom_to_top = list(reversed(layers_top_to_bottom))

    layer_records = bytearray()
    channel_image_data = bytearray()

    for layer in layers_bottom_to_top:
        if layer.section_type != 0 or layer.rgba is None:
            top, left, bottom, right = 0, 0, 0, 0
            planes = {cid: np.empty((0, 0), dtype=np.uint8) for cid in (-1, 0, 1, 2)}
        else:
            top, left, bottom, right = layer.rect
            img = layer.rgba
            planes = {
                -1: img[:, :, 3],
                0: img[:, :, 0],
                1: img[:, :, 1],
                2: img[:, :, 2],
            }

        encoded_channels: list[tuple[int, bytes]] = []
        # Store in R, G, B, A order and pad each channel to even byte length for full Photoshop/Pillow compatibility
        for cid in (0, 1, 2, -1):
            enc = _pad2(_encode_channel_packbits(planes[cid]))
            encoded_channels.append((cid, enc))
            channel_image_data.extend(enc)

        # Flags: bit 1 (0x02) = hidden when set; bit 3 (0x08) = 1; bit 4 (0x10) = irrelevant pixel data for folders
        flags = 0x08
        if not layer.visible:
            flags |= 0x02
        if layer.section_type != 0:
            flags |= 0x10

        ascii_name = layer.name.encode("ascii", "replace")[:255]
        pascal_name = _pad4(bytes([len(ascii_name)]) + ascii_name)

        extra = bytearray()
        extra.extend(struct.pack(">I", 0))  # Layer mask data length
        extra.extend(struct.pack(">I", 0))  # Layer blending ranges length
        extra.extend(pascal_name)
        extra.extend(_build_luni_block(layer.name))
        if layer.section_type != 0:
            extra.extend(_build_lsct_block(layer.section_type))

        layer_records.extend(struct.pack(">iiii", top, left, bottom, right))
        layer_records.extend(struct.pack(">H", 4))
        for cid, enc in encoded_channels:
            layer_records.extend(struct.pack(">hI", cid, len(enc)))
        layer_records.extend(b"8BIMnorm")
        layer_records.extend(struct.pack(">BBBB", layer.opacity, 0, flags, 0))
        layer_records.extend(struct.pack(">I", len(extra)))
        layer_records.extend(extra)

    layer_info = _pad2(
        struct.pack(">h", -len(layers_bottom_to_top)) + bytes(layer_records) + bytes(channel_image_data)
    )
    layer_and_mask = (
        struct.pack(">I", len(layer_info))
        + layer_info
        + struct.pack(">I", 0)  # Global layer mask info
    )

    # Merged composite Image Data (channels R, G, B, A, compression=1 PackBits)
    merged_rows_counts = bytearray()
    merged_rows_data = bytearray()
    for c in (0, 1, 2, 3):
        plane = merged_rgba[:, :, c]
        for y in range(height):
            r = _packbits_row(plane[y].tobytes())
            merged_rows_counts.extend(struct.pack(">H", len(r)))
            merged_rows_data.extend(r)
    image_data = struct.pack(">H", 1) + bytes(merged_rows_counts) + bytes(merged_rows_data)

    header = (
        b"8BPS"
        + struct.pack(">H", 1)
        + b"\x00" * 6
        + struct.pack(">HIIHH", 4, height, width, 8, 3)
    )
    color_mode_data = struct.pack(">I", 0)
    image_resources = struct.pack(">I", 0)

    blob = (
        header
        + color_mode_data
        + image_resources
        + struct.pack(">I", len(layer_and_mask))
        + layer_and_mask
        + image_data
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(blob)


def crop_layer(name: str, canvas_rgba: np.ndarray, bbox_xyxy: tuple[int, int, int, int] | None = None, visible: bool = True) -> PsdLayer:
    """Create a tightly cropped PsdLayer from a full-canvas RGBA image."""
    h, w = canvas_rgba.shape[:2]
    if bbox_xyxy is None:
        ys, xs = np.where(canvas_rgba[:, :, 3] > 0)
        if len(xs) == 0:
            return PsdLayer(name=name, rgba=np.zeros((1, 1, 4), dtype=np.uint8), rect=(0, 0, 1, 1), visible=visible)
        x0, y0, x1, y1 = int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1
    else:
        x0, y0, x1, y1 = bbox_xyxy
        x0, y0 = max(0, x0), max(0, y0)
        x1, y1 = min(w, x1), min(h, y1)
    crop = canvas_rgba[y0:y1, x0:x1].copy()
    return PsdLayer(name=name, rgba=crop, rect=(y0, x0, y1, x1), visible=visible)


def build_folder(name: str, children: list[PsdLayer], open_folder: bool = True, visible: bool = True) -> list[PsdLayer]:
    """Wrap child layers in a PSD open/closed folder group (top-to-bottom order)."""
    header = PsdLayer(name=name, section_type=(1 if open_folder else 2), visible=visible)
    footer = PsdLayer(name="</Layer group>", section_type=3, visible=True)
    return [header, *children, footer]


def sample_local_skin(rgb_img: np.ndarray, ring_boxes: list[tuple[int, int, int, int]]) -> np.ndarray:
    """Sample median skin RGB from clean skin patches."""
    samples = []
    for x0, y0, x1, y1 in ring_boxes:
        patch = rgb_img[y0:y1, x0:x1].reshape(-1, 3)
        samples.append(patch)
    return np.median(np.vstack(samples), axis=0).astype(np.uint8)


def unmat_dark_feature(
    src_rgb: np.ndarray,
    region_mask: np.ndarray,
    skin_rgb: np.ndarray,
    threshold_dist: float = 24.0,
    scale_dist: float = 68.0,
    min_lum_drop: float = 16.0,
) -> np.ndarray:
    """Extract dark/colored line features (brows, lashes, mouth) cleanly over local skin tone."""
    src_f = src_rgb.astype(np.float32)
    skin_f = skin_rgb.astype(np.float32)
    dist = np.linalg.norm(src_f - skin_f, axis=2)

    skin_lum = float(0.299 * skin_f[0] + 0.587 * skin_f[1] + 0.114 * skin_f[2])
    lum = 0.299 * src_f[:, :, 0] + 0.587 * src_f[:, :, 1] + 0.114 * src_f[:, :, 2]

    alpha = np.clip((dist - threshold_dist) / scale_dist, 0.0, 1.0) * region_mask
    # Suppress slight skin-tone variations so background stays 100% transparent
    is_darker = np.clip((skin_lum - lum - min_lum_drop + 10.0) / 20.0, 0.0, 1.0)
    alpha = alpha * is_darker

    dark_core = np.clip((skin_lum - 42.0 - lum) / 45.0, 0.0, 1.0) * region_mask
    alpha = np.maximum(alpha, dark_core)
    alpha = np.where(alpha < 0.06, 0.0, alpha)

    out_rgb = src_f.copy()
    semi = (alpha > 0.04) & (alpha < 0.98)
    for c in range(3):
        unmatted = (src_f[:, :, c] - skin_f[c] * (1.0 - alpha)) / np.maximum(alpha, 0.12)
        out_rgb[:, :, c][semi] = np.clip(unmatted[semi], 0.0, 255.0)

    return np.dstack([
        np.clip(out_rgb, 0, 255).astype(np.uint8),
        np.clip(alpha * 255.0, 0, 255).astype(np.uint8),
    ])


def extract_open_mouth(src_rgb: np.ndarray, region_mask: np.ndarray, skin_rgb: np.ndarray) -> np.ndarray:
    """Extract an open mouth (outline + interior + tongue/teeth) cleanly without skin fringe."""
    src_f = src_rgb.astype(np.float32)
    skin_f = skin_rgb.astype(np.float32)
    dist = np.linalg.norm(src_f - skin_f, axis=2)

    alpha = np.clip((dist - 24.0) / 38.0, 0.0, 1.0) * region_mask
    core = ((dist > 28.0) & (region_mask > 0.5)).astype(np.uint8) * 255
    contours, _ = cv2.findContours(core, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    filled = np.zeros_like(core)
    if contours:
        largest = max(contours, key=cv2.contourArea)
        cv2.drawContours(filled, [largest], -1, 255, thickness=-1)
    alpha = np.maximum(alpha, (filled > 0).astype(np.float32) * region_mask)
    alpha = np.where((filled == 0) & (alpha < 0.18), 0.0, alpha)

    out_rgb = src_f.copy()
    semi = (alpha > 0.04) & (alpha < 0.96)
    for c in range(3):
        unmatted = (src_f[:, :, c] - skin_f[c] * (1.0 - alpha)) / np.maximum(alpha, 0.15)
        out_rgb[:, :, c][semi] = np.clip(unmatted[semi], 0.0, 255.0)

    return np.dstack([
        np.clip(out_rgb, 0, 255).astype(np.uint8),
        np.clip(alpha * 255.0, 0, 255).astype(np.uint8),
    ])


def fill_skin_smooth(rgba: np.ndarray, mask_u8: np.ndarray) -> np.ndarray:
    """Fill masked facial zones (eyes/brows/mouth/bangs) by interpolating ONLY surrounding clean skin pixels."""
    out = rgba.copy()
    rgb = out[:, :, :3].astype(np.float32)
    valid = (mask_u8 == 0) & (out[:, :, 3] > 200)
    # Exclude dark hair/lineart from sampling so forehead/eye-socket never pulls dark brown streaks
    is_skin_tone = (rgb[:, :, 0] > 215) & (rgb[:, :, 1] > 168) & (rgb[:, :, 2] > 135)
    sample_valid = valid & is_skin_tone

    filled = rgb.copy()
    cur_valid = sample_valid.copy()
    need = mask_u8 > 0
    kernel = np.ones((5, 5), dtype=np.uint8)
    for _ in range(35):
        if not np.any(need & (~cur_valid)):
            break
        dil = cv2.dilate(cur_valid.astype(np.uint8), kernel, iterations=1) > 0
        frontier = dil & (~cur_valid) & need
        if not np.any(frontier):
            break
        for c in range(3):
            chan = np.where(cur_valid, filled[:, :, c], 0.0)
            s = cv2.boxFilter(chan, -1, (7, 7), normalize=False)
            n = cv2.boxFilter(cur_valid.astype(np.float32), -1, (7, 7), normalize=False)
            filled[:, :, c][frontier] = s[frontier] / np.maximum(n[frontier], 1.0)
        cur_valid = cur_valid | frontier

    # Smooth transition across masked interior
    blurred = cv2.GaussianBlur(filled, (7, 7), 1.8)
    m_f = cv2.GaussianBlur((mask_u8 > 0).astype(np.float32), (5, 5), 1.0)[:, :, None]
    out[:, :, :3] = np.clip(rgb * (1.0 - m_f) + blurred * m_f, 0, 255).astype(np.uint8)
    return out


def reconstruct_headband(head_rgba: np.ndarray, full_rgba: np.ndarray, y_hb: np.ndarray) -> np.ndarray:
    """Smoothly reconstruct the headband behind wheat stems without vertical stripe artifacts."""
    out = head_rgba.copy()
    h, w = out.shape[:2]

    # Sample clean center headband vertical profile along curve offset dy from y_hb(x)
    profile_len = 24
    ref_xs = list(range(408, 424)) + list(range(440, 456))
    profile_rgba = np.zeros((profile_len, 4), dtype=np.float32)
    for rx in ref_xs:
        base_y = int(round(y_hb[rx]))
        for dy in range(profile_len):
            sy = np.clip(base_y + dy, 0, h - 1)
            profile_rgba[dy] += full_rgba[sy, rx].astype(np.float32)
    profile_rgba /= len(ref_xs)

    # Blend smoothly into the two wheat-stem overlap regions along y_hb(x)
    for sx_start, sx_end in [(368, 402), (462, 496)]:
        for x in range(sx_start, sx_end):
            # Smooth feather weight at edges of each stem region
            wx = min((x - sx_start) / 6.0, (sx_end - 1 - x) / 6.0, 1.0)
            y0 = int(round(y_hb[x]))
            for dy in range(profile_len):
                y = y0 + dy
                if 0 <= y < h:
                    # Only replace bright yellow/white wheat pixels or top edge gaps
                    px = out[y, x].astype(np.float32)
                    is_wheat_or_empty = (px[3] < 200) or (px[0] > 180 and px[1] > 155)
                    if is_wheat_or_empty or dy < 16:
                        blend = wx * (1.0 if dy < 14 else max(0.0, (20 - dy) / 6.0))
                        out[y, x, :3] = np.clip(px[:3] * (1.0 - blend) + profile_rgba[dy, :3] * blend, 0, 255).astype(np.uint8)
                        out[y, x, 3] = max(int(out[y, x, 3]), int(round(profile_rgba[dy, 3] * blend)))
    return out


def inpaint_rgba_rgb(rgba: np.ndarray, mask_u8: np.ndarray, radius: int = 5) -> np.ndarray:
    """Inpaint RGB channels of an RGBA image using OpenCV TELEA."""
    out = rgba.copy()
    bgr = cv2.cvtColor(out[:, :, :3], cv2.COLOR_RGB2BGR)
    bgr = cv2.inpaint(bgr, mask_u8, radius, cv2.INPAINT_TELEA)
    out[:, :, :3] = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    return out


def build_live2d_assets() -> dict[str, object]:
    """Generate separated Live2D layers, assemble PSD, and write VTS starter kit."""
    LIVE2D_DIR.mkdir(parents=True, exist_ok=True)
    LIVE2D_LAYERS_DIR.mkdir(parents=True, exist_ok=True)
    VERIFY_DIR.mkdir(parents=True, exist_ok=True)

    base_bgr = cv2.imread(str(RAW_BASE))
    expr_bgr = cv2.imread(str(RAW_EXPR))
    h, w = base_bgr.shape[:2]

    full_rgba = extract_studio_rgba(base_bgr)
    xs = np.arange(w, dtype=np.float32)
    y_hb = 104.0 + 0.0061 * (xs - 432.0) ** 2

    # --- 1. HALO ---
    halo_mask = np.zeros((h, w), dtype=np.float32)
    for x in range(365, 500):
        limit_y = y_hb[x] + (2.5 if (365 <= x <= 396 or 468 <= x <= 499) else -1.5)
        for y in range(42, int(limit_y) + 3):
            halo_mask[y, x] = 1.0 if y < limit_y - 3 else np.clip((limit_y - y) / 4.0, 0.0, 1.0)
    halo_mask[:, 365:370] *= np.linspace(0.0, 1.0, 5)[None, :]
    halo_mask[:, 495:500] *= np.linspace(1.0, 0.0, 5)[None, :]
    halo_canvas = full_rgba.copy()
    halo_canvas[:, :, 3] = np.clip(full_rgba[:, :, 3].astype(np.float32) * halo_mask, 0, 255).astype(np.uint8)

    # --- 2. PIGTAILS (Back Hair) ---
    left_pt_poly = [
        (235, 108), (355, 108), (354, 128), (350, 146), (348, 172),
        (347, 190), (345, 206), (346, 222), (351, 238), (357, 250),
        (357, 263), (344, 274), (338, 285), (332, 298), (327, 312),
        (322, 330), (313, 350), (304, 366), (235, 366),
    ]
    right_pt_poly = [
        (629, 108), (509, 108), (510, 128), (514, 146), (516, 172),
        (517, 190), (519, 206), (518, 222), (513, 238), (507, 250),
        (507, 263), (520, 274), (526, 285), (532, 298), (537, 312),
        (542, 330), (551, 350), (560, 366), (629, 366),
    ]
    m_pt_l = poly_mask(h, w, left_pt_poly, feather=0.9)
    m_pt_r = poly_mask(h, w, right_pt_poly, feather=0.9)

    pigtail_l_canvas = full_rgba.copy()
    pigtail_l_canvas[:, :, 3] = np.clip(full_rgba[:, :, 3].astype(np.float32) * m_pt_l, 0, 255).astype(np.uint8)
    pigtail_r_canvas = full_rgba.copy()
    pigtail_r_canvas[:, :, 3] = np.clip(full_rgba[:, :, 3].astype(np.float32) * m_pt_r, 0, 255).astype(np.uint8)

    # --- 3. HEAD BASE & SIDE LOCKS & BANGS ---
    head_poly = [
        (338, 104), (526, 104), (526, 172), (517, 190), (519, 206), (518, 222),
        (513, 238), (506, 245),
        (497, 246), (496, 270), (491, 284), (482, 284), (478, 270), (476, 244),
        (469, 255), (459, 264), (449, 270), (439, 275), (432, 277), (425, 275),
        (415, 270), (405, 264), (395, 255), (388, 244),
        (386, 270), (382, 284), (373, 284), (368, 270), (367, 246),
        (358, 245), (351, 238), (346, 222), (345, 206), (347, 190), (338, 172),
    ]
    m_head = poly_mask(h, w, head_poly, feather=0.7)
    m_head = m_head * (1.0 - np.clip(halo_mask * 1.15, 0.0, 1.0))
    pt_cut_l = poly_mask(
        h, w,
        [(235, 104), (344, 104), (340, 130), (338, 152), (347, 174), (346, 192), (344, 208), (345, 224), (350, 240), (357, 255), (357, 290), (235, 290)],
        feather=0.8,
    )
    pt_cut_r = poly_mask(
        h, w,
        [(629, 104), (520, 104), (524, 130), (526, 152), (517, 174), (518, 192), (520, 208), (519, 224), (514, 240), (507, 255), (507, 290), (629, 290)],
        feather=0.8,
    )
    m_head = m_head * (1.0 - pt_cut_l) * (1.0 - pt_cut_r)

    head_canvas = full_rgba.copy()
    head_canvas[:, :, 3] = np.clip(full_rgba[:, :, 3].astype(np.float32) * m_head, 0, 255).astype(np.uint8)
    head_canvas = reconstruct_headband(head_canvas, full_rgba, y_hb)

    # Separate dangling Side Locks (beside jawline, y=240..286) so they sway with Live2D hair physics
    side_lock_l_poly = [(365, 242), (387, 242), (389, 286), (367, 286)]
    side_lock_r_poly = [(477, 242), (499, 242), (497, 286), (475, 286)]
    m_sl_l = poly_mask(h, w, side_lock_l_poly, feather=0.6)
    m_sl_r = poly_mask(h, w, side_lock_r_poly, feather=0.6)

    side_lock_l_canvas = head_canvas.copy()
    side_lock_l_canvas[:, :, 3] = np.clip(head_canvas[:, :, 3].astype(np.float32) * m_sl_l, 0, 255).astype(np.uint8)
    side_lock_r_canvas = head_canvas.copy()
    side_lock_r_canvas[:, :, 3] = np.clip(head_canvas[:, :, 3].astype(np.float32) * m_sl_r, 0, 255).astype(np.uint8)

    # Remove dangling side locks from head_canvas below y=244
    m_sl_cut = np.clip(m_sl_l + m_sl_r, 0.0, 1.0)
    m_sl_cut[:244, :] = 0.0
    head_canvas[:, :, 3] = np.clip(head_canvas[:, :, 3].astype(np.float32) * (1.0 - m_sl_cut), 0, 255).astype(np.uint8)

    # Bangs Front (overlaps brows and forehead)
    bangs_canvas = np.zeros((h, w, 4), dtype=np.uint8)
    bx0, by0, bx1, by1 = (376, 172, 488, 203)
    crop_b = full_rgba[by0:by1, bx0:bx1, :3].astype(np.float32)
    is_skin = (crop_b[:, :, 0] > 224) & (crop_b[:, :, 1] > 182) & (crop_b[:, :, 2] > 160)
    hair_m = (~is_skin).astype(np.float32)
    hair_m[181 - by0 : 191 - by0, 389 - bx0 : 411 - bx0] = 0.0
    hair_m[181 - by0 : 191 - by0, 453 - bx0 : 475 - bx0] = 0.0
    hair_m[198 - by0 :, : 412 - bx0] = 0.0
    hair_m[198 - by0 :, 452 - bx0 :] = 0.0
    hair_m = cv2.morphologyEx(hair_m, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
    hair_m = cv2.GaussianBlur(hair_m, (3, 3), 0.6)
    bangs_canvas[by0:by1, bx0:bx1, :3] = full_rgba[by0:by1, bx0:bx1, :3]
    bangs_canvas[by0:by1, bx0:bx1, 3] = np.clip(hair_m * 255.0, 0, 255).astype(np.uint8)

    # --- 4. EYES, BROWS, MOUTH & BLUSH (Clean Live2D Separation) ---
    eye_skin_sample = sample_local_skin(full_rgba[:, :, :3], [(386, 191, 396, 196), (468, 191, 478, 196), (394, 226, 408, 231)])
    mouth_skin_sample = sample_local_skin(full_rgba[:, :, :3], [(408, 243, 417, 254), (447, 243, 456, 254), (424, 236, 440, 242)])

    # Exclude bangs area when extracting brows & eyelashes so bangs don't bleed into them
    bangs_alpha_norm = bangs_canvas[:, :, 3].astype(np.float32) / 255.0
    not_bangs = np.clip(1.0 - bangs_alpha_norm * 1.2, 0.0, 1.0)

    # Eyebrows
    brow_l_mask = poly_mask(h, w, [(389, 182), (413, 182), (413, 189), (389, 189)], feather=0.5) * not_bangs
    brow_r_mask = poly_mask(h, w, [(451, 182), (475, 182), (475, 189), (451, 189)], feather=0.5) * not_bangs
    brow_l_canvas = unmat_dark_feature(full_rgba[:, :, :3], brow_l_mask, eye_skin_sample, threshold_dist=26.0, scale_dist=60.0)
    brow_r_canvas = unmat_dark_feature(full_rgba[:, :, :3], brow_r_mask, eye_skin_sample, threshold_dist=26.0, scale_dist=60.0)

    # Sclera (separate layers for Live2D Clipping IDs!)
    left_sclera_poly = [
        (387, 211), (390, 206), (396, 204), (404, 204), (410, 206), (414, 211),
        (411, 220), (405, 224), (396, 224), (390, 219),
    ]
    right_sclera_poly = [
        (450, 211), (454, 206), (460, 204), (468, 204), (474, 206), (477, 211),
        (474, 219), (468, 224), (459, 224), (453, 220),
    ]

    def make_sclera_canvas(poly: list[tuple[int, int]]) -> np.ndarray:
        canvas = np.zeros((h, w, 4), dtype=np.uint8)
        sm = np.zeros((h, w), dtype=np.uint8)
        cv2.fillPoly(sm, [np.array(poly, dtype=np.int32)], 255)
        ys, xs_idx = np.where(sm > 0)
        y_min = ys.min()
        for py, px in zip(ys, xs_idx):
            t = np.clip((py - y_min) / 5.0, 0.0, 1.0)
            col = np.array([220, 206, 204], np.float32) * (1.0 - t) + np.array([249, 245, 243], np.float32) * t
            canvas[py, px, :3] = np.clip(col, 0, 255).astype(np.uint8)
        # Soft anti-aliased edge
        a_f = cv2.GaussianBlur(sm.astype(np.float32) / 255.0, (3, 3), 0.5)
        canvas[:, :, 3] = np.clip(a_f * 255.0, 0, 255).astype(np.uint8)
        return canvas

    sclera_l_canvas = make_sclera_canvas(left_sclera_poly)
    sclera_r_canvas = make_sclera_canvas(right_sclera_poly)

    # Irises
    def make_iris_canvas(cx: int, cy: int) -> np.ndarray:
        canvas = np.zeros((h, w, 4), dtype=np.uint8)
        ix0, iy0, ix1, iy1 = cx - 11, cy - 11, cx + 11, cy + 11
        patch = full_rgba[iy0:iy1, ix0:ix1, :3].copy()
        dark_iris = np.median(patch[4:7, 6:16], axis=(0, 1)).astype(np.uint8)
        for ry in range(0, 4):
            patch[ry, 5:17] = dark_iris
        yy, xx = np.mgrid[0:22, 0:22]
        d = np.sqrt(((xx - 10.5) / 9.2) ** 2 + ((yy - 11.2) / 9.8) ** 2)
        a = np.clip((1.05 - d) / 0.16, 0.0, 1.0)
        canvas[iy0:iy1, ix0:ix1, :3] = patch
        canvas[iy0:iy1, ix0:ix1, 3] = np.clip(a * 255.0, 0, 255).astype(np.uint8)
        return canvas

    iris_l_canvas = make_iris_canvas(403, 214)
    iris_r_canvas = make_iris_canvas(461, 214)

    # Upper & Lower Eyelashes (extracted cleanly over skin & sclera!)
    # Exclude interior sclera/iris polygon so upper lash only captures top lash + crease + wing
    scl_l_fill = poly_mask(h, w, [(391, 213), (395, 206), (405, 206), (410, 213), (407, 222), (394, 222)], feather=0.0)
    scl_r_fill = poly_mask(h, w, [(454, 213), (459, 206), (469, 206), (473, 213), (470, 222), (457, 222)], feather=0.0)

    lash_up_l_zone = poly_mask(h, w, [(380, 196), (415, 196), (416, 214), (380, 214)], feather=0.5) * (1.0 - scl_l_fill) * not_bangs
    lash_up_r_zone = poly_mask(h, w, [(449, 196), (484, 196), (484, 214), (448, 214)], feather=0.5) * (1.0 - scl_r_fill) * not_bangs
    lash_lo_l_zone = poly_mask(h, w, [(389, 221), (412, 221), (412, 226), (389, 226)], feather=0.5) * (1.0 - scl_l_fill)
    lash_lo_r_zone = poly_mask(h, w, [(452, 221), (475, 221), (475, 226), (452, 226)], feather=0.5) * (1.0 - scl_r_fill)

    eyelash_upper_l_canvas = unmat_dark_feature(full_rgba[:, :, :3], lash_up_l_zone, eye_skin_sample, threshold_dist=24.0, scale_dist=66.0)
    eyelash_upper_r_canvas = unmat_dark_feature(full_rgba[:, :, :3], lash_up_r_zone, eye_skin_sample, threshold_dist=24.0, scale_dist=66.0)
    eyelash_lower_l_canvas = unmat_dark_feature(full_rgba[:, :, :3], lash_lo_l_zone, eye_skin_sample, threshold_dist=20.0, scale_dist=56.0)
    eyelash_lower_r_canvas = unmat_dark_feature(full_rgba[:, :, :3], lash_lo_r_zone, eye_skin_sample, threshold_dist=20.0, scale_dist=56.0)

    # Smooth skin fill on Head_Base behind eyes, brows, mouth, and lower bangs tips
    head_inpaint_mask = np.zeros((h, w), dtype=np.uint8)
    cv2.fillPoly(head_inpaint_mask, [np.array([(381, 196), (416, 196), (416, 226), (381, 226)], np.int32)], 255)
    cv2.fillPoly(head_inpaint_mask, [np.array([(448, 196), (483, 196), (483, 226), (448, 226)], np.int32)], 255)
    cv2.fillPoly(head_inpaint_mask, [np.array([(389, 181), (414, 181), (414, 190), (389, 190)], np.int32)], 255)
    cv2.fillPoly(head_inpaint_mask, [np.array([(450, 181), (475, 181), (475, 190), (450, 190)], np.int32)], 255)
    cv2.ellipse(head_inpaint_mask, (432, 250), (15, 7), 0, 0, 360, 255, -1)
    bangs_skin_bg = (bangs_canvas[:, :, 3] > 80) & (np.arange(h)[:, None] >= 180)
    head_inpaint_mask[bangs_skin_bg] = 255
    head_canvas = fill_skin_smooth(head_canvas, head_inpaint_mask)

    # Mouths (transparent, unmatted against local mouth skin!)
    mouth_zone = poly_mask(h, w, [(415, 238), (449, 238), (449, 259), (415, 259)], feather=1.0)
    mouth_neutral_canvas = unmat_dark_feature(full_rgba[:, :, :3], mouth_zone, mouth_skin_sample, threshold_dist=24.0, scale_dist=56.0)

    # Expression panels aligned and color-matched
    panels = align_expression_panels(base_bgr, expr_bgr)
    eye_skin_ring = np.zeros((h, w), dtype=np.float32)
    eye_skin_ring[192:197, 386:396] = 1.0
    eye_skin_ring[192:197, 468:478] = 1.0
    eye_skin_ring[227:232, 394:408] = 1.0
    eye_skin_ring[227:232, 456:470] = 1.0
    mouth_skin_ring = np.zeros((h, w), dtype=np.float32)
    mouth_skin_ring[243:253, 408:417] = 1.0
    mouth_skin_ring[243:253, 447:456] = 1.0
    mouth_skin_ring[236:241, 424:440] = 1.0

    panels_eyes_rgb = [cv2.cvtColor(color_match_patch(p, base_bgr, eye_skin_ring), cv2.COLOR_BGR2RGB) for p in panels]
    panels_mouths_rgb = [cv2.cvtColor(color_match_patch(p, base_bgr, mouth_skin_ring), cv2.COLOR_BGR2RGB) for p in panels]

    mouth_happy_canvas = extract_open_mouth(panels_mouths_rgb[0], mouth_zone, mouth_skin_sample)
    mouth_cat_canvas = unmat_dark_feature(panels_mouths_rgb[1], mouth_zone, mouth_skin_sample, threshold_dist=22.0, scale_dist=56.0)
    mouth_sleepy_canvas = extract_open_mouth(panels_mouths_rgb[2], mouth_zone, mouth_skin_sample)
    mouth_surprised_canvas = extract_open_mouth(panels_mouths_rgb[3], mouth_zone, mouth_skin_sample)

    # Eye expression overlays (useful as expression presets in Live2D / VTS)
    def make_eye_expr_canvas(rgb_img: np.ndarray, zone_poly: list[tuple[int, int]]) -> np.ndarray:
        zm = poly_mask(h, w, zone_poly, feather=1.0) * not_bangs
        return unmat_dark_feature(rgb_img, zm, eye_skin_sample, threshold_dist=24.0, scale_dist=60.0)

    both_eyes_poly = [(378, 192), (486, 192), (486, 232), (378, 232)]
    right_eye_poly = [(444, 192), (486, 192), (486, 232), (444, 232)]
    eyes_happy_canvas = make_eye_expr_canvas(panels_eyes_rgb[0], both_eyes_poly)
    eye_wink_r_canvas = make_eye_expr_canvas(panels_eyes_rgb[1], right_eye_poly)

    # Blush
    blush_canvas = np.zeros((h, w, 4), dtype=np.uint8)
    bx0, by0, bx1, by1 = (380, 220, 484, 244)
    p0_chk = panels_eyes_rgb[0][by0:by1, bx0:bx1].astype(np.float32)
    b_chk = cv2.cvtColor(base_bgr, cv2.COLOR_BGR2RGB)[by0:by1, bx0:bx1].astype(np.float32)
    red_diff = np.clip((p0_chk[:, :, 0] - b_chk[:, :, 0]) - (p0_chk[:, :, 2] - b_chk[:, :, 2]) * 0.5, 0, 80)
    blush_a = np.clip(red_diff / 34.0, 0.0, 0.88)
    byy, bxx = np.mgrid[0 : (by1 - by0), 0 : (bx1 - bx0)]
    l_chk_m = np.exp(-(((bxx - (400 - bx0)) / 14.0) ** 2 + ((byy - 11) / 8.0) ** 2))
    r_chk_m = np.exp(-(((bxx - (464 - bx0)) / 14.0) ** 2 + ((byy - 11) / 8.0) ** 2))
    blush_canvas[by0:by1, bx0:bx1, :3] = panels_eyes_rgb[0][by0:by1, bx0:bx1]
    blush_canvas[by0:by1, bx0:bx1, 3] = np.clip(blush_a * np.maximum(l_chk_m, r_chk_m) * 255.0, 0, 255).astype(np.uint8)

    # --- 5. BODY SEPARATION (Arms, Toast Bag, Baguette Holster, Skirt, Torso, Legs) ---
    body_full = full_rgba.copy()
    head_cut_body = poly_mask(
        h, w,
        [(334, 240), (530, 240), (506, 246), (500, 248), (498, 267), (491, 284), (482, 284), (476, 266),
         (476, 267), (464, 267), (450, 272), (439, 277), (432, 279), (425, 277),
         (414, 272), (400, 267), (388, 267),
         (388, 266), (382, 284), (373, 284), (366, 267), (364, 248), (358, 246)],
        feather=0.5,
    )
    body_cut_top = np.ones((h, w), dtype=np.float32)
    body_cut_top[:250, :] = 0.0
    body_cut_top[246:269, 385:416] = 0.0
    body_cut_top[246:269, 448:479] = 0.0
    pt_geo_cut = ((m_pt_l > 0.08) | (m_pt_r > 0.08)).astype(np.float32)
    body_full[:, :, 3] = np.clip(
        full_rgba[:, :, 3].astype(np.float32) * body_cut_top * (1.0 - head_cut_body) * (1.0 - pt_geo_cut),
        0, 255,
    ).astype(np.uint8)
    for y in range(260, 281):
        body_full[y, 413:451] = full_rgba[281, 413:451]

    # Reconstruct tiny hoodie/collar patches behind front hair locks / pigtails
    body_solid = body_full[:, :, 3] > 180
    l_graze = poly_mask(h, w, [(326, 306), (340, 306), (340, 330), (320, 330)], feather=0) > 0.5
    r_graze = poly_mask(h, w, [(524, 306), (538, 306), (544, 330), (524, 330)], feather=0) > 0.5
    l_lock_fill = poly_mask(h, w, [(372, 269), (386, 269), (386, 286), (372, 286)], feather=0) > 0.5
    r_lock_fill = poly_mask(h, w, [(478, 269), (492, 269), (492, 286), (478, 286)], feather=0) > 0.5
    fill_px = (l_graze | r_graze | l_lock_fill | r_lock_fill) & (~body_solid)
    rec_mask = (fill_px.astype(np.uint8)) * 255
    body_full = inpaint_rgba_rgb(body_full, rec_mask, radius=5)
    body_full[:, :, 3][fill_px] = 255

    # Toast Bag (hanging purse + clasp at hip)
    toast_poly = [
        (268, 495), (340, 495), (366, 515), (384, 512), (385, 535),
        (376, 548), (372, 578), (350, 616), (268, 616),
    ]
    m_toast = poly_mask(h, w, toast_poly, feather=0.7)
    toast_canvas = body_full.copy()
    toast_canvas[:, :, 3] = np.clip(body_full[:, :, 3].astype(np.float32) * m_toast, 0, 255).astype(np.uint8)

    # Baguette Holster (right hip holster + strap from belt ring)
    baguette_poly = [
        (468, 496), (484, 496), (512, 520), (514, 464), (562, 464),
        (562, 530), (595, 550), (608, 696), (528, 696), (508, 605), (494, 552), (468, 522),
    ]
    m_baguette = poly_mask(h, w, baguette_poly, feather=0.7)
    baguette_canvas = body_full.copy()
    baguette_canvas[:, :, 3] = np.clip(body_full[:, :, 3].astype(np.float32) * m_baguette, 0, 255).astype(np.uint8)

    # Left & Right Arms (full sleeve width below chest; Torso sits in front at shoulders)
    arm_l_poly = [
        (195, 295), (332, 295), (326, 350), (324, 410), (326, 480),
        (320, 520), (290, 540), (274, 665), (195, 665),
    ]
    arm_r_poly = [
        (670, 295), (532, 295), (538, 350), (540, 410), (538, 480),
        (544, 520), (574, 540), (590, 665), (670, 665),
    ]
    m_arm_l = poly_mask(h, w, arm_l_poly, feather=0.7)
    m_arm_r = poly_mask(h, w, arm_r_poly, feather=0.7)
    arm_l_canvas = body_full.copy()
    arm_l_canvas[:, :, 3] = np.clip(body_full[:, :, 3].astype(np.float32) * m_arm_l * (1.0 - m_toast), 0, 255).astype(np.uint8)
    arm_r_canvas = body_full.copy()
    arm_r_canvas[:, :, 3] = np.clip(body_full[:, :, 3].astype(np.float32) * m_arm_r * (1.0 - m_baguette), 0, 255).astype(np.uint8)

    # Core Torso + Skirt + Legs (without arms/accessories, then split Torso / Skirt / Legs)
    core_body = body_full.copy()
    core_cut = np.clip(m_arm_l + m_arm_r + m_toast + m_baguette, 0.0, 1.0)
    core_body[:, :, 3] = np.clip(body_full[:, :, 3].astype(np.float32) * (1.0 - core_cut), 0, 255).astype(np.uint8)

    # Reconstruct left/right skirt pleats behind Toast Bag & Baguette Holster strictly inside skirt_hull
    skirt_hull = poly_mask(
        h, w,
        [(350, 474), (514, 474), (558, 642), (516, 666), (432, 673), (348, 666), (306, 642)],
        feather=0.5,
    )
    skirt_clean = core_body.copy()
    for y in range(474, 668):
        for x in range(304, 560):
            if skirt_hull[y, x] > 0.35 and skirt_clean[y, x, 3] < 128:
                mx = 864 - x
                if 304 <= mx < 560 and core_body[y, mx, 3] > 200 and skirt_hull[y, mx] > 0.35:
                    skirt_clean[y, x] = core_body[y, mx]

    skirt_gap = (skirt_hull > 0.5) & (skirt_clean[:, :, 3] < 180)
    skirt_clean = inpaint_rgba_rgb(skirt_clean, skirt_gap.astype(np.uint8) * 255, radius=5)
    skirt_clean[:, :, 3][skirt_gap] = 255

    # Split into Torso (y<=485), Skirt (474..668 inside skirt_hull), and Legs (x=330..535, y>=660)
    torso_mask = np.zeros((h, w), dtype=np.float32)
    torso_mask[:482, :] = 1.0
    torso_mask[482:488, :] = np.linspace(1.0, 0.0, 6)[:, None]
    torso_canvas = core_body.copy()
    torso_canvas[:, :, 3] = np.clip(core_body[:, :, 3].astype(np.float32) * torso_mask, 0, 255).astype(np.uint8)

    skirt_mask = np.zeros((h, w), dtype=np.float32)
    skirt_mask[476:484, :] = np.linspace(0.0, 1.0, 8)[:, None]
    skirt_mask[484:676, :] = 1.0
    skirt_mask = skirt_mask * skirt_hull
    skirt_canvas = skirt_clean.copy()
    skirt_canvas[:, :, 3] = np.clip(skirt_clean[:, :, 3].astype(np.float32) * skirt_mask, 0, 255).astype(np.uint8)

    legs_canvas = np.zeros((h, w, 4), dtype=np.uint8)
    legs_canvas[660:, 330:535] = body_full[660:, 330:535]
    # Extend clean upper thighs upwards strictly behind skirt hem using clean skin pixels (y=680..684)
    for x in range(335, 530):
        # Find the first clean skin pixel below the skirt hem (y=668..685) in this column
        skin_ys = [
            yy for yy in range(668, 686)
            if body_full[yy, x, 3] > 220 and body_full[yy, x, 0] > 205 and body_full[yy, x, 1] > 155
        ]
        if not skin_ys:
            continue
        sy = skin_ys[0]
        for y in range(638, sy):
            if skirt_hull[y, x] > 0.2 or legs_canvas[y, x, 3] < 200:
                legs_canvas[y, x] = body_full[sy, x]

    # --- 6. ASSEMBLE LAYER TREE (Top-to-Bottom) ---
    layers_tree: list[PsdLayer] = [
        *build_folder(
            "Expressions",
            [
                crop_layer("Eyes_Happy", eyes_happy_canvas, visible=False),
                crop_layer("Eye_R_Wink", eye_wink_r_canvas, visible=False),
                crop_layer("Mouth_Happy", mouth_happy_canvas, visible=False),
                crop_layer("Mouth_Cat", mouth_cat_canvas, visible=False),
                crop_layer("Mouth_Sleepy", mouth_sleepy_canvas, visible=False),
                crop_layer("Mouth_Surprised", mouth_surprised_canvas, visible=False),
            ],
            open_folder=False,
            visible=False,
        ),
        *build_folder(
            "Halo",
            [
                crop_layer("Crown_Halo", halo_canvas),
            ],
        ),
        *build_folder(
            "Head",
            [
                crop_layer("Bangs_Front", bangs_canvas),
                *build_folder(
                    "Brows",
                    [
                        crop_layer("Brow_L", brow_l_canvas),
                        crop_layer("Brow_R", brow_r_canvas),
                    ],
                ),
                *build_folder(
                    "Eyes",
                    [
                        crop_layer("Eyelash_Upper_L", eyelash_upper_l_canvas),
                        crop_layer("Eyelash_Upper_R", eyelash_upper_r_canvas),
                        crop_layer("Eyelash_Lower_L", eyelash_lower_l_canvas),
                        crop_layer("Eyelash_Lower_R", eyelash_lower_r_canvas),
                        crop_layer("Iris_L", iris_l_canvas),
                        crop_layer("Iris_R", iris_r_canvas),
                        crop_layer("Sclera_L", sclera_l_canvas),
                        crop_layer("Sclera_R", sclera_r_canvas),
                    ],
                ),
                crop_layer("Blush", blush_canvas, visible=False),
                crop_layer("Mouth_Neutral", mouth_neutral_canvas),
                crop_layer("Side_Lock_L", side_lock_l_canvas),
                crop_layer("Side_Lock_R", side_lock_r_canvas),
                crop_layer("Head_Base", head_canvas),
            ],
        ),
        *build_folder(
            "Body",
            [
                crop_layer("Toast_Bag", toast_canvas),
                crop_layer("Baguette_Holster", baguette_canvas),
                crop_layer("Torso", torso_canvas),
                crop_layer("Skirt", skirt_canvas),
                crop_layer("Arm_L", arm_l_canvas),
                crop_layer("Arm_R", arm_r_canvas),
                crop_layer("Legs", legs_canvas),
            ],
        ),
        *build_folder(
            "Back_Hair",
            [
                crop_layer("Pigtail_L", pigtail_l_canvas),
                crop_layer("Pigtail_R", pigtail_r_canvas),
            ],
        ),
    ]

    # Save individual PNG layers for convenient inspection / manual edits
    merged = np.zeros((h, w, 4), dtype=np.uint8)
    for layer in reversed(layers_tree):
        if layer.section_type == 0 and layer.rgba is not None:
            cv2.imwrite(
                str(LIVE2D_LAYERS_DIR / f"{layer.name}.png"),
                cv2.cvtColor(layer.rgba, cv2.COLOR_RGBA2BGRA),
            )
            if layer.visible:
                top, left, _, _ = layer.rect
                alpha_over(merged, layer.rgba, left, top)

    write_psd(PSD_PATH, w, h, layers_tree, merged)

    # Write VTube Studio starter config template
    vts_template = {
        "Version": 3,
        "Name": "Roxy (Neo Patisserie)",
        "ModelID": "roxy_neo_patisserie_v1",
        "FileReferences": {
            "Icon": "../tray_icon.png",
            "Model": "Roxy.model3.json",
            "IdleAnimation": "",
            "IdleAnimationWhenTrackingLost": "",
        },
        "ModelPosition": {
            "PositionX": 0.0,
            "PositionY": 0.0,
            "Rotation": 0.0,
            "Size": -25.0,
        },
        "PhysicsSettings": {
            "Use": True,
            "UseLegacyPhysics": False,
            "Live2DPhysicsFPS": 3,
            "PhysicsStrength": 55,
            "WindStrength": 15,
        },
        "ParameterSettings": [
            {"Folder": "Face", "Name": "Face Left/Right Rotation", "Input": "FaceAngleX", "InputRangeLower": -30.0, "InputRangeUpper": 30.0, "OutputRangeLower": -30.0, "OutputRangeUpper": 30.0, "ClampInput": False, "ClampOutput": False, "UseBlinking": False, "UseBreathing": False, "OutputLive2D": "ParamAngleX", "Smoothing": 15},
            {"Folder": "Face", "Name": "Face Up/Down Rotation", "Input": "FaceAngleY", "InputRangeLower": -30.0, "InputRangeUpper": 30.0, "OutputRangeLower": -30.0, "OutputRangeUpper": 30.0, "ClampInput": False, "ClampOutput": False, "UseBlinking": False, "UseBreathing": False, "OutputLive2D": "ParamAngleY", "Smoothing": 15},
            {"Folder": "Face", "Name": "Face Lean Rotation", "Input": "FaceAngleZ", "InputRangeLower": -30.0, "InputRangeUpper": 30.0, "OutputRangeLower": -30.0, "OutputRangeUpper": 30.0, "ClampInput": False, "ClampOutput": False, "UseBlinking": False, "UseBreathing": False, "OutputLive2D": "ParamAngleZ", "Smoothing": 15},
            {"Folder": "Eyes", "Name": "Eye Open Left", "Input": "EyeOpenLeft", "InputRangeLower": 0.0, "InputRangeUpper": 1.0, "OutputRangeLower": 0.0, "OutputRangeUpper": 1.0, "ClampInput": True, "ClampOutput": True, "UseBlinking": True, "UseBreathing": False, "OutputLive2D": "ParamEyeLOpen", "Smoothing": 10},
            {"Folder": "Eyes", "Name": "Eye Open Right", "Input": "EyeOpenRight", "InputRangeLower": 0.0, "InputRangeUpper": 1.0, "OutputRangeLower": 0.0, "OutputRangeUpper": 1.0, "ClampInput": True, "ClampOutput": True, "UseBlinking": True, "UseBreathing": False, "OutputLive2D": "ParamEyeROpen", "Smoothing": 10},
            {"Folder": "Eyes", "Name": "Eye X", "Input": "EyeRightX", "InputRangeLower": -1.0, "InputRangeUpper": 1.0, "OutputRangeLower": -1.0, "OutputRangeUpper": 1.0, "ClampInput": True, "ClampOutput": True, "UseBlinking": False, "UseBreathing": False, "OutputLive2D": "ParamEyeBallX", "Smoothing": 10},
            {"Folder": "Eyes", "Name": "Eye Y", "Input": "EyeRightY", "InputRangeLower": -1.0, "InputRangeUpper": 1.0, "OutputRangeLower": -1.0, "OutputRangeUpper": 1.0, "ClampInput": True, "ClampOutput": True, "UseBlinking": False, "UseBreathing": False, "OutputLive2D": "ParamEyeBallY", "Smoothing": 10},
            {"Folder": "Mouth", "Name": "Mouth Open", "Input": "MouthOpen", "InputRangeLower": 0.0, "InputRangeUpper": 1.0, "OutputRangeLower": 0.0, "OutputRangeUpper": 1.0, "ClampInput": True, "ClampOutput": True, "UseBlinking": False, "UseBreathing": False, "OutputLive2D": "ParamMouthOpenY", "Smoothing": 10},
            {"Folder": "Mouth", "Name": "Mouth Smile", "Input": "MouthSmile", "InputRangeLower": 0.0, "InputRangeUpper": 1.0, "OutputRangeLower": -1.0, "OutputRangeUpper": 1.0, "ClampInput": True, "ClampOutput": True, "UseBlinking": False, "UseBreathing": False, "OutputLive2D": "ParamMouthForm", "Smoothing": 12},
            {"Folder": "Body", "Name": "Body Breath", "Input": "MousePositionX", "InputRangeLower": -1.0, "InputRangeUpper": 1.0, "OutputRangeLower": 0.0, "OutputRangeUpper": 1.0, "ClampInput": False, "ClampOutput": False, "UseBlinking": False, "UseBreathing": True, "OutputLive2D": "ParamBreath", "Smoothing": 20},
        ],
    }
    VTS_TEMPLATE_PATH.write_text(json.dumps(vts_template, indent=2, ensure_ascii=False), encoding="utf-8")

    # Write Russian Live2D Cubism + VTube Studio guide
    guide_text = """# Roxy Live2D PSD — Инструкция для Live2D Cubism и VTube Studio

## Что уже собрано
- [`Roxy_Live2D.psd`](./Roxy_Live2D.psd) (`864×1152`, 8-bit RGBA, совместим с бесплатной версией Live2D Cubism, т.к. помещается на один атлас `2048×2048`).
- Папка [`layers/`](./layers) — отдельные PNG каждого слоя для ручной проверки или правки.
- [`roxy.vtube.json`](./roxy.vtube.json) — шаблон конфига параметров для VTube Studio.

## Структура слоёв в PSD (сверху вниз)
- **Expressions** *(скрыты по умолчанию)*: `Eyes_Happy`, `Eye_R_Wink`, `Mouth_Happy`, `Mouth_Cat`, `Mouth_Sleepy`, `Mouth_Surprised`
- **Halo**: `Crown_Halo`
- **Head**:
  - `Bangs_Front`
  - **Brows**: `Brow_L`, `Brow_R`
  - **Eyes**: `Eyelash_Upper_L/R`, `Eyelash_Lower_L/R`, `Iris_L/R`, `Sclera_L/R`
  - `Blush` *(скрыт по умолчанию)*, `Mouth_Neutral`, `Side_Lock_L`, `Side_Lock_R`, `Head_Base`
- **Body**: `Toast_Bag`, `Baguette_Holster`, `Torso`, `Skirt`, `Arm_L`, `Arm_R`, `Legs`
- **Back_Hair**: `Pigtail_L`, `Pigtail_R`

## Быстрый старт в Live2D Cubism Editor
1. Перетащите `Roxy_Live2D.psd` в окно **Live2D Cubism Editor** (можно использовать бесплатную Free-версию).
2. **Обтравка глаз (Clipping ID):**
   - Скопируйте ID белка `Sclera_L` и вставьте в поле **Clipping ID** у `Iris_L`.
   - То же самое сделайте для `Iris_R` -> `Sclera_R`.
3. **Авто-меши (Auto-generate Mesh):**
   - Выделите все ArtMesh и нажмите `Ctrl+Shift+M` -> выберите **Standard** (для глаз/рта — **Heavy**).
4. **Базовый риг (Parameters):**
   - `ParamAngleX / Y / Z`: оберните папку `Head` + `Halo` + `Back_Hair` в Warp Deformer головы.
   - `ParamEyeBallX / Y`: двигайте `Iris_L` и `Iris_R` (благодаря Clipping ID они не выйдут за пределы `Sclera`).
   - `ParamEyeLOpen / ROpen`: опускайте `Eyelash_Upper_L/R` и сжимайте `Sclera_L/R` к линии нижних ресниц при `0.0`.
   - `ParamMouthOpenY / ParamMouthForm`: деформируйте `Mouth_Neutral` или привяжите прозрачность слоёв `Mouth_Happy` / `Mouth_Cat` / `Mouth_Surprised`.
   - **Физика (Physics):** добавьте маятники на `Pigtail_L`, `Pigtail_R`, `Side_Lock_L`, `Side_Lock_R`, `Toast_Bag`, `Baguette_Holster`, `Skirt` и `Crown_Halo`.
5. **Экспорт в VTube Studio:**
   - `File -> Export For Runtime -> Export as moc3 file` (поставьте галочку **Create Texture Atlas**, размер `2048×2048`).
   - Скопируйте папку с `.moc3`, `Roxy.model3.json`, `textures/` и положите рядом `roxy.vtube.json` (при необходимости переименуйте под имя вашей модели).
   - Поместите папку в `Steam/steamapps/common/VTube Studio/VTube Studio_Data/StreamingAssets/Live2DModels/`.
"""
    GUIDE_PATH.write_text(guide_text, encoding="utf-8")

    # Save visual verification sheets in _verify/
    dark_bg = np.full((h, w, 3), (26, 29, 38), dtype=np.uint8)
    a = merged[:, :, 3:4].astype(np.float32) / 255.0
    comp_rgb = (merged[:, :, :3].astype(np.float32) * a + dark_bg.astype(np.float32) * (1.0 - a)).astype(np.uint8)
    cv2.imwrite(str(VERIFY_DIR / "verify_live2d_composite.png"), cv2.cvtColor(comp_rgb, cv2.COLOR_RGB2BGR))

    return {
        "psd_path": str(PSD_PATH),
        "layer_count": sum(1 for l in layers_tree if l.section_type == 0),
        "merged_shape": merged.shape,
    }


if __name__ == "__main__":
    info = build_live2d_assets()
    print(json.dumps(info, indent=2))
