"""Build clean transparent layered assets and rig metadata from raw character art."""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
RAW_BASE = ROOT / "assets_raw" / "base_idle.jpg"
RAW_EXPR = ROOT / "assets_raw" / "expressions_2x2.jpg"
LAYERS_DIR = ROOT / "assets" / "layers"
RIG_JSON = ROOT / "assets" / "rig.json"
SCRATCH_DIR = ROOT / "_verify"


def extract_studio_rgba(img_bgr: np.ndarray) -> np.ndarray:
    """Remove flat studio grey background with linear AA matting and halo glow recovery."""
    h, w = img_bgr.shape[:2]
    img_f = img_bgr.astype(np.float32)

    border = np.vstack(
        [
            img_f[0:10, :, :].reshape(-1, 3),
            img_f[-10:, :, :].reshape(-1, 3),
            img_f[:, 0:10, :].reshape(-1, 3),
            img_f[:, -10:, :].reshape(-1, 3),
        ]
    )
    bg = np.median(border, axis=0)
    diff = img_f - bg
    dist = np.linalg.norm(diff, axis=2)

    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(
        (dist < 18.0).astype(np.uint8)
    )
    bg_mask = np.zeros((h, w), dtype=np.uint8)
    for i in range(1, num_labels):
        area = stats[i, cv2.CC_STAT_AREA]
        x, y = stats[i, cv2.CC_STAT_LEFT], stats[i, cv2.CC_STAT_TOP]
        comp = labels == i
        mean_bgr = img_f[comp].mean(axis=0)
        # Keep eye whites/catchlights untouched
        if 375 <= x <= 490 and 190 <= y <= 235:
            continue
        # Background is cool-grey (B >= R); cream clothing/shoes/skin are warm (R > B)
        is_cool = (mean_bgr[0] - mean_bgr[2]) >= -1.5
        if area >= 3 and is_cool and np.linalg.norm(mean_bgr - bg) < 15.0:
            bg_mask[comp] = 255
        elif area >= 15 and np.linalg.norm(mean_bgr - bg) < 8.5:
            bg_mask[comp] = 255

    # Also treat tiny bright low-saturation pockets adjacent to bg_mask OR enclosed narrow gaps (fingers/hair) as bg
    sat = np.max(img_f, axis=2) - np.min(img_f, axis=2)
    min_c = np.min(img_f, axis=2)
    low_sat_bright = (dist < 38.0) & (sat < 28.0) & (min_c > 188.0)
    near_bg = cv2.dilate(bg_mask, np.ones((7, 7), dtype=np.uint8), iterations=1) > 0
    eye_protect = np.zeros((h, w), dtype=bool)
    eye_protect[185:236, 375:490] = True
    bg_mask[low_sat_bright & near_bg & (~eye_protect)] = 255

    # Narrow finger-gap slits (warm peach bleed lifts R slightly while B remains > 180 and sat < 42)
    finger_zone = np.zeros((h, w), dtype=bool)
    finger_zone[618:655, 215:265] = True
    finger_zone[618:655, 599:649] = True
    finger_gap = finger_zone & (sat < 42.0) & (min_c > 178.0) & (dist < 58.0)
    bg_mask[finger_gap] = 255

    # Also clear any tiny cool-white anti-aliased edge specs outside the jawline (y=248..274)
    jaw_gap = np.zeros((h, w), dtype=bool)
    jaw_gap[248:274, 386:478] = True
    # Skin is warm (R - B > 32); background rim pixels have R - B <= 28 and bright B > 180
    bg_mask[jaw_gap & (img_f[:, :, 0] > 175.0) & ((img_f[:, :, 2] - img_f[:, :, 0]) < 28.0)] = 255

    dist_to_bg = cv2.distanceTransform(255 - bg_mask, cv2.DIST_L2, 5)

    solid_fg_mask = (bg_mask == 0) & (dist_to_bg >= 2.6)
    fg_ref = img_f.copy()
    valid = solid_fg_mask.copy()
    kernel = np.ones((3, 3), dtype=np.uint8)
    for _ in range(5):
        if np.all(valid | (bg_mask > 0)):
            break
        dil_valid = cv2.dilate(valid.astype(np.uint8), kernel, iterations=1) > 0
        new_px = dil_valid & (~valid)
        if not np.any(new_px):
            break
        for c in range(3):
            chan = np.where(valid, fg_ref[:, :, c], 0.0)
            cnt = valid.astype(np.float32)
            s = cv2.boxFilter(chan, -1, (3, 3), normalize=False)
            n = cv2.boxFilter(cnt, -1, (3, 3), normalize=False)
            fg_ref[:, :, c][new_px] = s[new_px] / np.maximum(n[new_px], 1.0)
        valid = valid | new_px

    alpha = np.ones((h, w), dtype=np.float32)
    alpha[bg_mask > 0] = 0.0

    aa_band = (bg_mask == 0) & (dist_to_bg <= 2.4)
    vec_fb = fg_ref - bg
    norm_fb_sq = np.sum(vec_fb * vec_fb, axis=2)
    dot_ib_fb = np.sum(diff * vec_fb, axis=2)
    alpha_aa = np.where(
        norm_fb_sq > 100.0,
        np.clip(dot_ib_fb / (norm_fb_sq + 1e-5), 0.0, 1.0),
        np.clip((dist - 4.0) / 40.0, 0.0, 1.0),
    )
    alpha_aa = np.clip((alpha_aa - 0.04) / 0.92, 0.0, 1.0)
    alpha[aa_band] = np.minimum(alpha[aa_band], alpha_aa[aa_band])

    halo_zone = np.zeros((h, w), dtype=bool)
    halo_zone[35:148, 340:525] = True
    warmth = img_f[:, :, 2] - img_f[:, :, 0]
    glow_px = halo_zone & (bg_mask == 0) & (dist < 115.0)
    cool_haze = glow_px & (warmth < 9.0) & (dist < 38.0)
    alpha[cool_haze] = 0.0
    soft_glow = glow_px & (~cool_haze) & (dist < 95.0)
    alpha_glow = np.clip(
        np.maximum((warmth - 3.0) / 72.0, (dist - 8.0) / 75.0), 0.0, 1.0
    )
    alpha[soft_glow] = np.minimum(alpha[soft_glow], alpha_glow[soft_glow])

    out_bgr = img_f.copy()
    semi = (alpha > 0.01) & (alpha < 0.98)
    for c in range(3):
        unmatted = (img_f[:, :, c] - bg[c] * (1.0 - alpha)) / np.maximum(alpha, 0.06)
        w_ref = np.clip((0.55 - alpha) / 0.50, 0.0, 1.0)
        mixed = unmatted * (1.0 - w_ref) + fg_ref[:, :, c] * w_ref
        out_bgr[:, :, c][semi] = np.clip(mixed[semi], 0.0, 255.0)

    glow_edge = halo_zone & (alpha > 0.01) & (alpha < 0.85) & (warmth > 4.0)
    out_bgr[:, :, 0][glow_edge] = np.clip(out_bgr[:, :, 0][glow_edge] * 0.75, 0, 255)
    out_bgr[:, :, 1][glow_edge] = np.clip(out_bgr[:, :, 1][glow_edge] * 1.03, 0, 255)
    out_bgr[:, :, 2][glow_edge] = np.clip(out_bgr[:, :, 2][glow_edge] * 1.08, 0, 255)

    return np.dstack(
        [
            out_bgr[:, :, 2],
            out_bgr[:, :, 1],
            out_bgr[:, :, 0],
            np.clip(alpha * 255.0, 0, 255),
        ]
    ).astype(np.uint8)


def poly_mask(h: int, w: int, pts: list[tuple[int, int]], feather: float = 1.5) -> np.ndarray:
    """Create a smooth float32 polygon mask [0..1]."""
    m = np.zeros((h, w), dtype=np.uint8)
    cv2.fillPoly(m, [np.array(pts, dtype=np.int32)], 255)
    mf = m.astype(np.float32) / 255.0
    if feather > 0:
        k = int(round(feather * 2)) | 1
        mf = cv2.GaussianBlur(mf, (k, k), feather * 0.6)
    return mf


def save_crop(rgba: np.ndarray, bbox: tuple[int, int, int, int], path: Path) -> tuple[int, int, int, int]:
    """Save cropped RGBA PNG and return (x, y, w, h)."""
    x0, y0, x1, y1 = bbox
    crop = rgba[y0:y1, x0:x1]
    cv2.imwrite(str(path), cv2.cvtColor(crop, cv2.COLOR_RGBA2BGRA))
    return (x0, y0, x1 - x0, y1 - y0)


def align_expression_panels(base_bgr: np.ndarray, expr_bgr: np.ndarray) -> list[np.ndarray]:
    """Align each 512x512 expression panel sub-pixel-accurately to base_idle coordinates."""
    h, w = base_bgr.shape[:2]
    tmpl_head = cv2.cvtColor(base_bgr[110:175, 375:490], cv2.COLOR_BGR2GRAY)
    aligned: list[np.ndarray] = []
    fine_dx = [1.5, -1.5, 0.0, 0.0]

    for idx, (r, c) in enumerate([(0, 0), (0, 512), (512, 0), (512, 512)]):
        panel = expr_bgr[r : r + 512, c : c + 512]
        pg = cv2.cvtColor(panel, cv2.COLOR_BGR2GRAY)
        best = (-1.0, 0.70, 252, 31)
        for scale in np.linspace(0.68, 0.73, 51):
            rw = int(round(512 * scale))
            rh = int(round(512 * scale))
            rs = cv2.resize(pg, (rw, rh), interpolation=cv2.INTER_AREA)
            res = cv2.matchTemplate(rs, tmpl_head, cv2.TM_CCOEFF_NORMED)
            _, mv, _, ml = cv2.minMaxLoc(res)
            if mv > best[0]:
                best = (mv, scale, 375 - ml[0], 110 - ml[1])
        _, s, ox, oy = best
        mat = np.array([[s, 0.0, ox + fine_dx[idx]], [0.0, s, oy]], dtype=np.float32)
        warped = cv2.warpAffine(
            panel, mat, (w, h), flags=cv2.INTER_AREA, borderMode=cv2.BORDER_REPLICATE
        )
        aligned.append(warped)
    return aligned


def color_match_patch(src_bgr: np.ndarray, ref_bgr: np.ndarray, ring_mask: np.ndarray) -> np.ndarray:
    """Match skin tone of an expression patch to base_idle using a border skin ring."""
    src_f = src_bgr.astype(np.float32)
    ref_f = ref_bgr.astype(np.float32)
    m = ring_mask > 0.5
    if np.count_nonzero(m) < 20:
        return src_bgr
    shift = np.clip(ref_f[m].mean(axis=0) - src_f[m].mean(axis=0), -18.0, 18.0)
    return np.clip(src_f + shift, 0, 255).astype(np.uint8)


def alpha_over(dst: np.ndarray, src: np.ndarray, dx: int = 0, dy: int = 0) -> None:
    """Composite src RGBA over dst RGBA at (dx, dy) in-place."""
    sh, sw = src.shape[:2]
    dh, dw = dst.shape[:2]
    x0, y0 = max(0, dx), max(0, dy)
    x1, y1 = min(dw, dx + sw), min(dh, dy + sh)
    if x0 >= x1 or y0 >= y1:
        return
    sx0, sy0 = x0 - dx, y0 - dy
    sx1, sy1 = sx0 + (x1 - x0), sy0 + (y1 - y0)
    s = src[sy0:sy1, sx0:sx1].astype(np.float32)
    d = dst[y0:y1, x0:x1].astype(np.float32)
    sa = s[:, :, 3:4] / 255.0
    da = d[:, :, 3:4] / 255.0
    out_a = sa + da * (1.0 - sa)
    out_rgb = np.where(
        out_a > 1e-4,
        (s[:, :, :3] * sa + d[:, :, :3] * da * (1.0 - sa)) / np.maximum(out_a, 1e-4),
        0.0,
    )
    dst[y0:y1, x0:x1, :3] = np.clip(out_rgb, 0, 255).astype(np.uint8)
    dst[y0:y1, x0:x1, 3] = np.clip(out_a[:, :, 0] * 255.0, 0, 255).astype(np.uint8)


def build_all() -> None:
    LAYERS_DIR.mkdir(parents=True, exist_ok=True)
    SCRATCH_DIR.mkdir(parents=True, exist_ok=True)

    base_bgr = cv2.imread(str(RAW_BASE))
    expr_bgr = cv2.imread(str(RAW_EXPR))
    h, w = base_bgr.shape[:2]

    full_rgba = extract_studio_rgba(base_bgr)

    # 1. HALO LAYER (Crown + Wheat Laurel ONLY, strictly inside x=364..500 so scrunchies stay untouched)
    xs = np.arange(w, dtype=np.float32)
    y_hb = 104.0 + 0.0061 * (xs - 432.0) ** 2

    halo_mask = np.zeros((h, w), dtype=np.float32)
    for x in range(365, 500):
        if 365 <= x <= 396 or 468 <= x <= 499:
            limit_y = y_hb[x] + 2.5
        else:
            limit_y = y_hb[x] - 1.5
        for y in range(42, int(limit_y) + 3):
            if y < limit_y - 3:
                halo_mask[y, x] = 1.0
            else:
                halo_mask[y, x] = np.clip((limit_y - y) / 4.0, 0.0, 1.0)
    halo_mask[:, 365:370] *= np.linspace(0.0, 1.0, 5)[None, :]
    halo_mask[:, 495:500] *= np.linspace(1.0, 0.0, 5)[None, :]

    halo_rgba = full_rgba.copy()
    halo_rgba[:, :, 3] = np.clip(full_rgba[:, :, 3].astype(np.float32) * halo_mask, 0, 255).astype(np.uint8)
    halo_bbox = save_crop(halo_rgba, (362, 42, 502, 134), LAYERS_DIR / "halo.png")

    # 2. LEFT & RIGHT PIGTAILS (following exact empty grey gap between pigtail inner curl and earcup/hood)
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

    pt_l_rgba = full_rgba.copy()
    pt_l_rgba[:, :, 3] = np.clip(full_rgba[:, :, 3].astype(np.float32) * m_pt_l, 0, 255).astype(np.uint8)
    pt_l_bbox = save_crop(pt_l_rgba, (240, 110, 362, 365), LAYERS_DIR / "pigtail_left.png")

    pt_r_rgba = full_rgba.copy()
    pt_r_rgba[:, :, 3] = np.clip(full_rgba[:, :, 3].astype(np.float32) * m_pt_r, 0, 255).astype(np.uint8)
    pt_r_bbox = save_crop(pt_r_rgba, (502, 110, 624, 365), LAYERS_DIR / "pigtail_right.png")

    # 3. HEAD BASE (Head, bangs, headphones, scrunchies, tight front hair locks)
    # Earcup boundary stops cleanly inside the empty grey gap so zero pigtail strand stays on head_base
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

    head_rgba = full_rgba.copy()
    head_rgba[:, :, 3] = np.clip(full_rgba[:, :, 3].astype(np.float32) * m_head, 0, 255).astype(np.uint8)

    head_rgb = head_rgba[:, :, :3].copy()
    # Cleanly reconstruct headband behind the two small wheat stems across full headband thickness
    for sx_start, sx_end in [(370, 398), (466, 494)]:
        for x in range(sx_start, sx_end):
            ref_x = 414 if x < 432 else 450
            dy_shift = int(round(y_hb[x] - y_hb[ref_x]))
            for y in range(int(y_hb[x]) - 2, int(y_hb[x]) + 20):
                src_y = np.clip(y - dy_shift, 0, h - 1)
                if y >= int(y_hb[x]) - 1:
                    head_rgb[y, x] = full_rgba[src_y, ref_x, :3]
                    head_rgba[y, x, 3] = max(int(head_rgba[y, x, 3]), int(full_rgba[src_y, ref_x, 3]))

    bangs_rgba = np.zeros((h, w, 4), dtype=np.uint8)
    bangs_box = (376, 172, 488, 203)
    bx0, by0, bx1, by1 = bangs_box
    crop_b = full_rgba[by0:by1, bx0:bx1, :3].astype(np.float32)
    is_skin = (crop_b[:, :, 0] > 224) & (crop_b[:, :, 1] > 182) & (crop_b[:, :, 2] > 160)
    hair_m = (~is_skin).astype(np.float32)
    hair_m[181 - by0 : 191 - by0, 389 - bx0 : 411 - bx0] = 0.0
    hair_m[181 - by0 : 191 - by0, 453 - bx0 : 475 - bx0] = 0.0
    hair_m[198 - by0 :, : 412 - bx0] = 0.0
    hair_m[198 - by0 :, 452 - bx0 :] = 0.0
    hair_m = cv2.morphologyEx(hair_m, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
    hair_m = cv2.GaussianBlur(hair_m, (3, 3), 0.6)
    bangs_rgba[by0:by1, bx0:bx1, :3] = full_rgba[by0:by1, bx0:bx1, :3]
    bangs_rgba[by0:by1, bx0:bx1, 3] = np.clip(hair_m * 255.0, 0, 255).astype(np.uint8)
    bangs_bbox = save_crop(bangs_rgba, bangs_box, LAYERS_DIR / "bangs_front.png")

    # 4. EYE RIG (Full lower sclera polygon down to y=224 so zero yellow iris crescent remains!)
    left_sclera_poly = [
        (387, 211), (390, 206), (396, 204), (404, 204), (410, 206), (414, 211),
        (411, 220), (405, 224), (396, 224), (390, 219),
    ]
    right_sclera_poly = [
        (450, 211), (454, 206), (460, 204), (468, 204), (474, 206), (477, 211),
        (474, 219), (468, 224), (459, 224), (453, 220),
    ]

    def extract_iris(cx: int, cy: int, path: Path) -> tuple[int, int, int, int]:
        ix0, iy0, ix1, iy1 = cx - 11, cy - 11, cx + 11, cy + 11
        patch = full_rgba[iy0:iy1, ix0:ix1, :3].copy()
        dark_iris = np.median(patch[4:7, 6:16], axis=(0, 1)).astype(np.uint8)
        for ry in range(0, 4):
            patch[ry, 5:17] = dark_iris
        yy, xx = np.mgrid[0:22, 0:22]
        d = np.sqrt(((xx - 10.5) / 9.2) ** 2 + ((yy - 11.2) / 9.8) ** 2)
        a = np.clip((1.05 - d) / 0.16, 0.0, 1.0)
        iris_rgba = np.dstack([patch, np.clip(a * 255.0, 0, 255).astype(np.uint8)])
        cv2.imwrite(str(path), cv2.cvtColor(iris_rgba, cv2.COLOR_RGBA2BGRA))
        return (ix0, iy0, 22, 22)

    iris_l_bbox = extract_iris(403, 214, LAYERS_DIR / "iris_left.png")
    iris_r_bbox = extract_iris(461, 214, LAYERS_DIR / "iris_right.png")

    for poly in (left_sclera_poly, right_sclera_poly):
        sm = np.zeros((h, w), dtype=np.uint8)
        cv2.fillPoly(sm, [np.array(poly, dtype=np.int32)], 255)
        ys, xs_idx = np.where(sm > 0)
        y_min = ys.min()
        for py, px in zip(ys, xs_idx):
            t = np.clip((py - y_min) / 5.0, 0.0, 1.0)
            col = np.array([220, 206, 204], np.float32) * (1.0 - t) + np.array([249, 245, 243], np.float32) * t
            head_rgb[py, px] = np.clip(col, 0, 255).astype(np.uint8)

    mouth_neutral_box = (417, 245, 447, 258)
    mx0, my0, mx1, my1 = mouth_neutral_box
    m_patch = head_rgb[my0:my1, mx0:mx1].copy()
    myy, mxx = np.mgrid[0 : (my1 - my0), 0 : (mx1 - mx0)]
    md = np.sqrt(((mxx - 14.5) / 13.5) ** 2 + ((myy - 6.0) / 5.4) ** 2)
    ma = np.clip((1.0 - md) / 0.35, 0.0, 1.0)
    mouth_neutral_rgba = np.dstack([m_patch, np.clip(ma * 255.0, 0, 255).astype(np.uint8)])
    cv2.imwrite(str(LAYERS_DIR / "mouth_neutral.png"), cv2.cvtColor(mouth_neutral_rgba, cv2.COLOR_RGBA2BGRA))

    mouth_inpaint_mask = np.zeros((h, w), dtype=np.uint8)
    cv2.ellipse(mouth_inpaint_mask, (432, 252), (15, 6), 0, 0, 360, 255, -1)
    head_rgb_bgr = cv2.cvtColor(head_rgb, cv2.COLOR_RGB2BGR)
    head_rgb_bgr = cv2.inpaint(head_rgb_bgr, mouth_inpaint_mask, 4, cv2.INPAINT_TELEA)
    head_rgba[:, :, :3] = cv2.cvtColor(head_rgb_bgr, cv2.COLOR_BGR2RGB)
    head_bbox = save_crop(head_rgba, (338, 104, 526, 286), LAYERS_DIR / "head_base.png")

    # 5. BODY BASE (Cleanly cut below chin/jaw & collar gaps + pure center neck)
    body_rgba = full_rgba.copy()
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
    # Zero out any stray collar-gap pixels above y=268 between hood & chin (x=385..415 and 449..479)
    body_cut_top[246:269, 385:416] = 0.0
    body_cut_top[246:269, 448:479] = 0.0
    # Subtract geometric pigtail masks without dilating into the cream hood edge
    pt_geo_cut = ((m_pt_l > 0.08) | (m_pt_r > 0.08)).astype(np.float32)
    body_alpha = full_rgba[:, :, 3].astype(np.float32) * body_cut_top * (1.0 - head_cut_body) * (1.0 - pt_geo_cut)
    body_rgba[:, :, 3] = np.clip(body_alpha, 0, 255).astype(np.uint8)

    # Extend full neck column including 1px dark neck outlines (x=413..451) behind the chin
    for y in range(260, 281):
        body_rgba[y, 413:451] = full_rgba[281, 413:451]

    # Reconstruct ONLY the tiny parts strictly INSIDE the hoodie/collar covered by front hair locks or pigtail grazing
    body_bgr = cv2.cvtColor(body_rgba[:, :, :3], cv2.COLOR_RGB2BGR)
    body_solid = body_rgba[:, :, 3] > 180
    # Strict inner-jacket graze zone at (x=322..338, y=306..328) & mirrored right side (526..542)
    l_graze = poly_mask(h, w, [(326, 306), (340, 306), (340, 330), (320, 330)], feather=0) > 0.5
    r_graze = poly_mask(h, w, [(524, 306), (538, 306), (544, 330), (524, 330)], feather=0) > 0.5
    # Strict lower front-lock cover BELOW top rim of cream hood (y>=269, x=372..385 & 479..492)
    l_lock_fill = poly_mask(h, w, [(372, 269), (386, 269), (386, 286), (372, 286)], feather=0) > 0.5
    r_lock_fill = poly_mask(h, w, [(478, 269), (492, 269), (492, 286), (478, 286)], feather=0) > 0.5
    fill_px = (l_graze | r_graze | l_lock_fill | r_lock_fill) & (~body_solid)
    reconstruct_mask = np.zeros((h, w), dtype=np.uint8)
    reconstruct_mask[fill_px] = 255
    body_bgr = cv2.inpaint(body_bgr, reconstruct_mask, 5, cv2.INPAINT_TELEA)
    body_rgba[:, :, :3] = cv2.cvtColor(body_bgr, cv2.COLOR_BGR2RGB)
    body_rgba[:, :, 3][fill_px] = 255
    body_bbox = save_crop(body_rgba, (195, 240, 669, 1110), LAYERS_DIR / "body.png")

    # 6. AUTHENTIC EXPRESSION LAYERS FROM expressions_2x2.jpg
    panels = align_expression_panels(base_bgr, expr_bgr)
    # Use clean pure-skin sample rings (excluding eyes/mouth/brows!)
    eye_skin_ring = np.zeros((h, w), dtype=np.float32)
    eye_skin_ring[192:197, 386:396] = 1.0
    eye_skin_ring[192:197, 468:478] = 1.0
    eye_skin_ring[227:232, 394:408] = 1.0
    eye_skin_ring[227:232, 456:470] = 1.0

    mouth_skin_ring = np.zeros((h, w), dtype=np.float32)
    mouth_skin_ring[243:253, 408:417] = 1.0
    mouth_skin_ring[243:253, 447:456] = 1.0
    mouth_skin_ring[236:241, 424:440] = 1.0

    panels_eyes = [color_match_patch(p, base_bgr, eye_skin_ring) for p in panels]
    panels_mouths = [color_match_patch(p, base_bgr, mouth_skin_ring) for p in panels]

    # Precompute sclera safety mask so closed/happy/sleepy eye patches are 100% opaque over eye sockets!
    sclera_safety = np.zeros((h, w), dtype=np.uint8)
    cv2.fillPoly(sclera_safety, [np.array(left_sclera_poly, np.int32)], 255)
    cv2.fillPoly(sclera_safety, [np.array(right_sclera_poly, np.int32)], 255)
    sclera_safety = cv2.dilate(sclera_safety, np.ones((5, 5), np.uint8), iterations=1)

    def save_feathered_expr(
        src_bgr: np.ndarray,
        crop_box: tuple[int, int, int, int],
        ellipse_center: tuple[int, int],
        ellipse_axes: tuple[int, int],
        out_name: str,
        protect_sclera: bool = False,
    ) -> tuple[int, int, int, int]:
        x0, y0, x1, y1 = crop_box
        patch_rgb = cv2.cvtColor(src_bgr[y0:y1, x0:x1], cv2.COLOR_BGR2RGB)
        ph, pw = patch_rgb.shape[:2]
        yy, xx = np.mgrid[0:ph, 0:pw]
        cx, cy = ellipse_center[0] - x0, ellipse_center[1] - y0
        ax, ay = ellipse_axes
        d = np.sqrt(((xx - cx) / ax) ** 2 + ((yy - cy) / ay) ** 2)
        a = np.clip((1.0 - d) / 0.24, 0.0, 1.0)
        if protect_sclera:
            # Guarantee 100% opacity across full sclera footprint + 2px so zero white sclera shows through
            safe = (sclera_safety[y0:y1, x0:x1] > 0).astype(np.float32)
            safe = cv2.GaussianBlur(safe, (5, 5), 1.0)
            a = np.maximum(a, np.clip(safe * 1.4, 0.0, 1.0))
        rgba = np.dstack([patch_rgb, np.clip(a * 255.0, 0, 255).astype(np.uint8)])
        cv2.imwrite(str(LAYERS_DIR / out_name), cv2.cvtColor(rgba, cv2.COLOR_RGBA2BGRA))
        return (x0, y0, pw, ph)

    mouth_happy_box = save_feathered_expr(panels_mouths[0], (414, 237, 450, 258), (432, 248), (17.0, 9.5), "mouth_happy.png")
    mouth_cat_box = save_feathered_expr(panels_mouths[1], (414, 239, 450, 256), (432, 248), (16.5, 7.5), "mouth_cat.png")
    mouth_sleepy_box = save_feathered_expr(panels_mouths[2], (418, 239, 446, 256), (432, 248), (12.5, 7.5), "mouth_sleepy.png")
    mouth_surprised_box = save_feathered_expr(panels_mouths[3], (416, 237, 448, 258), (432, 248), (14.5, 9.5), "mouth_surprised.png")

    eyes_happy_box = save_feathered_expr(panels_eyes[0], (378, 178, 486, 236), (432, 208), (52.0, 27.0), "eyes_happy.png", protect_sclera=True)
    eyes_wink_r_box = save_feathered_expr(panels_eyes[1], (442, 180, 486, 234), (464, 208), (21.0, 24.0), "eyes_wink_right.png", protect_sclera=True)
    eyes_sleepy_box = save_feathered_expr(panels_eyes[2], (378, 178, 486, 236), (432, 208), (52.0, 27.0), "eyes_sleepy.png", protect_sclera=True)
    eyes_surprised_box = save_feathered_expr(panels_eyes[3], (378, 178, 486, 236), (432, 208), (52.0, 27.0), "eyes_surprised.png", protect_sclera=True)

    blush_crop = (380, 220, 484, 244)
    bx0, by0, bx1, by1 = blush_crop
    p0_chk = panels_eyes[0][by0:by1, bx0:bx1].astype(np.float32)
    b_chk = base_bgr[by0:by1, bx0:bx1].astype(np.float32)
    red_diff = np.clip((p0_chk[:, :, 2] - b_chk[:, :, 2]) - (p0_chk[:, :, 0] - b_chk[:, :, 0]) * 0.5, 0, 80)
    blush_a = np.clip(red_diff / 38.0, 0.0, 0.85)
    byy, bxx = np.mgrid[0 : (by1 - by0), 0 : (bx1 - bx0)]
    l_chk_m = np.exp(-(((bxx - (400 - bx0)) / 14.0) ** 2 + ((byy - 11) / 8.0) ** 2))
    r_chk_m = np.exp(-(((bxx - (464 - bx0)) / 14.0) ** 2 + ((byy - 11) / 8.0) ** 2))
    blush_a = blush_a * np.maximum(l_chk_m, r_chk_m)
    blush_rgb = cv2.cvtColor(panels_eyes[0][by0:by1, bx0:bx1], cv2.COLOR_BGR2RGB)
    blush_rgba = np.dstack([blush_rgb, np.clip(blush_a * 255.0, 0, 255).astype(np.uint8)])
    cv2.imwrite(str(LAYERS_DIR / "blush.png"), cv2.cvtColor(blush_rgba, cv2.COLOR_RGBA2BGRA))
    blush_box = (bx0, by0, bx1 - bx0, by1 - by0)

    lid_patch = base_bgr[193:199, 396:408]
    lid_bgr = np.median(lid_patch, axis=(0, 1)).astype(int)
    lid_rgb = [int(lid_bgr[2]), int(lid_bgr[1]), int(lid_bgr[0])]

    rig = {
        "canvas": [w, h],
        "feet_anchor": [432, 1102],
        "head_pivot": [432, 274],
        "pigtail_left_pivot": [350, 145],
        "pigtail_right_pivot": [514, 145],
        "eye_left_center": [403, 214],
        "eye_right_center": [461, 214],
        "left_sclera_poly": left_sclera_poly,
        "right_sclera_poly": right_sclera_poly,
        "lid_rgb": lid_rgb,
        "hit_zones": {
            "head": [355, 45, 509, 274],
            "headphones": [342, 110, 522, 248],
            "toast": [274, 494, 376, 610],
            "baguette": [502, 466, 600, 692],
        },
        "layers": {
            "body": {"file": "body.png", "rect": list(body_bbox)},
            "pigtail_left": {"file": "pigtail_left.png", "rect": list(pt_l_bbox)},
            "pigtail_right": {"file": "pigtail_right.png", "rect": list(pt_r_bbox)},
            "head_base": {"file": "head_base.png", "rect": list(head_bbox)},
            "halo": {"file": "halo.png", "rect": list(halo_bbox)},
            "bangs_front": {"file": "bangs_front.png", "rect": list(bangs_bbox)},
            "iris_left": {"file": "iris_left.png", "rect": list(iris_l_bbox)},
            "iris_right": {"file": "iris_right.png", "rect": list(iris_r_bbox)},
            "blush": {"file": "blush.png", "rect": list(blush_box)},
            "mouth_neutral": {"file": "mouth_neutral.png", "rect": [417, 245, 30, 13]},
            "mouth_happy": {"file": "mouth_happy.png", "rect": list(mouth_happy_box)},
            "mouth_cat": {"file": "mouth_cat.png", "rect": list(mouth_cat_box)},
            "mouth_sleepy": {"file": "mouth_sleepy.png", "rect": list(mouth_sleepy_box)},
            "mouth_surprised": {"file": "mouth_surprised.png", "rect": list(mouth_surprised_box)},
            "eyes_happy": {"file": "eyes_happy.png", "rect": list(eyes_happy_box)},
            "eyes_wink_right": {"file": "eyes_wink_right.png", "rect": list(eyes_wink_r_box)},
            "eyes_sleepy": {"file": "eyes_sleepy.png", "rect": list(eyes_sleepy_box)},
            "eyes_surprised": {"file": "eyes_surprised.png", "rect": list(eyes_surprised_box)},
        },
    }
    RIG_JSON.write_text(json.dumps(rig, indent=2), encoding="utf-8")

    icon_src = full_rgba[42:278, 326:538]
    icon_sq = np.zeros((236, 236, 4), dtype=np.uint8)
    icon_sq[:, 12:224] = icon_src
    icon_128 = cv2.resize(icon_sq, (128, 128), interpolation=cv2.INTER_AREA)
    cv2.imwrite(str(ROOT / "assets" / "tray_icon.png"), cv2.cvtColor(icon_128, cv2.COLOR_RGBA2BGRA))

    dark_bg = np.full((h, w, 3), (24, 27, 35), dtype=np.uint8)

    def load_l(name: str) -> tuple[np.ndarray, list[int]]:
        info = rig["layers"][name]
        im = cv2.cvtColor(cv2.imread(str(LAYERS_DIR / info["file"]), cv2.IMREAD_UNCHANGED), cv2.COLOR_BGRA2RGBA)
        return im, info["rect"]

    def place_on_dark(rgba_layer: np.ndarray, rect: list[int], crop_rect: tuple[int, int, int, int]) -> np.ndarray:
        canvas = np.zeros((h, w, 4), dtype=np.uint8)
        alpha_over(canvas, rgba_layer, rect[0], rect[1])
        x0, y0, x1, y1 = crop_rect
        sub = canvas[y0:y1, x0:x1]
        a = sub[:, :, 3:4].astype(np.float32) / 255.0
        return (sub[:, :, :3].astype(np.float32) * a + dark_bg[y0:y1, x0:x1].astype(np.float32) * (1.0 - a)).astype(np.uint8)

    b_im, b_r = load_l("body")
    h_im, h_r = load_l("head_base")
    pl_im, pl_r = load_l("pigtail_left")
    ha_im, ha_r = load_l("halo")

    v_body = cv2.resize(place_on_dark(b_im, b_r, (195, 220, 669, 1115)), (237, 447))
    v_head = cv2.resize(place_on_dark(h_im, h_r, (330, 95, 534, 300)), (204, 205))
    v_pt = np.vstack([
        cv2.resize(place_on_dark(pl_im, pl_r, (235, 105, 375, 370)), (140, 265)),
        cv2.resize(place_on_dark(ha_im, ha_r, (335, 35, 530, 145)), (140, 79)),
    ])
    v_head_pad = np.full((447, 204, 3), (24, 27, 35), dtype=np.uint8)
    v_head_pad[20:225] = v_head
    v_pt_pad = np.full((447, 140, 3), (24, 27, 35), dtype=np.uint8)
    v_pt_pad[20 : 20 + v_pt.shape[0]] = v_pt
    cv2.imwrite(str(SCRATCH_DIR / "verify_layers_v2.png"), cv2.cvtColor(np.hstack([v_body, v_head_pad, v_pt_pad]), cv2.COLOR_RGB2BGR))

    bg_f, bg_r = load_l("bangs_front")
    il_im, il_r = load_l("iris_left")
    ir_im, ir_r = load_l("iris_right")
    bl_im, bl_r = load_l("blush")

    def render_face_test(mood: str, look_dx: int = 0, look_dy: int = 0) -> np.ndarray:
        c = np.zeros((h, w, 4), dtype=np.uint8)
        alpha_over(c, b_im, b_r[0], b_r[1])
        alpha_over(c, pl_im, pl_r[0], pl_r[1])
        pr_im, pr_r = load_l("pigtail_right")
        alpha_over(c, pr_im, pr_r[0], pr_r[1])
        alpha_over(c, h_im, h_r[0], h_r[1])
        alpha_over(c, ha_im, ha_r[0], ha_r[1])

        if mood in ("neutral", "wink"):
            eye_canvas = np.zeros((h, w, 4), dtype=np.uint8)
            alpha_over(eye_canvas, il_im, il_r[0] + look_dx, il_r[1] + look_dy)
            if mood == "neutral":
                alpha_over(eye_canvas, ir_im, ir_r[0] + look_dx, ir_r[1] + look_dy)
            scl_mask = np.zeros((h, w), dtype=np.uint8)
            cv2.fillPoly(scl_mask, [np.array(left_sclera_poly, np.int32)], 255)
            if mood == "neutral":
                cv2.fillPoly(scl_mask, [np.array(right_sclera_poly, np.int32)], 255)
            eye_canvas[:, :, 3] = (eye_canvas[:, :, 3].astype(np.float32) * (scl_mask / 255.0)).astype(np.uint8)
            alpha_over(c, eye_canvas, 0, 0)
            if mood == "wink":
                ew, ew_r = load_l("eyes_wink_right")
                alpha_over(c, ew, ew_r[0], ew_r[1])
                alpha_over(c, bl_im, bl_r[0], bl_r[1])
        else:
            eo, eo_r = load_l(f"eyes_{mood}")
            alpha_over(c, eo, eo_r[0], eo_r[1])
            if mood == "happy":
                alpha_over(c, bl_im, bl_r[0], bl_r[1])

        alpha_over(c, bg_f, bg_r[0], bg_r[1])
        m_name = {"neutral": "mouth_neutral", "happy": "mouth_happy", "wink": "mouth_cat", "sleepy": "mouth_sleepy", "surprised": "mouth_surprised"}[mood]
        m_im, m_r = load_l(m_name)
        alpha_over(c, m_im, m_r[0], m_r[1])

        face = c[110:275, 345:520]
        a = face[:, :, 3:4].astype(np.float32) / 255.0
        comp = (face[:, :, :3].astype(np.float32) * a + dark_bg[110:275, 345:520].astype(np.float32) * (1.0 - a)).astype(np.uint8)
        return cv2.resize(comp, (comp.shape[1] * 2, comp.shape[0] * 2), interpolation=cv2.INTER_AREA)

    faces_strip = np.hstack([
        render_face_test("neutral", -4, -1),
        render_face_test("neutral", 4, 2),
        render_face_test("happy"),
        render_face_test("wink", -3, 0),
        render_face_test("sleepy"),
        render_face_test("surprised"),
    ])
    cv2.imwrite(str(SCRATCH_DIR / "verify_expressions.png"), cv2.cvtColor(faces_strip, cv2.COLOR_RGB2BGR))
    print("Built v2 assets and expression test sheet!")


if __name__ == "__main__":
    build_all()
