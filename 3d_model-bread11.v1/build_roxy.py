import bpy
import bmesh
import math
import os
import numpy as np
from mathutils import Vector, Matrix


OUTPUT_DIR = r"D:\DA\модельки"
BLEND_PATH = os.path.join(OUTPUT_DIR, "roxy.blend")
GLB_PATH = os.path.join(OUTPUT_DIR, "roxy.glb")


# ---------------------------------------------------------------------------
# Procedural Texture Generators (NumPy -> packed Blender Images)
# ---------------------------------------------------------------------------

def create_image_from_rgba(name: str, rgba: np.ndarray) -> bpy.types.Image:
    h, w, _ = rgba.shape
    img = bpy.data.images.new(name=name, width=w, height=h, alpha=True)
    flipped = np.flipud(rgba).astype(np.float32)
    img.pixels.foreach_set(flipped.ravel())
    img.pack()
    return img


def make_eye_iris_image() -> bpy.types.Image:
    size = 512
    y, x = np.mgrid[0:size, 0:size]
    nx = (x - size * 0.5) / (size * 0.5)
    ny = (y - size * 0.5) / (size * 0.5)
    r = np.sqrt(nx * nx + ny * ny)
    theta = np.arctan2(ny, nx)

    rgba = np.zeros((size, size, 4), dtype=np.float32)
    # Warm white sclera outside iris
    rgba[..., :3] = [0.92, 0.90, 0.88]
    rgba[..., 3] = 1.0

    # Slightly oval iris (tall anime iris)
    ir = np.sqrt((nx / 0.82) ** 2 + (ny / 0.88) ** 2)
    iris_mask = ir <= 1.0

    # Vertical gradient in linear RGB: deep warm umber top -> honey amber mid -> bright gold bottom
    v_t = np.clip((ny + 0.88) / 1.76, 0.0, 1.0)
    top_col = np.array([0.07, 0.025, 0.005])
    mid_col = np.array([0.42, 0.19, 0.025])
    bot_col = np.array([0.92, 0.58, 0.10])

    upper = v_t < 0.48
    t1 = np.clip(v_t / 0.48, 0.0, 1.0)[..., None]
    t2 = np.clip((v_t - 0.48) / 0.52, 0.0, 1.0)[..., None]
    iris_col = np.where(
        upper[..., None],
        top_col * (1.0 - t1) + mid_col * t1,
        mid_col * (1.0 - t2) + bot_col * t2,
    )

    streak = 0.06 * np.sin(theta * 26.0) + 0.04 * np.cos(theta * 42.0)
    iris_col = np.clip(iris_col + streak[..., None], 0.0, 1.0)

    # Lower bright gold crescent
    crescent = np.exp(-((ny - 0.40) ** 2 / 0.032 + (nx ** 2) / 0.20))
    iris_col = np.clip(iris_col + crescent[..., None] * np.array([0.45, 0.30, 0.05]), 0.0, 1.0)

    # Dark limbal border
    ring = np.clip((ir - 0.78) / 0.22, 0.0, 1.0)
    iris_col = iris_col * (1.0 - 0.78 * ring[..., None])

    rgba[iris_mask, :3] = iris_col[iris_mask]

    # Rich dark pupil
    pupil_mask = ir <= 0.36
    rgba[pupil_mask, :3] = [0.025, 0.012, 0.006]

    # Crisp white anime catchlights (large upper-left + small lower-right)
    hl1 = ((nx + 0.28) ** 2 / 0.028 + (ny + 0.30) ** 2 / 0.024) <= 1.0
    hl2 = ((nx - 0.25) ** 2 / 0.009 + (ny - 0.28) ** 2 / 0.009) <= 1.0
    rgba[hl1 | hl2, :3] = [1.0, 0.99, 0.96]

    return create_image_from_rgba("Roxy_Eye_Iris", rgba)


def make_toast_screen_image() -> bpy.types.Image:
    size = 256
    grid = 16
    cell = size // grid
    rgba = np.zeros((size, size, 4), dtype=np.float32)
    rgba[..., :3] = [0.035, 0.020, 0.010]
    rgba[..., 3] = 1.0

    lit = np.zeros((grid, grid), dtype=bool)
    # Cute ^_^ / happy pixel eyes + blush + smile matching 1797551653926.png
    for r, c in [(4, 3), (4, 4), (5, 3), (5, 4), (5, 5), (6, 4)]:
        lit[r, c] = True
    for r, c in [(4, 11), (4, 12), (5, 10), (5, 11), (5, 12), (6, 11)]:
        lit[r, c] = True
    # Rosy pixel cheeks
    for r, c in [(7, 2), (7, 3), (7, 12), (7, 13)]:
        lit[r, c] = True
    # Happy open pixel smile
    for r, c in [(8, 6), (8, 9), (9, 6), (9, 7), (9, 8), (9, 9), (10, 7), (10, 8)]:
        lit[r, c] = True
    # Corner dots
    for r, c in [(2, 2), (2, 13), (13, 2), (13, 13)]:
        lit[r, c] = True

    for gy in range(grid):
        for gx in range(grid):
            y0, y1 = gy * cell + 2, (gy + 1) * cell - 2
            x0, x1 = gx * cell + 2, (gx + 1) * cell - 2
            if lit[gy, gx]:
                rgba[y0:y1, x0:x1, :3] = [1.0, 0.56, 0.08]
            else:
                rgba[y0:y1, x0:x1, :3] = [0.06, 0.035, 0.018]

    return create_image_from_rgba("Roxy_Toast_Screen", rgba)


def make_stocking_circuit_image() -> bpy.types.Image:
    w, h = 512, 512
    rgba = np.zeros((h, w, 4), dtype=np.float32)
    rgba[..., :3] = [0.018, 0.014, 0.012]
    rgba[..., 3] = 1.0

    glow = np.zeros((h, w), dtype=np.float32)
    glow[10:22, :] = 1.0
    glow[32:37, :] = 0.55

    def draw_seg(x0, y0, x1, y1, width=3.5, strength=1.0):
        yy, xx = np.mgrid[0:h, 0:w]
        vx, vy = x1 - x0, y1 - y0
        len2 = vx * vx + vy * vy + 1e-6
        t = np.clip(((xx - x0) * vx + (yy - y0) * vy) / len2, 0.0, 1.0)
        px = x0 + t * vx
        py = y0 + t * vy
        d = np.sqrt((xx - px) ** 2 + (yy - py) ** 2)
        mask = np.clip(1.0 - (d - width * 0.5) / 1.8, 0.0, 1.0) * strength
        np.maximum(glow, mask, out=glow)

    cx = 256
    draw_seg(cx - 32, 20, cx - 32, 95, 3.8, 0.95)
    draw_seg(cx - 32, 95, cx - 10, 125, 3.8, 0.95)
    draw_seg(cx - 10, 125, cx - 10, 260, 4.2, 1.0)
    draw_seg(cx - 10, 260, cx + 18, 295, 4.2, 1.0)
    draw_seg(cx + 18, 295, cx + 18, 445, 4.2, 1.0)
    draw_seg(cx + 18, 445, cx - 8, 480, 3.8, 0.9)
    draw_seg(cx + 28, 20, cx + 28, 70, 3.2, 0.85)
    draw_seg(cx + 28, 70, cx + 52, 96, 3.2, 0.85)
    draw_seg(cx + 52, 96, cx + 52, 165, 3.2, 0.85)
    draw_seg(cx - 10, 185, cx - 44, 220, 3.0, 0.85)
    draw_seg(cx - 44, 220, cx - 44, 345, 3.0, 0.85)

    orange = np.array([1.0, 0.36, 0.03], dtype=np.float32)
    rgba[..., :3] = rgba[..., :3] * (1.0 - glow[..., None]) + orange * glow[..., None]
    return create_image_from_rgba("Roxy_Stocking_Circuit", rgba)


def make_sleeve_text_image() -> bpy.types.Image:
    w, h = 1024, 256
    rgba = np.zeros((h, w, 4), dtype=np.float32)
    # Warm cream sleeve base matching jacket_cream
    rgba[..., :3] = [0.76, 0.62, 0.44]
    rgba[..., 3] = 1.0

    # Crisp glowing orange outer edge stripes
    rgba[16:34, :, :3] = [1.0, 0.42, 0.05]
    rgba[222:240, :, :3] = [1.0, 0.42, 0.05]

    GLYPHS = {
        "N": [((0, 1), (0, 0)), ((0, 0), (1, 1)), ((1, 1), (1, 0))],
        "E": [((1, 0), (0, 0)), ((0, 0), (0, 1)), ((0, 0.5), (0.8, 0.5)), ((0, 1), (1, 1))],
        "O": [((0.15, 0), (0.85, 0)), ((0.85, 0), (1, 0.2)), ((1, 0.2), (1, 0.8)), ((1, 0.8), (0.85, 1)),
              ((0.85, 1), (0.15, 1)), ((0.15, 1), (0, 0.8)), ((0, 0.8), (0, 0.2)), ((0, 0.2), (0.15, 0))],
        "P": [((0, 1), (0, 0)), ((0, 0), (0.8, 0)), ((0.8, 0), (1, 0.15)), ((1, 0.15), (1, 0.38)),
              ((1, 0.38), (0.8, 0.52)), ((0.8, 0.52), (0, 0.52))],
        "A": [((0, 1), (0.5, 0)), ((0.5, 0), (1, 1)), ((0.2, 0.62), (0.8, 0.62))],
        "T": [((0, 0), (1, 0)), ((0.5, 0), (0.5, 1))],
        "I": [((0.2, 0), (0.8, 0)), ((0.5, 0), (0.5, 1)), ((0.2, 1), (0.8, 1))],
        "S": [((0.9, 0.1), (0.75, 0)), ((0.75, 0), (0.2, 0)), ((0.2, 0), (0, 0.18)), ((0, 0.18), (0, 0.35)),
              ((0, 0.35), (0.2, 0.48)), ((0.2, 0.48), (0.8, 0.52)), ((0.8, 0.52), (1, 0.68)),
              ((1, 0.68), (1, 0.85)), ((1, 0.85), (0.8, 1)), ((0.8, 1), (0.2, 1)), ((0.2, 1), (0, 0.88))],
        "R": [((0, 1), (0, 0)), ((0, 0), (0.8, 0)), ((0.8, 0), (1, 0.15)), ((1, 0.15), (1, 0.36)),
              ((1, 0.36), (0.8, 0.5)), ((0.8, 0.5), (0, 0.5)), ((0.45, 0.5), (1, 1))],
        " ": [],
    }

    text_mask = np.zeros((h, w), dtype=np.float32)
    yy, xx = np.mgrid[0:h, 0:w]

    def stroke(x0, y0, x1, y1, thickness=11.0):
        vx, vy = x1 - x0, y1 - y0
        len2 = vx * vx + vy * vy + 1e-6
        t = np.clip(((xx - x0) * vx + (yy - y0) * vy) / len2, 0.0, 1.0)
        px = x0 + t * vx
        py = y0 + t * vy
        d = np.sqrt((xx - px) ** 2 + (yy - py) ** 2)
        m = np.clip(1.0 - (d - thickness * 0.5) / 1.5, 0.0, 1.0)
        np.maximum(text_mask, m, out=text_mask)

    label = "NEO PATISSERIE"
    margin_x = 75.0
    step = (w - 2 * margin_x) / len(label)
    gw = step * 0.68
    gy0 = 64.0
    gh = 128.0
    for idx, ch in enumerate(label):
        gx0 = margin_x + idx * step + (step - gw) * 0.5
        for (ax, ay), (bx, by) in GLYPHS.get(ch, []):
            stroke(gx0 + ax * gw, gy0 + ay * gh, gx0 + bx * gw, gy0 + by * gh, thickness=11.0)

    rgba[..., :3] = rgba[..., :3] * (1.0 - text_mask[..., None]) + np.array([1.0, 0.98, 0.92]) * text_mask[..., None]
    return create_image_from_rgba("Roxy_Sleeve_Text", rgba)


# ---------------------------------------------------------------------------
# Material Helpers (Calibrated Linear sRGB Palette)
# ---------------------------------------------------------------------------

def make_principled_mat(
    name: str,
    base_color,
    roughness: float = 0.5,
    metallic: float = 0.0,
    emission_color=None,
    emission_strength: float = 0.0,
    subsurface_weight: float = 0.0,
    specular: float = 0.30,
):
    mat = bpy.data.materials.new(name=name)
    mat.use_nodes = True
    nt = mat.node_tree
    bsdf = nt.nodes.get("Principled BSDF")
    bsdf.inputs["Base Color"].default_value = (*base_color, 1.0)
    bsdf.inputs["Roughness"].default_value = roughness
    bsdf.inputs["Metallic"].default_value = metallic
    if "Specular IOR Level" in bsdf.inputs:
        bsdf.inputs["Specular IOR Level"].default_value = specular
    if "Subsurface Weight" in bsdf.inputs and subsurface_weight > 0.0:
        bsdf.inputs["Subsurface Weight"].default_value = subsurface_weight
        if "Subsurface Scale" in bsdf.inputs:
            bsdf.inputs["Subsurface Scale"].default_value = 0.008
        if "Subsurface Radius" in bsdf.inputs:
            bsdf.inputs["Subsurface Radius"].default_value = (1.0, 0.35, 0.20)
    if emission_color is not None and emission_strength > 0.0:
        bsdf.inputs["Emission Color"].default_value = (*emission_color, 1.0)
        bsdf.inputs["Emission Strength"].default_value = emission_strength
    return mat


def make_textured_mat(
    name: str,
    image: bpy.types.Image,
    roughness: float = 0.4,
    emission_strength: float = 0.0,
    emission_threshold_rgb: bool = False,
):
    mat = bpy.data.materials.new(name=name)
    mat.use_nodes = True
    nt = mat.node_tree
    bsdf = nt.nodes.get("Principled BSDF")
    bsdf.inputs["Roughness"].default_value = roughness

    tex = nt.nodes.new("ShaderNodeTexImage")
    tex.image = image
    tex.extension = "CLIP" if "Eye" in name or "Toast" in name else "REPEAT"
    nt.links.new(tex.outputs["Color"], bsdf.inputs["Base Color"])

    if emission_strength > 0.0:
        if emission_threshold_rgb:
            ramp = nt.nodes.new("ShaderNodeValToRGB")
            ramp.color_ramp.elements[0].position = 0.25
            ramp.color_ramp.elements[0].color = (0, 0, 0, 1)
            ramp.color_ramp.elements[1].position = 0.50
            ramp.color_ramp.elements[1].color = (1, 1, 1, 1)
            rgb2bw = nt.nodes.new("ShaderNodeRGBToBW")
            nt.links.new(tex.outputs["Color"], rgb2bw.inputs["Color"])
            nt.links.new(rgb2bw.outputs["Val"], ramp.inputs["Fac"])

            mul = nt.nodes.new("ShaderNodeMath")
            mul.operation = "MULTIPLY"
            mul.inputs[1].default_value = emission_strength
            nt.links.new(ramp.outputs["Color"], mul.inputs[0])
            nt.links.new(tex.outputs["Color"], bsdf.inputs["Emission Color"])
            nt.links.new(mul.outputs["Value"], bsdf.inputs["Emission Strength"])
        else:
            nt.links.new(tex.outputs["Color"], bsdf.inputs["Emission Color"])
            bsdf.inputs["Emission Strength"].default_value = emission_strength
    return mat


def build_materials():
    eye_img = make_eye_iris_image()
    toast_img = make_toast_screen_image()
    stocking_img = make_stocking_circuit_image()
    sleeve_img = make_sleeve_text_image()

    mats = {
        # Linear RGB calibrated colors for rich anime tone under AgX
        "skin": make_principled_mat("Mat_Skin", (0.90, 0.55, 0.38), roughness=0.55, subsurface_weight=0.06, specular=0.18),
        "blush": make_principled_mat("Mat_Blush", (0.88, 0.28, 0.24), roughness=0.70, specular=0.05),
        "hair": make_principled_mat("Mat_Hair", (0.56, 0.34, 0.14), roughness=0.42, specular=0.35),
        "hair_dark": make_principled_mat("Mat_HairDark", (0.30, 0.16, 0.06), roughness=0.45, specular=0.28),
        "lash": make_principled_mat("Mat_Lash", (0.02, 0.012, 0.008), roughness=0.5, specular=0.08),
        "mouth": make_principled_mat("Mat_Mouth", (0.42, 0.065, 0.075), roughness=0.45, specular=0.12),
        "mouth_dark": make_principled_mat("Mat_MouthDark", (0.20, 0.03, 0.03), roughness=0.55, specular=0.08),
        "teeth": make_principled_mat("Mat_Teeth", (0.95, 0.92, 0.88), roughness=0.35, specular=0.20),
        "eye": make_textured_mat("Mat_Eye", eye_img, roughness=0.15, emission_strength=0.14),
        "jacket_cream": make_principled_mat("Mat_JacketCream", (0.76, 0.62, 0.44), roughness=0.72, specular=0.14),
        "jacket_tan": make_principled_mat("Mat_JacketTan", (0.58, 0.30, 0.09), roughness=0.68, specular=0.18),
        "jacket_orange": make_principled_mat("Mat_JacketOrange", (0.80, 0.20, 0.015), roughness=0.64, specular=0.22),
        "sleeve_text": make_textured_mat("Mat_SleeveText", sleeve_img, roughness=0.60, emission_strength=0.85, emission_threshold_rgb=True),
        "dark_cloth": make_principled_mat("Mat_DarkCloth", (0.022, 0.018, 0.016), roughness=0.68, specular=0.16),
        "leather": make_principled_mat("Mat_Leather", (0.030, 0.025, 0.022), roughness=0.38, specular=0.38),
        "metal_gold": make_principled_mat("Mat_MetalGold", (0.92, 0.48, 0.08), roughness=0.22, metallic=0.88),
        "metal_dark": make_principled_mat("Mat_MetalDark", (0.12, 0.10, 0.09), roughness=0.30, metallic=0.82),
        "glow_orange": make_principled_mat(
            "Mat_GlowOrange", (1.0, 0.38, 0.04), roughness=0.22,
            emission_color=(1.0, 0.36, 0.03), emission_strength=4.5
        ),
        "glow_gold": make_principled_mat(
            "Mat_GlowGold", (1.0, 0.58, 0.08), roughness=0.18,
            emission_color=(1.0, 0.55, 0.07), emission_strength=5.2
        ),
        "toast_crust": make_principled_mat("Mat_ToastCrust", (0.34, 0.14, 0.03), roughness=0.75, specular=0.12),
        "toast_crumb": make_principled_mat("Mat_ToastCrumb", (0.76, 0.52, 0.25), roughness=0.80, specular=0.10),
        "toast_screen": make_textured_mat("Mat_ToastScreen", toast_img, roughness=0.20, emission_strength=3.8, emission_threshold_rgb=True),
        "baguette": make_principled_mat("Mat_Baguette", (0.58, 0.26, 0.06), roughness=0.64, specular=0.18),
        "baguette_score": make_principled_mat("Mat_BaguetteScore", (0.85, 0.54, 0.20), roughness=0.72, specular=0.12),
        "stocking": make_textured_mat("Mat_Stocking", stocking_img, roughness=0.48, emission_strength=4.2, emission_threshold_rgb=True),
        "shoe_sole": make_principled_mat(
            "Mat_ShoeSole", (0.92, 0.58, 0.15), roughness=0.35,
            emission_color=(1.0, 0.52, 0.08), emission_strength=0.42
        ),
        "shoe_white": make_principled_mat("Mat_ShoeWhite", (0.80, 0.68, 0.50), roughness=0.55, specular=0.22),
    }
    return mats


# ---------------------------------------------------------------------------
# Scene & Mesh Utilities
# ---------------------------------------------------------------------------

def ensure_collection(name: str, parent=None) -> bpy.types.Collection:
    col = bpy.data.collections.get(name)
    if col is None:
        col = bpy.data.collections.new(name)
        if parent is None:
            bpy.context.scene.collection.children.link(col)
        else:
            parent.children.link(col)
    return col


def link_obj(obj: bpy.types.Object, col: bpy.types.Collection):
    for c in list(obj.users_collection):
        c.objects.unlink(obj)
    col.objects.link(obj)


def finalize_mesh(
    name: str,
    bm: bmesh.types.BMesh,
    col: bpy.types.Collection,
    mat: bpy.types.Material,
    subsurf: int = 0,
    solidify: float = 0.0,
    smooth: bool = True,
    parent: bpy.types.Object = None,
) -> bpy.types.Object:
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    mesh = bpy.data.meshes.new(name)
    bm.to_mesh(mesh)
    bm.free()

    if smooth:
        for poly in mesh.polygons:
            poly.use_smooth = True

    obj = bpy.data.objects.new(name, mesh)
    link_obj(obj, col)
    if mat is not None:
        obj.data.materials.append(mat)

    if solidify != 0.0:
        mod = obj.modifiers.new("Solidify", "SOLIDIFY")
        mod.thickness = solidify
        mod.offset = 1.0 if solidify > 0 else -1.0
        mod.use_rim = True

    if subsurf > 0:
        sub = obj.modifiers.new("Subsurf", "SUBSURF")
        sub.levels = subsurf
        sub.render_levels = subsurf

    if parent is not None:
        obj.parent = parent
    return obj


def loft_rings(bm: bmesh.types.BMesh, rings, cap_start=True, cap_end=True, uv_v_list=None):
    n = len(rings[0])
    ring_verts = [[bm.verts.new(Vector(p)) for p in r] for r in rings]
    uv_layer = bm.loops.layers.uv.active
    for i in range(len(ring_verts) - 1):
        r0 = ring_verts[i]
        r1 = ring_verts[i + 1]
        v0 = uv_v_list[i] if uv_v_list else i / max(1, len(ring_verts) - 1)
        v1 = uv_v_list[i + 1] if uv_v_list else (i + 1) / max(1, len(ring_verts) - 1)
        for j in range(n):
            jn = (j + 1) % n
            f = bm.faces.new((r0[j], r0[jn], r1[jn], r1[j]))
            if uv_layer is not None:
                u0 = j / n
                u1 = (j + 1) / n
                f.loops[0][uv_layer].uv = (u0, v0)
                f.loops[1][uv_layer].uv = (u1, v0)
                f.loops[2][uv_layer].uv = (u1, v1)
                f.loops[3][uv_layer].uv = (u0, v1)

    if cap_start and len(ring_verts[0]) >= 3:
        c0 = bm.verts.new(sum((Vector(p) for p in rings[0]), Vector()) / n)
        for j in range(n):
            jn = (j + 1) % n
            bm.faces.new((c0, ring_verts[0][jn], ring_verts[0][j]))

    if cap_end and len(ring_verts[-1]) >= 3:
        c1 = bm.verts.new(sum((Vector(p) for p in rings[-1]), Vector()) / n)
        for j in range(n):
            jn = (j + 1) % n
            bm.faces.new((c1, ring_verts[-1][j], ring_verts[-1][jn]))

    return ring_verts


def loft_along_path(
    bm: bmesh.types.BMesh,
    pts,
    radii_a,
    radii_b=None,
    segments=12,
    cap_start=True,
    cap_end=True,
    up_hint=Vector((0, -1, 0)),
    flat_aspect=1.0,
):
    if radii_b is None:
        radii_b = [r * flat_aspect for r in radii_a]

    pts = [Vector(p) for p in pts]
    m = len(pts)
    tangents = []
    for i in range(m):
        if i == 0:
            t = (pts[1] - pts[0]).normalized()
        elif i == m - 1:
            t = (pts[-1] - pts[-2]).normalized()
        else:
            t = (pts[i + 1] - pts[i - 1]).normalized()
        if t.length < 1e-6:
            t = Vector((0, 0, 1))
        tangents.append(t)

    t0 = tangents[0]
    n0 = up_hint - t0 * up_hint.dot(t0)
    if n0.length < 1e-4:
        alt = Vector((1, 0, 0)) if abs(t0.x) < 0.8 else Vector((0, 0, 1))
        n0 = alt - t0 * alt.dot(t0)
    n0.normalize()
    b0 = t0.cross(n0).normalized()

    normals = [n0]
    binormals = [b0]
    for i in range(1, m):
        rot = tangents[i - 1].rotation_difference(tangents[i])
        ni = (rot @ normals[-1]).normalized()
        bi = tangents[i].cross(ni).normalized()
        normals.append(ni)
        binormals.append(bi)

    rings = []
    for i in range(m):
        ring = []
        ra = radii_a[i]
        rb = radii_b[i]
        for j in range(segments):
            ang = 2.0 * math.pi * j / segments
            offset = normals[i] * (math.cos(ang) * rb) + binormals[i] * (math.sin(ang) * ra)
            ring.append(pts[i] + offset)
        rings.append(ring)

    return loft_rings(bm, rings, cap_start=cap_start, cap_end=cap_end)


def make_tube_obj(
    name: str,
    pts,
    radii_a,
    radii_b=None,
    segments=12,
    cap_start=True,
    cap_end=True,
    col=None,
    mat=None,
    subsurf=1,
    parent=None,
    up_hint=Vector((0, -1, 0)),
):
    bm = bmesh.new()
    loft_along_path(
        bm, pts, radii_a, radii_b=radii_b, segments=segments,
        cap_start=cap_start, cap_end=cap_end, up_hint=up_hint,
    )
    return finalize_mesh(name, bm, col, mat, subsurf=subsurf, parent=parent)


def ell_ring(cx, cy, cz, rx, ry, n=24, back_bulge=0.0, front_flat=0.0, yaw=0.0):
    pts = []
    cyaw, syaw = math.cos(yaw), math.sin(yaw)
    for j in range(n):
        ang = 2.0 * math.pi * j / n
        lx = math.cos(ang) * rx
        ly = math.sin(ang) * ry
        if ly > 0:
            ly += back_bulge * (ly / max(ry, 1e-5))
        elif ly < 0 and front_flat > 0:
            ly *= (1.0 - front_flat * abs(math.sin(ang)))
        wx = cx + lx * cyaw - ly * syaw
        wy = cy + lx * syaw + ly * cyaw
        pts.append((wx, wy, cz))
    return pts


# ---------------------------------------------------------------------------
# Character Part Builders
# ---------------------------------------------------------------------------

def build_body_torso_and_head(col, mats, root):
    # --- Torso + Shorter Cute Neck ---
    torso_spec = [
        (0.750, 0.005, 0.088, 0.062, 0.008, 0.0),
        (0.785, 0.005, 0.108, 0.074, 0.016, 0.0),
        (0.830, 0.006, 0.114, 0.078, 0.018, 0.0),
        (0.880, 0.004, 0.090, 0.064, 0.006, 0.0),
        (0.940, 0.000, 0.078, 0.056, 0.004, 0.0),  # cute waist
        (0.995, -0.002, 0.091, 0.065, 0.004, 0.0),
        (1.060, -0.008, 0.103, 0.076, 0.006, 0.0),
        (1.105, -0.014, 0.105, 0.082, 0.006, 0.0),  # chest/bust
        (1.165, -0.004, 0.105, 0.066, 0.006, 0.0),
        (1.215, 0.002, 0.110, 0.058, 0.004, 0.0),   # shoulders
        (1.245, 0.003, 0.048, 0.042, 0.0, 0.0),
        (1.285, 0.001, 0.036, 0.036, 0.0, 0.0),
        (1.335, -0.002, 0.036, 0.036, 0.0, 0.0),
    ]
    bm = bmesh.new()
    rings = [ell_ring(0.0, cy, z, rx, ry, n=28, back_bulge=bb, front_flat=ff)
             for (z, cy, rx, ry, bb, ff) in torso_spec]
    loft_rings(bm, rings, cap_start=True, cap_end=True)
    finalize_mesh("Body_Torso", bm, col, mats["skin"], subsurf=2, parent=root)

    # --- Rounder, Cuter Anime Head ---
    head_spec = [
        (1.320, -0.040, 0.020, 0.018, 0.0, 0.0),    # chin tip
        (1.338, -0.028, 0.050, 0.048, 0.0, 0.0),    # jawline
        (1.370, -0.014, 0.078, 0.074, 0.008, 0.06), # cheeks/mouth
        (1.406, -0.004, 0.089, 0.085, 0.014, 0.10), # nose/lower eye plane
        (1.442, 0.000, 0.091, 0.088, 0.016, 0.10),  # eye line
        (1.478, 0.004, 0.088, 0.088, 0.015, 0.05),  # brow/forehead
        (1.514, 0.007, 0.078, 0.080, 0.012, 0.0),   # upper forehead
        (1.540, 0.008, 0.054, 0.056, 0.006, 0.0),   # crown
        (1.554, 0.008, 0.020, 0.022, 0.0, 0.0),     # apex
    ]
    bm_h = bmesh.new()
    h_rings = []
    n_h = 32
    for idx, (z, cy, rx, ry, bb, ff) in enumerate(head_spec):
        ring = ell_ring(0.0, cy, z, rx, ry, n=n_h, back_bulge=bb, front_flat=ff)
        if idx == 3:
            nose_i = (3 * n_h) // 4
            p = Vector(ring[nose_i])
            p.y -= 0.012
            p.z += 0.003
            ring[nose_i] = tuple(p)
            for k in (-1, 1):
                pk = Vector(ring[(nose_i + k) % n_h])
                pk.y -= 0.005
                ring[(nose_i + k) % n_h] = tuple(pk)
        h_rings.append(ring)
    loft_rings(bm_h, h_rings, cap_start=True, cap_end=True)
    head_obj = finalize_mesh("Body_Head", bm_h, col, mats["skin"], subsurf=2, parent=root)

    # --- Cute Ears ---
    for side, sname in ((1, "L"), (-1, "R")):
        bm_e = bmesh.new()
        bmesh.ops.create_icosphere(bm_e, subdivisions=2, radius=0.016)
        bmesh.ops.scale(bm_e, vec=(0.45, 0.85, 1.35), verts=bm_e.verts)
        ear = finalize_mesh(f"Body_Ear_{sname}", bm_e, col, mats["skin"], subsurf=1, parent=head_obj)
        ear.location = (side * 0.090, 0.006, 1.422)
        ear.rotation_euler = (0.08, side * 0.15, side * -0.22)

    # --- Larger Expressive Anime Eyes, Lashes, Brows, Blush ---
    for side, sname in ((1, "L"), (-1, "R")):
        bm_eye = bmesh.new()
        uv_layer = bm_eye.loops.layers.uv.new("UVMap")
        cols_e, rows_e = 10, 10
        ew, eh = 0.036, 0.038
        grid_v = []
        for r in range(rows_e + 1):
            v = r / rows_e
            row_v = []
            for c in range(cols_e + 1):
                u = c / cols_e
                lx = (u - 0.5) * ew
                lz = (v - 0.5) * eh
                ly = -0.0060 * (1.0 - (2 * (u - 0.5)) ** 2 * 0.7 - (2 * (v - 0.5)) ** 2 * 0.7)
                row_v.append(bm_eye.verts.new((lx, ly, lz)))
            grid_v.append(row_v)
        for r in range(rows_e):
            for c in range(cols_e):
                f = bm_eye.faces.new((grid_v[r][c], grid_v[r][c + 1], grid_v[r + 1][c + 1], grid_v[r + 1][c]))
                u0, u1 = c / cols_e, (c + 1) / cols_e
                v0, v1 = r / rows_e, (r + 1) / rows_e
                f.loops[0][uv_layer].uv = (u0, v0)
                f.loops[1][uv_layer].uv = (u1, v0)
                f.loops[2][uv_layer].uv = (u1, v1)
                f.loops[3][uv_layer].uv = (u0, v1)

        eye_obj = finalize_mesh(f"Face_Eye_{sname}", bm_eye, col, mats["eye"], subsurf=1, parent=head_obj)
        eye_obj.location = (side * 0.035, -0.077, 1.425)
        eye_obj.rotation_euler = (0.04, 0.0, side * 0.24)

        # Bold crisp upper eyelash curving nicely over the eye
        lash_pts = [
            Vector((side * 0.017, -0.085, 1.430)),
            Vector((side * 0.026, -0.084, 1.444)),
            Vector((side * 0.040, -0.080, 1.445)),
            Vector((side * 0.054, -0.072, 1.435)),
            Vector((side * 0.060, -0.068, 1.438)),
        ]
        if side < 0:
            lash_pts = list(reversed(lash_pts))
        make_tube_obj(
            f"Face_LashUpper_{sname}", lash_pts,
            [0.0018, 0.0032, 0.0035, 0.0028, 0.0012],
            segments=8, col=col, mat=mats["lash"], subsurf=1, parent=head_obj
        )

        # Subtle lower lash
        low_pts = [
            Vector((side * 0.024, -0.084, 1.409)),
            Vector((side * 0.037, -0.081, 1.406)),
            Vector((side * 0.050, -0.074, 1.411)),
        ]
        make_tube_obj(
            f"Face_LashLower_{sname}", low_pts,
            [0.0009, 0.0013, 0.0009],
            segments=6, col=col, mat=mats["lash"], subsurf=1, parent=head_obj
        )

        # Eyebrow
        brow_pts = [
            Vector((side * 0.018, -0.084, 1.460)),
            Vector((side * 0.035, -0.081, 1.465)),
            Vector((side * 0.054, -0.071, 1.458)),
        ]
        make_tube_obj(
            f"Face_Brow_{sname}", brow_pts,
            [0.0015, 0.0020, 0.0012],
            segments=8, col=col, mat=mats["hair_dark"], subsurf=1, parent=head_obj
        )

        # Warm pink cheek blush flush on surface
        bm_bl = bmesh.new()
        bmesh.ops.create_icosphere(bm_bl, subdivisions=2, radius=0.013)
        bmesh.ops.scale(bm_bl, vec=(1.35, 0.20, 0.65), verts=bm_bl.verts)
        blush = finalize_mesh(f"Face_Blush_{sname}", bm_bl, col, mats["blush"], subsurf=1, parent=head_obj)
        blush.location = (side * 0.050, -0.074, 1.394)
        blush.rotation_euler = (0.0, 0.0, side * 0.42)

    # --- Open Happy Anime Smile Mouth (proud of front surface y=-0.082..-0.086!) ---
    bm_m = bmesh.new()
    m_pts_2d = [
        (-0.015, 0.005), (0.000, 0.006), (0.015, 0.005),
        (0.013, -0.007), (0.006, -0.014), (0.000, -0.015),
        (-0.006, -0.014), (-0.013, -0.007),
    ]
    mv_f = [bm_m.verts.new((px, -0.0842 + 0.003 * (abs(px) / 0.015), 1.367 + pz)) for (px, pz) in m_pts_2d]
    mv_b = [bm_m.verts.new((px * 0.85, -0.079, 1.367 + pz * 0.85)) for (px, pz) in m_pts_2d]
    f_front = bm_m.faces.new(mv_f)
    f_front.material_index = 0
    for k in range(len(m_pts_2d)):
        kn = (k + 1) % len(m_pts_2d)
        f = bm_m.faces.new((mv_f[k], mv_f[kn], mv_b[kn], mv_b[k]))
        f.material_index = 1
    m_obj = finalize_mesh("Face_Mouth_Open", bm_m, col, mats["mouth"], subsurf=1, parent=head_obj)
    m_obj.data.materials.append(mats["mouth_dark"])

    # Upper teeth crescent inside open smile
    teeth_pts = [
        Vector((-0.010, -0.0844, 1.3705)),
        Vector((0.0, -0.0856, 1.371)),
        Vector((0.010, -0.0844, 1.3705)),
    ]
    make_tube_obj("Face_Teeth", teeth_pts, [0.0014, 0.0018, 0.0014], segments=6, col=col, mat=mats["teeth"], subsurf=0, parent=head_obj)

    # Crisp dark upper lip smile outline
    lip_pts = [
        Vector((-0.016, -0.0820, 1.372)),
        Vector((-0.008, -0.0850, 1.372)),
        Vector((0.0, -0.0858, 1.3725)),
        Vector((0.008, -0.0850, 1.372)),
        Vector((0.016, -0.0820, 1.372)),
    ]
    make_tube_obj("Face_Mouth_Outline", lip_pts, [0.0010, 0.0015, 0.0016, 0.0015, 0.0010], segments=6, col=col, mat=mats["lash"], subsurf=1, parent=head_obj)
    return head_obj


def build_legs_and_stockings(col, mats, root):
    for side, sname in ((1, "L"), (-1, "R")):
        leg_spec = [
            (0.115, side * 0.088, 0.008, 0.026, 0.028),
            (0.165, side * 0.087, 0.008, 0.026, 0.028),
            (0.235, side * 0.086, 0.010, 0.034, 0.036),
            (0.320, side * 0.085, 0.015, 0.042, 0.045),
            (0.425, side * 0.084, 0.002, 0.037, 0.040),
            (0.515, side * 0.083, 0.000, 0.048, 0.050),
            (0.605, side * 0.082, 0.002, 0.055, 0.057),
            (0.690, side * 0.080, 0.004, 0.060, 0.062),
            (0.785, side * 0.072, 0.005, 0.062, 0.064),
        ]
        bm_leg = bmesh.new()
        rings = [ell_ring(cx, cy, z, rx, ry, n=24) for (z, cx, cy, rx, ry) in leg_spec]
        loft_rings(bm_leg, rings, cap_start=True, cap_end=True)
        finalize_mesh(f"Body_Leg_{sname}", bm_leg, col, mats["skin"], subsurf=2, parent=root)

        stock_spec = [
            (0.118, side * 0.088, 0.008, 0.0285, 0.0305),
            (0.165, side * 0.087, 0.008, 0.0285, 0.0305),
            (0.235, side * 0.086, 0.010, 0.0365, 0.0385),
            (0.320, side * 0.085, 0.015, 0.0445, 0.0475),
            (0.425, side * 0.084, 0.002, 0.0395, 0.0425),
            (0.515, side * 0.083, 0.000, 0.0505, 0.0525),
            (0.595, side * 0.082, 0.002, 0.0570, 0.0590),
            (0.608, side * 0.082, 0.002, 0.0575, 0.0595),
            (0.610, side * 0.082, 0.002, 0.0550, 0.0570),
        ]
        bm_st = bmesh.new()
        bm_st.loops.layers.uv.new("UVMap")
        n_st = 28
        st_rings = []
        v_coords = [0.0, 0.10, 0.24, 0.42, 0.62, 0.80, 0.94, 0.985, 1.0]
        for (z, cx, cy, rx, ry) in stock_spec:
            ring = []
            for j in range(n_st):
                ang = 2.0 * math.pi * j / n_st + (math.pi if side > 0 else 0.0)
                ring.append((cx + math.cos(ang) * rx, cy + math.sin(ang) * ry, z))
            st_rings.append(ring)
        loft_rings(bm_st, st_rings, cap_start=False, cap_end=False, uv_v_list=v_coords)
        finalize_mesh(f"Cloth_Stocking_{sname}", bm_st, col, mats["stocking"], subsurf=1, parent=root)


def build_arms_and_gloves(col, mats, root):
    for side, sname in ((1, "L"), (-1, "R")):
        S = Vector((side * 0.118, 0.002, 1.195))
        E = Vector((side * 0.205, 0.020, 1.030))
        W = Vector((side * 0.280, -0.018, 0.875))

        arm_pts = [S, S.lerp(E, 0.5), E, E.lerp(W, 0.5), W]
        arm_rad = [0.036, 0.032, 0.028, 0.025, 0.021]
        make_tube_obj(
            f"Body_Arm_{sname}", arm_pts, arm_rad,
            segments=14, col=col, mat=mats["skin"], subsurf=1, parent=root
        )

        arm_dir = (W - E).normalized()
        palm_in = Vector((-side * 0.92, -0.35, 0.15)).normalized()
        palm_in = (palm_in - arm_dir * palm_in.dot(arm_dir)).normalized()
        palm_fwd = arm_dir.cross(palm_in).normalized()
        if palm_fwd.y > 0:
            palm_fwd = -palm_fwd

        def hand_pos(along, across, thick):
            return W + arm_dir * along + palm_fwd * across + palm_in * thick

        bm_palm = bmesh.new()
        palm_rings = []
        for t, w_half, th_half in [(0.00, 0.020, 0.012), (0.024, 0.026, 0.011), (0.056, 0.027, 0.010), (0.072, 0.023, 0.008)]:
            ring = [hand_pos(t, math.cos(2 * math.pi * j / 14) * w_half, math.sin(2 * math.pi * j / 14) * th_half) for j in range(14)]
            palm_rings.append(ring)
        loft_rings(bm_palm, palm_rings, cap_start=True, cap_end=True)
        finalize_mesh(f"Body_HandPalm_{sname}", bm_palm, col, mats["skin"], subsurf=1, parent=root)

        finger_specs = [
            ("Index", +0.018, 0.055, 0.0062),
            ("Middle", +0.006, 0.060, 0.0063),
            ("Ring", -0.006, 0.055, 0.0060),
            ("Pinky", -0.018, 0.044, 0.0052),
        ]
        for fname, across_off, flen, frad in finger_specs:
            p0 = hand_pos(0.068, across_off, 0.0)
            p1 = p0 + arm_dir * (flen * 0.42) + palm_in * (flen * 0.08)
            p2 = p1 + arm_dir * (flen * 0.35) + palm_in * (flen * 0.22)
            p3 = p2 + arm_dir * (flen * 0.23) + palm_in * (flen * 0.24)
            make_tube_obj(
                f"Body_Finger_{fname}_{sname}", [p0, p1, p2, p3],
                [frad, frad * 0.9, frad * 0.8, frad * 0.55],
                segments=8, col=col, mat=mats["skin"], subsurf=1, parent=root
            )
            gp1 = p0 + arm_dir * (flen * 0.42) + palm_in * (flen * 0.08)
            make_tube_obj(
                f"Cloth_GloveFinger_{fname}_{sname}", [p0, p0.lerp(gp1, 0.55), gp1],
                [frad + 0.0018, frad + 0.0017, frad + 0.0015],
                segments=8, cap_start=False, cap_end=False,
                col=col, mat=mats["dark_cloth"], subsurf=0, parent=root
            )

        tp0 = hand_pos(0.022, +0.024, 0.004)
        tp1 = tp0 + arm_dir * 0.024 + palm_fwd * 0.018 + palm_in * 0.010
        tp2 = tp1 + arm_dir * 0.020 + palm_fwd * 0.008 + palm_in * 0.012
        make_tube_obj(
            f"Body_Thumb_{sname}", [tp0, tp1, tp2],
            [0.0072, 0.0065, 0.0048],
            segments=8, col=col, mat=mats["skin"], subsurf=1, parent=root
        )
        make_tube_obj(
            f"Cloth_GloveThumb_{sname}", [tp0, tp0.lerp(tp1, 0.75)],
            [0.0088, 0.0082],
            segments=8, cap_start=False, cap_end=False,
            col=col, mat=mats["dark_cloth"], subsurf=0, parent=root
        )

        bm_gl = bmesh.new()
        gl_rings = []
        for t, w_half, th_half in [(-0.018, 0.0225, 0.015), (0.005, 0.0235, 0.0145), (0.032, 0.0285, 0.0135), (0.068, 0.0280, 0.0120)]:
            ring = [hand_pos(t, math.cos(2 * math.pi * j / 14) * w_half, math.sin(2 * math.pi * j / 14) * th_half) for j in range(14)]
            gl_rings.append(ring)
        loft_rings(bm_gl, gl_rings, cap_start=False, cap_end=False)
        finalize_mesh(f"Cloth_GlovePalm_{sname}", bm_gl, col, mats["dark_cloth"], subsurf=1, parent=root)

        bm_gc = bmesh.new()
        gc_rings = []
        for t, w_half, th_half in [(-0.024, 0.0235, 0.016), (-0.014, 0.0238, 0.0162)]:
            ring = [hand_pos(t, math.cos(2 * math.pi * j / 14) * w_half, math.sin(2 * math.pi * j / 14) * th_half) for j in range(14)]
            gc_rings.append(ring)
        loft_rings(bm_gc, gc_rings, cap_start=False, cap_end=False)
        finalize_mesh(f"Cloth_GloveCuff_{sname}", bm_gc, col, mats["jacket_orange"], subsurf=1, parent=root)

        bm_gb = bmesh.new()
        bmesh.ops.create_cube(bm_gb, size=1.0)
        bmesh.ops.scale(bm_gb, vec=(0.003, 0.012, 0.012), verts=bm_gb.verts)
        gb = finalize_mesh(f"Cloth_GloveBadge_{sname}", bm_gb, col, mats["glow_orange"], subsurf=0, parent=root)
        gb.location = hand_pos(0.018, 0.0, -0.015)


def build_clothes(col, mats, root):
    # --- 1. Inner Black Crop Top with Keyhole Cutout ---
    crop_spec = [
        (0.962, -0.001, 0.088, 0.062, 0.004),
        (0.995, -0.003, 0.095, 0.069, 0.004),
        (1.060, -0.009, 0.107, 0.079, 0.006),
        (1.110, -0.015, 0.109, 0.085, 0.006),
        (1.170, -0.005, 0.108, 0.069, 0.006),
        (1.225, 0.002, 0.092, 0.056, 0.004),
    ]
    bm_top = bmesh.new()
    top_rings = [ell_ring(0.0, cy, z, rx, ry, n=28, back_bulge=bb) for (z, cy, rx, ry, bb) in crop_spec]
    loft_rings(bm_top, top_rings, cap_start=False, cap_end=False)
    to_del = [
        f for f in bm_top.faces
        if f.calc_center_median().y < -0.03 and abs(f.calc_center_median().x) < 0.036
        and 1.125 < f.calc_center_median().z < 1.205
    ]
    if to_del:
        bmesh.ops.delete(bm_top, geom=to_del, context="FACES")
    finalize_mesh("Cloth_CropTop", bm_top, col, mats["dark_cloth"], subsurf=1, solidify=0.0025, parent=root)

    # Fitted neck choker hugging neck cleanly
    choker_bm = bmesh.new()
    c_rings = [ell_ring(0.0, 0.002, z, 0.0385, 0.0385, n=24) for z in (1.235, 1.265)]
    loft_rings(choker_bm, c_rings, cap_start=False, cap_end=False)
    finalize_mesh("Cloth_Choker", choker_bm, col, mats["dark_cloth"], subsurf=1, solidify=0.002, parent=root)

    hem_pts = [
        (math.cos(2 * math.pi * j / 28) * 0.091, -0.001 + math.sin(2 * math.pi * j / 28) * 0.065, 0.968)
        for j in range(28)
    ]
    hem_pts.append(hem_pts[0])
    make_tube_obj("Cloth_CropTop_GlowLine", hem_pts, [0.0022] * len(hem_pts), segments=6, col=col, mat=mats["glow_orange"], subsurf=0, parent=root)

    # --- 2. Continuous Watertight Open Bomber Jacket Body (Zero Horizontal Seam Gaps!) ---
    j_spec = [
        # (z, cy, rx, ry, gap_deg, mat_idx) -> 0=cream, 1=tan, 2=orange rib
        (0.985, -0.001, 0.106, 0.078, 22, 2),
        (1.014, -0.002, 0.118, 0.088, 22, 0),
        (1.060, -0.006, 0.128, 0.096, 26, 0),
        (1.120, -0.008, 0.134, 0.102, 30, 1),
        (1.175, -0.002, 0.136, 0.090, 34, 1),
        (1.235, 0.004, 0.124, 0.072, 42, 1),
    ]
    n_arc = 28
    bm_j = bmesh.new()
    rings_j = []
    for (z, cy, rx, ry, gap_deg, _) in j_spec:
        gap = math.radians(gap_deg)
        start_a = -math.pi * 0.5 + gap
        end_a = 1.5 * math.pi - gap
        ring = []
        for j in range(n_arc + 1):
            a = start_a + (end_a - start_a) * (j / n_arc)
            ring.append((math.cos(a) * rx, cy + math.sin(a) * ry, z))
        rings_j.append(ring)

    rv = [[bm_j.verts.new(p) for p in r] for r in rings_j]
    for i in range(len(rv) - 1):
        mat_idx = j_spec[i][5]
        for j in range(n_arc):
            f = bm_j.faces.new((rv[i][j], rv[i][j + 1], rv[i + 1][j + 1], rv[i + 1][j]))
            f.material_index = mat_idx

    j_obj = finalize_mesh("Cloth_Jacket_Body", bm_j, col, mats["jacket_cream"], subsurf=1, solidify=0.008, parent=root)
    j_obj.data.materials.append(mats["jacket_tan"])
    j_obj.data.materials.append(mats["jacket_orange"])

    # Front zipper track, pockets, drawstrings
    for side, sname in ((1, "L"), (-1, "R")):
        zip_pts = [
            Vector((side * 0.044, -0.078, 0.990)),
            Vector((side * 0.056, -0.086, 1.060)),
            Vector((side * 0.068, -0.088, 1.125)),
            Vector((side * 0.072, -0.074, 1.185)),
            Vector((side * 0.070, -0.052, 1.235)),
        ]
        make_tube_obj(f"Cloth_Jacket_Zipper_{sname}", zip_pts, [0.0042] * 5, segments=8, col=col, mat=mats["metal_dark"], subsurf=0, parent=root)

        pkt_pts = [
            Vector((side * 0.078, -0.082, 1.032)),
            Vector((side * 0.108, -0.062, 1.072)),
        ]
        make_tube_obj(f"Cloth_Jacket_Pocket_{sname}", pkt_pts, [0.0055, 0.0055], segments=8, col=col, mat=mats["jacket_orange"], subsurf=0, parent=root)

        ds_pts = [
            Vector((side * 0.058, -0.062, 1.225)),
            Vector((side * 0.066, -0.095, 1.155)),
            Vector((side * 0.068, -0.092, 1.080)),
        ]
        make_tube_obj(f"Cloth_Jacket_Drawstring_{sname}", ds_pts, [0.0032, 0.0030, 0.0036], segments=8, col=col, mat=mats["jacket_cream"], subsurf=1, parent=root)

    # --- 3. Puffy Blouson Sleeves + Orange Cuffs + Readable "NEO PATISSERIE" + Shoulder Patches ---
    for side, sname in ((1, "L"), (-1, "R")):
        S = Vector((side * 0.115, 0.002, 1.195))
        E = Vector((side * 0.205, 0.020, 1.030))
        W = Vector((side * 0.280, -0.018, 0.875))

        # Upper tan sleeve cap blending into shoulder yoke
        u_pts = [S + Vector((-side * 0.015, 0, 0.01)), S, S.lerp(E, 0.18), S.lerp(E, 0.37)]
        u_rad = [0.058, 0.064, 0.067, 0.064]
        make_tube_obj(f"Cloth_SleeveUpper_{sname}", u_pts, u_rad, segments=18, col=col, mat=mats["jacket_tan"], subsurf=1, parent=root)

        # Lower cream blouson sleeve
        l_pts = [S.lerp(E, 0.34), S.lerp(E, 0.65), E, E.lerp(W, 0.48), E.lerp(W, 0.86), E.lerp(W, 0.94)]
        l_rad = [0.063, 0.064, 0.064, 0.068, 0.056, 0.036]
        make_tube_obj(f"Cloth_SleeveLower_{sname}", l_pts, l_rad, segments=18, col=col, mat=mats["jacket_cream"], subsurf=1, parent=root)

        # Orange ribbed cuff
        c_pts = [E.lerp(W, 0.88), W, W + (W - E).normalized() * 0.014]
        c_rad = [0.039, 0.036, 0.030]
        make_tube_obj(f"Cloth_SleeveCuff_{sname}", c_pts, c_rad, segments=16, col=col, mat=mats["jacket_orange"], subsurf=1, parent=root)

        # Glowing orange sleeve ring at tan/cream seam
        seam_center = S.lerp(E, 0.35)
        seam_dir = (E - S).normalized()
        n_v = Vector((0, -1, 0))
        n_v = (n_v - seam_dir * n_v.dot(seam_dir)).normalized()
        b_v = seam_dir.cross(n_v).normalized()
        ring_pts = [seam_center + (n_v * math.cos(2 * math.pi * k / 20) + b_v * math.sin(2 * math.pi * k / 20)) * 0.065 for k in range(21)]
        make_tube_obj(f"Cloth_SleeveGlowRing_{sname}", ring_pts, [0.003] * 21, segments=6, col=col, mat=mats["glow_orange"], subsurf=0, parent=root)

        # Square shoulder patch on outer upper arm
        arm_dir_u = (E - S).normalized()
        out_u = Vector((side, 0, 0))
        out_u = (out_u - arm_dir_u * out_u.dot(arm_dir_u)).normalized()
        fwd_u = arm_dir_u.cross(out_u).normalized()
        bm_sp = bmesh.new()
        bmesh.ops.create_cube(bm_sp, size=1.0)
        bmesh.ops.scale(bm_sp, vec=(0.006, 0.032, 0.032), verts=bm_sp.verts)
        sp = finalize_mesh(f"Cloth_ShoulderPatch_{sname}", bm_sp, col, mats["dark_cloth"], subsurf=0, parent=root)
        sp.location = S.lerp(E, 0.22) + out_u * 0.066
        sp.rotation_euler = Matrix((out_u, fwd_u, -arm_dir_u)).transposed().to_euler()

        # Outer sleeve graphic strip mapped to "NEO PATISSERIE" (oriented right-side-up & non-mirrored!)
        arm_dir_l = (W - E).normalized()
        out_l = Vector((side, 0, 0))
        out_l = (out_l - arm_dir_l * out_l.dot(arm_dir_l)).normalized()
        fwd_l = arm_dir_l.cross(out_l).normalized()
        if fwd_l.y > 0:
            fwd_l = -fwd_l

        p_top = S.lerp(E, 0.42)
        p_bot = E.lerp(W, 0.80)
        bm_txt = bmesh.new()
        uv_t = bm_txt.loops.layers.uv.new("UVMap")
        steps_u, steps_v = 10, 4
        strip_grid = []
        for rv in range(steps_v + 1):
            ang = (rv / steps_v - 0.5) * 0.68
            row = []
            for cu in range(steps_u + 1):
                t = cu / steps_u
                center_p = p_top.lerp(p_bot, t)
                r_sleeve = 0.0685 + 0.004 * math.sin(t * math.pi) - 0.007 * (t ** 2)
                radial = out_l * math.cos(ang) + fwd_l * math.sin(ang)
                row.append(bm_txt.verts.new(center_p + radial * r_sleeve))
            strip_grid.append(row)
        for rv in range(steps_v):
            for cu in range(steps_u):
                f = bm_txt.faces.new((strip_grid[rv][cu], strip_grid[rv][cu + 1], strip_grid[rv + 1][cu + 1], strip_grid[rv + 1][cu]))
                u0, u1 = cu / steps_u, (cu + 1) / steps_u
                v0, v1 = rv / steps_v, (rv + 1) / steps_v
                # Flip V on +X so "NEO PATISSERIE" reads upright & non-mirrored on both outer sleeves
                if side > 0:
                    v0, v1 = 1.0 - v0, 1.0 - v1
                f.loops[0][uv_t].uv = (u0, v0)
                f.loops[1][uv_t].uv = (u1, v0)
                f.loops[2][uv_t].uv = (u1, v1)
                f.loops[3][uv_t].uv = (u0, v1)
        finalize_mesh(f"Cloth_SleeveGraphic_{sname}", bm_txt, col, mats["sleeve_text"], subsurf=1, parent=root)

    # --- 4. Connected Draped Hood on Back Collar ---
    bm_hood = bmesh.new()
    hood_rings = []
    n_hd = 20
    hood_profile = [
        (0.025, 1.242, 0.088, 0.042, 0.008),
        (0.062, 1.225, 0.118, 0.052, 0.014),
        (0.095, 1.185, 0.128, 0.054, 0.018),
        (0.082, 1.138, 0.112, 0.040, 0.012),
    ]
    for (yc, zc, wx, dy, zt) in hood_profile:
        ring = []
        for j in range(n_hd + 1):
            a = -0.10 * math.pi + 1.20 * math.pi * (j / n_hd)
            ring.append((math.cos(a) * wx, yc + math.sin(a) * dy, zc + math.sin(a) * zt))
        hood_rings.append(ring)
    rv = [[bm_hood.verts.new(p) for p in r] for r in hood_rings]
    for i in range(len(rv) - 1):
        for j in range(n_hd):
            bm_hood.faces.new((rv[i][j], rv[i][j + 1], rv[i + 1][j + 1], rv[i + 1][j]))
    finalize_mesh("Cloth_Jacket_Hood", bm_hood, col, mats["jacket_cream"], subsurf=1, solidify=0.009, parent=root)

    # --- 5. Pleated Skirt with Glowing Orange Hem Band ---
    bm_sk = bmesh.new()
    n_pleats = 20
    pts_per_pleat = 4
    n_sk = n_pleats * pts_per_pleat
    sk_levels = [
        (0.862, 0.098, 0.003),
        (0.820, 0.118, 0.008),
        (0.765, 0.145, 0.014),
        (0.710, 0.168, 0.018),
        (0.688, 0.178, 0.019),
        (0.668, 0.186, 0.020),
    ]
    sk_rings = []
    for (z, rb, amp) in sk_levels:
        ring = []
        for p in range(n_pleats):
            for k in range(pts_per_pleat):
                ang = 2.0 * math.pi * (p * pts_per_pleat + k) / n_sk
                wave = (1.0 if k in (0, 1) else -1.0) * amp
                r_x = (rb + wave) * 1.10
                r_y = (rb + wave) * 0.88
                ring.append((math.cos(ang) * r_x, 0.005 + math.sin(ang) * r_y, z))
        sk_rings.append(ring)

    rv_sk = [[bm_sk.verts.new(p) for p in r] for r in sk_rings]
    for i in range(len(rv_sk) - 1):
        for j in range(n_sk):
            jn = (j + 1) % n_sk
            f = bm_sk.faces.new((rv_sk[i][j], rv_sk[i][jn], rv_sk[i + 1][jn], rv_sk[i + 1][j]))
            f.material_index = 1 if i == 4 else 0

    sk_obj = finalize_mesh("Cloth_Skirt", bm_sk, col, mats["dark_cloth"], subsurf=1, solidify=0.0035, parent=root)
    sk_obj.data.materials.append(mats["glow_orange"])

    bm_sd = bmesh.new()
    bmesh.ops.create_cube(bm_sd, size=1.0)
    bmesh.ops.scale(bm_sd, vec=(0.011, 0.004, 0.011), verts=bm_sd.verts)
    sd = finalize_mesh("Cloth_Skirt_Badge", bm_sd, col, mats["glow_gold"], subsurf=0, parent=root)
    sd.location = (0.085, -0.145, 0.725)
    sd.rotation_euler = (-0.28, 0.785, 0.45)

    # --- 6. Waist Belt + True 3-Loop Pretzel Buckle ---
    bm_belt = bmesh.new()
    b_rings = [ell_ring(0.0, 0.004, z, 0.104, 0.078, n=32) for z in (0.854, 0.890)]
    loft_rings(bm_belt, b_rings, cap_start=False, cap_end=False)
    finalize_mesh("Prop_Belt", bm_belt, col, mats["leather"], subsurf=1, solidify=0.005, parent=root)

    # Authentic pretzel knot curve on belt front
    pretzel_pts = []
    # Outer heart loop + crossed pretzel arms
    for k in range(60):
        t = (k / 59.0) * 2.0 * math.pi
        # Classic pretzel Lissajous-heart shape
        px = 0.016 * math.sin(t) + 0.007 * math.sin(2.0 * t)
        pz = 0.012 * math.cos(t) - 0.004 * math.cos(3.0 * t)
        py = -0.081 - 0.002 * math.sin(t)
        pretzel_pts.append(Vector((px, py, 0.872 + pz)))
    make_tube_obj("Prop_PretzelBuckle", pretzel_pts, [0.0026] * len(pretzel_pts), segments=8, cap_start=False, cap_end=False, col=col, mat=mats["metal_gold"], subsurf=1, parent=root)
    # Center pretzel twist bar
    make_tube_obj(
        "Prop_PretzelCrossA",
        [Vector((-0.012, -0.083, 0.878)), Vector((0.012, -0.083, 0.866))],
        [0.0022, 0.0022], segments=6, col=col, mat=mats["metal_gold"], subsurf=0, parent=root
    )
    make_tube_obj(
        "Prop_PretzelCrossB",
        [Vector((0.012, -0.083, 0.878)), Vector((-0.012, -0.083, 0.866))],
        [0.0022, 0.0022], segments=6, col=col, mat=mats["metal_gold"], subsurf=0, parent=root
    )


def build_props_and_accessories(col, mats, root):
    # --- 1. Crossbody Strap & Toast Bag (pushed outside chest y=-0.106..0.112 so zero clipping!) ---
    strap_pts = [
        Vector((0.082, -0.030, 1.238)),
        Vector((0.062, -0.085, 1.180)),
        Vector((0.012, -0.110, 1.105)),
        Vector((-0.052, -0.105, 1.015)),
        Vector((-0.108, -0.095, 0.925)),
        Vector((-0.155, -0.068, 0.835)),
        Vector((-0.184, -0.050, 0.782)),
    ]
    strap_back = [
        Vector((0.082, -0.030, 1.238)),
        Vector((0.082, 0.055, 1.248)),
        Vector((0.048, 0.120, 1.140)),
        Vector((-0.020, 0.122, 1.015)),
        Vector((-0.095, 0.095, 0.895)),
        Vector((-0.165, 0.028, 0.815)),
        Vector((-0.180, -0.025, 0.788)),
    ]
    make_tube_obj("Prop_ToastStrap_Front", strap_pts, [0.012] * len(strap_pts), radii_b=[0.003] * len(strap_pts), segments=8, col=col, mat=mats["leather"], subsurf=1, parent=root)
    make_tube_obj("Prop_ToastStrap_Back", strap_back, [0.012] * len(strap_back), radii_b=[0.003] * len(strap_back), segments=8, col=col, mat=mats["leather"], subsurf=1, parent=root)

    bm_cl = bmesh.new()
    bmesh.ops.create_cube(bm_cl, size=1.0)
    bmesh.ops.scale(bm_cl, vec=(0.024, 0.008, 0.026), verts=bm_cl.verts)
    cl = finalize_mesh("Prop_StrapClasp", bm_cl, col, mats["metal_gold"], subsurf=0, parent=root)
    cl.location = (0.052, -0.096, 1.168)
    cl.rotation_euler = (-0.25, 0.45, -0.15)

    # Toast bag body on right hip (-X), oriented forward-outward so cute pixel face is clearly visible!
    bm_toast = bmesh.new()
    toast_2d = [
        (-0.048, -0.062), (0.048, -0.062),
        (0.054, -0.010), (0.058, 0.025),
        (0.052, 0.052), (0.028, 0.065),
        (0.000, 0.056), (-0.028, 0.065),
        (-0.052, 0.052), (-0.058, 0.025),
        (-0.054, -0.010),
    ]
    front_v = [bm_toast.verts.new((px, -0.024, pz)) for (px, pz) in toast_2d]
    back_v = [bm_toast.verts.new((px, +0.024, pz)) for (px, pz) in toast_2d]
    n_t = len(toast_2d)
    for k in range(n_t):
        kn = (k + 1) % n_t
        f = bm_toast.faces.new((front_v[k], front_v[kn], back_v[kn], back_v[k]))
        f.material_index = 0
    ff = bm_toast.faces.new(front_v)
    ff.material_index = 1
    fb = bm_toast.faces.new(list(reversed(back_v)))
    fb.material_index = 1
    bmesh.ops.bevel(bm_toast, geom=bm_toast.edges[:], offset=0.004, segments=2, affect="EDGES")

    toast_obj = finalize_mesh("Prop_ToastBag", bm_toast, col, mats["toast_crust"], subsurf=0, parent=root)
    toast_obj.data.materials.append(mats["toast_crumb"])
    toast_obj.location = (-0.188, -0.052, 0.720)
    toast_obj.rotation_euler = (0.06, -0.06, -0.55)

    # Glowing pixel screen quad cleanly proud of front beveled crumb face (y = -0.0295)
    bm_scr = bmesh.new()
    uv_s = bm_scr.loops.layers.uv.new("UVMap")
    s_half = 0.036
    sv = [
        bm_scr.verts.new((-s_half, -0.0295, -s_half - 0.005)),
        bm_scr.verts.new((+s_half, -0.0295, -s_half - 0.005)),
        bm_scr.verts.new((+s_half, -0.0295, +s_half - 0.005)),
        bm_scr.verts.new((-s_half, -0.0295, +s_half - 0.005)),
    ]
    sf = bm_scr.faces.new(sv)
    sf.loops[0][uv_s].uv = (0, 0)
    sf.loops[1][uv_s].uv = (1, 0)
    sf.loops[2][uv_s].uv = (1, 1)
    sf.loops[3][uv_s].uv = (0, 1)
    finalize_mesh("Prop_ToastScreen", bm_scr, col, mats["toast_screen"], subsurf=0, solidify=0.003, parent=toast_obj)

    # --- 2. Left-Hip Baguette Holster & Baguette (+X) ---
    holster_parent = bpy.data.objects.new("Prop_BaguetteHolster_Root", None)
    link_obj(holster_parent, col)
    holster_parent.parent = root
    holster_parent.location = (0.185, 0.010, 0.680)
    holster_parent.rotation_euler = (-0.22, 0.12, 0.08)

    bm_hol = bmesh.new()
    hol_spec = [
        (-0.120, 0.016, 0.018),
        (-0.105, 0.030, 0.034),
        (-0.040, 0.034, 0.039),
        (0.060, 0.036, 0.041),
        (0.105, 0.037, 0.042),
    ]
    h_rings = [ell_ring(0.0, 0.0, lz, rx, ry, n=20) for (lz, rx, ry) in hol_spec]
    loft_rings(bm_hol, h_rings, cap_start=True, cap_end=False)
    finalize_mesh("Prop_BaguetteHolster", bm_hol, col, mats["leather"], subsurf=1, solidify=0.004, parent=holster_parent)

    rim_pts = [(math.cos(2 * math.pi * k / 20) * 0.040, math.sin(2 * math.pi * k / 20) * 0.045, 0.105) for k in range(21)]
    make_tube_obj("Prop_Holster_GlowRim", rim_pts, [0.0025] * 21, segments=6, col=col, mat=mats["glow_orange"], subsurf=0, parent=holster_parent)
    make_tube_obj(
        "Prop_Holster_GlowLine",
        [Vector((0.038, 0.0, -0.095)), Vector((0.040, 0.0, 0.102))],
        [0.0024, 0.0024], segments=6, col=col, mat=mats["glow_orange"], subsurf=0, parent=holster_parent
    )

    bm_hw = bmesh.new()
    hw_rings = [ell_ring(0.0, 0.0, lz, 0.041, 0.046, n=20) for lz in (-0.015, 0.025)]
    loft_rings(bm_hw, hw_rings, cap_start=False, cap_end=False)
    finalize_mesh("Prop_Holster_StrapBand", bm_hw, col, mats["dark_cloth"], subsurf=1, solidify=0.003, parent=holster_parent)

    bm_hb = bmesh.new()
    bmesh.ops.create_icosphere(bm_hb, subdivisions=2, radius=0.012)
    bmesh.ops.scale(bm_hb, vec=(0.35, 1.0, 1.25), verts=bm_hb.verts)
    hb = finalize_mesh("Prop_Holster_Badge", bm_hb, col, mats["metal_gold"], subsurf=0, parent=holster_parent)
    hb.location = (0.044, 0.0, 0.005)

    make_tube_obj(
        "Prop_Holster_HangerA",
        [Vector((0.112, -0.018, 0.870)), Vector((0.172, -0.025, 0.775))],
        [0.007, 0.007], radii_b=[0.002, 0.002], segments=6, col=col, mat=mats["leather"], subsurf=0, parent=root
    )
    make_tube_obj(
        "Prop_Holster_HangerB",
        [Vector((0.110, 0.032, 0.870)), Vector((0.168, 0.040, 0.775))],
        [0.007, 0.007], radii_b=[0.002, 0.002], segments=6, col=col, mat=mats["leather"], subsurf=0, parent=root
    )

    bm_bag = bmesh.new()
    bag_spec = [
        (-0.020, 0.028, 0.031),
        (0.060, 0.032, 0.035),
        (0.140, 0.032, 0.035),
        (0.200, 0.027, 0.029),
        (0.235, 0.015, 0.016),
        (0.248, 0.004, 0.005),
    ]
    b_rings = [ell_ring(0.0, 0.0, lz, rx, ry, n=20) for (lz, rx, ry) in bag_spec]
    loft_rings(bm_bag, b_rings, cap_start=True, cap_end=True)
    finalize_mesh("Prop_Baguette", bm_bag, col, mats["baguette"], subsurf=2, parent=holster_parent)

    for sz in (0.125, 0.165, 0.202):
        slash_pts = [
            Vector((0.024, -0.020, sz - 0.012)),
            Vector((0.032, 0.002, sz)),
            Vector((0.024, +0.020, sz + 0.012)),
        ]
        make_tube_obj(f"Prop_Baguette_Slash_{sz:.3f}", slash_pts, [0.003, 0.005, 0.003], segments=6, col=col, mat=mats["baguette_score"], subsurf=1, parent=holster_parent)

    # --- 3. Two Pairs of Headphones (Head + Visible Front-Collar Neck Pair) ---
    def build_headphones(prefix, center_head, radius_arc, tilt_x, cup_r, cup_d, is_neck=False):
        hp_root = bpy.data.objects.new(prefix, None)
        link_obj(hp_root, col)
        hp_root.parent = root
        hp_root.location = center_head
        hp_root.rotation_euler = (tilt_x, 0.0, 0.0)

        band_pts = []
        for k in range(25):
            if is_neck:
                ang = -0.22 * math.pi + 1.44 * math.pi * (k / 24)
                band_pts.append(Vector((math.cos(ang) * radius_arc, math.sin(ang) * radius_arc, -0.006 * math.sin(ang))))
            else:
                a = math.pi * k / 24
                band_pts.append(Vector((math.cos(a) * radius_arc, 0.0, math.sin(a) * (radius_arc * 1.15))))
        make_tube_obj(f"{prefix}_Band", band_pts, [0.008] * len(band_pts), radii_b=[0.014] * len(band_pts), segments=10, col=col, mat=mats["dark_cloth"], subsurf=1, parent=hp_root)

        for side, sname in ((1, "L"), (-1, "R")):
            if is_neck:
                cup_pos = Vector((side * 0.056, -0.068, -0.015))
                cup_rot = (0.35, side * 1.12, side * -0.35)
            else:
                cup_pos = Vector((side * (radius_arc + 0.006), 0.0, 0.008))
                cup_rot = (0.0, math.pi * 0.5 * side, 0.0)

            bm_cup = bmesh.new()
            bmesh.ops.create_cone(bm_cup, cap_ends=True, cap_tris=False, segments=24, radius1=cup_r, radius2=cup_r * 0.85, depth=cup_d)
            bmesh.ops.bevel(bm_cup, geom=bm_cup.edges[:], offset=0.003, segments=2, affect="EDGES")
            cup_obj = finalize_mesh(f"{prefix}_Cup_{sname}", bm_cup, col, mats["dark_cloth"], subsurf=1, parent=hp_root)
            cup_obj.location = cup_pos
            cup_obj.rotation_euler = cup_rot

            bm_gr = bmesh.new()
            n_g = 24
            r_in, r_out = cup_r * 0.58, cup_r * 0.72
            gr_v_in = [bm_gr.verts.new((math.cos(2 * math.pi * j / n_g) * r_in, math.sin(2 * math.pi * j / n_g) * r_in, cup_d * 0.51)) for j in range(n_g)]
            gr_v_out = [bm_gr.verts.new((math.cos(2 * math.pi * j / n_g) * r_out, math.sin(2 * math.pi * j / n_g) * r_out, cup_d * 0.51)) for j in range(n_g)]
            for j in range(n_g):
                jn = (j + 1) % n_g
                bm_gr.faces.new((gr_v_in[j], gr_v_out[j], gr_v_out[jn], gr_v_in[jn]))
            finalize_mesh(f"{prefix}_GlowRing_{sname}", bm_gr, col, mats["glow_orange"], subsurf=0, solidify=0.002, parent=cup_obj)

            bm_em = bmesh.new()
            bmesh.ops.create_icosphere(bm_em, subdivisions=2, radius=cup_r * 0.28)
            bmesh.ops.scale(bm_em, vec=(0.75, 1.15, 0.25), verts=bm_em.verts)
            em_obj = finalize_mesh(f"{prefix}_Emblem_{sname}", bm_em, col, mats["glow_gold"], subsurf=0, parent=cup_obj)
            em_obj.location = (0, 0, cup_d * 0.51)

    build_headphones("Prop_Headphones_Head", (0.0, 0.002, 1.438), 0.102, -0.04, cup_r=0.036, cup_d=0.026, is_neck=False)
    build_headphones("Prop_Headphones_Neck", (0.0, -0.008, 1.242), 0.072, 0.28, cup_r=0.033, cup_d=0.024, is_neck=True)

    # --- 4. Floating Glowing Crown & Laurel Branches ---
    crown_root = bpy.data.objects.new("Prop_Crown_Root", None)
    link_obj(crown_root, col)
    crown_root.parent = root
    crown_root.location = (0.0, -0.004, 1.605)

    c_base = [(math.cos(2 * math.pi * k / 24) * 0.036, math.sin(2 * math.pi * k / 24) * 0.028, 0.0) for k in range(25)]
    make_tube_obj("Prop_Crown_Base", c_base, [0.0022] * 25, segments=8, col=col, mat=mats["glow_gold"], subsurf=0, parent=crown_root)

    peak_pts = []
    n_peaks = 5
    for k in range(n_peaks * 2 + 1):
        a = 2.0 * math.pi * k / (n_peaks * 2)
        ang = a - math.pi * 0.5
        is_peak = (k % 2 == 0)
        rx = 0.041 if is_peak else 0.036
        ry = 0.032 if is_peak else 0.028
        pz = (0.056 if k == 0 else 0.044) if is_peak else 0.006
        peak_pts.append(Vector((math.cos(ang) * rx, math.sin(ang) * ry, pz)))
        if is_peak and k < n_peaks * 2:
            bm_gem = bmesh.new()
            bmesh.ops.create_icosphere(bm_gem, subdivisions=2, radius=0.0045)
            gem = finalize_mesh(f"Prop_Crown_Gem_{k}", bm_gem, col, mats["glow_gold"], subsurf=0, parent=crown_root)
            gem.location = Vector((math.cos(ang) * rx, math.sin(ang) * ry, pz + 0.004))
    make_tube_obj("Prop_Crown_Peaks", peak_pts, [0.0020] * len(peak_pts), segments=8, col=col, mat=mats["glow_gold"], subsurf=0, parent=crown_root)

    for side, sname in ((1, "L"), (-1, "R")):
        stem_pts = [
            Vector((side * 0.052, 0.002, -0.042)),
            Vector((side * 0.072, 0.000, -0.005)),
            Vector((side * 0.076, 0.000, 0.038)),
            Vector((side * 0.062, 0.000, 0.074)),
        ]
        make_tube_obj(f"Prop_LaurelStem_{sname}", stem_pts, [0.0018, 0.0016, 0.0014, 0.0010], segments=6, col=col, mat=mats["glow_gold"], subsurf=1, parent=crown_root)

        for idx in range(6):
            t = (idx + 0.5) / 6.0
            base_p = stem_pts[0].lerp(stem_pts[3], t) + Vector((side * 0.012 * math.sin(t * math.pi), 0.0, 0.0))
            for leaf_dir in (-1, 1):
                bm_lf = bmesh.new()
                bmesh.ops.create_icosphere(bm_lf, subdivisions=1, radius=0.011)
                bmesh.ops.scale(bm_lf, vec=(0.45, 0.16, 1.35), verts=bm_lf.verts)
                lf = finalize_mesh(f"Prop_LaurelLeaf_{sname}_{idx}_{leaf_dir}", bm_lf, col, mats["glow_gold"], subsurf=1, parent=crown_root)
                lf.location = base_p + Vector((side * leaf_dir * 0.010, 0.0, 0.008))
                lf.rotation_euler = (0.0, side * (-0.35 + leaf_dir * 0.52), 0.0)


def build_sneakers(col, mats, root):
    for side, sname in ((1, "L"), (-1, "R")):
        shoe_root = bpy.data.objects.new(f"Prop_Sneaker_{sname}", None)
        link_obj(shoe_root, col)
        shoe_root.parent = root
        shoe_root.location = (side * 0.088, 0.008, 0.0)
        shoe_root.rotation_euler = (0.0, 0.0, side * 0.08)

        # Chunky sneaker sole (z = 0.0 .. 0.044)
        bm_sole = bmesh.new()
        sole_spec = [
            (0.000, -0.032, 0.046, 0.098, 0.006),
            (0.018, -0.032, 0.050, 0.103, 0.007),
            (0.034, -0.032, 0.049, 0.100, 0.005),
            (0.045, -0.030, 0.046, 0.096, 0.002),
        ]
        s_rings = []
        n_s = 24
        for (z, cy, rx, ry, lift) in sole_spec:
            ring = []
            for j in range(n_s):
                ang = 2.0 * math.pi * j / n_s
                lx = math.cos(ang) * rx
                ly = cy + math.sin(ang) * ry
                if ly > 0.01:
                    lx *= 0.80
                z_l = z + (lift * max(0.0, (-ly - 0.06) / 0.07))
                ring.append((lx, ly, z_l))
            s_rings.append(ring)
        loft_rings(bm_sole, s_rings, cap_start=True, cap_end=True)
        finalize_mesh(f"Prop_SneakerSole_{sname}", bm_sole, col, mats["shoe_sole"], subsurf=1, parent=shoe_root)

        # Cream/Tan chunky sneaker upper body (z = 0.040 .. 0.152)
        bm_up = bmesh.new()
        up_spec = [
            (0.040, -0.030, 0.045, 0.094),
            (0.072, -0.025, 0.042, 0.088),
            (0.100, -0.008, 0.040, 0.064),
            (0.128, 0.002, 0.038, 0.046),
            (0.150, 0.004, 0.036, 0.040),
        ]
        u_rings = []
        for (z, cy, rx, ry) in up_spec:
            ring = []
            for j in range(n_s):
                ang = 2.0 * math.pi * j / n_s
                lx = math.cos(ang) * rx
                ly = cy + math.sin(ang) * ry
                if ly > 0.01:
                    lx *= 0.84
                ring.append((lx, ly, z))
            u_rings.append(ring)
        loft_rings(bm_up, u_rings, cap_start=True, cap_end=True)
        finalize_mesh(f"Prop_SneakerUpper_{sname}", bm_up, col, mats["shoe_white"], subsurf=1, parent=shoe_root)

        # Wide velcro ankle strap across front collar
        strap_pts = [
            Vector((-0.041, 0.010, 0.122)),
            Vector((-0.040, -0.030, 0.122)),
            Vector((0.0, -0.050, 0.122)),
            Vector((+0.040, -0.030, 0.122)),
            Vector((+0.041, 0.010, 0.122)),
        ]
        make_tube_obj(f"Prop_SneakerStrap_{sname}", strap_pts, [0.007] * 5, radii_b=[0.012] * 5, segments=8, col=col, mat=mats["jacket_tan"], subsurf=1, parent=shoe_root)

        # Crisscross shoelaces proud of forefoot upper
        for lz, ly_f, ly_b in [(0.082, -0.095, -0.072), (0.098, -0.074, -0.052)]:
            make_tube_obj(
                f"Prop_SneakerLaceA_{sname}_{lz:.3f}",
                [Vector((-0.022, ly_f, lz - 0.004)), Vector((0.022, ly_b, lz + 0.004))],
                [0.0028, 0.0028], segments=6, col=col, mat=mats["shoe_white"], subsurf=0, parent=shoe_root
            )
            make_tube_obj(
                f"Prop_SneakerLaceB_{sname}_{lz:.3f}",
                [Vector((0.022, ly_f, lz - 0.004)), Vector((-0.022, ly_b, lz + 0.004))],
                [0.0028, 0.0028], segments=6, col=col, mat=mats["shoe_white"], subsurf=0, parent=shoe_root
            )

        # Tan side quarter overlays
        for os_x in (-1, 1):
            bm_ov = bmesh.new()
            bmesh.ops.create_icosphere(bm_ov, subdivisions=2, radius=0.028)
            bmesh.ops.scale(bm_ov, vec=(0.24, 1.55, 0.92), verts=bm_ov.verts)
            ov = finalize_mesh(f"Prop_SneakerSidePatch_{sname}_{os_x}", bm_ov, col, mats["jacket_tan"], subsurf=1, parent=shoe_root)
            ov.location = (os_x * 0.040, 0.006, 0.070)


def build_hair(col, mats, head_obj):
    # --- 1. Complete Full Back-Covering Scalp Hair Cap (no bare neck cutout!) ---
    bm_cap = bmesh.new()
    cap_spec = [
        (1.305, 0.032, 0.068, 0.058),  # nape locks covering back of skull cleanly
        (1.355, 0.022, 0.084, 0.076),
        (1.415, 0.015, 0.094, 0.088),
        (1.465, 0.012, 0.095, 0.092),
        (1.512, 0.009, 0.085, 0.088),
        (1.546, 0.008, 0.060, 0.064),
        (1.564, 0.008, 0.024, 0.026),
    ]
    cap_rings = []
    n_c = 28
    for (z, cy, rx, ry) in cap_spec:
        gap = math.radians(66) if z < 1.49 else math.radians(32 if z < 1.53 else 10)
        start_a = -math.pi * 0.5 + gap
        end_a = 1.5 * math.pi - gap
        ring = [(math.cos(start_a + (end_a - start_a) * (j / (n_c - 1))) * rx,
                 cy + math.sin(start_a + (end_a - start_a) * (j / (n_c - 1))) * ry, z)
                for j in range(n_c)]
        cap_rings.append(ring)

    rv = [[bm_cap.verts.new(p) for p in r] for r in cap_rings]
    for i in range(len(rv) - 1):
        for j in range(n_c - 1):
            bm_cap.faces.new((rv[i][j], rv[i][j + 1], rv[i + 1][j + 1], rv[i + 1][j]))
    # Close crown apex seamlessly so top back has zero pinch/hole
    apex_v = bm_cap.verts.new((0.0, 0.008, 1.568))
    top_r = rv[-1]
    for j in range(n_c - 1):
        bm_cap.faces.new((top_r[j], top_r[j + 1], apex_v))
    finalize_mesh("Hair_Cap", bm_cap, col, mats["hair"], subsurf=1, solidify=0.007, parent=head_obj)

    # Tapered nape back hair strands covering lower skull smoothly
    for idx, x_off in enumerate((-0.055, -0.032, -0.010, 0.012, 0.035, 0.058)):
        nape_pts = [
            Vector((x_off, 0.072, 1.410)),
            Vector((x_off * 1.05, 0.082, 1.350)),
            Vector((x_off * 0.95, 0.068, 1.295)),
            Vector((x_off * 0.85, 0.052, 1.258)),
        ]
        make_tube_obj(
            f"Hair_Nape_{idx}", nape_pts,
            [0.012, 0.014, 0.010, 0.002], radii_b=[0.018, 0.020, 0.014, 0.0025],
            segments=8, col=col, mat=mats["hair"], subsurf=1, parent=head_obj
        )

    # --- 2. Lush Overlapping Ribbon Forehead Bangs (wider, flatter, tapered) ---
    bang_specs = [
        (0.000, 0.004, 0.010, 1.438, 0.014),
        (-0.020, -0.022, -0.016, 1.444, 0.016),
        (0.020, 0.022, 0.018, 1.445, 0.016),
        (-0.042, -0.048, -0.042, 1.438, 0.017),
        (0.042, 0.048, 0.042, 1.440, 0.017),
        (-0.065, -0.074, -0.068, 1.422, 0.018),
        (0.065, 0.074, 0.068, 1.422, 0.018),
    ]
    for idx, (xs, xm, xt, zt, w_b) in enumerate(bang_specs):
        pts = [
            Vector((xs * 0.65, -0.025, 1.560)),
            Vector((xs, -0.076, 1.528)),
            Vector((xm, -0.092, 1.482)),
            Vector((xt, -0.088, zt)),
        ]
        make_tube_obj(
            f"Hair_Bang_{idx}", pts,
            [w_b * 0.42, w_b * 0.50, w_b * 0.42, 0.0014],
            radii_b=[w_b * 1.15, w_b * 1.35, w_b * 1.10, 0.0020],
            segments=8, col=col, mat=mats["hair"], subsurf=1, parent=head_obj
        )

    # Two cute hair clips on left temple (+X)
    for k, cz in enumerate((1.454, 1.464)):
        bm_clip = bmesh.new()
        bmesh.ops.create_cube(bm_clip, size=1.0)
        bmesh.ops.scale(bm_clip, vec=(0.020, 0.004, 0.004), verts=bm_clip.verts)
        clip = finalize_mesh(f"Prop_HairClip_{k}", bm_clip, col, mats["jacket_tan"], subsurf=0, parent=head_obj)
        clip.location = (0.062, -0.072, cz)
        clip.rotation_euler = (0.0, 0.12, -0.58)

    # --- 3. Face-Framing Cheek Side Locks ---
    for side, sname in ((1, "L"), (-1, "R")):
        sl_pts = [
            Vector((side * 0.082, -0.046, 1.495)),
            Vector((side * 0.092, -0.048, 1.425)),
            Vector((side * 0.080, -0.056, 1.355)),
            Vector((side * 0.070, -0.044, 1.280)),
            Vector((side * 0.084, -0.026, 1.228)),
        ]
        make_tube_obj(
            f"Hair_SideLock_{sname}", sl_pts,
            [0.012, 0.013, 0.011, 0.007, 0.0016],
            radii_b=[0.016, 0.017, 0.014, 0.010, 0.0022],
            segments=10, col=col, mat=mats["hair"], subsurf=1, parent=head_obj
        )

        # --- 4. Puffy Segmented Orange Scrunchy ---
        sc_center = Vector((side * 0.098, 0.042, 1.512))
        sc_dir = Vector((side * 0.78, 0.45, 0.42)).normalized()
        u_sc = sc_dir.orthogonal().normalized()
        v_sc = sc_dir.cross(u_sc).normalized()
        for b in range(10):
            ang = 2.0 * math.pi * b / 10
            bm_sc = bmesh.new()
            bmesh.ops.create_icosphere(bm_sc, subdivisions=2, radius=0.0135)
            bead = finalize_mesh(f"Hair_Scrunchy_{sname}_{b}", bm_sc, col, mats["jacket_orange"], subsurf=0, parent=head_obj)
            bead.location = sc_center + (u_sc * math.cos(ang) + v_sc * math.sin(ang)) * 0.023

        # --- 5. Lush Wavy Twin-Tails (5 thick overlapping S-wave spiral locks per side!) ---
        strand_offsets = [
            (0.00, 0.00, 1.02, 0.030, 0.0),
            (side * 0.016, 0.012, 0.96, 0.025, 1.1),
            (-side * 0.014, 0.018, 0.90, 0.023, 2.3),
            (side * 0.008, -0.014, 0.85, 0.021, 3.6),
            (-side * 0.006, 0.026, 0.78, 0.019, 4.9),
        ]
        for s_idx, (ox, oy, len_scale, base_r, phase) in enumerate(strand_offsets):
            pts_t = []
            rads_a = []
            rads_b = []
            steps_t = 18
            for st in range(steps_t):
                t = st / (steps_t - 1)
                z_p = 1.515 - (0.44 * len_scale) * (t ** 1.05) + 0.028 * math.sin(t * math.pi)
                x_p = side * (0.098 + 0.125 * math.sin(t * math.pi * 0.65)) + ox + side * 0.028 * math.sin(t * 9.5 + phase) * (t ** 0.7)
                y_p = 0.042 + 0.058 * (t ** 0.9) + oy + 0.026 * math.cos(t * 9.5 + phase) * (t ** 0.7)
                pts_t.append(Vector((x_p, y_p, z_p)))

                envelope = math.sin(min(1.0, t * 2.2) * math.pi * 0.5) * (1.0 - t ** 1.65)
                r = max(0.0018, base_r * (0.48 + 0.85 * envelope) * (1.0 - 0.88 * (t ** 2.2)))
                rads_a.append(r)
                rads_b.append(r * 1.32)
            make_tube_obj(
                f"Hair_TwinTail_{sname}_{s_idx}", pts_t, rads_a, radii_b=rads_b,
                segments=10, col=col, mat=mats["hair"], subsurf=1, parent=head_obj
            )


# ---------------------------------------------------------------------------
# Studio Lighting, Cameras & Compositor Glow
# ---------------------------------------------------------------------------

def setup_studio(col_studio):
    scene = bpy.context.scene
    scene.render.engine = "BLENDER_EEVEE"
    scene.eevee.taa_render_samples = 48
    scene.render.resolution_x = 1200
    scene.render.resolution_y = 1600
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = "PNG"

    world = bpy.data.worlds.new("RoxyStudioWorld")
    scene.world = world
    world.use_nodes = True
    bg = world.node_tree.nodes.get("Background")
    bg.inputs["Color"].default_value = (0.045, 0.045, 0.055, 1.0)
    bg.inputs["Strength"].default_value = 0.55

    bm_fl = bmesh.new()
    bmesh.ops.create_cone(bm_fl, cap_ends=True, cap_tris=False, segments=48, radius1=0.65, radius2=0.65, depth=0.025)
    fl_mat = make_principled_mat("Mat_StudioFloor", (0.075, 0.075, 0.095), roughness=0.48, specular=0.22)
    fl = finalize_mesh("Studio_Pedestal", bm_fl, col_studio, fl_mat, subsurf=0)
    fl.location = (0.0, 0.0, -0.0125)

    def add_area_light(name, loc, target, energy, size, color=(1.0, 0.98, 0.95)):
        ld = bpy.data.lights.new(name, "AREA")
        ld.energy = energy
        ld.size = size
        ld.color = color
        lo = bpy.data.objects.new(name, ld)
        link_obj(lo, col_studio)
        lo.location = Vector(loc)
        lo.rotation_euler = (Vector(target) - lo.location).to_track_quat("-Z", "Y").to_euler()
        return lo

    # Calibrated balanced 3-point lighting so skin/hair tones stay rich & warm!
    add_area_light("Light_Key", (-1.5, -2.1, 2.0), (0.0, 0.0, 0.92), energy=135, size=2.0, color=(1.0, 0.97, 0.94))
    add_area_light("Light_Fill", (1.8, -1.7, 1.3), (0.0, 0.0, 0.88), energy=65, size=2.6, color=(0.90, 0.94, 1.0))
    add_area_light("Light_Rim", (0.3, 2.1, 1.8), (0.0, 0.0, 1.02), energy=160, size=1.8, color=(1.0, 0.82, 0.60))

    def add_cam(name, loc, target, lens=52.0):
        cd = bpy.data.cameras.new(name)
        cd.lens = lens
        co = bpy.data.objects.new(name, cd)
        link_obj(co, col_studio)
        co.location = Vector(loc)
        co.rotation_euler = (Vector(target) - co.location).to_track_quat("-Z", "Y").to_euler()
        return co

    cams = {
        "front": add_cam("Cam_Front", (0.0, -3.15, 0.90), (0.0, 0.0, 0.86), lens=52.0),
        "side": add_cam("Cam_Side", (3.05, -0.05, 0.90), (0.0, 0.0, 0.86), lens=52.0),
        "three_quarter": add_cam("Cam_3Q", (-1.85, -2.55, 1.05), (0.0, 0.0, 0.88), lens=52.0),
        "back": add_cam("Cam_Back", (0.0, 3.15, 0.90), (0.0, 0.0, 0.86), lens=52.0),
    }
    scene.camera = cams["front"]

    try:
        scene.use_nodes = True
        if scene.compositing_node_group is None:
            nt = bpy.data.node_groups.new("RoxyComp", "CompositorNodeTree")
            scene.compositing_node_group = nt
        else:
            nt = scene.compositing_node_group
        nt.nodes.clear()
        rl = nt.nodes.new("CompositorNodeRLayers")
        comp = nt.nodes.new("CompositorNodeComposite")
        glare = nt.nodes.new("CompositorNodeGlare")
        glare.glare_type = "FOG_GLOW"
        if hasattr(glare, "quality"):
            glare.quality = "HIGH"
        if hasattr(glare, "threshold"):
            glare.threshold = 1.2
        if hasattr(glare, "size"):
            glare.size = 7
        if hasattr(glare, "mix"):
            glare.mix = 0.0
        nt.links.new(rl.outputs["Image"], glare.inputs["Image"])
        nt.links.new(glare.outputs["Image"], comp.inputs["Image"])
    except Exception as exc:
        print("Compositor setup skipped:", exc)

    return cams


def clear_scene():
    bpy.ops.wm.read_factory_settings(use_empty=True)


def build_all():
    clear_scene()
    col_roxy = ensure_collection("Roxy")
    col_studio = ensure_collection("Studio")

    root = bpy.data.objects.new("Roxy_Root", None)
    link_obj(root, col_roxy)

    mats = build_materials()
    head_obj = build_body_torso_and_head(col_roxy, mats, root)
    build_legs_and_stockings(col_roxy, mats, root)
    build_sneakers(col_roxy, mats, root)
    build_arms_and_gloves(col_roxy, mats, root)
    build_clothes(col_roxy, mats, root)
    build_props_and_accessories(col_roxy, mats, root)
    build_hair(col_roxy, mats, head_obj)

    cams = setup_studio(col_studio)

    bpy.context.view_layer.update()
    bpy.ops.wm.save_as_mainfile(filepath=BLEND_PATH)

    scene = bpy.context.scene
    for key, cam in cams.items():
        scene.camera = cam
        scene.render.filepath = os.path.join(OUTPUT_DIR, f"preview_{key}.png")
        bpy.ops.render.render(write_still=True)

    scene.camera = cams["front"]
    bpy.ops.wm.save_as_mainfile(filepath=BLEND_PATH)

    layer_col = bpy.context.view_layer.layer_collection.children["Roxy"]
    bpy.context.view_layer.active_layer_collection = layer_col
    bpy.ops.export_scene.gltf(
        filepath=GLB_PATH,
        export_format="GLB",
        use_active_collection=True,
        export_apply=True,
        export_materials="EXPORT",
        export_texcoords=True,
        export_normals=True,
    )
    print("DONE:", BLEND_PATH, GLB_PATH)


build_all()
