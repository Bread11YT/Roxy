"""Export model-scrap-v2/Roxy.blend to a rigged, lightweight GLB for real-time 3D companion."""

from __future__ import annotations

import math
from pathlib import Path

import bmesh
import bpy
from mathutils import Vector

ROOT = Path(__file__).resolve().parent.parent
SRC_BLEND = ROOT / "model-scrap-v2" / "Roxy.blend"
OUT_GLB = ROOT / "assets" / "models" / "roxy_v2.glb"

U = 0.003

# Exact facial surface helper copied from model-scrap-v2/roxy.py for matching eyelids/mouths
_RAW_PROFILE = [
    (255, 30, 20, 45),
    (284, 99, 4, 96),
    (340, 128, 0, 123),
    (391, 128, 0, 128),
    (438, 119, 0, 127),
    (465, 112, 0, 125),
    (489, 99, -4, 114),
    (508, 81, -12, 99),
    (525, 56, -21, 86),
    (542, 24, -36, 65),
    (549, 9, -46, 48),
    (551, 1, -55, 20),
]


def _mix(a, b, f):
    return tuple(x * (1 - f) + y * f for x, y in zip(a, b))


def _interp(ps, z):
    for p, q in zip(ps, ps[1:]):
        if z <= q[0]:
            return _mix(p, q, max(0.0, (z - p[0]) / (q[0] - p[0])))
    return ps[-1]


_PROFILE = [
    tuple(
        sum(_interp(_RAW_PROFILE, z + j)[i] for j in range(-8, 9)) / 17.0 if i else z
        for i in range(4)
    )
    for z in range(255, 552)
]


def fy(x: float, z: float) -> float:
    idx = max(0, min(len(_PROFILE) - 1, round(z) - 255))
    _, w, y, d = _PROFILE[idx]
    return y - d * math.sqrt(max(0.0, 1.0 - (x / w) ** 2)) - 10.0 * math.exp(-((z - 460) / 9) ** 2 - (x / 8) ** 2)


def point(v: tuple[float, float, float]) -> Vector:
    return Vector((v[0], v[1], 2200.0 - v[2])) * U


def _make_mesh_obj(name: str, vs: list[Vector], fs: list[tuple[int, ...]], mat, coll) -> bpy.types.Object:
    d = bpy.data.meshes.new(name)
    d.from_pydata(vs, [], fs)
    bm = bmesh.new()
    bm.from_mesh(d)
    bmesh.ops.recalc_face_normals(bm, faces=list(bm.faces))
    bm.to_mesh(d)
    bm.free()
    d.materials.append(mat)
    for p in d.polygons:
        p.use_smooth = True
    o = bpy.data.objects.new(name, d)
    coll.objects.link(o)
    return o


def _make_tube_obj(name: str, pts: list[tuple[float, float, float, float]], w: float, mat, coll) -> bpy.types.Object:
    d = bpy.data.curves.new(name, "CURVE")
    d.dimensions = "3D"
    d.bevel_depth = w * U
    d.bevel_resolution = 2
    d.resolution_u = 5
    d.use_fill_caps = True
    s = d.splines.new("BEZIER")
    s.bezier_points.add(len(pts) - 1)
    for bp, (x, y, z, r) in zip(s.bezier_points, pts):
        bp.co = point((x, y, z))
        bp.handle_left_type = bp.handle_right_type = "AUTO"
        bp.radius = r
    d.materials.append(mat)
    o = bpy.data.objects.new(name, d)
    coll.objects.link(o)
    return o


def _build_eyelid_patch(side: int, skin_mat, ink_mat, coll) -> tuple[bpy.types.Object, bpy.types.Object]:
    """Create skin eyelid patch + bottom lash curve centered at top of eye for smooth vertical blink."""
    # Covers sclera generously from z=397 down to z=457, x=26..99
    xs = [side * (26 + (99 - 26) * j / 14.0) for j in range(15)]
    zs = [397 + (457 - 397) * i / 10.0 for i in range(11)]
    verts: list[Vector] = []
    for z in zs:
        for x in xs:
            verts.append(point((x, fy(x, z) - 9.2, z)))
    faces = []
    nx = len(xs)
    for i in range(len(zs) - 1):
        for j in range(nx - 1):
            a = i * nx + j
            faces.append((a, a + 1, a + nx + 1, a + nx))
    lid_name = f"EyelidPatch_{'L' if side < 0 else 'R'}"
    lid_obj = _make_mesh_obj(lid_name, verts, faces, skin_mat, coll)

    # Bottom lash line of the closed eyelid (curves slightly down in center for cute closed-eye look)
    lash_pts = []
    for j in range(7):
        u = j / 6.0
        x = side * (29 + (95 - 29) * u)
        z = 454.0 - 5.0 * math.sin(u * math.pi)
        r = 0.55 + 0.65 * math.sin(u * math.pi)
        lash_pts.append((x, fy(x, z) - 10.1, z, r))
    lash_name = f"EyelidLash_{'L' if side < 0 else 'R'}"
    lash_obj = _make_tube_obj(lash_name, lash_pts, 3.8, ink_mat, coll)
    return lid_obj, lash_obj


def _build_happy_eye(side: int, skin_mat, ink_mat, coll) -> tuple[bpy.types.Object, bpy.types.Object]:
    """Create skin cover + upbeat ^ ^ arc for happy mood."""
    xs = [side * (25 + (100 - 25) * j / 14.0) for j in range(15)]
    zs = [396 + (458 - 396) * i / 10.0 for i in range(11)]
    verts = [point((x, fy(x, z) - 9.3, z)) for z in zs for x in xs]
    nx = len(xs)
    faces = [
        (i * nx + j, i * nx + j + 1, (i + 1) * nx + j + 1, (i + 1) * nx + j)
        for i in range(len(zs) - 1)
        for j in range(nx - 1)
    ]
    cover = _make_mesh_obj(f"HappyCover_{'L' if side < 0 else 'R'}", verts, faces, skin_mat, coll)

    arc_pts = []
    for j in range(9):
        u = j / 8.0
        x = side * (30 + (94 - 30) * u)
        z = 432.0 - 20.0 * math.sin(u * math.pi) ** 0.85
        r = 0.45 + 0.85 * math.sin(u * math.pi)
        arc_pts.append((x, fy(x, z) - 10.3, z, r))
    arc = _make_tube_obj(f"HappyArc_{'L' if side < 0 else 'R'}", arc_pts, 4.4, ink_mat, coll)
    return cover, arc


def _build_closed_mouth(ink_mat, coll) -> bpy.types.Object:
    pts = []
    for j in range(9):
        u = j / 8.0
        x = -26.0 + 52.0 * u
        z = 493.0 + 6.5 * math.sin(u * math.pi)
        r = 0.35 + 0.65 * math.sin(u * math.pi)
        pts.append((x, fy(x, z) - 5.2, z, r))
    return _make_tube_obj("MouthClosed", pts, 2.1, ink_mat, coll)


def _create_pivot(name: str, world_loc: Vector, parent: bpy.types.Object | None, coll) -> bpy.types.Object:
    emp = bpy.data.objects.new(name, None)
    emp.empty_display_size = 0.1
    coll.objects.link(emp)
    if parent is not None:
        emp.parent = parent
        emp.matrix_parent_inverse.identity()
        emp.location = world_loc - parent.matrix_world.translation
    else:
        emp.location = world_loc
    bpy.context.view_layer.update()
    return emp


def _reparent_to_pivot_local(obj: bpy.types.Object, parent: bpy.types.Object) -> None:
    # Bake object's current world transform into mesh vertices, then shift into parent's local frame
    world_to_local = parent.matrix_world.inverted() @ obj.matrix_world
    obj.data.transform(world_to_local)
    obj.data.update()
    obj.parent = parent
    obj.matrix_parent_inverse.identity()
    obj.location = (0.0, 0.0, 0.0)
    obj.rotation_euler = (0.0, 0.0, 0.0)
    obj.scale = (1.0, 1.0, 1.0)


def _optimize_and_convert(obj: bpy.types.Object) -> None:
    if obj.type == "CURVE":
        obj.data.bevel_resolution = min(obj.data.bevel_resolution, 2)
        obj.data.resolution_u = min(obj.data.resolution_u, 4)
    elif obj.type == "FONT":
        obj.data.resolution_u = min(obj.data.resolution_u, 4)
    elif obj.type == "MESH":
        poly_count = len(obj.data.polygons)
        for mod in obj.modifiers:
            if mod.type == "SUBSURF":
                if obj.name.startswith(("Roxy", "Stocking")):
                    mod.levels = mod.render_levels = 0
                else:
                    target = 1 if poly_count < 1200 else 0
                    mod.levels = mod.render_levels = min(mod.render_levels, target)


def main() -> None:
    bpy.ops.wm.open_mainfile(filepath=str(SRC_BLEND))

    for cname in ("09  •  Display plinth", "10  •  Photo studio"):
        c = bpy.data.collections.get(cname)
        if c:
            for o in list(c.objects):
                bpy.data.objects.remove(o, do_unlink=True)

    portrait_coll = bpy.data.collections["01  •  Portrait"]
    skin_mat = bpy.data.materials["Peach porcelain"]
    ink_mat = bpy.data.materials["Espresso"]

    lid_l_patch, lid_l_lash = _build_eyelid_patch(-1, skin_mat, ink_mat, portrait_coll)
    lid_r_patch, lid_r_lash = _build_eyelid_patch(1, skin_mat, ink_mat, portrait_coll)
    hap_l_cov, hap_l_arc = _build_happy_eye(-1, skin_mat, ink_mat, portrait_coll)
    hap_r_cov, hap_r_arc = _build_happy_eye(1, skin_mat, ink_mat, portrait_coll)
    mouth_closed = _build_closed_mouth(ink_mat, portrait_coll)

    # Classify objects into semantic rigged groups
    neck_hp_names = {
        *(f"Driver.{i:03d}" for i in range(5, 10)),
        *(f"Driver.{i:03d}" for i in range(15, 20)),
        "Wheat.002", "Wheat.003", "Seed.001",
        "Wheat.006", "Wheat.007", "Seed.003",
    }
    pigtail_l_names = {f"Curl.{i:03d}" for i in range(11, 19)}
    pigtail_r_names = {f"Curl.{i:03d}" for i in range(30, 38)}
    iris_l_names = {"Amber", "Pupil", "Reflex", "Reflex.001", "Reflex.002", "Reflex.003", "Reflex.004"}
    iris_r_names = {"Amber.001", "Pupil.001", "Reflex.005", "Reflex.006", "Reflex.007", "Reflex.008", "Reflex.009"}
    mouth_open_names = {"Open smile", "Tongue", "Teeth", "Lip"}

    arm_left_names = {
        "Balloon sleeve",
        "Luminous tape",
        "Patch",
        "Trim",
        "Label",
        "Wheat.008",
        "Wheat.009",
        "Seed.004",
        "Knit cuff",
        *(f"Rib.{i:03d}" for i in range(25, 45)),
        "Signal",
        "Sleeve print • base",
        "N", "E", "O", "P", "A", "T", "I", "S", "S.001", "E.001", "R", "I.001", "E.002",
        "Thumb base",
        "Glove",
        *(f"Digit.{i:03d}" for i in range(5, 10)),
        *(f"Tip.{i:03d}" for i in range(5, 10)),
        *(f"Half glove.{i:03d}" for i in range(5, 10)),
        "Glove tag",
    }
    arm_right_names = {
        "Balloon sleeve.001",
        "Luminous tape.001",
        "Patch.001",
        "Trim.001",
        "Label.001",
        "Wheat.010",
        "Wheat.011",
        "Seed.005",
        "Knit cuff.001",
        *(f"Rib.{i:03d}" for i in range(70, 90)),
        "Signal.001",
        "Peace • glove",
        "Glove • heel",
        "Digit", *(f"Digit.{i:03d}" for i in range(1, 5)),
        "Tip", *(f"Tip.{i:03d}" for i in range(1, 5)),
        "Half glove", *(f"Half glove.{i:03d}" for i in range(1, 5)),
        "Glove seam",
        "Glove seam.001",
    }
    toast_bag_prefixes = ("D ring", "Link", "Lunchbox", "Crust", "Toast", "Screen", "Pixel", "Crumb")
    baguette_names = {
        "Scabbard", "Rim", "Rim.001", "Rim.002", "Clasp",
        "Pretzel.001", "Charging strip", "Baguette",
        "Score", "Score.001", "Score.002",
    }

    groups: dict[str, list[bpy.types.Object]] = {
        "body": [],
        "arm_left": [],
        "arm_right": [],
        "toast_bag": [],
        "baguette": [],
        "head": [],
        "pigtail_left": [],
        "pigtail_right": [],
        "halo": [],
        "iris_left": [],
        "iris_right": [],
        "mouth_open": [],
        "mouth_closed": [mouth_closed],
        "eyelid_left": [lid_l_patch, lid_l_lash],
        "eyelid_right": [lid_r_patch, lid_r_lash],
        "eye_happy_left": [hap_l_cov, hap_l_arc],
        "eye_happy_right": [hap_r_cov, hap_r_arc],
    }

    assigned = set(
        groups["mouth_closed"]
        + groups["eyelid_left"]
        + groups["eyelid_right"]
        + groups["eye_happy_left"]
        + groups["eye_happy_right"]
    )

    for coll in bpy.data.collections:
        for o in coll.objects:
            if o in assigned or o.type not in ("MESH", "CURVE", "FONT"):
                continue
            if coll.name.startswith("04"):
                groups["halo"].append(o)
            elif o.name in arm_left_names:
                groups["arm_left"].append(o)
            elif o.name in arm_right_names:
                groups["arm_right"].append(o)
            elif coll.name.startswith("08") and o.name.startswith(toast_bag_prefixes):
                groups["toast_bag"].append(o)
            elif coll.name.startswith("08") and o.name in baguette_names:
                groups["baguette"].append(o)
            elif coll.name.startswith(("05", "06", "07", "08")) or o.name in neck_hp_names:
                groups["body"].append(o)
            elif o.name in pigtail_l_names:
                groups["pigtail_left"].append(o)
            elif o.name in pigtail_r_names:
                groups["pigtail_right"].append(o)
            elif o.name in iris_l_names:
                groups["iris_left"].append(o)
            elif o.name in iris_r_names:
                groups["iris_right"].append(o)
            elif o.name in mouth_open_names:
                groups["mouth_open"].append(o)
            else:
                groups["head"].append(o)

    # Optimize curves/subsurf and convert everything to baked meshes
    all_objs = [o for lst in groups.values() for o in lst]
    for o in all_objs:
        _optimize_and_convert(o)

    bpy.ops.object.select_all(action="DESELECT")
    non_mesh = [o for o in all_objs if o.type in ("CURVE", "FONT")]
    if non_mesh:
        for o in non_mesh:
            o.select_set(True)
        bpy.context.view_layer.objects.active = non_mesh[0]
        bpy.ops.object.convert(target="MESH")

    # Bake modifiers on remaining meshes
    for o in all_objs:
        if o.type == "MESH" and o.modifiers:
            bpy.ops.object.select_all(action="DESELECT")
            o.select_set(True)
            bpy.context.view_layer.objects.active = o
            for mod in list(o.modifiers):
                try:
                    bpy.ops.object.modifier_apply(modifier=mod.name)
                except RuntimeError:
                    pass

    # Join non-Paint meshes within each group so draw-call count stays tiny
    def _join_group(gname: str) -> list[bpy.types.Object]:
        objs = [o for o in groups[gname] if o.name in bpy.data.objects]
        paint_objs = [o for o in objs if o.data.color_attributes]
        plain_objs = [o for o in objs if not o.data.color_attributes]
        result = list(paint_objs)
        if len(plain_objs) > 1:
            bpy.ops.object.select_all(action="DESELECT")
            for o in plain_objs:
                o.select_set(True)
            bpy.context.view_layer.objects.active = plain_objs[0]
            bpy.ops.object.join()
            plain_objs[0].name = f"{gname}_mesh"
            result.append(plain_objs[0])
        elif len(plain_objs) == 1:
            plain_objs[0].name = f"{gname}_mesh"
            result.append(plain_objs[0])
        return result

    joined = {g: _join_group(g) for g in groups}

    # Build clean rig pivot hierarchy
    rig_coll = bpy.data.collections.new("RigRoot")
    bpy.context.scene.collection.children.link(rig_coll)

    root_body = _create_pivot("part_body", Vector((0.0, 0.0, 0.0)), None, rig_coll)
    p_arm_l = _create_pivot("part_arm_left", Vector((-0.48, 0.0, 4.58)), root_body, rig_coll)
    p_arm_r = _create_pivot("part_arm_right", Vector((0.48, 0.0, 4.58)), root_body, rig_coll)
    p_toast = _create_pivot("part_toast_bag", Vector((-0.55, -0.53, 3.60)), root_body, rig_coll)
    p_bag = _create_pivot("part_baguette", Vector((0.52, -0.42, 3.40)), root_body, rig_coll)
    p_head = _create_pivot("part_head", Vector((0.0, -0.05, 5.02)), root_body, rig_coll)
    p_pt_l = _create_pivot("part_pigtail_left", Vector((-0.42, 0.0, 5.71)), p_head, rig_coll)
    p_pt_r = _create_pivot("part_pigtail_right", Vector((0.42, 0.0, 5.71)), p_head, rig_coll)
    p_halo = _create_pivot("part_halo", Vector((0.0, -0.326, 6.05)), p_head, rig_coll)
    p_iris_l = _create_pivot("part_iris_left", Vector((-0.168, -0.35, 5.316)), p_head, rig_coll)
    p_iris_r = _create_pivot("part_iris_right", Vector((0.168, -0.35, 5.316)), p_head, rig_coll)
    p_mouth_o = _create_pivot("part_mouth_open", Vector((0.0, -0.35, 5.10)), p_head, rig_coll)
    p_mouth_c = _create_pivot("part_mouth_closed", Vector((0.0, -0.35, 5.12)), p_head, rig_coll)
    p_lid_l = _create_pivot("part_eyelid_left", point((-56.0, fy(-56.0, 397.0) - 9.2, 397.0)), p_head, rig_coll)
    p_lid_r = _create_pivot("part_eyelid_right", point((56.0, fy(56.0, 397.0) - 9.2, 397.0)), p_head, rig_coll)
    p_hap_l = _create_pivot("part_eye_happy_left", point((-56.0, fy(-56.0, 425.0) - 9.3, 425.0)), p_head, rig_coll)
    p_hap_r = _create_pivot("part_eye_happy_right", point((56.0, fy(56.0, 425.0) - 9.3, 425.0)), p_head, rig_coll)

    pivot_map = {
        "body": root_body,
        "arm_left": p_arm_l,
        "arm_right": p_arm_r,
        "toast_bag": p_toast,
        "baguette": p_bag,
        "head": p_head,
        "pigtail_left": p_pt_l,
        "pigtail_right": p_pt_r,
        "halo": p_halo,
        "iris_left": p_iris_l,
        "iris_right": p_iris_r,
        "mouth_open": p_mouth_o,
        "mouth_closed": p_mouth_c,
        "eyelid_left": p_lid_l,
        "eyelid_right": p_lid_r,
        "eye_happy_left": p_hap_l,
        "eye_happy_right": p_hap_r,
    }
    for gname, objs in joined.items():
        par = pivot_map[gname]
        for o in objs:
            _reparent_to_pivot_local(o, par)

    OUT_GLB.parent.mkdir(parents=True, exist_ok=True)
    bpy.ops.export_scene.gltf(
        filepath=str(OUT_GLB),
        export_format="GLB",
        export_apply=True,
        export_materials="EXPORT",
        export_normals=True,
        export_texcoords=False,
        export_attributes=True,
        export_yup=True,
    )
    print(f"Exported rigged 3D model to {OUT_GLB} ({OUT_GLB.stat().st_size / (1024*1024):.2f} MB)")


if __name__ == "__main__":
    main()
