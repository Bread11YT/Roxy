"""Build an animator-ready Blender 4.2 character rig for Roxy.

Usage:
    blender -b -P rig_roxy.py

Reads Roxy.blend (leaving it unmodified) and saves Roxy_Rigged.blend.
"""

from __future__ import annotations

import math
import re
from pathlib import Path
from typing import Callable, Dict, Iterable, List, Optional, Tuple

import bpy
from mathutils import Matrix, Vector

BASE = Path(__file__).resolve().parent
SRC_BLEND = BASE / "Roxy.blend"
OUT_BLEND = BASE / "Roxy_Rigged.blend"

U = 0.003


def pt(x: float, y: float, z: float) -> Vector:
    """Convert Roxy procedural coordinates (mm-like, Z-down from 2200) to Blender world coords."""
    return Vector((x, y, 2200.0 - z)) * U


def to_roxy(v: Vector) -> Tuple[float, float, float]:
    """Convert Blender world coordinates back to Roxy procedural coordinates."""
    return (v.x / U, v.y / U, 2200.0 - v.z / U)


def smoothstep(edge0: float, edge1: float, x: float) -> float:
    if edge0 == edge1:
        return 0.0 if x < edge0 else 1.0
    t = max(0.0, min(1.0, (x - edge0) / (edge1 - edge0)))
    return t * t * (3.0 - 2.0 * t)


def base_name(name: str) -> str:
    """Strip Blender numeric duplicate suffix (.001, .002, ...)."""
    return re.sub(r"\.\d{3}$", "", name)


def normalize_weights(w: Dict[str, float]) -> Dict[str, float]:
    clean = {k: max(0.0, float(v)) for k, v in w.items() if v > 1e-6}
    total = sum(clean.values())
    if total <= 1e-8:
        return {}
    return {k: v / total for k, v in clean.items()}


def closest_point_on_segment(p: Vector, a: Vector, b: Vector) -> Tuple[Vector, float]:
    ab = b - a
    denom = ab.dot(ab)
    if denom < 1e-12:
        return a.copy(), 0.0
    t = max(0.0, min(1.0, (p - a).dot(ab) / denom))
    return a + ab * t, t


def world_bbox(obj: bpy.types.Object) -> Tuple[Vector, Vector]:
    corners = [obj.matrix_world @ Vector(c) for c in obj.bound_box]
    xs = [c.x for c in corners]
    ys = [c.y for c in corners]
    zs = [c.z for c in corners]
    return Vector((min(xs), min(ys), min(zs))), Vector((max(xs), max(ys), max(zs)))


def roxy_bounds(obj: bpy.types.Object) -> Tuple[Tuple[float, float, float], Tuple[float, float, float], Tuple[float, float, float]]:
    bmin, bmax = world_bbox(obj)
    # Note: Roxy Z is inverted relative to Blender Z.
    r1 = to_roxy(bmin)
    r2 = to_roxy(bmax)
    rmin = (min(r1[0], r2[0]), min(r1[1], r2[1]), min(r1[2], r2[2]))
    rmax = (max(r1[0], r2[0]), max(r1[1], r2[1]), max(r1[2], r2[2]))
    rcen = ((rmin[0] + rmax[0]) * 0.5, (rmin[1] + rmax[1]) * 0.5, (rmin[2] + rmax[2]) * 0.5)
    return rmin, rmax, rcen


# Exact finger geometry copied from roxy.py (lines 347 and 355-358).
FINGERS_L: Dict[str, Tuple[Tuple[float, float, float], Tuple[float, float, float], Tuple[float, float, float]]] = {
    "f_index": ((367, -238, 651), (371, -233, 600), (381, -229, 528)),
    "f_middle": ((396, -236, 657), (423, -233, 612), (449, -228, 547)),
    "f_ring": ((414, -236, 652), (410, -269, 640), (382, -280, 660)),
    "f_pinky": ((417, -238, 681), (416, -266, 668), (393, -276, 685)),
    "thumb": ((348, -248, 691), (353, -280, 662), (377, -301, 657)),
}

_R_ORDER = ["f_pinky", "f_ring", "f_middle", "f_index", "thumb"]
_R_TIPS = [(-530, 1237), (-512, 1272), (-478, 1276), (-453, 1262), (-416, 1263)]
FINGERS_R: Dict[str, Tuple[Tuple[float, float, float], Tuple[float, float, float], Tuple[float, float, float]]] = {}
for _i, (_fname, (_x, _z)) in enumerate(zip(_R_ORDER, _R_TIPS)):
    _a = Vector((-459 + _i * 12, -104 - 4 * _i, 1209 + _i * 5))
    _c = Vector((_x, -125 - _i * 3, _z))
    _b = _a.lerp(_c, 0.56) + Vector((-5 if _i == 4 else 5, 0, 2))
    FINGERS_R[_fname] = (tuple(_a), tuple(_b), tuple(_c))


def build_armature(scene: bpy.types.Scene) -> bpy.types.Object:
    rig_coll = bpy.data.collections.new("00  •  Rig")
    scene.collection.children.link(rig_coll)

    arm = bpy.data.armatures.new("Roxy_Rig")
    arm.display_type = "OCTAHEDRAL"
    rig_obj = bpy.data.objects.new("Roxy_Rig", arm)
    rig_obj.show_in_front = True
    rig_coll.objects.link(rig_obj)

    # Ensure rig is active for edit mode.
    bpy.ops.object.select_all(action="DESELECT")
    rig_obj.select_set(True)
    bpy.context.view_layer.objects.active = rig_obj

    # Blender 4.2 bone collections.
    bcolls = {
        "Main": arm.collections.new("Main"),
        "IK": arm.collections.new("IK"),
        "Fingers": arm.collections.new("Fingers"),
        "Secondary": arm.collections.new("Secondary"),
    }

    bone_group_map: Dict[str, str] = {}

    bpy.ops.object.mode_set(mode="EDIT")
    eb = arm.edit_bones

    def add_bone(
        name: str,
        head: Vector,
        tail: Vector,
        parent: Optional[str] = None,
        connect: bool = False,
        deform: bool = True,
        group: str = "Main",
        roll: Optional[float] = None,
    ) -> bpy.types.EditBone:
        b = eb.new(name)
        b.head = head
        b.tail = tail
        b.use_deform = deform
        if parent is not None:
            b.parent = eb[parent]
            b.use_connect = connect
        if roll is not None:
            b.roll = roll
        bone_group_map[name] = group
        return b

    # Core (Main)
    add_bone("root", pt(0, 0, 2200), pt(0, -180, 2200), deform=False, group="Main")
    add_bone("hips", pt(0, 0, 1100), pt(0, 0, 990), parent="root", group="Main")
    add_bone("spine", pt(0, 0, 990), pt(0, 0, 840), parent="hips", connect=True, group="Main")
    add_bone("chest", pt(0, 0, 840), pt(0, 0, 625), parent="spine", connect=True, group="Main")
    add_bone("neck", pt(0, 3, 625), pt(0, 3, 520), parent="chest", connect=True, group="Main")
    add_bone("head", pt(0, 3, 520), pt(0, 0, 255), parent="neck", connect=True, group="Main")

    # Head secondary (Secondary)
    add_bone("halo", pt(0, -109, 240), pt(0, -109, 118), parent="head", group="Secondary")
    for s, suf in [(1, ".L"), (-1, ".R")]:
        add_bone(
            f"twintail_01{suf}",
            pt(s * 165, 45, 290),
            pt(s * 230, 50, 440),
            parent="head",
            group="Secondary",
        )
        add_bone(
            f"twintail_02{suf}",
            pt(s * 230, 50, 440),
            pt(s * 265, 45, 580),
            parent=f"twintail_01{suf}",
            connect=True,
            group="Secondary",
        )
        add_bone(
            f"twintail_03{suf}",
            pt(s * 265, 45, 580),
            pt(s * 280, 45, 720),
            parent=f"twintail_02{suf}",
            connect=True,
            group="Secondary",
        )
        add_bone(
            f"sidelock{suf}",
            pt(s * 106, -38, 395),
            pt(s * 98, -95, 585),
            parent="head",
            group="Secondary",
        )

    # Arms (Main)
    add_bone("shoulder.L", pt(35, 0, 640), pt(145, 2, 650), parent="chest", group="Main")
    add_bone("upper_arm.L", pt(145, 2, 650), pt(285, -70, 899), parent="shoulder.L", connect=True, group="Main")
    add_bone("forearm.L", pt(285, -70, 899), pt(359, -214, 723), parent="upper_arm.L", connect=True, group="Main")
    add_bone("hand.L", pt(359, -214, 723), pt(395, -242, 650), parent="forearm.L", connect=True, group="Main")

    add_bone("shoulder.R", pt(-35, 0, 640), pt(-145, 2, 650), parent="chest", group="Main")
    add_bone("upper_arm.R", pt(-145, 2, 650), pt(-275, -35, 955), parent="shoulder.R", connect=True, group="Main")
    add_bone("forearm.R", pt(-275, -35, 955), pt(-392, -95, 1186), parent="upper_arm.R", connect=True, group="Main")
    add_bone("hand.R", pt(-392, -95, 1186), pt(-445, -112, 1215), parent="forearm.R", connect=True, group="Main")

    # Fingers (Fingers)
    for suf, fdict in [(".L", FINGERS_L), (".R", FINGERS_R)]:
        for fname, (a, b, c) in fdict.items():
            add_bone(
                f"{fname}_01{suf}",
                pt(*a),
                pt(*b),
                parent=f"hand{suf}",
                connect=False,
                group="Fingers",
            )
            add_bone(
                f"{fname}_02{suf}",
                pt(*b),
                pt(*c),
                parent=f"{fname}_01{suf}",
                connect=True,
                group="Fingers",
            )

    # Legs (Main)
    for s, suf in [(1, ".L"), (-1, ".R")]:
        ankle = pt(s * 116, 0, 2025)
        foot_tail = pt(s * 116 - s * 125 * math.sin(0.14), -125 * math.cos(0.14), 2140)
        toe_tail = pt(s * 116 - s * 210 * math.sin(0.14), -210 * math.cos(0.14), 2140)
        add_bone(f"thigh{suf}", pt(s * 100, 0, 1100), pt(s * 103, -15, 1575), parent="hips", group="Main")
        add_bone(f"shin{suf}", pt(s * 103, -15, 1575), ankle, parent=f"thigh{suf}", connect=True, group="Main")
        add_bone(f"foot{suf}", ankle, foot_tail, parent=f"shin{suf}", connect=True, group="Main")
        add_bone(f"toe{suf}", foot_tail, toe_tail, parent=f"foot{suf}", connect=True, group="Main")

    # IK Controls (IK, non-deforming, parented to root)
    for s, suf in [(1, ".L"), (-1, ".R")]:
        ankle = eb[f"shin{suf}"].tail.copy()
        add_bone(f"ik_foot{suf}", ankle, ankle + Vector((0.0, -120.0 * U, 0.0)), parent="root", deform=False, group="IK")
        pk = pt(s * 110, -500, 1575)
        add_bone(f"pole_knee{suf}", pk, pk + Vector((0.0, -60.0 * U, 0.0)), parent="root", deform=False, group="IK")

        wrist = eb[f"forearm{suf}"].tail.copy()
        hand_dir = (eb[f"hand{suf}"].tail - eb[f"hand{suf}"].head).normalized()
        add_bone(f"ik_hand{suf}", wrist, wrist + hand_dir * (90.0 * U), parent="root", deform=False, group="IK")

        ua_h = eb[f"upper_arm{suf}"].head.copy()
        el = eb[f"forearm{suf}"].head.copy()
        fa_t = eb[f"forearm{suf}"].tail.copy()
        mid = ua_h.lerp(fa_t, 0.5)
        bend = el - mid
        if bend.length < 1e-4:
            bend = Vector((0.0, 1.0, 0.0))
        else:
            bend.normalize()
        pe = el + bend * (400.0 * U)
        add_bone(f"pole_elbow{suf}", pe, pe + bend * (60.0 * U), parent="root", deform=False, group="IK")

    # Skirt & Props (Secondary)
    add_bone("skirt_front", pt(0, -105, 1020), pt(0, -185, 1330), parent="hips", group="Secondary")
    add_bone("skirt_back", pt(0, 110, 1020), pt(0, 195, 1330), parent="hips", group="Secondary")
    add_bone("skirt.L", pt(140, 8, 1020), pt(265, 8, 1330), parent="hips", group="Secondary")
    add_bone("skirt.R", pt(-140, 8, 1020), pt(-265, 8, 1330), parent="hips", group="Secondary")
    for s, suf in [(1, ".L"), (-1, ".R")]:
        add_bone(
            f"hood_cord{suf}",
            pt(s * 111, -177, 641),
            pt(s * 133, -178, 786),
            parent="chest",
            group="Secondary",
        )
    add_bone("bag", pt(-221, -186, 1117), pt(-221, -186, 1230), parent="hips", group="Secondary")
    add_bone("scabbard", pt(244, -142, 1264), pt(244, -142, 1410), parent="hips", group="Secondary")
    add_bone("baguette", pt(244, -142, 1140), pt(244, -142, 980), parent="scabbard", group="Secondary")

    # Align bone rolls cleanly for arms and legs before computing IK pole angles.
    for suf in (".L", ".R"):
        eb[f"thigh{suf}"].align_roll(Vector((0.0, -1.0, 0.0)))
        eb[f"shin{suf}"].align_roll(Vector((0.0, -1.0, 0.0)))
        eb[f"upper_arm{suf}"].align_roll(Vector((0.0, 1.0, 0.0)))
        eb[f"forearm{suf}"].align_roll(Vector((0.0, 1.0, 0.0)))

    bpy.ops.object.mode_set(mode="OBJECT")

    # Assign bone collections and color palettes.
    for bname, gname in bone_group_map.items():
        bcolls[gname].assign(arm.bones[bname])
        pb = rig_obj.pose.bones[bname]
        if gname == "IK":
            pb.color.palette = "THEME03"
        elif gname == "Secondary":
            pb.color.palette = "THEME06"
        elif bname.endswith(".L"):
            pb.color.palette = "THEME04"
        elif bname.endswith(".R"):
            pb.color.palette = "THEME01"
        else:
            pb.color.palette = "THEME09"

    # Compute exact pole_angle analytically and verify zero rest-pose displacement.
    def setup_ik(
        chain_top: str,
        chain_bot: str,
        target: str,
        pole: str,
        influence: float,
    ) -> None:
        pb_bot = rig_obj.pose.bones[chain_bot]
        pb_top = rig_obj.pose.bones[chain_top]
        pb_pole = rig_obj.pose.bones[pole]

        # Rest vectors in armature space.
        h = pb_top.bone.head_local.copy()
        t = pb_bot.bone.tail_local.copy()
        axis = (t - h).normalized()
        x_axis = (pb_top.bone.matrix_local.to_3x3() @ Vector((1.0, 0.0, 0.0)))
        x_proj = (x_axis - axis * x_axis.dot(axis)).normalized()
        pole_dir = pb_pole.bone.head_local - h
        pole_proj = (pole_dir - axis * pole_dir.dot(axis)).normalized()

        cos_a = max(-1.0, min(1.0, x_proj.dot(pole_proj)))
        sin_a = x_proj.cross(pole_proj).dot(axis)
        angle = math.atan2(sin_a, cos_a)

        con = pb_bot.constraints.new("IK")
        con.name = "IK"
        con.target = rig_obj
        con.subtarget = target
        con.pole_target = rig_obj
        con.pole_subtarget = pole
        con.chain_count = 2
        con.influence = 1.0

        rest_mid = pb_bot.bone.head_local.copy()
        rest_tail = pb_bot.bone.tail_local.copy()

        # Pick the exact pole_angle that minimizes rest drift (analytical candidates + fine sweep fallback).
        candidates = [
            angle,
            -angle,
            angle + math.pi * 0.5,
            angle - math.pi * 0.5,
            -angle + math.pi * 0.5,
            -angle - math.pi * 0.5,
            angle + math.pi,
            -angle + math.pi,
        ]
        best_a = angle
        best_err = 1e9
        for cand in candidates:
            con.pole_angle = cand
            bpy.context.view_layer.update()
            err = (pb_bot.head - rest_mid).length + (pb_bot.tail - rest_tail).length
            if err < best_err:
                best_err = err
                best_a = cand

        if best_err > 1e-3:
            # Coarse 36-step sweep around [-pi, pi]
            for i in range(36):
                cand = -math.pi + (2.0 * math.pi * i) / 36.0
                con.pole_angle = cand
                bpy.context.view_layer.update()
                err = (pb_bot.head - rest_mid).length + (pb_bot.tail - rest_tail).length
                if err < best_err:
                    best_err = err
                    best_a = cand
            # Golden/ternary-like local refinement
            step = math.pi / 18.0
            for _ in range(18):
                for sign in (-1.0, 1.0):
                    cand = best_a + sign * step
                    con.pole_angle = cand
                    bpy.context.view_layer.update()
                    err = (pb_bot.head - rest_mid).length + (pb_bot.tail - rest_tail).length
                    if err < best_err:
                        best_err = err
                        best_a = cand
                step *= 0.5

        con.pole_angle = best_a
        con.influence = influence
        bpy.context.view_layer.update()
        print(f"IK {chain_bot}: pole_angle={math.degrees(best_a):.2f} deg, rest_err={best_err:.6f} m, infl={influence}")

    for suf in (".L", ".R"):
        setup_ik(f"thigh{suf}", f"shin{suf}", f"ik_foot{suf}", f"pole_knee{suf}", 1.0)
        setup_ik(f"upper_arm{suf}", f"forearm{suf}", f"ik_hand{suf}", f"pole_elbow{suf}", 0.0)

    return rig_obj


def main() -> None:
    bpy.ops.wm.open_mainfile(filepath=str(SRC_BLEND))
    scene = bpy.context.scene
    bpy.context.view_layer.update()

    # Build armature first so we can query bone rest positions.
    rig_obj = build_armature(scene)
    bpy.context.view_layer.update()

    # Cache rest-pose bone head/tail in world space.
    bone_rest: Dict[str, Tuple[Vector, Vector]] = {}
    for b in rig_obj.data.bones:
        bone_rest[b.name] = (
            rig_obj.matrix_world @ b.head_local,
            rig_obj.matrix_world @ b.tail_local,
        )

    def bone_parent(obj: bpy.types.Object, bone_name: str) -> None:
        world_mat = obj.matrix_world.copy()
        obj.parent = rig_obj
        obj.parent_type = "BONE"
        obj.parent_bone = bone_name
        pb = rig_obj.pose.bones[bone_name]
        # In Blender, parent_type='BONE' anchors at the bone's TAIL.
        parent_mat = rig_obj.matrix_world @ pb.matrix @ Matrix.Translation((0.0, pb.length, 0.0))
        obj.matrix_parent_inverse = parent_mat.inverted()
        obj.matrix_world = world_mat

    def convert_to_mesh(obj: bpy.types.Object) -> bpy.types.Object:
        if obj.type == "MESH":
            return obj
        depsgraph = bpy.context.evaluated_depsgraph_get()
        eval_obj = obj.evaluated_get(depsgraph)
        me = bpy.data.meshes.new_from_object(eval_obj, preserve_all_data_layers=True, depsgraph=depsgraph)
        me.name = obj.data.name

        new_obj = bpy.data.objects.new(obj.name, me)
        new_obj.matrix_world = obj.matrix_world.copy()
        for coll in obj.users_collection:
            coll.objects.link(new_obj)
        old_data = obj.data
        old_name = obj.name
        bpy.data.objects.remove(obj, do_unlink=True)
        # Clean up orphaned curve/font data.
        if old_data.users == 0:
            if old_data.rna_type.identifier == "Curve":
                bpy.data.curves.remove(old_data)
            elif old_data.rna_type.identifier == "TextCurve":
                bpy.data.curves.remove(old_data)
        new_obj.name = old_name
        return new_obj

    def skin_mesh(
        obj: bpy.types.Object,
        weight_fn: Callable[[Vector, Tuple[float, float, float]], Dict[str, float]],
    ) -> bpy.types.Object:
        obj = convert_to_mesh(obj)
        world_mat = obj.matrix_world.copy()
        obj.parent = rig_obj
        obj.parent_type = "OBJECT"
        obj.matrix_parent_inverse = rig_obj.matrix_world.inverted()
        obj.matrix_world = world_mat

        # Clear any pre-existing vertex groups.
        obj.vertex_groups.clear()
        vgroups: Dict[str, bpy.types.VertexGroup] = {}

        me = obj.data
        for v in me.vertices:
            wco = world_mat @ v.co
            rco = to_roxy(wco)
            weights = normalize_weights(weight_fn(wco, rco))
            for bname, wt in weights.items():
                vg = vgroups.get(bname)
                if vg is None:
                    vg = obj.vertex_groups.new(name=bname)
                    vgroups[bname] = vg
                vg.add([v.index], wt, "REPLACE")

        mod = obj.modifiers.new("Armature", "ARMATURE")
        mod.object = rig_obj
        mod.use_deform_preserve_volume = True

        # Ensure Armature modifier is at index 0 (before SUBSURF/SOLIDIFY/BEVEL).
        if len(obj.modifiers) > 1:
            idx = list(obj.modifiers).index(mod)
            if idx != 0:
                bpy.ops.object.select_all(action="DESELECT")
                obj.select_set(True)
                bpy.context.view_layer.objects.active = obj
                bpy.ops.object.modifier_move_to_index(modifier=mod.name, index=0)
        return obj

    # --- Weight functions ---

    def w_twintail(suf: str) -> Callable[[Vector, Tuple[float, float, float]], Dict[str, float]]:
        def fn(_wco: Vector, rco: Tuple[float, float, float]) -> Dict[str, float]:
            z = rco[2]
            t1 = smoothstep(260.0, 340.0, z)
            t2 = smoothstep(405.0, 475.0, z)
            t3 = smoothstep(545.0, 615.0, z)
            return {
                "head": 1.0 - t1,
                f"twintail_01{suf}": t1 * (1.0 - t2),
                f"twintail_02{suf}": t2 * (1.0 - t3),
                f"twintail_03{suf}": t3,
            }
        return fn

    def w_sidelock(suf: str) -> Callable[[Vector, Tuple[float, float, float]], Dict[str, float]]:
        def fn(_wco: Vector, rco: Tuple[float, float, float]) -> Dict[str, float]:
            t = smoothstep(420.0, 500.0, rco[2])
            return {"head": 1.0 - t, f"sidelock{suf}": t}
        return fn

    def w_neck(_wco: Vector, rco: Tuple[float, float, float]) -> Dict[str, float]:
        z = rco[2]
        t_head_neck = smoothstep(480.0, 535.0, z)
        t_neck_chest = smoothstep(585.0, 635.0, z)
        return {
            "head": 1.0 - t_head_neck,
            "neck": t_head_neck * (1.0 - t_neck_chest),
            "chest": t_neck_chest,
        }

    def w_top(_wco: Vector, rco: Tuple[float, float, float]) -> Dict[str, float]:
        z = rco[2]
        t_neck_chest = smoothstep(570.0, 625.0, z)
        t_chest_spine = smoothstep(790.0, 855.0, z)
        return {
            "neck": 1.0 - t_neck_chest,
            "chest": t_neck_chest * (1.0 - t_chest_spine),
            "spine": t_chest_spine,
        }

    def w_waist(_wco: Vector, rco: Tuple[float, float, float]) -> Dict[str, float]:
        z = rco[2]
        t_cs = smoothstep(820.0, 875.0, z)
        t_sh = smoothstep(950.0, 1030.0, z)
        return {
            "chest": 1.0 - t_cs,
            "spine": t_cs * (1.0 - t_sh),
            "hips": t_sh,
        }

    def w_jacket(_wco: Vector, rco: Tuple[float, float, float]) -> Dict[str, float]:
        t = smoothstep(810.0, 955.0, rco[2])
        return {"chest": 1.0 - t, "spine": t}

    def w_arm(suf: str) -> Callable[[Vector, Tuple[float, float, float]], Dict[str, float]]:
        sh_h, sh_t = bone_rest[f"shoulder{suf}"]
        ua_h, ua_t = bone_rest[f"upper_arm{suf}"]
        fa_h, fa_t = bone_rest[f"forearm{suf}"]
        sh_blend_r = 45.0 * U
        el_blend_r = 75.0 * U

        def fn(wco: Vector, _rco: Tuple[float, float, float]) -> Dict[str, float]:
            p_sh, t_sh = closest_point_on_segment(wco, sh_h, sh_t)
            p_ua, t_ua = closest_point_on_segment(wco, ua_h, ua_t)
            p_fa, t_fa = closest_point_on_segment(wco, fa_h, fa_t)
            d_sh = (wco - p_sh).length
            d_ua = (wco - p_ua).length
            d_fa = (wco - p_fa).length

            # Compute continuous position along shoulder -> upper_arm -> forearm.
            d_to_sh_joint = (wco - ua_h).length
            d_to_el_joint = (wco - fa_h).length

            if d_to_sh_joint < sh_blend_r and t_sh > 0.5 and t_ua < 0.3:
                # Blend shoulder/chest -> upper_arm around shoulder joint.
                s_proj = (wco - ua_h).dot((ua_t - ua_h).normalized())
                f = smoothstep(-sh_blend_r * 0.7, sh_blend_r * 0.9, s_proj)
                return {f"shoulder{suf}": 1.0 - f, f"upper_arm{suf}": f}

            if d_to_el_joint < el_blend_r:
                # Smooth blend around elbow using axial projection difference.
                ua_dir = (ua_t - ua_h).normalized()
                fa_dir = (fa_t - fa_h).normalized()
                mid_dir = (ua_dir + fa_dir)
                if mid_dir.length < 1e-4:
                    mid_dir = ua_dir
                else:
                    mid_dir.normalize()
                el_proj = (wco - fa_h).dot(mid_dir)
                f = smoothstep(-el_blend_r * 0.65, el_blend_r * 0.65, el_proj)
                return {f"upper_arm{suf}": 1.0 - f, f"forearm{suf}": f}

            # Otherwise assign to nearest segment bone.
            if d_sh < d_ua and d_sh < d_fa:
                # Blend chest near inner edge of shoulder.
                f = smoothstep(0.0, 0.4, t_sh)
                return {"chest": 1.0 - f, f"shoulder{suf}": f}
            if d_ua <= d_fa:
                return {f"upper_arm{suf}": 1.0}
            return {f"forearm{suf}": 1.0}

        return fn

    def w_finger(suf: str, fname: str, a_r: Tuple[float, float, float], b_r: Tuple[float, float, float], c_r: Tuple[float, float, float]) -> Callable[[Vector, Tuple[float, float, float]], Dict[str, float]]:
        a, b, c = pt(*a_r), pt(*b_r), pt(*c_r)
        b1_name = f"{fname}_01{suf}"
        b2_name = f"{fname}_02{suf}"
        h_name = f"hand{suf}"
        ab_len = (b - a).length
        bc_len = (c - b).length

        def fn(wco: Vector, _rco: Tuple[float, float, float]) -> Dict[str, float]:
            _, t1 = closest_point_on_segment(wco, a, b)
            _, t2 = closest_point_on_segment(wco, b, c)
            p1, _ = closest_point_on_segment(wco, a, b)
            p2, _ = closest_point_on_segment(wco, b, c)
            d1 = (wco - p1).length
            d2 = (wco - p2).length
            # Arc-length distance along finger.
            s = t1 * ab_len if d1 <= d2 else ab_len + t2 * bc_len
            f_hand = smoothstep(0.0, ab_len * 0.28, s)
            f_mid = smoothstep(ab_len * 0.72, ab_len + bc_len * 0.28, s)
            return {
                h_name: 1.0 - f_hand,
                b1_name: f_hand * (1.0 - f_mid),
                b2_name: f_mid,
            }

        return fn

    def w_skirt(_wco: Vector, rco: Tuple[float, float, float]) -> Dict[str, float]:
        x, y, z = rco
        f = smoothstep(995.0, 1140.0, z)
        w: Dict[str, float] = {"hips": 1.0 - f}
        if f > 1e-6:
            ang = math.atan2(x, -y)  # 0 at front (-Y), +pi/2 at +X (.L), pi at back (+Y), -pi/2 at -X (.R)
            wf = max(0.0, math.cos(ang)) ** 2
            wb = max(0.0, math.cos(ang - math.pi)) ** 2
            wl = max(0.0, math.cos(ang - math.pi * 0.5)) ** 2
            wr = max(0.0, math.cos(ang + math.pi * 0.5)) ** 2
            s = wf + wb + wl + wr
            if s > 1e-8:
                w["skirt_front"] = f * wf / s
                w["skirt_back"] = f * wb / s
                w["skirt.L"] = f * wl / s
                w["skirt.R"] = f * wr / s
            else:
                w["hips"] = 1.0
        return w

    def w_leg(suf: str) -> Callable[[Vector, Tuple[float, float, float]], Dict[str, float]]:
        def fn(_wco: Vector, rco: Tuple[float, float, float]) -> Dict[str, float]:
            z = rco[2]
            t_ht = smoothstep(1090.0, 1155.0, z)
            t_ts = smoothstep(1515.0, 1635.0, z)
            t_sf = smoothstep(1965.0, 2030.0, z)
            return {
                "hips": 1.0 - t_ht,
                f"thigh{suf}": t_ht * (1.0 - t_ts),
                f"shin{suf}": t_ts * (1.0 - t_sf),
                f"foot{suf}": t_sf,
            }
        return fn

    def w_sling(_wco: Vector, rco: Tuple[float, float, float]) -> Dict[str, float]:
        x, _y, z = rco
        t_cs = smoothstep(750.0, 815.0, z)
        t_sh = smoothstep(935.0, 995.0, z)
        t_hb = smoothstep(1015.0, 1085.0, z) * smoothstep(-95.0, -165.0, x)
        return {
            "chest": 1.0 - t_cs,
            "spine": t_cs * (1.0 - t_sh),
            "hips": t_sh * (1.0 - t_hb),
            "bag": t_hb,
        }

    def w_tether(_wco: Vector, rco: Tuple[float, float, float]) -> Dict[str, float]:
        t = smoothstep(1030.0, 1130.0, rco[2])
        return {"hips": 1.0 - t, "scabbard": t}

    def closest_finger(obj: bpy.types.Object, fdict: Dict[str, Tuple[Tuple[float, float, float], Tuple[float, float, float], Tuple[float, float, float]]]) -> str:
        bmin, bmax = world_bbox(obj)
        cen = (bmin + bmax) * 0.5
        best_f = "f_index"
        best_d = 1e9
        for fname, (a, b, c) in fdict.items():
            pa, pb, pc = pt(*a), pt(*b), pt(*c)
            q1, _ = closest_point_on_segment(cen, pa, pb)
            q2, _ = closest_point_on_segment(cen, pb, pc)
            d = min((cen - q1).length, (cen - q2).length)
            if d < best_d:
                best_d = d
                best_f = fname
        return best_f

    # Record pre-binding world matrices for drift check on bone-parented objects.
    pre_world: Dict[str, Matrix] = {}
    bone_parented_objs: List[bpy.types.Object] = []
    skinned_objs: List[bpy.types.Object] = []
    unbound: List[str] = []

    target_colls = [c for c in bpy.data.collections if any(c.name.startswith(p) for p in ("01", "02", "03", "04", "05", "06", "07", "08"))]
    target_colls.sort(key=lambda c: c.name)

    def do_bone_parent(obj: bpy.types.Object, bname: str) -> None:
        pre_world[obj.name] = obj.matrix_world.copy()
        bone_parent(obj, bname)
        bone_parented_objs.append(obj)

    def do_skin(obj: bpy.types.Object, fn: Callable[[Vector, Tuple[float, float, float]], Dict[str, float]]) -> None:
        res = skin_mesh(obj, fn)
        skinned_objs.append(res)

    for coll in target_colls:
        cidx = coll.name[:2]
        # Snapshot list since convert_to_mesh replaces Curve/Font objects in collection.
        objs = list(coll.objects)
        for obj in objs:
            bn = base_name(obj.name)
            rmin, rmax, rcen = roxy_bounds(obj)
            cx, cy, cz = rcen
            suf = ".L" if cx > 0 else ".R"

            if cidx == "01":
                do_bone_parent(obj, "head")

            elif cidx == "02":
                if bn in ("Curl", "Silk"):
                    if max(abs(rmin[0]), abs(rmax[0])) > 170.0 and rmax[2] > 500.0:
                        do_skin(obj, w_twintail(suf))
                    elif rmax[2] > 550.0 and rmin[1] < -40.0:
                        do_skin(obj, w_sidelock(suf))
                    else:
                        do_bone_parent(obj, "head")
                else:
                    do_bone_parent(obj, "head")

            elif cidx == "03":
                if cz > 520.0:
                    do_bone_parent(obj, "chest")
                else:
                    do_bone_parent(obj, "head")

            elif cidx == "04":
                do_bone_parent(obj, "halo")

            elif cidx == "05":
                if bn == "Neck":
                    do_skin(obj, w_neck)
                elif bn == "Top":
                    do_skin(obj, w_top)
                elif bn == "Waist":
                    do_skin(obj, w_waist)
                elif bn in ("Shell", "Zip", "Tooth", "Pocket", "Hem"):
                    do_skin(obj, w_jacket)
                elif bn == "Rib":
                    if abs(cx) > 250.0:
                        do_bone_parent(obj, f"forearm{suf}")
                    else:
                        do_skin(obj, w_jacket)
                elif bn in ("Hood", "Lining", "Hood roll", "Eyelet", "V seam", "Tab"):
                    do_bone_parent(obj, "chest")
                elif bn == "Signal":
                    do_skin(obj, w_arm(suf))
                elif bn in ("Cord", "Aglet"):
                    do_bone_parent(obj, f"hood_cord{suf}")
                elif bn in ("Balloon sleeve", "Luminous tape", "Sleeve print • base") or obj.type == "FONT":
                    do_skin(obj, w_arm(suf))
                elif bn in ("Patch", "Trim", "Label", "Wheat", "Seed"):
                    do_bone_parent(obj, f"upper_arm{suf}")
                elif bn == "Knit cuff":
                    do_bone_parent(obj, f"forearm{suf}")
                elif bn in ("Peace • glove", "Glove • heel", "Thumb base", "Glove", "Glove tag"):
                    do_bone_parent(obj, f"hand{suf}")
                elif bn in ("Digit", "Half glove", "Tip", "Glove seam"):
                    fdict = FINGERS_L if cx > 0 else FINGERS_R
                    fname = closest_finger(obj, fdict)
                    if bn in ("Digit", "Half glove"):
                        do_skin(obj, w_finger(suf, fname, *fdict[fname]))
                    elif bn == "Tip":
                        do_bone_parent(obj, f"{fname}_02{suf}")
                    else:  # Glove seam
                        do_bone_parent(obj, f"{fname}_01{suf}")
                else:
                    unbound.append(f"{coll.name}/{obj.name}")

            elif cidx == "06":
                if bn in ("Belt", "Pretzel"):
                    do_bone_parent(obj, "hips")
                elif bn in ("Knife pleat", "Fold", "Lining"):
                    do_skin(obj, w_skirt)
                elif bn in ("Thigh", "Stocking", "Garter", "Circuit", "Diode"):
                    do_skin(obj, w_leg(suf))
                else:
                    unbound.append(f"{coll.name}/{obj.name}")

            elif cidx == "07":
                do_bone_parent(obj, f"foot{suf}")

            elif cidx == "08":
                if bn in ("Sling", "Sling • rear", "Link"):
                    do_skin(obj, w_sling)
                elif bn == "Buckle":
                    do_bone_parent(obj, "chest" if cz < 800.0 else "spine")
                elif bn in ("D ring", "Lunchbox", "Crust", "Toast", "Screen", "Pixel", "Crumb"):
                    do_bone_parent(obj, "bag")
                elif bn in ("Scabbard", "Rim", "Clasp", "Pretzel", "Charging strip"):
                    do_bone_parent(obj, "scabbard")
                elif bn in ("Baguette", "Score"):
                    do_bone_parent(obj, "baguette")
                elif bn in ("Tether", "Trim"):
                    do_skin(obj, w_tether)
                else:
                    unbound.append(f"{coll.name}/{obj.name}")

    # Re-evaluate depsgraph and verify zero transform drift on bone-parented objects.
    bpy.context.view_layer.update()

    max_drift = 0.0
    worst_obj = ""
    for obj in bone_parented_objs:
        pre = pre_world[obj.name]
        cur = obj.matrix_world
        drift = (cur.to_translation() - pre.to_translation()).length
        for r in range(3):
            for c in range(3):
                drift = max(drift, abs(cur[r][c] - pre[r][c]))
        if drift > max_drift:
            max_drift = drift
            worst_obj = obj.name

    # Double-check all objects in collections 01-08 have rig_obj as parent.
    for coll in target_colls:
        for obj in coll.objects:
            if obj.parent != rig_obj:
                unbound.append(f"{coll.name}/{obj.name}")

    # Enable viewport overlays so the armature is visible on open.
    for screen in bpy.data.screens:
        for ar in screen.areas:
            if ar.type == "VIEW_3D":
                ar.spaces.active.overlay.show_overlays = True

    # Set active object to rig in Pose Mode for immediate animation readiness.
    bpy.ops.object.select_all(action="DESELECT")
    rig_obj.select_set(True)
    bpy.context.view_layer.objects.active = rig_obj
    bpy.ops.object.mode_set(mode="POSE")

    print("=== RIG SUMMARY ===")
    print(f"Bones: {len(rig_obj.data.bones)}")
    print(f"Bone-parented objects: {len(bone_parented_objs)}")
    print(f"Skinned mesh objects: {len(skinned_objs)}")
    print(f"Unbound objects: {len(unbound)}")
    print(f"Max rest-pose bone-parent drift: {max_drift:.8f} ({worst_obj})")
    if unbound:
        print("UNBOUND LIST:", unbound)
        raise RuntimeError(f"{len(unbound)} unbound objects remain!")
    if max_drift > 1e-4:
        raise RuntimeError(f"Bone-parent drift too large: {max_drift:.6f} on {worst_obj}")

    bpy.context.preferences.filepaths.save_version = 0
    bpy.ops.wm.save_as_mainfile(filepath=str(OUT_BLEND), compress=True)
    print(f"Saved: {OUT_BLEND}")


if __name__ == "__main__":
    main()
