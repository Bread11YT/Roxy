"""Binary FBX 7400/7500+ loader for rigged 3D Roxy model with Blender skin weights."""

from __future__ import annotations

import math
import re
import struct
import zlib
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

# ---------------------------------------------------------------------------
# Parametric facial surface from model-scrap-v2/roxy.py (for procedural eyelids/mouth)
# ---------------------------------------------------------------------------

_ROXY_UNIT = 0.003

_RAW_PROFILE: tuple[tuple[float, float, float, float], ...] = (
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
)


def _mix_tuple(a: tuple[float, ...], b: tuple[float, ...], f: float) -> tuple[float, ...]:
    return tuple(x * (1.0 - f) + y * f for x, y in zip(a, b))


def _interp_profile(ps: tuple[tuple[float, float, float, float], ...], z: float) -> tuple[float, ...]:
    for p, q in zip(ps, ps[1:]):
        if z <= q[0]:
            return _mix_tuple(p, q, max(0.0, (z - p[0]) / (q[0] - p[0])))
    return ps[-1]


_PROFILE: list[tuple[float, ...]] = [
    tuple(
        sum(_interp_profile(_RAW_PROFILE, z + j)[i] for j in range(-8, 9)) / 17.0 if i else float(z)
        for i in range(4)
    )
    for z in range(255, 552)
]


def _face_y(x: float, z: float) -> float:
    idx = max(0, min(len(_PROFILE) - 1, round(z) - 255))
    _, w, y, d = _PROFILE[idx]
    return (
        y
        - d * math.sqrt(max(0.0, 1.0 - (x / w) ** 2))
        - 10.0 * math.exp(-((z - 460.0) / 9.0) ** 2 - (x / 8.0) ** 2)
    )


def _roxy_to_yup(x: float, y: float, z: float) -> np.ndarray:
    """Convert Roxy procedural coordinates to Y-up, +Z-forward world meters."""
    return np.array([x * _ROXY_UNIT, (2200.0 - z) * _ROXY_UNIT, -y * _ROXY_UNIT], dtype=np.float32)


def _compute_vertex_normals(pos: np.ndarray, indices: np.ndarray) -> np.ndarray:
    norms = np.zeros_like(pos, dtype=np.float32)
    tris = indices.reshape(-1, 3)
    v0 = pos[tris[:, 0]]
    v1 = pos[tris[:, 1]]
    v2 = pos[tris[:, 2]]
    fn = np.cross(v1 - v0, v2 - v0)
    np.add.at(norms, tris[:, 0], fn)
    np.add.at(norms, tris[:, 1], fn)
    np.add.at(norms, tris[:, 2], fn)
    lens = np.linalg.norm(norms, axis=1, keepdims=True)
    lens = np.where(lens < 1e-8, 1.0, lens)
    return (norms / lens).astype(np.float32)


def _build_grid_patch(xs: list[float], zs: list[float], y_offset: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    verts = np.array([_roxy_to_yup(x, _face_y(x, z) + y_offset, z) for z in zs for x in xs], dtype=np.float32)
    nx = len(xs)
    tris: list[tuple[int, int, int]] = []
    for i in range(len(zs) - 1):
        for j in range(nx - 1):
            a = i * nx + j
            tris.append((a, a + 1, a + nx + 1))
            tris.append((a, a + nx + 1, a + nx))
    idx = np.array(tris, dtype=np.uint32).ravel()
    norms = _compute_vertex_normals(verts, idx)
    # Ensure normals face +Z
    if norms[:, 2].mean() < 0.0:
        idx = idx.reshape(-1, 3)[:, ::-1].ravel().copy()
        norms = -norms
    return verts, norms, idx


def _build_tube_mesh(pts_r: list[tuple[float, float, float, float]], base_radius: float, ring_k: int = 8) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    centers = np.array([_roxy_to_yup(x, y, z) for x, y, z, _ in pts_r], dtype=np.float32)
    radii = np.array([r * base_radius * _ROXY_UNIT for _, _, _, r in pts_r], dtype=np.float32)
    n_pts = len(centers)

    rings: list[np.ndarray] = []
    ring_norms: list[np.ndarray] = []
    angles = np.linspace(0.0, 2.0 * math.pi, ring_k, endpoint=False, dtype=np.float32)
    cos_a = np.cos(angles)
    sin_a = np.sin(angles)

    ref_up = np.array([0.0, 1.0, 0.0], dtype=np.float32)
    for i in range(n_pts):
        i0 = max(0, i - 1)
        i1 = min(n_pts - 1, i + 1)
        tang = centers[i1] - centers[i0]
        t_len = float(np.linalg.norm(tang))
        tang = tang / t_len if t_len > 1e-8 else np.array([1.0, 0.0, 0.0], dtype=np.float32)
        if abs(float(np.dot(tang, ref_up))) > 0.95:
            ref = np.array([0.0, 0.0, 1.0], dtype=np.float32)
        else:
            ref = ref_up
        side = np.cross(ref, tang)
        side /= max(1e-8, float(np.linalg.norm(side)))
        up = np.cross(tang, side)
        rad = radii[i]
        circle_n = cos_a[:, None] * side[None, :] + sin_a[:, None] * up[None, :]
        ring_norms.append(circle_n)
        rings.append(centers[i][None, :] + rad * circle_n)

    pos_list = list(rings)
    norm_list = list(ring_norms)
    # Add end cap centers
    c_start = centers[0][None, :]
    c_end = centers[-1][None, :]
    t_start = -(centers[1] - centers[0])
    t_start /= max(1e-8, float(np.linalg.norm(t_start)))
    t_end = centers[-1] - centers[-2]
    t_end /= max(1e-8, float(np.linalg.norm(t_end)))

    pos = np.vstack(pos_list + [c_start, c_end]).astype(np.float32)
    norms = np.vstack(norm_list + [t_start[None, :], t_end[None, :]]).astype(np.float32)

    tris: list[tuple[int, int, int]] = []
    for i in range(n_pts - 1):
        b0 = i * ring_k
        b1 = (i + 1) * ring_k
        for j in range(ring_k):
            jn = (j + 1) % ring_k
            tris.append((b0 + j, b0 + jn, b1 + jn))
            tris.append((b0 + j, b1 + jn, b1 + j))

    start_cap = n_pts * ring_k
    end_cap = start_cap + 1
    last_b = (n_pts - 1) * ring_k
    for j in range(ring_k):
        jn = (j + 1) % ring_k
        tris.append((start_cap, jn, j))
        tris.append((end_cap, last_b + j, last_b + jn))

    return pos, norms, np.array(tris, dtype=np.uint32).ravel()


# ---------------------------------------------------------------------------
# Binary FBX Parser
# ---------------------------------------------------------------------------

_ARRAY_DTYPES = {
    "f": np.dtype("<f4"),
    "d": np.dtype("<f8"),
    "l": np.dtype("<i8"),
    "i": np.dtype("<i4"),
    "b": np.dtype("u1"),
    "c": np.dtype("u1"),
}

_SKIP_TOP_LEVEL = frozenset({"FBXHeaderExtension", "FileId", "CreationTime", "Creator", "Documents", "References", "Definitions", "Takes"})


def _read_fbx_nodes(data: bytes) -> dict[str, tuple[list, list]]:
    if len(data) < 32 or not data.startswith(b"Kaydara FBX Binary  \x00"):
        raise ValueError("Not a valid binary FBX file")
    version = struct.unpack_from("<I", data, 23)[0]
    is64 = version >= 7500
    sentinel_len = 25 if is64 else 13
    sentinel = b"\x00" * sentinel_len

    pos = 27
    mv = memoryview(data)

    def read_prop():
        nonlocal pos
        t = chr(data[pos])
        pos += 1
        if t == "Y":
            v = struct.unpack_from("<h", data, pos)[0]
            pos += 2
            return v
        if t == "C":
            v = data[pos] != 0
            pos += 1
            return v
        if t == "I":
            v = struct.unpack_from("<i", data, pos)[0]
            pos += 4
            return v
        if t == "F":
            v = struct.unpack_from("<f", data, pos)[0]
            pos += 4
            return v
        if t == "D":
            v = struct.unpack_from("<d", data, pos)[0]
            pos += 8
            return v
        if t == "L":
            v = struct.unpack_from("<q", data, pos)[0]
            pos += 8
            return v
        if t == "S":
            ln = struct.unpack_from("<I", data, pos)[0]
            pos += 4
            s = data[pos : pos + ln].decode("utf-8", errors="replace").replace("\x00\x01", "::")
            pos += ln
            return s
        if t == "R":
            ln = struct.unpack_from("<I", data, pos)[0]
            pos += 4
            raw = bytes(mv[pos : pos + ln])
            pos += ln
            return raw
        if t in _ARRAY_DTYPES:
            arr_len, enc, comp_len = struct.unpack_from("<III", data, pos)
            pos += 12
            payload = mv[pos : pos + comp_len]
            pos += comp_len
            return (t, arr_len, enc, payload)
        raise ValueError(f"Unsupported FBX property type {t!r} at {pos}")

    def read_node(skip_children: bool = False):
        nonlocal pos
        if is64:
            end_off, num_props, _prop_list_len = struct.unpack_from("<QQQ", data, pos)
            pos += 24
        else:
            end_off, num_props, _prop_list_len = struct.unpack_from("<III", data, pos)
            pos += 12
        name_len = data[pos]
        pos += 1
        if end_off == 0:
            return None
        name = data[pos : pos + name_len].decode("utf-8", errors="replace")
        pos += name_len

        if skip_children or name in _SKIP_TOP_LEVEL:
            pos = end_off
            return (name, [], [])

        props = [read_prop() for _ in range(num_props)]
        children = []
        while pos < end_off:
            if pos + sentinel_len <= end_off and mv[pos : pos + sentinel_len] == sentinel:
                pos += sentinel_len
                break
            ch = read_node(skip_children=(name == "Objects" and False))
            if ch is None:
                break
            children.append(ch)
        pos = end_off
        return (name, props, children)

    top: dict[str, tuple[list, list]] = {}
    limit = len(data) - 16
    while pos < limit:
        node = read_node()
        if node is None:
            break
        top[node[0]] = (node[1], node[2])
    return top


def _decode_arr(arr_tuple: tuple[str, int, int, memoryview]) -> np.ndarray:
    t, arr_len, enc, payload = arr_tuple
    dt = _ARRAY_DTYPES[t]
    if enc == 1:
        raw = zlib.decompress(payload)
        return np.frombuffer(raw, dtype=dt, count=arr_len)
    return np.frombuffer(payload, dtype=dt, count=arr_len)


def _euler_xyz_mat3(rx_deg: float, ry_deg: float, rz_deg: float) -> np.ndarray:
    rx = math.radians(rx_deg)
    ry = math.radians(ry_deg)
    rz = math.radians(rz_deg)
    cx, sx = math.cos(rx), math.sin(rx)
    cy, sy = math.cos(ry), math.sin(ry)
    cz, sz = math.cos(rz), math.sin(rz)
    return np.array(
        [
            [cy * cz, cz * sy * sx - cx * sz, cx * cz * sy + sx * sz],
            [cy * sz, cx * cz + sy * sx * sz, cx * sy * sz - cz * sx],
            [-sy, cy * sx, cx * cy],
        ],
        dtype=np.float64,
    )


def _fbx_local_mat4(props: dict[str, tuple]) -> np.ndarray:
    m = np.eye(4, dtype=np.float64)
    r_pre = props.get("PreRotation")
    r_lcl = props.get("Lcl Rotation")
    s_lcl = props.get("Lcl Scaling")
    t_lcl = props.get("Lcl Translation")

    rot = _euler_xyz_mat3(*(float(v) for v in r_lcl[:3])) if r_lcl is not None else np.eye(3, dtype=np.float64)
    if r_pre is not None:
        rot = _euler_xyz_mat3(*(float(v) for v in r_pre[:3])) @ rot
    if s_lcl is not None:
        scl = np.diag([float(s_lcl[0]), float(s_lcl[1]), float(s_lcl[2])])
        m[:3, :3] = rot @ scl
    else:
        m[:3, :3] = rot
    if t_lcl is not None:
        m[0, 3] = float(t_lcl[0])
        m[1, 3] = float(t_lcl[1])
        m[2, 3] = float(t_lcl[2])
    return m


# ---------------------------------------------------------------------------
# Fast Polygon Triangulation & Attribute Expansion
# ---------------------------------------------------------------------------

def _triangulate_fbx_geometry(
    verts: np.ndarray,
    pvi: np.ndarray,
    norms_arr: np.ndarray | None,
    norms_idx: np.ndarray | None,
    norm_mapping: str,
    norm_ref: str,
    cols_arr: np.ndarray | None,
    cols_idx: np.ndarray | None,
    col_mapping: str,
    col_ref: str,
    poly_mats: np.ndarray | None,
    mat_mapping: str,
    uvs_arr: np.ndarray | None = None,
    uvs_idx: np.ndarray | None = None,
    uv_mapping: str = "ByPolygonVertex",
    uv_ref: str = "Direct",
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Triangulate FBX polygons and return `(pos, norm, col, uv, orig_v_idx, tri_indices, tri_mat_slot)`."""
    n_pv = len(pvi)
    poly_ends = np.flatnonzero(pvi < 0)
    n_polys = len(poly_ends)
    if n_polys == 0:
        empty_f3 = np.zeros((0, 3), dtype=np.float32)
        return (
            empty_f3,
            empty_f3,
            np.zeros((0, 4), dtype=np.float32),
            np.zeros((0, 2), dtype=np.float32),
            np.zeros(0, dtype=np.int32),
            np.zeros(0, dtype=np.uint32),
            np.zeros(0, dtype=np.int32),
        )

    poly_starts = np.empty(n_polys, dtype=np.int32)
    poly_starts[0] = 0
    if n_polys > 1:
        poly_starts[1:] = poly_ends[:-1] + 1
    poly_sizes = poly_ends - poly_starts + 1

    pv_vert = pvi.copy()
    pv_vert[poly_ends] = -pv_vert[poly_ends] - 1

    # Resolve per-polygon-vertex normal vector & color vector
    if norms_arr is not None and len(norms_arr) > 0:
        if norm_mapping == "ByPolygonVertex":
            if norm_ref == "IndexToDirect" and norms_idx is not None:
                pv_norm = norms_arr[norms_idx]
            else:
                pv_norm = norms_arr[:n_pv]
        else:  # ByVertice
            if norm_ref == "IndexToDirect" and norms_idx is not None:
                v_norm = norms_arr[norms_idx]
            else:
                v_norm = norms_arr
            pv_norm = v_norm[pv_vert]
    else:
        pv_norm = None

    if cols_arr is not None and len(cols_arr) > 0:
        if col_mapping == "ByPolygonVertex":
            if col_ref == "IndexToDirect" and cols_idx is not None:
                pv_col = cols_arr[cols_idx]
            else:
                pv_col = cols_arr[:n_pv]
        else:
            if col_ref == "IndexToDirect" and cols_idx is not None:
                v_col = cols_arr[cols_idx]
            else:
                v_col = cols_arr
            pv_col = v_col[pv_vert]
    else:
        pv_col = None

    if uvs_arr is not None and len(uvs_arr) > 0:
        if uv_mapping == "ByPolygonVertex":
            if uv_ref == "IndexToDirect" and uvs_idx is not None:
                pv_uv = uvs_arr[uvs_idx]
            else:
                pv_uv = uvs_arr[:n_pv]
        else:  # ByVertice
            if uv_ref == "IndexToDirect" and uvs_idx is not None:
                v_uv = uvs_arr[uvs_idx]
            else:
                v_uv = uvs_arr
            pv_uv = v_uv[pv_vert]
    else:
        pv_uv = None

    # Build fan triangle corner lists (in polygon-vertex index space [0..n_pv))
    tri_parts: list[np.ndarray] = []
    mat_parts: list[np.ndarray] = []

    is_tri = poly_sizes == 3
    if np.any(is_tri):
        s3 = poly_starts[is_tri]
        tri_parts.append(np.column_stack([s3, s3 + 1, s3 + 2]))
        if mat_mapping == "ByPolygon" and poly_mats is not None:
            mat_parts.append(poly_mats[is_tri])
        else:
            mat_parts.append(np.zeros(len(s3), dtype=np.int32))

    is_quad = poly_sizes == 4
    if np.any(is_quad):
        s4 = poly_starts[is_quad]
        t4_a = np.column_stack([s4, s4 + 1, s4 + 2])
        t4_b = np.column_stack([s4, s4 + 2, s4 + 3])
        tri_parts.append(t4_a)
        tri_parts.append(t4_b)
        if mat_mapping == "ByPolygon" and poly_mats is not None:
            qm = poly_mats[is_quad]
            mat_parts.append(qm)
            mat_parts.append(qm)
        else:
            zm = np.zeros(len(s4), dtype=np.int32)
            mat_parts.append(zm)
            mat_parts.append(zm)

    is_ngon = poly_sizes > 4
    if np.any(is_ngon):
        ng_idxs = np.flatnonzero(is_ngon)
        ng_tris: list[tuple[int, int, int]] = []
        ng_mats: list[int] = []
        for pi in ng_idxs:
            st = int(poly_starts[pi])
            sz = int(poly_sizes[pi])
            m_slot = int(poly_mats[pi]) if (mat_mapping == "ByPolygon" and poly_mats is not None) else 0
            for k in range(1, sz - 1):
                ng_tris.append((st, st + k, st + k + 1))
                ng_mats.append(m_slot)
        if ng_tris:
            tri_parts.append(np.array(ng_tris, dtype=np.int32))
            mat_parts.append(np.array(ng_mats, dtype=np.int32))

    tri_pv = np.vstack(tri_parts).astype(np.int32)
    tri_mats = np.concatenate(mat_parts).astype(np.int32)

    # Fast path when normals are ByVertice and there are no vertex colors or UVs: keep original vertex indexing
    if norm_mapping == "ByVertice" and pv_col is None and pv_uv is None and norms_arr is not None:
        tri_v = pv_vert[tri_pv].astype(np.uint32)
        if norm_ref == "IndexToDirect" and norms_idx is not None:
            out_norm = norms_arr[norms_idx].astype(np.float32)
        else:
            out_norm = norms_arr[: len(verts)].astype(np.float32)
        out_col = np.ones((len(verts), 4), dtype=np.float32)
        out_uv = np.zeros((len(verts), 2), dtype=np.float32)
        orig_v = np.arange(len(verts), dtype=np.int32)
        return verts.astype(np.float32), out_norm, out_col, out_uv, orig_v, tri_v.ravel(), tri_mats

    # Deduplicate polygon-vertex entries for crisp edges, UVs & compact GPU buffers
    flat_pv = tri_pv.ravel()
    used_pv, inv_tri = np.unique(flat_pv, return_inverse=True)
    u_vert = pv_vert[used_pv].astype(np.int32)
    u_pos = verts[u_vert].astype(np.float32)

    if pv_norm is not None:
        u_norm = pv_norm[used_pv].astype(np.float32)
    else:
        u_norm = _compute_vertex_normals(u_pos, inv_tri.astype(np.uint32))

    if pv_col is not None:
        u_col = pv_col[used_pv].astype(np.float32)
        if u_col.shape[1] == 3:
            u_col = np.hstack([u_col, np.ones((len(u_col), 1), dtype=np.float32)])
        else:
            u_col = u_col.copy()
        # Blender FBX exporter encodes Paint vertex color attributes in sRGB; convert RGB to linear for our linear/ACES shader
        rgb = np.clip(u_col[:, :3], 0.0, 1.0)
        u_col[:, :3] = np.where(rgb <= 0.04045, rgb / 12.92, np.power((rgb + 0.055) / 1.055, 2.4)).astype(np.float32)
    else:
        u_col = np.ones((len(u_pos), 4), dtype=np.float32)

    if pv_uv is not None:
        u_uv = pv_uv[used_pv].astype(np.float32)
    else:
        u_uv = np.zeros((len(u_pos), 2), dtype=np.float32)

    return u_pos, u_norm, u_col, u_uv, u_vert, inv_tri.astype(np.uint32), tri_mats


# ---------------------------------------------------------------------------
# Public Loaded Model Data Structures
# ---------------------------------------------------------------------------

@dataclass
class LoadedMaterial:
    name: str
    base_color: tuple[float, float, float, float]
    roughness: float
    metallic: float
    emissive: tuple[float, float, float]
    is_emissive: bool
    base_color_tex: Path | None = None
    normal_tex: Path | None = None
    roughness_tex: Path | None = None
    metallic_tex: Path | None = None


@dataclass
class LoadedPrimitive:
    pos: np.ndarray  # (N, 3) float32 world bind meters
    norm: np.ndarray  # (N, 3) float32 world normal
    col: np.ndarray  # (N, 4) float32 RGBA
    joints: np.ndarray  # (N, 4) float32 bone indices
    weights: np.ndarray  # (N, 4) float32 bone weights
    indices: np.ndarray  # (3*T,) uint32
    material_idx: int
    is_face: bool = False
    uv: np.ndarray | None = None  # (N, 2) float32 UV coordinates


@dataclass
class LoadedFacialPart:
    name: str
    pivot_rel_head: tuple[float, float, float]  # local translation relative to head bone
    primitives: list[LoadedPrimitive]  # vertices in pivot-local space


@dataclass
class LoadedFBXModel:
    bone_specs: tuple[tuple[str, str | None, tuple[float, float, float], tuple[float, float, float]], ...]
    materials: list[LoadedMaterial]
    body_primitives: list[LoadedPrimitive]
    eye_open_primitives: dict[str, list[LoadedPrimitive]]
    facial_parts: dict[str, LoadedFacialPart]
    part_anchors: dict[str, tuple[float, float, float]]  # key world centroids for hit testing


# ---------------------------------------------------------------------------
# Semantic Classification for Roxy_Rigged2.fbx
# ---------------------------------------------------------------------------

# Maps Blender / Mixamo FBX bone name -> canonical VRM/app bone name
FBX_BONE_TO_CANON: dict[str, str] = {
    "root": "root",
    "hips": "hips",
    "spine": "spine",
    "chest": "chest",
    "neck": "neck",
    "head": "head",
    "shoulder.L": "leftShoulder",
    "upper_arm.L": "leftUpperArm",
    "forearm.L": "leftLowerArm",
    "hand.L": "leftHand",
    "shoulder.R": "rightShoulder",
    "upper_arm.R": "rightUpperArm",
    "forearm.R": "rightLowerArm",
    "hand.R": "rightHand",
    "thigh.L": "leftUpperLeg",
    "shin.L": "leftLowerLeg",
    "foot.L": "leftFoot",
    "toe.L": "leftToes",
    "thigh.R": "rightUpperLeg",
    "shin.R": "rightLowerLeg",
    "foot.R": "rightFoot",
    "toe.R": "rightToes",
    # Mixamo rig bone names
    "mixamorig:Hips": "hips",
    "mixamorig:Spine": "spine",
    "mixamorig:Spine1": "spine1",
    "mixamorig:Spine2": "chest",
    "mixamorig:Neck": "neck",
    "mixamorig:Head": "head",
    "mixamorig:LeftShoulder": "leftShoulder",
    "mixamorig:LeftArm": "leftUpperArm",
    "mixamorig:LeftForeArm": "leftLowerArm",
    "mixamorig:LeftHand": "leftHand",
    "mixamorig:RightShoulder": "rightShoulder",
    "mixamorig:RightArm": "rightUpperArm",
    "mixamorig:RightForeArm": "rightLowerArm",
    "mixamorig:RightHand": "rightHand",
    "mixamorig:LeftUpLeg": "leftUpperLeg",
    "mixamorig:LeftLeg": "leftLowerLeg",
    "mixamorig:LeftFoot": "leftFoot",
    "mixamorig:LeftToeBase": "leftToes",
    "mixamorig:RightUpLeg": "rightUpperLeg",
    "mixamorig:RightLeg": "rightLowerLeg",
    "mixamorig:RightFoot": "rightFoot",
    "mixamorig:RightToeBase": "rightToes",
}

_EYE_LEFT_OPEN_MESHES = frozenset({"Sclera", "Liner", "Liner.001", "Liner.002", "Liner.003", "Liner.005"})
_EYE_RIGHT_OPEN_MESHES = frozenset({"Sclera.001", "Liner.009", "Liner.010", "Liner.011", "Liner.012", "Liner.014"})
_IRIS_LEFT_MESHES = frozenset({"Amber", "Pupil", "Reflex", "Reflex.001", "Reflex.002", "Reflex.003", "Reflex.004"})
_IRIS_RIGHT_MESHES = frozenset({"Amber.001", "Pupil.001", "Reflex.005", "Reflex.006", "Reflex.007", "Reflex.008", "Reflex.009"})
_MOUTH_OPEN_MESHES = frozenset({"Open smile", "Tongue", "Teeth", "Lip"})

_PIGTAIL_RIGHT_MESHES = frozenset(f"Curl.{i:03d}" for i in range(11, 19))  # -X (viewer's left)
_PIGTAIL_LEFT_MESHES = frozenset(f"Curl.{i:03d}" for i in range(30, 38))   # +X (viewer's right)

_TOAST_BAG_BASES = frozenset({"D ring", "Link", "Lunchbox", "Crust", "Toast", "Screen", "Pixel", "Crumb"})
_BAGUETTE_BASES = frozenset({"Baguette", "Charging strip", "Clasp", "Rim", "Scabbard", "Score", "Tether"})
_SKIRT_BASES = frozenset({"Fold", "Knife pleat"})


def _base_name(name: str) -> str:
    return re.sub(r"\.\d{3}$", "", name)


def _smoothstep_arr(x: np.ndarray, edge0: float, edge1: float) -> np.ndarray:
    if abs(edge1 - edge0) < 1e-8:
        return (x >= edge1).astype(np.float32)
    t = np.clip((x - edge0) / (edge1 - edge0), 0.0, 1.0)
    return (t * t * (3.0 - 2.0 * t)).astype(np.float32)


def _merge_primitives(raw_list: list[tuple[LoadedPrimitive, ...]] | list[LoadedPrimitive]) -> list[LoadedPrimitive]:
    """Batch primitives with matching `(material_idx, is_face)` into single GPU buffers."""
    buckets: dict[tuple[int, bool], list[LoadedPrimitive]] = defaultdict(list)
    for p in raw_list:
        buckets[(p.material_idx, p.is_face)].append(p)

    merged: list[LoadedPrimitive] = []
    for (mat_idx, is_face), group in buckets.items():
        if len(group) == 1:
            merged.append(group[0])
            continue
        pos_l, norm_l, col_l, uv_l, j_l, w_l, idx_l = [], [], [], [], [], [], []
        v_off = 0
        for p in group:
            pos_l.append(p.pos)
            norm_l.append(p.norm)
            col_l.append(p.col)
            uv_l.append(p.uv if p.uv is not None else np.zeros((len(p.pos), 2), dtype=np.float32))
            j_l.append(p.joints)
            w_l.append(p.weights)
            idx_l.append(p.indices + v_off)
            v_off += len(p.pos)
        merged.append(
            LoadedPrimitive(
                pos=np.vstack(pos_l),
                norm=np.vstack(norm_l),
                col=np.vstack(col_l),
                joints=np.vstack(j_l),
                weights=np.vstack(w_l),
                indices=np.concatenate(idx_l).astype(np.uint32),
                material_idx=mat_idx,
                is_face=is_face,
                uv=np.vstack(uv_l),
            )
        )
    return merged


def _build_procedural_facial_parts(
    head_pos: tuple[float, float, float],
    mat_index_by_name: dict[str, int],
    face_pos: np.ndarray | None = None,
    face_col: np.ndarray | None = None,
) -> dict[str, LoadedFacialPart]:
    """Synthesize eyelid blink patches, happy ^ ^ eyes, and closed mouth matching Roxy's face surface."""
    skin_mat = mat_index_by_name.get("Airbrush • blush", mat_index_by_name.get("Peach porcelain", 0))
    ink_mat = mat_index_by_name.get("Espresso", 0)

    def _sample_face_colors(pos: np.ndarray) -> np.ndarray:
        n = len(pos)
        if face_pos is None or face_col is None or len(face_pos) == 0:
            return np.ones((n, 4), dtype=np.float32)
        # Match nearest front-facing skin vertex colors so mid-blink eyelids blend seamlessly
        diffs = pos[:, None, :] - face_pos[None, :, :]
        d2 = np.sum(diffs * diffs, axis=2)
        nearest = np.argmin(d2, axis=1)
        return face_col[nearest].astype(np.float32, copy=True)

    def _make_prim(
        pos: np.ndarray,
        norm: np.ndarray,
        idx: np.ndarray,
        pivot: np.ndarray,
        mat_idx: int,
        col: np.ndarray | None = None,
    ) -> LoadedPrimitive:
        n = len(pos)
        return LoadedPrimitive(
            pos=(pos - pivot[None, :]).astype(np.float32),
            norm=norm.astype(np.float32),
            col=col if col is not None else np.ones((n, 4), dtype=np.float32),
            joints=np.zeros((n, 4), dtype=np.float32),
            weights=np.tile(np.array([[1.0, 0.0, 0.0, 0.0]], dtype=np.float32), (n, 1)),
            indices=idx.astype(np.uint32),
            material_idx=mat_idx,
            is_face=False,
        )

    hx, hy, hz = head_pos
    parts: dict[str, LoadedFacialPart] = {}

    for side, patch_key, lash_key in (
        (-1, "part_eyelid_patch_left", "part_eyelid_left"),
        (1, "part_eyelid_patch_right", "part_eyelid_right"),
    ):
        pivot = _roxy_to_yup(side * 56.0, _face_y(side * 56.0, 397.0) - 2.4, 397.0)
        xs = [side * (26.0 + (99.0 - 26.0) * j / 14.0) for j in range(15)]
        zs = [397.0 + (457.0 - 397.0) * i / 10.0 for i in range(11)]
        p_pos, p_norm, p_idx = _build_grid_patch(xs, zs, -7.8)
        p_col = _sample_face_colors(p_pos)
        parts[patch_key] = LoadedFacialPart(
            name=patch_key,
            pivot_rel_head=(float(pivot[0] - hx), float(pivot[1] - hy), float(pivot[2] - hz)),
            primitives=[_make_prim(p_pos, p_norm, p_idx, pivot, skin_mat, col=p_col)],
        )

        lash_pts = []
        for j in range(7):
            u = j / 6.0
            x = side * (29.0 + (95.0 - 29.0) * u)
            z = 454.0 - 5.0 * math.sin(u * math.pi)
            r = 0.55 + 0.65 * math.sin(u * math.pi)
            lash_pts.append((x, _face_y(x, z) - 2.4, z, r))
        l_pos, l_norm, l_idx = _build_tube_mesh(lash_pts, 3.8)
        parts[lash_key] = LoadedFacialPart(
            name=lash_key,
            pivot_rel_head=(float(pivot[0] - hx), float(pivot[1] - hy), float(pivot[2] - hz)),
            primitives=[_make_prim(l_pos, l_norm, l_idx, pivot, ink_mat)],
        )

    for side, key in ((-1, "part_eye_happy_left"), (1, "part_eye_happy_right")):
        pivot = _roxy_to_yup(side * 56.0, _face_y(side * 56.0, 425.0) - 2.4, 425.0)
        arc_pts = []
        for j in range(9):
            u = j / 8.0
            x = side * (30.0 + (94.0 - 30.0) * u)
            z = 432.0 - 20.0 * (math.sin(u * math.pi) ** 0.85)
            r = 0.45 + 0.85 * math.sin(u * math.pi)
            arc_pts.append((x, _face_y(x, z) - 2.4, z, r))
        a_pos, a_norm, a_idx = _build_tube_mesh(arc_pts, 4.4)
        parts[key] = LoadedFacialPart(
            name=key,
            pivot_rel_head=(float(pivot[0] - hx), float(pivot[1] - hy), float(pivot[2] - hz)),
            primitives=[_make_prim(a_pos, a_norm, a_idx, pivot, ink_mat)],
        )

    m_pivot = np.array([0.0, 5.12, 0.35], dtype=np.float32)
    m_pts = []
    for j in range(9):
        u = j / 8.0
        x = -26.0 + 52.0 * u
        z = 493.0 + 6.5 * math.sin(u * math.pi)
        r = 0.35 + 0.65 * math.sin(u * math.pi)
        m_pts.append((x, _face_y(x, z) - 5.2, z, r))
    mp, mn, mi = _build_tube_mesh(m_pts, 2.1)
    parts["part_mouth_closed"] = LoadedFacialPart(
        name="part_mouth_closed",
        pivot_rel_head=(float(m_pivot[0] - hx), float(m_pivot[1] - hy), float(m_pivot[2] - hz)),
        primitives=[_make_prim(mp, mn, mi, m_pivot, ink_mat)],
    )
    return parts


def _resolve_fbx_texture(fbx_path: Path, rel_name: str, abs_name: str) -> Path | None:
    """Resolve an FBX Texture file reference relative to the FBX file or its `.fbm` folder."""
    base_dir = fbx_path.parent
    candidates: list[Path] = []
    for raw in (rel_name, abs_name):
        if not raw:
            continue
        cleaned = raw.replace("\\", "/")
        p = Path(cleaned)
        if p.is_absolute():
            candidates.append(p)
        else:
            candidates.append(base_dir / p)
        fname = p.name
        if fname:
            candidates.append(base_dir / f"{fbx_path.stem}.fbm" / fname)
            candidates.append(base_dir / fname)
    for cand in candidates:
        if cand.is_file():
            return cand
    return None


def load_fbx_model(path: Path) -> LoadedFBXModel:
    """Load a binary FBX character rig (e.g. `Roxy_Rigged2.fbx` or Mixamo/Tripo FBX) into GPU-ready batches."""
    top = _read_fbx_nodes(path.read_bytes())
    _, obj_children = top["Objects"]
    _, conn_children = top["Connections"]

    unit_scale_factor = 1.0
    if "GlobalSettings" in top:
        for sub in top["GlobalSettings"][1]:
            if sub[0] == "Properties70":
                for p in sub[2]:
                    if str(p[1][0]) == "UnitScaleFactor" and len(p[1]) > 4:
                        unit_scale_factor = float(p[1][4])

    models: dict[int, tuple[str, str, dict[str, tuple]]] = {}
    geoms: dict[int, tuple[str, list]] = {}
    mats_raw: dict[int, tuple[str, dict[str, tuple]]] = {}
    deformers: dict[int, tuple[str, str, list]] = {}
    textures_raw: dict[int, tuple[str, str, str]] = {}

    for cname, cprops, cch in obj_children:
        oid = int(cprops[0])
        if cname == "Model":
            pdict: dict[str, tuple] = {}
            for sub in cch:
                if sub[0] == "Properties70":
                    for p in sub[2]:
                        pdict[str(p[1][0])] = tuple(p[1][4:])
            models[oid] = (str(cprops[1]).removesuffix("::Model"), str(cprops[2]), pdict)
        elif cname == "Geometry":
            geoms[oid] = (str(cprops[1]).removesuffix("::Geometry"), cch)
        elif cname == "Material":
            mpdict: dict[str, tuple] = {}
            for sub in cch:
                if sub[0] == "Properties70":
                    for p in sub[2]:
                        mpdict[str(p[1][0])] = tuple(p[1][4:])
            mats_raw[oid] = (str(cprops[1]).removesuffix("::Material"), mpdict)
        elif cname == "Deformer":
            deformers[oid] = (str(cprops[1]).removesuffix("::SubDeformer").removesuffix("::Deformer"), str(cprops[2]), cch)
        elif cname == "Texture":
            rel_f = ""
            abs_f = ""
            for sub in cch:
                if sub[0] == "RelativeFilename" and sub[1]:
                    rel_f = str(sub[1][0])
                elif sub[0] == "FileName" and sub[1]:
                    abs_f = str(sub[1][0])
            textures_raw[oid] = (str(cprops[1]).removesuffix("::Texture"), rel_f, abs_f)

    parent_of: dict[int, int] = {}
    children_of: dict[int, list[int]] = defaultdict(list)
    geom_to_model: dict[int, int] = {}
    model_to_mats: dict[int, list[int]] = defaultdict(list)
    geom_to_skin: dict[int, int] = {}
    skin_to_clusters: dict[int, list[int]] = defaultdict(list)
    cluster_to_bone: dict[int, int] = {}
    mat_textures: dict[int, dict[str, Path]] = defaultdict(dict)

    for _, cp, _ in conn_children:
        ctype = cp[0]
        if ctype == "OP" and len(cp) >= 4:
            src, dst, prop_name = int(cp[1]), int(cp[2]), str(cp[3])
            if src in textures_raw and dst in mats_raw:
                _tname, rel_f, abs_f = textures_raw[src]
                resolved = _resolve_fbx_texture(path, rel_f, abs_f)
                if resolved is not None:
                    mat_textures[dst][prop_name] = resolved
            continue
        if ctype != "OO":
            continue
        src, dst = int(cp[1]), int(cp[2])
        if src in models and (dst in models or dst == 0):
            parent_of[src] = dst
            children_of[dst].append(src)
        elif src in geoms and dst in models:
            geom_to_model[src] = dst
        elif src in mats_raw and dst in models:
            model_to_mats[dst].append(src)
        elif src in deformers and dst in geoms:
            geom_to_skin[dst] = src
        elif src in deformers and dst in deformers:
            skin_to_clusters[dst].append(src)
        elif src in models and dst in deformers:
            cluster_to_bone[dst] = src

    # Evaluate world matrices in raw FBX units
    world_mats: dict[int, np.ndarray] = {}

    def _eval_world(oid: int) -> np.ndarray:
        if oid in world_mats:
            return world_mats[oid]
        if oid == 0:
            return np.eye(4, dtype=np.float64)
        _, _, pdict = models[oid]
        local = _fbx_local_mat4(pdict)
        w = _eval_world(parent_of.get(oid, 0)) @ local
        world_mats[oid] = w
        return w

    for oid in models:
        _eval_world(oid)

    is_roxy_rig = any(m[0] == "Roxy" for m in models.values())

    # Determine coordinate normalization (Roxy_Rigged2 uses fixed 0.01 cm->m; generic/Mixamo models auto-fit to ~6.20 height)
    if is_roxy_rig:
        coord_scale = 0.01
        coord_offset = np.zeros(3, dtype=np.float64)
    else:
        raw_scale = 0.01 if unit_scale_factor <= 1.5 else 1.0
        bb_min = np.array([math.inf, math.inf, math.inf], dtype=np.float64)
        bb_max = np.array([-math.inf, -math.inf, -math.inf], dtype=np.float64)
        for gid, (_gname, gcch) in geoms.items():
            mid = geom_to_model.get(gid)
            if mid is None:
                continue
            for sub in gcch:
                if sub[0] == "Vertices":
                    v = _decode_arr(sub[1][0]).reshape(-1, 3)
                    if len(v) > 0:
                        mw = world_mats[mid]
                        vw = ((v @ mw[:3, :3].T) + mw[:3, 3][None, :]) * raw_scale
                        bb_min = np.minimum(bb_min, vw.min(axis=0))
                        bb_max = np.maximum(bb_max, vw.max(axis=0))
                    break
        raw_h = float(bb_max[1] - bb_min[1])
        if math.isfinite(raw_h) and raw_h > 1e-4:
            target_h = 6.20
            norm_s = target_h / raw_h
            coord_scale = raw_scale * norm_s
            cx = 0.5 * float(bb_min[0] + bb_max[0])
            cz = 0.5 * float(bb_min[2] + bb_max[2])
            coord_offset = np.array([-cx * norm_s, -float(bb_min[1]) * norm_s, -cz * norm_s], dtype=np.float64)
        else:
            coord_scale = raw_scale
            coord_offset = np.zeros(3, dtype=np.float64)

    # Build ordered materials list + vertex-colored clones (for Cycles Paint materials)
    materials: list[LoadedMaterial] = []
    mat_id_to_idx: dict[int, int] = {}
    mat_idx_by_name: dict[str, int] = {}
    for mid_fbx, (mname, mp) in mats_raw.items():
        diff = mp.get("DiffuseColor", (1.0, 1.0, 1.0))
        em_col = mp.get("EmissiveColor", (0.0, 0.0, 0.0))
        em_fac = float(mp.get("EmissiveFactor", (0.0,))[0])
        sh_exp = float(mp.get("ShininessExponent", (25.0,))[0])
        ref_fac = float(mp.get("ReflectionFactor", (0.0,))[0])

        roughness = max(0.05, min(1.0, 1.0 - math.sqrt(max(0.0, sh_exp)) / 10.0))
        is_em = em_fac > 0.01 and any(float(v) > 0.01 for v in em_col[:3])
        emissive = (float(em_col[0]), float(em_col[1]), float(em_col[2])) if is_em else (0.0, 0.0, 0.0)

        tmap = mat_textures.get(mid_fbx, {})
        base_tex = tmap.get("DiffuseColor") or tmap.get("BaseColor")
        norm_tex = tmap.get("NormalMap") or tmap.get("Bump")
        rough_tex = tmap.get("ShininessExponent") or tmap.get("Roughness")
        metal_tex = tmap.get("ReflectionFactor") or tmap.get("Metallic")

        # When a baseColor texture is bound, keep base_color white so diffuse tint doesn't darken the texture
        bc = (1.0, 1.0, 1.0, 1.0) if base_tex is not None else (float(diff[0]), float(diff[1]), float(diff[2]), 1.0)

        idx = len(materials)
        materials.append(
            LoadedMaterial(
                name=mname,
                base_color=bc,
                roughness=roughness,
                metallic=max(0.0, min(1.0, ref_fac)),
                emissive=emissive,
                is_emissive=is_em,
                base_color_tex=base_tex,
                normal_tex=norm_tex,
                roughness_tex=rough_tex,
                metallic_tex=metal_tex,
            )
        )
        mat_id_to_idx[mid_fbx] = idx
        mat_idx_by_name[mname] = idx

    if not materials:
        materials.append(LoadedMaterial("default", (1.0, 1.0, 1.0, 1.0), 0.5, 0.0, (0.0, 0.0, 0.0), False))

    paint_mat_cache: dict[int, int] = {}

    def _get_paint_mat_idx(base_mat_idx: int) -> int:
        if base_mat_idx in paint_mat_cache:
            return paint_mat_cache[base_mat_idx]
        src = materials[base_mat_idx]
        new_idx = len(materials)
        materials.append(
            LoadedMaterial(
                name=src.name,
                base_color=(1.0, 1.0, 1.0, 1.0),
                roughness=src.roughness,
                metallic=src.metallic,
                emissive=src.emissive,
                is_emissive=src.is_emissive,
                base_color_tex=src.base_color_tex,
                normal_tex=src.normal_tex,
                roughness_tex=src.roughness_tex,
                metallic_tex=src.metallic_tex,
            )
        )
        paint_mat_cache[base_mat_idx] = new_idx
        return new_idx

    # Build canonical bone hierarchy from FBX LimbNodes + optional virtual secondary bones
    limb_oids = [oid for oid, (_n, mtype, _p) in models.items() if mtype == "LimbNode"]
    limb_oid_set = set(limb_oids)

    # Order bones top-down via BFS from root
    ordered_fbx_bones: list[int] = []
    root_limbs = [oid for oid in limb_oids if parent_of.get(oid, 0) not in limb_oid_set]
    queue = list(root_limbs)
    while queue:
        cur = queue.pop(0)
        ordered_fbx_bones.append(cur)
        for ch in children_of.get(cur, []):
            if ch in limb_oid_set:
                queue.append(ch)

    fbx_pos_m: dict[str, tuple[float, float, float]] = {}
    fbx_parent_canon: dict[str, str | None] = {}
    fbx_oid_to_canon: dict[int, str] = {}
    for oid in ordered_fbx_bones:
        raw_name = models[oid][0]
        cname = FBX_BONE_TO_CANON.get(raw_name, raw_name)
        fbx_oid_to_canon[oid] = cname
        pos = (world_mats[oid][:3, 3] * coord_scale + coord_offset).tolist()
        fbx_pos_m[cname] = (float(pos[0]), float(pos[1]), float(pos[2]))
        pid = parent_of.get(oid, 0)
        fbx_parent_canon[cname] = fbx_oid_to_canon.get(pid) if pid in limb_oid_set else None

    # Compute child-based tails for FBX bones
    children_canon: dict[str, list[str]] = defaultdict(list)
    for cname, pname in fbx_parent_canon.items():
        if pname is not None:
            children_canon[pname].append(cname)

    def _tail_for(cname: str) -> tuple[float, float, float]:
        hx, hy, hz = fbx_pos_m[cname]
        if cname == "head":
            if "mixamorig:HeadTop_End" in fbx_pos_m:
                return fbx_pos_m["mixamorig:HeadTop_End"]
            return (hx, hy + 0.72, hz)
        if cname == "hand":
            return (hx, hy - 0.25, hz)
        chs = children_canon.get(cname, [])
        if len(chs) == 1:
            return fbx_pos_m[chs[0]]
        if cname == "root":
            return (0.0, 0.55, 0.0)
        if cname == "hips":
            return fbx_pos_m.get("spine", (hx, hy + 0.35, hz))
        if cname == "chest":
            return fbx_pos_m.get("neck", (hx, hy + 0.50, hz))
        if cname == "leftHand":
            return fbx_pos_m.get("f_middle_01.L", fbx_pos_m.get("mixamorig:LeftHandMiddle1", (hx + 0.12, hy + 0.22, hz)))
        if cname == "rightHand":
            return fbx_pos_m.get("f_middle_01.R", fbx_pos_m.get("mixamorig:RightHandMiddle1", (hx - 0.20, hy - 0.18, hz + 0.05)))
        if cname.endswith(".L") and "f_middle_02.L" in fbx_pos_m and cname.endswith("_01.L"):
            return fbx_pos_m[cname.replace("_01.L", "_02.L")]
        if cname.endswith("_02.L") or cname.endswith("_02.R"):
            p = fbx_pos_m.get(fbx_parent_canon.get(cname, "") or "", (hx, hy, hz))
            return (hx + (hx - p[0]) * 0.7, hy + (hy - p[1]) * 0.7, hz + (hz - p[2]) * 0.7)
        if cname == "leftToes":
            return fbx_pos_m.get("mixamorig:LeftToe_End", (hx, hy - 0.04, hz + 0.20))
        if cname == "rightToes":
            return fbx_pos_m.get("mixamorig:RightToe_End", (hx, hy - 0.04, hz + 0.20))
        return (hx, hy + 0.18, hz)

    bone_specs_list: list[tuple[str, str | None, tuple[float, float, float], tuple[float, float, float]]] = []
    if "root" not in fbx_pos_m:
        bone_specs_list.append(("root", None, (0.0, 0.0, 0.0), (0.0, 0.55, 0.0)))
    for oid in ordered_fbx_bones:
        cname = fbx_oid_to_canon[oid]
        parent_name = fbx_parent_canon[cname]
        if parent_name is None and cname != "root":
            parent_name = "root"
        bone_specs_list.append((cname, parent_name, fbx_pos_m[cname], _tail_for(cname)))

    # Append 8 virtual secondary bones only for the legacy Roxy rig
    head_p = fbx_pos_m.get("head", (0.0, 5.04, 0.0))
    if is_roxy_rig:
        virtual_specs: tuple[tuple[str, str, tuple[float, float, float], tuple[float, float, float]], ...] = (
            ("leftPigtail1", "head", (0.42, 5.71, -0.05), (0.72, 5.15, -0.09)),
            ("leftPigtail2", "leftPigtail1", (0.72, 5.15, -0.09), (0.82, 4.42, -0.15)),
            ("rightPigtail1", "head", (-0.42, 5.71, -0.05), (-0.72, 5.15, -0.09)),
            ("rightPigtail2", "rightPigtail1", (-0.72, 5.15, -0.09), (-0.82, 4.42, -0.15)),
            ("halo", "head", (0.0, 6.05, 0.326), (0.0, 6.28, 0.326)),
            ("skirt", "hips", (0.0, 3.55, 0.0), (0.0, 2.65, 0.0)),
            ("toastBag", "hips", (-0.55, 3.60, 0.53), (-0.68, 3.25, 0.70)),
            ("baguette", "hips", (0.52, 3.40, 0.42), (0.68, 3.00, 0.45)),
        )
        bone_specs_list.extend(virtual_specs)
    bone_specs = tuple(bone_specs_list)
    bone_index_by_name = {b[0]: i for i, b in enumerate(bone_specs)}

    # Decode geometries, bind weights, and distribute into body / open-eyes / facial parts
    body_raw: list[LoadedPrimitive] = []
    eye_open_raw: dict[str, list[LoadedPrimitive]] = {"left": [], "right": []}
    facial_buckets: dict[str, list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, int]]] = defaultdict(list)

    for gid, (_gname, gcch) in geoms.items():
        mid = geom_to_model.get(gid)
        if mid is None:
            continue
        mname, _, _ = models[mid]
        pid = parent_of.get(mid, 0)
        parent_raw = models[pid][0] if pid in models else "root"
        parent_canon = FBX_BONE_TO_CANON.get(parent_raw, parent_raw)

        verts_raw: np.ndarray | None = None
        pvi_raw: np.ndarray | None = None
        norms_arr: np.ndarray | None = None
        norms_idx: np.ndarray | None = None
        norm_mapping = "ByVertice"
        norm_ref = "Direct"
        cols_arr: np.ndarray | None = None
        cols_idx: np.ndarray | None = None
        col_mapping = "ByPolygonVertex"
        col_ref = "Direct"
        uvs_arr: np.ndarray | None = None
        uvs_idx: np.ndarray | None = None
        uv_mapping = "ByPolygonVertex"
        uv_ref = "Direct"
        poly_mats: np.ndarray | None = None
        mat_mapping = "AllSame"

        for sub in gcch:
            sname = sub[0]
            if sname == "Vertices":
                verts_raw = _decode_arr(sub[1][0]).reshape(-1, 3)
            elif sname == "PolygonVertexIndex":
                pvi_raw = _decode_arr(sub[1][0])
            elif sname == "LayerElementNormal":
                for s2 in sub[2]:
                    if s2[0] == "Normals":
                        norms_arr = _decode_arr(s2[1][0]).reshape(-1, 3)
                    elif s2[0] == "NormalsIndex":
                        norms_idx = _decode_arr(s2[1][0])
                    elif s2[0] == "MappingInformationType":
                        norm_mapping = str(s2[1][0])
                    elif s2[0] == "ReferenceInformationType":
                        norm_ref = str(s2[1][0])
            elif sname == "LayerElementColor":
                for s2 in sub[2]:
                    if s2[0] == "Colors":
                        cols_arr = _decode_arr(s2[1][0]).reshape(-1, 4)
                    elif s2[0] == "ColorIndex":
                        cols_idx = _decode_arr(s2[1][0])
                    elif s2[0] == "MappingInformationType":
                        col_mapping = str(s2[1][0])
                    elif s2[0] == "ReferenceInformationType":
                        col_ref = str(s2[1][0])
            elif sname == "LayerElementUV" and uvs_arr is None:
                for s2 in sub[2]:
                    if s2[0] == "UV":
                        uvs_arr = _decode_arr(s2[1][0]).reshape(-1, 2)
                    elif s2[0] == "UVIndex":
                        uvs_idx = _decode_arr(s2[1][0])
                    elif s2[0] == "MappingInformationType":
                        uv_mapping = str(s2[1][0])
                    elif s2[0] == "ReferenceInformationType":
                        uv_ref = str(s2[1][0])
            elif sname == "LayerElementMaterial":
                for s2 in sub[2]:
                    if s2[0] == "Materials":
                        poly_mats = _decode_arr(s2[1][0])
                    elif s2[0] == "MappingInformationType":
                        mat_mapping = str(s2[1][0])

        if verts_raw is None or pvi_raw is None or len(verts_raw) == 0:
            continue

        # Transform mesh vertices & normals into canonical Y-up world bind meters
        mw = world_mats[mid]
        rot_m = mw[:3, :3]
        pos_w = ((verts_raw @ rot_m.T) + mw[:3, 3][None, :]) * coord_scale + coord_offset[None, :]
        if norms_arr is not None and len(norms_arr) > 0:
            n_w = norms_arr @ rot_m.T
            n_len = np.linalg.norm(n_w, axis=1, keepdims=True)
            n_w = n_w / np.where(n_len < 1e-8, 1.0, n_len)
        else:
            n_w = None

        u_pos, u_norm, u_col, u_uv, orig_v, tri_idx, tri_mats = _triangulate_fbx_geometry(
            pos_w,
            pvi_raw,
            n_w,
            norms_idx,
            norm_mapping,
            norm_ref,
            cols_arr,
            cols_idx,
            col_mapping,
            col_ref,
            poly_mats,
            mat_mapping,
            uvs_arr,
            uvs_idx,
            uv_mapping,
            uv_ref,
        )
        if len(tri_idx) == 0:
            continue

        n_u = len(u_pos)
        has_vcol = cols_arr is not None and len(cols_arr) > 0

        # Resolve per-vertex bone skinning (real FBX Skin deformers OR bone-parent/virtual secondary)
        if gid in geom_to_skin:
            skin_id = geom_to_skin[gid]
            n_orig = len(verts_raw)
            v_inf: list[list[tuple[int, float]]] = [[] for _ in range(n_orig)]
            for cl_id in skin_to_clusters.get(skin_id, []):
                bone_oid = cluster_to_bone.get(cl_id)
                if bone_oid is None:
                    continue
                b_canon = fbx_oid_to_canon.get(bone_oid)
                if b_canon is None or b_canon not in bone_index_by_name:
                    continue
                b_idx = bone_index_by_name[b_canon]
                c_idxs = c_wts = None
                for sub in deformers[cl_id][2]:
                    if sub[0] == "Indexes":
                        c_idxs = _decode_arr(sub[1][0])
                    elif sub[0] == "Weights":
                        c_wts = _decode_arr(sub[1][0])
                if c_idxs is None or c_wts is None:
                    continue
                for vi, wt in zip(c_idxs.tolist(), c_wts.tolist()):
                    if wt > 1e-6:
                        v_inf[vi].append((b_idx, wt))

            orig_j = np.zeros((n_orig, 4), dtype=np.float32)
            orig_w = np.zeros((n_orig, 4), dtype=np.float32)
            fallback_idx = float(bone_index_by_name.get(parent_canon, bone_index_by_name.get("hips", 0)))
            for vi, lst in enumerate(v_inf):
                if not lst:
                    orig_j[vi, 0] = fallback_idx
                    orig_w[vi, 0] = 1.0
                    continue
                if len(lst) > 4:
                    lst.sort(key=lambda x: -x[1])
                    lst = lst[:4]
                tot = sum(w for _, w in lst)
                inv_tot = 1.0 / tot if tot > 1e-8 else 1.0
                for slot, (bi, wt) in enumerate(lst):
                    orig_j[vi, slot] = float(bi)
                    orig_w[vi, slot] = float(wt * inv_tot)
            joints = orig_j[orig_v]
            weights = orig_w[orig_v]
        else:
            bname = _base_name(mname)
            joints = np.zeros((n_u, 4), dtype=np.float32)
            weights = np.zeros((n_u, 4), dtype=np.float32)

            if is_roxy_rig and mname in _PIGTAIL_RIGHT_MESHES:
                i1 = bone_index_by_name["rightPigtail1"]
                i2 = bone_index_by_name["rightPigtail2"]
                w2 = 1.0 - _smoothstep_arr(u_pos[:, 1], 4.92, 5.52)
                joints[:, 0], joints[:, 1] = float(i1), float(i2)
                weights[:, 0], weights[:, 1] = 1.0 - w2, w2
            elif is_roxy_rig and mname in _PIGTAIL_LEFT_MESHES:
                i1 = bone_index_by_name["leftPigtail1"]
                i2 = bone_index_by_name["leftPigtail2"]
                w2 = 1.0 - _smoothstep_arr(u_pos[:, 1], 4.92, 5.52)
                joints[:, 0], joints[:, 1] = float(i1), float(i2)
                weights[:, 0], weights[:, 1] = 1.0 - w2, w2
            elif is_roxy_rig and bname == "Light • outline":
                joints[:, 0] = float(bone_index_by_name["halo"])
                weights[:, 0] = 1.0
            elif is_roxy_rig and parent_canon == "hips" and (bname in _SKIRT_BASES or mname == "Lining.001"):
                i_hips = bone_index_by_name["hips"]
                i_skirt = bone_index_by_name["skirt"]
                w_sk = 1.0 - _smoothstep_arr(u_pos[:, 1], 3.30, 3.55)
                joints[:, 0], joints[:, 1] = float(i_hips), float(i_skirt)
                weights[:, 0], weights[:, 1] = 1.0 - w_sk, w_sk
            elif is_roxy_rig and parent_canon == "hips" and bname in _TOAST_BAG_BASES:
                joints[:, 0] = float(bone_index_by_name["toastBag"])
                weights[:, 0] = 1.0
            elif is_roxy_rig and parent_canon == "hips" and (bname in _BAGUETTE_BASES or mname in ("Pretzel.001", "Trim.002")):
                joints[:, 0] = float(bone_index_by_name["baguette"])
                weights[:, 0] = 1.0
            else:
                joints[:, 0] = float(bone_index_by_name.get(parent_canon, 0))
                weights[:, 0] = 1.0

        # Split triangles by material slot on this mesh
        m_list = model_to_mats.get(mid, [])
        tris_2d = tri_idx.reshape(-1, 3)
        for slot in np.unique(tri_mats):
            slot_i = int(slot)
            sub_tris = tris_2d[tri_mats == slot_i] if len(np.unique(tri_mats)) > 1 else tris_2d
            mat_fbx_id = m_list[slot_i] if slot_i < len(m_list) else (m_list[0] if m_list else -1)
            mat_idx = mat_id_to_idx.get(mat_fbx_id, 0)
            if has_vcol:
                mat_idx = _get_paint_mat_idx(mat_idx)

            flat_sub = sub_tris.ravel()
            # Compact vertex buffer if multi-material split
            if len(np.unique(tri_mats)) > 1:
                used_v, remapped = np.unique(flat_sub, return_inverse=True)
                p_pos, p_norm, p_col, p_uv = u_pos[used_v], u_norm[used_v], u_col[used_v], u_uv[used_v]
                p_j, p_w = joints[used_v], weights[used_v]
                p_idx = remapped.astype(np.uint32)
            else:
                p_pos, p_norm, p_col, p_uv, p_j, p_w, p_idx = (
                    u_pos,
                    u_norm,
                    u_col,
                    u_uv,
                    joints,
                    weights,
                    flat_sub.astype(np.uint32),
                )

            if is_roxy_rig and mname in _IRIS_LEFT_MESHES:
                facial_buckets["part_iris_left"].append((p_pos, p_norm, p_col, p_uv, p_idx, mat_idx))
            elif is_roxy_rig and mname in _IRIS_RIGHT_MESHES:
                facial_buckets["part_iris_right"].append((p_pos, p_norm, p_col, p_uv, p_idx, mat_idx))
            elif is_roxy_rig and mname in _MOUTH_OPEN_MESHES:
                facial_buckets["part_mouth_open"].append((p_pos, p_norm, p_col, p_uv, p_idx, mat_idx))
            elif is_roxy_rig and mname in _EYE_LEFT_OPEN_MESHES:
                eye_open_raw["left"].append(
                    LoadedPrimitive(p_pos, p_norm, p_col, p_j, p_w, p_idx, mat_idx, is_face=False, uv=p_uv)
                )
            elif is_roxy_rig and mname in _EYE_RIGHT_OPEN_MESHES:
                eye_open_raw["right"].append(
                    LoadedPrimitive(p_pos, p_norm, p_col, p_j, p_w, p_idx, mat_idx, is_face=False, uv=p_uv)
                )
            else:
                body_raw.append(
                    LoadedPrimitive(p_pos, p_norm, p_col, p_j, p_w, p_idx, mat_idx, is_face=(mname == "Roxy"), uv=p_uv)
                )

    # Build facial overlay parts + procedural eyelids/happy/closed mouth (legacy Roxy rig only)
    facial_parts: dict[str, LoadedFacialPart] = {}
    if is_roxy_rig:
        facial_pivots = {
            "part_iris_left": np.array([-0.168, 5.316, 0.35], dtype=np.float32),
            "part_iris_right": np.array([0.168, 5.316, 0.35], dtype=np.float32),
            "part_mouth_open": np.array([0.0, 5.10, 0.35], dtype=np.float32),
        }
        hx, hy, hz = head_p
        for pname, raw_items in facial_buckets.items():
            piv = facial_pivots[pname]
            prims = [
                LoadedPrimitive(
                    pos=(pos - piv[None, :]).astype(np.float32),
                    norm=norm.astype(np.float32),
                    col=col.astype(np.float32),
                    joints=np.zeros((len(pos), 4), dtype=np.float32),
                    weights=np.tile(np.array([[1.0, 0.0, 0.0, 0.0]], dtype=np.float32), (len(pos), 1)),
                    indices=idx.astype(np.uint32),
                    material_idx=mat_idx,
                    is_face=False,
                    uv=uv.astype(np.float32),
                )
                for pos, norm, col, uv, idx, mat_idx in raw_items
            ]
            facial_parts[pname] = LoadedFacialPart(
                name=pname,
                pivot_rel_head=(float(piv[0] - hx), float(piv[1] - hy), float(piv[2] - hz)),
                primitives=_merge_primitives(prims),
            )

        face_front_pos = None
        face_front_col = None
        face_prims = [p for p in body_raw if p.is_face and p.material_idx == mat_idx_by_name.get("Airbrush • blush", -1)]
        if face_prims:
            fp_pos = np.vstack([p.pos for p in face_prims])
            fp_col = np.vstack([p.col for p in face_prims])
            f_mask = (fp_pos[:, 2] > 0.15) & (fp_pos[:, 1] > 4.95) & (fp_pos[:, 1] < 5.55)
            if np.any(f_mask):
                face_front_pos = fp_pos[f_mask]
                face_front_col = fp_col[f_mask]

        facial_parts.update(_build_procedural_facial_parts(head_p, mat_idx_by_name, face_front_pos, face_front_col))

        part_anchors = {
            "head_top": (0.0, 1.32, 0.15),
            "eye_center": (0.0, 0.28, 0.35),
            "head_center": (0.0, 0.38, 0.05),
            "hp_left": (-0.45, 0.26, 0.05),
            "hp_right": (0.45, 0.26, 0.05),
            "toast": (-0.68, 3.25, 0.68),
            "baguette": (0.64, 3.05, 0.45),
        }
    else:
        head_top_y = max(0.85, float(_tail_for("head")[1] - head_p[1]) + 0.35) if "head" in fbx_pos_m else 1.2
        part_anchors = {
            "head_top": (0.0, head_top_y, 0.12),
            "eye_center": (0.0, head_top_y * 0.36, 0.30),
            "head_center": (0.0, head_top_y * 0.42, 0.05),
        }

    return LoadedFBXModel(
        bone_specs=bone_specs,
        materials=materials,
        body_primitives=_merge_primitives(body_raw),
        eye_open_primitives={k: _merge_primitives(v) for k, v in eye_open_raw.items()},
        facial_parts=facial_parts,
        part_anchors=part_anchors,
    )
