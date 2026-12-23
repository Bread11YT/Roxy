"""60 FPS OpenGL 3.3 Core renderer for the humanoid-rigged 3D Roxy model."""

from __future__ import annotations

import json
import math
import struct
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import shiboken6
from PySide6.QtCore import QPointF, QRect, QRectF, Qt
from PySide6.QtGui import (
    QColor,
    QFont,
    QImage,
    QMatrix4x4,
    QOffscreenSurface,
    QOpenGLContext,
    QPainter,
    QPainterPath,
    QPen,
    QSurfaceFormat,
    QVector3D,
)
from PySide6.QtOpenGL import (
    QOpenGLBuffer,
    QOpenGLFramebufferObject,
    QOpenGLFramebufferObjectFormat,
    QOpenGLFunctions_3_3_Core,
    QOpenGLShader,
    QOpenGLShaderProgram,
    QOpenGLVertexArrayObject,
)

from .config import MODEL_3D_PATH
from .fbx_loader import load_fbx_model
from .physics import Particle, RigState
from .skeleton import MAX_BONES, Skeleton, SkeletonPose, compute_mesh_skinning

GL_FLOAT = 0x1406
GL_UNSIGNED_INT = 0x1405
GL_TRIANGLES = 0x0004
GL_COLOR_BUFFER_BIT = 0x4000
GL_DEPTH_BUFFER_BIT = 0x0100
GL_DEPTH_TEST = 0x0B71
GL_CULL_FACE = 0x0B44
GL_TEXTURE_2D = 0x0DE1
GL_TEXTURE_WRAP_S = 0x2802
GL_TEXTURE_WRAP_T = 0x2803
GL_CLAMP_TO_EDGE = 0x812F
GL_TEXTURE_MIN_FILTER = 0x2801
GL_TEXTURE_MAG_FILTER = 0x2800
GL_LINEAR = 0x2601
_ZERO_PTR = shiboken6.VoidPtr(0)

VERT_SRC = """#version 330 core
layout(location = 0) in vec3 aPos;
layout(location = 1) in vec3 aNormal;
layout(location = 2) in vec4 aColor;
layout(location = 3) in vec4 aJoints;
layout(location = 4) in vec4 aWeights;

uniform mat4 uModel;
uniform mat4 uViewProj;
uniform mat3 uNormalMat;
uniform float uUseSkinning;
uniform mat4 uJoints[56];

out vec3 vWorldPos;
out vec3 vNormal;
out vec4 vColor;

void main() {
    vec4 localPos = vec4(aPos, 1.0);
    vec3 localNorm = aNormal;
    if (uUseSkinning > 0.5) {
        mat4 skinMat =
            aWeights.x * uJoints[int(aJoints.x + 0.5)] +
            aWeights.y * uJoints[int(aJoints.y + 0.5)] +
            aWeights.z * uJoints[int(aJoints.z + 0.5)] +
            aWeights.w * uJoints[int(aJoints.w + 0.5)];
        localPos = skinMat * localPos;
        localNorm = mat3(skinMat) * localNorm;
    }
    vec4 wp = uModel * localPos;
    vWorldPos = wp.xyz;
    vNormal = normalize(uNormalMat * localNorm);
    vColor = aColor;
    gl_Position = uViewProj * wp;
}
"""

FRAG_SRC = """#version 330 core
in vec3 vWorldPos;
in vec3 vNormal;
in vec4 vColor;

uniform vec3 uCamPos;
uniform vec4 uBaseColor;
uniform float uRoughness;
uniform float uMetallic;
uniform vec3 uEmissive;
uniform float uEmissiveBoost;
uniform float uBlushBoost;
uniform float uGlowOnly;

out vec4 FragColor;

vec3 aces_tonemap(vec3 x) {
    float a = 2.51;
    float b = 0.03;
    float c = 2.43;
    float d = 0.59;
    float e = 0.14;
    return clamp((x * (a * x + b)) / (x * (c * x + d) + e), 0.0, 1.0);
}

void main() {
    vec3 albedo = uBaseColor.rgb * vColor.rgb;
    if (uBlushBoost > 0.001) {
        float pinkness = max(0.0, vColor.r - vColor.b);
        vec3 warm_blush = vec3(1.0, 0.34, 0.30);
        albedo = mix(albedo, warm_blush, clamp(pinkness * 2.2 * uBlushBoost, 0.0, 0.55));
    }

    vec3 em = uEmissive * uEmissiveBoost;
    if (uGlowOnly > 0.5) {
        float luma = dot(em, vec3(0.2126, 0.7152, 0.0722));
        if (luma < 0.05) {
            FragColor = vec4(0.0, 0.0, 0.0, 0.0);
        } else {
            FragColor = vec4(em * 0.75, 1.0);
        }
        return;
    }

    vec3 N = normalize(vNormal);
    if (!gl_FrontFacing) N = -N;
    vec3 V = normalize(uCamPos - vWorldPos);

    vec3 L1 = normalize(vec3(-0.55, 0.45, 0.72));
    vec3 C1 = vec3(1.0, 0.87, 0.76) * 0.96;
    vec3 L2 = normalize(vec3(0.65, 0.18, 0.68));
    vec3 C2 = vec3(0.76, 0.85, 1.0) * 0.44;
    vec3 L3 = normalize(vec3(0.55, 0.55, -0.65));
    vec3 C3 = vec3(1.0, 0.75, 0.38) * 1.05;
    vec3 L4 = normalize(vec3(-0.62, 0.35, -0.65));
    vec3 C4 = vec3(0.74, 0.68, 1.0) * 0.55;

    vec3 diffuse_base = albedo * (1.0 - uMetallic * 0.75);
    vec3 f0 = mix(vec3(0.04), albedo, uMetallic);
    float spec_pow = mix(96.0, 8.0, clamp(uRoughness, 0.05, 1.0));
    float spec_strength = mix(0.45, 0.06, clamp(uRoughness, 0.05, 1.0));

    vec3 lit = albedo * vec3(0.22, 0.17, 0.22);

    float ndl1 = dot(N, L1);
    float wrap1 = smoothstep(-0.28, 0.88, ndl1) * 0.85 + max(ndl1, 0.0) * 0.15;
    vec3 H1 = normalize(L1 + V);
    float sp1 = pow(max(dot(N, H1), 0.0), spec_pow) * spec_strength;
    lit += diffuse_base * C1 * wrap1 + mix(f0, vec3(1.0), 0.35) * C1 * sp1 * max(ndl1 + 0.2, 0.0);

    float ndl2 = dot(N, L2);
    float wrap2 = smoothstep(-0.35, 0.9, ndl2);
    lit += diffuse_base * C2 * wrap2;

    float fresnel = pow(1.0 - max(dot(N, V), 0.0), 3.2);
    float rim3 = max(dot(N, L3), 0.0) * 0.55 + fresnel * max(dot(V, -L3) * 0.5 + 0.5, 0.0) * 0.75;
    float rim4 = max(dot(N, L4), 0.0) * 0.45 + fresnel * max(dot(V, -L4) * 0.5 + 0.5, 0.0) * 0.60;
    lit += (diffuse_base * 0.7 + f0 * 0.6) * (C3 * rim3 + C4 * rim4);

    lit += em;
    float luma = dot(lit, vec3(0.2126, 0.7152, 0.0722));
    lit = mix(lit, vec3(luma) * vec3(1.0, 0.97, 0.90), smoothstep(1.1, 3.8, luma) * 0.55);
    vec3 tone = aces_tonemap(lit);
    vec3 srgb = pow(tone, vec3(1.0 / 2.2));
    FragColor = vec4(srgb, 1.0);
}
"""

QUAD_VERT_SRC = """#version 330 core
layout(location = 0) in vec2 aPos;
out vec2 vUv;
void main() {
    vUv = aPos * 0.5 + 0.5;
    gl_Position = vec4(aPos, 0.0, 1.0);
}
"""

BLUR_FRAG_SRC = """#version 330 core
in vec2 vUv;
uniform sampler2D uTex;
uniform vec2 uDir;
out vec4 FragColor;

void main() {
    float weights[5] = float[](0.227027, 0.1945946, 0.1216216, 0.054054, 0.016216);
    vec3 col = texture(uTex, vUv).rgb * weights[0];
    for (int i = 1; i < 5; ++i) {
        vec2 off = uDir * float(i);
        col += texture(uTex, vUv + off).rgb * weights[i];
        col += texture(uTex, vUv - off).rgb * weights[i];
    }
    FragColor = vec4(col, 1.0);
}
"""

COMPOSITE_FRAG_SRC = """#version 330 core
in vec2 vUv;
uniform sampler2D uSceneTex;
uniform sampler2D uBloomTex;
uniform float uBloomStrength;
out vec4 FragColor;

void main() {
    vec4 scene = texture(uSceneTex, vUv);
    vec3 bloom = texture(uBloomTex, vUv).rgb * uBloomStrength;
    vec3 bloom_srgb = pow(clamp(bloom, 0.0, 1.0), vec3(1.0 / 2.2));
    float bloom_a = max(bloom_srgb.r, max(bloom_srgb.g, bloom_srgb.b)) * 0.50;
    float out_a = clamp(scene.a + bloom_a * (1.0 - scene.a), 0.0, 1.0);
    // Output valid premultiplied RGBA matching Format_ARGB32_Premultiplied
    vec3 out_rgb = scene.rgb * scene.a + bloom_srgb * 0.50 * (1.0 - scene.a * 0.45);
    FragColor = vec4(clamp(out_rgb, vec3(0.0), vec3(out_a)), out_a);
}
"""

_SKINNED_NODE_NAMES = frozenset(
    {
        "body_mesh",
        "arm_left_mesh",
        "arm_right_mesh",
        "pigtail_left_mesh",
        "pigtail_right_mesh",
        "head_mesh",
        "Roxy",
        "halo_mesh",
        "toast_bag_mesh",
        "baguette_mesh",
    }
)


@dataclass
class _MaterialData:
    name: str
    base_color: tuple[float, float, float, float]
    roughness: float
    metallic: float
    emissive: tuple[float, float, float]
    is_emissive: bool


@dataclass
class _PrimitiveGPU:
    vao: QOpenGLVertexArrayObject
    vbo: QOpenGLBuffer
    ibo: QOpenGLBuffer
    index_count: int
    material_idx: int


@dataclass
class _NodeData:
    name: str
    translation: tuple[float, float, float]
    children: list[int]
    mesh_idx: int | None


class Character3DRenderer:
    """Loads the rigged 3D Roxy model (FBX/GLB), builds its humanoid skeleton, and renders 60 FPS via OpenGL."""

    canvas_w: int = 864
    canvas_h: int = 1152

    def __init__(self, model_path: Path = MODEL_3D_PATH) -> None:
        self.model_path = model_path
        self.feet_anchor = QPointF(self.canvas_w * 0.5, self.canvas_h * 0.932)
        self.skeleton = Skeleton()
        self.show_bones: bool = False

        self._materials: list[_MaterialData] = []
        self._nodes: list[_NodeData] = []
        self._root_nodes: list[int] = []
        self._node_by_name: dict[str, int] = {}
        self._mesh_primitives: dict[int, list[_PrimitiveGPU]] = {}
        self._raw_meshes: list[list[tuple[np.ndarray, np.ndarray, int]]] = []
        self._eye_open_raw: dict[str, list[tuple[np.ndarray, np.ndarray, int]]] = {"left": [], "right": []}
        self._eye_open_prims: dict[str, list[_PrimitiveGPU]] = {"left": [], "right": []}
        self._skinned_meshes: list[tuple[str, int]] = []
        self._facial_root_idx: int | None = None

        if model_path.suffix.lower() == ".fbx":
            self._load_fbx(model_path)
        else:
            self._load_glb(model_path)

        fmt = QSurfaceFormat()
        fmt.setVersion(3, 3)
        fmt.setProfile(QSurfaceFormat.OpenGLContextProfile.CoreProfile)
        fmt.setAlphaBufferSize(8)
        fmt.setDepthBufferSize(24)

        self._ctx = QOpenGLContext()
        self._ctx.setFormat(fmt)
        if not self._ctx.create():
            raise RuntimeError("Failed to create OpenGL 3.3 Core context for 3D companion")

        self._surface = QOffscreenSurface()
        self._surface.setFormat(self._ctx.format())
        self._surface.create()

        self._gl = QOpenGLFunctions_3_3_Core()
        self._prog_main: QOpenGLShaderProgram | None = None
        self._prog_blur: QOpenGLShaderProgram | None = None
        self._prog_comp: QOpenGLShaderProgram | None = None
        self._quad_vao: QOpenGLVertexArrayObject | None = None
        self._quad_vbo: QOpenGLBuffer | None = None
        self._u_joints: list[int] = []

        self._fbo_size: tuple[int, int] = (0, 0)
        self._fbo_msaa: QOpenGLFramebufferObject | None = None
        self._fbo_scene: QOpenGLFramebufferObject | None = None
        self._fbo_glow_a: QOpenGLFramebufferObject | None = None
        self._fbo_glow_b: QOpenGLFramebufferObject | None = None
        self._fbo_out: QOpenGLFramebufferObject | None = None

        self._last_vp = QMatrix4x4()
        self._last_body_mat = QMatrix4x4()
        self._last_head_mat = QMatrix4x4()
        self._last_toast_mat = QMatrix4x4()
        self._last_bag_mat = QMatrix4x4()
        self._last_bone_worlds: list[QMatrix4x4] = []
        self._last_render_size = (self.canvas_w, self.canvas_h)

        self._init_gl()

    def _load_fbx(self, path: Path) -> None:
        loaded = load_fbx_model(path)
        self.skeleton = Skeleton(loaded.bone_specs)

        for mat in loaded.materials:
            self._materials.append(
                _MaterialData(
                    name=mat.name,
                    base_color=mat.base_color,
                    roughness=mat.roughness,
                    metallic=mat.metallic,
                    emissive=mat.emissive,
                    is_emissive=mat.is_emissive,
                )
            )

        def _pack_prims(prims) -> list[tuple[np.ndarray, np.ndarray, int]]:
            packed: list[tuple[np.ndarray, np.ndarray, int]] = []
            for p in prims:
                interleaved = np.hstack([p.pos, p.norm, p.col, p.joints, p.weights]).astype(np.float32)
                packed.append((interleaved, p.indices, p.material_idx))
            return packed

        non_face_prims = [p for p in loaded.body_primitives if not p.is_face]
        face_prims = [p for p in loaded.body_primitives if p.is_face]

        self._raw_meshes.append(_pack_prims(non_face_prims))
        self._skinned_meshes.append(("body_mesh", 0))
        self._raw_meshes.append(_pack_prims(face_prims))
        self._skinned_meshes.append(("Roxy", 1))

        for side_key in ("left", "right"):
            self._eye_open_raw[side_key] = _pack_prims(loaded.eye_open_primitives.get(side_key, []))

        head_idx = len(self._nodes)
        head_child_indices: list[int] = []
        for pname, fpart in loaded.facial_parts.items():
            mesh_idx = len(self._raw_meshes)
            self._raw_meshes.append(_pack_prims(fpart.primitives))
            node_idx = len(self._nodes)
            self._nodes.append(
                _NodeData(
                    name=pname,
                    translation=fpart.pivot_rel_head,
                    children=[],
                    mesh_idx=mesh_idx,
                )
            )
            self._node_by_name[pname] = node_idx
            head_child_indices.append(node_idx)

        self._nodes.append(
            _NodeData(
                name="part_head",
                translation=self.skeleton.by_name["head"].head_pos,
                children=head_child_indices,
                mesh_idx=None,
            )
        )
        self._node_by_name["part_head"] = head_idx + len(head_child_indices)
        self._facial_root_idx = self._node_by_name["part_head"]
        self._root_nodes = [self._facial_root_idx]

    def _load_glb(self, path: Path) -> None:
        raw = path.read_bytes()
        magic, _ver, _length = struct.unpack_from("<III", raw, 0)
        if magic != 0x46546C67:
            raise ValueError(f"Invalid GLB file: {path}")
        c0_len, _ = struct.unpack_from("<II", raw, 12)
        gltf = json.loads(raw[20 : 20 + c0_len].decode("utf-8"))
        c1_len, _ = struct.unpack_from("<II", raw, 20 + c0_len)
        bin_buf = raw[28 + c0_len : 28 + c0_len + c1_len]

        accs = gltf["accessors"]
        bvs = gltf["bufferViews"]
        comp_dtype = {
            5120: np.int8,
            5121: np.uint8,
            5122: np.int16,
            5123: np.uint16,
            5125: np.uint32,
            5126: np.float32,
        }
        type_count = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4}

        def read_accessor(idx: int) -> np.ndarray:
            acc = accs[idx]
            bv = bvs[acc["bufferView"]]
            offset = bv.get("byteOffset", 0) + acc.get("byteOffset", 0)
            n = acc["count"]
            k = type_count[acc["type"]]
            dt = comp_dtype[acc["componentType"]]
            arr = np.frombuffer(bin_buf, dtype=dt, count=n * k, offset=offset)
            return arr.reshape(n, k) if k > 1 else arr

        for mat in gltf.get("materials", []):
            pbr = mat.get("pbrMetallicRoughness", {})
            bc = pbr.get("baseColorFactor", [1.0, 1.0, 1.0, 1.0])
            em = mat.get("emissiveFactor", [0.0, 0.0, 0.0])
            is_em = any(v > 0.01 for v in em)
            self._materials.append(
                _MaterialData(
                    name=mat.get("name", ""),
                    base_color=(float(bc[0]), float(bc[1]), float(bc[2]), float(bc[3])),
                    roughness=float(pbr.get("roughnessFactor", 0.5)),
                    metallic=float(pbr.get("metallicFactor", 0.0)),
                    emissive=(float(em[0]), float(em[1]), float(em[2])),
                    is_emissive=is_em,
                )
            )
        if not self._materials:
            self._materials.append(_MaterialData("default", (1, 1, 1, 1), 0.5, 0.0, (0, 0, 0), False))

        arm_left_mesh_idx: int | None = None
        arm_right_mesh_idx: int | None = None
        for idx, node in enumerate(gltf.get("nodes", [])):
            t = node.get("translation", [0.0, 0.0, 0.0])
            nd = _NodeData(
                name=node.get("name", f"node_{idx}"),
                translation=(float(t[0]), float(t[1]), float(t[2])),
                children=list(node.get("children", [])),
                mesh_idx=node.get("mesh"),
            )
            self._nodes.append(nd)
            self._node_by_name[nd.name] = idx
            if nd.mesh_idx is not None:
                if nd.name == "arm_left_mesh":
                    arm_left_mesh_idx = nd.mesh_idx
                elif nd.name == "arm_right_mesh":
                    arm_right_mesh_idx = nd.mesh_idx

        scenes = gltf.get("scenes", [])
        scene_idx = gltf.get("scene", 0)
        self._root_nodes = list(scenes[scene_idx].get("nodes", [])) if scenes else [0]
        self._facial_root_idx = self._node_by_name.get("part_head")

        mesh_node_info: dict[int, tuple[str, np.ndarray]] = {}

        def _walk_offsets(node_idx: int, acc_offset: np.ndarray) -> None:
            nd = self._nodes[node_idx]
            cur = acc_offset + np.array(nd.translation, dtype=np.float32)
            if nd.mesh_idx is not None:
                mesh_node_info[nd.mesh_idx] = (nd.name, cur)
                if nd.name in _SKINNED_NODE_NAMES:
                    self._skinned_meshes.append((nd.name, nd.mesh_idx))
            for ch in nd.children:
                _walk_offsets(ch, cur)

        for r_idx in self._root_nodes:
            _walk_offsets(r_idx, np.zeros(3, dtype=np.float32))

        # Step 1: decode raw geometry arrays per mesh
        decoded_meshes: list[list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, int]]] = []
        for mesh in gltf.get("meshes", []):
            prims = []
            for p in mesh.get("primitives", []):
                attrs = p["attributes"]
                pos = read_accessor(attrs["POSITION"]).astype(np.float32)
                n_verts = len(pos)
                if "NORMAL" in attrs:
                    norm = read_accessor(attrs["NORMAL"]).astype(np.float32)
                else:
                    norm = np.tile(np.array([[0.0, 1.0, 0.0]], dtype=np.float32), (n_verts, 1))

                if "COLOR_0" in attrs:
                    raw_col = read_accessor(attrs["COLOR_0"])
                    if raw_col.dtype == np.uint8:
                        col_f = raw_col.astype(np.float32) / 255.0
                    elif raw_col.dtype == np.uint16:
                        col_f = raw_col.astype(np.float32) / 65535.0
                    else:
                        col_f = raw_col.astype(np.float32)
                    if col_f.shape[1] == 3:
                        col = np.hstack([col_f, np.ones((n_verts, 1), dtype=np.float32)])
                    else:
                        col = col_f
                else:
                    col = np.ones((n_verts, 4), dtype=np.float32)

                if "indices" in p:
                    indices = read_accessor(p["indices"]).astype(np.uint32).ravel()
                else:
                    indices = np.arange(n_verts, dtype=np.uint32)
                mat_idx = int(p.get("material", 0))
                prims.append((pos, norm, col, indices, mat_idx))
            decoded_meshes.append(prims)

        # Step 2: replace peace-sign +X arm with relaxed mirrored -X arm (no backwards sleeve text)
        if arm_left_mesh_idx is not None and arm_right_mesh_idx is not None:
            relaxed_plus_x: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, int]] = []
            for pos, norm, col, indices, mat_idx in decoded_meshes[arm_left_mesh_idx]:
                mat_name = self._materials[mat_idx].name if mat_idx < len(self._materials) else ""
                if mat_name == "Catchlight":
                    continue
                tris = indices.reshape(-1, 3)
                if mat_name == "Tangerine":
                    tri_y = pos[tris, 1].mean(axis=1)
                    tris = tris[tri_y < -1.32]
                    if len(tris) == 0:
                        continue
                m_pos = pos.copy()
                m_pos[:, 0] = -m_pos[:, 0]
                m_norm = norm.copy()
                m_norm[:, 0] = -m_norm[:, 0]
                relaxed_plus_x.append((m_pos, m_norm, col, tris[:, ::-1].ravel().copy(), mat_idx))
            decoded_meshes[arm_right_mesh_idx] = relaxed_plus_x

        # Step 3: transform skinned meshes to bind world space, compute humanoid skin weights, and split open eyes
        for mesh_idx, raw_prims in enumerate(decoded_meshes):
            node_name, world_off = mesh_node_info.get(mesh_idx, ("", np.zeros(3, dtype=np.float32)))
            is_skinned = node_name in _SKINNED_NODE_NAMES
            prims = []
            for pos, norm, col, indices, mat_idx in raw_prims:
                n_verts = len(pos)
                mat_name = self._materials[mat_idx].name if mat_idx < len(self._materials) else ""
                if is_skinned:
                    pos_use = pos + world_off
                    joints, weights = compute_mesh_skinning(self.skeleton, node_name, pos_use, indices, mat_name)
                else:
                    pos_use = pos
                    joints = np.zeros((n_verts, 4), dtype=np.float32)
                    weights = np.zeros((n_verts, 4), dtype=np.float32)
                    weights[:, 0] = 1.0

                interleaved = np.hstack([pos_use, norm, col, joints, weights]).astype(np.float32)

                # Separate open-eye sclera & lashes out of head_mesh so they hide cleanly when eyes close
                if node_name == "head_mesh" and mat_name in ("Porcelain", "Espresso"):
                    tris = indices.reshape(-1, 3)
                    tri_x = pos_use[tris, 0].mean(axis=1)
                    for side_key, tri_mask in (("left", tri_x < 0.0), ("right", tri_x >= 0.0)):
                        side_tris = tris[tri_mask]
                        if len(side_tris):
                            self._eye_open_raw[side_key].append((interleaved, side_tris.ravel(), mat_idx))
                    continue

                prims.append((interleaved, indices, mat_idx))
            self._raw_meshes.append(prims)

    def _compile_prog(self, vsrc: str, fsrc: str) -> QOpenGLShaderProgram:
        prog = QOpenGLShaderProgram()
        if not prog.addShaderFromSourceCode(QOpenGLShader.ShaderTypeBit.Vertex, vsrc):
            raise RuntimeError(f"Vertex shader error: {prog.log()}")
        if not prog.addShaderFromSourceCode(QOpenGLShader.ShaderTypeBit.Fragment, fsrc):
            raise RuntimeError(f"Fragment shader error: {prog.log()}")
        if not prog.link():
            raise RuntimeError(f"Shader link error: {prog.log()}")
        return prog

    def _init_gl(self) -> None:
        if not self._ctx.makeCurrent(self._surface):
            raise RuntimeError("Failed to make OpenGL context current")
        try:
            if not self._gl.initializeOpenGLFunctions():
                raise RuntimeError("Failed to initialize OpenGL 3.3 Core functions")

            self._prog_main = self._compile_prog(VERT_SRC, FRAG_SRC)
            self._prog_blur = self._compile_prog(QUAD_VERT_SRC, BLUR_FRAG_SRC)
            self._prog_comp = self._compile_prog(QUAD_VERT_SRC, COMPOSITE_FRAG_SRC)

            self._u_main = {
                n: self._prog_main.uniformLocation(n)
                for n in (
                    "uModel",
                    "uViewProj",
                    "uNormalMat",
                    "uUseSkinning",
                    "uCamPos",
                    "uBaseColor",
                    "uRoughness",
                    "uMetallic",
                    "uEmissive",
                    "uEmissiveBoost",
                    "uBlushBoost",
                    "uGlowOnly",
                )
            }
            self._u_joints = [
                self._prog_main.uniformLocation(f"uJoints[{i}]") for i in range(MAX_BONES)
            ]
            self._u_blur = {n: self._prog_blur.uniformLocation(n) for n in ("uTex", "uDir")}
            self._u_comp = {
                n: self._prog_comp.uniformLocation(n)
                for n in ("uSceneTex", "uBloomTex", "uBloomStrength")
            }

            quad_verts = np.array([-1, -1, 1, -1, 1, 1, -1, -1, 1, 1, -1, 1], dtype=np.float32)
            self._quad_vao = QOpenGLVertexArrayObject()
            self._quad_vao.create()
            self._quad_vao.bind()
            self._quad_vbo = QOpenGLBuffer(QOpenGLBuffer.Type.VertexBuffer)
            self._quad_vbo.create()
            self._quad_vbo.bind()
            qb = quad_verts.tobytes()
            self._quad_vbo.allocate(qb, len(qb))
            self._prog_blur.bind()
            self._prog_blur.enableAttributeArray(0)
            self._prog_blur.setAttributeBuffer(0, GL_FLOAT, 0, 2, 8)
            self._quad_vao.release()

            stride = 18 * 4  # pos(3) + norm(3) + col(4) + joints(4) + weights(4)
            self._prog_main.bind()

            def _upload_prims(raw_prims: list[tuple[np.ndarray, np.ndarray, int]]) -> list[_PrimitiveGPU]:
                gpu_prims: list[_PrimitiveGPU] = []
                for interleaved, indices, mat_idx in raw_prims:
                    vao = QOpenGLVertexArrayObject()
                    vao.create()
                    vao.bind()

                    vbo = QOpenGLBuffer(QOpenGLBuffer.Type.VertexBuffer)
                    vbo.create()
                    vbo.bind()
                    vb = interleaved.tobytes()
                    vbo.allocate(vb, len(vb))

                    ibo = QOpenGLBuffer(QOpenGLBuffer.Type.IndexBuffer)
                    ibo.create()
                    ibo.bind()
                    ib = indices.tobytes()
                    ibo.allocate(ib, len(ib))

                    self._prog_main.enableAttributeArray(0)
                    self._prog_main.setAttributeBuffer(0, GL_FLOAT, 0, 3, stride)
                    self._prog_main.enableAttributeArray(1)
                    self._prog_main.setAttributeBuffer(1, GL_FLOAT, 12, 3, stride)
                    self._prog_main.enableAttributeArray(2)
                    self._prog_main.setAttributeBuffer(2, GL_FLOAT, 24, 4, stride)
                    self._prog_main.enableAttributeArray(3)
                    self._prog_main.setAttributeBuffer(3, GL_FLOAT, 40, 4, stride)
                    self._prog_main.enableAttributeArray(4)
                    self._prog_main.setAttributeBuffer(4, GL_FLOAT, 56, 4, stride)

                    vao.release()
                    gpu_prims.append(_PrimitiveGPU(vao, vbo, ibo, len(indices), mat_idx))
                return gpu_prims

            for m_idx, prims in enumerate(self._raw_meshes):
                self._mesh_primitives[m_idx] = _upload_prims(prims)
            for side_key, raw_prims in self._eye_open_raw.items():
                self._eye_open_prims[side_key] = _upload_prims(raw_prims)
                raw_prims.clear()
            self._raw_meshes.clear()
        finally:
            self._ctx.doneCurrent()

    def _ensure_fbos(self, w: int, h: int) -> None:
        if self._fbo_size == (w, h) and self._fbo_msaa is not None:
            return
        for attr in ("_fbo_msaa", "_fbo_scene", "_fbo_glow_a", "_fbo_glow_b", "_fbo_out"):
            old = getattr(self, attr)
            if old is not None:
                del old
                setattr(self, attr, None)

        msaa_fmt = QOpenGLFramebufferObjectFormat()
        msaa_fmt.setAttachment(QOpenGLFramebufferObject.Attachment.CombinedDepthStencil)
        msaa_fmt.setSamples(4)
        self._fbo_msaa = QOpenGLFramebufferObject(w, h, msaa_fmt)

        plain_fmt = QOpenGLFramebufferObjectFormat()
        plain_fmt.setAttachment(QOpenGLFramebufferObject.Attachment.NoAttachment)
        plain_fmt.setSamples(0)
        self._fbo_scene = QOpenGLFramebufferObject(w, h, plain_fmt)
        self._fbo_out = QOpenGLFramebufferObject(w, h, plain_fmt)

        gw = max(32, w // 3)
        gh = max(32, h // 3)
        self._fbo_glow_a = QOpenGLFramebufferObject(gw, gh, plain_fmt)
        self._fbo_glow_b = QOpenGLFramebufferObject(gw, gh, plain_fmt)
        self._fbo_size = (w, h)

    @staticmethod
    def _np_to_qmat(m: np.ndarray) -> QMatrix4x4:
        return QMatrix4x4(*m.ravel().tolist())

    def _resolve_pose(self, state: RigState, t: float) -> SkeletonPose:
        """Return `state.pose` or synthesize a humanoid pose from legacy `RigState` scalars."""
        if state.pose is not None and state.pose.bones:
            pose = state.pose
            min_thigh_rx = min(pose.get("leftUpperLeg").rot[0], pose.get("rightUpperLeg").rot[0])
            if min_thigh_rx < -3.0 and "skirt" not in pose.bones:
                out = SkeletonPose(bones=dict(pose.bones))
                flare = min(0.18, abs(min_thigh_rx) * 0.003)
                out.set(
                    "skirt",
                    rot=(min_thigh_rx * 0.78, 0.0, 0.0),
                    scale=(1.0 + flare, 1.0, 1.0 + flare),
                )
                return out
            return pose

        pose = SkeletonPose()
        pose.set(
            "hips",
            rot=(0.0, 0.0, -state.body_tilt_deg * 0.5),
            pos=(state.body_sway_x * 0.08, state.body_jump * 0.34, 0.0),
        )
        sy = (1.0 + state.breath * 0.011) * state.body_squash_y
        sxz = (1.0 - state.breath * 0.003) / math.sqrt(max(0.75, state.body_squash_y))
        pose.set("chest", rot=(0.0, 0.0, -state.body_tilt_deg * 0.5), scale=(sxz, sy, sxz))
        # -X = rightUpperArm, +X = leftUpperArm
        pose.set("rightUpperArm", rot=(state.arm_left_fwd_deg, 0.0, -state.arm_left_deg))
        pose.set("rightLowerArm", rot=(state.arm_left_elbow_fwd_deg, 0.0, -state.arm_left_elbow_deg))
        pose.set("leftUpperArm", rot=(state.arm_right_fwd_deg, 0.0, state.arm_right_deg))
        pose.set("leftLowerArm", rot=(state.arm_right_elbow_fwd_deg, 0.0, state.arm_right_elbow_deg))
        pose.set("leftHand", rot=(0.0, 0.0, state.arm_right_wrist_deg))
        pose.set("toastBag", rot=(state.toast_swing_deg * 0.35, 0.0, state.toast_swing_deg))
        pose.set("baguette", rot=(0.0, 0.0, state.baguette_swing_deg))
        pose.set(
            "head",
            rot=(state.look_y * 7.5, state.look_x * 11.5, -state.head_tilt_deg),
            pos=(state.head_dx * 0.003, -state.head_dy * 0.003, 0.0),
        )
        pose.set("rightPigtail1", rot=(math.sin(t * 1.6) * 2.2, 0.0, -state.pigtail_left_deg * 0.65))
        pose.set("rightPigtail2", rot=(math.sin(t * 1.6 + 0.4) * 2.0, 0.0, -state.pigtail_left_deg * 0.55))
        pose.set("leftPigtail1", rot=(math.sin(t * 1.6 + 0.5) * 2.2, 0.0, -state.pigtail_right_deg * 0.65))
        pose.set("leftPigtail2", rot=(math.sin(t * 1.6 + 0.9) * 2.0, 0.0, -state.pigtail_right_deg * 0.55))
        pose.set("halo", rot=(0.0, math.sin(t * 0.85) * 4.5, 0.0), pos=(0.0, -state.halo_bob * 0.004, 0.0))
        return pose

    def _facial_local_matrix(self, node: _NodeData, state: RigState) -> tuple[QMatrix4x4, bool]:
        """Compute local transform and visibility for facial overlays attached to `head`."""
        mat = QMatrix4x4()
        mat.translate(*node.translation)
        visible = True
        name = node.name
        mood = state.mood

        if name in ("part_iris_left", "part_iris_right"):
            if mood in ("happy", "sleepy") or (mood == "wink" and name == "part_iris_right") or state.blink >= 0.72:
                visible = False
            else:
                mat.translate(state.look_x * 0.015, -state.look_y * 0.014, 0.0)
                if mood == "surprised":
                    mat.scale(0.86, 0.86, 1.0)
        elif name == "part_eyelid_left":
            amt = 0.0 if mood == "happy" else (1.0 if mood == "sleepy" else state.blink)
            if amt <= 0.02:
                visible = False
            else:
                mat.translate(0.0, 0.0, 0.018)
                mat.scale(1.04, amt, 1.0)
        elif name == "part_eyelid_right":
            amt = 0.0 if mood == "happy" else (1.0 if mood in ("wink", "sleepy") else state.blink)
            if amt <= 0.02:
                visible = False
            else:
                mat.translate(0.0, 0.0, 0.018)
                mat.scale(1.04, amt, 1.0)
        elif name in ("part_eye_happy_left", "part_eye_happy_right"):
            visible = mood == "happy"
            if visible:
                mat.translate(0.0, 0.0, 0.016)
                mat.scale(1.04, 1.0, 1.0)
        elif name == "part_mouth_open":
            if state.mouth in ("neutral", "sleepy"):
                visible = False
            elif state.mouth == "cat":
                mat.scale(0.88, 0.62, 1.0)
            elif state.mouth == "surprised":
                mat.scale(0.82, 1.08, 1.0)
        elif name == "part_mouth_closed":
            visible = state.mouth in ("neutral", "sleepy")

        return mat, visible

    def _draw_prim_list(
        self,
        prims: list[_PrimitiveGPU],
        state: RigState,
        blush_boost: float,
        glow_only: bool,
    ) -> None:
        um = self._u_main
        self._gl.glUniform1f(um["uBlushBoost"], float(blush_boost))

        for prim in prims:
            mat = self._materials[prim.material_idx]
            if glow_only and not mat.is_emissive:
                continue
            self._prog_main.setUniformValue(
                um["uBaseColor"], mat.base_color[0], mat.base_color[1], mat.base_color[2], mat.base_color[3]
            )
            self._gl.glUniform1f(um["uRoughness"], float(mat.roughness))
            self._gl.glUniform1f(um["uMetallic"], float(mat.metallic))
            self._prog_main.setUniformValue(um["uEmissive"], mat.emissive[0], mat.emissive[1], mat.emissive[2])
            boost = 0.0
            if mat.is_emissive:
                if "Halo" in mat.name:
                    boost = 2.8 + 1.1 * state.halo_glow
                elif "Filament" in mat.name:
                    boost = 2.5
                else:
                    boost = 1.8
            self._gl.glUniform1f(um["uEmissiveBoost"], float(boost))

            prim.vao.bind()
            self._gl.glDrawElements(GL_TRIANGLES, prim.index_count, GL_UNSIGNED_INT, _ZERO_PTR)
            prim.vao.release()

    def _draw_facial_recursive(
        self,
        node_idx: int,
        parent_mat: QMatrix4x4,
        state: RigState,
        glow_only: bool,
    ) -> None:
        node = self._nodes[node_idx]
        if node.name in _SKINNED_NODE_NAMES:
            return
        local_mat, visible = self._facial_local_matrix(node, state)
        if not visible:
            return
        world_mat = parent_mat * local_mat

        if node.mesh_idx is not None:
            um = self._u_main
            self._prog_main.setUniformValue(um["uModel"], world_mat)
            self._prog_main.setUniformValue(um["uNormalMat"], world_mat.normalMatrix())
            prims = self._mesh_primitives.get(node.mesh_idx, [])
            self._draw_prim_list(prims, state, blush_boost=0.0, glow_only=glow_only)

        for child_idx in node.children:
            self._draw_facial_recursive(child_idx, world_mat, state, glow_only)

    def _draw_character(
        self,
        root_mat: QMatrix4x4,
        q_skin_mats: list[QMatrix4x4],
        head_world_mat: QMatrix4x4,
        state: RigState,
        glow_only: bool,
    ) -> None:
        um = self._u_main
        self._gl.glUniform1f(um["uUseSkinning"], 1.0)
        for i, qmat in enumerate(q_skin_mats):
            if self._u_joints[i] >= 0:
                self._prog_main.setUniformValue(self._u_joints[i], qmat)
        self._prog_main.setUniformValue(um["uModel"], root_mat)
        self._prog_main.setUniformValue(um["uNormalMat"], root_mat.normalMatrix())

        for node_name, mesh_idx in self._skinned_meshes:
            blush = state.blush_alpha if node_name == "Roxy" else 0.0
            self._draw_prim_list(self._mesh_primitives.get(mesh_idx, []), state, blush, glow_only)

        left_closed = state.mood in ("happy", "sleepy") or state.blink >= 0.72
        right_closed = state.mood in ("happy", "sleepy", "wink") or state.blink >= 0.72
        for side_key, is_closed in (("left", left_closed), ("right", right_closed)):
            if not is_closed:
                self._draw_prim_list(self._eye_open_prims[side_key], state, 0.0, glow_only)

        if self._facial_root_idx is not None:
            self._gl.glUniform1f(um["uUseSkinning"], 0.0)
            head_mat = root_mat * head_world_mat
            for ch in self._nodes[self._facial_root_idx].children:
                self._draw_facial_recursive(ch, head_mat, state, glow_only)

    def render_image(self, state: RigState, width: int, height: int, yaw_deg: float, time_sec: float) -> QImage:
        """Render animated 3D model into an RGBA QImage of exact pixel size (width x height)."""
        w = max(120, int(width))
        h = max(160, int(height))
        if not self._ctx.makeCurrent(self._surface):
            return QImage(w, h, QImage.Format.Format_RGBA8888)

        try:
            self._ensure_fbos(w, h)
            gl = self._gl
            um = self._u_main
            ub = self._u_blur
            uc = self._u_comp

            cam_pos = QVector3D(0.0, 3.26, 18.8)
            target = QVector3D(0.0, 3.22, 0.0)
            proj = QMatrix4x4()
            proj.perspective(22.5, w / float(h), 0.5, 60.0)
            view = QMatrix4x4()
            view.lookAt(cam_pos, target, QVector3D(0.0, 1.0, 0.0))
            vp = proj * view
            self._last_vp = vp
            self._last_render_size = (w, h)

            pose = self._resolve_pose(state, time_sec)
            use_pose_root_yaw = bool(state.pose is not None and state.pose.bones)
            root_mat = QMatrix4x4()
            root_mat.rotate(yaw_deg if use_pose_root_yaw else (yaw_deg + state.body_yaw_offset_deg), 0.0, 1.0, 0.0)

            world_mats, skin_mats = self.skeleton.compute_transforms(pose)
            q_world_mats = [self._np_to_qmat(m) for m in world_mats]
            q_skin_mats = [self._np_to_qmat(m) for m in skin_mats]
            while len(q_skin_mats) < MAX_BONES:
                q_skin_mats.append(QMatrix4x4())

            self._last_bone_worlds = [root_mat * wm for wm in q_world_mats]
            head_idx = self.skeleton.index_of("head")
            hips_idx = self.skeleton.index_of("hips")
            toast_idx = self.skeleton.index_of("toastBag")
            bag_idx = self.skeleton.index_of("baguette")
            head_world = q_world_mats[head_idx]
            self._last_head_mat = root_mat * head_world
            self._last_body_mat = root_mat * q_skin_mats[hips_idx]
            self._last_toast_mat = root_mat * q_skin_mats[toast_idx]
            self._last_bag_mat = root_mat * q_skin_mats[bag_idx]

            # 1. Main MSAA 3D pass
            self._fbo_msaa.bind()
            gl.glViewport(0, 0, w, h)
            gl.glClearColor(0.0, 0.0, 0.0, 0.0)
            gl.glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT)
            gl.glEnable(GL_DEPTH_TEST)
            gl.glDisable(GL_CULL_FACE)

            self._prog_main.bind()
            self._prog_main.setUniformValue(um["uViewProj"], vp)
            self._prog_main.setUniformValue(um["uCamPos"], cam_pos)
            gl.glUniform1f(um["uGlowOnly"], 0.0)
            self._draw_character(root_mat, q_skin_mats, head_world, state, glow_only=False)
            self._fbo_msaa.release()

            QOpenGLFramebufferObject.blitFramebuffer(
                self._fbo_scene,
                QRect(0, 0, w, h),
                self._fbo_msaa,
                QRect(0, 0, w, h),
            )

            # 2. Emissive glow pass + separable blur
            gw, gh = self._fbo_glow_a.width(), self._fbo_glow_a.height()
            self._fbo_glow_a.bind()
            gl.glViewport(0, 0, gw, gh)
            gl.glClearColor(0.0, 0.0, 0.0, 0.0)
            gl.glClear(GL_COLOR_BUFFER_BIT)
            gl.glDisable(GL_DEPTH_TEST)

            self._prog_main.bind()
            self._prog_main.setUniformValue(um["uViewProj"], vp)
            self._prog_main.setUniformValue(um["uCamPos"], cam_pos)
            gl.glUniform1f(um["uGlowOnly"], 1.0)
            self._draw_character(root_mat, q_skin_mats, head_world, state, glow_only=True)
            self._fbo_glow_a.release()

            self._quad_vao.bind()
            self._prog_blur.bind()
            self._prog_blur.setUniformValue(ub["uTex"], 0)

            self._fbo_glow_b.bind()
            gl.glActiveTexture(0x84C0)
            gl.glBindTexture(GL_TEXTURE_2D, self._fbo_glow_a.texture())
            gl.glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE)
            gl.glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE)
            gl.glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR)
            gl.glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR)
            self._prog_blur.setUniformValue(ub["uDir"], 1.8 / gw, 0.0)
            gl.glDrawArrays(GL_TRIANGLES, 0, 6)
            self._fbo_glow_b.release()

            self._fbo_glow_a.bind()
            gl.glBindTexture(GL_TEXTURE_2D, self._fbo_glow_b.texture())
            gl.glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE)
            gl.glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE)
            gl.glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR)
            gl.glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR)
            self._prog_blur.setUniformValue(ub["uDir"], 0.0, 1.8 / gh)
            gl.glDrawArrays(GL_TRIANGLES, 0, 6)
            self._fbo_glow_a.release()

            # 3. Composite scene + bloom
            self._fbo_out.bind()
            gl.glViewport(0, 0, w, h)
            gl.glClearColor(0.0, 0.0, 0.0, 0.0)
            gl.glClear(GL_COLOR_BUFFER_BIT)
            self._prog_comp.bind()
            gl.glActiveTexture(0x84C0)
            gl.glBindTexture(GL_TEXTURE_2D, self._fbo_scene.texture())
            gl.glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR)
            gl.glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR)
            gl.glActiveTexture(0x84C1)
            gl.glBindTexture(GL_TEXTURE_2D, self._fbo_glow_a.texture())
            gl.glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR)
            gl.glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR)
            self._prog_comp.setUniformValue(uc["uSceneTex"], 0)
            self._prog_comp.setUniformValue(uc["uBloomTex"], 1)
            gl.glUniform1f(uc["uBloomStrength"], float(0.75 + 0.25 * state.halo_glow))
            gl.glDrawArrays(GL_TRIANGLES, 0, 6)
            self._quad_vao.release()

            img = self._fbo_out.toImage(True)
            self._fbo_out.release()
            return img
        finally:
            self._ctx.doneCurrent()

    def _project_to_canvas(self, local_pt: QVector3D, mat: QMatrix4x4) -> QPointF:
        ndc = (self._last_vp * mat).map(local_pt)
        cx = (ndc.x() * 0.5 + 0.5) * self.canvas_w
        cy = (1.0 - (ndc.y() * 0.5 + 0.5)) * self.canvas_h
        return QPointF(cx, cy)

    def head_anchor_canvas(self) -> QPointF:
        return self._project_to_canvas(QVector3D(0.0, 1.32, 0.15), self._last_head_mat)

    def eye_center_canvas(self) -> QPointF:
        return self._project_to_canvas(QVector3D(0.0, 0.28, 0.35), self._last_head_mat)

    def hit_zone(self, canvas_pt: QPointF) -> str:
        """Identify which 3D body part lies closest to the clicked canvas coordinate."""
        head_c = self._project_to_canvas(QVector3D(0.0, 0.38, 0.05), self._last_head_mat)
        hp_l = self._project_to_canvas(QVector3D(-0.45, 0.26, 0.05), self._last_head_mat)
        hp_r = self._project_to_canvas(QVector3D(0.45, 0.26, 0.05), self._last_head_mat)
        toast_c = self._project_to_canvas(QVector3D(-0.68, 3.25, 0.68), self._last_toast_mat)
        bag_c = self._project_to_canvas(QVector3D(0.64, 3.05, 0.45), self._last_bag_mat)

        def dist(a: QPointF, b: QPointF) -> float:
            return math.hypot(a.x() - b.x(), a.y() - b.y())

        if min(dist(canvas_pt, hp_l), dist(canvas_pt, hp_r)) <= 42.0:
            return "headphones"
        if dist(canvas_pt, head_c) <= 105.0:
            return "head"
        if dist(canvas_pt, toast_c) <= 58.0:
            return "toast"
        if dist(canvas_pt, bag_c) <= 68.0:
            return "baguette"
        return "body"

    def _draw_particle(self, painter: QPainter, p: Particle) -> None:
        progress = p.age / max(0.01, p.lifetime)
        alpha = math.sin(min(1.0, progress * 3.5) * math.pi * 0.5) * max(0.0, 1.0 - progress ** 1.6)
        if alpha <= 0.02:
            return

        painter.save()
        painter.setOpacity(alpha)
        painter.translate(p.x, p.y)

        if p.kind == "sparkle":
            s = p.size * (0.7 + 0.3 * math.sin(p.age * 8.0 + p.phase)) * 0.5
            star = QPainterPath()
            star.moveTo(0, -s)
            star.quadTo(0, 0, s, 0)
            star.quadTo(0, 0, 0, s)
            star.quadTo(0, 0, -s, 0)
            star.quadTo(0, 0, 0, -s)
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(QColor(255, 214, 96))
            painter.drawPath(star)
        elif p.kind == "heart":
            s = p.size * 0.48
            heart = QPainterPath()
            heart.moveTo(0, s * 0.7)
            heart.cubicTo(-s * 1.3, -s * 0.2, -s * 0.65, -s * 1.15, 0, -s * 0.35)
            heart.cubicTo(s * 0.65, -s * 1.15, s * 1.3, -s * 0.2, 0, s * 0.7)
            painter.setPen(QPen(QColor(255, 195, 210), 1.0))
            painter.setBrush(QColor(255, 118, 148))
            painter.drawPath(heart)
        elif p.kind == "note":
            font = QFont("Segoe UI Symbol", int(p.size), QFont.Weight.Bold)
            painter.setFont(font)
            painter.setPen(QColor(255, 200, 80))
            painter.drawText(QRectF(-16, -16, 32, 32), Qt.AlignmentFlag.AlignCenter, "♪")
        elif p.kind == "z":
            font = QFont("Segoe UI", int(p.size * (0.8 + 0.3 * progress)), QFont.Weight.Bold)
            painter.setFont(font)
            painter.setPen(QColor(255, 224, 130))
            painter.drawText(QRectF(-16, -16, 32, 32), Qt.AlignmentFlag.AlignCenter, "z")

        painter.restore()

    def _draw_debug_bones(self, painter: QPainter) -> None:
        """Overlay humanoid skeleton lines and joint dots for authoring/debugging animations."""
        painter.save()
        pts = [self._project_to_canvas(QVector3D(0.0, 0.0, 0.0), m) for m in self._last_bone_worlds]
        painter.setPen(QPen(QColor(80, 235, 255, 220), 2.5))
        for bone in self.skeleton.bones:
            if bone.parent_idx is not None:
                painter.drawLine(pts[bone.parent_idx], pts[bone.index])
            else:
                tail_local = QVector3D(*bone.tail_pos) - QVector3D(*bone.head_pos)
                tail_pt = self._project_to_canvas(tail_local, self._last_bone_worlds[bone.index])
                painter.drawLine(pts[bone.index], tail_pt)
        painter.setPen(QPen(QColor(20, 20, 28, 230), 1.5))
        painter.setBrush(QColor(255, 196, 56, 240))
        for pt in pts:
            painter.drawEllipse(pt, 4.5, 4.5)
        painter.restore()

    def render(
        self,
        painter: QPainter,
        state: RigState,
        scale: float,
        yaw_deg: float = -10.5,
        time_sec: float = 0.0,
    ) -> None:
        """Render the 3D character and 2D particle overlay into painter."""
        target_w = max(120, int(round(self.canvas_w * scale)))
        target_h = max(160, int(round(self.canvas_h * scale)))
        dpr = max(1.0, float(painter.device().devicePixelRatioF()))
        px_w = int(round(target_w * dpr))
        px_h = int(round(target_h * dpr))

        img = self.render_image(state, px_w, px_h, yaw_deg=yaw_deg, time_sec=time_sec)
        painter.save()
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, True)
        painter.drawImage(QRectF(0.0, 0.0, float(target_w), float(target_h)), img)

        painter.scale(scale, scale)
        if self.show_bones and self._last_bone_worlds:
            self._draw_debug_bones(painter)
        for particle in state.particles:
            self._draw_particle(painter, particle)
        painter.restore()

    def cleanup(self) -> None:
        """Release GPU resources cleanly."""
        if not self._ctx.makeCurrent(self._surface):
            return
        try:
            for attr in ("_fbo_msaa", "_fbo_scene", "_fbo_glow_a", "_fbo_glow_b", "_fbo_out"):
                obj = getattr(self, attr)
                if obj is not None:
                    del obj
                    setattr(self, attr, None)
            for prims in list(self._mesh_primitives.values()) + list(self._eye_open_prims.values()):
                for p in prims:
                    p.vao.destroy()
                    p.vbo.destroy()
                    p.ibo.destroy()
            self._mesh_primitives.clear()
            self._eye_open_prims = {"left": [], "right": []}
            if self._quad_vao is not None:
                self._quad_vao.destroy()
            if self._quad_vbo is not None:
                self._quad_vbo.destroy()
        finally:
            self._ctx.doneCurrent()
