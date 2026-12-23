"""60 FPS OpenGL 3.3 Core renderer for the rigged 3D Roxy GLB model."""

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
from .physics import Particle, RigState

GL_FLOAT = 0x1406
GL_UNSIGNED_INT = 0x1405
GL_TRIANGLES = 0x0004
GL_COLOR_BUFFER_BIT = 0x4000
GL_DEPTH_BUFFER_BIT = 0x0100
GL_DEPTH_TEST = 0x0B71
GL_CULL_FACE = 0x0B44
GL_BACK = 0x0405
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
layout(location = 3) in vec3 aArmWeights;

uniform mat4 uModel;
uniform mat4 uViewProj;
uniform mat3 uNormalMat;
uniform float uUseArmSkin;
uniform mat4 uArmJoints[3];

out vec3 vWorldPos;
out vec3 vNormal;
out vec4 vColor;

void main() {
    vec4 localPos = vec4(aPos, 1.0);
    vec3 localNorm = aNormal;
    if (uUseArmSkin > 0.5) {
        mat4 sm = aArmWeights.x * uArmJoints[0]
                + aArmWeights.y * uArmJoints[1]
                + aArmWeights.z * uArmJoints[2];
        localPos = sm * localPos;
        localNorm = mat3(sm) * localNorm;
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
        // Amplify pink cheek vertex-paint blush when happy/petted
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

    // Studio 4-light rig matching Roxy.blend
    vec3 L1 = normalize(vec3(-0.55, 0.45, 0.72));  // Warm key softbox
    vec3 C1 = vec3(1.0, 0.87, 0.76) * 0.96;
    vec3 L2 = normalize(vec3(0.65, 0.18, 0.68));   // Cool bounce fill
    vec3 C2 = vec3(0.76, 0.85, 1.0) * 0.44;
    vec3 L3 = normalize(vec3(0.55, 0.55, -0.65));  // Honey rim light
    vec3 C3 = vec3(1.0, 0.75, 0.38) * 1.05;
    vec3 L4 = normalize(vec3(-0.62, 0.35, -0.65)); // Violet rim light
    vec3 C4 = vec3(0.74, 0.68, 1.0) * 0.55;

    vec3 diffuse_base = albedo * (1.0 - uMetallic * 0.75);
    vec3 f0 = mix(vec3(0.04), albedo, uMetallic);
    float spec_pow = mix(96.0, 8.0, clamp(uRoughness, 0.05, 1.0));
    float spec_strength = mix(0.45, 0.06, clamp(uRoughness, 0.05, 1.0));

    vec3 lit = albedo * vec3(0.22, 0.17, 0.22); // Soft twilight studio ambient

    // Key + fill with soft anime wrap
    float ndl1 = dot(N, L1);
    float wrap1 = smoothstep(-0.28, 0.88, ndl1) * 0.85 + max(ndl1, 0.0) * 0.15;
    vec3 H1 = normalize(L1 + V);
    float sp1 = pow(max(dot(N, H1), 0.0), spec_pow) * spec_strength;
    lit += diffuse_base * C1 * wrap1 + mix(f0, vec3(1.0), 0.35) * C1 * sp1 * max(ndl1 + 0.2, 0.0);

    float ndl2 = dot(N, L2);
    float wrap2 = smoothstep(-0.35, 0.9, ndl2);
    lit += diffuse_base * C2 * wrap2;

    // Back rims + Fresnel sheen
    float fresnel = pow(1.0 - max(dot(N, V), 0.0), 3.2);
    float rim3 = max(dot(N, L3), 0.0) * 0.55 + fresnel * max(dot(V, -L3) * 0.5 + 0.5, 0.0) * 0.75;
    float rim4 = max(dot(N, L4), 0.0) * 0.45 + fresnel * max(dot(V, -L4) * 0.5 + 0.5, 0.0) * 0.60;
    lit += (diffuse_base * 0.7 + f0 * 0.6) * (C3 * rim3 + C4 * rim4);

    // AgX-like highlight desaturation for bright glowing emissive cores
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
    float bloom_luma = max(bloom_srgb.r, max(bloom_srgb.g, bloom_srgb.b));
    float out_a = clamp(scene.a + bloom_luma * 0.85, 0.0, 1.0);
    // Output non-premultiplied RGB/A so QImage(Format_RGBA8888) composites cleanly
    vec3 out_rgb = scene.rgb * scene.a + bloom_srgb * (1.0 - scene.a * 0.35);
    vec3 unpremult = out_a > 0.002 ? clamp(out_rgb / out_a, 0.0, 1.0) : vec3(0.0);
    FragColor = vec4(unpremult, out_a);
}
"""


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
    """Loads rigged roxy_v2.glb and renders animated 60 FPS transparent frames via OpenGL."""

    canvas_w: int = 864
    canvas_h: int = 1152

    def __init__(self, model_path: Path = MODEL_3D_PATH) -> None:
        self.model_path = model_path
        self.feet_anchor = QPointF(self.canvas_w * 0.5, self.canvas_h * 0.932)

        self._materials: list[_MaterialData] = []
        self._nodes: list[_NodeData] = []
        self._root_nodes: list[int] = []
        self._node_by_name: dict[str, int] = {}
        self._mesh_primitives: dict[int, list[_PrimitiveGPU]] = {}
        self._raw_meshes: list[list[tuple[np.ndarray, np.ndarray, int]]] = []
        self._eye_open_raw: dict[str, list[tuple[np.ndarray, np.ndarray, int]]] = {"left": [], "right": []}
        self._eye_open_prims: dict[str, list[_PrimitiveGPU]] = {"left": [], "right": []}

        self._load_glb(model_path)

        # Offscreen OpenGL context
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

        self._fbo_size: tuple[int, int] = (0, 0)
        self._fbo_msaa: QOpenGLFramebufferObject | None = None
        self._fbo_scene: QOpenGLFramebufferObject | None = None
        self._fbo_glow_a: QOpenGLFramebufferObject | None = None
        self._fbo_glow_b: QOpenGLFramebufferObject | None = None
        self._fbo_out: QOpenGLFramebufferObject | None = None

        self._last_vp = QMatrix4x4()
        self._last_body_mat = QMatrix4x4()
        self._last_head_mat = QMatrix4x4()
        self._last_render_size = (self.canvas_w, self.canvas_h)

        self._init_gl()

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

        head_mesh_idx: int | None = None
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
                if nd.name == "head_mesh":
                    head_mesh_idx = nd.mesh_idx
                elif nd.name == "arm_left_mesh":
                    arm_left_mesh_idx = nd.mesh_idx
                elif nd.name == "arm_right_mesh":
                    arm_right_mesh_idx = nd.mesh_idx

        scenes = gltf.get("scenes", [])
        scene_idx = gltf.get("scene", 0)
        self._root_nodes = list(scenes[scene_idx].get("nodes", [])) if scenes else [0]

        for mesh_idx, mesh in enumerate(gltf.get("meshes", [])):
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

                if mesh_idx == arm_left_mesh_idx:
                    arm_w = self._compute_left_arm_weights(pos, mat_name)
                else:
                    arm_w = np.zeros((n_verts, 3), dtype=np.float32)
                    arm_w[:, 0] = 1.0

                interleaved = np.hstack([pos, norm, col, arm_w]).astype(np.float32)
                if "indices" in p:
                    indices = read_accessor(p["indices"]).astype(np.uint32).ravel()
                else:
                    indices = np.arange(n_verts, dtype=np.uint32)
                mat_idx = int(p.get("material", 0))
                mat_name = self._materials[mat_idx].name if mat_idx < len(self._materials) else ""

                # Split open-eye sclera & lashes out of head_mesh so they hide cleanly when eyes close
                if mesh_idx == head_mesh_idx and mat_name in ("Porcelain", "Espresso"):
                    tris = indices.reshape(-1, 3)
                    tri_x = pos[tris, 0].mean(axis=1)
                    for side_key, tri_mask in (("left", tri_x < 0.0), ("right", tri_x >= 0.0)):
                        side_tris = tris[tri_mask]
                        if len(side_tris):
                            self._eye_open_raw[side_key].append((interleaved, side_tris.ravel(), mat_idx))
                    continue

                prims.append((interleaved, indices, mat_idx))
            self._raw_meshes.append(prims)

        # Replace peace-sign right arm with relaxed mirrored left arm (without left-sleeve text/stripe)
        if arm_left_mesh_idx is not None and arm_right_mesh_idx is not None:
            relaxed_right: list[tuple[np.ndarray, np.ndarray, int]] = []
            for interleaved, indices, mat_idx in self._raw_meshes[arm_left_mesh_idx]:
                mat_name = self._materials[mat_idx].name if mat_idx < len(self._materials) else ""
                if mat_name == "Catchlight":
                    continue
                tris = indices.reshape(-1, 3)
                if mat_name == "Tangerine":
                    # Keep only the knit cuff at the wrist (y < -1.32), drop sleeve text base strip
                    tri_y = interleaved[tris, 1].mean(axis=1)
                    tris = tris[tri_y < -1.32]
                    if len(tris) == 0:
                        continue
                mirrored = interleaved.copy()
                mirrored[:, 0] = -mirrored[:, 0]
                mirrored[:, 3] = -mirrored[:, 3]
                relaxed_right.append((mirrored, tris[:, ::-1].ravel().copy(), mat_idx))
            self._raw_meshes[arm_right_mesh_idx] = relaxed_right

    @staticmethod
    def _compute_left_arm_weights(pos: np.ndarray, mat_name: str) -> np.ndarray:
        """Compute smooth `(w_shoulder, w_elbow, w_wrist)` weights in `part_arm_left` local space."""
        n = len(pos)
        w = np.zeros((n, 3), dtype=np.float32)
        if mat_name in ("Peach porcelain", "Brioche"):
            w[:, 2] = 1.0
            return w

        def _seg(a: np.ndarray, b: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
            ab = b - a
            len2 = float(np.dot(ab, ab))
            t = np.clip(((pos - a) @ ab) / len2, 0.0, 1.0)
            d = np.linalg.norm(pos - (a + t[:, None] * ab), axis=1)
            return d, t

        def _sstep(x: np.ndarray, e0: float, e1: float) -> np.ndarray:
            t = np.clip((x - e0) / (e1 - e0), 0.0, 1.0)
            return (t * t * (3.0 - 2.0 * t)).astype(np.float32)

        p_sh = np.array([0.0, 0.0, 0.0], dtype=np.float32)
        p_el = np.array([-0.36, -0.91, 0.12], dtype=np.float32)
        p_wr = np.array([-0.62, -1.42, 0.25], dtype=np.float32)
        p_tip = np.array([-1.00, -1.78, 0.37], dtype=np.float32)

        d_up, t_up = _seg(p_sh, p_el)
        d_fo, t_fo = _seg(p_el, p_wr)
        d_ha, _ = _seg(p_wr, p_tip)

        in_hand = (d_ha <= d_fo) & (d_ha <= d_up)
        in_fore = (~in_hand) & (d_fo <= d_up)
        in_upper = ~(in_hand | in_fore)

        w[in_hand, 2] = 1.0
        if np.any(in_upper):
            we = _sstep(t_up[in_upper], 0.72, 1.0) * 0.5
            w[in_upper, 0] = 1.0 - we
            w[in_upper, 1] = we
        if np.any(in_fore):
            tf = t_fo[in_fore]
            ws = (1.0 - _sstep(tf, 0.0, 0.28)) * 0.5
            ww = _sstep(tf, 0.68, 0.96)
            w[in_fore, 0] = ws
            w[in_fore, 1] = np.clip(1.0 - ws - ww, 0.0, 1.0)
            w[in_fore, 2] = ww
        return w

    @staticmethod
    def _arm_skin_matrices(node_name: str, state: RigState) -> list[QMatrix4x4]:
        """Compute local `[shoulder, elbow, wrist]` skinning matrices for `arm_left_mesh` or `arm_right_mesh`."""
        m_sh = QMatrix4x4()
        m_el = QMatrix4x4()
        m_wr = QMatrix4x4()
        if node_name == "arm_left_mesh":
            el_x, el_y, el_z = -0.36, -0.91, 0.12
            wr_x, wr_y, wr_z = -0.62, -1.42, 0.25
            el_rz = -state.arm_left_elbow_deg
            el_rx = state.arm_left_elbow_fwd_deg
            wr_rz = 0.0
        else:
            el_x, el_y, el_z = 0.36, -0.91, 0.12
            wr_x, wr_y, wr_z = 0.62, -1.42, 0.25
            el_rz = state.arm_right_elbow_deg
            el_rx = state.arm_right_elbow_fwd_deg
            wr_rz = state.arm_right_wrist_deg

        if el_rz != 0.0 or el_rx != 0.0 or wr_rz != 0.0:
            m_el.translate(el_x, el_y, el_z)
            m_el.rotate(el_rz, 0.0, 0.0, 1.0)
            m_el.rotate(el_rx, 1.0, 0.0, 0.0)
            m_el.translate(-el_x, -el_y, -el_z)

            m_wr.translate(el_x, el_y, el_z)
            m_wr.rotate(el_rz, 0.0, 0.0, 1.0)
            m_wr.rotate(el_rx, 1.0, 0.0, 0.0)
            m_wr.translate(wr_x - el_x, wr_y - el_y, wr_z - el_z)
            m_wr.rotate(wr_rz, 0.0, 0.0, 1.0)
            m_wr.translate(-wr_x, -wr_y, -wr_z)

        return [m_sh, m_el, m_wr]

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
                    "uUseArmSkin",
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
            self._u_arm_joints = [
                self._prog_main.uniformLocation(f"uArmJoints[{i}]") for i in range(3)
            ]
            self._u_blur = {
                n: self._prog_blur.uniformLocation(n)
                for n in ("uTex", "uDir")
            }
            self._u_comp = {
                n: self._prog_comp.uniformLocation(n)
                for n in ("uSceneTex", "uBloomTex", "uBloomStrength")
            }

            # Fullscreen quad for bloom/composite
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

            # Upload all mesh primitives to GPU
            stride = 13 * 4  # pos(3) + norm(3) + col(4) + arm_weights(3)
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
                    self._prog_main.setAttributeBuffer(3, GL_FLOAT, 40, 3, stride)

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

    def _node_local_matrix(self, node: _NodeData, state: RigState, t: float) -> tuple[QMatrix4x4, bool]:
        """Compute animated local transform and visibility for a rigged GLTF node."""
        mat = QMatrix4x4()
        mat.translate(*node.translation)
        visible = True
        name = node.name
        mood = state.mood

        if name == "part_body":
            mat.translate(state.body_sway_x * 0.08, state.body_jump * 0.34, 0.0)
            mat.rotate(-state.body_tilt_deg, 0.0, 0.0, 1.0)
            sy = (1.0 + state.breath * 0.011) * state.body_squash_y
            sxz = (1.0 - state.breath * 0.003) / math.sqrt(max(0.75, state.body_squash_y))
            mat.scale(sxz, sy, sxz)
        elif name == "part_arm_left":
            # Hanging left arm: negative Z-rotation lifts arm outward (-X)
            mat.rotate(-state.arm_left_deg, 0.0, 0.0, 1.0)
            mat.rotate(state.arm_left_fwd_deg, 1.0, 0.0, 0.0)
        elif name == "part_arm_right":
            # Peace-sign arm: positive Z-rotation raises/waves arm (+X/+Y)
            mat.rotate(state.arm_right_deg, 0.0, 0.0, 1.0)
            mat.rotate(state.arm_right_fwd_deg, 1.0, 0.0, 0.0)
        elif name == "part_toast_bag":
            mat.rotate(state.toast_swing_deg, 0.0, 0.0, 1.0)
            mat.rotate(state.toast_swing_deg * 0.35, 1.0, 0.0, 0.0)
        elif name == "part_baguette":
            mat.rotate(state.baguette_swing_deg, 0.0, 0.0, 1.0)
        elif name == "part_head":
            mat.translate(state.head_dx * 0.003, -state.head_dy * 0.003, 0.0)
            mat.rotate(state.look_x * 11.5, 0.0, 1.0, 0.0)
            mat.rotate(state.look_y * 7.5, 1.0, 0.0, 0.0)
            mat.rotate(-state.head_tilt_deg, 0.0, 0.0, 1.0)
        elif name == "part_pigtail_left":
            mat.rotate(-state.pigtail_left_deg, 0.0, 0.0, 1.0)
            mat.rotate(math.sin(t * 1.6) * 2.2, 1.0, 0.0, 0.0)
        elif name == "part_pigtail_right":
            mat.rotate(-state.pigtail_right_deg, 0.0, 0.0, 1.0)
            mat.rotate(math.sin(t * 1.6 + 0.5) * 2.2, 1.0, 0.0, 0.0)
        elif name == "part_halo":
            mat.translate(0.0, -state.halo_bob * 0.004, 0.0)
            mat.rotate(math.sin(t * 0.85) * 4.5, 0.0, 1.0, 0.0)
        elif name in ("part_iris_left", "part_iris_right"):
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

    def _draw_node_recursive(
        self,
        node_idx: int,
        parent_mat: QMatrix4x4,
        state: RigState,
        t: float,
        glow_only: bool,
    ) -> None:
        node = self._nodes[node_idx]
        local_mat, visible = self._node_local_matrix(node, state, t)
        if not visible:
            return
        world_mat = parent_mat * local_mat

        if node.name == "part_body":
            self._last_body_mat = world_mat
        elif node.name == "part_head":
            self._last_head_mat = world_mat
            um = self._u_main
            self._prog_main.setUniformValue(um["uModel"], world_mat)
            self._prog_main.setUniformValue(um["uNormalMat"], world_mat.normalMatrix())
            self._prog_main.setUniformValue(um["uBlushBoost"], 0.0)
            left_closed = state.mood in ("happy", "sleepy") or state.blink >= 0.72
            right_closed = state.mood in ("happy", "sleepy", "wink") or state.blink >= 0.72
            for side_key, is_closed in (("left", left_closed), ("right", right_closed)):
                if is_closed:
                    continue
                for prim in self._eye_open_prims[side_key]:
                    mat = self._materials[prim.material_idx]
                    if glow_only and not mat.is_emissive:
                        continue
                    self._prog_main.setUniformValue(
                        um["uBaseColor"], mat.base_color[0], mat.base_color[1], mat.base_color[2], mat.base_color[3]
                    )
                    self._prog_main.setUniformValue(um["uRoughness"], mat.roughness)
                    self._prog_main.setUniformValue(um["uMetallic"], mat.metallic)
                    self._prog_main.setUniformValue(um["uEmissive"], mat.emissive[0], mat.emissive[1], mat.emissive[2])
                    self._prog_main.setUniformValue(um["uEmissiveBoost"], 0.0)
                    prim.vao.bind()
                    self._gl.glDrawElements(GL_TRIANGLES, prim.index_count, GL_UNSIGNED_INT, _ZERO_PTR)
                    prim.vao.release()

        if node.mesh_idx is not None:
            prims = self._mesh_primitives.get(node.mesh_idx, ())
            um = self._u_main
            is_arm = node.name in ("arm_left_mesh", "arm_right_mesh")
            self._gl.glUniform1f(um["uUseArmSkin"], 1.0 if is_arm else 0.0)
            if is_arm:
                for ji, qm in enumerate(self._arm_skin_matrices(node.name, state)):
                    self._prog_main.setUniformValue(self._u_arm_joints[ji], qm)
            self._prog_main.setUniformValue(um["uModel"], world_mat)
            self._prog_main.setUniformValue(um["uNormalMat"], world_mat.normalMatrix())
            blush_boost = state.blush_alpha if node.name == "Roxy" else 0.0
            self._prog_main.setUniformValue(um["uBlushBoost"], float(blush_boost))

            for prim in prims:
                mat = self._materials[prim.material_idx]
                if glow_only and not mat.is_emissive:
                    continue
                self._prog_main.setUniformValue(
                    um["uBaseColor"], mat.base_color[0], mat.base_color[1], mat.base_color[2], mat.base_color[3]
                )
                self._prog_main.setUniformValue(um["uRoughness"], mat.roughness)
                self._prog_main.setUniformValue(um["uMetallic"], mat.metallic)
                self._prog_main.setUniformValue(um["uEmissive"], mat.emissive[0], mat.emissive[1], mat.emissive[2])
                boost = 0.0
                if mat.is_emissive:
                    if "Halo" in mat.name:
                        boost = 2.8 + 1.1 * state.halo_glow
                    elif "Filament" in mat.name:
                        boost = 2.5
                    else:
                        boost = 1.8
                self._prog_main.setUniformValue(um["uEmissiveBoost"], float(boost))

                prim.vao.bind()
                self._gl.glDrawElements(GL_TRIANGLES, prim.index_count, GL_UNSIGNED_INT, _ZERO_PTR)
                prim.vao.release()
            if is_arm:
                self._gl.glUniform1f(um["uUseArmSkin"], 0.0)

        for child_idx in node.children:
            self._draw_node_recursive(child_idx, world_mat, state, t, glow_only)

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

            # Camera framing with headroom for jump/halo bloom
            cam_pos = QVector3D(0.0, 3.26, 18.8)
            target = QVector3D(0.0, 3.22, 0.0)
            proj = QMatrix4x4()
            proj.perspective(22.5, w / float(h), 0.5, 60.0)
            view = QMatrix4x4()
            view.lookAt(cam_pos, target, QVector3D(0.0, 1.0, 0.0))
            vp = proj * view
            self._last_vp = vp
            self._last_render_size = (w, h)

            root_mat = QMatrix4x4()
            root_mat.rotate(yaw_deg + state.body_yaw_offset_deg, 0.0, 1.0, 0.0)

            # 1. Render main MSAA 3D scene
            self._fbo_msaa.bind()
            gl.glViewport(0, 0, w, h)
            gl.glClearColor(0.0, 0.0, 0.0, 0.0)
            gl.glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT)
            gl.glEnable(GL_DEPTH_TEST)
            gl.glDisable(GL_CULL_FACE)

            self._prog_main.bind()
            self._prog_main.setUniformValue(um["uViewProj"], vp)
            self._prog_main.setUniformValue(um["uCamPos"], cam_pos)
            self._prog_main.setUniformValue(um["uGlowOnly"], 0.0)
            for r_idx in self._root_nodes:
                self._draw_node_recursive(r_idx, root_mat, state, time_sec, glow_only=False)
            self._fbo_msaa.release()

            # Resolve MSAA -> plain texture
            QOpenGLFramebufferObject.blitFramebuffer(
                self._fbo_scene,
                QRect(0, 0, w, h),
                self._fbo_msaa,
                QRect(0, 0, w, h),
            )

            # 2. Render emissive glow pass at 1/3 resolution + separable blur
            gw, gh = self._fbo_glow_a.width(), self._fbo_glow_a.height()
            self._fbo_glow_a.bind()
            gl.glViewport(0, 0, gw, gh)
            gl.glClearColor(0.0, 0.0, 0.0, 0.0)
            gl.glClear(GL_COLOR_BUFFER_BIT)
            gl.glDisable(GL_DEPTH_TEST)

            self._prog_main.bind()
            self._prog_main.setUniformValue(um["uViewProj"], vp)
            self._prog_main.setUniformValue(um["uCamPos"], cam_pos)
            self._prog_main.setUniformValue(um["uGlowOnly"], 1.0)
            for r_idx in self._root_nodes:
                self._draw_node_recursive(r_idx, root_mat, state, time_sec, glow_only=True)
            self._fbo_glow_a.release()

            self._quad_vao.bind()
            self._prog_blur.bind()
            self._prog_blur.setUniformValue(ub["uTex"], 0)

            # Horizontal blur: glow_a -> glow_b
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

            # Vertical blur: glow_b -> glow_a
            self._fbo_glow_a.bind()
            gl.glBindTexture(GL_TEXTURE_2D, self._fbo_glow_b.texture())
            gl.glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE)
            gl.glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE)
            gl.glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR)
            gl.glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR)
            self._prog_blur.setUniformValue(ub["uDir"], 0.0, 1.8 / gh)
            gl.glDrawArrays(GL_TRIANGLES, 0, 6)
            self._fbo_glow_a.release()

            # 3. Composite scene + bloom into fbo_out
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
            self._prog_comp.setUniformValue(uc["uBloomStrength"], float(0.75 + 0.25 * state.halo_glow))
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
        return self._project_to_canvas(QVector3D(0.0, 0.30, 0.30), self._last_head_mat)

    def hit_zone(self, canvas_pt: QPointF) -> str:
        """Identify which 3D body part lies closest to the clicked canvas coordinate."""
        head_c = self._project_to_canvas(QVector3D(0.0, 0.42, 0.05), self._last_head_mat)
        hp_l = self._project_to_canvas(QVector3D(-0.48, 0.28, 0.0), self._last_head_mat)
        hp_r = self._project_to_canvas(QVector3D(0.48, 0.28, 0.0), self._last_head_mat)
        toast_c = self._project_to_canvas(QVector3D(-0.65, 3.25, 0.45), self._last_body_mat)
        bag_c = self._project_to_canvas(QVector3D(0.68, 3.05, 0.35), self._last_body_mat)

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
