"""Standard VRM-compatible humanoid skeleton, mesh skinning, keyframe clips, and VRMA/GLB loader."""

from __future__ import annotations

import bisect
import json
import math
import struct
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .config import ASSETS_DIR

MAX_BONES = 80

# Standard VRM 1.0 Humanoid bone hierarchy + Roxy_Rigged2.fbx skeleton + secondary bones in Y-up space (+Z forward).
# Anatomical convention: +X = character's Left (viewer's right), -X = character's Right (viewer's left).
# Tuple format: (bone_name, parent_name, head_world_pos, tail_world_pos)
ROXY_HUMANOID_BONES: tuple[
    tuple[str, str | None, tuple[float, float, float], tuple[float, float, float]], ...
] = (
    ("root", None, (0.0, 0.0, 0.0), (0.0, 0.55, 0.0)),
    ("hips", "root", (0.0, 3.30, 0.0), (0.0, 3.63, 0.0)),
    ("spine", "hips", (0.0, 3.63, 0.0), (0.0, 4.08, 0.0)),
    ("chest", "spine", (0.0, 4.08, 0.0), (0.0, 4.725, 0.0)),
    ("neck", "chest", (0.0, 4.725, 0.0), (0.0, 5.04, -0.009)),
    ("head", "neck", (0.0, 5.04, -0.009), (0.0, 5.76, -0.009)),
    # Secondary head props
    ("leftPigtail1", "head", (0.42, 5.71, -0.05), (0.72, 5.15, -0.09)),
    ("leftPigtail2", "leftPigtail1", (0.72, 5.15, -0.09), (0.82, 4.42, -0.15)),
    ("rightPigtail1", "head", (-0.42, 5.71, -0.05), (-0.72, 5.15, -0.09)),
    ("rightPigtail2", "rightPigtail1", (-0.72, 5.15, -0.09), (-0.82, 4.42, -0.15)),
    ("halo", "head", (0.0, 6.05, 0.326), (0.0, 6.28, 0.326)),
    # Anatomical Left Arm (+X side, viewer's right — peace-sign pose in Roxy_Rigged2.fbx)
    ("leftShoulder", "chest", (0.105, 4.68, 0.0), (0.435, 4.65, -0.006)),
    ("leftUpperArm", "leftShoulder", (0.435, 4.65, -0.006), (0.855, 3.903, 0.210)),
    ("leftLowerArm", "leftUpperArm", (0.855, 3.903, 0.210), (1.077, 4.431, 0.642)),
    ("leftHand", "leftLowerArm", (1.077, 4.431, 0.642), (1.188, 4.629, 0.708)),
    # Anatomical Right Arm (-X side, viewer's left — relaxed pose)
    ("rightShoulder", "chest", (-0.105, 4.68, 0.0), (-0.435, 4.65, -0.006)),
    ("rightUpperArm", "rightShoulder", (-0.435, 4.65, -0.006), (-0.825, 3.735, 0.105)),
    ("rightLowerArm", "rightUpperArm", (-0.825, 3.735, 0.105), (-1.176, 3.042, 0.285)),
    ("rightHand", "rightLowerArm", (-1.176, 3.042, 0.285), (-1.305, 2.943, 0.336)),
    # Skirt & hip accessories
    ("skirt", "hips", (0.0, 3.55, 0.0), (0.0, 2.65, 0.0)),
    ("toastBag", "hips", (-0.55, 3.60, 0.53), (-0.68, 3.25, 0.70)),
    ("baguette", "hips", (0.52, 3.40, 0.42), (0.68, 3.00, 0.45)),
    # Anatomical Left Leg (+X side, viewer's right)
    ("leftUpperLeg", "hips", (0.300, 3.30, 0.0), (0.309, 1.875, 0.045)),
    ("leftLowerLeg", "leftUpperLeg", (0.309, 1.875, 0.045), (0.348, 0.525, 0.0)),
    ("leftFoot", "leftLowerLeg", (0.348, 0.525, 0.0), (0.296, 0.18, 0.371)),
    ("leftToes", "leftFoot", (0.296, 0.18, 0.371), (0.296, 0.14, 0.571)),
    # Anatomical Right Leg (-X side, viewer's left)
    ("rightUpperLeg", "hips", (-0.300, 3.30, 0.0), (-0.309, 1.875, 0.045)),
    ("rightLowerLeg", "rightUpperLeg", (-0.309, 1.875, 0.045), (-0.348, 0.525, 0.0)),
    ("rightFoot", "rightLowerLeg", (-0.348, 0.525, 0.0), (-0.296, 0.18, 0.371)),
    ("rightToes", "rightFoot", (-0.296, 0.18, 0.371), (-0.296, 0.14, 0.571)),
)

# Common Mixamo / VRM / Blender bone name aliases -> canonical humanoid bone name
HUMANOID_ALIASES: dict[str, str] = {
    "hips": "hips",
    "pelvis": "hips",
    "mixamorighips": "hips",
    "spine": "spine",
    "mixamorigspine": "spine",
    "chest": "chest",
    "upperchest": "chest",
    "spine1": "chest",
    "spine2": "chest",
    "mixamorigspine1": "spine",
    "mixamorigspine2": "chest",
    "neck": "neck",
    "mixamorigneck": "neck",
    "head": "head",
    "mixamorighead": "head",
    "leftshoulder": "leftShoulder",
    "shoulderl": "leftShoulder",
    "mixamorigleftshoulder": "leftShoulder",
    "leftupperarm": "leftUpperArm",
    "leftarm": "leftUpperArm",
    "upperarml": "leftUpperArm",
    "mixamorigleftarm": "leftUpperArm",
    "leftlowerarm": "leftLowerArm",
    "leftforearm": "leftLowerArm",
    "forearml": "leftLowerArm",
    "mixamorigleftforearm": "leftLowerArm",
    "lefthand": "leftHand",
    "handl": "leftHand",
    "mixamoriglefthand": "leftHand",
    "rightshoulder": "rightShoulder",
    "shoulderr": "rightShoulder",
    "mixamorigrightshoulder": "rightShoulder",
    "rightupperarm": "rightUpperArm",
    "rightarm": "rightUpperArm",
    "upperarmr": "rightUpperArm",
    "mixamorigrightarm": "rightUpperArm",
    "rightlowerarm": "rightLowerArm",
    "rightforearm": "rightLowerArm",
    "forearmr": "rightLowerArm",
    "mixamorigrightforearm": "rightLowerArm",
    "righthand": "rightHand",
    "handr": "rightHand",
    "mixamorigrighthand": "rightHand",
    "leftupperleg": "leftUpperLeg",
    "leftupleg": "leftUpperLeg",
    "leftthigh": "leftUpperLeg",
    "thighl": "leftUpperLeg",
    "mixamorigleftupleg": "leftUpperLeg",
    "leftlowerleg": "leftLowerLeg",
    "leftleg": "leftLowerLeg",
    "leftshin": "leftLowerLeg",
    "shinl": "leftLowerLeg",
    "mixamorigleftleg": "leftLowerLeg",
    "leftfoot": "leftFoot",
    "footl": "leftFoot",
    "mixamorigleftfoot": "leftFoot",
    "lefttoes": "leftToes",
    "toel": "leftToes",
    "mixamoriglefttoebase": "leftToes",
    "rightupperleg": "rightUpperLeg",
    "rightupleg": "rightUpperLeg",
    "rightthigh": "rightUpperLeg",
    "thighr": "rightUpperLeg",
    "mixamorigrightupleg": "rightUpperLeg",
    "rightlowerleg": "rightLowerLeg",
    "rightleg": "rightLowerLeg",
    "rightshin": "rightLowerLeg",
    "shinr": "rightLowerLeg",
    "mixamorigrightleg": "rightLowerLeg",
    "rightfoot": "rightFoot",
    "footr": "rightFoot",
    "mixamorigrightfoot": "rightFoot",
    "righttoes": "rightToes",
    "toer": "rightToes",
    "mixamorigrighttoebase": "rightToes",
}


def canonical_bone_name(raw_name: str) -> str | None:
    """Resolve VRM, Mixamo, or Blender humanoid bone names to our canonical bone name."""
    if raw_name in {b[0] for b in ROXY_HUMANOID_BONES}:
        return raw_name
    cleaned = "".join(ch for ch in raw_name.lower() if ch.isalnum())
    return HUMANOID_ALIASES.get(cleaned)


def _euler_yxz_matrix(rx_deg: float, ry_deg: float, rz_deg: float) -> np.ndarray:
    """Build 4x4 rotation matrix from Euler angles (degrees) in Y * X * Z order."""
    rx = math.radians(rx_deg)
    ry = math.radians(ry_deg)
    rz = math.radians(rz_deg)
    cx, sx = math.cos(rx), math.sin(rx)
    cy, sy = math.cos(ry), math.sin(ry)
    cz, sz = math.cos(rz), math.sin(rz)

    m = np.eye(4, dtype=np.float32)
    m[0, 0] = cy * cz + sy * sx * sz
    m[0, 1] = -cy * sz + sy * sx * cz
    m[0, 2] = sy * cx

    m[1, 0] = cx * sz
    m[1, 1] = cx * cz
    m[1, 2] = -sx

    m[2, 0] = -sy * cz + cy * sx * sz
    m[2, 1] = sy * sz + cy * sx * cz
    m[2, 2] = cy * cx
    return m


def _mat3_to_euler_yxz_deg(m: np.ndarray) -> tuple[float, float, float]:
    """Convert 3x3 rotation matrix to `(rx, ry, rz)` degrees in Y * X * Z order."""
    sin_x = max(-1.0, min(1.0, float(-m[1, 2])))
    rx = math.asin(sin_x)
    if abs(sin_x) < 0.9999:
        ry = math.atan2(float(m[0, 2]), float(m[2, 2]))
        rz = math.atan2(float(m[1, 0]), float(m[1, 1]))
    else:
        ry = math.atan2(float(-m[2, 0]), float(m[0, 0]))
        rz = 0.0
    return (math.degrees(rx), math.degrees(ry), math.degrees(rz))


def _quat_to_mat3(q: tuple[float, float, float, float]) -> np.ndarray:
    """Convert glTF XYZW quaternion to 3x3 rotation matrix."""
    x, y, z, w = q
    norm = math.sqrt(x * x + y * y + z * z + w * w)
    if norm > 1e-8:
        x, y, z, w = x / norm, y / norm, z / norm, w / norm
    return np.array(
        [
            [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - w * z), 2.0 * (x * z + w * y)],
            [2.0 * (x * y + w * z), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - w * x)],
            [2.0 * (x * z - w * y), 2.0 * (y * z + w * x), 1.0 - 2.0 * (x * x + y * y)],
        ],
        dtype=np.float32,
    )


def _quat_to_euler_yxz_deg(q: tuple[float, float, float, float]) -> tuple[float, float, float]:
    """Convert glTF XYZW quaternion to `(rx, ry, rz)` degrees in Y * X * Z order."""
    return _mat3_to_euler_yxz_deg(_quat_to_mat3(q))


def _rotation_quat(rot: tuple[float, float, float]) -> tuple[float, float, float, float]:
    """Convert Y * X * Z rotations to XYZW quaternions."""
    x, y, z = (math.radians(v) * 0.5 for v in rot)
    sx, sy, sz = math.sin(x), math.sin(y), math.sin(z)
    cx, cy, cz = math.cos(x), math.cos(y), math.cos(z)
    return (
        cy * sx * cz + sy * cx * sz,
        sy * cx * cz - cy * sx * sz,
        cy * cx * sz - sy * sx * cz,
        cy * cx * cz + sy * sx * sz,
    )


def _blend_rotation(
    start: tuple[float, float, float], end: tuple[float, float, float], alpha: float
) -> tuple[float, float, float]:
    if start == end or alpha == 0.0:
        return start
    if alpha == 1.0:
        return end
    # Keep authored single-axis turns unwrapped, including the final 360 degree key.
    if start[0] == end[0] and start[2] == end[2]:
        return start[0], start[1] + math.remainder(end[1] - start[1], 360.0) * alpha, start[2]
    q0, q1 = _rotation_quat(start), _rotation_quat(end)
    dot = sum(x * y for x, y in zip(q0, q1))
    a, b = 1.0 - alpha, alpha
    if abs(dot) < 0.9995:
        angle = math.acos(abs(dot))
        a, b = math.sin(a * angle), math.sin(b * angle)
    # _quat_to_mat3 normalizes the result, so the common denominator cancels.
    b = math.copysign(b, dot)
    return _quat_to_euler_yxz_deg(tuple(a * x + b * y for x, y in zip(q0, q1)))


def _smoothstep01(t: float) -> float:
    t = max(0.0, min(1.0, t))
    return t * t * (3.0 - 2.0 * t)


def _smoothstep_arr(x: np.ndarray, edge0: float, edge1: float) -> np.ndarray:
    if abs(edge1 - edge0) < 1e-8:
        return (x >= edge1).astype(np.float32)
    t = np.clip((x - edge0) / (edge1 - edge0), 0.0, 1.0)
    return (t * t * (3.0 - 2.0 * t)).astype(np.float32)


@dataclass(frozen=True)
class Bone:
    """Single joint in the humanoid skeleton."""

    index: int
    name: str
    parent_idx: int | None
    head_pos: tuple[float, float, float]
    tail_pos: tuple[float, float, float]
    local_bind_pos: tuple[float, float, float]


@dataclass
class BoneTransform:
    """Local animation offset relative to a bone's bind pose in degrees `(rx, ry, rz)`."""

    rot: tuple[float, float, float] = (0.0, 0.0, 0.0)
    pos: tuple[float, float, float] = (0.0, 0.0, 0.0)
    scale: tuple[float, float, float] = (1.0, 1.0, 1.0)

    def lerp(self, other: BoneTransform, alpha: float) -> BoneTransform:
        a = max(0.0, min(1.0, alpha))
        b = 1.0 - a
        return BoneTransform(
            rot=_blend_rotation(self.rot, other.rot, a),
            pos=(
                self.pos[0] * b + other.pos[0] * a,
                self.pos[1] * b + other.pos[1] * a,
                self.pos[2] * b + other.pos[2] * a,
            ),
            scale=(
                self.scale[0] * b + other.scale[0] * a,
                self.scale[1] * b + other.scale[1] * a,
                self.scale[2] * b + other.scale[2] * a,
            ),
        )

    def add(self, other: BoneTransform, weight: float = 1.0) -> BoneTransform:
        return BoneTransform(
            rot=(
                self.rot[0] + other.rot[0] * weight,
                self.rot[1] + other.rot[1] * weight,
                self.rot[2] + other.rot[2] * weight,
            ),
            pos=(
                self.pos[0] + other.pos[0] * weight,
                self.pos[1] + other.pos[1] * weight,
                self.pos[2] + other.pos[2] * weight,
            ),
            scale=(
                self.scale[0] * (1.0 + (other.scale[0] - 1.0) * weight),
                self.scale[1] * (1.0 + (other.scale[1] - 1.0) * weight),
                self.scale[2] * (1.0 + (other.scale[2] - 1.0) * weight),
            ),
        )


_IDENTITY_TRANSFORM = BoneTransform()


@dataclass
class SkeletonPose:
    """Full character pose mapping canonical bone names to `BoneTransform`."""

    bones: dict[str, BoneTransform] = field(default_factory=dict)

    def get(self, name: str) -> BoneTransform:
        return self.bones.get(name, _IDENTITY_TRANSFORM)

    def set(
        self,
        name: str,
        rot: tuple[float, float, float] | None = None,
        pos: tuple[float, float, float] | None = None,
        scale: tuple[float, float, float] | None = None,
    ) -> None:
        cur = self.bones.get(name, _IDENTITY_TRANSFORM)
        self.bones[name] = BoneTransform(
            rot=rot if rot is not None else cur.rot,
            pos=pos if pos is not None else cur.pos,
            scale=scale if scale is not None else cur.scale,
        )

    def add(
        self,
        name: str,
        rot: tuple[float, float, float] = (0.0, 0.0, 0.0),
        pos: tuple[float, float, float] = (0.0, 0.0, 0.0),
        scale: tuple[float, float, float] = (1.0, 1.0, 1.0),
        weight: float = 1.0,
    ) -> None:
        cur = self.bones.get(name, _IDENTITY_TRANSFORM)
        self.bones[name] = cur.add(BoneTransform(rot=rot, pos=pos, scale=scale), weight=weight)

    def blend(self, other: SkeletonPose, alpha: float) -> SkeletonPose:
        keys = set(self.bones) | set(other.bones)
        return SkeletonPose(bones={k: self.get(k).lerp(other.get(k), alpha) for k in keys})


@dataclass(frozen=True)
class BoneKeyframe:
    """Pose snapshot at normalized clip time `u` in `[0.0, 1.0]`."""

    u: float
    pose: dict[str, BoneTransform]


@dataclass(frozen=True)
class BoneClip:
    """Declarative keyframe animation clip over humanoid bones."""

    duration: float
    keyframes: tuple[BoneKeyframe, ...]
    loop: bool = False
    smooth: bool = True

    def sample(self, u: float) -> SkeletonPose:
        if not self.keyframes:
            return SkeletonPose()
        u = (u % 1.0) if self.loop else max(0.0, min(1.0, u))
        kfs = self.keyframes
        if u <= kfs[0].u:
            return SkeletonPose(dict(kfs[0].pose))
        if u >= kfs[-1].u:
            return SkeletonPose(dict(kfs[-1].pose))

        hi = bisect.bisect_right([kf.u for kf in kfs], u)
        hi = max(1, min(len(kfs) - 1, hi))
        kf0, kf1 = kfs[hi - 1], kfs[hi]

        span = max(1e-6, kf1.u - kf0.u)
        alpha = (u - kf0.u) / span
        if self.smooth:
            alpha = _smoothstep01(alpha)

        keys = set(kf0.pose) | set(kf1.pose)
        return SkeletonPose(
            bones={
                k: kf0.pose.get(k, _IDENTITY_TRANSFORM).lerp(
                    kf1.pose.get(k, _IDENTITY_TRANSFORM), alpha
                )
                for k in keys
            }
        )


def _kf(u: float, **bones: tuple[float, float, float] | BoneTransform) -> BoneKeyframe:
    parsed: dict[str, BoneTransform] = {}
    for bname, val in bones.items():
        parsed[bname] = val if isinstance(val, BoneTransform) else BoneTransform(rot=val)
    return BoneKeyframe(u=u, pose=parsed)


# Built-in humanoid skeletal animation clips
# (+X = leftUpperArm/leftLowerArm/leftUpperLeg; -X = rightUpperArm/rightLowerArm/rightUpperLeg)
ANIMATION_CLIPS: dict[str, BoneClip] = {
    "wave": BoneClip(
        duration=2.1,
        keyframes=(
            _kf(
                0.0,
                leftUpperArm=(-5.0, 0.0, -3.5),
                leftLowerArm=(-6.0, 0.0, 4.0),
                rightUpperArm=(-5.0, 0.0, 3.5),
                rightLowerArm=(-6.0, 0.0, -4.0),
            ),
            _kf(
                0.20,
                hips=BoneTransform(rot=(0.0, -3.0, 1.5), pos=(0.0, 0.03, 0.0)),
                chest=(-2.0, -4.0, -2.0),
                head=(-2.0, 5.0, 8.5),
                leftUpperArm=(-24.0, 0.0, 120.0),
                leftLowerArm=(-18.0, 0.0, -14.0),
                leftHand=(0.0, 0.0, -18.0),
                rightUpperArm=(-5.0, 0.0, -4.0),
                rightLowerArm=(-8.0, 0.0, -10.0),
                leftLowerLeg=(8.0, 0.0, 0.0),
                leftFoot=(-5.0, 0.0, 0.0),
            ),
            _kf(
                0.38,
                hips=BoneTransform(rot=(0.0, -4.0, 2.0), pos=(0.0, 0.06, 0.0)),
                chest=(-2.0, -5.0, -2.5),
                head=(-3.0, 6.0, 10.5),
                leftUpperArm=(-24.0, 0.0, 104.0),
                leftLowerArm=(-18.0, 0.0, 24.0),
                leftHand=(0.0, 0.0, 18.0),
                rightUpperArm=(-5.0, 0.0, -4.0),
                rightLowerArm=(-8.0, 0.0, -10.0),
            ),
            _kf(
                0.55,
                hips=BoneTransform(rot=(0.0, -4.0, 1.5), pos=(0.0, 0.03, 0.0)),
                chest=(-2.0, -4.0, -1.5),
                head=(-2.0, 4.0, 7.0),
                leftUpperArm=(-24.0, 0.0, 124.0),
                leftLowerArm=(-18.0, 0.0, -16.0),
                leftHand=(0.0, 0.0, -18.0),
                rightUpperArm=(-5.0, 0.0, -4.0),
                rightLowerArm=(-8.0, 0.0, -10.0),
                leftLowerLeg=(8.0, 0.0, 0.0),
                leftFoot=(-5.0, 0.0, 0.0),
            ),
            _kf(
                0.72,
                hips=BoneTransform(rot=(0.0, -4.0, 2.0), pos=(0.0, 0.06, 0.0)),
                chest=(-2.0, -5.0, -2.5),
                head=(-3.0, 6.0, 10.5),
                leftUpperArm=(-24.0, 0.0, 104.0),
                leftLowerArm=(-18.0, 0.0, 24.0),
                leftHand=(0.0, 0.0, 18.0),
                rightUpperArm=(-5.0, 0.0, -4.0),
                rightLowerArm=(-8.0, 0.0, -10.0),
            ),
            _kf(
                1.0,
                leftUpperArm=(-5.0, 0.0, -3.5),
                leftLowerArm=(-6.0, 0.0, 4.0),
                rightUpperArm=(-5.0, 0.0, 3.5),
                rightLowerArm=(-6.0, 0.0, -4.0),
            ),
        ),
    ),
    "jump": BoneClip(
        duration=0.88,
        keyframes=(
            _kf(0.0),
            _kf(
                0.16,
                hips=BoneTransform(rot=(10.0, 0.0, 0.0), pos=(0.0, -0.26, -0.02)),
                spine=(8.0, 0.0, 0.0),
                chest=(6.0, 0.0, 0.0),
                head=(-8.0, 0.0, 0.0),
                skirt=BoneTransform(rot=(-14.0, 0.0, 0.0), scale=(1.08, 0.96, 1.08)),
                leftUpperLeg=(-28.0, 3.0, 2.0),
                leftLowerLeg=(48.0, 0.0, 0.0),
                leftFoot=(-20.0, 0.0, 0.0),
                rightUpperLeg=(-28.0, -3.0, -2.0),
                rightLowerLeg=(48.0, 0.0, 0.0),
                rightFoot=(-20.0, 0.0, 0.0),
                leftUpperArm=(14.0, 0.0, 6.0),
                leftLowerArm=(-16.0, 0.0, 8.0),
                rightUpperArm=(14.0, 0.0, -6.0),
                rightLowerArm=(-16.0, 0.0, -8.0),
            ),
            _kf(
                0.50,
                hips=BoneTransform(rot=(-5.0, 0.0, 0.0), pos=(0.0, 0.42, 0.02)),
                spine=(-4.0, 0.0, 0.0),
                chest=(-4.0, 0.0, 0.0),
                head=(-4.0, 0.0, 3.0),
                skirt=BoneTransform(rot=(4.0, 0.0, 0.0), scale=(1.12, 0.98, 1.12)),
                leftUpperLeg=(-16.0, 2.0, 3.0),
                leftLowerLeg=(34.0, 0.0, 0.0),
                leftFoot=(14.0, 0.0, 0.0),
                rightUpperLeg=(-12.0, -2.0, -3.0),
                rightLowerLeg=(26.0, 0.0, 0.0),
                rightFoot=(14.0, 0.0, 0.0),
                leftUpperArm=(-20.0, 0.0, 28.0),
                leftLowerArm=(-26.0, 0.0, 18.0),
                rightUpperArm=(-20.0, 0.0, -28.0),
                rightLowerArm=(-26.0, 0.0, -18.0),
            ),
            _kf(
                0.84,
                hips=BoneTransform(rot=(9.0, 0.0, 0.0), pos=(0.0, -0.22, -0.02)),
                spine=(7.0, 0.0, 0.0),
                chest=(5.0, 0.0, 0.0),
                head=(-6.0, 0.0, 0.0),
                skirt=BoneTransform(rot=(-12.0, 0.0, 0.0), scale=(1.08, 0.96, 1.08)),
                leftUpperLeg=(-24.0, 2.0, 2.0),
                leftLowerLeg=(42.0, 0.0, 0.0),
                leftFoot=(-18.0, 0.0, 0.0),
                rightUpperLeg=(-24.0, -2.0, -2.0),
                rightLowerLeg=(42.0, 0.0, 0.0),
                rightFoot=(-18.0, 0.0, 0.0),
                leftUpperArm=(-8.0, 0.0, 10.0),
                leftLowerArm=(-12.0, 0.0, 10.0),
                rightUpperArm=(-8.0, 0.0, -10.0),
                rightLowerArm=(-12.0, 0.0, -10.0),
            ),
            _kf(1.0),
        ),
    ),
    "twirl": BoneClip(
        duration=1.25,
        keyframes=(
            _kf(0.0),
            _kf(
                0.15,
                root=(0.0, 38.0, 0.0),
                hips=BoneTransform(rot=(4.0, 0.0, 0.0), pos=(0.0, 0.06, 0.0)),
                chest=(0.0, 10.0, -3.0),
                skirt=BoneTransform(scale=(1.08, 1.0, 1.08)),
                leftUpperArm=(-14.0, 0.0, 18.0),
                leftLowerArm=(-20.0, 0.0, 12.0),
                rightUpperArm=(-14.0, 0.0, -18.0),
                rightLowerArm=(-20.0, 0.0, -12.0),
                rightLowerLeg=(12.0, 0.0, 0.0),
                rightFoot=(-8.0, 0.0, 0.0),
            ),
            _kf(
                0.50,
                root=(0.0, 180.0, 0.0),
                hips=BoneTransform(rot=(-3.0, 0.0, 0.0), pos=(0.0, 0.16, 0.0)),
                chest=(-3.0, 8.0, 2.0),
                head=(-4.0, 0.0, 4.0),
                skirt=BoneTransform(scale=(1.15, 0.98, 1.15)),
                leftUpperArm=(-18.0, 0.0, 24.0),
                leftLowerArm=(-24.0, 0.0, 16.0),
                rightUpperArm=(-18.0, 0.0, -24.0),
                rightLowerArm=(-24.0, 0.0, -16.0),
                leftUpperLeg=(-6.0, 0.0, 3.0),
                leftLowerLeg=(18.0, 0.0, 0.0),
                leftFoot=(8.0, 0.0, 0.0),
                rightUpperLeg=(-6.0, 0.0, -3.0),
                rightLowerLeg=(18.0, 0.0, 0.0),
                rightFoot=(8.0, 0.0, 0.0),
            ),
            _kf(
                0.85,
                root=(0.0, 322.0, 0.0),
                hips=BoneTransform(rot=(4.0, 0.0, 0.0), pos=(0.0, 0.04, 0.0)),
                chest=(0.0, -8.0, 2.0),
                skirt=BoneTransform(scale=(1.08, 1.0, 1.08)),
                leftUpperArm=(-12.0, 0.0, 14.0),
                leftLowerArm=(-16.0, 0.0, 10.0),
                rightUpperArm=(-12.0, 0.0, -14.0),
                rightLowerArm=(-16.0, 0.0, -10.0),
                leftLowerLeg=(12.0, 0.0, 0.0),
                leftFoot=(-8.0, 0.0, 0.0),
            ),
            _kf(1.0, root=(0.0, 360.0, 0.0)),
        ),
    ),
    "dance": BoneClip(
        duration=1.65,
        loop=True,
        keyframes=(
            _kf(
                0.0,
                hips=BoneTransform(rot=(3.0, -8.0, -4.0), pos=(-0.05, -0.04, 0.0)),
                spine=(2.0, 4.0, 3.0),
                chest=(0.0, 8.0, 4.0),
                head=(2.0, -4.0, 7.0),
                skirt=BoneTransform(rot=(-4.0, 0.0, 6.0), scale=(1.07, 0.99, 1.07)),
                rightUpperArm=(-26.0, 0.0, -16.0),
                rightLowerArm=(-36.0, 0.0, -14.0),
                rightHand=(0.0, 0.0, -10.0),
                leftUpperArm=(-8.0, 0.0, 8.0),
                leftLowerArm=(-20.0, 0.0, 18.0),
                leftHand=(0.0, 0.0, 14.0),
                rightUpperLeg=(-10.0, -2.0, -4.0),
                rightLowerLeg=(20.0, 0.0, 0.0),
                rightFoot=(-10.0, 0.0, 4.0),
                leftUpperLeg=(-4.0, 2.0, 2.0),
                leftLowerLeg=(8.0, 0.0, 0.0),
                leftFoot=(-4.0, 0.0, -2.0),
            ),
            _kf(
                0.25,
                hips=BoneTransform(rot=(-2.0, 0.0, 0.0), pos=(0.0, 0.10, 0.01)),
                spine=(-2.0, 0.0, 0.0),
                chest=(-2.0, 0.0, 0.0),
                head=(-4.0, 0.0, 0.0),
                skirt=BoneTransform(rot=(2.0, 0.0, 0.0), scale=(1.10, 0.99, 1.10)),
                rightUpperArm=(-16.0, 0.0, -10.0),
                rightLowerArm=(-22.0, 0.0, -8.0),
                leftUpperArm=(-16.0, 0.0, 14.0),
                leftLowerArm=(-22.0, 0.0, 14.0),
                rightUpperLeg=(-4.0, 0.0, -2.0),
                rightLowerLeg=(8.0, 0.0, 0.0),
                rightFoot=(-4.0, 0.0, 0.0),
                leftUpperLeg=(-4.0, 0.0, 2.0),
                leftLowerLeg=(8.0, 0.0, 0.0),
                leftFoot=(-4.0, 0.0, 0.0),
            ),
            _kf(
                0.50,
                hips=BoneTransform(rot=(3.0, 8.0, 4.0), pos=(0.05, -0.04, 0.0)),
                spine=(2.0, -4.0, -3.0),
                chest=(0.0, -8.0, -4.0),
                head=(2.0, 4.0, -7.0),
                skirt=BoneTransform(rot=(-4.0, 0.0, -6.0), scale=(1.07, 0.99, 1.07)),
                rightUpperArm=(-8.0, 0.0, -8.0),
                rightLowerArm=(-20.0, 0.0, -12.0),
                rightHand=(0.0, 0.0, 8.0),
                leftUpperArm=(-28.0, 0.0, 22.0),
                leftLowerArm=(-36.0, 0.0, 24.0),
                leftHand=(0.0, 0.0, -16.0),
                rightUpperLeg=(-4.0, -2.0, -2.0),
                rightLowerLeg=(8.0, 0.0, 0.0),
                rightFoot=(-4.0, 0.0, 2.0),
                leftUpperLeg=(-10.0, 2.0, 4.0),
                leftLowerLeg=(20.0, 0.0, 0.0),
                leftFoot=(-10.0, 0.0, -4.0),
            ),
            _kf(
                0.75,
                hips=BoneTransform(rot=(-2.0, 0.0, 0.0), pos=(0.0, 0.10, 0.01)),
                spine=(-2.0, 0.0, 0.0),
                chest=(-2.0, 0.0, 0.0),
                head=(-4.0, 0.0, 0.0),
                skirt=BoneTransform(rot=(2.0, 0.0, 0.0), scale=(1.10, 0.99, 1.10)),
                rightUpperArm=(-16.0, 0.0, -14.0),
                rightLowerArm=(-22.0, 0.0, -10.0),
                leftUpperArm=(-16.0, 0.0, 12.0),
                leftLowerArm=(-22.0, 0.0, 12.0),
                rightUpperLeg=(-4.0, 0.0, -2.0),
                rightLowerLeg=(8.0, 0.0, 0.0),
                rightFoot=(-4.0, 0.0, 0.0),
                leftUpperLeg=(-4.0, 0.0, 2.0),
                leftLowerLeg=(8.0, 0.0, 0.0),
                leftFoot=(-4.0, 0.0, 0.0),
            ),
            _kf(
                1.0,
                hips=BoneTransform(rot=(3.0, -8.0, -4.0), pos=(-0.05, -0.04, 0.0)),
                spine=(2.0, 4.0, 3.0),
                chest=(0.0, 8.0, 4.0),
                head=(2.0, -4.0, 7.0),
                skirt=BoneTransform(rot=(-4.0, 0.0, 6.0), scale=(1.07, 0.99, 1.07)),
                rightUpperArm=(-26.0, 0.0, -16.0),
                rightLowerArm=(-36.0, 0.0, -14.0),
                rightHand=(0.0, 0.0, -10.0),
                leftUpperArm=(-8.0, 0.0, 8.0),
                leftLowerArm=(-20.0, 0.0, 18.0),
                leftHand=(0.0, 0.0, 14.0),
                rightUpperLeg=(-10.0, -2.0, -4.0),
                rightLowerLeg=(20.0, 0.0, 0.0),
                rightFoot=(-10.0, 0.0, 4.0),
                leftUpperLeg=(-4.0, 2.0, 2.0),
                leftLowerLeg=(8.0, 0.0, 0.0),
                leftFoot=(-4.0, 0.0, -2.0),
            ),
        ),
    ),
    "nod": BoneClip(
        duration=2.4,
        keyframes=(
            _kf(0.0),
            _kf(
                0.18,
                hips=BoneTransform(pos=(0.0, -0.04, 0.0)),
                chest=(3.0, 0.0, 2.0),
                neck=(5.0, 0.0, 0.0),
                head=(10.0, 0.0, 3.0),
                leftUpperArm=(-12.0, 0.0, 4.0),
                leftLowerArm=(-18.0, 0.0, 10.0),
                rightLowerLeg=(10.0, 0.0, 0.0),
                rightFoot=(-5.0, 0.0, 0.0),
                leftLowerLeg=(10.0, 0.0, 0.0),
                leftFoot=(-5.0, 0.0, 0.0),
            ),
            _kf(
                0.36,
                chest=(-2.0, 0.0, -2.0),
                neck=(-2.0, 0.0, 0.0),
                head=(-4.0, 0.0, -3.0),
                leftUpperArm=(-6.0, 0.0, 2.0),
                leftLowerArm=(-10.0, 0.0, 4.0),
            ),
            _kf(
                0.56,
                hips=BoneTransform(pos=(0.0, -0.04, 0.0)),
                chest=(3.0, 0.0, 2.0),
                neck=(5.0, 0.0, 0.0),
                head=(10.0, 0.0, 3.0),
                leftUpperArm=(-12.0, 0.0, 4.0),
                leftLowerArm=(-18.0, 0.0, 10.0),
                rightLowerLeg=(10.0, 0.0, 0.0),
                rightFoot=(-5.0, 0.0, 0.0),
                leftLowerLeg=(10.0, 0.0, 0.0),
                leftFoot=(-5.0, 0.0, 0.0),
            ),
            _kf(
                0.76,
                chest=(-2.0, 0.0, -2.0),
                neck=(-2.0, 0.0, 0.0),
                head=(-4.0, 0.0, -3.0),
                leftUpperArm=(-6.0, 0.0, 2.0),
                leftLowerArm=(-10.0, 0.0, 4.0),
            ),
            _kf(1.0),
        ),
    ),
    "peek": BoneClip(
        duration=2.1,
        keyframes=(
            _kf(0.0),
            _kf(
                0.30,
                hips=BoneTransform(rot=(2.0, 6.0, -2.0), pos=(0.04, -0.04, 0.0)),
                spine=(4.0, 4.0, 4.0),
                chest=(5.0, 6.0, 5.0),
                neck=(2.0, 4.0, 4.0),
                head=(4.0, 8.0, 12.0),
                rightUpperArm=(-10.0, 0.0, -6.0),
                rightLowerArm=(-16.0, 0.0, -8.0),
                leftUpperArm=(-10.0, 0.0, 6.0),
                leftLowerArm=(-16.0, 0.0, 8.0),
                rightLowerLeg=(8.0, 0.0, 0.0),
                rightFoot=(-5.0, 0.0, 0.0),
                leftLowerLeg=(12.0, 0.0, 0.0),
                leftFoot=(-7.0, 0.0, 0.0),
            ),
            _kf(
                0.68,
                hips=BoneTransform(rot=(2.0, 6.0, -2.0), pos=(0.04, -0.04, 0.0)),
                spine=(4.0, 4.0, 4.0),
                chest=(5.0, 6.0, 5.0),
                neck=(2.0, 4.0, 4.0),
                head=(4.0, 8.0, 12.0),
                rightUpperArm=(-10.0, 0.0, -6.0),
                rightLowerArm=(-16.0, 0.0, -8.0),
                leftUpperArm=(-10.0, 0.0, 6.0),
                leftLowerArm=(-16.0, 0.0, 8.0),
                rightLowerLeg=(8.0, 0.0, 0.0),
                rightFoot=(-5.0, 0.0, 0.0),
                leftLowerLeg=(12.0, 0.0, 0.0),
                leftFoot=(-7.0, 0.0, 0.0),
            ),
            _kf(1.0),
        ),
    ),
    "bow": BoneClip(
        duration=2.0,
        keyframes=(
            _kf(0.0),
            _kf(
                0.32,
                hips=BoneTransform(rot=(8.0, 0.0, 0.0), pos=(0.0, -0.07, -0.04)),
                spine=(14.0, 0.0, 0.0),
                chest=(16.0, 0.0, 0.0),
                neck=(8.0, 0.0, 0.0),
                head=(12.0, 0.0, 0.0),
                skirt=(-8.0, 0.0, 0.0),
                rightUpperArm=(-18.0, 0.0, 8.0),
                rightLowerArm=(-26.0, 0.0, 8.0),
                leftUpperArm=(-18.0, 0.0, -8.0),
                leftLowerArm=(-26.0, 0.0, -8.0),
                rightUpperLeg=(-10.0, 0.0, 0.0),
                rightLowerLeg=(16.0, 0.0, 0.0),
                rightFoot=(-6.0, 0.0, 0.0),
                leftUpperLeg=(-10.0, 0.0, 0.0),
                leftLowerLeg=(16.0, 0.0, 0.0),
                leftFoot=(-6.0, 0.0, 0.0),
            ),
            _kf(
                0.68,
                hips=BoneTransform(rot=(8.0, 0.0, 0.0), pos=(0.0, -0.07, -0.04)),
                spine=(14.0, 0.0, 0.0),
                chest=(16.0, 0.0, 0.0),
                neck=(8.0, 0.0, 0.0),
                head=(12.0, 0.0, 0.0),
                skirt=(-8.0, 0.0, 0.0),
                rightUpperArm=(-18.0, 0.0, 8.0),
                rightLowerArm=(-26.0, 0.0, 8.0),
                leftUpperArm=(-18.0, 0.0, -8.0),
                leftLowerArm=(-26.0, 0.0, -8.0),
                rightUpperLeg=(-10.0, 0.0, 0.0),
                rightLowerLeg=(16.0, 0.0, 0.0),
                rightFoot=(-6.0, 0.0, 0.0),
                leftUpperLeg=(-10.0, 0.0, 0.0),
                leftLowerLeg=(16.0, 0.0, 0.0),
                leftFoot=(-6.0, 0.0, 0.0),
            ),
            _kf(1.0),
        ),
    ),
    "cheer": BoneClip(
        duration=2.1,
        keyframes=(
            _kf(0.0),
            _kf(
                0.22,
                hips=BoneTransform(rot=(-3.0, 0.0, 0.0), pos=(0.0, 0.14, 0.0)),
                chest=(-6.0, 0.0, 0.0),
                head=(-6.0, 0.0, 4.0),
                rightUpperArm=(-22.0, 0.0, -112.0),
                rightLowerArm=(-14.0, 0.0, 10.0),
                leftUpperArm=(-22.0, 0.0, 112.0),
                leftLowerArm=(-14.0, 0.0, -10.0),
                rightUpperLeg=(-8.0, 0.0, -2.0),
                rightLowerLeg=(16.0, 0.0, 0.0),
                rightFoot=(8.0, 0.0, 0.0),
                leftUpperLeg=(-8.0, 0.0, 2.0),
                leftLowerLeg=(16.0, 0.0, 0.0),
                leftFoot=(8.0, 0.0, 0.0),
            ),
            _kf(
                0.45,
                hips=BoneTransform(rot=(4.0, 0.0, 0.0), pos=(0.0, -0.08, 0.0)),
                chest=(-3.0, 0.0, 3.0),
                head=(-4.0, 0.0, -4.0),
                rightUpperArm=(-22.0, 0.0, -96.0),
                rightLowerArm=(-14.0, 0.0, -16.0),
                leftUpperArm=(-22.0, 0.0, 96.0),
                leftLowerArm=(-14.0, 0.0, 16.0),
                rightUpperLeg=(-14.0, 0.0, 0.0),
                rightLowerLeg=(26.0, 0.0, 0.0),
                rightFoot=(-12.0, 0.0, 0.0),
                leftUpperLeg=(-14.0, 0.0, 0.0),
                leftLowerLeg=(26.0, 0.0, 0.0),
                leftFoot=(-12.0, 0.0, 0.0),
            ),
            _kf(
                0.68,
                hips=BoneTransform(rot=(-3.0, 0.0, 0.0), pos=(0.0, 0.14, 0.0)),
                chest=(-6.0, 0.0, -3.0),
                head=(-6.0, 0.0, 4.0),
                rightUpperArm=(-22.0, 0.0, -112.0),
                rightLowerArm=(-14.0, 0.0, 10.0),
                leftUpperArm=(-22.0, 0.0, 112.0),
                leftLowerArm=(-14.0, 0.0, -10.0),
                rightUpperLeg=(-8.0, 0.0, -2.0),
                rightLowerLeg=(16.0, 0.0, 0.0),
                rightFoot=(8.0, 0.0, 0.0),
                leftUpperLeg=(-8.0, 0.0, 2.0),
                leftLowerLeg=(16.0, 0.0, 0.0),
                leftFoot=(8.0, 0.0, 0.0),
            ),
            _kf(1.0),
        ),
    ),
}


class Skeleton:
    """Standard VRM-compatible humanoid bone hierarchy with forward kinematics & GPU skin matrices."""

    def __init__(
        self,
        specs: tuple[
            tuple[str, str | None, tuple[float, float, float], tuple[float, float, float]], ...
        ] = ROXY_HUMANOID_BONES,
    ) -> None:
        self.bones: list[Bone] = []
        self.by_name: dict[str, Bone] = {}

        for idx, (name, parent_name, head_pos, tail_pos) in enumerate(specs):
            parent_idx: int | None = None
            local_bind = head_pos
            if parent_name is not None:
                parent_bone = self.by_name[parent_name]
                parent_idx = parent_bone.index
                local_bind = (
                    head_pos[0] - parent_bone.head_pos[0],
                    head_pos[1] - parent_bone.head_pos[1],
                    head_pos[2] - parent_bone.head_pos[2],
                )
            bone = Bone(
                index=idx,
                name=name,
                parent_idx=parent_idx,
                head_pos=head_pos,
                tail_pos=tail_pos,
                local_bind_pos=local_bind,
            )
            self.bones.append(bone)
            self.by_name[name] = bone

        n = len(self.bones)
        self.inv_bind_matrices = np.zeros((n, 4, 4), dtype=np.float32)
        for bone in self.bones:
            inv_b = np.eye(4, dtype=np.float32)
            inv_b[0, 3] = -bone.head_pos[0]
            inv_b[1, 3] = -bone.head_pos[1]
            inv_b[2, 3] = -bone.head_pos[2]
            self.inv_bind_matrices[bone.index] = inv_b

    def index_of(self, name: str) -> int:
        return self.by_name[name].index

    def compute_transforms(self, pose: SkeletonPose) -> tuple[np.ndarray, np.ndarray]:
        """Compute `(world_matrices, skin_matrices)` of shape `(N_bones, 4, 4)` float32."""
        n = len(self.bones)
        world = np.zeros((n, 4, 4), dtype=np.float32)
        skin = np.zeros((n, 4, 4), dtype=np.float32)

        for bone in self.bones:
            tr = pose.bones.get(bone.name, _IDENTITY_TRANSFORM)
            rx, ry, rz = tr.rot
            if rx != 0.0 or ry != 0.0 or rz != 0.0:
                local = _euler_yxz_matrix(rx, ry, rz)
            else:
                local = np.eye(4, dtype=np.float32)

            sx, sy, sz = tr.scale
            if sx != 1.0 or sy != 1.0 or sz != 1.0:
                local[:3, 0] *= sx
                local[:3, 1] *= sy
                local[:3, 2] *= sz

            bx, by, bz = bone.local_bind_pos
            px, py, pz = tr.pos
            local[0, 3] = bx + px
            local[1, 3] = by + py
            local[2, 3] = bz + pz

            w = local if bone.parent_idx is None else (world[bone.parent_idx] @ local)
            world[bone.index] = w
            skin[bone.index] = w @ self.inv_bind_matrices[bone.index]

        return world, skin


# ---------------------------------------------------------------------------
# Automatic Humanoid Skinning Weight Assignment
# ---------------------------------------------------------------------------

def _connected_components(pos: np.ndarray, indices: np.ndarray) -> list[np.ndarray]:
    """Return boolean vertex masks per topological component (merging split normals)."""
    n_verts = len(pos)
    if n_verts == 0 or len(indices) == 0:
        return [np.ones(n_verts, dtype=bool)]

    q = np.round(pos * 10000.0).astype(np.int64)
    _, inv = np.unique(q, axis=0, return_inverse=True)
    n_u = int(inv.max()) + 1
    adj: list[list[int]] = [[] for _ in range(n_u)]
    for a, b, c in inv[indices.reshape(-1, 3)]:
        ia, ib, ic = int(a), int(b), int(c)
        adj[ia].append(ib)
        adj[ia].append(ic)
        adj[ib].append(ia)
        adj[ib].append(ic)
        adj[ic].append(ia)
        adj[ic].append(ib)

    comp_id = np.full(n_u, -1, dtype=np.int32)
    cid = 0
    for s in range(n_u):
        if comp_id[s] != -1:
            continue
        dq = deque([s])
        comp_id[s] = cid
        while dq:
            u = dq.popleft()
            for v in adj[u]:
                if comp_id[v] == -1:
                    comp_id[v] = cid
                    dq.append(v)
        cid += 1

    vert_cid = comp_id[inv]
    return [vert_cid == i for i in range(cid)]


def _set_two_bone_blend(
    joints: np.ndarray,
    weights: np.ndarray,
    mask: np.ndarray,
    idx_a: int,
    idx_b: int,
    w_b: np.ndarray,
) -> None:
    wb = np.clip(w_b, 0.0, 1.0).astype(np.float32)
    wa = (1.0 - wb).astype(np.float32)
    joints[mask, 0] = float(idx_a)
    joints[mask, 1] = float(idx_b)
    joints[mask, 2] = 0.0
    joints[mask, 3] = 0.0
    weights[mask, 0] = wa
    weights[mask, 1] = wb
    weights[mask, 2] = 0.0
    weights[mask, 3] = 0.0


def _skin_rigid(n_verts: int, bone_idx: int) -> tuple[np.ndarray, np.ndarray]:
    joints = np.zeros((n_verts, 4), dtype=np.float32)
    weights = np.zeros((n_verts, 4), dtype=np.float32)
    joints[:, 0] = float(bone_idx)
    weights[:, 0] = 1.0
    return joints, weights


def _skin_body_primitive(
    skel: Skeleton,
    pos: np.ndarray,
    indices: np.ndarray,
    mat_name: str,
) -> tuple[np.ndarray, np.ndarray]:
    """Skin `body_mesh` across hips/spine/chest/neck/head/skirt and left(+X)/right(-X) legs."""
    n = len(pos)
    joints = np.zeros((n, 4), dtype=np.float32)
    weights = np.zeros((n, 4), dtype=np.float32)

    i_hips = skel.index_of("hips")
    i_spine = skel.index_of("spine")
    i_chest = skel.index_of("chest")
    i_neck = skel.index_of("neck")
    i_head = skel.index_of("head")
    i_skirt = skel.index_of("skirt")
    i_l_up = skel.index_of("leftUpperLeg")
    i_l_lo = skel.index_of("leftLowerLeg")
    i_l_ft = skel.index_of("leftFoot")
    i_r_up = skel.index_of("rightUpperLeg")
    i_r_lo = skel.index_of("rightLowerLeg")
    i_r_ft = skel.index_of("rightFoot")

    if mat_name in ("Peach porcelain", "Cocoa • twill", "Filament", "Graphite"):
        comps = _connected_components(pos, indices)
    else:
        ys_all = pos[:, 1]
        xs_all = pos[:, 0]
        comps = [
            m
            for m in ((ys_all < 2.55) & (xs_all > 0.0), (ys_all < 2.55) & (xs_all <= 0.0), ys_all >= 2.55)
            if np.any(m)
        ]

    for mask in comps:
        cp = pos[mask]
        min_y = float(cp[:, 1].min())
        max_y = float(cp[:, 1].max())
        mean_x = float(cp[:, 0].mean())
        ys = cp[:, 1]

        # 1. Thigh skin (+X = leftUpperLeg, -X = rightUpperLeg)
        if mat_name == "Peach porcelain" and max_y < 3.45:
            is_anat_left = mean_x > 0.0
            i_up = i_l_up if is_anat_left else i_r_up
            i_lo = i_l_lo if is_anat_left else i_r_lo
            w_hips = _smoothstep_arr(ys, 3.08, 3.30)
            w_knee = (1.0 - _smoothstep_arr(ys, 2.02, 2.24)) * 0.25
            w_up = np.clip(1.0 - w_hips - w_knee, 0.0, 1.0)
            joints[mask, 0] = float(i_up)
            joints[mask, 1] = float(i_hips)
            joints[mask, 2] = float(i_lo)
            weights[mask, 0] = w_up
            weights[mask, 1] = w_hips
            weights[mask, 2] = w_knee
            continue

        # 2. Lower legs: stockings, garters, shoes
        if max_y < 2.48:
            is_anat_left = mean_x > 0.0
            i_up = i_l_up if is_anat_left else i_r_up
            i_lo = i_l_lo if is_anat_left else i_r_lo
            i_ft = i_l_ft if is_anat_left else i_r_ft

            w_top = _smoothstep_arr(ys, 1.62, 1.94)
            w_bot = 1.0 - _smoothstep_arr(ys, 0.68, 0.90)
            w_mid = np.clip(1.0 - w_top - w_bot, 0.0, 1.0)
            joints[mask, 0] = float(i_lo)
            joints[mask, 1] = float(i_up)
            joints[mask, 2] = float(i_ft)
            weights[mask, 0] = w_mid
            weights[mask, 1] = w_top
            weights[mask, 2] = w_bot
            continue

        # 3. Skirt pleats & lining
        if 2.50 <= min_y <= 2.80 and max_y <= 3.65:
            w_skirt = 1.0 - _smoothstep_arr(ys, 3.30, 3.55)
            _set_two_bone_blend(joints, weights, mask, i_hips, i_skirt, w_skirt)
            continue

        # 4. Neck
        if mat_name == "Peach porcelain" and min_y >= 4.55:
            w_chest = 1.0 - _smoothstep_arr(ys, 4.68, 4.82)
            w_head = _smoothstep_arr(ys, 4.88, 5.06)
            w_neck = np.clip(1.0 - w_chest - w_head, 0.0, 1.0)
            joints[mask, 0] = float(i_neck)
            joints[mask, 1] = float(i_chest)
            joints[mask, 2] = float(i_head)
            weights[mask, 0] = w_neck
            weights[mask, 1] = w_chest
            weights[mask, 2] = w_head
            continue

        # 5. Torso
        w_hips = 1.0 - _smoothstep_arr(ys, 3.45, 3.74)
        w_chest = _smoothstep_arr(ys, 4.02, 4.34)
        w_spine = np.clip(1.0 - w_hips - w_chest, 0.0, 1.0)
        joints[mask, 0] = float(i_spine)
        joints[mask, 1] = float(i_hips)
        joints[mask, 2] = float(i_chest)
        weights[mask, 0] = w_spine
        weights[mask, 1] = w_hips
        weights[mask, 2] = w_chest

    wsum = weights.sum(axis=1, keepdims=True)
    bad = wsum[:, 0] < 1e-6
    if np.any(bad):
        joints[bad, 0] = float(i_hips)
        weights[bad, 0] = 1.0
        wsum = weights.sum(axis=1, keepdims=True)
    weights /= wsum
    return joints, weights


def _point_segment_proj(pts: np.ndarray, a: np.ndarray, b: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    ab = b - a
    len2 = float(np.dot(ab, ab))
    if len2 < 1e-8:
        return np.linalg.norm(pts - a, axis=1).astype(np.float32), np.zeros(len(pts), dtype=np.float32)
    t = np.clip(((pts - a) @ ab) / len2, 0.0, 1.0)
    d = np.linalg.norm(pts - (a + t[:, None] * ab), axis=1)
    return d.astype(np.float32), t.astype(np.float32)


def _skin_arm_primitive(
    skel: Skeleton,
    pos_world: np.ndarray,
    prefix: str,
    mat_name: str,
) -> tuple[np.ndarray, np.ndarray]:
    """Skin anatomical `left` (+X) or `right` (-X) arm across UpperArm -> LowerArm -> Hand."""
    n = len(pos_world)
    i_up = skel.index_of(f"{prefix}UpperArm")
    i_lo = skel.index_of(f"{prefix}LowerArm")
    i_ha = skel.index_of(f"{prefix}Hand")

    if mat_name in ("Peach porcelain", "Brioche"):
        return _skin_rigid(n, i_ha)

    p_up = np.array(skel.by_name[f"{prefix}UpperArm"].head_pos, dtype=np.float32)
    p_lo = np.array(skel.by_name[f"{prefix}LowerArm"].head_pos, dtype=np.float32)
    p_ha = np.array(skel.by_name[f"{prefix}Hand"].head_pos, dtype=np.float32)
    p_tip = np.array(skel.by_name[f"{prefix}Hand"].tail_pos, dtype=np.float32)

    d_up, t_up = _point_segment_proj(pos_world, p_up, p_lo)
    d_fo, t_fo = _point_segment_proj(pos_world, p_lo, p_ha)
    d_ha, _ = _point_segment_proj(pos_world, p_ha, p_tip)

    in_hand = (d_ha <= d_fo) & (d_ha <= d_up)
    in_fore = (~in_hand) & (d_fo <= d_up)
    in_upper = ~(in_hand | in_fore)

    joints = np.zeros((n, 4), dtype=np.float32)
    weights = np.zeros((n, 4), dtype=np.float32)

    if np.any(in_hand):
        joints[in_hand, 0] = float(i_ha)
        weights[in_hand, 0] = 1.0
    if np.any(in_upper):
        w_lo = _smoothstep_arr(t_up[in_upper], 0.72, 1.0) * 0.5
        _set_two_bone_blend(joints, weights, in_upper, i_up, i_lo, w_lo)
    if np.any(in_fore):
        tf = t_fo[in_fore]
        w_up = (1.0 - _smoothstep_arr(tf, 0.0, 0.28)) * 0.5
        w_ha = _smoothstep_arr(tf, 0.68, 0.96)
        w_lo = np.clip(1.0 - w_up - w_ha, 0.0, 1.0)
        joints[in_fore, 0] = float(i_lo)
        joints[in_fore, 1] = float(i_up)
        joints[in_fore, 2] = float(i_ha)
        weights[in_fore, 0] = w_lo
        weights[in_fore, 1] = w_up
        weights[in_fore, 2] = w_ha
    return joints, weights


def _skin_pigtail_primitive(
    skel: Skeleton,
    pos_world: np.ndarray,
    prefix: str,
) -> tuple[np.ndarray, np.ndarray]:
    n = len(pos_world)
    i_1 = skel.index_of(f"{prefix}Pigtail1")
    i_2 = skel.index_of(f"{prefix}Pigtail2")
    joints = np.zeros((n, 4), dtype=np.float32)
    weights = np.zeros((n, 4), dtype=np.float32)
    w2 = 1.0 - _smoothstep_arr(pos_world[:, 1], 4.92, 5.52)
    _set_two_bone_blend(joints, weights, np.ones(n, dtype=bool), i_1, i_2, w2)
    return joints, weights


def compute_mesh_skinning(
    skel: Skeleton,
    node_name: str,
    pos_world: np.ndarray,
    indices: np.ndarray,
    mat_name: str,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute `(joints, weights)` of shape `(N, 4)` float32 in world bind pose."""
    n = len(pos_world)
    if node_name == "body_mesh":
        return _skin_body_primitive(skel, pos_world, indices, mat_name)
    # Note: in roxy_v2.glb `arm_left_mesh` is on -X (anatomical right), `arm_right_mesh` is on +X (anatomical left)
    if node_name == "arm_left_mesh":
        return _skin_arm_primitive(skel, pos_world, "right", mat_name)
    if node_name == "arm_right_mesh":
        return _skin_arm_primitive(skel, pos_world, "left", mat_name)
    if node_name == "pigtail_left_mesh":
        return _skin_pigtail_primitive(skel, pos_world, "right")
    if node_name == "pigtail_right_mesh":
        return _skin_pigtail_primitive(skel, pos_world, "left")
    if node_name in ("head_mesh", "Roxy"):
        return _skin_rigid(n, skel.index_of("head"))
    if node_name == "halo_mesh":
        return _skin_rigid(n, skel.index_of("halo"))
    if node_name == "toast_bag_mesh":
        return _skin_rigid(n, skel.index_of("toastBag"))
    if node_name == "baguette_mesh":
        return _skin_rigid(n, skel.index_of("baguette"))
    return _skin_rigid(n, skel.index_of("root"))


# ---------------------------------------------------------------------------
# glTF / VRMA Animation Loader & A-Pose -> FBX Bind Retargeting
# ---------------------------------------------------------------------------

def _rot_from_two_vectors(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Return 3x3 rotation matrix mapping unit vector `a` onto `b` (shortest arc)."""
    na = a / max(1e-8, float(np.linalg.norm(a)))
    nb = b / max(1e-8, float(np.linalg.norm(b)))
    dot = float(np.clip(np.dot(na, nb), -1.0, 1.0))
    if dot > 0.99999:
        return np.eye(3, dtype=np.float32)
    if dot < -0.99999:
        ortho = np.array([0.0, 1.0, 0.0], dtype=np.float32)
        if abs(float(np.dot(na, ortho))) > 0.9:
            ortho = np.array([0.0, 0.0, 1.0], dtype=np.float32)
        axis = np.cross(na, ortho)
        axis /= max(1e-8, float(np.linalg.norm(axis)))
        K = np.array(
            [[0.0, -axis[2], axis[1]], [axis[2], 0.0, -axis[0]], [-axis[1], axis[0], 0.0]],
            dtype=np.float32,
        )
        return (np.eye(3, dtype=np.float32) + 2.0 * (K @ K)).astype(np.float32)
    v = np.cross(na, nb)
    K = np.array([[0.0, -v[2], v[1]], [v[2], 0.0, -v[0]], [-v[1], v[0], 0.0]], dtype=np.float32)
    return (np.eye(3, dtype=np.float32) + K + (K @ K) * (1.0 / (1.0 + dot))).astype(np.float32)


def _frame_from_x_and_up(x_axis: np.ndarray, up_hint: np.ndarray) -> np.ndarray:
    """Build right-handed 3x3 rotation matrix `[col_x, col_y, col_z]` from target `+X` axis and `+Y` up hint."""
    cx = x_axis / max(1e-8, float(np.linalg.norm(x_axis)))
    cz = np.cross(cx, up_hint)
    if float(np.linalg.norm(cz)) < 1e-5:
        cz = np.cross(cx, np.array([0.0, 0.0, 1.0], dtype=np.float32))
    cz = cz / max(1e-8, float(np.linalg.norm(cz)))
    cy = np.cross(cz, cx)
    cy = cy / max(1e-8, float(np.linalg.norm(cy)))
    return np.column_stack([cx, cy, cz]).astype(np.float32)


def _roxy_tpose_bind_orientations() -> dict[str, np.ndarray]:
    """Bind-pose rotation matrices relative to standard T-pose (`+X` left arm, `-X` right arm)."""
    eye = np.eye(3, dtype=np.float32)
    spec_map = {b[0]: (np.array(b[2], dtype=np.float32), np.array(b[3], dtype=np.float32)) for b in ROXY_HUMANOID_BONES}

    def _left_rot(bname: str, up_hint: tuple[float, float, float]) -> np.ndarray:
        if bname not in spec_map:
            return eye
        h, t = spec_map[bname]
        return _frame_from_x_and_up(t - h, np.array(up_hint, dtype=np.float32))

    def _right_rot(bname: str, up_hint: tuple[float, float, float]) -> np.ndarray:
        if bname not in spec_map:
            return eye
        h, t = spec_map[bname]
        # Right arm points along -X in T-pose, so map T-pose +X to -(t - h)
        return _frame_from_x_and_up(-(t - h), np.array(up_hint, dtype=np.float32))

    b_l_ua = _left_rot("leftUpperArm", (0.0, 1.0, 0.0))
    b_l_fa = _left_rot("leftLowerArm", (0.2, 0.25, -1.0))
    b_l_ha = _left_rot("leftHand", (0.15, 0.24, -0.96))
    b_r_ua = _right_rot("rightUpperArm", (0.0, 1.0, 0.0))
    b_r_fa = _right_rot("rightLowerArm", (0.0, 1.0, 0.0))
    b_r_ha = _right_rot("rightHand", (0.0, 1.0, 0.0))
    return {
        "hips": eye,
        "spine": eye,
        "chest": eye,
        "neck": eye,
        "head": eye,
        "leftShoulder": eye,
        "leftUpperArm": b_l_ua,
        "leftLowerArm": b_l_fa,
        "leftHand": b_l_ha,
        "rightShoulder": eye,
        "rightUpperArm": b_r_ua,
        "rightLowerArm": b_r_fa,
        "rightHand": b_r_ha,
        "leftUpperLeg": eye,
        "leftLowerLeg": eye,
        "leftFoot": eye,
        "rightUpperLeg": eye,
        "rightLowerLeg": eye,
        "rightFoot": eye,
    }


_ROXY_BIND_R = _roxy_tpose_bind_orientations()
_APOSE_BIND_R: dict[str, np.ndarray] = {
    "chest": np.eye(3, dtype=np.float32),
    "leftShoulder": np.eye(3, dtype=np.float32),
    "leftUpperArm": _euler_yxz_matrix(0.0, 0.0, -67.5)[:3, :3],
    "leftLowerArm": _euler_yxz_matrix(0.0, 0.0, -67.5)[:3, :3],
    "leftHand": _euler_yxz_matrix(0.0, 0.0, -67.5)[:3, :3],
    "rightShoulder": np.eye(3, dtype=np.float32),
    "rightUpperArm": _euler_yxz_matrix(0.0, 0.0, 67.5)[:3, :3],
    "rightLowerArm": _euler_yxz_matrix(0.0, 0.0, 67.5)[:3, :3],
    "rightHand": _euler_yxz_matrix(0.0, 0.0, 67.5)[:3, :3],
}
_ROXY_PARENTS: dict[str, str | None] = {
    "hips": None,
    "spine": "hips",
    "chest": "spine",
    "neck": "chest",
    "head": "neck",
    "leftShoulder": "chest",
    "leftUpperArm": "leftShoulder",
    "leftLowerArm": "leftUpperArm",
    "leftHand": "leftLowerArm",
    "rightShoulder": "chest",
    "rightUpperArm": "rightShoulder",
    "rightLowerArm": "rightUpperArm",
    "rightHand": "rightLowerArm",
    "leftUpperLeg": "hips",
    "leftLowerLeg": "leftUpperLeg",
    "leftFoot": "leftLowerLeg",
    "rightUpperLeg": "hips",
    "rightLowerLeg": "rightUpperLeg",
    "rightFoot": "rightLowerLeg",
}


def retarget_apose_clip(clip: BoneClip) -> BoneClip:
    """Retarget a symmetric A-pose `BoneClip` onto `Roxy_Rigged2.fbx`'s peace-sign left arm bind pose."""
    retargeted_arm_bones = ("leftUpperArm", "leftLowerArm", "leftHand")
    eye = np.eye(3, dtype=np.float32)
    new_kfs: list[BoneKeyframe] = []
    for kf in clip.keyframes:
        new_pose = dict(kf.pose)
        has_arm = any(b in kf.pose for b in retargeted_arm_bones)
        if has_arm:
            for bname in retargeted_arm_bones:
                tr = kf.pose.get(bname, _IDENTITY_TRANSFORM)
                r_clip = _euler_yxz_matrix(*tr.rot)[:3, :3]
                pname = _ROXY_PARENTS.get(bname, "chest") or "chest"
                f_p = _ROXY_BIND_R.get(pname, eye)
                a_p = _APOSE_BIND_R.get(pname, eye)
                a_b = _APOSE_BIND_R.get(bname, eye)
                f_b = _ROXY_BIND_R.get(bname, eye)
                r_fbx = f_p @ a_p.T @ r_clip @ a_b @ f_b.T
                new_pose[bname] = BoneTransform(rot=_mat3_to_euler_yxz_deg(r_fbx), pos=tr.pos, scale=tr.scale)
        new_kfs.append(BoneKeyframe(u=kf.u, pose=new_pose))
    return BoneClip(duration=clip.duration, keyframes=tuple(new_kfs), loop=clip.loop, smooth=clip.smooth)


def retarget_builtin_clips_for_fbx() -> None:
    """Adjust built-in symmetric A-pose clips (wave, jump, twirl, dance, bow, cheer) for Roxy_Rigged2.fbx."""
    for name in ("wave", "jump", "twirl", "dance", "bow", "cheer"):
        if name in ANIMATION_CLIPS:
            ANIMATION_CLIPS[name] = retarget_apose_clip(ANIMATION_CLIPS[name])


retarget_builtin_clips_for_fbx()


def load_gltf_animations(path: Path, sample_fps: float = 24.0) -> dict[str, BoneClip]:
    """Load humanoid animations from a `.vrma` or `.glb` file, retargeted onto Roxy's skeleton."""
    raw = path.read_bytes()
    if len(raw) < 28:
        raise ValueError(f"Invalid GLB/VRMA file: {path}")
    magic, _ver, _length = struct.unpack_from("<III", raw, 0)
    if magic != 0x46546C67:
        raise ValueError(f"Expected binary GLB/VRMA container: {path}")

    c0_len, _ = struct.unpack_from("<II", raw, 12)
    gltf = json.loads(raw[20 : 20 + c0_len].decode("utf-8"))
    c1_len, _ = struct.unpack_from("<II", raw, 20 + c0_len)
    bin_buf = raw[28 + c0_len : 28 + c0_len + c1_len]

    accs = gltf.get("accessors", [])
    bvs = gltf.get("bufferViews", [])
    comp_dtype = {
        5120: np.int8,
        5121: np.uint8,
        5122: np.int16,
        5123: np.uint16,
        5125: np.uint32,
        5126: np.float32,
    }
    type_count = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4}

    def read_acc(idx: int) -> np.ndarray:
        acc = accs[idx]
        bv = bvs[acc["bufferView"]]
        off = bv.get("byteOffset", 0) + acc.get("byteOffset", 0)
        n = acc["count"]
        k = type_count[acc["type"]]
        arr = np.frombuffer(bin_buf, dtype=comp_dtype[acc["componentType"]], count=n * k, offset=off)
        return arr.reshape(n, k) if k > 1 else arr

    nodes = gltf.get("nodes", [])
    node_to_raw_bone: dict[int, str] = {}
    passthrough_names = {"upperChest", "leftShoulder", "rightShoulder"}

    # 1. Official VRMC_vrm_animation humanoid mapping (preserving upperChest & shoulders for merging)
    vrma_ext = gltf.get("extensions", {}).get("VRMC_vrm_animation", {})
    for h_name, info in vrma_ext.get("humanoid", {}).get("humanBones", {}).items():
        if "node" not in info:
            continue
        if h_name in passthrough_names:
            node_to_raw_bone[int(info["node"])] = h_name
        else:
            canon = canonical_bone_name(h_name)
            if canon is not None:
                node_to_raw_bone[int(info["node"])] = canon

    # 2. Fallback node-name matching (VRM, Mixamo, Blender)
    for ni, nd in enumerate(nodes):
        if ni in node_to_raw_bone:
            continue
        canon = canonical_bone_name(nd.get("name", ""))
        if canon is not None:
            node_to_raw_bone[ni] = canon

    # Express local joint motion in the source T-pose axes, including non-humanoid parents.
    parents = {child: i for i, node in enumerate(nodes) for child in node.get("children", [])}
    rest_world: dict[int, np.ndarray] = {}
    identity = np.eye(3, dtype=np.float32)

    def world_rotation(i: int | None) -> np.ndarray:
        chain = []
        while i is not None and i not in rest_world:
            if i in chain:
                raise ValueError("Cycle in glTF node hierarchy")
            chain.append(i)
            i = parents.get(i)
        rotation = identity if i is None else rest_world[i]
        for index in reversed(chain):
            rotation = rotation @ _quat_to_mat3(nodes[index].get("rotation", (0, 0, 0, 1)))
            rest_world[index] = rotation
        return rotation

    rest_frames: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    hips_rest_pos = np.array([0.0, 0.9057, 0.0], dtype=np.float32)
    for ni, rname in node_to_raw_bone.items():
        nd = nodes[ni]
        parent_rotation = world_rotation(parents.get(ni))
        rest_frames[rname] = parent_rotation, world_rotation(ni).T
        if rname == "hips" and "translation" in nd:
            hips_rest_pos = np.array(nd["translation"], dtype=np.float32)

    hips_scale = 3.32 / max(0.2, float(hips_rest_pos[1]))

    def _sample_vec(times: np.ndarray, vals: np.ndarray, t_sec: float, is_quat: bool) -> np.ndarray:
        idx1 = int(np.searchsorted(times, t_sec, side="right"))
        if idx1 <= 0:
            return vals[0]
        if idx1 >= len(times):
            return vals[-1]
        t0, t1 = float(times[idx1 - 1]), float(times[idx1])
        frac = (t_sec - t0) / max(1e-6, t1 - t0)
        v0, v1 = vals[idx1 - 1], vals[idx1]
        if is_quat and float(np.dot(v0, v1)) < 0.0:
            v1 = -v1
        return v0 * (1.0 - frac) + v1 * frac

    clips: dict[str, BoneClip] = {}
    for a_idx, anim in enumerate(gltf.get("animations", [])):
        aname = anim.get("name") or f"anim_{a_idx}"
        samplers = anim.get("samplers", [])
        rot_tracks: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        hips_trans_track: tuple[np.ndarray, np.ndarray] | None = None
        duration = 0.0

        for ch in anim.get("channels", []):
            target = ch.get("target", {})
            if "node" not in target:
                continue
            rname = node_to_raw_bone.get(int(target["node"]))
            if rname is None:
                continue
            samp = samplers[int(ch["sampler"])]
            times = read_acc(int(samp["input"])).astype(np.float32).ravel()
            vals = read_acc(int(samp["output"])).astype(np.float32)
            if len(times) == 0:
                continue
            path_kind = target.get("path")
            if path_kind == "rotation" and vals.ndim == 2 and vals.shape[1] == 4:
                duration = max(duration, float(times[-1]))
                rot_tracks[rname] = (times, vals)
            elif path_kind == "translation" and rname == "hips" and vals.ndim == 2 and vals.shape[1] == 3:
                duration = max(duration, float(times[-1]))
                hips_trans_track = (times, vals)

        if not rot_tracks or duration <= 1e-4:
            continue

        steps = max(2, min(360, int(round(duration * sample_fps)) + 1))
        kfs: list[BoneKeyframe] = []
        eye3 = np.eye(3, dtype=np.float32)

        for s_i in range(steps):
            u = s_i / float(steps - 1)
            t_sec = u * duration

            raw_mats: dict[str, np.ndarray] = {}
            for rname, (times, quats) in rot_tracks.items():
                q = _sample_vec(times, quats, t_sec, is_quat=True)
                rm = _quat_to_mat3((float(q[0]), float(q[1]), float(q[2]), float(q[3])))
                parent_rotation, inverse_bind = rest_frames[rname]
                raw_mats[rname] = parent_rotation @ rm @ inverse_bind

            # Merge upperChest -> chest and shoulders -> upperArms so torso & arm reach stay faithful
            if "upperChest" in raw_mats:
                raw_mats["chest"] = raw_mats.get("chest", eye3) @ raw_mats.pop("upperChest")
            if "leftShoulder" in raw_mats:
                raw_mats["leftUpperArm"] = raw_mats.pop("leftShoulder") @ raw_mats.get("leftUpperArm", eye3)
            if "rightShoulder" in raw_mats:
                raw_mats["rightUpperArm"] = raw_mats.pop("rightShoulder") @ raw_mats.get("rightUpperArm", eye3)

            pose_map: dict[str, BoneTransform] = {}
            for bname, r_rel in raw_mats.items():
                b_bone = _ROXY_BIND_R.get(bname)
                if b_bone is None:
                    continue
                parent_name = _ROXY_PARENTS.get(bname)
                b_parent = _ROXY_BIND_R.get(parent_name, eye3) if parent_name is not None else eye3
                r_roxy = b_parent @ r_rel @ b_bone.T
                euler = _mat3_to_euler_yxz_deg(r_roxy)
                pose_map[bname] = BoneTransform(rot=euler)

            if hips_trans_track is not None:
                ht = _sample_vec(hips_trans_track[0], hips_trans_track[1], t_sec, is_quat=False)
                delta = (ht - hips_rest_pos) * hips_scale
                cur_hips = pose_map.get("hips", _IDENTITY_TRANSFORM)
                pose_map["hips"] = BoneTransform(
                    rot=cur_hips.rot,
                    pos=(float(delta[0]), float(delta[1]), float(delta[2])),
                )

            kfs.append(BoneKeyframe(u=u, pose=pose_map))

        clips[aname] = BoneClip(duration=duration, keyframes=tuple(kfs), loop=False, smooth=False)

    return clips


_VRMA_PACK_FILES: tuple[tuple[str, str], ...] = (
    ("vrma_show", "VRMA_01.vrma"),
    ("vrma_greeting", "VRMA_02.vrma"),
    ("vrma_peace", "VRMA_03.vrma"),
    ("vrma_shoot", "VRMA_04.vrma"),
    ("vrma_spin", "VRMA_05.vrma"),
    ("vrma_model", "VRMA_06.vrma"),
    ("vrma_squat", "VRMA_07.vrma"),
)

VRMA_DANCE_KEYS: tuple[str, ...] = (
    "vrma_peace",
    "vrma_show",
    "vrma_model",
    "vrma_spin",
    "vrma_squat",
)


def register_bundled_vrma_clips() -> None:
    """Load extracted `.vrma` motion pack clips from `assets/animations/` into `ANIMATION_CLIPS`."""
    anim_dir = ASSETS_DIR / "animations"
    if not anim_dir.exists():
        return
    for key, fname in _VRMA_PACK_FILES:
        fpath = anim_dir / fname
        if not fpath.exists():
            continue
        try:
            loaded = load_gltf_animations(fpath)
            if loaded:
                ANIMATION_CLIPS[key] = next(iter(loaded.values()))
        except Exception:
            pass
    # Replace the basic procedural 'dance' loop with real mocap from VRMA_MotionPack
    if "vrma_peace" in ANIMATION_CLIPS:
        src = ANIMATION_CLIPS["vrma_peace"]
        ANIMATION_CLIPS["dance"] = BoneClip(
            duration=src.duration,
            keyframes=src.keyframes,
            loop=True,
            smooth=src.smooth,
        )


register_bundled_vrma_clips()
