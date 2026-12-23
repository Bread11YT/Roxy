"""Skeletal bone hierarchy, declarative keyframe animations, and mesh skinning for 3D Roxy."""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass, field

import numpy as np

MAX_BONES = 32

# (name, parent_name, head_world_pos, tail_world_pos) in GLTF Y-up space
ROXY_BONES: tuple[tuple[str, str | None, tuple[float, float, float], tuple[float, float, float]], ...] = (
    ("root", None, (0.0, 0.0, 0.0), (0.0, 0.55, 0.0)),
    ("hips", "root", (0.0, 3.32, 0.0), (0.0, 3.60, 0.0)),
    ("spine", "hips", (0.0, 3.60, 0.0), (0.0, 4.18, 0.0)),
    ("chest", "spine", (0.0, 4.18, 0.0), (0.0, 4.74, 0.02)),
    ("neck", "chest", (0.0, 4.74, 0.02), (0.0, 5.02, 0.05)),
    ("head", "neck", (0.0, 5.02, 0.05), (0.0, 5.75, 0.05)),
    ("pigtail_l_1", "head", (-0.42, 5.71, -0.05), (-0.72, 5.15, -0.09)),
    ("pigtail_l_2", "pigtail_l_1", (-0.72, 5.15, -0.09), (-0.82, 4.42, -0.15)),
    ("pigtail_r_1", "head", (0.42, 5.71, -0.05), (0.72, 5.15, -0.09)),
    ("pigtail_r_2", "pigtail_r_1", (0.72, 5.15, -0.09), (0.82, 4.42, -0.15)),
    ("halo", "head", (0.0, 6.05, 0.326), (0.0, 6.28, 0.326)),
    ("shoulder_l", "chest", (-0.48, 4.58, 0.0), (-0.84, 3.67, 0.12)),
    ("elbow_l", "shoulder_l", (-0.84, 3.67, 0.12), (-1.10, 3.16, 0.25)),
    ("wrist_l", "elbow_l", (-1.10, 3.16, 0.25), (-1.48, 2.80, 0.37)),
    ("shoulder_r", "chest", (0.48, 4.58, 0.0), (0.86, 3.90, 0.21)),
    ("elbow_r", "shoulder_r", (0.86, 3.90, 0.21), (1.01, 4.30, 0.60)),
    ("wrist_r", "elbow_r", (1.01, 4.30, 0.60), (1.25, 4.85, 0.82)),
    ("skirt", "hips", (0.0, 3.55, 0.0), (0.0, 2.65, 0.0)),
    ("toast_bag", "hips", (-0.55, 3.60, 0.53), (-0.60, 3.05, 0.53)),
    ("baguette", "hips", (0.52, 3.40, 0.42), (0.72, 2.55, 0.42)),
    ("thigh_l", "hips", (-0.32, 3.30, 0.0), (-0.34, 1.76, 0.02)),
    ("knee_l", "thigh_l", (-0.34, 1.76, 0.02), (-0.37, 0.77, 0.0)),
    ("ankle_l", "knee_l", (-0.37, 0.77, 0.0), (-0.37, 0.05, 0.30)),
    ("thigh_r", "hips", (0.32, 3.30, 0.0), (0.34, 1.76, 0.02)),
    ("knee_r", "thigh_r", (0.34, 1.76, 0.02), (0.37, 0.77, 0.0)),
    ("ankle_r", "knee_r", (0.37, 0.77, 0.0), (0.37, 0.05, 0.30)),
)


def _euler_yxz_matrix(rx_deg: float, ry_deg: float, rz_deg: float) -> np.ndarray:
    """Build 4x4 rotation matrix from Euler angles (degrees) in Y * X * Z order."""
    rx = math.radians(rx_deg)
    ry = math.radians(ry_deg)
    rz = math.radians(rz_deg)
    cx, sx = math.cos(rx), math.sin(rx)
    cy, sy = math.cos(ry), math.sin(ry)
    cz, sz = math.cos(rz), math.sin(rz)

    # Combined R = Ry * Rx * Rz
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
    """Single joint in the character skeleton."""

    index: int
    name: str
    parent_idx: int | None
    head_pos: tuple[float, float, float]
    tail_pos: tuple[float, float, float]
    local_bind_pos: tuple[float, float, float]


@dataclass
class BoneTransform:
    """Local animation offset relative to a bone's bind pose.

    Angles are in degrees `(pitch_x, yaw_y, roll_z)`:
    - `rx > 0` pitches forward/down (+Y -> +Z); for hanging legs, `rx < 0` kicks forward, `rx > 0` bends knee back.
    - `ry > 0` yaws right (+Z -> +X).
    - `rz > 0` rolls left (+X -> +Y), raising the right arm and tilting torso/head left.
    """

    rot: tuple[float, float, float] = (0.0, 0.0, 0.0)
    pos: tuple[float, float, float] = (0.0, 0.0, 0.0)
    scale: tuple[float, float, float] = (1.0, 1.0, 1.0)

    def lerp(self, other: BoneTransform, alpha: float) -> BoneTransform:
        a = max(0.0, min(1.0, alpha))
        b = 1.0 - a
        return BoneTransform(
            rot=(
                self.rot[0] * b + other.rot[0] * a,
                self.rot[1] * b + other.rot[1] * a,
                self.rot[2] * b + other.rot[2] * a,
            ),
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
    """Collection of per-bone local transforms representing a full character pose."""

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

    def merge_additive(self, other: SkeletonPose, weight: float = 1.0) -> None:
        for bname, tr in other.bones.items():
            cur = self.bones.get(bname, _IDENTITY_TRANSFORM)
            self.bones[bname] = cur.add(tr, weight=weight)

    def blend(self, other: SkeletonPose, alpha: float) -> SkeletonPose:
        keys = set(self.bones) | set(other.bones)
        return SkeletonPose(
            bones={k: self.get(k).lerp(other.get(k), alpha) for k in keys}
        )

    def copy(self) -> SkeletonPose:
        return SkeletonPose(
            bones={
                k: BoneTransform(rot=v.rot, pos=v.pos, scale=v.scale)
                for k, v in self.bones.items()
            }
        )


@dataclass(frozen=True)
class BoneKeyframe:
    """Pose snapshot at normalized clip time `u` in [0.0, 1.0]."""

    u: float
    pose: dict[str, BoneTransform]


@dataclass(frozen=True)
class BoneClip:
    """Declarative keyframe animation clip over named bones."""

    duration: float
    keyframes: tuple[BoneKeyframe, ...]
    loop: bool = False
    smooth: bool = True

    def sample(self, u: float) -> SkeletonPose:
        if not self.keyframes:
            return SkeletonPose()
        if self.loop:
            u = u % 1.0
        else:
            u = max(0.0, min(1.0, u))

        kfs = self.keyframes
        if u <= kfs[0].u:
            return SkeletonPose(dict(kfs[0].pose))
        if u >= kfs[-1].u:
            return SkeletonPose(dict(kfs[-1].pose))

        kf0, kf1 = kfs[0], kfs[-1]
        for a, b in zip(kfs, kfs[1:]):
            if a.u <= u <= b.u:
                kf0, kf1 = a, b
                break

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


def _kf(u: float, **bones: tuple[tuple[float, float, float], ...] | BoneTransform) -> BoneKeyframe:
    """Compact helper to build a BoneKeyframe from `bone=BoneTransform(...)` or `bone=(rx, ry, rz)`."""
    parsed: dict[str, BoneTransform] = {}
    for bname, val in bones.items():
        if isinstance(val, BoneTransform):
            parsed[bname] = val
        else:
            parsed[bname] = BoneTransform(rot=val)  # type: ignore[arg-type]
    return BoneKeyframe(u=u, pose=parsed)


# Easy-to-edit declarative skeletal animation library
ANIMATION_CLIPS: dict[str, BoneClip] = {
    "wave": BoneClip(
        duration=2.1,
        keyframes=(
            _kf(0.0),
            _kf(
                0.20,
                hips=BoneTransform(rot=(0, -3, 1.5)),
                chest=BoneTransform(rot=(-2, -5, 2.5)),
                head=BoneTransform(rot=(-2, 5, 7)),
                shoulder_r=(14, 4, 24),
                elbow_r=(8, 0, 26),
                wrist_r=(0, 6, -18),
                shoulder_l=(3, 0, -5),
                elbow_l=(-6, 0, -6),
                knee_r=(6, 0, 0),
                ankle_r=(-5, 0, 0),
            ),
            _kf(
                0.38,
                hips=BoneTransform(rot=(0, -4, 2)),
                chest=BoneTransform(rot=(-2, -6, 3)),
                head=BoneTransform(rot=(-3, 6, 8)),
                shoulder_r=(16, 6, 26),
                elbow_r=(6, 0, 38),
                wrist_r=(0, 10, -28),
                shoulder_l=(3, 0, -5),
                elbow_l=(-6, 0, -6),
                knee_r=(6, 0, 0),
                ankle_r=(-5, 0, 0),
            ),
            _kf(
                0.54,
                hips=BoneTransform(rot=(0, -4, 1)),
                chest=BoneTransform(rot=(-2, -5, 2)),
                head=BoneTransform(rot=(-2, 4, 6.5)),
                shoulder_r=(14, 4, 16),
                elbow_r=(8, 0, 8),
                wrist_r=(0, 2, -6),
                shoulder_l=(3, 0, -5),
                elbow_l=(-6, 0, -6),
                knee_r=(5, 0, 0),
                ankle_r=(-4, 0, 0),
            ),
            _kf(
                0.70,
                hips=BoneTransform(rot=(0, -4, 2)),
                chest=BoneTransform(rot=(-2, -6, 3)),
                head=BoneTransform(rot=(-3, 6, 8)),
                shoulder_r=(16, 6, 26),
                elbow_r=(6, 0, 38),
                wrist_r=(0, 10, -28),
                shoulder_l=(3, 0, -5),
                elbow_l=(-6, 0, -6),
                knee_r=(6, 0, 0),
                ankle_r=(-5, 0, 0),
            ),
            _kf(1.0),
        ),
    ),
    "jump": BoneClip(
        duration=0.88,
        keyframes=(
            _kf(0.0),
            # Anticipation crouch with real knee & hip bend
            _kf(
                0.16,
                hips=BoneTransform(rot=(10, 0, 0), pos=(0.0, -0.26, -0.02)),
                spine=BoneTransform(rot=(8, 0, 0)),
                chest=BoneTransform(rot=(6, 0, 0)),
                head=BoneTransform(rot=(-8, 0, 0)),
                skirt=BoneTransform(rot=(-14, 0, 0), scale=(1.08, 0.96, 1.08)),
                thigh_l=(-28, -3, -2),
                knee_l=(48, 0, 0),
                ankle_l=(-20, 0, 0),
                thigh_r=(-28, 3, 2),
                knee_r=(48, 0, 0),
                ankle_r=(-20, 0, 0),
                shoulder_l=(-14, 0, -6),
                elbow_l=(-18, 0, -8),
                shoulder_r=(-14, 0, 4),
                elbow_r=(-12, 0, 8),
            ),
            # Apex in midair with knees tucked slightly & arms up
            _kf(
                0.50,
                hips=BoneTransform(rot=(-5, 0, 0), pos=(0.0, 0.42, 0.02)),
                spine=BoneTransform(rot=(-4, 0, 0)),
                chest=BoneTransform(rot=(-4, 0, 0)),
                head=BoneTransform(rot=(-4, 0, 3)),
                skirt=BoneTransform(rot=(4, 0, 0), scale=(1.12, 0.98, 1.12)),
                thigh_l=(-12, -2, -3),
                knee_l=(26, 0, 0),
                ankle_l=(14, 0, 0),
                thigh_r=(-16, 2, 3),
                knee_r=(34, 0, 0),
                ankle_r=(14, 0, 0),
                shoulder_l=(12, 0, -28),
                elbow_l=(-14, 0, -18),
                shoulder_r=(12, 0, 26),
                elbow_r=(8, 0, 18),
            ),
            # Soft landing crouch
            _kf(
                0.84,
                hips=BoneTransform(rot=(9, 0, 0), pos=(0.0, -0.22, -0.02)),
                spine=BoneTransform(rot=(7, 0, 0)),
                chest=BoneTransform(rot=(5, 0, 0)),
                head=BoneTransform(rot=(-6, 0, 0)),
                skirt=BoneTransform(rot=(-12, 0, 0), scale=(1.08, 0.96, 1.08)),
                thigh_l=(-24, -2, -2),
                knee_l=(42, 0, 0),
                ankle_l=(-18, 0, 0),
                thigh_r=(-24, 2, 2),
                knee_r=(42, 0, 0),
                ankle_r=(-18, 0, 0),
                shoulder_l=(-8, 0, -10),
                elbow_l=(-12, 0, -8),
                shoulder_r=(-8, 0, 10),
                elbow_r=(-10, 0, 10),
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
                root=BoneTransform(rot=(0, 38, 0)),
                hips=BoneTransform(rot=(4, 0, 0), pos=(0.0, 0.06, 0.0)),
                chest=BoneTransform(rot=(0, 10, -3)),
                skirt=BoneTransform(scale=(1.08, 1.0, 1.08)),
                shoulder_l=(8, 0, -18),
                elbow_l=(-10, 0, -10),
                shoulder_r=(8, 0, 18),
                elbow_r=(8, 0, 12),
                knee_l=(12, 0, 0),
                ankle_l=(-8, 0, 0),
            ),
            _kf(
                0.50,
                root=BoneTransform(rot=(0, 180, 0)),
                hips=BoneTransform(rot=(-3, 0, 0), pos=(0.0, 0.16, 0.0)),
                chest=BoneTransform(rot=(-3, 8, 2)),
                head=BoneTransform(rot=(-4, 0, 4)),
                skirt=BoneTransform(scale=(1.15, 0.98, 1.15)),
                shoulder_l=(10, 0, -24),
                elbow_l=(-14, 0, -14),
                shoulder_r=(10, 0, 22),
                elbow_r=(10, 0, 16),
                thigh_l=(-6, 0, -3),
                knee_l=(18, 0, 0),
                ankle_l=(8, 0, 0),
                thigh_r=(-6, 0, 3),
                knee_r=(18, 0, 0),
                ankle_r=(8, 0, 0),
            ),
            _kf(
                0.85,
                root=BoneTransform(rot=(0, 322, 0)),
                hips=BoneTransform(rot=(4, 0, 0), pos=(0.0, 0.04, 0.0)),
                chest=BoneTransform(rot=(0, -8, 2)),
                skirt=BoneTransform(scale=(1.08, 1.0, 1.08)),
                shoulder_l=(6, 0, -14),
                elbow_l=(-8, 0, -8),
                shoulder_r=(6, 0, 14),
                elbow_r=(6, 0, 10),
                knee_r=(12, 0, 0),
                ankle_r=(-8, 0, 0),
            ),
            _kf(1.0, root=BoneTransform(rot=(0, 360, 0))),
        ),
    ),
    "dance": BoneClip(
        duration=1.65,
        loop=True,
        keyframes=(
            _kf(
                0.0,
                hips=BoneTransform(rot=(3, -8, -4), pos=(-0.05, -0.04, 0.0)),
                spine=BoneTransform(rot=(2, 4, 3)),
                chest=BoneTransform(rot=(0, 8, 4)),
                head=BoneTransform(rot=(2, -4, 7)),
                skirt=BoneTransform(rot=(-4, 0, 6), scale=(1.07, 0.99, 1.07)),
                shoulder_l=(14, 0, -18),
                elbow_l=(-20, 0, -14),
                wrist_l=(0, 0, 10),
                shoulder_r=(-6, 0, 8),
                elbow_r=(10, 0, 20),
                wrist_r=(0, 0, -14),
                thigh_l=(-10, -2, -4),
                knee_l=(20, 0, 0),
                ankle_l=(-10, 0, 4),
                thigh_r=(-4, 2, 2),
                knee_r=(8, 0, 0),
                ankle_r=(-4, 0, -2),
            ),
            _kf(
                0.25,
                hips=BoneTransform(rot=(-2, 0, 0), pos=(0.0, 0.10, 0.01)),
                spine=BoneTransform(rot=(-2, 0, 0)),
                chest=BoneTransform(rot=(-2, 0, 0)),
                head=BoneTransform(rot=(-4, 0, 0)),
                skirt=BoneTransform(rot=(2, 0, 0), scale=(1.10, 0.99, 1.10)),
                shoulder_l=(6, 0, -10),
                elbow_l=(-10, 0, -6),
                shoulder_r=(6, 0, 14),
                elbow_r=(12, 0, 16),
                thigh_l=(-4, 0, -2),
                knee_l=(8, 0, 0),
                ankle_l=(-4, 0, 0),
                thigh_r=(-4, 0, 2),
                knee_r=(8, 0, 0),
                ankle_r=(-4, 0, 0),
            ),
            _kf(
                0.50,
                hips=BoneTransform(rot=(3, 8, 4), pos=(0.05, -0.04, 0.0)),
                spine=BoneTransform(rot=(2, -4, -3)),
                chest=BoneTransform(rot=(0, -8, -4)),
                head=BoneTransform(rot=(2, 4, -7)),
                skirt=BoneTransform(rot=(-4, 0, -6), scale=(1.07, 0.99, 1.07)),
                shoulder_l=(-6, 0, -8),
                elbow_l=(-8, 0, -4),
                wrist_l=(0, 0, -8),
                shoulder_r=(16, 0, 22),
                elbow_r=(8, 0, 28),
                wrist_r=(0, 6, -18),
                thigh_l=(-4, -2, -2),
                knee_l=(8, 0, 0),
                ankle_l=(-4, 0, 2),
                thigh_r=(-10, 2, 4),
                knee_r=(20, 0, 0),
                ankle_r=(-10, 0, -4),
            ),
            _kf(
                0.75,
                hips=BoneTransform(rot=(-2, 0, 0), pos=(0.0, 0.10, 0.01)),
                spine=BoneTransform(rot=(-2, 0, 0)),
                chest=BoneTransform(rot=(-2, 0, 0)),
                head=BoneTransform(rot=(-4, 0, 0)),
                skirt=BoneTransform(rot=(2, 0, 0), scale=(1.10, 0.99, 1.10)),
                shoulder_l=(8, 0, -14),
                elbow_l=(-14, 0, -10),
                shoulder_r=(4, 0, 12),
                elbow_r=(8, 0, 14),
                thigh_l=(-4, 0, -2),
                knee_l=(8, 0, 0),
                ankle_l=(-4, 0, 0),
                thigh_r=(-4, 0, 2),
                knee_r=(8, 0, 0),
                ankle_r=(-4, 0, 0),
            ),
            _kf(
                1.0,
                hips=BoneTransform(rot=(3, -8, -4), pos=(-0.05, -0.04, 0.0)),
                spine=BoneTransform(rot=(2, 4, 3)),
                chest=BoneTransform(rot=(0, 8, 4)),
                head=BoneTransform(rot=(2, -4, 7)),
                skirt=BoneTransform(rot=(-4, 0, 6), scale=(1.07, 0.99, 1.07)),
                shoulder_l=(14, 0, -18),
                elbow_l=(-20, 0, -14),
                wrist_l=(0, 0, 10),
                shoulder_r=(-6, 0, 8),
                elbow_r=(10, 0, 20),
                wrist_r=(0, 0, -14),
                thigh_l=(-10, -2, -4),
                knee_l=(20, 0, 0),
                ankle_l=(-10, 0, 4),
                thigh_r=(-4, 2, 2),
                knee_r=(8, 0, 0),
                ankle_r=(-4, 0, -2),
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
                chest=(3, 0, 2),
                neck=(5, 0, 0),
                head=(10, 0, 3),
                shoulder_r=(4, 0, 8),
                elbow_r=(4, 0, 12),
                knee_l=(10, 0, 0),
                ankle_l=(-5, 0, 0),
                knee_r=(10, 0, 0),
                ankle_r=(-5, 0, 0),
            ),
            _kf(
                0.36,
                chest=(-2, 0, -2),
                neck=(-2, 0, 0),
                head=(-4, 0, -3),
                shoulder_r=(2, 0, 4),
                elbow_r=(0, 0, 4),
            ),
            _kf(
                0.56,
                hips=BoneTransform(pos=(0.0, -0.04, 0.0)),
                chest=(3, 0, 2),
                neck=(5, 0, 0),
                head=(10, 0, 3),
                shoulder_r=(4, 0, 8),
                elbow_r=(4, 0, 12),
                knee_l=(10, 0, 0),
                ankle_l=(-5, 0, 0),
                knee_r=(10, 0, 0),
                ankle_r=(-5, 0, 0),
            ),
            _kf(
                0.76,
                chest=(-2, 0, -2),
                neck=(-2, 0, 0),
                head=(-4, 0, -3),
                shoulder_r=(2, 0, 4),
                elbow_r=(0, 0, 4),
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
                hips=BoneTransform(rot=(2, 6, -2), pos=(0.04, -0.04, 0.0)),
                spine=(4, 4, 4),
                chest=(5, 6, 5),
                neck=(2, 4, 4),
                head=(4, 8, 12),
                shoulder_l=(6, 0, -8),
                elbow_l=(-14, 0, -10),
                shoulder_r=(6, 0, 6),
                elbow_r=(6, 0, 12),
                knee_l=(8, 0, 0),
                ankle_l=(-5, 0, 0),
                knee_r=(12, 0, 0),
                ankle_r=(-7, 0, 0),
            ),
            _kf(
                0.68,
                hips=BoneTransform(rot=(2, 6, -2), pos=(0.04, -0.04, 0.0)),
                spine=(4, 4, 4),
                chest=(5, 6, 5),
                neck=(2, 4, 4),
                head=(4, 8, 12),
                shoulder_l=(6, 0, -8),
                elbow_l=(-14, 0, -10),
                shoulder_r=(6, 0, 6),
                elbow_r=(6, 0, 12),
                knee_l=(8, 0, 0),
                ankle_l=(-5, 0, 0),
                knee_r=(12, 0, 0),
                ankle_r=(-7, 0, 0),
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
                hips=BoneTransform(rot=(8, 0, 0), pos=(0.0, -0.07, -0.04)),
                spine=(14, 0, 0),
                chest=(16, 0, 0),
                neck=(8, 0, 0),
                head=(12, 0, 0),
                skirt=BoneTransform(rot=(-8, 0, 0)),
                shoulder_l=(12, 6, 8),
                elbow_l=(-20, 0, 10),
                shoulder_r=(10, -6, -6),
                elbow_r=(14, 0, 12),
                thigh_l=(-10, 0, 0),
                knee_l=(16, 0, 0),
                ankle_l=(-6, 0, 0),
                thigh_r=(-10, 0, 0),
                knee_r=(16, 0, 0),
                ankle_r=(-6, 0, 0),
            ),
            _kf(
                0.68,
                hips=BoneTransform(rot=(8, 0, 0), pos=(0.0, -0.07, -0.04)),
                spine=(14, 0, 0),
                chest=(16, 0, 0),
                neck=(8, 0, 0),
                head=(12, 0, 0),
                skirt=BoneTransform(rot=(-8, 0, 0)),
                shoulder_l=(12, 6, 8),
                elbow_l=(-20, 0, 10),
                shoulder_r=(10, -6, -6),
                elbow_r=(14, 0, 12),
                thigh_l=(-10, 0, 0),
                knee_l=(16, 0, 0),
                ankle_l=(-6, 0, 0),
                thigh_r=(-10, 0, 0),
                knee_r=(16, 0, 0),
                ankle_r=(-6, 0, 0),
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
                hips=BoneTransform(rot=(-3, 0, 0), pos=(0.0, 0.14, 0.0)),
                chest=(-6, 0, 0),
                head=(-6, 0, 4),
                shoulder_l=(18, 0, -48),
                elbow_l=(-18, 0, -24),
                shoulder_r=(14, 0, 32),
                elbow_r=(12, 0, 20),
                thigh_l=(-8, 0, -2),
                knee_l=(16, 0, 0),
                ankle_l=(8, 0, 0),
                thigh_r=(-8, 0, 2),
                knee_r=(16, 0, 0),
                ankle_r=(8, 0, 0),
            ),
            _kf(
                0.45,
                hips=BoneTransform(rot=(4, 0, 0), pos=(0.0, -0.08, 0.0)),
                chest=(-3, 0, 3),
                head=(-4, 0, -4),
                shoulder_l=(14, 0, -34),
                elbow_l=(-12, 0, -14),
                shoulder_r=(12, 0, 24),
                elbow_r=(10, 0, 28),
                thigh_l=(-14, 0, 0),
                knee_l=(26, 0, 0),
                ankle_l=(-12, 0, 0),
                thigh_r=(-14, 0, 0),
                knee_r=(26, 0, 0),
                ankle_r=(-12, 0, 0),
            ),
            _kf(
                0.68,
                hips=BoneTransform(rot=(-3, 0, 0), pos=(0.0, 0.14, 0.0)),
                chest=(-6, 0, -3),
                head=(-6, 0, 4),
                shoulder_l=(18, 0, -48),
                elbow_l=(-18, 0, -24),
                shoulder_r=(14, 0, 32),
                elbow_r=(12, 0, 20),
                thigh_l=(-8, 0, -2),
                knee_l=(16, 0, 0),
                ankle_l=(8, 0, 0),
                thigh_r=(-8, 0, 2),
                knee_r=(16, 0, 0),
                ankle_r=(8, 0, 0),
            ),
            _kf(1.0),
        ),
    ),
}


class Skeleton:
    """Full hierarchical bone rig with forward kinematics and GPU skin matrix output."""

    def __init__(self, specs: tuple[tuple[str, str | None, tuple[float, float, float], tuple[float, float, float]], ...] = ROXY_BONES) -> None:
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

            if bone.parent_idx is None:
                w = local
            else:
                w = world[bone.parent_idx] @ local
            world[bone.index] = w
            skin[bone.index] = w @ self.inv_bind_matrices[bone.index]

        return world, skin


# ---------------------------------------------------------------------------
# Automatic Topological + Spatial Skinning Weight Computation
# ---------------------------------------------------------------------------

def _connected_components(pos: np.ndarray, indices: np.ndarray) -> list[np.ndarray]:
    """Return boolean vertex masks per topological connected component (merging split-normal verts)."""
    n_verts = len(pos)
    if n_verts == 0 or len(indices) == 0:
        return [np.ones(n_verts, dtype=bool)]

    q = np.round(pos * 10000.0).astype(np.int64)
    _, inv = np.unique(q, axis=0, return_inverse=True)
    n_u = int(inv.max()) + 1
    adj: list[list[int]] = [[] for _ in range(n_u)]
    tris = inv[indices.reshape(-1, 3)]
    for a, b, c in tris:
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
    """Skin a body_mesh primitive into hips/spine/chest/neck/head/skirt/thighs/knees/ankles."""
    n = len(pos)
    joints = np.zeros((n, 4), dtype=np.float32)
    weights = np.zeros((n, 4), dtype=np.float32)

    i_hips = skel.index_of("hips")
    i_spine = skel.index_of("spine")
    i_chest = skel.index_of("chest")
    i_neck = skel.index_of("neck")
    i_head = skel.index_of("head")
    i_skirt = skel.index_of("skirt")
    i_thigh_l = skel.index_of("thigh_l")
    i_knee_l = skel.index_of("knee_l")
    i_ankle_l = skel.index_of("ankle_l")
    i_thigh_r = skel.index_of("thigh_r")
    i_knee_r = skel.index_of("knee_r")
    i_ankle_r = skel.index_of("ankle_r")

    needs_comp_split = mat_name in ("Peach porcelain", "Cocoa • twill", "Filament", "Graphite")
    if needs_comp_split:
        comps = _connected_components(pos, indices)
    else:
        # Non-overlapping primitives only need fast left/right separation below y=2.55
        ys_all = pos[:, 1]
        xs_all = pos[:, 0]
        comps = []
        leg_l_mask = (ys_all < 2.55) & (xs_all < 0.0)
        leg_r_mask = (ys_all < 2.55) & (xs_all >= 0.0)
        torso_mask = ys_all >= 2.55
        for m in (leg_l_mask, leg_r_mask, torso_mask):
            if np.any(m):
                comps.append(m)
    for mask in comps:
        cp = pos[mask]
        min_y = float(cp[:, 1].min())
        max_y = float(cp[:, 1].max())
        mean_x = float(cp[:, 0].mean())
        ys = cp[:, 1]

        # 1. Thigh skin (completely distinct from skirt pleats)
        if mat_name == "Peach porcelain" and max_y < 3.45:
            i_th = i_thigh_l if mean_x < 0.0 else i_thigh_r
            i_kn = i_knee_l if mean_x < 0.0 else i_knee_r
            # Blend into hips at top (y=3.12..3.32) and slightly into knee near bottom (y=2.05..2.22)
            w_hips = _smoothstep_arr(ys, 3.08, 3.30)
            w_knee = (1.0 - _smoothstep_arr(ys, 2.02, 2.24)) * 0.25
            w_thigh = np.clip(1.0 - w_hips - w_knee, 0.0, 1.0)
            joints[mask, 0] = float(i_th)
            joints[mask, 1] = float(i_hips)
            joints[mask, 2] = float(i_kn)
            weights[mask, 0] = w_thigh
            weights[mask, 1] = w_hips
            weights[mask, 2] = w_knee
            continue

        # 2. Lower legs: stockings, garters, boots/sneakers (max_y < 2.48)
        if max_y < 2.48:
            is_left = mean_x < 0.0
            i_th = i_thigh_l if is_left else i_thigh_r
            i_kn = i_knee_l if is_left else i_knee_r
            i_an = i_ankle_l if is_left else i_ankle_r

            w_top = _smoothstep_arr(ys, 1.62, 1.94)  # thigh influence above knee
            w_bot = 1.0 - _smoothstep_arr(ys, 0.68, 0.90)  # ankle influence at/below ankle
            w_mid = np.clip(1.0 - w_top - w_bot, 0.0, 1.0)
            joints[mask, 0] = float(i_kn)
            joints[mask, 1] = float(i_th)
            joints[mask, 2] = float(i_an)
            weights[mask, 0] = w_mid
            weights[mask, 1] = w_top
            weights[mask, 2] = w_bot
            continue

        # 3. Skirt pleats, hem filament, and inner lining (bottom y in 2.50..2.80, top <= 3.65)
        if 2.50 <= min_y <= 2.80 and max_y <= 3.65:
            # Anchor waistband to hips, flare pleats with skirt bone
            w_skirt = 1.0 - _smoothstep_arr(ys, 3.30, 3.55)
            _set_two_bone_blend(joints, weights, mask, i_hips, i_skirt, w_skirt)
            continue

        # 4. Neck (Peach porcelain above y=4.60)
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

        # 5. Torso (pelvis/belt -> spine -> chest -> hoodie collar)
        w_hips = 1.0 - _smoothstep_arr(ys, 3.45, 3.74)
        w_chest = _smoothstep_arr(ys, 4.02, 4.34)
        w_spine = np.clip(1.0 - w_hips - w_chest, 0.0, 1.0)
        joints[mask, 0] = float(i_spine)
        joints[mask, 1] = float(i_hips)
        joints[mask, 2] = float(i_chest)
        weights[mask, 0] = w_spine
        weights[mask, 1] = w_hips
        weights[mask, 2] = w_chest

    # Normalize weights defensively
    wsum = weights.sum(axis=1, keepdims=True)
    bad = (wsum[:, 0] < 1e-6)
    if np.any(bad):
        joints[bad, 0] = float(i_hips)
        weights[bad, 0] = 1.0
        wsum = weights.sum(axis=1, keepdims=True)
    weights /= wsum
    return joints, weights


def _point_segment_proj(pts: np.ndarray, a: np.ndarray, b: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return `(dist_to_segment, t_along_0_to_1)` for points `pts` against segment `[a, b]`."""
    ab = b - a
    len2 = float(np.dot(ab, ab))
    if len2 < 1e-8:
        d = np.linalg.norm(pts - a, axis=1)
        return d, np.zeros(len(pts), dtype=np.float32)
    t = np.clip(((pts - a) @ ab) / len2, 0.0, 1.0)
    proj = a + t[:, None] * ab
    d = np.linalg.norm(pts - proj, axis=1)
    return d.astype(np.float32), t.astype(np.float32)


def _skin_arm_primitive(
    skel: Skeleton,
    pos_world: np.ndarray,
    side: str,
    mat_name: str,
) -> tuple[np.ndarray, np.ndarray]:
    """Skin left or right arm smoothly across shoulder -> elbow -> wrist."""
    n = len(pos_world)
    i_sh = skel.index_of(f"shoulder_{side}")
    i_el = skel.index_of(f"elbow_{side}")
    i_wr = skel.index_of(f"wrist_{side}")

    # Hand skin is rigidly bound to wrist
    if mat_name == "Peach porcelain":
        return _skin_rigid(n, i_wr)

    p_sh = np.array(skel.by_name[f"shoulder_{side}"].head_pos, dtype=np.float32)
    p_el = np.array(skel.by_name[f"elbow_{side}"].head_pos, dtype=np.float32)
    p_wr = np.array(skel.by_name[f"wrist_{side}"].head_pos, dtype=np.float32)
    p_tip = np.array(skel.by_name[f"wrist_{side}"].tail_pos, dtype=np.float32)

    d_upper, t_upper = _point_segment_proj(pos_world, p_sh, p_el)
    d_fore, t_fore = _point_segment_proj(pos_world, p_el, p_wr)
    d_hand, _ = _point_segment_proj(pos_world, p_wr, p_tip)

    joints = np.zeros((n, 4), dtype=np.float32)
    weights = np.zeros((n, 4), dtype=np.float32)

    # Cuff (Brioche) sits strictly around wrist
    if mat_name == "Brioche":
        return _skin_rigid(n, i_wr)

    in_hand = (d_hand <= d_fore) & (d_hand <= d_upper)
    in_fore = (~in_hand) & (d_fore <= d_upper)
    in_upper = ~(in_hand | in_fore)

    # Hand segment -> 100% wrist
    if np.any(in_hand):
        joints[in_hand, 0] = float(i_wr)
        weights[in_hand, 0] = 1.0

    # Upper arm segment -> shoulder blended smoothly into elbow near t_upper >= 0.72
    if np.any(in_upper):
        w_el = _smoothstep_arr(t_upper[in_upper], 0.72, 1.0) * 0.5
        _set_two_bone_blend(joints, weights, in_upper, i_sh, i_el, w_el)

    # Forearm segment -> blend shoulder->elbow near elbow (t_fore <= 0.28), elbow->wrist near wrist (t_fore >= 0.68)
    if np.any(in_fore):
        tf = t_fore[in_fore]
        w_sh = (1.0 - _smoothstep_arr(tf, 0.0, 0.28)) * 0.5
        w_wr = _smoothstep_arr(tf, 0.68, 0.96)
        w_el = np.clip(1.0 - w_sh - w_wr, 0.0, 1.0)
        joints[in_fore, 0] = float(i_el)
        joints[in_fore, 1] = float(i_sh)
        joints[in_fore, 2] = float(i_wr)
        weights[in_fore, 0] = w_el
        weights[in_fore, 1] = w_sh
        weights[in_fore, 2] = w_wr

    return joints, weights


def _skin_pigtail_primitive(
    skel: Skeleton,
    pos_world: np.ndarray,
    side: str,
) -> tuple[np.ndarray, np.ndarray]:
    """Skin pigtail smoothly along 2-bone chain `pigtail_{side}_1 -> pigtail_{side}_2`."""
    n = len(pos_world)
    i_1 = skel.index_of(f"pigtail_{side}_1")
    i_2 = skel.index_of(f"pigtail_{side}_2")
    joints = np.zeros((n, 4), dtype=np.float32)
    weights = np.zeros((n, 4), dtype=np.float32)
    # Blend from root (y >= 5.52) to lower curl (y <= 4.92)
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
    """Compute `(joints, weights)` of shape `(N, 4)` float32 for a GLTF primitive in world bind pose."""
    n = len(pos_world)
    if node_name == "body_mesh":
        return _skin_body_primitive(skel, pos_world, indices, mat_name)
    if node_name == "arm_left_mesh":
        return _skin_arm_primitive(skel, pos_world, "l", mat_name)
    if node_name == "arm_right_mesh":
        return _skin_arm_primitive(skel, pos_world, "r", mat_name)
    if node_name == "pigtail_left_mesh":
        return _skin_pigtail_primitive(skel, pos_world, "l")
    if node_name == "pigtail_right_mesh":
        return _skin_pigtail_primitive(skel, pos_world, "r")
    if node_name in ("head_mesh", "Roxy"):
        return _skin_rigid(n, skel.index_of("head"))
    if node_name == "halo_mesh":
        return _skin_rigid(n, skel.index_of("halo"))
    if node_name == "toast_bag_mesh":
        return _skin_rigid(n, skel.index_of("toast_bag"))
    if node_name == "baguette_mesh":
        return _skin_rigid(n, skel.index_of("baguette"))
    return _skin_rigid(n, skel.index_of("root"))
