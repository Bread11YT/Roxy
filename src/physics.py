"""Animation state machine, spring-pendulum physics, and floating particles."""

from __future__ import annotations

import math
import random
from dataclasses import dataclass, field

import numpy as np

from .skeleton import ANIMATION_CLIPS, VRMA_DANCE_KEYS, Skeleton, SkeletonPose


@dataclass
class Spring1D:
    """Damped harmonic spring for hair/body sway."""

    value: float = 0.0
    velocity: float = 0.0
    stiffness: float = 130.0
    damping: float = 8.5

    def step(self, dt: float, target: float = 0.0, impulse: float = 0.0) -> float:
        self.velocity += impulse
        accel = -self.stiffness * (self.value - target) - self.damping * self.velocity
        self.velocity += accel * dt
        self.value += self.velocity * dt
        return self.value


@dataclass
class Particle:
    """Floating visual effect particle (sparkle, heart, zzz, note)."""

    kind: str  # "sparkle" | "heart" | "z" | "note"
    x: float  # canvas coordinates (0..864)
    y: float  # canvas coordinates (0..1152)
    vx: float
    vy: float
    age: float = 0.0
    lifetime: float = 1.4
    size: float = 14.0
    phase: float = 0.0


@dataclass
class RigState:
    """Instantaneous render parameters computed each frame."""

    breath: float = 0.0
    halo_bob: float = 0.0
    halo_glow: float = 0.5
    head_tilt_deg: float = 0.0
    head_dx: float = 0.0
    head_dy: float = 0.0
    body_tilt_deg: float = 0.0
    body_sway_x: float = 0.0
    body_jump: float = 0.0
    body_squash_y: float = 1.0
    body_yaw_offset_deg: float = 0.0
    arm_left_deg: float = 0.0
    arm_left_fwd_deg: float = 0.0
    arm_left_elbow_deg: float = 0.0
    arm_left_elbow_fwd_deg: float = 0.0
    arm_right_deg: float = 0.0
    arm_right_fwd_deg: float = 0.0
    arm_right_elbow_deg: float = 0.0
    arm_right_elbow_fwd_deg: float = 0.0
    arm_right_wrist_deg: float = 0.0
    toast_swing_deg: float = 0.0
    toast_swing_x_deg: float = 0.0
    toast_twist_deg: float = 0.0
    baguette_swing_deg: float = 0.0
    pigtail_left_deg: float = 0.0
    pigtail_right_deg: float = 0.0
    look_x: float = 0.0  # -1..1
    look_y: float = 0.0  # -1..1
    blink: float = 0.0  # 0 (open) .. 1 (closed)
    mood: str = "neutral"  # neutral | happy | wink | sleepy | surprised
    mouth: str = "neutral"  # neutral | happy | cat | sleepy | surprised
    blush_alpha: float = 0.0
    active_action: str | None = None
    pose: SkeletonPose = field(default_factory=SkeletonPose)
    particles: list[Particle] = field(default_factory=list)


class CompanionAnimator:
    """Drives natural 60 FPS animations, blinking, gaze, moods, and physics."""

    def __init__(self) -> None:
        self.time_sec: float = 0.0
        self.state = RigState()

        self.pigtail_l = Spring1D(stiffness=115.0, damping=6.2)
        self.pigtail_r = Spring1D(stiffness=115.0, damping=6.2)
        self.body_spring = Spring1D(stiffness=160.0, damping=11.0)
        self.toast_spring = Spring1D(stiffness=95.0, damping=3.8)
        self.toast_fwd_spring = Spring1D(stiffness=105.0, damping=4.2)
        self.toast_twist_spring = Spring1D(stiffness=115.0, damping=4.6)
        self.baguette_spring = Spring1D(stiffness=145.0, damping=6.5)
        self.music_nod_spring = Spring1D(stiffness=185.0, damping=11.5)
        self.music_bounce_spring = Spring1D(stiffness=170.0, damping=10.5)
        self._kinematics_skel = Skeleton()
        self._prev_hips_world_x: float = 0.0
        self._prev_hips_world_y: float = 3.3
        self._prev_hips_yaw: float = 0.0
        self._prev_toast_pen: float = 0.0

        self._target_look_x: float = 0.0
        self._target_look_y: float = 0.0
        self._saccade_x: float = 0.0
        self._saccade_y: float = 0.0
        self._next_saccade_t: float = 3.0

        self._next_blink_t: float = 2.6
        self._blink_timer: float = -1.0
        self._blink_duration: float = 0.22
        self._double_blink_queued: bool = False

        self._forced_mood: str = "auto"
        self._temp_mood: str | None = None
        self._temp_mood_until: float = 0.0

        self._speaking_until: float = 0.0
        self._blush_target: float = 0.0

        self._action_name: str | None = None
        self._action_start: float = 0.0
        self._action_until: float = 0.0
        self._transition_pose: SkeletonPose | None = None
        self._transition_start = 0.0
        self._loop_action: str | None = None
        self._next_idle_action_t: float = 14.0
        self._next_dance_note_t: float = 0.0

        self._is_dragging: bool = False
        self._is_sleepy_idle: bool = False
        self._next_zzz_t: float = 0.0

        # Music reactivity state
        self._music_active: bool = False
        self._music_style: str = "auto"
        self._music_energy: float = 0.0
        self._music_bass: float = 0.0
        self._music_mid: float = 0.0
        self._music_high: float = 0.0
        self._music_beat_pulse: float = 0.0
        self._music_last_beat_count: int = 0
        self._music_beat_sign: float = 1.0
        self._music_mix: float = 0.0
        self._music_dance_mix: float = 0.0
        self._next_music_note_t: float = 0.0
        self._music_vrma_keys: tuple[str, ...] = tuple(k for k in VRMA_DANCE_KEYS if k in ANIMATION_CLIPS)
        self._music_vrma_idx: int = 0
        self._music_vrma_t: float = 0.0
        self._was_music_vrma: bool = False

    def set_forced_mood(self, mood: str) -> None:
        self._forced_mood = mood

    def set_idle_sleep(self, sleeping: bool) -> None:
        if sleeping and not self._is_sleepy_idle:
            self._next_zzz_t = self.time_sec + 0.4
        self._is_sleepy_idle = sleeping

    def set_dragging(self, dragging: bool) -> None:
        self._is_dragging = dragging

    def trigger_mood(self, mood: str, duration: float = 2.4, blush: bool = False) -> None:
        self._temp_mood = mood
        self._temp_mood_until = self.time_sec + duration
        if blush:
            self._blush_target = 1.0

    def trigger_speaking(self, duration: float = 2.2) -> None:
        self._speaking_until = max(self._speaking_until, self.time_sec + duration)

    def trigger_action(self, action: str, duration: float | None = None) -> None:
        """Start a one-shot expressive body/limb animation."""
        default_durations = {
            "wave": 2.1,
            "jump": 0.88,
            "twirl": 1.25,
            "nod": 2.4,
            "peek": 2.1,
            "bow": 2.0,
            "cheer": 2.1,
        }
        if duration is not None:
            dur = duration
        elif action in default_durations:
            dur = default_durations[action]
        elif action in ANIMATION_CLIPS:
            dur = ANIMATION_CLIPS[action].duration
        else:
            dur = 2.0
        self._action_name = action
        self._action_start = self.time_sec
        self._action_until = self.time_sec + dur
        self._next_idle_action_t = self.time_sec + random.uniform(14.0, 24.0)
        if action == "jump":
            self.pigtail_l.velocity += -38.0
            self.pigtail_r.velocity += 38.0
            self.toast_spring.velocity += -45.0
        elif action == "wave" and self._forced_mood == "auto" and not self._is_sleepy_idle:
            self.trigger_mood("happy", duration=dur * 0.92, blush=True)
        elif action == "twirl":
            self.pigtail_l.velocity += -55.0
            self.pigtail_r.velocity += 55.0
            self.toast_spring.velocity += 60.0
            self.baguette_spring.velocity += -45.0

    def set_loop_action(self, action: str | None) -> None:
        """Enable or disable a continuous loop action such as 'dance'."""
        self._loop_action = action
        if action is not None:
            self._action_name = None
            self._next_dance_note_t = self.time_sec + 0.25

    def kick_accessory(self, zone: str) -> None:
        """Add lively spring impulse when clicking toast bag or baguette."""
        if zone == "toast":
            self.toast_spring.velocity += random.choice((-115.0, 115.0))
            self.toast_fwd_spring.velocity += -125.0
            self.toast_twist_spring.velocity += random.choice((-95.0, 95.0))
        elif zone == "baguette":
            self.baguette_spring.velocity += random.choice((-80.0, 80.0))

    def set_gaze_target(self, nx: float, ny: float) -> None:
        self._target_look_x = max(-1.0, min(1.0, nx))
        self._target_look_y = max(-1.0, min(1.0, ny))

    def set_music_state(
        self,
        active: bool,
        energy: float = 0.0,
        bass: float = 0.0,
        mid: float = 0.0,
        high: float = 0.0,
        beat_pulse: float = 0.0,
        beat_count: int = 0,
        style: str = "auto",
    ) -> None:
        """Feed live audio energy and beat onsets so Roxy grooves with music."""
        self._music_active = bool(active)
        self._music_energy = max(0.0, min(1.0, float(energy)))
        self._music_bass = max(0.0, min(1.0, float(bass)))
        self._music_mid = max(0.0, min(1.0, float(mid)))
        self._music_high = max(0.0, min(1.0, float(high)))
        self._music_beat_pulse = max(0.0, min(1.0, float(beat_pulse)))
        self._music_style = style if style in ("auto", "nod", "dance") else "auto"

        if beat_count < self._music_last_beat_count:
            self._music_last_beat_count = beat_count
        elif beat_count > self._music_last_beat_count:
            self._music_last_beat_count = beat_count
            self._music_beat_sign = -self._music_beat_sign
            if (
                self._music_active
                and not self._is_sleepy_idle
                and self._forced_mood != "sleepy"
                and not self._is_dragging
            ):
                strength = 0.55 + 0.65 * max(self._music_bass, self._music_energy)
                self.music_nod_spring.velocity += 22.0 * strength
                self.music_bounce_spring.velocity += 1.9 * strength
                self.pigtail_l.velocity += self._music_beat_sign * 16.0 * strength
                self.pigtail_r.velocity += self._music_beat_sign * 16.0 * strength
                self.toast_spring.velocity += -self._music_beat_sign * 20.0 * strength
                self.baguette_spring.velocity += self._music_beat_sign * 14.0 * strength
                if (
                    self._music_style != "nod"
                    and self._music_energy > 0.25
                    and self._action_name is None
                    and self._loop_action is None
                    and self.time_sec >= self._next_music_note_t
                ):
                    self._next_music_note_t = self.time_sec + random.uniform(1.6, 3.0)
                    self.spawn_burst(
                        random.choice(("note", "sparkle")),
                        432.0 + self._music_beat_sign * 85.0,
                        145.0,
                        count=1,
                    )

    @staticmethod
    def _seg_closest_point(a: np.ndarray, b: np.ndarray, p: np.ndarray) -> tuple[float, np.ndarray]:
        ab = b - a
        denom = float(np.dot(ab, ab))
        u = float(np.clip(np.dot(p - a, ab) / max(1e-8, denom), 0.0, 1.0))
        c = a + u * ab
        return float(np.linalg.norm(p - c)), c

    def _compute_toast_dynamics(
        self,
        pose: SkeletonPose,
        dt: float,
        toast_target_z: float,
        toast_target_x: float,
    ) -> tuple[float, float, float]:
        """Compute body-inertia impulses and arm/thigh collision deflection for toastBag."""
        wm, _ = self._kinematics_skel.compute_transforms(pose)
        skel = self._kinematics_skel
        hips_i = skel.index_of("hips")
        hips_m = wm[hips_i]

        # 1. Inertial swing from hips translation & yaw velocity (drives lively sway in all animations)
        hx = float(hips_m[0, 3])
        hy = float(hips_m[1, 3])
        hyaw = math.degrees(math.atan2(float(hips_m[0, 2]), float(hips_m[2, 2])))
        dyaw = ((hyaw - self._prev_hips_yaw + 180.0) % 360.0) - 180.0
        vx_hips = (hx - self._prev_hips_world_x) / dt
        vy_hips = (hy - self._prev_hips_world_y) / dt
        vyaw = dyaw / dt
        self._prev_hips_world_x = hx
        self._prev_hips_world_y = hy
        self._prev_hips_yaw = hyaw

        self.toast_spring.velocity += max(-120.0, min(120.0, -vx_hips * 22.0 + vyaw * 0.45)) * dt * 10.0
        self.toast_fwd_spring.velocity += max(-120.0, min(120.0, -abs(vyaw) * 0.35 + vy_hips * 24.0)) * dt * 10.0
        self.toast_twist_spring.velocity += max(-90.0, min(90.0, -vyaw * 0.35)) * dt * 10.0
        self.baguette_spring.velocity += max(-90.0, min(90.0, -vx_hips * 16.0 - vyaw * 0.32)) * dt * 10.0

        # 2. Arm & thigh collision avoidance in hips-local space so limbs never clip through toastBag
        hinv = np.linalg.inv(hips_m)

        def _in_hips(bname: str, local: tuple[float, float, float] = (0.0, 0.0, 0.0)) -> np.ndarray:
            idx = skel.index_of(bname)
            m = wm[idx]
            pw = m[:3, :3] @ np.array(local, dtype=np.float32) + m[:3, 3]
            return (hinv[:3, :3] @ pw + hinv[:3, 3]).astype(np.float32)

        bag_rest = np.array([-0.68, -0.05, 0.70], dtype=np.float32)
        ru = _in_hips("rightUpperArm")
        rl = _in_hips("rightLowerArm")
        rh = _in_hips("rightHand")
        rtip = _in_hips("rightHand", (-0.13, -0.10, 0.05))
        lu = _in_hips("leftUpperArm")
        ll = _in_hips("leftLowerArm")
        lh = _in_hips("leftHand")
        ltip = _in_hips("leftHand", (0.13, -0.10, 0.05))
        rleg_t = _in_hips("rightUpperLeg")
        rleg_k = _in_hips("rightLowerLeg")

        segments = (
            (ru, rl, 0.37),
            (rl, rh, 0.43),
            (rh, rtip, 0.41),
            (ll, lh, 0.40),
            (lh, ltip, 0.38),
            (rleg_t, rleg_k, 0.34),
        )
        best_pen = 0.0
        best_push = np.zeros(3, dtype=np.float32)
        for a, b, clear_r in segments:
            d, c = self._seg_closest_point(a, b, bag_rest)
            pen = clear_r - d
            if pen > best_pen:
                best_pen = pen
                vec = bag_rest - c
                nrm = float(np.linalg.norm(vec))
                best_push = (vec / nrm) if nrm > 1e-4 else np.array([-0.7, 0.0, 0.7], dtype=np.float32)

        col_z = 0.0
        col_x = 0.0
        col_y = 0.0
        if best_pen > 0.0:
            # Swing bag outward (-Z rot) and moderately forward (-X rot) away from the colliding limb
            out_bias = float(best_push[0])
            fwd_bias = max(0.30, float(best_push[2]) * 0.70 + 0.30)
            col_z = max(-38.0, min(14.0, (out_bias * 0.75 - 0.55) * best_pen * 140.0))
            col_x = max(-34.0, -fwd_bias * best_pen * 115.0)
            col_y = max(-22.0, min(22.0, -out_bias * best_pen * 65.0))
            if best_pen > self._prev_toast_pen + 0.015:
                bump = min(1.0, (best_pen - self._prev_toast_pen) * 14.0)
                self.toast_spring.velocity += (col_z - self.toast_spring.value) * 3.5 * bump
                self.toast_fwd_spring.velocity += (col_x - self.toast_fwd_spring.value) * 3.5 * bump
        self._prev_toast_pen = best_pen

        sz = max(-42.0, min(32.0, self.toast_spring.step(dt, toast_target_z + col_z)))
        sx = max(-48.0, min(22.0, self.toast_fwd_spring.step(dt, toast_target_x + col_x)))
        sy = max(-28.0, min(28.0, self.toast_twist_spring.step(dt, col_y)))
        return sx, sy, sz

    def apply_drag_velocity(self, vx_px_per_sec: float, vy_px_per_sec: float) -> None:
        """Apply horizontal/vertical drag impulse to hair and body tilt."""
        # Clamp impulse so dragging feels lively without spinning out
        imp_x = max(-220.0, min(220.0, vx_px_per_sec * 0.14))
        imp_y = max(-90.0, min(90.0, vy_px_per_sec * 0.05))
        self.pigtail_l.velocity += -imp_x * 0.55 - imp_y * 0.20
        self.pigtail_r.velocity += -imp_x * 0.55 + imp_y * 0.20
        self.body_spring.velocity += imp_x * 0.16
        self.toast_spring.velocity += -imp_x * 0.42
        self.toast_fwd_spring.velocity += -abs(imp_x) * 0.18 - imp_y * 0.25
        self.toast_twist_spring.velocity += imp_x * 0.22
        self.baguette_spring.velocity += -imp_x * 0.24

    def spawn_burst(self, kind: str, cx: float, cy: float, count: int = 5) -> None:
        for _ in range(count):
            angle = random.uniform(-math.pi * 0.85, -math.pi * 0.15)
            speed = random.uniform(28.0, 68.0)
            self.state.particles.append(
                Particle(
                    kind=kind,
                    x=cx + random.uniform(-34.0, 34.0),
                    y=cy + random.uniform(-16.0, 14.0),
                    vx=math.cos(angle) * speed,
                    vy=math.sin(angle) * speed - 18.0,
                    lifetime=random.uniform(1.0, 1.7),
                    size=random.uniform(13.0, 21.0),
                    phase=random.uniform(0.0, math.tau),
                )
            )

    def _resolve_mood(self) -> str:
        if self._temp_mood is not None and self.time_sec < self._temp_mood_until:
            return self._temp_mood
        self._temp_mood = None
        if self._forced_mood != "auto":
            return self._forced_mood
        if self._is_sleepy_idle:
            return "sleepy"
        return "neutral"

    def step(self, dt: float) -> RigState:
        dt = max(0.001, min(0.05, dt))
        self.time_sec += dt
        t = self.time_sec

        mood = self._resolve_mood()
        self.state.mood = mood

        # Breathing & floating halo
        breath_speed = 1.15 if mood == "sleepy" else 1.65
        self.state.breath = 0.5 + 0.5 * math.sin(t * breath_speed)
        self.state.halo_bob = math.sin(t * 2.1) * 3.8
        self.state.halo_glow = 0.55 + 0.45 * math.sin(t * 2.7)

        music_target = 1.0 if (self._music_active and mood != "sleepy" and not self._is_dragging) else 0.0
        music_rate = 5.0 if music_target > self._music_mix else 2.2
        self._music_mix += (music_target - self._music_mix) * (1.0 - math.exp(-dt * music_rate))
        if self._music_style == "nod":
            dance_goal = 0.0
        elif self._music_style == "dance":
            dance_goal = 1.0
        else:
            dance_goal = max(0.0, min(1.0, (self._music_energy - 0.22) / 0.40))
        self._music_dance_mix += (dance_goal - self._music_dance_mix) * (1.0 - math.exp(-dt * 2.2))

        nod_val = self.music_nod_spring.step(dt, 0.0)
        bounce_val = max(-0.08, self.music_bounce_spring.step(dt, 0.0))
        if self._music_mix > 0.01:
            self.state.halo_glow = min(
                1.25,
                self.state.halo_glow + self._music_mix * (0.25 * self._music_high + 0.30 * self._music_beat_pulse),
            )

        # Occasional subtle idle eye glance saccades
        if t >= self._next_saccade_t:
            self._saccade_x = random.uniform(-0.14, 0.14)
            self._saccade_y = random.uniform(-0.09, 0.09)
            self._next_saccade_t = t + random.uniform(2.5, 5.8)

        gx = self._target_look_x + self._saccade_x * 0.45
        gy = self._target_look_y + self._saccade_y * 0.45
        lerp = 1.0 - math.exp(-11.0 * dt)
        self.state.look_x += (gx - self.state.look_x) * lerp
        self.state.look_y += (gy - self.state.look_y) * lerp

        # Natural blinking
        if self._blink_timer < 0.0 and t >= self._next_blink_t:
            self._blink_timer = 0.0
            if not self._double_blink_queued and random.random() < 0.22:
                self._double_blink_queued = True
                self._next_blink_t = t + 0.28
            else:
                self._double_blink_queued = False
                self._next_blink_t = t + random.uniform(2.4, 5.8)

        if self._blink_timer >= 0.0:
            self._blink_timer += dt
            u = self._blink_timer / self._blink_duration
            if u >= 1.0:
                self._blink_timer = -1.0
                self.state.blink = 0.0
            else:
                # Quick close (0..0.4), brief hold, smooth open (0.5..1.0)
                self.state.blink = math.sin(min(1.0, u) * math.pi) ** 0.75
        else:
            self.state.blink = 0.0

        # Resolve current body/limb action (one-shot takes priority over loop)
        active_action: str | None = None
        action_u = 0.0
        if self._action_name is not None and t < self._action_until:
            active_action = self._action_name
            span = max(0.05, self._action_until - self._action_start)
            action_u = max(0.0, min(1.0, (t - self._action_start) / span))
        else:
            self._action_name = None
            if self._loop_action is not None and not self._is_sleepy_idle and not self._is_dragging:
                active_action = self._loop_action
                action_u = (t * 0.5) % 1.0
            elif (
                mood == "neutral"
                and self._forced_mood == "auto"
                and not self._is_dragging
                and not self._is_sleepy_idle
                and t >= self._next_idle_action_t
            ):
                pick = random.choice(["peek", "nod", "wave"])
                self.trigger_action(pick)
                active_action = self._action_name
                action_u = 0.0
        if active_action != self.state.active_action:
            self._transition_pose = self.state.pose
            self._transition_start = t - dt
        self.state.active_action = active_action

        # Base idle motion: subtle weight-shift sway & natural breathing arms
        idle_sway = 0.0 if mood == "sleepy" else math.sin(t * 0.9) * 0.35
        body_jump = 0.0
        body_squash_y = 1.0
        body_yaw_off = 0.0 if mood == "sleepy" else math.sin(t * 0.62) * 2.4
        extra_tilt = 0.0
        extra_head_tilt = 0.0
        extra_head_dy = 0.0

        if mood == "sleepy":
            arm_l = -7.0
            arm_l_fwd = -6.0
            arm_r = -7.0 + math.sin(t * 1.15) * 0.8
            arm_r_fwd = -6.0
        else:
            arm_l = -3.5 + math.sin(t * 1.65) * 1.4
            arm_l_fwd = -5.0 + math.sin(t * 1.05) * 1.8
            arm_r = -3.5 + math.sin(t * 1.65 + 0.8) * 1.4
            arm_r_fwd = -5.0 + math.sin(t * 1.15 + 0.4) * 2.0

        pt_dance_impulse = 0.0
        if mood == "sleepy":
            toast_target = 0.0
            toast_fwd_target = 0.0
        else:
            toast_target = -idle_sway * 3.8 + math.sin(t * 1.65 - 0.7) * 2.2 + math.sin(t * 0.9 - 0.4) * 2.4
            toast_fwd_target = math.sin(t * 1.65 - 0.2) * 1.8 - abs(idle_sway) * 1.5
        bag_target = -idle_sway * 1.6
        arm_l_elbow = 4.0
        arm_l_elbow_fwd = -6.0
        arm_r_elbow = 4.0
        arm_r_elbow_fwd = -6.0
        arm_r_wrist = 0.0

        if active_action == "wave":
            env = math.sin(action_u * math.pi) ** 0.55
            wave_osc = math.sin(action_u * math.pi * 6.0)
            arm_r = -3.5 + env * (114.0 + 10.0 * wave_osc)
            arm_r_fwd = env * -24.0 + (1.0 - env) * (-5.0)
            arm_r_elbow = env * (4.0 + 20.0 * wave_osc) + (1.0 - env) * 4.0
            arm_r_elbow_fwd = env * -18.0 + (1.0 - env) * -6.0
            arm_r_wrist = env * (18.0 * wave_osc)
            arm_l = -3.5 + 8.0 * env
            arm_l_fwd = -5.0
            arm_l_elbow = 6.0 + 8.0 * env
            arm_l_elbow_fwd = -8.0
            body_jump = 0.05 * (0.5 + 0.5 * wave_osc) * env
            extra_tilt = -2.0 * env
            extra_head_tilt = (8.5 + 2.0 * wave_osc) * env
            body_yaw_off += -6.5 * env
        elif active_action == "jump":
            if action_u < 0.14:
                p = action_u / 0.14
                body_squash_y = 1.0 - 0.075 * math.sin(p * math.pi)
            elif action_u < 0.84:
                air = (action_u - 0.14) / 0.70
                body_jump = math.sin(air * math.pi) ** 0.85
                body_squash_y = 1.0 + 0.045 * body_jump
                arm_l = 14.0 * body_jump
                arm_r = 14.0 * body_jump
                arm_l_fwd = -18.0 * body_jump
                arm_r_fwd = -18.0 * body_jump
                arm_l_elbow = 18.0 * body_jump
                arm_r_elbow = 18.0 * body_jump
                arm_l_elbow_fwd = -28.0 * body_jump
                arm_r_elbow_fwd = -28.0 * body_jump
            else:
                land = (action_u - 0.84) / 0.16
                body_squash_y = 1.0 - 0.07 * math.sin(land * math.pi)
        elif active_action == "twirl":
            ease = action_u * action_u * (3.0 - 2.0 * action_u)
            env = math.sin(action_u * math.pi)
            body_yaw_off += 360.0 * ease
            body_jump = 0.36 * env
            body_squash_y = 1.0 + 0.025 * env
            arm_l = 13.0 * env
            arm_r = 13.0 * env
            arm_l_fwd = -14.0 * env
            arm_r_fwd = -14.0 * env
            arm_l_elbow = 14.0 * env
            arm_r_elbow = 14.0 * env
            arm_l_elbow_fwd = -22.0 * env
            arm_r_elbow_fwd = -22.0 * env
            toast_target += 14.0 * env
            bag_target += -10.0 * env
        elif active_action == "dance":
            beat = t * 7.6
            env = 1.0 if self._loop_action == "dance" else math.sin(action_u * math.pi) ** 0.35
            hop = abs(math.sin(beat))
            sway = math.sin(beat * 0.5)
            body_jump = 0.28 * hop * env
            body_squash_y = 1.0 - 0.03 * (1.0 - hop) * env
            idle_sway += sway * 0.9 * env
            extra_tilt += sway * 4.2 * env
            body_yaw_off += sway * 13.0 * env
            arm_l = env * (4.0 + 10.0 * math.sin(beat))
            arm_l_fwd = env * (-16.0 - 14.0 * sway)
            arm_l_elbow = env * (12.0 + 10.0 * math.sin(beat))
            arm_l_elbow_fwd = env * (-28.0 - 16.0 * math.sin(beat))
            arm_r = env * (4.0 - 10.0 * math.sin(beat))
            arm_r_fwd = env * (-16.0 + 14.0 * sway)
            arm_r_elbow = env * (12.0 - 10.0 * math.sin(beat))
            arm_r_elbow_fwd = env * (-28.0 + 16.0 * math.sin(beat))
            extra_head_tilt = sway * 8.0 * env
            extra_head_dy = -hop * 2.4 * env
            pt_dance_impulse = sway * 3.5 * env
            toast_target += sway * 9.5 * env
            bag_target += -sway * 7.0 * env
            if t >= self._next_dance_note_t:
                self._next_dance_note_t = t + random.uniform(0.55, 0.95)
                self.spawn_burst(random.choice(("note", "sparkle")), 432.0 + sway * 90.0, 145.0, count=1)
        elif active_action == "nod":
            env = math.sin(action_u * math.pi) ** 0.45
            beat = t * 6.8
            extra_head_dy = math.sin(beat) * 3.2 * env
            extra_head_tilt = math.sin(beat * 0.5) * 4.5 * env
            arm_r = env * (2.0 + 4.5 * math.sin(beat))
            arm_r_fwd = env * -12.0
            arm_r_elbow = env * (10.0 + 6.0 * math.sin(beat))
            arm_r_elbow_fwd = env * -18.0
        elif active_action == "peek":
            env = math.sin(action_u * math.pi) ** 0.6
            extra_head_tilt = 12.5 * env
            body_yaw_off += 8.0 * env

        music_nod_deg = 0.0
        if active_action is None and self._music_mix > 0.01 and mood != "sleepy":
            m_mix = self._music_mix
            m_gain = m_mix * (0.35 + 0.65 * self._music_energy)
            groove_sway = self._music_beat_sign * (0.45 + 0.55 * self._music_mid) * m_gain
            music_nod_deg = (nod_val * 0.7 + self._music_beat_pulse * 4.5) * m_mix
            extra_head_dy += (nod_val * 0.65 + self._music_beat_pulse * 2.4) * m_mix
            extra_head_tilt += groove_sway * 5.2 + math.sin(t * 3.8) * 1.6 * m_gain
            body_jump += (
                max(0.0, bounce_val * 0.14 + self._music_beat_pulse * 0.11 * self._music_bass)
                * m_mix
                * (0.35 + 0.65 * self._music_dance_mix)
            )
            body_squash_y -= min(0.035, abs(bounce_val) * 0.015 + self._music_beat_pulse * 0.022 * self._music_bass) * m_mix
            idle_sway += groove_sway * (0.45 + 0.75 * self._music_dance_mix)
            extra_tilt += groove_sway * (1.8 + 2.8 * self._music_dance_mix)
            body_yaw_off += groove_sway * (4.5 + 8.5 * self._music_dance_mix)
            toast_target += -groove_sway * 6.5
            bag_target += groove_sway * 4.5
            d_mix = m_mix * self._music_dance_mix * m_gain
            if d_mix > 0.01:
                arm_l += d_mix * (3.0 + 7.0 * self._music_beat_pulse * self._music_beat_sign)
                arm_r += d_mix * (3.0 - 7.0 * self._music_beat_pulse * self._music_beat_sign)
                arm_l_fwd += d_mix * (-12.0 - 10.0 * groove_sway)
                arm_r_fwd += d_mix * (-12.0 + 10.0 * groove_sway)
                arm_l_elbow += d_mix * 10.0
                arm_r_elbow += d_mix * 10.0
                arm_l_elbow_fwd += d_mix * (-22.0 - 12.0 * self._music_beat_pulse)
                arm_r_elbow_fwd += d_mix * (-22.0 - 12.0 * self._music_beat_pulse)

        if self._is_dragging:
            arm_l += 10.0 + math.sin(t * 9.0) * 5.0
            arm_r += 10.0 - math.sin(t * 9.0) * 5.0

        # Head follows gaze softly + breathing counter-bob + action motion
        target_head_tilt = self.state.look_x * 2.4 + math.sin(t * 0.9) * 0.65 + extra_head_tilt
        if mood == "happy":
            target_head_tilt += math.sin(t * 6.5) * 1.4
        elif mood == "sleepy":
            target_head_tilt = 2.6 + math.sin(t * 0.8) * 1.1
        self.state.head_tilt_deg += (target_head_tilt - self.state.head_tilt_deg) * (1.0 - math.exp(-7.5 * dt))
        self.state.head_dx = self.state.look_x * 3.0
        self.state.head_dy = self.state.look_y * 1.8 - self.state.breath * 1.4 + extra_head_dy

        # Pigtail breeze + drag spring physics
        breeze_l = math.sin(t * 1.45) * 1.8 + math.sin(t * 2.9) * 0.5 - self.state.head_tilt_deg * 0.35 + pt_dance_impulse
        breeze_r = math.sin(t * 1.45 + 0.55) * 1.8 + math.sin(t * 2.9 + 0.4) * 0.5 - self.state.head_tilt_deg * 0.35 - pt_dance_impulse
        if self._is_dragging:
            breeze_l *= 0.4
            breeze_r *= 0.4
        self.state.pigtail_left_deg = max(-18.0, min(18.0, self.pigtail_l.step(dt, breeze_l)))
        self.state.pigtail_right_deg = max(-18.0, min(18.0, self.pigtail_r.step(dt, breeze_r)))
        self.state.body_tilt_deg = max(-12.0, min(12.0, self.body_spring.step(dt, extra_tilt)))
        self.state.body_sway_x = idle_sway
        self.state.body_jump = body_jump
        self.state.body_squash_y = body_squash_y
        self.state.body_yaw_offset_deg = body_yaw_off
        self.state.arm_left_deg = arm_l
        self.state.arm_left_fwd_deg = arm_l_fwd
        self.state.arm_left_elbow_deg = arm_l_elbow
        self.state.arm_left_elbow_fwd_deg = arm_l_elbow_fwd
        self.state.arm_right_deg = arm_r
        self.state.arm_right_fwd_deg = arm_r_fwd
        self.state.arm_right_elbow_deg = arm_r_elbow
        self.state.arm_right_elbow_fwd_deg = arm_r_elbow_fwd
        self.state.arm_right_wrist_deg = arm_r_wrist
        self.state.baguette_swing_deg = max(-18.0, min(18.0, self.baguette_spring.step(dt, bag_target)))

        # Build humanoid skeletal pose from declarative keyframe clips + procedural/spring layers
        use_music_vrma = (
            active_action is None
            and mood != "sleepy"
            and not self._is_dragging
            and bool(self._music_vrma_keys)
            and self._music_mix > 0.25
            and (self._music_style == "dance" or (self._music_style == "auto" and self._music_dance_mix > 0.35))
        )
        if use_music_vrma != self._was_music_vrma:
            self._transition_pose = self.state.pose
            self._transition_start = t - dt
            if use_music_vrma:
                self._music_vrma_t = 0.0
            self._was_music_vrma = use_music_vrma

        if active_action is not None and active_action in ANIMATION_CLIPS:
            clip = ANIMATION_CLIPS[active_action]
            clip_u = (t / max(0.05, clip.duration)) % 1.0 if clip.loop else action_u
            pose = clip.sample(clip_u)
        elif use_music_vrma:
            clip_key = self._music_vrma_keys[self._music_vrma_idx]
            clip = ANIMATION_CLIPS[clip_key]
            speed = 0.88 + 0.45 * self._music_energy + 0.25 * self._music_beat_pulse
            self._music_vrma_t += dt * speed
            if self._music_vrma_t >= clip.duration:
                self._music_vrma_t = 0.0
                self._music_vrma_idx = (self._music_vrma_idx + 1) % len(self._music_vrma_keys)
                self._transition_pose = self.state.pose
                self._transition_start = t - dt
                clip = ANIMATION_CLIPS[self._music_vrma_keys[self._music_vrma_idx]]
            clip_u = max(0.0, min(1.0, self._music_vrma_t / max(0.05, clip.duration)))
            pose = clip.sample(clip_u)
        else:
            pose = SkeletonPose()

        if active_action == "twirl":
            # Ease the whole turn once, without braking at each body keyframe.
            pose.set("root", rot=(0.0, body_yaw_off, 0.0))
        elif use_music_vrma:
            pose.add("root", rot=(0.0, math.sin(t * 0.62) * 2.0, 0.0))
        else:
            pose.add("root", rot=(0.0, body_yaw_off, 0.0))

        sy_b = 1.0 + self.state.breath * 0.011
        sxz_b = 1.0 - self.state.breath * 0.003
        pose.add("chest", rot=(-self.state.breath * 0.8, 0.0, 0.0), scale=(sxz_b, sy_b, sxz_b))

        if mood == "sleepy":
            pose.add("spine", rot=(4.5, 0.0, 0.0))
            pose.add("chest", rot=(5.5, 0.0, 0.0))
            pose.add("head", rot=(7.0, 0.0, 0.0))
            pose.add("rightUpperArm", rot=(-6.0, 0.0, 7.0))
            pose.add("rightLowerArm", rot=(-4.0, 0.0, -4.0))
            pose.add("leftUpperArm", rot=(-6.0, 0.0, -7.0))
            pose.add("leftLowerArm", rot=(-4.0, 0.0, 4.0))
        elif active_action is None and not use_music_vrma:
            pose.add("hips", rot=(0.0, 0.0, -idle_sway * 1.6), pos=(idle_sway * 0.06, 0.0, 0.0))
            pose.add("spine", rot=(0.0, 0.0, idle_sway * 1.4))
            pose.add("rightUpperArm", rot=(arm_l_fwd, 0.0, -arm_l))
            pose.add("rightLowerArm", rot=(arm_l_elbow_fwd, 0.0, -arm_l_elbow))
            pose.add("leftUpperArm", rot=(arm_r_fwd, 0.0, arm_r))
            pose.add("leftLowerArm", rot=(arm_r_elbow_fwd, 0.0, arm_r_elbow))
            pose.add("rightLowerLeg", rot=(max(0.0, idle_sway * 3.5), 0.0, 0.0))
            pose.add("leftLowerLeg", rot=(max(0.0, -idle_sway * 3.5), 0.0, 0.0))
            if music_nod_deg > 0.01:
                pose.add("chest", rot=(music_nod_deg * 0.25, 0.0, 0.0))
                pose.add("head", rot=(music_nod_deg * 0.75, 0.0, 0.0))

        if self._is_dragging:
            pose.add("rightUpperArm", rot=(0.0, 0.0, -(10.0 + math.sin(t * 9.0) * 5.0)))
            pose.add("rightLowerArm", rot=(-10.0, 0.0, -8.0 - math.sin(t * 9.0) * 6.0))
            pose.add("leftUpperArm", rot=(0.0, 0.0, 10.0 - math.sin(t * 9.0) * 5.0))
            pose.add("leftLowerArm", rot=(-10.0, 0.0, 8.0 - math.sin(t * 9.0) * 6.0))

        pose.add("neck", rot=(self.state.look_y * 2.8, self.state.look_x * 4.2, -self.state.head_tilt_deg * 0.25))
        pose.add(
            "head",
            rot=(self.state.look_y * 4.8, self.state.look_x * 7.5, -self.state.head_tilt_deg * 0.75),
            pos=(self.state.head_dx * 0.003, -self.state.head_dy * 0.003, 0.0),
        )

        pose.add("hips", rot=(0.0, 0.0, -self.state.body_tilt_deg * 0.55))
        pose.add("spine", rot=(0.0, 0.0, -self.state.body_tilt_deg * 0.45))

        # Auto-tilt/flare skirt when thighs lift forward so knees/thighs never clip through skirt pleats
        min_thigh_rx = min(
            pose.get("leftUpperLeg").rot[0],
            pose.get("rightUpperLeg").rot[0],
        )
        if min_thigh_rx < -3.0 and "skirt" not in pose.bones:
            flare = min(0.16, abs(min_thigh_rx) * 0.0022)
            pose.add(
                "skirt",
                rot=(min_thigh_rx * 0.70, 0.0, self.state.body_tilt_deg * 0.45),
                scale=(1.0 + flare, 1.0, 1.0 + flare),
            )
        else:
            pose.add("skirt", rot=(0.0, 0.0, self.state.body_tilt_deg * 0.45))
        pose.add("rightPigtail1", rot=(math.sin(t * 1.6) * 2.0, 0.0, -self.state.pigtail_left_deg * 0.65))
        pose.add("rightPigtail2", rot=(math.sin(t * 1.6 + 0.45) * 2.6, 0.0, -self.state.pigtail_left_deg * 0.55))
        pose.add("leftPigtail1", rot=(math.sin(t * 1.6 + 0.5) * 2.0, 0.0, -self.state.pigtail_right_deg * 0.65))
        pose.add("leftPigtail2", rot=(math.sin(t * 1.6 + 0.95) * 2.6, 0.0, -self.state.pigtail_right_deg * 0.55))

        tx_deg, ty_deg, tz_deg = self._compute_toast_dynamics(pose, dt, toast_target, toast_fwd_target)
        self.state.toast_swing_x_deg = tx_deg
        self.state.toast_twist_deg = ty_deg
        self.state.toast_swing_deg = tz_deg
        pose.add("toastBag", rot=(tx_deg, ty_deg, tz_deg))
        pose.add("baguette", rot=(0.0, 0.0, self.state.baguette_swing_deg))
        pose.add("halo", rot=(0.0, math.sin(t * 0.85) * 4.5, 0.0), pos=(0.0, -self.state.halo_bob * 0.004, 0.0))
        if self._transition_pose is not None:
            fade = (t - self._transition_start) / 0.22
            if fade < 1.0:
                pose = self._transition_pose.blend(pose, fade * fade * (3.0 - 2.0 * fade))
            else:
                self._transition_pose = None
        self.state.pose = pose

        # Blush smoothly fades in/out
        blush_goal = 1.0 if mood == "happy" else (0.55 if mood == "wink" else self._blush_target)
        if self._temp_mood is None:
            self._blush_target = 0.0
        self.state.blush_alpha += (blush_goal - self.state.blush_alpha) * (1.0 - math.exp(-6.0 * dt))

        # Speaking mouth lip-sync while speech bubble is active
        if t < self._speaking_until and mood not in ("surprised",):
            cycle = int((t * 8.5) % 4)
            if mood == "happy":
                self.state.mouth = ["happy", "sleepy", "happy", "neutral"][cycle]
            else:
                self.state.mouth = ["neutral", "sleepy", "happy", "sleepy"][cycle]
        else:
            self.state.mouth = {
                "neutral": "neutral",
                "happy": "happy",
                "wink": "cat",
                "sleepy": "sleepy",
                "surprised": "surprised",
            }.get(mood, "neutral")

        # Periodic sleepy "z" particles when dozing
        if mood == "sleepy" and t >= self._next_zzz_t:
            self._next_zzz_t = t + random.uniform(1.1, 1.8)
            self.state.particles.append(
                Particle(
                    kind="z",
                    x=475.0 + random.uniform(-10.0, 12.0),
                    y=128.0,
                    vx=12.0,
                    vy=-28.0,
                    lifetime=1.8,
                    size=16.0,
                    phase=random.uniform(0, math.tau),
                )
            )

        # Update active particles
        alive: list[Particle] = []
        for p in self.state.particles:
            p.age += dt
            if p.age < p.lifetime:
                p.x += p.vx * dt + math.sin(p.age * 4.5 + p.phase) * 9.0 * dt
                p.y += p.vy * dt
                p.vy *= 0.985
                alive.append(p)
        self.state.particles = alive

        return self.state
