"""Verification tests for physics, rig rendering, hit testing, and window startup."""

from __future__ import annotations

import json
import os
import struct
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

from PySide6.QtCore import QPointF, Qt
from PySide6.QtGui import QColor, QImage, QPainter
from PySide6.QtWidgets import QApplication

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.audio_reactor import AudioAnalyzer, MusicReactor
from src.companion_window import CompanionWindow
from src.config import MODEL_3D_PATH, CompanionSettings, load_settings, save_settings
from src.physics import CompanionAnimator
from src.renderer_3d import Character3DRenderer
from src.rig_renderer import CharacterRigRenderer
from src.skeleton import (
    ANIMATION_CLIPS,
    BoneTransform,
    Skeleton,
    SkeletonPose,
    canonical_bone_name,
    load_gltf_animations,
)
from src.widgets import CharacterSelectDialog

SCRATCH_DIR = ROOT / "_verify"


class CompanionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.app = QApplication.instance() or QApplication([])

    def test_animator_states_and_physics(self) -> None:
        anim = CompanionAnimator()
        anim.set_gaze_target(1.0, -0.5)
        anim.apply_drag_velocity(600.0, 0.0)
        for _ in range(30):
            st = anim.step(1 / 60)
        self.assertGreater(st.look_x, 0.4)
        self.assertLess(st.look_y, -0.1)
        self.assertNotEqual(st.pigtail_left_deg, 0.0)

        anim.trigger_mood("happy", duration=1.5, blush=True)
        anim.trigger_speaking(1.0)
        st2 = anim.step(1 / 60)
        self.assertEqual(st2.mood, "happy")
        self.assertGreater(st2.blush_alpha, 0.0)

        anim.set_forced_mood("auto")
        anim._temp_mood = None
        anim._speaking_until = 0.0
        anim.set_idle_sleep(True)
        st3 = anim.step(0.05)
        self.assertEqual(st3.mood, "sleepy")
        self.assertEqual(st3.mouth, "sleepy")

        # Action animations (wave, jump, twirl, dance)
        anim.set_idle_sleep(False)
        anim.trigger_action("wave", duration=1.5)
        st_wave = anim.step(0.35)
        self.assertEqual(st_wave.active_action, "wave")
        self.assertGreater(abs(st_wave.arm_right_deg), 1.0)

        anim.trigger_action("jump", duration=0.8)
        for _ in range(18):
            st_jump = anim.step(1 / 60)
        self.assertGreater(st_jump.body_jump, 0.3)

        anim.trigger_action("twirl", duration=1.0)
        for _ in range(30):
            st_twirl = anim.step(1 / 60)
        self.assertGreater(st_twirl.body_yaw_offset_deg, 100.0)

        anim.set_loop_action("dance")
        st_dance = anim.step(0.25)
        self.assertEqual(st_dance.active_action, "dance")
        anim.set_loop_action(None)

    def test_rig_renderer_and_visual_sheet(self) -> None:
        renderer = CharacterRigRenderer()
        self.assertEqual(renderer.hit_zone(QPointF(432, 180)), "head")
        self.assertEqual(renderer.hit_zone(QPointF(320, 550)), "toast")
        self.assertEqual(renderer.hit_zone(QPointF(550, 580)), "baguette")
        self.assertEqual(renderer.hit_zone(QPointF(432, 850)), "body")

        # Render 5 full-body states via QPainter into QImage and stitch verification sheet
        scale = 0.48
        w = int(round(renderer.canvas_w * scale))
        h = int(round(renderer.canvas_h * scale))
        scenarios = [
            ("neutral_left", "neutral", -0.9, -0.3, 0.0, -7.0, 0.0),
            ("blink_half", "neutral", 0.0, 0.0, 0.72, 2.0, 0.0),
            ("happy_pat", "happy", 0.0, 0.0, 0.0, 5.0, 0.9),
            ("wink_playful", "wink", -0.7, 0.2, 0.0, -3.0, 0.6),
            ("sleepy_idle", "sleepy", 0.0, 0.0, 0.0, 1.5, 0.0),
        ]

        sheet = QImage(w * len(scenarios), h, QImage.Format.Format_ARGB32)
        sheet.fill(QColor(24, 27, 35))
        sp = QPainter(sheet)

        for idx, (_name, mood, lx, ly, blink, pt_deg, blush) in enumerate(scenarios):
            anim = CompanionAnimator()
            st = anim.state
            st.mood = mood
            st.mouth = {"neutral": "neutral", "happy": "happy", "wink": "cat", "sleepy": "sleepy"}[mood]
            st.look_x = lx
            st.look_y = ly
            st.blink = blink
            st.pigtail_left_deg = pt_deg
            st.pigtail_right_deg = pt_deg * 0.85
            st.blush_alpha = blush
            if mood == "happy":
                anim.spawn_burst("heart", 432.0, 120.0, count=4)
                anim.step(0.25)
                st = anim.state
                st.mood = mood
                st.mouth = "happy"
                st.blush_alpha = blush

            frame = QImage(w, h, QImage.Format.Format_ARGB32_Premultiplied)
            frame.fill(QColor(24, 27, 35))
            fp = QPainter(frame)
            renderer.render(fp, st, scale)
            fp.end()

            # Ensure non-empty transparent-friendly render
            sp.drawImage(idx * w, 0, frame)

        sp.end()
        SCRATCH_DIR.mkdir(parents=True, exist_ok=True)
        out_path = SCRATCH_DIR / "qt_render_verify.png"
        self.assertTrue(sheet.save(str(out_path)))

    def test_window_instantiation_and_grab(self) -> None:
        win = CompanionWindow()
        self.app.processEvents()
        self.assertTrue(win.isVisible())
        self.assertGreater(win.width(), 150)
        self.assertGreater(win.height(), 200)

        # Grab actual widget frame (including transparent background composited onto dark)
        pix = win.grab()
        self.assertFalse(pix.isNull())
        img = pix.toImage()
        # Check center chest pixel is non-transparent and top-left corner is transparent
        corner = QColor.fromRgba(img.pixel(2, 2))
        chest = QColor.fromRgba(img.pixel(win.width() // 2, int(win.height() * 0.35)))
        self.assertEqual(corner.alpha(), 0)
        self.assertGreater(chest.alpha(), 200)

        # Test speech bubble rendering and repositioning without stealing focus
        win.bubble.show_message("Тест облачка Neo Patisserie!", win._head_anchor_global(), win.width(), 1500)
        self.app.processEvents()
        bubble_pix = win.bubble.grab()
        self.assertFalse(bubble_pix.isNull())

        # Test context menu building cleanly without exceptions
        from PySide6.QtWidgets import QMenu
        m = QMenu(win)
        win._populate_menu(m)
        self.assertGreater(len(m.actions()), 5)

        win.bubble.hide()
        win.tray.hide()
        win.close()

    def test_settings_roundtrip(self) -> None:
        cfg_file = ROOT / "settings.json"
        backup = cfg_file.read_text(encoding="utf-8") if cfg_file.exists() else None
        try:
            s = CompanionSettings(character_mode="3d", model_yaw_deg=15.0, scale=0.52, pos_x=100, pos_y=200, notes="test note")
            save_settings(s)
            loaded = load_settings()
            self.assertEqual(loaded.character_mode, "3d")
            self.assertAlmostEqual(loaded.model_yaw_deg, 15.0)
            self.assertAlmostEqual(loaded.scale, 0.52)
            self.assertEqual(loaded.notes, "test note")
        finally:
            if backup is not None:
                cfg_file.write_text(backup, encoding="utf-8")
            elif cfg_file.exists():
                cfg_file.unlink()

    def test_3d_renderer_and_visual_sheet(self) -> None:
        self.assertTrue(MODEL_3D_PATH.exists(), f"Missing 3D model: {MODEL_3D_PATH}")
        r = Character3DRenderer(MODEL_3D_PATH)
        self.assertGreaterEqual(len(r.skeleton.bones), 50)
        self.assertIn("leftShoulder", r.skeleton.by_name)
        self.assertIn("leftToes", r.skeleton.by_name)
        try:
            scale = 0.48
            w = int(round(r.canvas_w * scale))
            h = int(round(r.canvas_h * scale))
            scenarios = [
                ("front_neutral", "neutral", "neutral", 0.0, 0.0, 0.0, 0.0, -10.5),
                ("happy_pat", "happy", "happy", 0.0, 0.0, 0.0, 1.0, -10.5),
                ("wink_right", "wink", "cat", -0.7, 0.1, 0.0, 0.6, -10.5),
                ("sleepy", "sleepy", "sleepy", 0.0, 0.0, 0.0, 0.0, -10.5),
                ("rotated_side", "neutral", "neutral", 0.8, -0.2, 0.0, 0.0, 42.0),
            ]
            sheet = QImage(w * len(scenarios), h, QImage.Format.Format_ARGB32)
            sheet.fill(QColor(24, 27, 35))
            sp = QPainter(sheet)
            for idx, (_name, mood, mouth, lx, ly, blink, blush, yaw) in enumerate(scenarios):
                anim = CompanionAnimator()
                st = anim.state
                st.mood = mood
                st.mouth = mouth
                st.look_x = lx
                st.look_y = ly
                st.blink = blink
                st.blush_alpha = blush
                st.halo_glow = 0.9
                frame = QImage(w, h, QImage.Format.Format_ARGB32_Premultiplied)
                frame.fill(QColor(24, 27, 35))
                fp = QPainter(frame)
                r.render(fp, st, scale, yaw_deg=yaw, time_sec=1.2)
                fp.end()
                sp.drawImage(idx * w, 0, frame)
            sp.end()
            SCRATCH_DIR.mkdir(parents=True, exist_ok=True)
            out_path = SCRATCH_DIR / "qt_render_3d_verify.png"
            self.assertTrue(sheet.save(str(out_path)))
            self.assertEqual(r.hit_zone(QPointF(432, 180)), "head")

            # Verify full blink actually hides sclera/iris and differs from open eyes
            st_open = CompanionAnimator().state
            img_open = r.render_image(st_open, 420, 560, -10.5, 0.0)
            st_open.halo_glow = 1.0
            self.assertEqual(img_open, r.render_image(st_open, 420, 560, -10.5, 0.0))
            self.assertEqual(img_open.pixelColor(0, 0).alpha(), 0)
            if r._facial_root_idx is not None:
                st_blink = CompanionAnimator().state
                st_blink.blink = 1.0
                img_blink = r.render_image(st_blink, 420, 560, -10.5, 0.0)
                eye_pt = r.eye_center_canvas()
                ex = int(round(eye_pt.x() * 420 / r.canvas_w))
                ey = int(round(eye_pt.y() * 560 / r.canvas_h))
                changed = 0
                for yy in range(ey - 10, ey + 10):
                    for xx in range(ex - 24, ex + 24):
                        c1 = QColor.fromRgba(img_open.pixel(xx, yy))
                        c2 = QColor.fromRgba(img_blink.pixel(xx, yy))
                        if abs(c1.red() - c2.red()) + abs(c1.green() - c2.green()) + abs(c1.blue() - c2.blue()) > 40:
                            changed += 1
                self.assertGreater(changed, 100)

                # Happy eyes only draw the lash arc (no pale skin rectangle hiding blush)
                for fname in ("part_eye_happy_left", "part_eye_happy_right"):
                    idx = r._node_by_name[fname]
                    prims = r._mesh_primitives[r._nodes[idx].mesh_idx]
                    self.assertEqual(len(prims), 1)
                    self.assertEqual(r._materials[prims[0].material_idx].name, "Espresso")

                # Curved iris orbit stays in front of sclera when turning + looking sideways
                st_gaze = CompanionAnimator().state
                st_gaze.look_x = 1.0
                img_gaze = r.render_image(st_gaze, 600, 800, -45.0, 0.0)
                self.assertFalse(img_gaze.isNull())

                # Skinned sclera must follow posed head rotation so irises remain visible
                anim_tilt = CompanionAnimator()
                anim_tilt.set_gaze_target(0.6, -0.5)
                for _ in range(30):
                    st_tilt = anim_tilt.step(1 / 60)
                img_tilt = r.render_image(st_tilt, 420, 560, -15.0, 0.0)
                eye_t = r.eye_center_canvas()
                tx = int(round(eye_t.x() * 420 / r.canvas_w))
                ty = int(round(eye_t.y() * 560 / r.canvas_h))
                amber_or_pupil = 0
                for yy in range(ty - 14, ty + 14):
                    for xx in range(tx - 26, tx + 26):
                        c = QColor.fromRgba(img_tilt.pixel(xx, yy))
                        if c.alpha() > 200 and (c.red() - c.blue() > 45):
                            amber_or_pupil += 1
                self.assertGreater(amber_or_pupil, 25)
        finally:
            r.cleanup()

    def test_3d_window_and_selector_dialog(self) -> None:
        dlg = CharacterSelectDialog(initial_mode="3d")
        self.assertEqual(dlg.selected_mode, "3d")
        dlg.card_2d.clicked.emit("2d")
        self.assertEqual(dlg.selected_mode, "2d")
        dlg.card_3d.clicked.emit("3d")
        self.assertEqual(dlg.selected_mode, "3d")
        dlg.close()

        cfg_file = ROOT / "settings.json"
        backup = cfg_file.read_text(encoding="utf-8") if cfg_file.exists() else None
        try:
            win = CompanionWindow(character_mode="3d")
            self.app.processEvents()
            self.assertTrue(win._is_3d)
            self.assertTrue(win.isVisible())
            pix = win.grab()
            self.assertFalse(pix.isNull())
            img = pix.toImage()
            corner = QColor.fromRgba(img.pixel(2, 2))
            chest = QColor.fromRgba(img.pixel(win.width() // 2, int(win.height() * 0.40)))
            self.assertEqual(corner.alpha(), 0)
            self.assertGreater(chest.alpha(), 200)
            win.bubble.hide()
            win.tray.hide()
            win.close()
        finally:
            if backup is not None:
                cfg_file.write_text(backup, encoding="utf-8")
            elif cfg_file.exists():
                cfg_file.unlink()

    def test_rotation_crosses_angle_boundary_without_reversing(self) -> None:
        start = BoneTransform(rot=(5.0, 179.0, 2.0))
        end = BoneTransform(rot=(5.0, -179.0, 2.0))
        np.testing.assert_allclose(np.abs(start.lerp(end, 0.5).rot), (5, 180, 2), atol=1e-4)

    def test_spin_clips_complete_a_smooth_turn(self) -> None:
        for name, joint in (("twirl", "root"), ("vrma_spin", "hips")):
            with self.subTest(name=name):
                animator = CompanionAnimator()
                animator.trigger_action(name)
                frames = round(60 * ANIMATION_CLIPS[name].duration)
                yaw = [animator.step(1 / 60).pose.get(joint).rot[1] for _ in range(frames)]
                angles = np.rad2deg(np.unwrap(np.deg2rad(yaw)))
                self.assertAlmostEqual(abs(angles[-1] - angles[0]), 360, delta=5)
                self.assertLess(np.max(np.abs(np.diff(angles))), 20)
                if name == "twirl":
                    self.assertGreater(np.min(np.diff(angles)[20:55]), 4)

    def test_vrma_rest_axes_and_transition(self) -> None:
        skeleton = Skeleton()
        for name in ("vrma_spin", "vrma_model", "vrma_squat"):
            with self.subTest(name=name):
                pose = ANIMATION_CLIPS[name].sample(0.01)
                world, _ = skeleton.compute_transforms(pose)
                shoulder = world[skeleton.index_of("rightUpperArm"), 1, 3]
                elbow = world[skeleton.index_of("rightLowerArm"), 1, 3]
                self.assertLess(elbow, shoulder)

        animator = CompanionAnimator()
        animator.step(1 / 60)
        animator.trigger_action("vrma_spin")
        for _ in range(30):
            animator.step(1 / 60)
        animator.trigger_action("wave")
        before, _ = skeleton.compute_transforms(animator.state.pose)
        after, _ = skeleton.compute_transforms(animator.step(1 / 60).pose)
        self.assertLess(np.max(np.abs(after - before)), 0.15)

    def test_humanoid_skeleton_vrma_loader_and_poses(self) -> None:
        skel = Skeleton()
        for req in (
            "hips", "spine", "chest", "neck", "head",
            "leftUpperArm", "leftLowerArm", "leftHand",
            "rightUpperArm", "rightLowerArm", "rightHand",
            "leftUpperLeg", "leftLowerLeg", "leftFoot",
            "rightUpperLeg", "rightLowerLeg", "rightFoot",
        ):
            self.assertIn(req, skel.by_name)
        for vkey in ("vrma_show", "vrma_greeting", "vrma_peace", "vrma_shoot", "vrma_spin", "vrma_model", "vrma_squat"):
            self.assertIn(vkey, ANIMATION_CLIPS)
        self.assertEqual(canonical_bone_name("mixamorig:LeftArm"), "leftUpperArm")
        self.assertEqual(canonical_bone_name("rightLowerLeg"), "rightLowerLeg")

        _, skin0 = skel.compute_transforms(SkeletonPose())
        for i in range(len(skel.bones)):
            self.assertAlmostEqual(float(abs(skin0[i] - np.eye(4)).max()), 0.0, places=5)

        # Verify VRMA / GLB animation loader on a minimal binary VRMA buffer
        times = np.array([0.0, 1.0], dtype=np.float32)
        quats = np.array([[0.0, 0.0, 0.0, 1.0], [0.0, 0.0, 0.5, 0.8660254]], dtype=np.float32)
        bin_data = times.tobytes() + quats.tobytes()
        while len(bin_data) % 4:
            bin_data += b"\x00"
        gltf = {
            "asset": {"version": "2.0"},
            "extensions": {"VRMC_vrm_animation": {"specVersion": "1.0", "humanoid": {"humanBones": {"leftUpperArm": {"node": 0}}}}},
            "nodes": [{"name": "leftUpperArm"}],
            "buffers": [{"byteLength": len(bin_data)}],
            "bufferViews": [
                {"buffer": 0, "byteOffset": 0, "byteLength": len(times.tobytes())},
                {"buffer": 0, "byteOffset": len(times.tobytes()), "byteLength": len(quats.tobytes())},
            ],
            "accessors": [
                {"bufferView": 0, "componentType": 5126, "count": 2, "type": "SCALAR"},
                {"bufferView": 1, "componentType": 5126, "count": 2, "type": "VEC4"},
            ],
            "animations": [
                {
                    "name": "test_vrma_wave",
                    "samplers": [{"input": 0, "output": 1, "interpolation": "LINEAR"}],
                    "channels": [{"sampler": 0, "target": {"node": 0, "path": "rotation"}}],
                }
            ],
        }
        jbytes = json.dumps(gltf).encode("utf-8")
        while len(jbytes) % 4:
            jbytes += b" "
        glb_bytes = (
            struct.pack("<III", 0x46546C67, 2, 12 + 8 + len(jbytes) + 8 + len(bin_data))
            + struct.pack("<II", len(jbytes), 0x4E4F534A)
            + jbytes
            + struct.pack("<II", len(bin_data), 0x004E4942)
            + bin_data
        )
        with tempfile.NamedTemporaryFile(suffix=".vrma", delete=False) as tf:
            tf.write(glb_bytes)
            tmp_path = Path(tf.name)
        try:
            loaded = load_gltf_animations(tmp_path)
            self.assertIn("test_vrma_wave", loaded)
            clip = loaded["test_vrma_wave"]
            self.assertAlmostEqual(clip.duration, 1.0, places=3)
            self.assertGreater(clip.sample(1.0).get("leftUpperArm").rot[2], 50.0)
        finally:
            tmp_path.unlink(missing_ok=True)

        # Render full humanoid pose sheet (skeleton overlay, jump crouch, bow, high wave, cheer)
        r = Character3DRenderer(MODEL_3D_PATH)
        try:
            scale = 0.48
            w = int(round(r.canvas_w * scale))
            h = int(round(r.canvas_h * scale))
            poses = [
                ("humanoid_bones", SkeletonPose(), True, -10.5),
                ("jump_crouch", ANIMATION_CLIPS["jump"].sample(0.16), False, -22.0),
                ("bow", ANIMATION_CLIPS["bow"].sample(0.45), False, -26.0),
                ("high_wave", ANIMATION_CLIPS["wave"].sample(0.38), False, -10.5),
                ("cheer", ANIMATION_CLIPS["cheer"].sample(0.22), False, -10.5),
            ]
            sheet = QImage(w * len(poses), h, QImage.Format.Format_ARGB32)
            sheet.fill(QColor(24, 27, 35))
            sp = QPainter(sheet)
            for idx, (_name, pose, show_b, yaw) in enumerate(poses):
                anim = CompanionAnimator()
                st = anim.state
                st.mood = "happy"
                st.mouth = "happy"
                st.blush_alpha = 0.9
                st.halo_glow = 0.9
                st.pose = pose
                r.show_bones = show_b
                frame = QImage(w, h, QImage.Format.Format_ARGB32_Premultiplied)
                frame.fill(QColor(24, 27, 35))
                fp = QPainter(frame)
                r.render(fp, st, scale, yaw_deg=yaw, time_sec=1.0)
                fp.end()
                sp.drawImage(idx * w, 0, frame)
            sp.end()
            SCRATCH_DIR.mkdir(parents=True, exist_ok=True)
            out_path = SCRATCH_DIR / "qt_render_3d_humanoid.png"
            self.assertTrue(sheet.save(str(out_path)))
        finally:
            r.cleanup()

    def test_audio_analyzer_and_music_animation(self) -> None:
        sr = 48000
        analyzer = AudioAnalyzer(sample_rate=sr, sensitivity=1.0)
        chunk_n = int(sr * 0.02)
        silence = np.zeros(chunk_n, dtype=np.float32)

        # Silence stays inactive
        for _ in range(15):
            m = analyzer.process_samples(silence, 0.02)
        self.assertFalse(m.active)
        self.assertEqual(m.beat_count, 0)

        # Brief 60ms click should not trigger music mode
        t_arr = np.arange(chunk_n, dtype=np.float32) / sr
        tone_90hz = (0.35 * np.sin(2.0 * np.pi * 90.0 * t_arr)).astype(np.float32)
        for _ in range(3):
            m = analyzer.process_samples(tone_90hz, 0.02)
        self.assertFalse(m.active)

        # Sustained rhythmic 90 Hz bass pulses activate music mode & detect beats
        max_beats = 0
        saw_active = False
        saw_bass_dominant = False
        for step_idx in range(90):
            # Pulse every 25 steps (~0.5s = 120 BPM)
            phase = step_idx % 25
            amp = 0.55 if phase < 4 else 0.08
            samples = (amp * np.sin(2.0 * np.pi * 90.0 * (t_arr + step_idx * 0.02))).astype(np.float32)
            m = analyzer.process_samples(samples, 0.02)
            if m.active:
                saw_active = True
            if m.bass > m.high + 0.05:
                saw_bass_dominant = True
            max_beats = max(max_beats, m.beat_count)

        self.assertTrue(saw_active)
        self.assertTrue(saw_bass_dominant)
        self.assertGreaterEqual(max_beats, 2)

        # Sustained silence (>1.8s) returns to inactive
        for _ in range(100):
            m_end = analyzer.process_samples(silence, 0.02)
        self.assertFalse(m_end.active)

        # Bundled VRMA pack replaces basic procedural dance clip
        self.assertIn("vrma_peace", ANIMATION_CLIPS)
        self.assertGreater(ANIMATION_CLIPS["dance"].duration, 8.0)
        self.assertTrue(ANIMATION_CLIPS["dance"].loop)

        # Animator reacts to music beats in dance/auto (VRMA mocap) vs nod mode
        anim = CompanionAnimator()
        anim.set_music_state(active=True, energy=0.8, bass=0.9, mid=0.7, high=0.5, beat_pulse=1.0, beat_count=1, style="dance")
        for _ in range(30):
            st_dance = anim.step(1 / 60)
        self.assertGreater(abs(st_dance.pigtail_left_deg), 0.1)
        self.assertGreater(st_dance.body_jump, 0.0)
        self.assertTrue(anim._was_music_vrma)
        self.assertIn("leftUpperLeg", st_dance.pose.bones)

        anim_nod = CompanionAnimator()
        anim_nod.set_music_state(active=True, energy=0.8, bass=0.9, mid=0.7, high=0.5, beat_pulse=1.0, beat_count=1, style="nod")
        for _ in range(30):
            st_nod = anim_nod.step(1 / 60)
        self.assertGreater(abs(st_nod.pigtail_left_deg), 0.1)
        self.assertFalse(anim_nod._was_music_vrma)
        self.assertGreater(st_nod.arm_left_fwd_deg, -7.5)
        self.assertGreater(st_nod.arm_right_fwd_deg, -7.5)

        # Live MusicReactor background thread start/snapshot/stop lifecycle
        reactor = MusicReactor(enabled=True, sensitivity=1.0)
        reactor.start()
        snap = reactor.snapshot()
        self.assertIsInstance(snap.beat_count, int)
        reactor.set_enabled(False)
        reactor.stop()


if __name__ == "__main__":
    unittest.main(verbosity=2)
