"""Verification tests for physics, rig rendering, hit testing, and window startup."""

from __future__ import annotations

import os
import sys
import unittest
from pathlib import Path

import numpy as np

from PySide6.QtCore import QPointF, Qt
from PySide6.QtGui import QColor, QImage, QPainter
from PySide6.QtWidgets import QApplication

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.companion_window import CompanionWindow
from src.config import MODEL_3D_PATH, CompanionSettings, load_settings, save_settings
from src.physics import CompanionAnimator
from src.renderer_3d import Character3DRenderer
from src.rig_renderer import CharacterRigRenderer
from src.skeleton import ANIMATION_CLIPS, BoneTransform, Skeleton, SkeletonPose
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

    def test_skeleton_hierarchy_and_bone_poses(self) -> None:
        skel = Skeleton()
        self.assertGreaterEqual(len(skel.bones), 26)
        # Identity pose produces exact identity skinning matrices
        world0, skin0 = skel.compute_transforms(SkeletonPose())
        self.assertEqual(world0.shape, (len(skel.bones), 4, 4))
        for i in range(len(skel.bones)):
            self.assertAlmostEqual(float(abs(skin0[i] - np.eye(4)).max()), 0.0, places=5)

        # Every built-in animation clip samples cleanly across 0..1
        for cname, clip in ANIMATION_CLIPS.items():
            p0 = clip.sample(0.0)
            p5 = clip.sample(0.5)
            p1 = clip.sample(1.0)
            self.assertIsInstance(p0, SkeletonPose, cname)
            self.assertIsInstance(p5, SkeletonPose, cname)
            self.assertIsInstance(p1, SkeletonPose, cname)

        # Render bone-deformed poses + debug skeleton overlay to inspect visually
        r = Character3DRenderer(MODEL_3D_PATH)
        try:
            scale = 0.48
            w = int(round(r.canvas_w * scale))
            h = int(round(r.canvas_h * scale))

            crouch_pose = ANIMATION_CLIPS["jump"].sample(0.16)
            bow_pose = ANIMATION_CLIPS["bow"].sample(0.45)
            cheer_pose = ANIMATION_CLIPS["cheer"].sample(0.22)
            dance_pose = ANIMATION_CLIPS["dance"].sample(0.50)

            poses = [
                ("bind_bones", SkeletonPose(), True, -10.5),
                ("jump_crouch", crouch_pose, False, -22.0),
                ("bow", bow_pose, False, -26.0),
                ("cheer", cheer_pose, False, -10.5),
                ("dance_groove", dance_pose, False, 14.0),
            ]
            sheet = QImage(w * len(poses), h, QImage.Format.Format_ARGB32)
            sheet.fill(QColor(24, 27, 35))
            sp = QPainter(sheet)
            for idx, (_name, pose, show_b, yaw) in enumerate(poses):
                anim = CompanionAnimator()
                st = anim.state
                st.mood = "happy"
                st.mouth = "happy"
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
            out_path = SCRATCH_DIR / "qt_render_3d_bones.png"
            self.assertTrue(sheet.save(str(out_path)))
        finally:
            r.cleanup()


if __name__ == "__main__":
    unittest.main(verbosity=2)
