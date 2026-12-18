"""Verification tests for physics, rig rendering, hit testing, and window startup."""

from __future__ import annotations

import os
import sys
import unittest
from pathlib import Path

from PySide6.QtCore import QPointF, Qt
from PySide6.QtGui import QColor, QImage, QPainter
from PySide6.QtWidgets import QApplication

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.companion_window import CompanionWindow
from src.config import CompanionSettings, load_settings, save_settings
from src.physics import CompanionAnimator
from src.rig_renderer import CharacterRigRenderer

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
        s = CompanionSettings(scale=0.52, pos_x=100, pos_y=200, notes="test note")
        save_settings(s)
        loaded = load_settings()
        self.assertAlmostEqual(loaded.scale, 0.52)
        self.assertEqual(loaded.notes, "test note")
        # Clean up test settings file so first-run defaults stay fresh
        cfg_file = ROOT / "settings.json"
        if cfg_file.exists():
            cfg_file.unlink()


if __name__ == "__main__":
    unittest.main(verbosity=2)
