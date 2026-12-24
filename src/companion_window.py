"""Main transparent always-on-top Windows desktop companion window and tray controller."""

from __future__ import annotations

import math
import random
import time
from pathlib import Path

from PySide6.QtCore import QPoint, QPointF, Qt, QTimer
from PySide6.QtGui import QAction, QActionGroup, QCursor, QGuiApplication, QIcon, QPainter
from PySide6.QtWidgets import QApplication, QMenu, QSystemTrayIcon, QWidget

from .audio_reactor import AudioMetrics, MusicReactor
from .config import ASSETS_DIR, MODEL_3D_PATH, CompanionSettings, load_settings, save_settings
from .personality import (
    DRAG_LAND_LINES,
    DRAG_START_LINES,
    MUSIC_START_LINES,
    SLEEPY_LINES,
    WAKE_LINES,
    pick_greeting,
    pick_zone_line,
)
from .physics import CompanionAnimator
from .renderer_3d import Character3DRenderer
from .rig_renderer import CharacterRigRenderer
from .widgets import CustomTimerDialog, QuickNotesDialog, SpeechBubble


MENU_QSS = """
QMenu {
    background-color: #1D1916;
    color: #F8EFE2;
    border: 1px solid #E89A25;
    border-radius: 8px;
    padding: 5px;
    font-family: "Segoe UI";
    font-size: 13px;
}
QMenu::item {
    padding: 6px 24px 6px 14px;
    border-radius: 5px;
}
QMenu::item:selected {
    background-color: #3A2E20;
    color: #FFD17A;
}
QMenu::separator {
    height: 1px;
    background: #4A3924;
    margin: 4px 8px;
}
"""


class CompanionWindow(QWidget):
    """Frameless transparent desktop assistant powered by 2D rig or 3D OpenGL model."""

    def __init__(self, character_mode: str | None = None) -> None:
        super().__init__(None)
        self.settings: CompanionSettings = load_settings()
        if character_mode in ("2d", "3d"):
            self.settings.character_mode = character_mode
            save_settings(self.settings)

        self.renderer, self._is_3d = self._create_renderer(self.settings.character_mode)
        self.animator = CompanionAnimator()
        self.animator.set_forced_mood(self.settings.forced_mood)

        self.bubble = SpeechBubble()

        # Auto-pick comfortable scale on first run (~47% of screen height)
        screen = QGuiApplication.primaryScreen()
        avail = screen.availableGeometry()
        if self.settings.scale <= 0.0:
            self.settings.scale = round(
                max(0.32, min(0.75, (avail.height() * 0.46) / self.renderer.canvas_h)),
                3,
            )

        self._apply_window_flags(initial=True)
        self._sync_window_size()
        if self.settings.pos_x is None or self.settings.pos_y is None:
            self.reset_position(save=False)
        else:
            self.move(self.settings.pos_x, self.settings.pos_y)
            self._clamp_to_screens()

        # Interaction tracking state
        self._dragging = False
        self._drag_started_moved = False
        self._drag_offset = QPoint()
        self._press_global = QPoint()
        self._last_drag_global = QPoint()
        self._last_drag_time = time.monotonic()

        # 3D orbit-drag state
        self._orbiting = False
        self._orbit_started_moved = False
        self._orbit_press_global = QPoint()
        self._orbit_last_x = 0
        self._auto_spin_3d = False

        # Headpat hover tracking
        self._head_hover_travel = 0.0
        self._last_head_hover_x: float | None = None
        self._last_headpat_time = 0.0

        # Idle detection
        self._last_cursor_pos = QCursor.pos()
        self._last_activity_time = time.monotonic()
        self._was_auto_sleeping = False

        # Active reminder timer
        self._reminder_timer = QTimer(self)
        self._reminder_timer.setSingleShot(True)
        self._reminder_timer.timeout.connect(self._on_reminder_fired)
        self._reminder_label: str = ""

        # Live Windows audio / music reactivity
        self.music_reactor = MusicReactor(
            enabled=self.settings.enable_music_reaction,
            sensitivity=self.settings.music_sensitivity,
        )
        self._music_was_active = False
        self._music_silence_since = time.monotonic()
        self._last_music_announce_t = -300.0
        self.music_reactor.start()

        # System Tray
        self._setup_tray()

        # 60 FPS animation loop
        self._last_frame_time = time.monotonic()
        self._frame_timer = QTimer(self)
        self._frame_timer.timeout.connect(self._on_tick)
        self._frame_timer.start(16)

        self.show()
        if self.settings.enable_bubbles:
            QTimer.singleShot(650, self._greet_with_wave)

    def _greet_with_wave(self) -> None:
        self.animator.trigger_action("wave", duration=2.3)
        self._say(pick_greeting(), mood="happy", duration=4.5)

    def _play_action(self, action: str) -> None:
        self.animator.set_loop_action(None)
        self.animator.trigger_action(action)
        if action in ("wave", "jump", "twirl", "dance", "cheer", "vrma_greeting", "vrma_peace", "vrma_show"):
            hpt = self._head_anchor_canvas()
            self.animator.spawn_burst("sparkle", hpt.x(), hpt.y() + 65.0, count=6)
            self.animator.trigger_mood("happy", duration=2.6, blush=True)
        elif action in ("nod", "bow", "vrma_model", "vrma_spin", "vrma_shoot", "vrma_squat"):
            hpt = self._head_anchor_canvas()
            self.animator.spawn_burst("note", hpt.x(), hpt.y() + 60.0, count=4)

    def _toggle_dance_loop(self, checked: bool) -> None:
        self.animator.set_loop_action("dance" if checked else None)
        if checked:
            self._say("Включаем танцевальный режим Neo Patisserie!", mood="happy", duration=3.2, blush=True)
        else:
            self._say("Переходим в спокойный режим~", duration=2.4)

    def _create_renderer(self, mode: str) -> tuple[CharacterRigRenderer | Character3DRenderer, bool]:
        if mode == "3d" and MODEL_3D_PATH.exists():
            return Character3DRenderer(MODEL_3D_PATH), True
        return CharacterRigRenderer(), False

    def _switch_character_mode(self, mode: str) -> None:
        target_3d = mode == "3d" and MODEL_3D_PATH.exists()
        if target_3d == self._is_3d:
            return
        old_renderer = self.renderer
        self.renderer, self._is_3d = self._create_renderer("3d" if target_3d else "2d")
        if hasattr(old_renderer, "cleanup"):
            old_renderer.cleanup()
        self.settings.character_mode = "3d" if self._is_3d else "2d"
        save_settings(self.settings)
        if hasattr(self, "tray"):
            self.tray.setToolTip(
                "Neo Patisserie — живой 3D-помощник" if self._is_3d else "Neo Patisserie — живой 2D-помощник"
            )
        self._sync_window_size()
        self._clamp_to_screens()
        self._update_bubble_position()
        msg = "Переключилась на 3D-модель!" if self._is_3d else "Переключилась на 2D-персонажа!"
        self._say(msg, mood="happy", duration=3.0, blush=True)

    def _reset_3d_yaw(self) -> None:
        self._auto_spin_3d = False
        self.settings.model_yaw_deg = -10.5
        save_settings(self.settings)
        self._say("Возвращаюсь в обычный ракурс!", mood="wink", duration=2.4)

    def _apply_window_flags(self, initial: bool = False) -> None:
        flags = Qt.WindowType.FramelessWindowHint | Qt.WindowType.Tool
        if self.settings.always_on_top:
            flags |= Qt.WindowType.WindowStaysOnTopHint
        if self.settings.click_through:
            flags |= Qt.WindowType.WindowTransparentForInput
        self.setWindowFlags(flags)
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)
        self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, self.settings.click_through)
        self.setMouseTracking(True)
        self.bubble.set_always_on_top(self.settings.always_on_top)
        if not initial:
            self.show()

    def _sync_window_size(self) -> None:
        w = max(160, int(round(self.renderer.canvas_w * self.settings.scale)))
        h = max(210, int(round(self.renderer.canvas_h * self.settings.scale)))
        self.setFixedSize(w, h)

    def _clamp_to_screens(self) -> None:
        center = self.frameGeometry().center()
        screen = QGuiApplication.screenAt(center) or QGuiApplication.primaryScreen()
        avail = screen.availableGeometry()
        # Allow padding around character so sneakers can sit right on top of taskbar
        feet_y_local = int(round(self.renderer.feet_anchor.y() * self.settings.scale))
        max_x = avail.right() - int(self.width() * 0.72)
        min_x = avail.left() - int(self.width() * 0.28)
        max_y = avail.bottom() - feet_y_local + 2
        min_y = avail.top() - int(42 * self.settings.scale)
        nx = max(min_x, min(max_x, self.x()))
        ny = max(min_y, min(max_y, self.y()))
        self.move(nx, ny)

    def reset_position(self, save: bool = True) -> None:
        screen = QGuiApplication.primaryScreen()
        avail = screen.availableGeometry()
        feet_y_local = int(round(self.renderer.feet_anchor.y() * self.settings.scale))
        x = avail.right() - int(self.width() * 0.85) - 24
        y = avail.bottom() - feet_y_local + 1
        self.move(x, y)
        self.settings.pos_x = self.x()
        self.settings.pos_y = self.y()
        if save:
            save_settings(self.settings)
        self._update_bubble_position()

    def _head_anchor_canvas(self) -> QPointF:
        if self._is_3d:
            return self.renderer.head_anchor_canvas()
        return QPointF(432.0, 55.0)

    def _eye_center_canvas(self) -> QPointF:
        if self._is_3d:
            return self.renderer.eye_center_canvas()
        return QPointF(432.0, 214.0)

    def _head_anchor_global(self) -> QPoint:
        pt = self._head_anchor_canvas()
        hx = int(round(self.x() + pt.x() * self.settings.scale))
        hy = int(round(self.y() + pt.y() * self.settings.scale))
        return QPoint(hx, hy)

    def _update_bubble_position(self) -> None:
        if self.bubble.isVisible():
            self.bubble.reposition(self._head_anchor_global(), self.width())

    def _say(self, text: str, mood: str | None = None, duration: float = 4.2, blush: bool = False) -> None:
        if mood:
            self.animator.trigger_mood(mood, duration=min(2.8, duration), blush=blush)
        self.animator.trigger_speaking(min(2.4, duration * 0.6))
        if self.settings.enable_bubbles:
            self.bubble.show_message(text, self._head_anchor_global(), self.width(), int(duration * 1000))

    def _to_canvas_point(self, local_pos: QPointF) -> QPointF:
        return QPointF(local_pos.x() / self.settings.scale, local_pos.y() / self.settings.scale)

    def _on_tick(self) -> None:
        now = time.monotonic()
        dt = now - self._last_frame_time
        self._last_frame_time = now

        cursor = QCursor.pos()
        if (cursor - self._last_cursor_pos).manhattanLength() > 3:
            self._last_cursor_pos = cursor
            self._last_activity_time = now
            if self._was_auto_sleeping:
                self._was_auto_sleeping = False
                self.animator.set_idle_sleep(False)

        # Check auto-idle sleep
        if self.settings.enable_idle_sleep and self.settings.forced_mood == "auto":
            idle_sec = now - self._last_activity_time
            should_sleep = idle_sec >= self.settings.idle_sleep_seconds
            if should_sleep and not self._was_auto_sleeping:
                self._was_auto_sleeping = True
                self.animator.set_idle_sleep(True)
                self._say(random.choice(SLEEPY_LINES), duration=4.5)

        # Global cursor tracking vector from her eyes
        if self.settings.track_cursor and not self._was_auto_sleeping:
            eye_pt = self._eye_center_canvas()
            eye_gx = self.x() + eye_pt.x() * self.settings.scale
            eye_gy = self.y() + eye_pt.y() * self.settings.scale
            dx = cursor.x() - eye_gx
            dy = cursor.y() - eye_gy
            nx = math.tanh(dx / 340.0)
            ny = math.tanh(dy / 260.0)
            self.animator.set_gaze_target(nx, ny)
        else:
            self.animator.set_gaze_target(0.0, 0.0)

        # Live audio / music reactivity
        metrics = self.music_reactor.snapshot() if self.settings.enable_music_reaction else AudioMetrics()
        self.animator.set_music_state(
            active=metrics.active,
            energy=metrics.energy,
            bass=metrics.bass,
            mid=metrics.mid,
            high=metrics.high,
            beat_pulse=metrics.beat_pulse,
            beat_count=metrics.beat_count,
            style=self.settings.music_style,
        )
        if metrics.active:
            if metrics.energy > 0.08:
                self._last_activity_time = now
                if self._was_auto_sleeping:
                    self._was_auto_sleeping = False
                    self.animator.set_idle_sleep(False)
            if not self._music_was_active:
                if (
                    (now - self._music_silence_since) >= 15.0
                    and (now - self._last_music_announce_t) >= 180.0
                    and self.settings.forced_mood != "sleepy"
                    and not self.bubble.isVisible()
                ):
                    self._last_music_announce_t = now
                    self._say(random.choice(MUSIC_START_LINES), mood="happy", duration=3.5)
                self._music_was_active = True
        else:
            if self._music_was_active:
                self._music_was_active = False
                self._music_silence_since = now

        if self._is_3d and self._auto_spin_3d and not self._orbiting:
            self.settings.model_yaw_deg = (self.settings.model_yaw_deg + dt * 28.0 + 180.0) % 360.0 - 180.0

        self.animator.step(dt)
        self.update()

    def paintEvent(self, _event) -> None:
        painter = QPainter(self)
        if self._is_3d:
            self.renderer.render(
                painter,
                self.animator.state,
                self.settings.scale,
                yaw_deg=self.settings.model_yaw_deg,
                time_sec=self.animator.time_sec,
            )
        else:
            self.renderer.render(painter, self.animator.state, self.settings.scale)

    def mousePressEvent(self, event) -> None:
        self._last_activity_time = time.monotonic()
        if self._was_auto_sleeping:
            self._was_auto_sleeping = False
            self.animator.set_idle_sleep(False)
            self._say(random.choice(WAKE_LINES), mood="surprised", duration=3.0)

        if self._is_3d and (
            event.button() in (Qt.MouseButton.RightButton, Qt.MouseButton.MiddleButton)
            or (
                event.button() == Qt.MouseButton.LeftButton
                and (event.modifiers() & Qt.KeyboardModifier.AltModifier)
            )
        ):
            gpos = event.globalPosition().toPoint()
            self._orbiting = True
            self._orbit_started_moved = False
            self._orbit_press_global = gpos
            self._orbit_last_x = gpos.x()
            event.accept()
            return

        if event.button() == Qt.MouseButton.LeftButton:
            self._press_global = event.globalPosition().toPoint()
            self._last_drag_global = self._press_global
            self._last_drag_time = time.monotonic()
            self._drag_offset = self._press_global - self.frameGeometry().topLeft()
            self._dragging = True
            self._drag_started_moved = False
            event.accept()
        elif event.button() == Qt.MouseButton.RightButton:
            self._show_context_menu(event.globalPosition().toPoint())
            event.accept()

    def mouseMoveEvent(self, event) -> None:
        gpos = event.globalPosition().toPoint()
        self._last_activity_time = time.monotonic()

        if self._orbiting:
            if not self._orbit_started_moved and (gpos - self._orbit_press_global).manhattanLength() >= 5:
                self._orbit_started_moved = True
                self._auto_spin_3d = False
            if self._orbit_started_moved:
                dx = gpos.x() - self._orbit_last_x
                self._orbit_last_x = gpos.x()
                self.settings.model_yaw_deg = (
                    (self.settings.model_yaw_deg + dx * 0.55 + 180.0) % 360.0 - 180.0
                )
            return

        if self._dragging and (event.buttons() & Qt.MouseButton.LeftButton):
            if self.settings.lock_position:
                return
            if not self._drag_started_moved and (gpos - self._press_global).manhattanLength() >= 6:
                self._drag_started_moved = True
                self.animator.set_dragging(True)
                if random.random() < 0.45:
                    self._say(random.choice(DRAG_START_LINES), mood="surprised", duration=2.4)

            if self._drag_started_moved:
                now = time.monotonic()
                dt = max(0.008, now - self._last_drag_time)
                vx = (gpos.x() - self._last_drag_global.x()) / dt
                vy = (gpos.y() - self._last_drag_global.y()) / dt
                self._last_drag_global = gpos
                self._last_drag_time = now

                self.animator.apply_drag_velocity(vx, vy)
                if math.hypot(vx, vy) > 950.0:
                    self.animator.trigger_mood("surprised", duration=0.8)

                self.move(gpos - self._drag_offset)
                self._update_bubble_position()
            return

        # Hover headpat detection (moving mouse across head without clicking!)
        canvas_pt = self._to_canvas_point(event.position())
        zone = self.renderer.hit_zone(canvas_pt)
        if zone == "head" and not self._dragging:
            if self._last_head_hover_x is not None:
                self._head_hover_travel += abs(canvas_pt.x() - self._last_head_hover_x)
            self._last_head_hover_x = canvas_pt.x()

            now = time.monotonic()
            if self._head_hover_travel > 85.0 and (now - self._last_headpat_time) > 2.8:
                self._head_hover_travel = 0.0
                self._last_headpat_time = now
                hpt = self._head_anchor_canvas()
                self.animator.spawn_burst("heart", hpt.x(), hpt.y() + 70.0, count=5)
                self.animator.spawn_burst("sparkle", hpt.x(), hpt.y() + 50.0, count=4)
                self.animator.trigger_action("nod", duration=1.8)
                self._say(pick_zone_line("head"), mood="happy", duration=3.4, blush=True)
        else:
            self._last_head_hover_x = None
            self._head_hover_travel *= 0.85

    def mouseReleaseEvent(self, event) -> None:
        if self._orbiting:
            moved = self._orbit_started_moved
            self._orbiting = False
            self._orbit_started_moved = False
            if moved:
                save_settings(self.settings)
            elif event.button() == Qt.MouseButton.RightButton:
                self._show_context_menu(event.globalPosition().toPoint())
            event.accept()
            return

        if event.button() != Qt.MouseButton.LeftButton:
            return
        was_drag = self._drag_started_moved
        self._dragging = False
        self._drag_started_moved = False
        self.animator.set_dragging(False)

        if was_drag:
            # Snap feet smoothly onto taskbar if dropped near bottom of screen
            screen = QGuiApplication.screenAt(self.frameGeometry().center()) or QGuiApplication.primaryScreen()
            avail = screen.availableGeometry()
            feet_global_y = self.y() + int(round(self.renderer.feet_anchor.y() * self.settings.scale))
            if abs(feet_global_y - avail.bottom()) <= 28:
                self.move(self.x(), avail.bottom() - int(round(self.renderer.feet_anchor.y() * self.settings.scale)) + 1)
            self._clamp_to_screens()
            self.settings.pos_x = self.x()
            self.settings.pos_y = self.y()
            save_settings(self.settings)
            self._update_bubble_position()
            if random.random() < 0.45:
                self._say(random.choice(DRAG_LAND_LINES), mood="happy", duration=2.4)
        else:
            # Single click -> zone reaction
            canvas_pt = self._to_canvas_point(event.position())
            zone = self.renderer.hit_zone(canvas_pt)
            if zone == "head":
                self.animator.spawn_burst("heart", canvas_pt.x(), canvas_pt.y(), count=5)
                self.animator.trigger_action("jump", duration=0.82)
                self._say(pick_zone_line("head"), mood="happy", duration=3.5, blush=True)
            elif zone == "headphones":
                self.animator.spawn_burst("note", canvas_pt.x(), canvas_pt.y(), count=5)
                self.animator.trigger_action("nod", duration=2.6)
                if self.settings.enable_music_reaction and self._music_was_active:
                    self._say("Отличный ритм! Ловлю бит и качаюсь в такт♪", mood="happy", duration=3.8, blush=True)
                else:
                    self._say(pick_zone_line("headphones"), mood="wink", duration=3.8, blush=True)
            elif zone in ("toast", "baguette"):
                self.animator.spawn_burst("sparkle", canvas_pt.x(), canvas_pt.y(), count=5)
                self.animator.kick_accessory(zone)
                self.animator.trigger_action("peek", duration=1.9)
                self._say(pick_zone_line(zone), mood="wink", duration=3.8)
            else:
                self.animator.spawn_burst("sparkle", canvas_pt.x(), canvas_pt.y(), count=4)
                self.animator.trigger_action("wave", duration=2.1)
                self._say(pick_zone_line("body"), mood="happy", duration=4.0)

    def mouseDoubleClickEvent(self, event) -> None:
        if event.button() == Qt.MouseButton.LeftButton:
            hpt = self._head_anchor_canvas()
            self.animator.spawn_burst("heart", hpt.x(), hpt.y() + 80.0, count=6)
            self.animator.spawn_burst("sparkle", hpt.x(), hpt.y() + 50.0, count=6)
            self.animator.trigger_action("twirl", duration=1.25)
            self._say(pick_greeting(), mood="happy", duration=4.2, blush=True)

    def wheelEvent(self, event) -> None:
        if event.modifiers() & Qt.KeyboardModifier.ControlModifier:
            delta = event.angleDelta().y()
            step = 0.04 if delta > 0 else -0.04
            self._set_scale(max(0.28, min(0.85, self.settings.scale + step)))
            event.accept()

    def _set_scale(self, new_scale: float) -> None:
        # Keep feet anchored in place while resizing
        old_feet_y = self.y() + int(round(self.renderer.feet_anchor.y() * self.settings.scale))
        old_center_x = self.x() + int(round(432 * self.settings.scale))
        self.settings.scale = round(new_scale, 3)
        self._sync_window_size()
        new_x = old_center_x - int(round(432 * self.settings.scale))
        new_y = old_feet_y - int(round(self.renderer.feet_anchor.y() * self.settings.scale))
        self.move(new_x, new_y)
        self._clamp_to_screens()
        self.settings.pos_x = self.x()
        self.settings.pos_y = self.y()
        save_settings(self.settings)
        self._update_bubble_position()

    def _start_timer(self, minutes: int, label: str) -> None:
        self._reminder_label = label
        self._reminder_timer.start(minutes * 60 * 1000)
        hpt = self._head_anchor_canvas()
        self.animator.spawn_burst("sparkle", hpt.x(), hpt.y() + 55.0, count=5)
        self._say(f"Поставила таймер на {minutes} мин: «{label}»!", mood="wink", duration=3.8)

    def _on_reminder_fired(self) -> None:
        if self.settings.enable_sounds:
            QApplication.beep()
        if not self.isVisible():
            self.show()
        self._was_auto_sleeping = False
        self.animator.set_idle_sleep(False)
        hpt = self._head_anchor_canvas()
        self.animator.spawn_burst("sparkle", hpt.x(), hpt.y() + 55.0, count=8)
        self.animator.spawn_burst("heart", hpt.x(), hpt.y() + 80.0, count=5)
        self.animator.trigger_action("jump", duration=0.85)
        self._say(f"Дзынь! {self._reminder_label}", mood="happy", duration=7.0, blush=True)

    def _open_custom_timer(self) -> None:
        dlg = CustomTimerDialog()
        dlg.timer_requested.connect(self._start_timer)
        dlg.exec()

    def _open_notes(self) -> None:
        dlg = QuickNotesDialog(self.settings.notes)

        def on_saved(text: str) -> None:
            self.settings.notes = text
            save_settings(self.settings)
            self._say("Заметки сохранены в блокнот!", mood="happy", duration=2.8)

        dlg.notes_saved.connect(on_saved)
        dlg.exec()

    def _populate_menu(self, menu: QMenu) -> None:
        menu.setStyleSheet(MENU_QSS)

        # Character mode submenu (2D rig vs 3D OpenGL model)
        mode_menu = menu.addMenu("Модель персонажа")
        mode_group = QActionGroup(mode_menu)
        mode_group.setExclusive(True)
        for mkey, mlabel, enabled in [
            ("2d", "2D Персонаж (оригинал)", True),
            ("3d", "3D Модель (OpenGL)", MODEL_3D_PATH.exists()),
        ]:
            m_act = QAction(mlabel, mode_menu, checkable=True)
            m_act.setEnabled(enabled)
            m_act.setChecked((self._is_3d and mkey == "3d") or (not self._is_3d and mkey == "2d"))
            m_act.triggered.connect(lambda _chk, k=mkey: self._switch_character_mode(k))
            mode_group.addAction(m_act)
            mode_menu.addAction(m_act)

        if self._is_3d:
            cam_menu = menu.addMenu("3D-ракурс")
            act_front = QAction("Спереди (сбросить угол)", cam_menu)
            act_front.triggered.connect(self._reset_3d_yaw)
            cam_menu.addAction(act_front)

            act_spin = QAction("Плавное авто-вращение 360°", cam_menu, checkable=True)
            act_spin.setChecked(self._auto_spin_3d)
            act_spin.triggered.connect(lambda chk: setattr(self, "_auto_spin_3d", bool(chk)))
            cam_menu.addAction(act_spin)

            cam_menu.addSeparator()
            act_bones = QAction("Показать кости (скелет)", cam_menu, checkable=True)
            act_bones.setChecked(getattr(self.renderer, "show_bones", False))
            act_bones.triggered.connect(lambda chk: setattr(self.renderer, "show_bones", bool(chk)))
            cam_menu.addAction(act_bones)

        menu.addSeparator()

        # Animations submenu
        anim_menu = menu.addMenu("Анимации")
        for akey, alabel in [
            ("wave", "Помахать рукой"),
            ("cheer", "Ура! (подбодрить)"),
            ("bow", "Поклониться"),
            ("jump", "Подпрыгнуть"),
            ("twirl", "Покружиться 360°"),
            ("dance", "Станцевать"),
            ("nod", "Кивать под музыку"),
            ("peek", "Любопытный наклон"),
        ]:
            a_act = QAction(alabel, anim_menu)
            a_act.triggered.connect(lambda _chk, k=akey: self._play_action(k))
            anim_menu.addAction(a_act)
        anim_menu.addSeparator()
        vrma_menu = anim_menu.addMenu("VRMA Пак (VRoid)")
        for vkey, vlabel in [
            ("vrma_greeting", "Приветствие (машет)"),
            ("vrma_show", "Показ в полный рост"),
            ("vrma_peace", "Знак мира"),
            ("vrma_shoot", "Выстрел (поза)"),
            ("vrma_spin", "Кружение"),
            ("vrma_model", "Модельная поза"),
            ("vrma_squat", "Приседание"),
        ]:
            v_act = QAction(vlabel, vrma_menu)
            v_act.triggered.connect(lambda _chk, k=vkey: self._play_action(k))
            vrma_menu.addAction(v_act)
        anim_menu.addSeparator()
        act_dance_loop = QAction("Постоянный танец", anim_menu, checkable=True)
        act_dance_loop.setChecked(self.animator._loop_action == "dance")
        act_dance_loop.triggered.connect(self._toggle_dance_loop)
        anim_menu.addAction(act_dance_loop)

        # Music reactivity submenu
        music_menu = menu.addMenu("Реакция на музыку")
        act_music = QAction("Реагировать на звук ПК", music_menu, checkable=True)
        act_music.setChecked(self.settings.enable_music_reaction)
        act_music.triggered.connect(self._toggle_music_reaction)
        music_menu.addAction(act_music)

        if self.settings.enable_music_reaction:
            status_txt = "Статус: играет ритм ♪" if self._music_was_active else "Статус: ожидание звука"
            act_mstat = QAction(status_txt, music_menu)
            act_mstat.setEnabled(False)
            music_menu.addAction(act_mstat)

        music_menu.addSeparator()
        style_group = QActionGroup(music_menu)
        style_group.setExclusive(True)
        for skey, slabel in [
            ("auto", "Авто (кивает / танцует от ритма)"),
            ("nod", "Только кивать головой"),
            ("dance", "Активный танец под бит"),
        ]:
            s_act = QAction(slabel, music_menu, checkable=True)
            s_act.setChecked(self.settings.music_style == skey)
            s_act.triggered.connect(lambda _chk, k=skey: self._set_music_style(k))
            style_group.addAction(s_act)
            music_menu.addAction(s_act)

        music_menu.addSeparator()
        sens_group = QActionGroup(music_menu)
        sens_group.setExclusive(True)
        for sval, slabel in [
            (0.6, "Чувствительность: низкая"),
            (1.0, "Чувствительность: обычная"),
            (1.6, "Чувствительность: высокая"),
        ]:
            sv_act = QAction(slabel, music_menu, checkable=True)
            sv_act.setChecked(abs(self.settings.music_sensitivity - sval) < 0.15)
            sv_act.triggered.connect(lambda _chk, v=sval: self._set_music_sensitivity(v))
            sens_group.addAction(sv_act)
            music_menu.addAction(sv_act)

        # Mood submenu
        mood_menu = menu.addMenu("Настроение")
        mood_group = QActionGroup(mood_menu)
        mood_group.setExclusive(True)
        for key, label in [
            ("auto", "Авто (живое поведение)"),
            ("neutral", "Спокойная"),
            ("happy", "Радостная (^ ^)"),
            ("wink", "Подмигивает"),
            ("sleepy", "Сонная"),
        ]:
            act = QAction(label, mood_menu, checkable=True)
            act.setChecked(self.settings.forced_mood == key)
            act.triggered.connect(lambda _chk, k=key: self._set_mood(k))
            mood_group.addAction(act)
            mood_menu.addAction(act)

        # Timer submenu
        timer_menu = menu.addMenu("Таймер / Напоминание")
        for mins, title in [
            (5, "Перерыв (5 мин)"),
            (25, "Pomodoro (25 мин)"),
            (45, "Выпить воды (45 мин)"),
        ]:
            a = QAction(title, timer_menu)
            a.triggered.connect(lambda _chk, m=mins, t=title: self._start_timer(m, t))
            timer_menu.addAction(a)
        timer_custom = QAction("Свой таймер...", timer_menu)
        timer_custom.triggered.connect(self._open_custom_timer)
        timer_menu.addAction(timer_custom)
        if self._reminder_timer.isActive():
            timer_menu.addSeparator()
            cancel_t = QAction(f"Отменить («{self._reminder_label}»)", timer_menu)
            cancel_t.triggered.connect(self._cancel_timer)
            timer_menu.addAction(cancel_t)

        act_notes = QAction("Быстрые заметки...", menu)
        act_notes.triggered.connect(self._open_notes)
        menu.addAction(act_notes)

        menu.addSeparator()

        # Size submenu
        size_menu = menu.addMenu("Размер")
        for sc, label in [
            (0.34, "Маленькая (34%)"),
            (0.46, "Средняя (46%)"),
            (0.60, "Крупная (60%)"),
            (0.76, "Огромная (76%)"),
        ]:
            sa = QAction(label, size_menu, checkable=True)
            sa.setChecked(abs(self.settings.scale - sc) < 0.04)
            sa.triggered.connect(lambda _chk, v=sc: self._set_scale(v))
            size_menu.addAction(sa)

        # Behavior submenu
        beh_menu = menu.addMenu("Поведение")
        self._add_toggle(beh_menu, "Следить глазами за курсором", "track_cursor")
        self._add_toggle(beh_menu, "Облачка с фразами", "enable_bubbles")
        self._add_toggle(beh_menu, "Дремать при бездействии", "enable_idle_sleep")
        self._add_toggle(beh_menu, "Звук таймера", "enable_sounds")
        beh_menu.addSeparator()
        act_top = QAction("Поверх всех окон", beh_menu, checkable=True)
        act_top.setChecked(self.settings.always_on_top)
        act_top.triggered.connect(self._toggle_always_on_top)
        beh_menu.addAction(act_top)

        act_lock = QAction("Закрепить позицию", beh_menu, checkable=True)
        act_lock.setChecked(self.settings.lock_position)
        act_lock.triggered.connect(lambda chk: self._set_flag("lock_position", chk))
        beh_menu.addAction(act_lock)

        act_ct = QAction("Клик-сквозь (не перехватывать мышь)", beh_menu, checkable=True)
        act_ct.setChecked(self.settings.click_through)
        act_ct.triggered.connect(self._toggle_click_through)
        beh_menu.addAction(act_ct)

        menu.addSeparator()

        act_reset = QAction("Вернуть в угол экрана", menu)
        act_reset.triggered.connect(lambda: self.reset_position(save=True))
        menu.addAction(act_reset)

        act_vis = QAction("Скрыть в трей" if self.isVisible() else "Показать на экране", menu)
        act_vis.triggered.connect(self._toggle_visible)
        menu.addAction(act_vis)

        act_quit = QAction("Выход", menu)
        act_quit.triggered.connect(self._quit_app)
        menu.addAction(act_quit)

    def _add_toggle(self, menu: QMenu, label: str, attr: str) -> None:
        act = QAction(label, menu, checkable=True)
        act.setChecked(bool(getattr(self.settings, attr)))
        act.triggered.connect(lambda chk, a=attr: self._set_flag(a, chk))
        menu.addAction(act)

    def _set_flag(self, attr: str, value: bool) -> None:
        setattr(self.settings, attr, value)
        save_settings(self.settings)

    def _toggle_music_reaction(self, checked: bool) -> None:
        self.settings.enable_music_reaction = bool(checked)
        save_settings(self.settings)
        self.music_reactor.set_enabled(bool(checked))
        if not checked:
            self._music_was_active = False
            self._say("Отключила реакцию на музыку~", duration=2.4)
        else:
            self._say("Слушаю музыку с рабочего стола! Включай трек♪", mood="happy", duration=3.0)

    def _set_music_style(self, style: str) -> None:
        self.settings.music_style = style
        save_settings(self.settings)

    def _set_music_sensitivity(self, sensitivity: float) -> None:
        self.settings.music_sensitivity = float(sensitivity)
        save_settings(self.settings)
        self.music_reactor.set_sensitivity(float(sensitivity))

    def _set_mood(self, mood: str) -> None:
        self.settings.forced_mood = mood
        self.animator.set_forced_mood(mood)
        if mood != "sleepy":
            self._was_auto_sleeping = False
            self.animator.set_idle_sleep(False)
        save_settings(self.settings)

    def _cancel_timer(self) -> None:
        self._reminder_timer.stop()
        self._say("Таймер отменён!", duration=2.5)

    def _toggle_always_on_top(self, checked: bool) -> None:
        self.settings.always_on_top = checked
        save_settings(self.settings)
        self._apply_window_flags()

    def _toggle_click_through(self, checked: bool) -> None:
        self.settings.click_through = checked
        save_settings(self.settings)
        self._apply_window_flags()
        if checked:
            self.tray.showMessage(
                "Neo Patisserie",
                "Режим «клик-сквозь» включён. Отключить можно через иконку в трее.",
                QSystemTrayIcon.MessageIcon.Information,
                3000,
            )

    def _toggle_visible(self) -> None:
        if self.isVisible():
            self.hide()
            self.bubble.hide()
        else:
            self.show()
            self._say(pick_greeting(), mood="happy", duration=3.5)

    def _show_context_menu(self, global_pos: QPoint) -> None:
        menu = QMenu(self)
        self._populate_menu(menu)
        menu.exec(global_pos)

    def _setup_tray(self) -> None:
        icon_path = Path(ASSETS_DIR) / "tray_icon.png"
        icon = QIcon(str(icon_path)) if icon_path.exists() else QIcon()
        self.tray = QSystemTrayIcon(icon, self)
        self.tray.setToolTip(
            "Neo Patisserie — живой 3D-помощник" if self._is_3d else "Neo Patisserie — живой 2D-помощник"
        )
        self.tray.activated.connect(self._on_tray_activated)
        self._tray_menu = QMenu(self)
        self._tray_menu.aboutToShow.connect(self._rebuild_tray_menu)
        self.tray.setContextMenu(self._tray_menu)
        self.tray.show()

    def _rebuild_tray_menu(self) -> None:
        self._tray_menu.clear()
        self._populate_menu(self._tray_menu)

    def notify_already_running(self) -> None:
        if not self.isVisible():
            self.show()
        self.raise_()
        self._say("Я уже тут, на экране!", mood="happy", duration=3.0)

    def _on_tray_activated(self, reason: QSystemTrayIcon.ActivationReason) -> None:
        if reason in (
            QSystemTrayIcon.ActivationReason.Trigger,
            QSystemTrayIcon.ActivationReason.DoubleClick,
        ):
            self._toggle_visible()

    def closeEvent(self, event) -> None:
        self._frame_timer.stop()
        self._reminder_timer.stop()
        self.music_reactor.stop()
        if hasattr(self.renderer, "cleanup"):
            self.renderer.cleanup()
        super().closeEvent(event)

    def _quit_app(self) -> None:
        self.settings.pos_x = self.x()
        self.settings.pos_y = self.y()
        save_settings(self.settings)
        self._frame_timer.stop()
        self._reminder_timer.stop()
        self.music_reactor.stop()
        if hasattr(self.renderer, "cleanup"):
            self.renderer.cleanup()
        self.bubble.close()
        self.tray.hide()
        QApplication.quit()
