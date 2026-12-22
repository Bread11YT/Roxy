"""Neo Patisserie themed floating speech bubble, timer dialog, and quick notes."""

from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import (
    QEasingCurve,
    QPoint,
    QPointF,
    QPropertyAnimation,
    QRect,
    QRectF,
    Qt,
    QTimer,
    Signal,
)
from PySide6.QtGui import QColor, QFont, QFontMetrics, QGuiApplication, QPainter, QPainterPath, QPen, QPixmap
from PySide6.QtWidgets import (
    QDialog,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPlainTextEdit,
    QPushButton,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from .config import ASSETS_DIR, BASE_DIR, MODEL_3D_PATH


THEME_QSS = """
QDialog {
    background-color: #1B1816;
    color: #F8EFE2;
    border: 1.5px solid #F3A833;
    border-radius: 12px;
    font-family: "Segoe UI";
}
QLabel {
    color: #F8EFE2;
    font-size: 13px;
}
QLineEdit, QSpinBox, QPlainTextEdit {
    background-color: #27221E;
    color: #FFF7EB;
    border: 1px solid #6E522B;
    border-radius: 8px;
    padding: 6px 8px;
    font-size: 13px;
    selection-background-color: #F3A833;
    selection-color: #1B1816;
}
QLineEdit:focus, QSpinBox:focus, QPlainTextEdit:focus {
    border: 1.5px solid #F3A833;
}
QPushButton {
    background-color: #2E2721;
    color: #FCE8C8;
    border: 1px solid #8A642E;
    border-radius: 8px;
    padding: 6px 14px;
    font-size: 13px;
    font-weight: 600;
}
QPushButton:hover {
    background-color: #3E3329;
    border-color: #F5B449;
}
QPushButton#PrimaryBtn {
    background-color: #E89A25;
    color: #1A1511;
    border-color: #FFD17A;
}
QPushButton#PrimaryBtn:hover {
    background-color: #F5AD3D;
}
"""


class SpeechBubble(QWidget):
    """Non-focus-stealing translucent Neo Patisserie speech bubble."""

    def __init__(self) -> None:
        super().__init__(None)
        self.setWindowFlags(
            Qt.WindowType.FramelessWindowHint
            | Qt.WindowType.WindowStaysOnTopHint
            | Qt.WindowType.Tool
            | Qt.WindowType.WindowDoesNotAcceptFocus
        )
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)
        self.setAttribute(Qt.WidgetAttribute.WA_ShowWithoutActivating, True)
        self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, True)

        self._text: str = ""
        self._tail_on_right: bool = True
        self._font = QFont("Segoe UI", 10)
        self._font.setWeight(QFont.Weight.Medium)

        self._hide_timer = QTimer(self)
        self._hide_timer.setSingleShot(True)
        self._hide_timer.timeout.connect(self._fade_out)

        self._opacity_anim = QPropertyAnimation(self, b"windowOpacity", self)
        self._opacity_anim.setDuration(180)
        self._opacity_anim.setEasingCurve(QEasingCurve.Type.OutCubic)
        self._opacity_anim.finished.connect(self._on_anim_done)
        self._fading_out = False

    def set_always_on_top(self, on_top: bool) -> None:
        self.setWindowFlag(Qt.WindowType.WindowStaysOnTopHint, on_top)
        if self.isVisible():
            self.show()

    def show_message(self, text: str, anchor_global: QPoint, char_width: int, duration_ms: int = 4400) -> None:
        if not text:
            return
        self._text = text
        self._fading_out = False
        self._opacity_anim.stop()

        fm = QFontMetrics(self._font)
        max_text_w = 240
        text_rect = fm.boundingRect(QRect(0, 0, max_text_w, 400), Qt.TextFlag.TextWordWrap, text)
        pad_x, pad_y = 16, 12
        tail_h = 10
        w = max(100, text_rect.width() + pad_x * 2)
        h = text_rect.height() + pad_y * 2 + tail_h

        self.resize(w + 8, h + 8)
        self.reposition(anchor_global, char_width)

        self.setWindowOpacity(0.0)
        self.show()
        self._opacity_anim.setStartValue(0.0)
        self._opacity_anim.setEndValue(1.0)
        self._opacity_anim.start()

        self._hide_timer.start(duration_ms)
        self.update()

    def reposition(self, head_top_global: QPoint, char_width: int) -> None:
        if not self.isVisible() and not self._text:
            return
        screen = QGuiApplication.screenAt(head_top_global) or QGuiApplication.primaryScreen()
        avail = screen.availableGeometry()

        bw, bh = self.width(), self.height()
        # Prefer sitting slightly above and to the left/right of head depending on screen side
        if head_top_global.x() > avail.center().x():
            x = head_top_global.x() - bw + int(char_width * 0.22)
            self._tail_on_right = True
        else:
            x = head_top_global.x() + int(char_width * 0.72)
            self._tail_on_right = False

        y = head_top_global.y() - bh + 18
        if y < avail.top() + 8:
            y = head_top_global.y() + 18
        x = max(avail.left() + 8, min(avail.right() - bw - 8, x))
        self.move(x, y)

    def _fade_out(self) -> None:
        self._fading_out = True
        self._opacity_anim.stop()
        self._opacity_anim.setStartValue(self.windowOpacity())
        self._opacity_anim.setEndValue(0.0)
        self._opacity_anim.start()

    def _on_anim_done(self) -> None:
        if self._fading_out:
            self.hide()

    def paintEvent(self, _event) -> None:
        if not self._text:
            return
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)

        margin = 4.0
        tail_h = 10.0
        box_rect = QRectF(margin, margin, self.width() - margin * 2, self.height() - margin * 2 - tail_h)

        path = QPainterPath()
        path.addRoundedRect(box_rect, 12.0, 12.0)

        # Pointer tail
        tx = box_rect.right() - 26.0 if self._tail_on_right else box_rect.left() + 26.0
        tail = QPainterPath()
        tail.moveTo(tx - 7.0, box_rect.bottom() - 1.0)
        tail.lineTo(tx + (8.0 if self._tail_on_right else -8.0), box_rect.bottom() + tail_h)
        tail.lineTo(tx + 7.0, box_rect.bottom() - 1.0)
        tail.closeSubpath()
        path = path.united(tail)

        # Soft drop shadow
        painter.save()
        painter.translate(0, 2)
        painter.fillPath(path, QColor(0, 0, 0, 85))
        painter.restore()

        painter.setBrush(QColor(28, 24, 21, 236))
        painter.setPen(QPen(QColor(245, 178, 66, 235), 1.6))
        painter.drawPath(path)

        painter.setFont(self._font)
        painter.setPen(QColor(255, 244, 226))
        text_box = box_rect.adjusted(14, 9, -14, -9)
        painter.drawText(
            text_box,
            Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter | Qt.TextFlag.TextWordWrap,
            self._text,
        )


class CustomTimerDialog(QDialog):
    """Compact Neo Patisserie dialog to start a custom reminder timer."""

    timer_requested = Signal(int, str)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setWindowTitle("Таймер Neo Patisserie")
        self.setWindowFlags(self.windowFlags() | Qt.WindowType.WindowStaysOnTopHint)
        self.setStyleSheet(THEME_QSS)
        self.setFixedWidth(310)

        layout = QVBoxLayout(self)
        layout.setSpacing(10)

        title = QLabel("Напомнить о важном деле?")
        title.setStyleSheet("font-weight: 700; font-size: 14px; color: #FFD17A;")
        layout.addWidget(title)

        row_min = QHBoxLayout()
        row_min.addWidget(QLabel("Минут:"))
        self.spin_minutes = QSpinBox()
        self.spin_minutes.setRange(1, 360)
        self.spin_minutes.setValue(15)
        row_min.addWidget(self.spin_minutes)
        layout.addLayout(row_min)

        self.edit_label = QLineEdit()
        self.edit_label.setPlaceholderText("Например: достать круассаны / перерыв")
        self.edit_label.setText("Пора сделать небольшой перерыв!")
        layout.addWidget(self.edit_label)

        btns = QHBoxLayout()
        btn_cancel = QPushButton("Отмена")
        btn_cancel.clicked.connect(self.reject)
        btn_ok = QPushButton("Запустить")
        btn_ok.setObjectName("PrimaryBtn")
        btn_ok.clicked.connect(self._accept_timer)
        btns.addStretch()
        btns.addWidget(btn_cancel)
        btns.addWidget(btn_ok)
        layout.addLayout(btns)

    def _accept_timer(self) -> None:
        label = self.edit_label.text().strip() or "Время вышло!"
        self.timer_requested.emit(self.spin_minutes.value(), label)
        self.accept()


class QuickNotesDialog(QDialog):
    """Lightweight persistent scratchpad attached to the companion."""

    notes_saved = Signal(str)

    def __init__(self, initial_text: str, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setWindowTitle("Заметки Neo Patisserie")
        self.setWindowFlags(self.windowFlags() | Qt.WindowType.WindowStaysOnTopHint)
        self.setStyleSheet(THEME_QSS)
        self.resize(340, 260)

        layout = QVBoxLayout(self)
        layout.setSpacing(10)

        hdr = QLabel("Быстрые заметки и список дел:")
        hdr.setStyleSheet("font-weight: 700; color: #FFD17A;")
        layout.addWidget(hdr)

        self.editor = QPlainTextEdit()
        self.editor.setPlainText(initial_text)
        self.editor.setPlaceholderText("Запиши мысли, задачи или список покупок...")
        layout.addWidget(self.editor)

        btns = QHBoxLayout()
        btn_close = QPushButton("Закрыть")
        btn_close.clicked.connect(self.reject)
        btn_save = QPushButton("Сохранить")
        btn_save.setObjectName("PrimaryBtn")
        btn_save.clicked.connect(self._save)
        btns.addStretch()
        btns.addWidget(btn_close)
        btns.addWidget(btn_save)
        layout.addLayout(btns)

    def _save(self) -> None:
        self.notes_saved.emit(self.editor.toPlainText())
        self.accept()


class _ModeCard(QFrame):
    """Clickable character mode selection card for pre-launch dialog."""

    clicked = Signal(str)
    double_clicked = Signal(str)

    def __init__(
        self,
        mode: str,
        title: str,
        subtitle: str,
        thumb_path: Path,
        crop_top: bool = False,
        enabled: bool = True,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.mode = mode
        self._selected = False
        self.setEnabled(enabled)
        self.setCursor(Qt.CursorShape.PointingHandCursor if enabled else Qt.CursorShape.ArrowCursor)
        self.setFixedSize(214, 290)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(12, 12, 12, 12)
        layout.setSpacing(8)

        img_lbl = QLabel()
        img_lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
        img_lbl.setFixedSize(188, 188)
        img_lbl.setStyleSheet("background-color: #25202C; border-radius: 10px;")

        if thumb_path.exists():
            px = QPixmap(str(thumb_path))
            if not px.isNull():
                if crop_top:
                    side = min(px.width(), int(px.height() * 0.45))
                    x0 = (px.width() - side) // 2
                    y0 = int(px.height() * 0.03)
                    px = px.copy(x0, y0, side, side)
                scaled = px.scaled(
                    188,
                    188,
                    Qt.AspectRatioMode.KeepAspectRatioByExpanding,
                    Qt.TransformationMode.SmoothTransformation,
                )
                if scaled.width() > 188 or scaled.height() > 188:
                    scaled = scaled.copy(
                        max(0, (scaled.width() - 188) // 2),
                        max(0, (scaled.height() - 188) // 2),
                        188,
                        188,
                    )
                img_lbl.setPixmap(scaled)
        layout.addWidget(img_lbl)

        title_lbl = QLabel(title)
        title_lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
        title_lbl.setStyleSheet("font-size: 15px; font-weight: 700; color: #FFD17A; background: transparent;")
        layout.addWidget(title_lbl)

        sub_lbl = QLabel(subtitle)
        sub_lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
        sub_lbl.setWordWrap(True)
        sub_lbl.setStyleSheet("font-size: 12px; color: #D9CCB8; background: transparent;")
        layout.addWidget(sub_lbl)

        self._apply_style()

    def set_selected(self, selected: bool) -> None:
        self._selected = selected
        self._apply_style()

    def _apply_style(self) -> None:
        if self._selected:
            self.setStyleSheet(
                "_ModeCard { background-color: #2B231B; border: 2px solid #F3A833; border-radius: 12px; }"
            )
        else:
            self.setStyleSheet(
                "_ModeCard { background-color: #221D1A; border: 1.5px solid #4A3924; border-radius: 12px; }"
                "_ModeCard:hover { border-color: #9E7437; background-color: #28211C; }"
            )

    def mousePressEvent(self, event) -> None:
        if event.button() == Qt.MouseButton.LeftButton and self.isEnabled():
            self.clicked.emit(self.mode)
        super().mousePressEvent(event)

    def mouseDoubleClickEvent(self, event) -> None:
        if event.button() == Qt.MouseButton.LeftButton and self.isEnabled():
            self.double_clicked.emit(self.mode)
        super().mouseDoubleClickEvent(event)


class CharacterSelectDialog(QDialog):
    """Pre-launch Neo Patisserie selector to choose between 2D rig and 3D model."""

    def __init__(self, initial_mode: str = "3d", parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setWindowTitle("Roxy · Neo Patisserie — Выбор персонажа")
        self.setStyleSheet(THEME_QSS)
        self.setFixedWidth(486)

        has_3d = MODEL_3D_PATH.exists()
        self.selected_mode = initial_mode if (initial_mode == "2d" or has_3d) else "2d"

        layout = QVBoxLayout(self)
        layout.setContentsMargins(18, 16, 18, 16)
        layout.setSpacing(12)

        hdr = QLabel("Выберите версию Roxy для запуска:")
        hdr.setAlignment(Qt.AlignmentFlag.AlignCenter)
        hdr.setStyleSheet("font-size: 16px; font-weight: 700; color: #FFD17A;")
        layout.addWidget(hdr)

        cards_row = QHBoxLayout()
        cards_row.setSpacing(14)

        thumb_2d = BASE_DIR / "assets_raw" / "base_idle.jpg"
        crop_2d = thumb_2d.exists()
        if not crop_2d:
            thumb_2d = ASSETS_DIR / "tray_icon.png"

        thumb_3d = BASE_DIR / "model-scrap-v2" / "Roxy_Portrait.png"
        if not thumb_3d.exists():
            thumb_3d = ASSETS_DIR / "tray_icon.png"

        self.card_2d = _ModeCard(
            "2d",
            "2D Персонаж",
            "Оригинальный 2D-арт\nЖивой слоёный риг 60 FPS",
            thumb_2d,
            crop_top=crop_2d,
        )
        self.card_3d = _ModeCard(
            "3d",
            "3D Модель",
            "Модель из Blender в OpenGL\nВращение 360° и свечение" if has_3d else "Файл модели не найден",
            thumb_3d,
            crop_top=False,
            enabled=has_3d,
        )

        self.card_2d.clicked.connect(self._select_mode)
        self.card_3d.clicked.connect(self._select_mode)
        self.card_2d.double_clicked.connect(self._launch_mode)
        self.card_3d.double_clicked.connect(self._launch_mode)

        cards_row.addWidget(self.card_2d)
        cards_row.addWidget(self.card_3d)
        layout.addLayout(cards_row)

        hint = QLabel("Подсказка: в 3D-режиме модель можно крутить, зажав правую кнопку мыши.")
        hint.setAlignment(Qt.AlignmentFlag.AlignCenter)
        hint.setStyleSheet("font-size: 11px; color: #B5A48B;")
        layout.addWidget(hint)

        btns = QHBoxLayout()
        btn_cancel = QPushButton("Отмена")
        btn_cancel.clicked.connect(self.reject)
        self.btn_launch = QPushButton("Запустить")
        self.btn_launch.setObjectName("PrimaryBtn")
        self.btn_launch.setDefault(True)
        self.btn_launch.clicked.connect(self.accept)
        btns.addStretch()
        btns.addWidget(btn_cancel)
        btns.addWidget(self.btn_launch)
        layout.addLayout(btns)

        self._select_mode(self.selected_mode)

    def _select_mode(self, mode: str) -> None:
        self.selected_mode = mode
        self.card_2d.set_selected(mode == "2d")
        self.card_3d.set_selected(mode == "3d")

    def _launch_mode(self, mode: str) -> None:
        self._select_mode(mode)
        self.accept()
