"""60 FPS layered QPainter renderer for the Neo Patisserie 2D rig."""

from __future__ import annotations

import json
import math
from pathlib import Path

from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import (
    QColor,
    QFont,
    QPainter,
    QPainterPath,
    QPen,
    QPixmap,
    QRadialGradient,
)

from .config import LAYERS_DIR, RIG_CONFIG_PATH
from .physics import Particle, RigState


class CharacterRigRenderer:
    """Loads pre-sliced character layers and renders animated frames."""

    def __init__(self, rig_path: Path = RIG_CONFIG_PATH, layers_dir: Path = LAYERS_DIR) -> None:
        self.rig = json.loads(rig_path.read_text(encoding="utf-8"))
        self.canvas_w, self.canvas_h = self.rig["canvas"]
        self.feet_anchor = QPointF(*self.rig["feet_anchor"])
        self.head_pivot = QPointF(*self.rig["head_pivot"])
        self.pt_l_pivot = QPointF(*self.rig["pigtail_left_pivot"])
        self.pt_r_pivot = QPointF(*self.rig["pigtail_right_pivot"])
        self.eye_l_center = QPointF(*self.rig["eye_left_center"])
        self.eye_r_center = QPointF(*self.rig["eye_right_center"])
        self.lid_color = QColor(*self.rig["lid_rgb"])

        self.layers: dict[str, tuple[QPixmap, QRectF]] = {}
        for name, info in self.rig["layers"].items():
            px = QPixmap(str(layers_dir / info["file"]))
            x, y, w, h = info["rect"]
            self.layers[name] = (px, QRectF(x, y, w, h))

        self.left_sclera_path = self._build_poly_path(self.rig["left_sclera_poly"])
        self.right_sclera_path = self._build_poly_path(self.rig["right_sclera_poly"])

    @staticmethod
    def _build_poly_path(pts: list[list[int]]) -> QPainterPath:
        path = QPainterPath()
        if not pts:
            return path
        path.moveTo(pts[0][0], pts[0][1])
        for px, py in pts[1:]:
            path.lineTo(px, py)
        path.closeSubpath()
        return path

    def hit_zone(self, canvas_pt: QPointF) -> str:
        """Identify which interactive zone of the character was clicked."""
        x, y = canvas_pt.x(), canvas_pt.y()
        for zone_name in ("headphones", "head", "toast", "baguette"):
            x0, y0, x1, y1 = self.rig["hit_zones"][zone_name]
            if x0 <= x <= x1 and y0 <= y <= y1:
                if zone_name == "headphones":
                    # Only edge earcups/band are headphones; face center counts as headpat
                    if 368 <= x <= 496 and y >= 136:
                        return "head"
                return zone_name
        return "body"

    def _draw_layer(self, painter: QPainter, name: str, dx: float = 0.0, dy: float = 0.0) -> None:
        px, rect = self.layers[name]
        if dx or dy:
            painter.drawPixmap(rect.translated(dx, dy), px, QRectF(px.rect()))
        else:
            painter.drawPixmap(rect, px, QRectF(px.rect()))

    def _draw_blinking_eyelid(
        self,
        painter: QPainter,
        sclera_path: QPainterPath,
        cx: float,
        cy: float,
        blink: float,
    ) -> None:
        """Draw smooth animated skin eyelid + curved upper eyelash closing downward."""
        if blink <= 0.02:
            return
        bounds = sclera_path.boundingRect()
        # Eyelid closes from top of sclera down to bottom (y_min -> y_max - 2)
        lid_bottom_y = bounds.top() + (bounds.height() - 1.5) * blink

        painter.save()
        painter.setClipPath(sclera_path)
        lid_rect = QRectF(bounds.left() - 2, bounds.top() - 4, bounds.width() + 4, lid_bottom_y - bounds.top() + 4)
        painter.fillRect(lid_rect, self.lid_color)
        painter.restore()

        # Curved dark anime lash line drawn unclipped for crisp tips
        lash_path = QPainterPath()
        x0 = bounds.left()
        x1 = bounds.right()
        xm = cx
        arch = (1.0 - blink * 1.45) * 4.5
        lash_path.moveTo(x0, lid_bottom_y + 1.0)
        lash_path.quadTo(xm, lid_bottom_y - arch, x1, lid_bottom_y + 1.0)
        pen = QPen(QColor(54, 34, 24), 2.5 + blink * 0.8, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap)
        painter.save()
        painter.setPen(pen)
        painter.drawPath(lash_path)
        painter.restore()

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

    def render(self, painter: QPainter, state: RigState, scale: float) -> None:
        """Render the complete animated character into painter scaled to widget."""
        painter.save()
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, True)
        painter.scale(scale, scale)

        # Global body transform (anchored at sneakers so breathing, hops & drag tilt feel grounded)
        painter.save()
        jump_dy = -state.body_jump * 46.0
        sway_dx = state.body_sway_x * 8.0
        painter.translate(self.feet_anchor.x() + sway_dx, self.feet_anchor.y() + jump_dy)
        painter.rotate(state.body_tilt_deg)
        breath_sy = (1.0 + state.breath * 0.011) * state.body_squash_y
        breath_sx = (1.0 - state.breath * 0.003) / math.sqrt(max(0.75, state.body_squash_y))
        painter.scale(breath_sx, breath_sy)
        painter.translate(-self.feet_anchor)

        # 1. Body layer
        self._draw_layer(painter, "body")

        # 2. Head + Pigtails share the head_pivot transform so scrunchies and pigtails never separate
        painter.save()
        painter.translate(self.head_pivot.x() + state.head_dx, self.head_pivot.y() + state.head_dy)
        painter.rotate(state.head_tilt_deg)
        painter.translate(-self.head_pivot)

        # Pigtails drawn behind head_base inside head space so orange scrunchies hide pivots seamlessly
        for name, pivot, deg in (
            ("pigtail_left", self.pt_l_pivot, state.pigtail_left_deg),
            ("pigtail_right", self.pt_r_pivot, state.pigtail_right_deg),
        ):
            painter.save()
            painter.translate(pivot)
            painter.rotate(deg)
            painter.translate(-pivot)
            self._draw_layer(painter, name)
            painter.restore()

        self._draw_layer(painter, "head_base")

        # Eyes
        look_dx = state.look_x * 4.2
        look_dy = state.look_y * 2.4
        mood = state.mood
        if mood in ("neutral", "wink"):
            # Left eye always live-tracks cursor & blinks
            painter.save()
            painter.setClipPath(self.left_sclera_path)
            self._draw_layer(painter, "iris_left", look_dx, look_dy)
            painter.restore()
            self._draw_blinking_eyelid(painter, self.left_sclera_path, self.eye_l_center.x(), self.eye_l_center.y(), state.blink)

            if mood == "neutral":
                painter.save()
                painter.setClipPath(self.right_sclera_path)
                self._draw_layer(painter, "iris_right", look_dx, look_dy)
                painter.restore()
                self._draw_blinking_eyelid(painter, self.right_sclera_path, self.eye_r_center.x(), self.eye_r_center.y(), state.blink)
            else:
                self._draw_layer(painter, "eyes_wink_right")
        else:
            eye_layer = f"eyes_{mood}"
            if eye_layer in self.layers:
                self._draw_layer(painter, eye_layer)

        # Rosy cheek blush
        if state.blush_alpha > 0.02:
            painter.save()
            painter.setOpacity(min(1.0, state.blush_alpha))
            self._draw_layer(painter, "blush")
            painter.restore()

        # Front bangs stay cleanly on top of eyebrows and upper eyes
        self._draw_layer(painter, "bangs_front")

        # Mouth
        mouth_layer = f"mouth_{state.mouth}"
        if mouth_layer in self.layers:
            self._draw_layer(painter, mouth_layer)
        else:
            self._draw_layer(painter, "mouth_neutral")

        # Floating holographic crown + wheat laurel halo
        painter.save()
        painter.translate(0.0, state.halo_bob)
        # Soft warm ambient golden glow behind halo
        glow_center = QPointF(432.0, 88.0)
        grad = QRadialGradient(glow_center, 66.0)
        grad.setColorAt(0.0, QColor(255, 224, 112, int(48 * state.halo_glow)))
        grad.setColorAt(0.65, QColor(255, 196, 70, int(18 * state.halo_glow)))
        grad.setColorAt(1.0, QColor(255, 196, 70, 0))
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(grad)
        painter.drawEllipse(glow_center, 66.0, 48.0)
        self._draw_layer(painter, "halo")
        painter.restore()

        painter.restore()  # end head group

        # 4. Particles (hearts, sparkles, zzz, notes)
        for particle in state.particles:
            self._draw_particle(painter, particle)

        painter.restore()  # end global body transform
        painter.restore()  # end scale
