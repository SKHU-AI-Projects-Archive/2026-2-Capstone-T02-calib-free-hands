"""The guide on the live picture: the guide hand, the countdown and the steps are drawn over the picture by
``LiveView`` (``set_overlay``), so it works the same for the phone's stream and the PC camera. The instruction (and the
bar of the estimates) is not drawn over the picture: ``GuideBanner`` is a strip of its own right under the live view,
so that the words never hide the hand. The instruction is meant to be read from a metre away: large bold text on a dark
band whose frame is amber while something has to be done and green while the hand is right. A long sentence is wrapped
(and, when it is still too long, set smaller) and never cut off.

The guide hand shows the tilt by its movement and by its shading (the side that is nearer to the camera is brighter);
the line under the instruction says which part of the hand comes towards the camera.
"""

from __future__ import annotations

import math

from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QColor, QFont, QFontMetrics, QLinearGradient, QPainter, QPainterPath, QPen, QPolygonF
from PySide6.QtWidgets import QSizePolicy, QWidget

from calibfreehands.app.i18n import tr
from calibfreehands.app.theme import current_palette

from . import guide as g

WRAP = int(Qt.AlignmentFlag.AlignCenter | Qt.TextFlag.TextWordWrap)


def _rgba(color: str, alpha: int) -> QColor:
    c = QColor(color)
    c.setAlpha(alpha)
    return c


def _mix(a: QColor, b: QColor, k: float) -> QColor:
    k = max(0.0, min(1.0, k))
    return QColor(int(a.red() + (b.red() - a.red()) * k), int(a.green() + (b.green() - a.green()) * k),
                  int(a.blue() + (b.blue() - a.blue()) * k), int(a.alpha() + (b.alpha() - a.alpha()) * k))


def _text_height(font: QFont, text: str, width: float) -> tuple[float, int]:
    """(height, number of lines) of ``text`` wrapped to ``width`` in ``font``."""
    metrics = QFontMetrics(font)
    box = metrics.boundingRect(0, 0, max(1, int(width)), 100000, WRAP, text)
    return float(box.height()), max(1, round(box.height() / max(1, metrics.lineSpacing())))


class GuideOverlay:
    """Holds what to show (``set_state``) and paints it (``paint``). No Qt widget of its own."""

    def __init__(self) -> None:
        self.state = g.GuideState()
        self.recording_seconds = 0.0
        self.completed_steps = 0     # how many steps are done (for the ticks)
        self._visible = True
        self._listeners: list = []   # called when what is shown changes (the banner strip repaints itself)
        self.mode = "guide"          # "guide": hand, countdown, steps; "prompt": only the instruction band
        self.recording = False
        self.progress: float | None = None   # 0..100: a bar under the instruction (the estimates)

    @property
    def visible(self) -> bool:
        return self._visible

    @visible.setter
    def visible(self, value: bool) -> None:
        if value != self._visible:
            self._visible = value
            self._changed()

    def add_listener(self, callback) -> None:
        self._listeners.append(callback)

    def _changed(self) -> None:
        for callback in self._listeners:
            callback()

    def show_prompt(self, message: str, detail: str = "", tone: str = "warn", recording_seconds: float = 0.0,
                    recording: bool = False, progress: float | None = None) -> None:
        """Only a big instruction (no guide hand): for the steps that have no hand guide.
        ``tone`` is the colour of the frame: "warn" (something to do), "ok" (right) or "rec" (a problem);
        ``progress`` (0..100) adds a loading bar with the percentage."""
        self.mode = "prompt"
        self.state = g.GuideState(message=message, detail=detail, good=tone == "ok", hand_lost=tone == "rec",
                                  recording=recording)
        self.recording_seconds = recording_seconds
        self.recording = recording
        self.progress = progress
        self._changed()

    def set_state(self, state: g.GuideState, recording_seconds: float = 0.0) -> None:
        self.mode = "guide"
        self.state = state
        self.recording_seconds = recording_seconds
        self.recording = state.recording
        self.progress = None
        if state.phase == g.PHASE_STEPS:
            self.completed_steps = state.step
        elif state.phase in (g.PHASE_FRONT, g.PHASE_DONE):
            self.completed_steps = len(g.STEP_DIRECTIONS)
        else:
            self.completed_steps = 0
        self._changed()

    # ---- painting -----------------------------------------------------------------------------------------------
    def paint(self, painter: QPainter, rect: QRectF) -> None:
        if not self.visible:
            return
        painter.save()
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        painter.setRenderHint(QPainter.RenderHint.TextAntialiasing, True)
        palette = current_palette()
        state = self.state
        accent = palette.ok if state.good else "#5FC2DF"
        guide = self.mode == "guide"
        if guide and state.phase != g.PHASE_DONE:
            self._hand(painter, rect, accent, state)
        tone = palette.rec if state.hand_lost else (palette.ok if state.good else palette.warn)
        self._frame(painter, rect, tone)
        if guide and (state.phase in (g.PHASE_WAIT, g.PHASE_HOLD) or state.rest_left is not None):
            self._countdown(painter, rect, palette, state)
        if guide:
            self._steps(painter, rect, palette, state)
        if self.recording:
            self._rec_badge(painter, rect, palette)
        painter.restore()

    def _hand(self, painter: QPainter, rect: QRectF, color: str, state: g.GuideState) -> None:
        aspect = rect.width() / max(1.0, rect.height())
        shapes = g.guide_shapes(*state.pose, aspect=aspect)

        def outline(points) -> QPainterPath:
            path = QPainterPath()
            path.addPolygon(QPolygonF([QPointF(rect.x() + x * rect.width(), rect.y() + y * rect.height())
                                       for x, y in points]))
            path.closeSubpath()
            return path

        parts = [outline(shape) for shape in shapes]
        union = QPainterPath()
        for part in parts:
            union = union.united(part)
        ghost = None
        if g.pose_lean(state.pose) is not None:  # the flat hand stays as a dashed outline: the tilt is the way it moved
            ghost = QPainterPath()
            for shape in g.guide_shapes(0.0, 0.0, aspect=aspect):
                ghost = ghost.united(outline(shape))
        base = QColor(color)
        base.setAlpha(205)
        bounds = union.boundingRect()
        lean = g.pose_lean(state.pose)
        if lean is None:
            fill = base
        else:
            # the side that is nearer to the camera is bright, the far side dark: the tilt is seen at once
            angle, tilt = math.radians(lean[0]), lean[1]
            direction = QPointF(math.cos(angle), math.sin(angle))
            half = 0.5 * (abs(direction.x()) * bounds.width() + abs(direction.y()) * bounds.height())
            centre = bounds.center()
            fill = QLinearGradient(QPointF(centre.x() - direction.x() * half, centre.y() - direction.y() * half),
                                   QPointF(centre.x() + direction.x() * half, centre.y() + direction.y() * half))
            strength = min(1.0, tilt / 20.0)
            far = _mix(base, QColor(8, 20, 34, 235), 0.62 * strength)
            near = _mix(base, QColor(255, 255, 255, 245), 0.55 * strength)
            fill.setColorAt(0.0, far)
            fill.setColorAt(1.0, near)
        # a dark halo so that the hand also reads on a bright background, then the body, the fingers, the outline
        painter.setBrush(Qt.BrushStyle.NoBrush)
        if ghost is not None:
            dashed = QPen(_rgba("#FFFFFF", 170), max(1.8, rect.height() * 0.004), Qt.PenStyle.DashLine)
            dashed.setDashPattern([4.0, 4.0])
            painter.setPen(dashed)
            painter.drawPath(ghost)
        painter.setPen(QPen(_rgba("#000000", 120), max(3.0, rect.height() * 0.014), Qt.PenStyle.SolidLine,
                            Qt.PenCapStyle.RoundCap, Qt.PenJoinStyle.RoundJoin))
        painter.drawPath(union)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(fill)
        painter.drawPath(union)
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.setPen(QPen(_rgba("#0B1722", 110), max(1.2, rect.height() * 0.003)))
        thumb_region, finger_region = g.finger_clips(*state.pose, aspect=aspect)
        for index, part in enumerate(parts[1:]):  # the fingers keep their own edge (above the palm): five fingers
            painter.save()
            painter.setClipPath(outline(thumb_region if index == 0 else finger_region))
            painter.drawPath(part)
            painter.restore()
        painter.setPen(QPen(_rgba("#FFFFFF", 240), max(2.0, rect.height() * 0.006), Qt.PenStyle.SolidLine,
                            Qt.PenCapStyle.RoundCap, Qt.PenJoinStyle.RoundJoin))
        painter.drawPath(union)

    def _frame(self, painter: QPainter, rect: QRectF, color: str) -> None:
        painter.setPen(QPen(_rgba(color, 230), max(3.0, rect.height() * 0.012)))
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.drawRect(rect.adjusted(2, 2, -2, -2))

    # ---- the strip under the live picture (``GuideBanner``) ------------------------------------------------------
    def band_height(self, width: float) -> int:
        """Height of the instruction band for a strip of this width: always the same for a width, so that the live
        picture above it does not jump when the text changes between one and two lines."""
        return int(max(92.0, min(150.0, width * 0.15)))

    def banner_height(self, width: float) -> int:
        """Height of the whole strip: the band, and the loading bar under it while there is one."""
        if self.progress is None:
            return self.band_height(width)
        return self.band_height(width) + self._bar_height(width) + 8

    @staticmethod
    def _bar_height(width: float) -> int:
        return int(max(26.0, min(44.0, width * 0.045)))

    def paint_banner(self, painter: QPainter, rect: QRectF) -> None:
        """Paint the instruction (and the loading bar) into ``rect``, the strip under the live picture."""
        if not self.visible:
            return
        painter.save()
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        painter.setRenderHint(QPainter.RenderHint.TextAntialiasing, True)
        palette = current_palette()
        band = QRectF(rect.x() + 2, rect.y() + 2, rect.width() - 4, self.band_height(rect.width()) - 4)
        self._banner(painter, band, palette, self.state)
        if self.progress is not None:
            bar = QRectF(band.x(), band.bottom() + 10, band.width(), self._bar_height(rect.width()))
            self._progress(painter, bar, palette)
        painter.restore()

    def _banner(self, painter: QPainter, band: QRectF, palette, state: g.GuideState) -> None:
        """The instruction band: the big line and the smaller one under it, set as large as the band allows."""
        message = tr(state.message)
        detail = tr(state.detail) if state.detail else ""
        pad = band.height() * 0.09
        inner = band.width() - 2 * pad
        available = band.height() - 2 * pad
        big, small = QFont("Segoe UI"), QFont("Segoe UI")
        big.setBold(True)
        size = max(14, int(min(band.height() * 0.40, band.width() * 0.05)))
        while True:  # as large as fits, at most two lines for the big one
            big.setPixelSize(size)
            small.setPixelSize(max(11, int(size * 0.55)))
            big_h, lines = _text_height(big, message, inner)
            small_h = _text_height(small, detail, inner)[0] if detail else 0.0
            gap = size * 0.18 if detail else 0.0
            if (lines <= 2 and big_h + gap + small_h <= available) or size <= 12:
                break
            size -= 2
        border = palette.ok if state.good else (palette.rec if state.hand_lost else palette.warn)
        radius = band.height() * 0.12
        painter.setPen(QPen(_rgba(border, 255), max(2.0, band.height() * 0.04)))
        painter.setBrush(_rgba("#0B1117", 245))
        painter.drawRoundedRect(band, radius, radius)
        top = band.y() + (band.height() - (big_h + gap + small_h)) / 2  # the text block sits in the middle
        painter.setFont(big)
        painter.setPen(QColor("#FFFFFF"))
        painter.drawText(QRectF(band.x() + pad, top, inner, big_h), WRAP, message)
        if detail:
            painter.setFont(small)
            painter.setPen(QColor("#D7DEE6"))
            painter.drawText(QRectF(band.x() + pad, top + big_h + gap, inner, small_h), WRAP, detail)

    def _progress(self, painter: QPainter, bar: QRectF, palette) -> None:
        """A loading bar with the percentage, under the instruction: the work is seen to go on."""
        percent = max(0.0, min(100.0, float(self.progress or 0.0)))
        height = bar.height()
        radius = height * 0.5
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(_rgba("#000000", 200))
        painter.drawRoundedRect(bar, radius, radius)
        inset = height * 0.14
        track = bar.adjusted(inset, inset, -inset, -inset)
        painter.setBrush(_rgba("#FFFFFF", 45))
        painter.drawRoundedRect(track, track.height() / 2, track.height() / 2)
        if percent > 0:
            filled = QRectF(track.x(), track.y(), max(track.height(), track.width() * percent / 100.0), track.height())
            painter.setBrush(QColor(palette.ok))
            painter.drawRoundedRect(filled, track.height() / 2, track.height() / 2)
        font = QFont("Consolas")
        font.setBold(True)
        font.setPixelSize(max(11, int(height * 0.5)))
        painter.setFont(font)
        painter.setPen(QColor("#FFFFFF"))
        painter.drawText(bar, int(Qt.AlignmentFlag.AlignCenter), f"{int(percent)} %")

    def _countdown(self, painter: QPainter, rect: QRectF, palette, state: g.GuideState) -> None:
        radius = rect.height() * 0.13
        center = QPointF(rect.x() + rect.width() * 0.86, rect.y() + rect.height() * 0.55)
        circle = QRectF(center.x() - radius, center.y() - radius, 2 * radius, 2 * radius)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(_rgba("#000000", 190))
        painter.drawEllipse(circle.adjusted(-radius * 0.12, -radius * 0.12, radius * 0.12, radius * 0.12))
        width = max(6.0, radius * 0.22)
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.setPen(QPen(_rgba("#FFFFFF", 70), width))
        painter.drawEllipse(circle)
        # the hold before the recording, or the still start of the recording: the same ring, the seconds left
        if state.rest_left is not None:
            remaining, total, counting = state.rest_left, g.REST_SECONDS, True
        else:
            counting = state.countdown is not None
            remaining, total = (state.countdown if counting else g.HOLD_SECONDS), g.HOLD_SECONDS
        if counting:
            done = 1.0 - max(0.0, min(1.0, remaining / total))
            pen = QPen(QColor(palette.ok), width)
            pen.setCapStyle(Qt.PenCapStyle.RoundCap)
            painter.setPen(pen)
            painter.drawArc(circle, 90 * 16, -int(done * 360 * 16))
        font = QFont("Consolas")
        font.setBold(True)
        font.setPixelSize(int(radius * 1.15))
        painter.setFont(font)
        painter.setPen(QColor(palette.ok if counting else "#AEB8C4"))
        number = str(max(0, math.ceil(remaining))) if counting else str(int(total))
        painter.drawText(circle, int(Qt.AlignmentFlag.AlignCenter), number)

    def _steps(self, painter: QPainter, rect: QRectF, palette, state: g.GuideState) -> None:
        """Four round markers in a column at the left, no words: done (check mark), current (ring fills while the
        tilt is right), to come."""
        count = len(g.STEP_DIRECTIONS)
        margin = rect.height() * 0.035
        diameter = rect.height() * 0.105
        gap = diameter * 0.45
        total = count * diameter + (count - 1) * gap
        left = rect.x() + margin * 1.4
        top = rect.bottom() - margin - total
        font = QFont("Segoe UI")
        font.setBold(True)
        font.setPixelSize(max(11, int(diameter * 0.5)))
        painter.setFont(font)
        active = state.phase == g.PHASE_STEPS
        ring = max(3.0, diameter * 0.09)
        for index in range(count):
            circle = QRectF(left, top + index * (diameter + gap), diameter, diameter)
            done = index < self.completed_steps
            current = active and index == state.step
            if done:
                fill, text, label = _rgba(palette.ok, 240), "#0B1411", "✓"
            elif current:
                fill, text, label = _rgba("#000000", 215), "#FFFFFF", str(index + 1)
            else:
                fill, text, label = _rgba("#000000", 170), "#9AA6B2", str(index + 1)
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(fill)
            painter.drawEllipse(circle)
            if current:
                inner = circle.adjusted(ring / 2, ring / 2, -ring / 2, -ring / 2)
                painter.setBrush(Qt.BrushStyle.NoBrush)
                painter.setPen(QPen(_rgba("#FFFFFF", 90), ring))
                painter.drawEllipse(inner)
                pen = QPen(QColor(palette.ok if state.good else "#5FC2DF"), ring)
                pen.setCapStyle(Qt.PenCapStyle.RoundCap)
                painter.setPen(pen)
                painter.drawArc(inner, 90 * 16, -int(max(0.04, state.step_progress) * 360 * 16))
            painter.setPen(QColor(text))
            painter.drawText(circle, int(Qt.AlignmentFlag.AlignCenter), label)

    def _rec_badge(self, painter: QPainter, rect: QRectF, palette) -> None:
        margin = rect.height() * 0.035
        font = QFont("Consolas")
        font.setBold(True)
        font.setPixelSize(max(11, int(rect.height() * 0.045)))
        painter.setFont(font)
        seconds = int(self.recording_seconds)
        text = f"REC {seconds // 60:02d}:{seconds % 60:02d}"
        width, height = rect.height() * 0.4, rect.height() * 0.075
        badge = QRectF(rect.right() - margin - width, rect.bottom() - margin - height, width, height)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(_rgba(palette.rec, 235))
        painter.drawRoundedRect(badge, badge.height() * 0.4, badge.height() * 0.4)
        painter.setPen(QColor("#FFFFFF"))
        blink = "●" if int(self.recording_seconds * 2) % 2 == 0 else "○"
        painter.drawText(badge, int(Qt.AlignmentFlag.AlignCenter), f"{blink} {text}")


class GuideBanner(QWidget):
    """The instruction of the guide in a strip of its own, right under the live picture (not over it).

    It follows a :class:`GuideOverlay`: it shows when the overlay is visible, repaints when the text changes and takes
    the height the overlay asks for (``banner_height``), which only depends on the width.
    """

    def __init__(self, overlay: GuideOverlay, parent=None) -> None:
        super().__init__(parent)
        self._overlay = overlay
        self.setSizePolicy(QSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed))
        overlay.add_listener(self._refresh)
        self._refresh()

    def _refresh(self) -> None:
        self.setFixedHeight(self._overlay.banner_height(max(self.width(), 480)))
        self.setVisible(self._overlay.visible)
        self.update()

    def resizeEvent(self, event) -> None:  # noqa: N802 - Qt name
        super().resizeEvent(event)
        height = self._overlay.banner_height(self.width())
        if height != self.height():
            self.setFixedHeight(height)

    def paintEvent(self, event) -> None:  # noqa: N802 - Qt name
        painter = QPainter(self)
        try:
            self._overlay.paint_banner(painter, QRectF(self.rect()))
        finally:
            painter.end()
