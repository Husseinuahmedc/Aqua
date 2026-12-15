"""Interactive hardware-crisp optical viewport for AquaRescue 2.0."""

from pathlib import Path
from typing import Sequence

import numpy as np
from PySide6.QtCore import QPointF, QRectF, Qt, Signal
from PySide6.QtGui import (
    QColor,
    QDragEnterEvent,
    QDropEvent,
    QFont,
    QFontMetricsF,
    QImage,
    QMouseEvent,
    QPainter,
    QPen,
    QPixmap,
    QWheelEvent,
)
from PySide6.QtWidgets import QWidget

from app.components.sar_models import TriageTarget
from app.theme import COLORS
from core.preprocessing.flood import enhance

SUPPORTED_DROP_EXTS = {
    ".jpg",
    ".jpeg",
    ".png",
    ".webp",
    ".bmp",
    ".mp4",
    ".avi",
    ".mov",
    ".mkv",
}


def _rgb_to_qpixmap(image_rgb: np.ndarray) -> QPixmap:
    contiguous = np.ascontiguousarray(image_rgb)
    h, w = contiguous.shape[:2]
    qimage = QImage(
        contiguous.data,
        w,
        h,
        int(contiguous.strides[0]),
        QImage.Format.Format_RGB888,
    ).copy()
    return QPixmap.fromImage(qimage)


class OpticalCanvasWidget(QWidget):
    """Zoomable, pannable tactical viewport rendering crisp open-corner reticles."""

    target_selected = Signal(str)
    zoom_changed = Signal(int)
    file_dropped = Signal(Path)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setMinimumSize(420, 320)
        self.setMouseTracking(True)
        self.setAcceptDrops(True)

        self._raw_rgb: np.ndarray | None = None
        self._filtered_rgb: np.ndarray | None = None
        self._raw_pixmap: QPixmap | None = None
        self._filtered_pixmap: QPixmap | None = None

        self._targets: tuple[TriageTarget, ...] = ()
        self._selected_id: str | None = None
        self.hide_stale = False
        self._compare_raw = False
        self.filter_key = "none"
        self.strength = 75

        self._zoom = 1.0
        self._fit_mode = True
        self._pan_offset = QPointF(0.0, 0.0)
        self._dragging = False
        self._drag_moved = False
        self._drag_start = QPointF()
        self._drag_origin_pan = QPointF()
        self._hit_boxes: list[tuple[QRectF, str]] = []

        self._pill_font = QFont("Consolas", 9, QFont.Weight.Bold)
        self._pill_font.setStyleHint(QFont.StyleHint.Monospace)

    @property
    def has_frame(self) -> bool:
        return self._raw_pixmap is not None

    @property
    def zoom_percent(self) -> int:
        return max(1, int(round(self._current_scale() * 100.0)))

    def clear(self) -> None:
        self._raw_rgb = None
        self._filtered_rgb = None
        self._raw_pixmap = None
        self._filtered_pixmap = None
        self._targets = ()
        self._selected_id = None
        self._hit_boxes = []
        self._fit_mode = True
        self._zoom = 1.0
        self._pan_offset = QPointF(0.0, 0.0)
        self.zoom_changed.emit(100)
        self.update()

    def set_frame(
        self,
        image_rgb: np.ndarray,
        *,
        targets: Sequence[TriageTarget] = (),
        selected_id: str | None = None,
        reset_view: bool = False,
    ) -> None:
        """Display a new RGB frame and optional target overlay without modifying source."""
        self._raw_rgb = image_rgb
        self._filtered_rgb = None
        self._raw_pixmap = _rgb_to_qpixmap(image_rgb)
        self._filtered_pixmap = None
        self._targets = tuple(targets)
        self._selected_id = selected_id
        if reset_view:
            self._fit_mode = True
            self._pan_offset = QPointF(0.0, 0.0)
        self._emit_zoom()
        self.update()

    def set_targets(
        self,
        targets: Sequence[TriageTarget],
        *,
        selected_id: str | None = None,
    ) -> None:
        self._targets = tuple(targets)
        self._selected_id = selected_id
        self.update()

    def set_selected_id(self, candidate_id: str | None) -> None:
        if candidate_id != self._selected_id:
            self._selected_id = candidate_id
            self.update()

    def set_compare_raw(self, enabled: bool) -> None:
        if enabled != self._compare_raw:
            self._compare_raw = enabled
            self.update()

    def set_filter(self, key, strength):
        self.filter_key, self.strength = key, strength
        self._filtered_pixmap = self._filtered_rgb = None
        self.update()

    def display_rgb(self):
        if self._compare_raw or self.filter_key == "none" or self._raw_rgb is None:
            return self._raw_rgb
        if self._filtered_rgb is None:
            self._filtered_rgb = enhance(self._raw_rgb, self.filter_key, self.strength)
        return self._filtered_rgb

    def _active_pixmap(self):
        if self._compare_raw or self.filter_key == "none" or self._raw_pixmap is None:
            return self._raw_pixmap
        if self._filtered_pixmap is None:
            self._filtered_pixmap = _rgb_to_qpixmap(self.display_rgb())
        return self._filtered_pixmap

    def _fit_scale(self) -> float:
        if self._raw_pixmap is None or self.width() <= 0 or self.height() <= 0:
            return 1.0
        img_w = max(1, self._raw_pixmap.width())
        img_h = max(1, self._raw_pixmap.height())
        pad = 16.0
        avail_w = max(40.0, self.width() - pad)
        avail_h = max(40.0, self.height() - pad)
        return min(avail_w / img_w, avail_h / img_h)

    def _current_scale(self) -> float:
        if self._raw_pixmap is None:
            return 1.0
        return self._fit_scale() if self._fit_mode else self._zoom

    def _image_rect(self) -> QRectF:
        if self._raw_pixmap is None:
            return QRectF()
        scale = self._current_scale()
        draw_w = self._raw_pixmap.width() * scale
        draw_h = self._raw_pixmap.height() * scale
        cx = self.width() / 2.0 + self._pan_offset.x()
        cy = self.height() / 2.0 + self._pan_offset.y()
        return QRectF(cx - draw_w / 2.0, cy - draw_h / 2.0, draw_w, draw_h)

    def _emit_zoom(self) -> None:
        self.zoom_changed.emit(self.zoom_percent)

    def fit_to_view(self) -> None:
        self._fit_mode = True
        self._pan_offset = QPointF(0.0, 0.0)
        self._zoom = self._fit_scale()
        self._emit_zoom()
        self.update()

    def set_zoom_100(self) -> None:
        if self._raw_pixmap is None:
            return
        self._fit_mode = False
        self._zoom = 1.0
        self._pan_offset = QPointF(0.0, 0.0)
        self._emit_zoom()
        self.update()

    def zoom_in(self) -> None:
        self._zoom_at(1.25, QPointF(self.width() / 2.0, self.height() / 2.0))

    def zoom_out(self) -> None:
        self._zoom_at(0.80, QPointF(self.width() / 2.0, self.height() / 2.0))

    def _zoom_at(self, factor: float, anchor: QPointF) -> None:
        if self._raw_pixmap is None:
            return
        old_scale = self._current_scale()
        new_scale = max(0.10, min(16.0, old_scale * factor))
        if abs(new_scale - old_scale) < 1e-6:
            return
        old_rect = self._image_rect()
        rel_x = (anchor.x() - old_rect.left()) / max(1e-6, old_rect.width())
        rel_y = (anchor.y() - old_rect.top()) / max(1e-6, old_rect.height())

        self._fit_mode = False
        self._zoom = new_scale
        new_w = self._raw_pixmap.width() * new_scale
        new_h = self._raw_pixmap.height() * new_scale
        new_left = anchor.x() - rel_x * new_w
        new_top = anchor.y() - rel_y * new_h
        self._pan_offset = QPointF(
            new_left + new_w / 2.0 - self.width() / 2.0,
            new_top + new_h / 2.0 - self.height() / 2.0,
        )
        self._emit_zoom()
        self.update()

    def wheelEvent(self, event: QWheelEvent) -> None:  # noqa: N802
        if self._raw_pixmap is None:
            return
        delta = event.angleDelta().y()
        if delta == 0:
            return
        factor = 1.15 if delta > 0 else 1.0 / 1.15
        self._zoom_at(factor, event.position())
        event.accept()

    def mousePressEvent(self, event: QMouseEvent) -> None:  # noqa: N802
        if self._raw_pixmap is None:
            return
        if event.button() == Qt.MouseButton.LeftButton:
            self._dragging = True
            self._drag_moved = False
            self._drag_start = event.position()
            self._drag_origin_pan = QPointF(self._pan_offset)
            event.accept()

    def mouseMoveEvent(self, event: QMouseEvent) -> None:  # noqa: N802
        pos = event.position()
        if self._dragging and self._raw_pixmap is not None:
            delta = pos - self._drag_start
            if delta.manhattanLength() > 4.0:
                self._drag_moved = True
                if self._fit_mode:
                    self._zoom = self._fit_scale()
                    self._fit_mode = False
                self._pan_offset = self._drag_origin_pan + delta
                self.setCursor(Qt.CursorShape.ClosedHandCursor)
                self.update()
            return

        if not self.hide_stale and not self._compare_raw and self._hit_at(pos) is not None:
            self.setCursor(Qt.CursorShape.PointingHandCursor)
        elif self._raw_pixmap is not None:
            self.setCursor(Qt.CursorShape.OpenHandCursor)
        else:
            self.setCursor(Qt.CursorShape.ArrowCursor)

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:  # noqa: N802
        if event.button() == Qt.MouseButton.LeftButton and self._dragging:
            was_click = not self._drag_moved
            self._dragging = False
            self._drag_moved = False
            if was_click and not self.hide_stale and not self._compare_raw:
                hit_id = self._hit_at(event.position())
                if hit_id is not None:
                    self._selected_id = hit_id
                    self.target_selected.emit(hit_id)
                    self.update()
            self.mouseMoveEvent(event)
            event.accept()

    def mouseDoubleClickEvent(self, event: QMouseEvent) -> None:  # noqa: N802
        if self._raw_pixmap is not None and event.button() == Qt.MouseButton.LeftButton:
            self.fit_to_view()
            event.accept()

    def resizeEvent(self, event) -> None:  # noqa: N802
        super().resizeEvent(event)
        if self._fit_mode and self._raw_pixmap is not None:
            self._emit_zoom()

    def dragEnterEvent(self, event: QDragEnterEvent) -> None:  # noqa: N802
        if event.mimeData().hasUrls():
            for url in event.mimeData().urls():
                if url.isLocalFile() and Path(url.toLocalFile()).suffix.lower() in SUPPORTED_DROP_EXTS:
                    event.acceptProposedAction()
                    return
        event.ignore()

    def dropEvent(self, event: QDropEvent) -> None:  # noqa: N802
        for url in event.mimeData().urls():
            if url.isLocalFile():
                path = Path(url.toLocalFile())
                if path.suffix.lower() in SUPPORTED_DROP_EXTS:
                    self.file_dropped.emit(path)
                    event.acceptProposedAction()
                    return

    def _hit_at(self, pos: QPointF) -> str | None:
        matches = [
            (rect.width() * rect.height(), cid)
            for rect, cid in self._hit_boxes
            if rect.contains(pos)
        ]
        if not matches:
            return None
        matches.sort(key=lambda pair: pair[0])
        return matches[0][1]

    def paintEvent(self, _event) -> None:  # noqa: N802
        painter = QPainter(self)
        painter.fillRect(self.rect(), QColor(COLORS["bg_obsidian"]))

        pixmap = self._active_pixmap()
        if pixmap is None:
            self._draw_standby_view(painter)
            painter.end()
            return

        scale = self._current_scale()
        img_rect = self._image_rect()
        painter.setRenderHint(
            QPainter.RenderHint.SmoothPixmapTransform,
            scale < 2.5,
        )
        painter.drawPixmap(img_rect, pixmap, QRectF(pixmap.rect()))

        # Subtle viewport frame border around media
        painter.setPen(QPen(QColor(COLORS["border_hairline"]), 1.0))
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.drawRect(img_rect)

        self._hit_boxes = []
        if not self.hide_stale and not self._compare_raw and self._targets:
            painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
            self._draw_tactical_reticles(painter, img_rect, scale)

        painter.end()

    def _draw_standby_view(self, painter: QPainter) -> None:
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        painter.fillRect(self.rect(), QColor("#0C1923"))

    def _draw_tactical_reticles(
        self,
        painter: QPainter,
        img_rect: QRectF,
        scale: float,
    ) -> None:
        painter.setFont(self._pill_font)
        fm = QFontMetricsF(self._pill_font)

        # Draw unselected targets first, selected target last on top.
        ordered = sorted(
            self._targets,
            key=lambda t: (1 if t.candidate_id == self._selected_id else 0),
        )
        occupied = []
        for target in ordered:
            if not target.is_dismissed:
                x, y, w, h = target.candidate.bbox
                occupied.append(QRectF(img_rect.left()+x*scale-2, img_rect.top()+y*scale-2,
                                       w*scale+4, h*scale+4))
        for target in ordered:
            if target.is_dismissed:
                continue
            x, y, w, h = target.candidate.bbox
            sx1 = img_rect.left() + x * scale
            sy1 = img_rect.top() + y * scale
            sx2 = img_rect.left() + (x + w) * scale
            sy2 = img_rect.top() + (y + h) * scale
            sw = max(4.0, sx2 - sx1)
            sh = max(4.0, sy2 - sy1)
            box_rect = QRectF(sx1, sy1, sw, sh)

            is_high = target.is_high_confidence
            is_selected = target.candidate_id == self._selected_id
            color = QColor(COLORS["emerald"] if is_high else COLORS["amber"])

            if is_selected:
                focus_pen = QPen(QColor(color.red(), color.green(), color.blue(), 145), 1.0, Qt.PenStyle.DashLine)
                painter.setPen(focus_pen)
                painter.setBrush(QColor(color.red(), color.green(), color.blue(), 20))
                painter.drawRect(box_rect.adjusted(-3.0, -3.0, 3.0, 3.0))

            bracket = max(7.0, min(16.0, min(sw, sh) * 0.28))
            stroke_w = 2.4 if is_selected else 1.8

            # Dark halo under open-corner brackets for sunlight water contrast
            halo_pen = QPen(QColor(11, 18, 23, 190), stroke_w + 1.8, Qt.PenStyle.SolidLine, Qt.PenCapStyle.SquareCap)
            fg_pen = QPen(color, stroke_w, Qt.PenStyle.SolidLine, Qt.PenCapStyle.SquareCap)

            corners = (
                (sx1, sy1, 1.0, 1.0),
                (sx2, sy1, -1.0, 1.0),
                (sx1, sy2, 1.0, -1.0),
                (sx2, sy2, -1.0, -1.0),
            )
            for pen in (halo_pen, fg_pen):
                painter.setPen(pen)
                for px, py, dx, dy in corners:
                    painter.drawLine(QPointF(px, py), QPointF(px + dx * bracket, py))
                    painter.drawLine(QPointF(px, py), QPointF(px, py + dy * bracket))

            # Compact top pill: e.g. "Person 1 · 82%" or "✓ Person 3 · 38%"
            pct = int(round(target.confidence * 100))

            label = f"{target.target_id} · {pct}%"
            text_w = fm.horizontalAdvance(label)
            text_h = fm.height()
            pill_w = text_w + 12.0
            pill_h = text_h + 4.0
            pill_x = max(4.0, min(float(self.width()) - pill_w - 4.0, sx1))
            pill_y = sy1 - pill_h - 4.0
            if pill_y < 4.0:
                pill_y = min(float(self.height()) - pill_h - 4.0, sy2 + 4.0)
            self._hit_boxes.append((box_rect.adjusted(-6, -6, 6, 6), target.candidate_id))
            candidates = (QRectF(px, py, pill_w, pill_h)
                          for py in (pill_y, sy2+5, sy1-2*pill_h-9)
                          for px in (pill_x, sx2-pill_w, sx1-pill_w/2))
            pill_rect = next((r for r in candidates if self.rect().contains(r.toAlignedRect())
                              and not any(r.intersects(prev) for prev in occupied)), None)
            if pill_rect is None:
                continue
            occupied.append(pill_rect.adjusted(-2, -2, 2, 2))

            if is_high or is_selected:
                painter.setPen(Qt.PenStyle.NoPen)
                painter.setBrush(color)
                painter.drawRoundedRect(pill_rect, 3.0, 3.0)
                painter.setPen(QColor("#061316"))
            else:
                painter.setPen(QPen(color, 1.0))
                painter.setBrush(QColor(11, 18, 23, 220))
                painter.drawRoundedRect(pill_rect, 3.0, 3.0)
                painter.setPen(color)

            painter.drawText(pill_rect, Qt.AlignmentFlag.AlignCenter, label)

            self._hit_boxes.append((pill_rect.adjusted(-2.0, -2.0, 2.0, 2.0), target.candidate_id))
