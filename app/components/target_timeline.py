"""Interactive smart target scrubber timeline for video verification."""

from typing import Mapping

from PySide6.QtCore import QPointF, QRectF, Qt, Signal
from PySide6.QtGui import QColor, QMouseEvent, QPainter, QPen
from PySide6.QtWidgets import QSizePolicy, QWidget

from app.theme import COLORS


class SmartTargetTimeline(QWidget):
    """Scrubber bar with colored vertical detection ticks and instant frame seek."""

    seek_requested = Signal(int)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._frame_count = 0
        self._current_frame = 0
        self._markers: dict[int, str] = {}
        self._dragging = False
        self.setMinimumWidth(90)
        self.setFixedHeight(28)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setToolTip("Scrub video frames; colored ticks mark detected victim frames.")

    def set_video_state(
        self,
        *,
        frame_count: int,
        current_frame: int = 0,
        markers: Mapping[int, str] | None = None,
    ) -> None:
        self._frame_count = max(0, int(frame_count))
        self._current_frame = max(0, min(max(0, self._frame_count - 1), int(current_frame)))
        self._markers = dict(markers) if markers is not None else {}
        self.update()

    def set_current_frame(self, frame_index: int) -> None:
        clamped = max(0, min(max(0, self._frame_count - 1), int(frame_index)))
        if clamped != self._current_frame:
            self._current_frame = clamped
            self.update()

    def set_markers(self, markers: Mapping[int, str]) -> None:
        self._markers = dict(markers)
        self.update()

    def clear(self) -> None:
        self._frame_count = 0
        self._current_frame = 0
        self._markers = {}
        self.update()

    def _track_rect(self) -> QRectF:
        margin_x = 8.0
        track_h = 4.0
        y = (self.height() - track_h) / 2.0
        return QRectF(margin_x, y, max(10.0, self.width() - 2 * margin_x), track_h)

    def _frame_from_x(self, x_pos: float) -> int:
        if self._frame_count <= 1:
            return 0
        rect = self._track_rect()
        ratio = max(0.0, min(1.0, (x_pos - rect.left()) / max(1.0, rect.width())))
        return int(round(ratio * (self._frame_count - 1)))

    def mousePressEvent(self, event: QMouseEvent) -> None:  # noqa: N802
        if not self.isEnabled() or self._frame_count <= 0:
            return
        if event.button() == Qt.MouseButton.LeftButton:
            self._dragging = True
            frame_idx = self._frame_from_x(event.position().x())
            self.set_current_frame(frame_idx)
            self.seek_requested.emit(frame_idx)
            event.accept()

    def mouseMoveEvent(self, event: QMouseEvent) -> None:  # noqa: N802
        if self._dragging and self.isEnabled() and self._frame_count > 0:
            frame_idx = self._frame_from_x(event.position().x())
            if frame_idx != self._current_frame:
                self.set_current_frame(frame_idx)
                self.seek_requested.emit(frame_idx)
            event.accept()

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:  # noqa: N802
        if self._dragging and event.button() == Qt.MouseButton.LeftButton:
            self._dragging = False
            event.accept()

    def paintEvent(self, _event) -> None:  # noqa: N802
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)

        track = self._track_rect()
        enabled = self.isEnabled() and self._frame_count > 0

        # Background track
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QColor(COLORS["border_hairline"] if enabled else "#141E26"))
        painter.drawRoundedRect(track, 2.0, 2.0)

        if not enabled:
            painter.end()
            return

        denom = max(1, self._frame_count - 1)
        progress_ratio = self._current_frame / denom if self._frame_count > 1 else 0.0
        progress_x = track.left() + progress_ratio * track.width()

        # Active teal progress fill
        if progress_x > track.left():
            progress_rect = QRectF(track.left(), track.top(), progress_x - track.left(), track.height())
            painter.setBrush(QColor(COLORS["teal"]))
            painter.drawRoundedRect(progress_rect, 2.0, 2.0)

        # Colored vertical target tick marks along the timeline
        tick_top = track.top() - 5.0
        tick_bottom = track.bottom() + 5.0
        for frame_idx, band in self._markers.items():
            if frame_idx < 0 or frame_idx >= self._frame_count:
                continue
            ratio = frame_idx / denom if self._frame_count > 1 else 0.0
            tx = track.left() + ratio * track.width()
            tick_color = QColor(COLORS["emerald"] if band == "high" else COLORS["amber"])
            painter.setPen(QPen(tick_color, 2.0, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
            painter.drawLine(QPointF(tx, tick_top), QPointF(tx, tick_bottom))

        # Playhead handle
        painter.setPen(QPen(QColor("#0B1217"), 1.5))
        painter.setBrush(QColor("#F1F5F9"))
        painter.drawEllipse(QPointF(progress_x, track.center().y()), 5.0, 5.0)
        painter.end()
