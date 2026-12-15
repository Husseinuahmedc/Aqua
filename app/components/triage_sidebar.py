"""Right triage & optical verification sidebar for AquaRescue 2.0."""

from typing import Sequence

import numpy as np
from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QImage, QPixmap
from PySide6.QtWidgets import (
    QButtonGroup,
    QFrame,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QScrollArea,
    QVBoxLayout,
    QWidget,
)

from app.components.sar_models import TriageTarget
from app.theme import COLORS, MONO_FONT_FAMILY
from core.rescue.visualization import extract_roi_loupe_rgb


def _rgb_to_pixmap(rgb: np.ndarray) -> QPixmap:
    contiguous = np.ascontiguousarray(rgb)
    h, w = contiguous.shape[:2]
    qimg = QImage(
        contiguous.data,
        w,
        h,
        int(contiguous.strides[0]),
        QImage.Format.Format_RGB888,
    ).copy()
    return QPixmap.fromImage(qimg)


class TargetRowWidget(QFrame):
    """Candidate queue row with expandable inline 4.0x optical verification loupe."""

    clicked = Signal(str)
    confirm_clicked = Signal(str)
    dismiss_clicked = Signal(str)

    def __init__(
        self,
        target: TriageTarget,
        raw_rgb: np.ndarray | None,
        *,
        selected: bool = False,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.target = target
        self.setObjectName("targetRow")
        self.setProperty("selected", "true" if selected else "false")
        self.setCursor(Qt.CursorShape.PointingHandCursor)

        root = QVBoxLayout(self)
        root.setContentsMargins(12, 9, 12, 10 if selected else 9)
        root.setSpacing(8)

        # Header row: ID | Confidence pill | Status
        header = QHBoxLayout()
        header.setSpacing(8)

        self.id_label = QLabel(target.target_id)
        self.id_label.setStyleSheet(
            f"font-family: {MONO_FONT_FAMILY}; font-size: 12px; font-weight: 700; "
            f"color: {COLORS['text_muted'] if target.is_dismissed else COLORS['text_primary']};"
        )
        header.addWidget(self.id_label)

        conf_color = (
            COLORS["text_muted"]
            if target.is_dismissed
            else (COLORS["emerald"] if target.is_high_confidence else COLORS["amber"])
        )
        conf_bg = (
            "rgba(100, 116, 139, 0.12)"
            if target.is_dismissed
            else (COLORS["emerald_soft"] if target.is_high_confidence else COLORS["amber_soft"])
        )
        self.conf_badge = QLabel(f"{target.confidence * 100:.1f}%")
        self.conf_badge.setStyleSheet(
            f"font-family: {MONO_FONT_FAMILY}; font-size: 14px; font-weight: 700; "
            f"color: {conf_color}; background-color: {conf_bg}; "
            f"border: 1px solid {conf_color}; border-radius: 3px; padding: 1px 6px;"
        )
        header.addWidget(self.conf_badge)
        header.addStretch(1)

        if target.is_confirmed:
            status_text = "Confirmed"
            status_color = COLORS["emerald"]
        elif target.is_dismissed:
            status_text = "Removed"
            status_color = COLORS["text_muted"]
        else:
            status_text = "Needs Review"
            status_color = COLORS["amber"]

        self.status_label = QLabel(status_text)
        self.status_label.setStyleSheet(
            f"font-size: 14px; font-weight: 600; color: {status_color};"
        )
        header.addWidget(self.status_label)
        root.addLayout(header)

        # Inline Optical Verification 4.0x ROI Loupe drawer (only when selected)
        self.drawer = QWidget()
        self.drawer.setVisible(selected)
        drawer_layout = QVBoxLayout(self.drawer)
        drawer_layout.setContentsMargins(0, 2, 0, 0)
        drawer_layout.setSpacing(8)

        body_row = QHBoxLayout()
        body_row.setSpacing(10)

        # Left: 4.0x ROI Loupe crop
        loupe_col = QVBoxLayout()
        loupe_col.setSpacing(3)
        self.loupe_frame = QFrame()
        self.loupe_frame.setObjectName("loupeBox")
        self.loupe_frame.setFixedSize(90, 90)
        loupe_inner = QVBoxLayout(self.loupe_frame)
        loupe_inner.setContentsMargins(1, 1, 1, 1)
        self.loupe_image = QLabel()
        self.loupe_image.setFixedSize(88, 88)
        self.loupe_image.setAlignment(Qt.AlignmentFlag.AlignCenter)
        if raw_rgb is not None:
            crop = extract_roi_loupe_rgb(
                raw_rgb,
                target.candidate.bbox,
                zoom=4.0,
                output_size=(88, 88),
            )
            self.loupe_image.setPixmap(_rgb_to_pixmap(crop))
        loupe_inner.addWidget(self.loupe_image)
        loupe_col.addWidget(self.loupe_frame)

        body_row.addLayout(loupe_col)

        # Right: Optical verification telemetry + instant triage buttons
        meta_col = QVBoxLayout()
        meta_col.setSpacing(4)

        verify_title = QLabel("Zoom Preview (4×)")
        verify_title.setStyleSheet(
            f"font-family: {MONO_FONT_FAMILY}; font-size: 12px; font-weight: 700; "
            f"letter-spacing: 0.3px; color: {COLORS['cyan_telemetry']};"
        )
        meta_col.addWidget(verify_title)

        meta_col.addStretch(1)

        action_row = QHBoxLayout()
        action_row.setSpacing(6)
        self.confirm_button = QPushButton("Confirm")
        self.confirm_button.setObjectName("confirmBtn")
        self.confirm_button.setCursor(Qt.CursorShape.PointingHandCursor)
        self.confirm_button.setEnabled(not target.is_confirmed)
        self.confirm_button.clicked.connect(
            lambda: self.confirm_clicked.emit(self.target.candidate_id)
        )

        self.dismiss_button = QPushButton("Remove")
        self.dismiss_button.setObjectName("dismissBtn")
        self.dismiss_button.setCursor(Qt.CursorShape.PointingHandCursor)
        self.dismiss_button.setEnabled(not target.is_dismissed)
        self.dismiss_button.clicked.connect(
            lambda: self.dismiss_clicked.emit(self.target.candidate_id)
        )

        action_row.addWidget(self.confirm_button, 1)
        action_row.addWidget(self.dismiss_button)
        meta_col.addLayout(action_row)

        body_row.addLayout(meta_col, 1)
        drawer_layout.addLayout(body_row)
        root.addWidget(self.drawer)

    def mousePressEvent(self, event) -> None:  # noqa: N802
        if event.button() == Qt.MouseButton.LeftButton:
            self.clicked.emit(self.target.candidate_id)
        super().mousePressEvent(event)


class TriageSidebar(QWidget):
    """Fixed 340px triage sidebar with KPI cards, queue, 4.0x loupe, and exports."""

    target_selected = Signal(str)
    target_confirmed = Signal(str)
    target_dismissed = Signal(str)
    export_frame_requested = Signal()
    export_csv_requested = Signal()

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("triageSidebar")
        self.setFixedWidth(364)

        self._targets: tuple[TriageTarget, ...] = ()
        self._raw_rgb: np.ndarray | None = None
        self._selected_id: str | None = None
        self._active_filter = "all"
        self._row_widgets: list[TargetRowWidget] = []

        self._build_ui()

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(0)

        # 1. Top 3 KPI Summary Cards
        kpi_wrap = QWidget()
        kpi_layout = QHBoxLayout(kpi_wrap)
        kpi_layout.setContentsMargins(12, 12, 12, 10)
        kpi_layout.setSpacing(8)

        self.detected_value = self._create_kpi_card(kpi_layout, "Total", COLORS["text_primary"])
        self.confirmed_value = self._create_kpi_card(kpi_layout, "Confirmed", COLORS["emerald"])
        self.review_value = self._create_kpi_card(kpi_layout, "Needs Review", COLORS["amber"])
        root.addWidget(kpi_wrap)

        # 2. Detected People header + Filter Tabs
        queue_header = QWidget()
        qh_layout = QHBoxLayout(queue_header)
        qh_layout.setContentsMargins(12, 6, 12, 4)
        title = QLabel("Detected People")
        title.setStyleSheet(
            f"font-size: 14px; font-weight: 700; letter-spacing: 0px; color: {COLORS['text_secondary']};"
        )
        qh_layout.addWidget(title)
        qh_layout.addStretch(1)
        root.addWidget(queue_header)

        tab_bar = QWidget()
        tab_bar.setStyleSheet(f"border-bottom: 1px solid {COLORS['border_hairline']};")
        tab_layout = QHBoxLayout(tab_bar)
        tab_layout.setContentsMargins(12, 0, 12, 0)
        tab_layout.setSpacing(6)

        self._filter_group = QButtonGroup(self)
        self._filter_group.setExclusive(True)
        self.tab_all = QPushButton("All")
        self.tab_review = QPushButton("Needs Review")
        self.tab_confirmed = QPushButton("Confirmed")
        for key, btn in (
            ("all", self.tab_all),
            ("review", self.tab_review),
            ("confirmed", self.tab_confirmed),
        ):
            btn.setObjectName("filterTab")
            btn.setCheckable(True)
            btn.setCursor(Qt.CursorShape.PointingHandCursor)
            btn.clicked.connect(lambda _checked=False, k=key: self._set_filter(k))
            self._filter_group.addButton(btn)
            tab_layout.addWidget(btn, 1)
        self.tab_all.setChecked(True)
        root.addWidget(tab_bar)

        # 3. Scrollable Queue Area
        self.scroll_area = QScrollArea()
        self.scroll_area.setWidgetResizable(True)
        self.scroll_area.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self._list_container = QWidget()
        self._list_layout = QVBoxLayout(self._list_container)
        self._list_layout.setContentsMargins(0, 0, 0, 0)
        self._list_layout.setSpacing(0)

        self.empty_label = QLabel(
            "No detections on current frame.\nLoad media and click Analyze."
        )
        self.empty_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.empty_label.setWordWrap(True)
        self.empty_label.setStyleSheet(
            f"color: {COLORS['text_muted']}; padding: 28px 18px; font-size: 12px;"
        )
        self._list_layout.addWidget(self.empty_label)
        self._list_layout.addStretch(1)
        self.scroll_area.setWidget(self._list_container)
        root.addWidget(self.scroll_area, 1)

        # 4. Sticky Bottom Export Footer
        footer = QWidget()
        footer.setObjectName("exportFooter")
        footer_layout = QVBoxLayout(footer)
        footer_layout.setContentsMargins(12, 10, 12, 12)
        footer_layout.setSpacing(8)

        self.export_frame_button = QPushButton("Save Image")
        self.export_frame_button.setEnabled(False)
        self.export_frame_button.setCursor(Qt.CursorShape.PointingHandCursor)
        self.export_frame_button.clicked.connect(self.export_frame_requested)

        self.export_csv_button = QPushButton("Save Report (CSV)")
        self.export_csv_button.setObjectName("exportCsvBtn")
        self.export_csv_button.setEnabled(False)
        self.export_csv_button.setCursor(Qt.CursorShape.PointingHandCursor)
        self.export_csv_button.clicked.connect(self.export_csv_requested)

        footer_layout.addWidget(self.export_frame_button)
        footer_layout.addWidget(self.export_csv_button)
        root.addWidget(footer)

    def _create_kpi_card(self, parent_layout: QHBoxLayout, label_text: str, value_color: str) -> QLabel:
        card = QFrame()
        card.setObjectName("kpiCard")
        layout = QVBoxLayout(card)
        layout.setContentsMargins(10, 8, 10, 8)
        layout.setSpacing(2)

        lbl = QLabel(label_text)
        lbl.setStyleSheet(
            f"font-family: {MONO_FONT_FAMILY}; font-size: 12px; font-weight: 700; "
            f"letter-spacing: 0.6px; color: {COLORS['text_muted']};"
        )
        val = QLabel("0")
        val.setStyleSheet(
            f"font-family: {MONO_FONT_FAMILY}; font-size: 24px; font-weight: 700; color: {value_color};"
        )
        layout.addWidget(lbl)
        layout.addWidget(val)
        parent_layout.addWidget(card, 1)
        return val

    def _set_filter(self, filter_key: str) -> None:
        self._active_filter = filter_key
        self._rebuild_rows()

    def set_export_enabled(self, *, can_export_frame: bool, can_export_csv: bool) -> None:
        self.export_frame_button.setEnabled(can_export_frame)
        self.export_csv_button.setEnabled(can_export_csv)

    def update_state(
        self,
        targets: Sequence[TriageTarget],
        *,
        raw_rgb: np.ndarray | None,
        selected_id: str | None = None,
        empty_message: str | None = None,
    ) -> None:
        self._targets = tuple(targets)
        self._raw_rgb = raw_rgb
        self._selected_id = selected_id
        if empty_message:
            self.empty_label.setText(empty_message)
        elif self._raw_rgb is None:
            self.empty_label.setText("No detections on current frame.\nLoad media and click Analyze.")
        else:
            self.empty_label.setText("No people match the active filter.")

        # Update KPIs immediately
        active = [t for t in self._targets if not t.is_dismissed]
        all_pending = [t for t in active if t.is_pending_review]
        confirmed = [t for t in active if t.is_confirmed]

        self.detected_value.setText(str(len(active)))
        self.confirmed_value.setText(str(len(confirmed)))
        self.review_value.setText(str(len(all_pending)))



        self._rebuild_rows()

    def select_target(self, candidate_id: str | None) -> None:
        if candidate_id == self._selected_id:
            return
        self._selected_id = candidate_id
        self._rebuild_rows()

    def _filtered_targets(self) -> list[TriageTarget]:
        if self._active_filter == "review":
            return [t for t in self._targets if t.is_pending_review]
        if self._active_filter == "confirmed":
            return [t for t in self._targets if t.is_confirmed]
        # In "All", show active targets sorted by conf desc first, then dismissed targets at bottom
        active = [t for t in self._targets if not t.is_dismissed]
        dismissed = [t for t in self._targets if t.is_dismissed]
        return active + dismissed

    def _rebuild_rows(self) -> None:
        for widget in self._row_widgets:
            self._list_layout.removeWidget(widget)
            widget.deleteLater()
        self._row_widgets.clear()

        filtered = self._filtered_targets()
        self.empty_label.setVisible(len(filtered) == 0)

        insert_pos = 0
        selected_widget: TargetRowWidget | None = None
        for target in filtered:
            is_selected = target.candidate_id == self._selected_id
            row = TargetRowWidget(target, self._raw_rgb, selected=is_selected)
            row.clicked.connect(self._on_row_clicked)
            row.confirm_clicked.connect(self.target_confirmed)
            row.dismiss_clicked.connect(self.target_dismissed)
            self._list_layout.insertWidget(insert_pos, row)
            self._row_widgets.append(row)
            if is_selected:
                selected_widget = row
            insert_pos += 1

        if selected_widget is not None:
            self.scroll_area.ensureWidgetVisible(selected_widget, 10, 24)

    def _on_row_clicked(self, candidate_id: str) -> None:
        self._selected_id = candidate_id
        self._rebuild_rows()
        self.target_selected.emit(candidate_id)

    @property
    def row_widgets(self) -> list[TargetRowWidget]:
        return list(self._row_widgets)
