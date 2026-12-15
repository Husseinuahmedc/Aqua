"""AquaRescue 2.0 single-screen Search-and-Rescue workstation."""

from pathlib import Path
from dataclasses import replace
from typing import Literal

import cv2
import numpy as np
from numpy.typing import NDArray
from PySide6.QtCore import QSize, Qt, QTimer, Signal
from PySide6.QtGui import QAction, QColor, QKeySequence
from PySide6.QtWidgets import (
    QButtonGroup, QSlider, QToolButton, QFileDialog,
    QFrame,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)

from app.components.file_dialogs import choose_save_path
from app.components.optical_canvas import OpticalCanvasWidget, _rgb_to_qpixmap
from core.preprocessing.flood import FILTERS, enhance
from PySide6.QtGui import QIcon
from app.components.sar_models import (
    STANDARD_FLOOD_PROFILE,
    DetectionProfile,
    TriageTarget,
    build_triage_targets,
    build_triage_targets_from_tracked,
)
from app.components.target_timeline import SmartTargetTimeline
from app.components.triage_sidebar import TriageSidebar
from app.exporting import export_sar_coordinates_csv
from app.theme import COLORS, MONO_FONT_FAMILY, create_sar_app_icon
from app.workers import (
    ImageTaskWorker,
    LoadImageTask,
    LoadedImageOutput,
    RescueOutput,
    RescueTask,
    RescueVideoAnalysisWorker,
    RescueVideoProgress,
    VideoPlaybackWorker,
)
from core.preprocessing.image_io import save_image
from core.rescue.candidates import CandidateReviewStatus
from core.rescue.pipeline import RescueAnalysis
from core.rescue.visualization import draw_tactical_reticles_rgb
from core.rescue.yolo_detector import (
    ModelIntegrityReport,
    active_compute_label,
    verify_model_sha256,
)
from core.video.reader import VideoCaptureReader, VideoFrame, VideoInfo

IMAGE_FILTER = "Images (*.jpg *.jpeg *.png *.webp *.bmp);;All files (*)"
VIDEO_FILTER = "Videos (*.mp4 *.avi *.mov *.mkv);;All files (*)"


def _format_mm_ss(seconds: float | None) -> str:
    if seconds is None or seconds < 0:
        return "00:00"
    total = int(round(seconds))
    mins, secs = divmod(total, 60)
    return f"{mins:02d}:{secs:02d}"


class AquaRescueWindow(QMainWindow):
    """Single-screen AquaRescue desktop workstation for flood & UAV victim triage."""

    status_changed = Signal(str)

    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle("AquaRescue 2.4")
        self.setWindowIcon(create_sar_app_icon())
        self.setMinimumSize(1100, 660)
        self.resize(1280, 760)

        self.input_mode: Literal["none", "image", "video"] = "none"
        self.source_path: Path | None = None
        self.source_bgr: NDArray[np.uint8] | None = None
        self.source_rgb: NDArray[np.uint8] | None = None
        self.video_info: VideoInfo | None = None
        self.current_frame_index: int = 0
        self.current_timestamp_ms: float | None = None

        self._active_profile: DetectionProfile = STANDARD_FLOOD_PROFILE
        self._result_filter = None
        self._analysis: RescueAnalysis | None = None
        self._targets: tuple[TriageTarget, ...] = ()
        self._video_targets_by_frame: dict[int, tuple[TriageTarget, ...]] = {}
        self._video_frame_timestamps: dict[int, float | None] = {}
        self._video_analysis_complete = False
        self._selected_id: str | None = None
        self._last_latency_ms: float | None = None

        self._image_worker: ImageTaskWorker | None = None
        self._video_worker: RescueVideoAnalysisWorker | None = None
        self._playback_worker: VideoPlaybackWorker | None = None
        self._seek_reader: VideoCaptureReader | None = None
        self._playing = False
        self._input_revision = 0
        self._active_task_revision: int | None = None

        self._model_integrity: ModelIntegrityReport = verify_model_sha256()

        self._poll_timer = QTimer(self)
        self._poll_timer.setInterval(80)
        self._poll_timer.timeout.connect(self._poll_video_progress)
        self._live_timeline_markers: dict[int, str] = {}

        self._build_ui()
        self._refresh_telemetry_pill()
        self._refresh_metadata_strip()
        self._sync_controls()

        open_action = QAction("Open File", self)
        open_action.setShortcut(QKeySequence.StandardKey.Open)
        open_action.triggered.connect(self.open_image_dialog)
        self.addAction(open_action)

    def _build_ui(self) -> None:
        central = QWidget(self)
        root = QVBoxLayout(central)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(0)

        root.addWidget(self._build_command_bar())

        # Main horizontal body: Left Optical Viewport (~70%+) | Right 340px Sidebar
        body = QWidget()
        body_layout = QHBoxLayout(body)
        body_layout.setContentsMargins(0, 0, 0, 0)
        body_layout.setSpacing(0)

        viewport_panel = QWidget()
        viewport_panel.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        vp_layout = QVBoxLayout(viewport_panel)
        vp_layout.setContentsMargins(0, 0, 0, 0)
        vp_layout.setSpacing(0)

        self.info_strip = self._build_metadata_strip()
        vp_layout.addWidget(self.info_strip)

        self.canvas = OpticalCanvasWidget()
        self.canvas.target_selected.connect(self._on_canvas_target_selected)
        self.canvas.zoom_changed.connect(self._on_canvas_zoom_changed)
        self.canvas.file_dropped.connect(self._on_file_dropped)
        vp_layout.addWidget(self.canvas, 1)

        self.filters = self._build_filters()
        vp_layout.addWidget(self.filters)
        self.tools_bar = self._build_bottom_bar()
        vp_layout.addWidget(self.tools_bar)
        self.welcome = QWidget(self.canvas)
        hero = QVBoxLayout(self.welcome)
        hero.setContentsMargins(72, 46, 72, 52)
        hero.setSpacing(18)
        hero.setAlignment(Qt.AlignmentFlag.AlignCenter)
        logo = QLabel()
        logo.setPixmap(create_sar_app_icon(76).pixmap(76,76))
        heading = QLabel("Review flood footage")
        heading.setStyleSheet("font: 600 30px 'Segoe UI'; color:#F1F7FA")
        hint = QLabel("Drop a photo or video here to inspect the scene and find people.")
        hint.setStyleSheet("font: 16px 'Segoe UI'; color:#ADBFCC")
        self.welcome.setObjectName("welcome")
        self.choose_file = QPushButton("Open image or video")
        self.choose_file.setObjectName("primaryAction")
        self.choose_file.setMinimumSize(220,46)
        self.choose_file.clicked.connect(self.open_image_dialog)
        self.choose_file.setCursor(Qt.CursorShape.PointingHandCursor)
        for item in (logo, heading, hint, self.choose_file):
            hero.addWidget(item,0,Qt.AlignmentFlag.AlignCenter)
        landing = QVBoxLayout(self.canvas)
        landing.addWidget(self.welcome,0,Qt.AlignmentFlag.AlignCenter)

        self.sidebar = TriageSidebar()
        self.sidebar.target_selected.connect(self._on_sidebar_target_selected)
        self.sidebar.target_confirmed.connect(
            lambda cid: self._set_target_status(cid, "confirmed")
        )
        self.sidebar.target_dismissed.connect(
            lambda cid: self._set_target_status(cid, "false_alarm")
        )
        self.sidebar.export_frame_requested.connect(self.export_annotated_frame)
        self.sidebar.export_csv_requested.connect(self.export_sar_csv)

        body_layout.addWidget(viewport_panel, 1)
        body_layout.addWidget(self.sidebar)
        root.addWidget(body, 1)
        self.setCentralWidget(central)

    def _build_command_bar(self) -> QWidget:
        bar = QWidget()
        bar.setObjectName("topCommandBar")
        bar.setFixedHeight(62)

        layout = QHBoxLayout(bar)
        layout.setContentsMargins(14, 0, 14, 0)
        layout.setSpacing(10)

        # Left Brand Identity
        brand_wrap = QHBoxLayout()
        brand_wrap.setSpacing(8)
        icon_label = QLabel()
        icon_label.setPixmap(create_sar_app_icon(24).pixmap(24, 24))
        icon_label.setFixedSize(24, 24)

        title_label = QLabel("AquaRescue")
        title_label.setObjectName("brandTitle")
        title_label.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)

        brand_wrap.addWidget(icon_label, 0, Qt.AlignmentFlag.AlignVCenter)
        brand_wrap.addWidget(title_label, 0, Qt.AlignmentFlag.AlignVCenter)
        layout.addLayout(brand_wrap)

        layout.addStretch(1)

        # Center Action Cluster
        center_wrap = QHBoxLayout()
        center_wrap.setSpacing(6)

        self.open_image_button = QPushButton("Open File")
        self.open_image_button.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)
        self.open_image_button.setCursor(Qt.CursorShape.PointingHandCursor)
        self.open_image_button.setToolTip("Choose an image or video (Ctrl+O)")
        self.open_image_button.clicked.connect(self.open_image_dialog)

        self.analyze_button = QPushButton("Analyze")
        self.analyze_button.setObjectName("primaryAction")
        self.analyze_button.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)
        self.analyze_button.setMinimumWidth(125)
        self.analyze_button.setCursor(Qt.CursorShape.PointingHandCursor)
        self.analyze_button.setToolTip("Find people in the original image or video")
        self.analyze_button.clicked.connect(self.run_analysis)

        self.cancel_button = QPushButton("Cancel")
        self.cancel_button.setObjectName("cancelAction")
        self.cancel_button.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)
        self.cancel_button.setMinimumWidth(125)
        self.cancel_button.setCursor(Qt.CursorShape.PointingHandCursor)
        self.cancel_button.setVisible(False)
        self.cancel_button.clicked.connect(self.cancel_analysis)

        center_wrap.addWidget(self.open_image_button)
        self.compare_models = QPushButton("Compare models")
        self.compare_models.clicked.connect(self._compare_models)
        center_wrap.addWidget(self.compare_models)
        center_wrap.addWidget(self.analyze_button)
        center_wrap.addWidget(self.cancel_button)


        # Right Telemetry Pill
        self.telemetry_pill = QFrame()
        self.telemetry_pill.setObjectName("telemetryPill")
        self.telemetry_pill.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)
        pill_layout = QHBoxLayout(self.telemetry_pill)
        pill_layout.setContentsMargins(10, 5, 10, 5)
        pill_layout.setSpacing(7)

        self.telemetry_dot = QFrame()
        self.telemetry_dot.setFixedSize(8, 8)
        self.telemetry_label = QLabel("V2 · Verified")
        self.telemetry_label.setStyleSheet(
            f"font-family: {MONO_FONT_FAMILY}; font-size: 11px; font-weight: 600; "
            f"color: {COLORS['text_primary']};"
        )
        pill_layout.addWidget(self.telemetry_dot)
        pill_layout.addWidget(self.telemetry_label)
        self.telemetry_label.setStyleSheet('color:#22554f;font-size:12px')
        layout.addWidget(self.telemetry_pill)
        layout.addLayout(center_wrap)

        return bar

    def _build_metadata_strip(self) -> QWidget:
        strip = QWidget()
        strip.setObjectName("metadataStrip")
        strip.setFixedHeight(34)

        layout = QHBoxLayout(strip)
        layout.setContentsMargins(14, 0, 14, 0)
        layout.setSpacing(10)

        self.feed_info_label = QLabel("")
        self.feed_info_label.setStyleSheet(
            f"font-family: {MONO_FONT_FAMILY}; font-size: 11px; color: {COLORS['text_secondary']};"
        )
        layout.addWidget(self.feed_info_label)
        self.filter_status = QLabel()
        self.filter_status.setStyleSheet("font:600 13px 'Segoe UI';color:#7ae8d3")
        layout.addWidget(self.filter_status)
        layout.addStretch(1)

        self.progress_label = QLabel("")
        self.progress_label.setVisible(False)
        self.progress_label.setStyleSheet(
            f"font-family: {MONO_FONT_FAMILY}; font-size: 11px; font-weight: 700; "
            f"color: {COLORS['teal_hover']};"
        )
        self.progress_label.setStyleSheet('color:#154741;font-size:12px')
        self.telemetry_pill.layout().addWidget(self.progress_label)

        return strip

    def _build_filters(self):
        panel = QFrame()
        panel.setObjectName("filmstrip")
        row = QHBoxLayout(panel)
        row.setContentsMargins(14, 8, 14, 8)
        row.setSpacing(4)
        self.effects = QButtonGroup(panel)
        self.presets = {}
        for key, (label, hint) in FILTERS.items():
            btn = QToolButton()
            btn.setText(label)
            btn.setToolTip(hint)
            btn.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextUnderIcon)
            btn.setIconSize(QSize(82, 40))
            btn.setCheckable(True)
            btn.setFixedHeight(75)
            btn.setMinimumWidth(74)
            btn.setMaximumWidth(96)
            btn.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Fixed)
            btn.setCursor(Qt.CursorShape.PointingHandCursor)
            self.effects.addButton(btn)
            self.presets[key] = btn
            row.addWidget(btn)
            btn.clicked.connect(lambda checked=False, k=key: self._change_filter(k))
        self.presets["none"].setChecked(True)
        row.addSpacing(8)
        controls = QVBoxLayout()
        self.level = QLabel("Filter strength")
        self.why = QLabel()
        self.why.setStyleSheet("color:#9bb3c5;font-size:11px")
        self.why.setWordWrap(True)
        self.why.setMinimumWidth(105)
        self.strength = QSlider(Qt.Orientation.Horizontal)
        self.strength.setRange(0, 100)
        self.strength.setValue(75)
        self.strength.setMinimumWidth(110)
        self.strength.setEnabled(False)
        self.strength.setTracking(False)
        self.strength.sliderMoved.connect(lambda v: self.level.setText(f"Strength   {v}%"))
        self.strength.valueChanged.connect(lambda _: self._change_filter(self.canvas.filter_key))
        controls.addWidget(self.level)
        controls.addWidget(self.strength)
        controls.addWidget(self.why)
        row.addLayout(controls, 1)
        self.impact_button = QPushButton("Before / after")
        self.impact_button.setStyleSheet("QPushButton {background:#105a55; color:#edfffb; border-radius:8px; padding:4px 10px;} QPushButton:hover {background:#11786e;} QPushButton:disabled {background:#263a46;color:#a3b4c0;}")
        self.impact_button.setToolTip("Run V2 twice on this frame and compare matched detections.")
        self.impact_button.setMinimumHeight(38)
        self.impact_button.setCursor(Qt.CursorShape.PointingHandCursor)
        self.impact_button.clicked.connect(self._impact)
        row.addWidget(self.impact_button)
        return panel

    def _change_filter(self, key):
        self.compare_raw_button.setChecked(False)
        value = self.strength.value()
        self.strength.setEnabled(key != "none")
        self.level.setText(f"Strength   {value}%" if key != "none" else "Filter strength")
        self.canvas.set_filter(key, value)
        self._sync_controls()

    def _settings(self):
        key = self.canvas.filter_key
        return (key, self.strength.value()) if key != "none" and self.strength.value() else ("none", 0)

    def _filter_label(self):
        key, level = self._settings()
        return f"{FILTERS[key][0]} {level}%" if level else "Natural"

    def _impact(self):
        if self._playing:
            self.toggle_playback()
        from app.components.filter_impact import FilterDialog
        dialog = FilterDialog(self.source_rgb, *self._settings(), self)
        dialog.exec()
        dialog.deleteLater()

    def _set_previews(self):
        self.presets["none"].setChecked(True)
        self._change_filter("none")
        self.strength.setValue(75)
        h, w = self.source_rgb.shape[:2]
        ratio = max(164/w, 80/h)
        thumb = cv2.resize(self.source_rgb, (max(164, round(w*ratio)), max(80, round(h*ratio))), interpolation=cv2.INTER_AREA)
        y, x = (thumb.shape[0]-80)//2, (thumb.shape[1]-164)//2
        for key, button in self.presets.items():
            img = enhance(thumb[y:y+80,x:x+164], key)
            button.setIcon(QIcon(_rgb_to_qpixmap(img)))

    def _build_bottom_bar(self) -> QWidget:
        bar = QWidget()
        bar.setObjectName("bottomControlBar")
        bar.setFixedHeight(46)

        layout = QHBoxLayout(bar)
        layout.setContentsMargins(12, 0, 12, 0)
        layout.setSpacing(8)

        self.compare_raw_button = QPushButton("Show Original")
        self.compare_raw_button.setCheckable(True)
        self.compare_raw_button.setCursor(Qt.CursorShape.PointingHandCursor)
        self.compare_raw_button.setToolTip("Hide all overlays to inspect raw water pixels.")
        self.compare_raw_button.toggled.connect(self._on_compare_raw_toggled)

        layout.addWidget(self.compare_raw_button)
        layout.addWidget(self._v_divider())

        # Video Playback & Smart Target Timeline
        self.play_pause_button = QPushButton("Play")
        self.play_pause_button.setFixedWidth(66)
        self.play_pause_button.setCursor(Qt.CursorShape.PointingHandCursor)
        self.play_pause_button.setToolTip("Play / Pause video")
        self.play_pause_button.clicked.connect(self.toggle_playback)

        self.timeline = SmartTargetTimeline()
        self.timeline.seek_requested.connect(self._on_timeline_seek)

        self.timestamp_label = QLabel("00:00 / 00:00")
        self.timestamp_label.setStyleSheet(
            f"font-family: {MONO_FONT_FAMILY}; font-size: 11px; color: {COLORS['text_secondary']};"
        )

        self.next_target_button = QPushButton("Next Person →")
        self.next_target_button.setCursor(Qt.CursorShape.PointingHandCursor)
        self.next_target_button.setToolTip("Jump directly to the next frame containing detections.")
        self.next_target_button.clicked.connect(self.jump_to_next_target)

        layout.addWidget(self.play_pause_button)
        layout.addWidget(self.timeline, 1)
        layout.addWidget(self.timestamp_label)
        layout.addWidget(self.next_target_button)
        self.video_separator = self._v_divider()
        layout.addWidget(self.video_separator)
        layout.addStretch()

        # Zoom Controls
        self.zoom_out_button = QPushButton("−")
        self.zoom_out_button.setFixedWidth(30)
        self.zoom_out_button.setCursor(Qt.CursorShape.PointingHandCursor)
        self.zoom_out_button.clicked.connect(self.canvas.zoom_out)

        self.zoom_pct_button = QPushButton("100%")
        self.zoom_pct_button.setFixedWidth(54)
        self.zoom_pct_button.setCursor(Qt.CursorShape.PointingHandCursor)
        self.zoom_pct_button.setStyleSheet(
            f"font-family: {MONO_FONT_FAMILY}; font-size: 11px; padding: 4px 6px;"
        )
        self.zoom_pct_button.setToolTip("Reset zoom to 100%")
        self.zoom_pct_button.clicked.connect(self.canvas.set_zoom_100)

        self.zoom_in_button = QPushButton("+")
        self.zoom_in_button.setFixedWidth(30)
        self.zoom_in_button.setCursor(Qt.CursorShape.PointingHandCursor)
        self.zoom_in_button.clicked.connect(self.canvas.zoom_in)

        self.zoom_fit_button = QPushButton("Fit")
        self.zoom_fit_button.setFixedWidth(44)
        self.zoom_fit_button.setCursor(Qt.CursorShape.PointingHandCursor)
        self.zoom_fit_button.clicked.connect(self.canvas.fit_to_view)

        layout.addWidget(self.zoom_out_button)
        layout.addWidget(self.zoom_pct_button)
        layout.addWidget(self.zoom_in_button)
        layout.addWidget(self.zoom_fit_button)
        return bar

    @staticmethod
    def _v_divider() -> QFrame:
        line = QFrame()
        line.setFrameShape(QFrame.Shape.VLine)
        line.setFixedWidth(1)
        line.setFixedHeight(22)
        line.setStyleSheet(f"background-color: {COLORS['border_hairline']}; border: none;")
        return line

    # ------------------------------------------------------------------
    # Telemetry, Metadata & Control Synchronization
    # ------------------------------------------------------------------

    def _refresh_telemetry_pill(self) -> None:
        latency_str = f"V2 · {self._last_latency_ms:.0f} ms" if self._last_latency_ms is not None else "V2 · Verified"
        self.telemetry_label.setText(latency_str if self._model_integrity.verified else "Model Error")

        report = self._model_integrity
        dot_color = COLORS["emerald"] if report.verified else COLORS["danger"]
        self.telemetry_dot.setStyleSheet(
            f"background-color: {dot_color}; border-radius: 4px;"
        )
        if report.verified:
            tooltip = (
                f"Person detection\n"
                f"SHA-256 Verified: {report.actual_digest}\n"
                f"Compute: {active_compute_label()}\n"
                f"Weights: {report.model_path}"
            )
        else:
            tooltip = (
                f"Model Integrity Warning: {report.error or 'SHA-256 verification failed'}\n"
                f"Weights: {report.model_path}"
            )
        self.telemetry_pill.setToolTip(tooltip)

    def _refresh_metadata_strip(self) -> None:
        if self.source_path is None or self.source_rgb is None:
            self.feed_info_label.setText("")
        else:
            h, w = self.source_rgb.shape[:2]
            self.feed_info_label.setText(f"{self.feed_info_label.fontMetrics().elidedText(self.source_path.name, Qt.TextElideMode.ElideMiddle, 420)}  ·  {w}×{h} px")


    def _is_analyzing(self) -> bool:
        img_busy = self._image_worker is not None
        vid_busy = self._video_worker is not None
        return img_busy or vid_busy

    def _sync_controls(self) -> None:
        analyzing_img = self._image_worker is not None
        analyzing_vid = self._video_worker is not None
        busy = analyzing_img or analyzing_vid
        has_media = self.source_rgb is not None and self.source_path is not None
        is_video = self.input_mode == "video" and self.video_info is not None

        stale = self._result_filter is not None and self._result_filter != self._settings()
        self.filters.setEnabled(not busy)
        self.why.setText({"none":"Preview a correction","shadow":"Lift dark areas","contrast":"Reveal local detail","reflection":"Dim bright water","noise":"Smooth grain","sharpness":"Sharpen soft edges"}[self.canvas.filter_key])
        self.impact_button.setEnabled(has_media and not busy and bool(self._settings()[1]))
        self.strength.setVisible(self.canvas.filter_key != "none")
        key = self.canvas.filter_key
        if key == "none":
            self.level.setText("Select a filter")
        self.filter_status.setText(("Preview • Analyze again   /   " if stale else "Model input   /   ") + self._filter_label())
        self.filter_status.setStyleSheet("font-weight:600;color:" + ("#ffc566" if stale else "#66dfca"))
        self.canvas.hide_stale = stale
        self.canvas.update()
        self.welcome.setVisible(not has_media)
        self.choose_file.setEnabled(not busy)
        self.choose_file.setText("Opening…" if busy else "Open image or video")
        for widget in (self.tools_bar, self.info_strip, self.open_image_button):
            widget.setVisible(has_media)
        self.sidebar.setVisible(has_media and not stale and (self._analysis is not None or self._video_analysis_complete or bool(self._targets)))
        self.open_image_button.setEnabled(not busy)

        running = analyzing_vid or (analyzing_img and has_media and self._loading_analysis)
        self.analyze_button.setVisible(has_media and not running)
        self.analyze_button.setEnabled(not busy and has_media and self._model_integrity.verified)
        self.cancel_button.setVisible(running)
        self.cancel_button.setEnabled(running)
        for widget in (self.play_pause_button, self.timeline, self.timestamp_label, self.next_target_button, self.video_separator):
            widget.setVisible(is_video)
        self.compare_raw_button.setEnabled(has_media)
        self.filters.setVisible(has_media)
        self.compare_models.setVisible(has_media)
        self.compare_models.setEnabled(not busy)
        self.zoom_out_button.setEnabled(has_media)
        self.zoom_pct_button.setEnabled(has_media)
        self.zoom_in_button.setEnabled(has_media)
        self.zoom_fit_button.setEnabled(has_media)

        self.play_pause_button.setEnabled(not busy and is_video)
        self.play_pause_button.setText("Pause" if self._playing else "Play")
        self.timeline.setEnabled(not busy and is_video and (self.video_info.frame_count or 0) > 1)
        has_video_targets = bool(self._frames_with_active_targets())
        self.next_target_button.setEnabled(not busy and is_video and has_video_targets)

        has_any_targets = self._has_exportable_targets()
        self.sidebar.set_export_enabled(
            can_export_frame=has_media and not busy,
            can_export_csv=has_media and not busy and has_any_targets,
        )

    def _has_exportable_targets(self) -> bool:
        if self.input_mode == "video":
            return any(
                not t.is_dismissed
                for frame_targets in self._video_targets_by_frame.values()
                for t in frame_targets
            )
        return any(not t.is_dismissed for t in self._targets)

    # ------------------------------------------------------------------
    # Profile Selection & View Toggles
    # ------------------------------------------------------------------

    def _on_compare_raw_toggled(self, checked: bool) -> None:
        self.canvas.set_compare_raw(checked)
        self.compare_raw_button.setText("Back to review" if checked else "Show Original")
        self._refresh_metadata_strip()

    def _on_canvas_zoom_changed(self, zoom_pct: int) -> None:
        self.zoom_pct_button.setText(f"{zoom_pct}%")

    # ------------------------------------------------------------------
    # Media Loading (Image & Video)
    # ------------------------------------------------------------------

    def open_image_dialog(self) -> None:
        if self._is_analyzing():
            return
        start_dir = str(self.source_path.parent) if self.source_path else str(Path.home())
        path, _ = QFileDialog.getOpenFileName(
            self,
            "Open image or video",
            start_dir,
            "Images and videos (*.jpg *.jpeg *.png *.webp *.bmp *.mp4 *.avi *.mov *.mkv)",
        )
        if path:
            self._on_file_dropped(Path(path))

    def _on_file_dropped(self, path: Path) -> None:
        if self._is_analyzing():
            return
        if path.suffix.lower() in {".mp4", ".avi", ".mov", ".mkv"}:
            self.open_video(path)
        else:
            self.open_image(path)

    def _reset_media_state(self) -> None:
        self._stop_playback_worker()
        self._close_seek_reader()
        self._analysis = None
        self._result_filter = None
        self._targets = ()
        self._video_targets_by_frame = {}
        self._video_frame_timestamps = {}
        self._live_timeline_markers = {}
        self._video_analysis_complete = False
        self._selected_id = None
        self._last_latency_ms = None
        self.current_frame_index = 0
        self.current_timestamp_ms = None
        self.timeline.clear()
        self.timestamp_label.setText("00:00 / 00:00")
        self.progress_label.setVisible(False)
        self._refresh_telemetry_pill()

    def open_image(self, path: Path) -> None:
        if self._is_analyzing():
            return
        self._input_revision += 1
        self._active_task_revision = self._input_revision
        self._reset_media_state()
        self._start_image_worker(LoadImageTask(path), self._on_image_loaded)

    def _on_image_loaded(self, output: LoadedImageOutput) -> None:
        if self._active_task_revision != self._input_revision:
            return
        self.input_mode = "image"
        self.source_path = output.path
        self.video_info = None
        self.source_bgr = output.image_bgr
        self.source_rgb = cv2.cvtColor(output.image_bgr, cv2.COLOR_BGR2RGB)
        self._set_previews()
        self.canvas.set_frame(self.source_rgb, targets=(), selected_id=None, reset_view=True)
        self.sidebar.update_state(
            (),
            raw_rgb=self.source_rgb,
            selected_id=None,
            empty_message="Image loaded. Click Analyze to detect people.",
        )
        self._refresh_metadata_strip()
        self._sync_controls()
        self.status_changed.emit(f"Loaded image {output.path.name}")

    def open_video(self, path: Path) -> None:
        if self._is_analyzing():
            return
        self._input_revision += 1
        self._active_task_revision = self._input_revision
        self._reset_media_state()
        try:
            with VideoCaptureReader(path) as reader:
                info = reader.info
                first = reader.read_next()
        except Exception as exc:
            self._on_error(str(exc))
            return
        if first is None:
            self._on_error(f"Video '{path}' contains no decodable frames.")
            return

        self.input_mode = "video"
        self.source_path = path
        self.video_info = info
        self.current_frame_index = first.index
        self.current_timestamp_ms = first.timestamp_ms
        self.source_bgr = first.image_bgr.copy()
        self.source_rgb = cv2.cvtColor(self.source_bgr, cv2.COLOR_BGR2RGB)

        total_frames = info.frame_count or 1
        self.timeline.set_video_state(frame_count=total_frames, current_frame=0, markers={})
        self._update_timestamp_label()
        self._set_previews()
        self.canvas.set_frame(self.source_rgb, targets=(), selected_id=None, reset_view=True)
        self.sidebar.update_state(
            (),
            raw_rgb=self.source_rgb,
            selected_id=None,
            empty_message="Video ready. Click Analyze to scan all frames.",
        )
        self._refresh_metadata_strip()
        self._sync_controls()
        self.status_changed.emit(f"Loaded video {path.name}")

    # ------------------------------------------------------------------
    # Detection Analysis (Image & Video)
    # ------------------------------------------------------------------

    def _start_image_worker(self, task: LoadImageTask | RescueTask, handler) -> None:
        if self._is_analyzing():
            return
        worker = ImageTaskWorker(task, self)
        self._loading_analysis = isinstance(task, RescueTask)
        self._image_worker = worker
        worker.result_ready.connect(handler)
        worker.error_occurred.connect(self._on_error)
        worker.finished.connect(self._on_image_worker_finished)
        self._sync_controls()
        worker.start()

    def _on_image_worker_finished(self) -> None:
        worker = self.sender()
        if worker is self._image_worker:
            self._image_worker = None
            worker.deleteLater()
        self.progress_label.setVisible(False)
        self._sync_controls()

    def _compare_models(self):
        if self.source_rgb is None or self._is_analyzing():
            return
        from app.components.comparison import ComparisonDialog
        if self._playing:
            self.toggle_playback()
        source = self.source_path.name
        if self.input_mode == "video":
            source = f"Frame {self.current_frame_index+1}   /   {source}"
        frame = enhance(self.source_rgb, *self._settings())
        dialog = ComparisonDialog(frame, source, self, self._filter_label())
        dialog.exec()
        dialog.deleteLater()

    def run_analysis(self) -> None:
        """Execute calibrated YOLO11n inference on the loaded image or video."""
        if self.source_bgr is None or self.source_path is None or self._is_analyzing():
            return
        self.compare_raw_button.setChecked(False)
        key, strength = self._settings()
        config = replace(self._active_profile.to_rescue_config(), flood_filter=key, filter_strength=strength)
        if self.input_mode == "video":
            self._start_video_analysis(config)
            return
        self._active_task_revision = self._input_revision
        self.progress_label.setText("ANALYZING…")
        self.progress_label.setVisible(True)
        task = RescueTask(
            image_bgr=self.source_bgr.copy(),
            image_id=self.source_path.name,
            use_water_context=False,
            config=config,
        )
        self._start_image_worker(task, self._on_image_analysis_ready)

    def _on_image_analysis_ready(self, output: RescueOutput) -> None:
        if self._active_task_revision != self._input_revision:
            return
        self._result_filter = self._settings()
        self._analysis = output.analysis
        self._last_latency_ms = output.analysis.processing_time_ms
        self._targets = build_triage_targets(output.analysis.candidates)
        self._selected_id = self._default_selection_for(self._targets)
        self.canvas.set_targets(self._targets, selected_id=self._selected_id)
        self.sidebar.update_state(
            self._targets,
            raw_rgb=self.source_rgb,
            selected_id=self._selected_id,
            empty_message="No people detected at current threshold.",
        )
        self._refresh_telemetry_pill()
        self._sync_controls()
        self.status_changed.emit(
            f"Analysis complete in {output.analysis.processing_time_ms:.1f} ms · "
            f"{len(self._targets)} target(s)"
        )

    def _start_video_analysis(self, config) -> None:
        if self.source_path is None or self.video_info is None:
            return
        self._stop_playback_worker()
        self._close_seek_reader()
        self._active_task_revision = self._input_revision
        self._result_filter = self._settings()
        self._video_targets_by_frame = {}
        self._video_frame_timestamps = {}
        self._live_timeline_markers = {}
        self._video_analysis_complete = False
        self._targets = ()
        self._selected_id = None

        total = self.video_info.frame_count or 0
        self.progress_label.setText(f"SCANNING 0/{total}" if total else "SCANNING…")
        self.progress_label.setVisible(True)

        worker = RescueVideoAnalysisWorker(
            self.source_path,
            config,
            use_water_context=False,
            parent=self,
        )
        self._video_worker = worker
        worker.completed.connect(self._on_video_completed)
        worker.cancelled.connect(self._on_video_cancelled)
        worker.error_occurred.connect(self._on_error)
        worker.finished.connect(self._on_video_worker_finished)
        self._sync_controls()
        self._poll_timer.start()
        worker.start()

    def cancel_analysis(self) -> None:
        if self._image_worker is not None and self._loading_analysis:
            # In-flight inference finishes in its thread. Ignore its result.
            self._active_task_revision = -1
            self.cancel_button.setEnabled(False)
            self.progress_label.setText("Cancelling…")
            return
        if self._video_worker is not None:
            self._video_worker.cancel()
            self.cancel_button.setEnabled(False)
            self.progress_label.setText("CANCELLING…")

    def _poll_video_progress(self) -> None:
        if self._video_worker is None:
            return
        progress = self._video_worker.take_latest_progress()
        if progress is not None:
            self._update_live_video_progress(progress)

    def _update_live_video_progress(self, progress: RescueVideoProgress) -> None:
        total = self.video_info.frame_count if self.video_info else None
        if total:
            self.progress_label.setText(f"SCANNING {progress.frame_index + 1}/{total}")
        else:
            self.progress_label.setText(f"SCANNING FRAME {progress.frame_index + 1}")
        if progress.tracked_candidates:
            has_high = any(
                (t.candidate.detection_confidence or 0.0) >= 0.50
                for t in progress.tracked_candidates
            )
            self._live_timeline_markers[progress.frame_index] = "high" if has_high else "review"
            self.timeline.set_markers(self._live_timeline_markers)

    def _apply_video_payload(self, payload: dict[str, object]) -> None:
        if self._active_task_revision != self._input_revision:
            return
        frame_rows = list(payload.get("frames", []))
        raw_tracked = payload.get("tracked_by_frame", {})
        tracked_by_frame = dict(raw_tracked) if isinstance(raw_tracked, dict) else {}

        self._video_frame_timestamps = {}
        latencies: list[float] = []
        for row in frame_rows:
            if isinstance(row, dict):
                f_idx = int(row.get("frame_index", 0))
                ts = row.get("timestamp_ms")
                self._video_frame_timestamps[f_idx] = float(ts) if isinstance(ts, (int, float)) else None
                proc = row.get("processing_time_ms")
                if isinstance(proc, (int, float)):
                    latencies.append(float(proc))

        self._video_targets_by_frame = {}
        for f_idx, tracked_tuple in tracked_by_frame.items():
            ts_ms = self._video_frame_timestamps.get(f_idx)
            self._video_targets_by_frame[f_idx] = build_triage_targets_from_tracked(
                tracked_tuple,
                frame_index=f_idx,
                timestamp_ms=ts_ms,
            )

        if latencies:
            self._last_latency_ms = sum(latencies) / len(latencies)
        self._video_analysis_complete = True
        self._refresh_timeline_markers()
        self._refresh_telemetry_pill()

        # Jump immediately to the first frame with detections if current frame has none
        active_frames = self._frames_with_active_targets()
        if active_frames and not self._video_targets_by_frame.get(self.current_frame_index):
            self._seek_paused_frame(active_frames[0])
        else:
            self._sync_frame_targets()

    def _on_video_completed(self, payload: dict[str, object]) -> None:
        self._poll_video_progress()
        self._apply_video_payload(payload)
        self.progress_label.setVisible(False)
        self.status_changed.emit(
            f"Video analysis complete · {len(self._frames_with_active_targets())} frame(s) with detections"
        )

    def _on_video_cancelled(self, payload: dict[str, object]) -> None:
        self._poll_video_progress()
        self._apply_video_payload(payload)
        self.progress_label.setVisible(False)
        self.status_changed.emit("Video analysis cancelled · partial results retained")

    def _on_video_worker_finished(self) -> None:
        self._poll_video_progress()
        self._poll_timer.stop()
        worker = self.sender()
        if worker is self._video_worker:
            self._video_worker = None
            worker.deleteLater()
        self.progress_label.setVisible(False)
        self._sync_controls()

    # ------------------------------------------------------------------
    # Video Playback, Scrubbing & Smart Target Navigation
    # ------------------------------------------------------------------

    def toggle_playback(self) -> None:
        if self.input_mode != "video" or self.source_path is None or self._is_analyzing():
            return
        if self._playing:
            self._playing = False
            if self._playback_worker is not None:
                self._playback_worker.pause()
            self._sync_controls()
            return

        self._close_seek_reader()
        self._playing = True
        if self._playback_worker is None:
            worker = VideoPlaybackWorker(self.source_path, self)
            self._playback_worker = worker
            worker.frame_ready.connect(self._on_playback_frame)
            worker.playback_ended.connect(self._on_playback_ended)
            worker.error_occurred.connect(self._on_playback_error)
            worker.finished.connect(self._on_playback_worker_finished)
            if self.current_frame_index > 0:
                worker.seek(self.current_frame_index)
            worker.play()
            worker.start()
        else:
            self._playback_worker.seek(self.current_frame_index)
            self._playback_worker.play()
        self._sync_controls()

    def _on_playback_frame(self, frame: VideoFrame) -> None:
        if self.input_mode != "video":
            if self._playback_worker is not None:
                self._playback_worker.acknowledge_frame()
            return
        self._display_video_frame(frame, update_sidebar=not self._playing or frame.index in self._video_targets_by_frame)
        if self._playback_worker is not None:
            self._playback_worker.acknowledge_frame()

    def _on_playback_ended(self) -> None:
        self._playing = False
        self._sync_frame_targets()
        self._sync_controls()

    def _on_playback_error(self, message: str) -> None:
        self._playing = False
        self._sync_controls()
        self.status_changed.emit(f"Playback notice: {message}")

    def _on_playback_worker_finished(self) -> None:
        worker = self.sender()
        if worker is self._playback_worker:
            self._playback_worker = None
            worker.deleteLater()
        self._playing = False
        self._sync_controls()

    def _stop_playback_worker(self) -> None:
        self._playing = False
        if self._playback_worker is not None:
            if self._playback_worker.isRunning():
                self._playback_worker.stop()
                self._playback_worker.wait()
            self._playback_worker.deleteLater()
            self._playback_worker = None

    def _close_seek_reader(self) -> None:
        if self._seek_reader is not None:
            self._seek_reader.close()
            self._seek_reader = None

    def _on_timeline_seek(self, frame_index: int) -> None:
        if self.input_mode != "video" or self.source_path is None or self._is_analyzing():
            return
        if self._playing:
            self._playing = False
            if self._playback_worker is not None:
                self._playback_worker.pause()
        self._seek_paused_frame(frame_index)

    def _seek_paused_frame(self, frame_index: int) -> None:
        if self.source_path is None or self.video_info is None:
            return
        max_idx = max(0, (self.video_info.frame_count or 1) - 1)
        clamped = max(0, min(max_idx, int(frame_index)))

        if self._playback_worker is not None and self._playback_worker.isRunning():
            self._playback_worker.seek(clamped)
            return

        try:
            if self._seek_reader is None:
                self._seek_reader = VideoCaptureReader(self.source_path)
            self._seek_reader.seek_frame(clamped)
            frame = self._seek_reader.read_next()
            if frame is None and clamped > 0:
                self._seek_reader.seek_frame(clamped - 1)
                frame = self._seek_reader.read_next()
        except Exception as exc:
            self.status_changed.emit(f"Seek failed: {exc}")
            return
        if frame is not None:
            self._display_video_frame(frame, update_sidebar=True)

    def _display_video_frame(self, frame: VideoFrame, *, update_sidebar: bool) -> None:
        self.current_frame_index = frame.index
        self.current_timestamp_ms = frame.timestamp_ms
        self.source_bgr = frame.image_bgr.copy()
        self.source_rgb = cv2.cvtColor(self.source_bgr, cv2.COLOR_BGR2RGB)
        self.timeline.set_current_frame(frame.index)
        self._update_timestamp_label()
        self._refresh_metadata_strip()

        frame_targets = self._video_targets_by_frame.get(frame.index, ())
        self._targets = frame_targets
        if self._selected_id not in {t.candidate_id for t in frame_targets}:
            self._selected_id = self._default_selection_for(frame_targets)
        self.canvas.set_frame(
            self.source_rgb,
            targets=frame_targets,
            selected_id=self._selected_id,
            reset_view=False,
        )
        if update_sidebar:
            empty_msg = (
                "No people detected on this frame."
                if self._video_analysis_complete
                else "Video ready. Click Analyze to scan all frames."
            )
            self.sidebar.update_state(
                frame_targets,
                raw_rgb=self.source_rgb,
                selected_id=self._selected_id,
                empty_message=empty_msg,
            )

    def _update_timestamp_label(self) -> None:
        if self.video_info is None:
            self.timestamp_label.setText("00:00 / 00:00")
            return
        cur_sec = (
            self.current_timestamp_ms / 1000.0
            if self.current_timestamp_ms is not None
            else (
                self.current_frame_index / self.video_info.fps
                if self.video_info.fps
                else 0.0
            )
        )
        total_sec = self.video_info.duration_seconds
        self.timestamp_label.setText(f"{_format_mm_ss(cur_sec)} / {_format_mm_ss(total_sec)}")

    def _frames_with_active_targets(self) -> list[int]:
        return sorted(
            f_idx
            for f_idx, targets in self._video_targets_by_frame.items()
            if any(not t.is_dismissed for t in targets)
        )

    def _refresh_timeline_markers(self) -> None:
        markers: dict[int, str] = {}
        for f_idx, targets in self._video_targets_by_frame.items():
            active = [t for t in targets if not t.is_dismissed]
            if not active:
                continue
            markers[f_idx] = "high" if any(t.is_high_confidence for t in active) else "review"
        self.timeline.set_markers(markers)

    def jump_to_next_target(self) -> None:
        """Jump directly to the next video frame containing non-dismissed detections."""
        frames = self._frames_with_active_targets()
        if not frames:
            return
        if self._playing:
            self._playing = False
            if self._playback_worker is not None:
                self._playback_worker.pause()
        next_frames = [f for f in frames if f > self.current_frame_index]
        target_frame = next_frames[0] if next_frames else frames[0]
        self._seek_paused_frame(target_frame)
        self._sync_controls()

    # ------------------------------------------------------------------
    # Selection & Human-in-the-Loop Triage Actions
    # ------------------------------------------------------------------

    @staticmethod
    def _default_selection_for(targets: tuple[TriageTarget, ...]) -> str | None:
        pending_review = [t for t in targets if t.is_pending_review and not t.is_high_confidence]
        if pending_review:
            return pending_review[0].candidate_id
        active = [t for t in targets if not t.is_dismissed]
        return active[0].candidate_id if active else None

    def _sync_frame_targets(self) -> None:
        if self.input_mode == "video":
            self._targets = self._video_targets_by_frame.get(self.current_frame_index, ())
        if self._selected_id not in {t.candidate_id for t in self._targets}:
            self._selected_id = self._default_selection_for(self._targets)
        self.canvas.set_targets(self._targets, selected_id=self._selected_id)
        self.sidebar.update_state(
            self._targets,
            raw_rgb=self.source_rgb,
            selected_id=self._selected_id,
        )
        self._sync_controls()

    def _on_canvas_target_selected(self, candidate_id: str) -> None:
        self._selected_id = candidate_id
        self.sidebar.select_target(candidate_id)

    def _on_sidebar_target_selected(self, candidate_id: str) -> None:
        self._selected_id = candidate_id
        self.canvas.set_selected_id(candidate_id)

    def _set_target_status(self, candidate_id: str, status: CandidateReviewStatus) -> None:
        updated = tuple(
            target.with_status(status) if target.candidate_id == candidate_id else target
            for target in self._targets
        )
        self._targets = updated
        if self.input_mode == "video":
            self._video_targets_by_frame[self.current_frame_index] = updated
            self._refresh_timeline_markers()

        # If dismissing the active target, advance selection cleanly to next non-dismissed item
        if status == "false_alarm" and self._selected_id == candidate_id:
            next_active = next(
                (t.candidate_id for t in updated if not t.is_dismissed),
                candidate_id,
            )
            self._selected_id = next_active

        self.canvas.set_targets(self._targets, selected_id=self._selected_id)
        self.sidebar.update_state(
            self._targets,
            raw_rgb=self.source_rgb,
            selected_id=self._selected_id,
        )
        self._sync_controls()

    # ------------------------------------------------------------------
    # Exports (Annotated High-Res Frame & Coordinates CSV)
    # ------------------------------------------------------------------

    def export_annotated_frame(self) -> None:
        if self.source_rgb is None or self.source_path is None:
            return
        if self._result_filter is not None and self._settings() != self._result_filter:
            return
        suffix = (
            f"_frame{self.current_frame_index + 1:04d}_annotated.png"
            if self.input_mode == "video"
            else "_annotated.png"
        )
        selected = choose_save_path(
            self,
            title="Save Image",
            suggested_path=self.source_path.with_name(f"{self.source_path.stem}{suffix}"),
            file_filter="PNG Image (*.png);;JPEG Image (*.jpg *.jpeg)",
            default_suffix=".png",
        )
        if selected is None:
            return
        path, overwrite = selected
        try:
            annotated = self.source_rgb if self.canvas._compare_raw else draw_tactical_reticles_rgb(
                self.canvas.display_rgb(),
                self._targets,
                selected_candidate_id=self._selected_id,
            )
            save_image(path, annotated, color_space="RGB", overwrite=overwrite)
            self.status_changed.emit(f"Exported annotated frame to {path.name}")
        except (OSError, ValueError) as exc:
            self._on_error(str(exc))

    def export_sar_csv(self) -> None:
        if self._settings() != self._result_filter or self.source_path is None or not self._has_exportable_targets():
            return
        selected = choose_save_path(
            self,
            title="Save Report (CSV)",
            suggested_path=self.source_path.with_name(
                f"{self.source_path.stem}_report.csv"
            ),
            file_filter="CSV file (*.csv)",
            default_suffix=".csv",
        )
        if selected is None:
            return
        path, overwrite = selected

        if self.input_mode == "video":
            export_targets = [
                target.to_export_mapping()
                for f_idx in sorted(self._video_targets_by_frame)
                for target in self._video_targets_by_frame[f_idx]
            ]
        else:
            export_targets = [target.to_export_mapping() for target in self._targets]

        digest = (
            self._model_integrity.actual_digest
            or self._model_integrity.expected_digest
            or "unverified"
        )
        try:
            export_sar_coordinates_csv(
                path,
                source_path=self.source_path,
                targets=export_targets,
                profile_label="V2 / " + self._filter_label(),
                model_sha256=digest,
                overwrite=overwrite,
            )
            self.status_changed.emit(f"Saved report to {path.name}")
        except (OSError, ValueError) as exc:
            self._on_error(str(exc))

    # ------------------------------------------------------------------
    # Errors & Clean Shutdown
    # ------------------------------------------------------------------

    def _on_error(self, message: str) -> None:
        self.progress_label.setVisible(False)
        self.telemetry_label.setText("Analysis failed")
        self.telemetry_dot.setStyleSheet("background:#f87171;border-radius:4px")
        self.status_changed.emit(f"Error: {message}")
        QMessageBox.warning(self, "AquaRescue 2.0", message)

    def closeEvent(self, event) -> None:  # noqa: N802
        self._poll_timer.stop()
        self._stop_playback_worker()
        self._close_seek_reader()
        if self._video_worker is not None:
            if self._video_worker.isRunning():
                self._video_worker.cancel()
                self._video_worker.wait()
            self._video_worker.deleteLater()
            self._video_worker = None
        if self._image_worker is not None:
            if self._image_worker.isRunning():
                self._image_worker.wait()
            self._image_worker.deleteLater()
            self._image_worker = None
        event.accept()
