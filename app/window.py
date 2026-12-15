"""AquaRescue 2.0 single-screen Search-and-Rescue workstation."""

from pathlib import Path
from typing import Literal

import cv2
import numpy as np
from numpy.typing import NDArray
from PySide6.QtCore import Qt, QTimer, Signal
from PySide6.QtGui import QAction, QColor, QKeySequence
from PySide6.QtWidgets import (
    QButtonGroup,
    QFileDialog,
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
from app.components.optical_canvas import OpticalCanvasWidget
from app.components.sar_models import (
    HIGH_ALTITUDE_PROFILE,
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
        self.setWindowTitle("AquaRescue 2.0")
        self.setWindowIcon(create_sar_app_icon())
        self.setMinimumSize(1240, 740)
        self.resize(1480, 900)

        self.input_mode: Literal["none", "image", "video"] = "none"
        self.source_path: Path | None = None
        self.source_bgr: NDArray[np.uint8] | None = None
        self.source_rgb: NDArray[np.uint8] | None = None
        self.video_info: VideoInfo | None = None
        self.current_frame_index: int = 0
        self.current_timestamp_ms: float | None = None

        self._active_profile: DetectionProfile = STANDARD_FLOOD_PROFILE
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

        open_action = QAction("Open Image", self)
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

        vp_layout.addWidget(self._build_metadata_strip())

        self.canvas = OpticalCanvasWidget()
        self.canvas.target_selected.connect(self._on_canvas_target_selected)
        self.canvas.zoom_changed.connect(self._on_canvas_zoom_changed)
        self.canvas.file_dropped.connect(self._on_file_dropped)
        vp_layout.addWidget(self.canvas, 1)

        vp_layout.addWidget(self._build_bottom_bar())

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
        bar.setFixedHeight(52)

        layout = QHBoxLayout(bar)
        layout.setContentsMargins(14, 0, 14, 0)
        layout.setSpacing(10)

        # Left Brand Identity
        brand_wrap = QHBoxLayout()
        brand_wrap.setSpacing(8)
        icon_label = QLabel()
        icon_label.setPixmap(create_sar_app_icon(24).pixmap(24, 24))
        icon_label.setFixedSize(24, 24)

        title_label = QLabel("AquaRescue 2.0")
        title_label.setObjectName("brandTitle")
        title_label.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)

        brand_wrap.addWidget(icon_label, 0, Qt.AlignmentFlag.AlignVCenter)
        brand_wrap.addWidget(title_label, 0, Qt.AlignmentFlag.AlignVCenter)
        layout.addLayout(brand_wrap)

        layout.addStretch(1)

        # Center Action Cluster
        center_wrap = QHBoxLayout()
        center_wrap.setSpacing(6)

        self.open_image_button = QPushButton("Open Image")
        self.open_image_button.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)
        self.open_image_button.setCursor(Qt.CursorShape.PointingHandCursor)
        self.open_image_button.setToolTip("Open local flood/UAV image (.jpg, .png, .webp, .bmp)")
        self.open_image_button.clicked.connect(self.open_image_dialog)

        self.open_video_button = QPushButton("Open Video")
        self.open_video_button.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)
        self.open_video_button.setCursor(Qt.CursorShape.PointingHandCursor)
        self.open_video_button.setToolTip("Open local UAV video (.mp4, .avi, .mov, .mkv)")
        self.open_video_button.clicked.connect(self.open_video_dialog)

        # Segmented Detection Profile Switcher
        switcher = QFrame()
        switcher.setObjectName("profileSwitcher")
        switcher.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)
        switcher_layout = QHBoxLayout(switcher)
        switcher_layout.setContentsMargins(2, 2, 2, 2)
        switcher_layout.setSpacing(2)

        self._profile_group = QButtonGroup(self)
        self._profile_group.setExclusive(True)
        self.standard_profile_button = QPushButton(STANDARD_FLOOD_PROFILE.label)
        self.standard_profile_button.setObjectName("profileSegment")
        self.standard_profile_button.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)
        self.standard_profile_button.setCheckable(True)
        self.standard_profile_button.setChecked(True)
        self.standard_profile_button.setCursor(Qt.CursorShape.PointingHandCursor)
        self.standard_profile_button.setToolTip(STANDARD_FLOOD_PROFILE.description)

        self.high_altitude_profile_button = QPushButton(HIGH_ALTITUDE_PROFILE.label)
        self.high_altitude_profile_button.setObjectName("profileSegment")
        self.high_altitude_profile_button.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)
        self.high_altitude_profile_button.setCheckable(True)
        self.high_altitude_profile_button.setCursor(Qt.CursorShape.PointingHandCursor)
        self.high_altitude_profile_button.setToolTip(HIGH_ALTITUDE_PROFILE.description)

        self._profile_group.addButton(self.standard_profile_button)
        self._profile_group.addButton(self.high_altitude_profile_button)
        self.standard_profile_button.clicked.connect(
            lambda: self._select_profile(STANDARD_FLOOD_PROFILE)
        )
        self.high_altitude_profile_button.clicked.connect(
            lambda: self._select_profile(HIGH_ALTITUDE_PROFILE)
        )
        switcher_layout.addWidget(self.standard_profile_button)
        switcher_layout.addWidget(self.high_altitude_profile_button)

        self.analyze_button = QPushButton("Analyze")
        self.analyze_button.setObjectName("primaryAction")
        self.analyze_button.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)
        self.analyze_button.setMinimumWidth(84)
        self.analyze_button.setCursor(Qt.CursorShape.PointingHandCursor)
        self.analyze_button.setToolTip("Find people in this image or video")
        self.analyze_button.clicked.connect(self.run_analysis)

        self.cancel_button = QPushButton("Cancel")
        self.cancel_button.setObjectName("cancelAction")
        self.cancel_button.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)
        self.cancel_button.setMinimumWidth(84)
        self.cancel_button.setCursor(Qt.CursorShape.PointingHandCursor)
        self.cancel_button.setVisible(False)
        self.cancel_button.clicked.connect(self.cancel_analysis)

        center_wrap.addWidget(self.open_image_button)
        center_wrap.addWidget(self.open_video_button)
        center_wrap.addWidget(switcher)
        center_wrap.addWidget(self.analyze_button)
        center_wrap.addWidget(self.cancel_button)
        layout.addLayout(center_wrap)

        layout.addStretch(1)

        # Right Telemetry Pill
        self.telemetry_pill = QFrame()
        self.telemetry_pill.setObjectName("telemetryPill")
        self.telemetry_pill.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)
        pill_layout = QHBoxLayout(self.telemetry_pill)
        pill_layout.setContentsMargins(10, 5, 10, 5)
        pill_layout.setSpacing(7)

        self.telemetry_dot = QFrame()
        self.telemetry_dot.setFixedSize(8, 8)
        self.telemetry_label = QLabel("Model Ready")
        self.telemetry_label.setStyleSheet(
            f"font-family: {MONO_FONT_FAMILY}; font-size: 11px; font-weight: 600; "
            f"color: {COLORS['text_primary']};"
        )
        pill_layout.addWidget(self.telemetry_dot)
        pill_layout.addWidget(self.telemetry_label)
        layout.addWidget(self.telemetry_pill)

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
        layout.addStretch(1)

        self.progress_label = QLabel("")
        self.progress_label.setVisible(False)
        self.progress_label.setStyleSheet(
            f"font-family: {MONO_FONT_FAMILY}; font-size: 11px; font-weight: 700; "
            f"color: {COLORS['teal_hover']};"
        )
        self.telemetry_pill.layout().addWidget(self.progress_label)

        self.profile_telemetry_label = QLabel(STANDARD_FLOOD_PROFILE.metadata_badge)
        self.profile_telemetry_label.setStyleSheet(
            f"font-family: {MONO_FONT_FAMILY}; font-size: 11px; font-weight: 600; "
            f"color: {COLORS['text_secondary']};"
        )
        layout.addWidget(self.profile_telemetry_label)
        return strip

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

        self.contrast_enhance_button = QPushButton("Enhance Contrast")
        self.contrast_enhance_button.setCheckable(True)
        self.contrast_enhance_button.setCursor(Qt.CursorShape.PointingHandCursor)
        self.contrast_enhance_button.setToolTip(
            "Apply visual CLAHE glare/turbidity enhancement on display canvas."
        )
        self.contrast_enhance_button.toggled.connect(self._on_contrast_enhance_toggled)

        layout.addWidget(self.compare_raw_button)
        layout.addWidget(self.contrast_enhance_button)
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
        latency_str = f"{self._last_latency_ms:.0f} ms" if self._last_latency_ms is not None else "Model Ready"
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
            self.feed_info_label.setText(f"{self.source_path.name}  ·  {w}×{h} px")

        self.profile_telemetry_label.setText(self._active_profile.metadata_badge)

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

        self.open_image_button.setEnabled(not busy)
        self.open_video_button.setEnabled(not busy)
        self.standard_profile_button.setEnabled(not busy)
        self.high_altitude_profile_button.setEnabled(not busy)

        running = analyzing_vid or (analyzing_img and has_media and self._loading_analysis)
        self.analyze_button.setVisible(not running)
        self.analyze_button.setEnabled(not busy and has_media)
        self.cancel_button.setVisible(running)
        self.cancel_button.setEnabled(running)
        for widget in (self.play_pause_button, self.timeline, self.timestamp_label, self.next_target_button, self.video_separator):
            widget.setVisible(is_video)
        self.compare_raw_button.setEnabled(has_media)
        self.contrast_enhance_button.setEnabled(has_media)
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

    def _select_profile(self, profile: DetectionProfile) -> None:
        self._active_profile = profile
        self._refresh_metadata_strip()

    def _on_compare_raw_toggled(self, checked: bool) -> None:
        self.canvas.set_compare_raw(checked)
        self._refresh_metadata_strip()

    def _on_contrast_enhance_toggled(self, checked: bool) -> None:
        self.canvas.set_contrast_enhance(checked)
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
            "Open Aerial / Flood Image",
            start_dir,
            IMAGE_FILTER,
        )
        if path:
            self.open_image(Path(path))

    def open_video_dialog(self) -> None:
        if self._is_analyzing():
            return
        start_dir = str(self.source_path.parent) if self.source_path else str(Path.home())
        path, _ = QFileDialog.getOpenFileName(
            self,
            "Open UAV Search Video",
            start_dir,
            VIDEO_FILTER,
        )
        if path:
            self.open_video(Path(path))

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

    def run_analysis(self) -> None:
        """Execute calibrated YOLO11n inference on the loaded image or video."""
        if self.source_bgr is None or self.source_path is None or self._is_analyzing():
            return
        config = self._active_profile.to_rescue_config()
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
            annotated = draw_tactical_reticles_rgb(
                self.source_rgb,
                self._targets,
                selected_candidate_id=self._selected_id,
            )
            save_image(path, annotated, color_space="RGB", overwrite=overwrite)
            self.status_changed.emit(f"Exported annotated frame to {path.name}")
        except (OSError, ValueError) as exc:
            self._on_error(str(exc))

    def export_sar_csv(self) -> None:
        if self.source_path is None or not self._has_exportable_targets():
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
                profile_label=self._active_profile.label,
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
