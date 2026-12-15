"""End-to-end integration tests for AquaRescue 2.0 image & video triage."""

from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pandas as pd
from PySide6.QtCore import QEventLoop, QTimer

from app.window import AquaRescueWindow
from core.rescue import yolo_detector as detector


class _Tensor:
    def __init__(self, values) -> None:
        self.values = np.asarray(values, dtype=np.float32)

    def cpu(self):
        return self

    def numpy(self):
        return self.values


class _FakeSequenceModel:
    """Deterministic fake YOLO11n model returning configured detections per predict call."""

    def __init__(self, frame_boxes: list[tuple[list[list[float]], list[float]]]) -> None:
        self._frame_boxes = frame_boxes
        self._call_index = 0

    def predict(self, **_kwargs):
        idx = min(self._call_index, len(self._frame_boxes) - 1)
        self._call_index += 1
        xyxy, confs = self._frame_boxes[idx]
        cls = [0] * len(confs)
        boxes = SimpleNamespace(
            xyxy=_Tensor(xyxy),
            conf=_Tensor(confs),
            cls=_Tensor(cls),
        )
        return [SimpleNamespace(boxes=boxes)]


def wait_until(predicate, timeout_ms: int = 10_000) -> bool:
    if predicate():
        return True
    event_loop = QEventLoop()
    poll_timer = QTimer()
    poll_timer.setInterval(10)
    poll_timer.timeout.connect(lambda: event_loop.quit() if predicate() else None)
    timeout_timer = QTimer()
    timeout_timer.setSingleShot(True)
    timeout_timer.timeout.connect(event_loop.quit)
    poll_timer.start()
    timeout_timer.start(timeout_ms)
    event_loop.exec()
    poll_timer.stop()
    timeout_timer.stop()
    return predicate()


def _write_video(path: Path) -> bool:
    writer = cv2.VideoWriter(
        str(path), cv2.VideoWriter_fourcc(*"MJPG"), 10.0, (120, 90)
    )
    if not writer.isOpened():
        writer.release()
        return False
    for idx in range(3):
        frame = np.full((90, 120, 3), (45, 70, 55), dtype=np.uint8)
        cv2.circle(frame, (30 + idx * 20, 45), 8, (40, 140, 220), -1)
        writer.write(frame)
    writer.release()
    return True


def test_image_triage_loupe_confirm_dismiss_and_exports(
    tmp_path: Path,
    monkeypatch,
) -> None:
    image = np.full((240, 320, 3), (65, 85, 70), dtype=np.uint8)
    image[40:70, 50:72] = (20, 120, 230)
    image[110:136, 140:160] = (40, 90, 210)
    image[170:190, 210:228] = (180, 180, 180)
    image_path = tmp_path / "flood_scene_Δ.png"
    ok, encoded = cv2.imencode(".png", image)
    assert ok
    image_path.write_bytes(encoded.tobytes())

    fake_model = _FakeSequenceModel(
        [
            (
                [[50, 40, 72, 70], [140, 110, 160, 136], [210, 170, 228, 190]],
                [0.82, 0.38, 0.31],
            )
        ]
    )
    monkeypatch.setattr(detector, "_load_model", lambda _path: fake_model)

    window = AquaRescueWindow()
    try:
        window.open_image(image_path)
        assert wait_until(
            lambda: window.source_rgb is not None and window._image_worker is None
        )
        assert window.analyze_button.isEnabled()
        for control in (window.timeline, window.timestamp_label, window.play_pause_button, window.next_target_button):
            assert control.isHidden()
        assert "320×240 px" in window.feed_info_label.text()

        assert window._active_profile.confidence == 0.25
        assert not window._active_profile.tiling
        # Cancel discards the in-flight result and allows a fresh run.
        window.run_analysis()
        assert window.analyze_button.isHidden()
        assert not window.cancel_button.isHidden()
        window.cancel_button.click()
        assert wait_until(lambda: window._image_worker is None)
        assert window._analysis is None
        assert window.analyze_button.isEnabled()

        # Run inference
        window.run_analysis()
        assert wait_until(
            lambda: window._analysis is not None and window._image_worker is None
        )
        assert "ms" in window.telemetry_label.text()
        assert "--ms" not in window.telemetry_label.text()

        # KPIs & sorted target queue
        assert window.sidebar.detected_value.text() == "3"
        assert window.sidebar.confirmed_value.text() == "0"
        assert window.sidebar.review_value.text() == "3"
        assert window.sidebar.tab_all.text() == "All"
        assert window.sidebar.tab_review.text() == "Needs Review"
        assert window.sidebar.tab_confirmed.text() == "Confirmed"

        rows = window.sidebar.row_widgets
        assert [r.target.target_id for r in rows] == ["Person 1", "Person 2", "Person 3"]
        # Person 2 (first < 50% pending review target) is auto-expanded with 4.0x loupe
        from PySide6.QtWidgets import QLabel, QPushButton
        texts = [item.text() for cls in (QLabel, QPushButton) for item in window.findChildren(cls)]
        assert all("SAR" not in text.upper() for text in texts)
        assert {"Zoom Preview (4×)", "Confirm", "Remove", "Needs Review"} <= set(texts)
        assert rows[0].drawer.isHidden()
        assert not rows[1].drawer.isHidden()
        assert rows[2].drawer.isHidden()
        assert rows[1].loupe_image.pixmap() is not None
        assert not rows[1].loupe_image.pixmap().isNull()

        # Confirm Person 2 -> KPIs and tabs update immediately
        rows[1].confirm_button.click()
        assert window.sidebar.detected_value.text() == "3"
        assert window.sidebar.confirmed_value.text() == "1"
        assert window.sidebar.review_value.text() == "2"
        assert window.sidebar.tab_confirmed.text() == "Confirmed"
        assert window.sidebar.tab_review.text() == "Needs Review"

        # Select & dismiss Person 3 -> KPIs drop and dismissed excluded from export
        p03_id = rows[2].target.candidate_id
        window.sidebar.select_target(p03_id)
        p03_row = next(r for r in window.sidebar.row_widgets if r.target.candidate_id == p03_id)
        p03_row.dismiss_button.click()
        assert window.sidebar.detected_value.text() == "2"
        assert window.sidebar.review_value.text() == "1"

        # Viewport controls: Show Original, Enhance Contrast, Zoom
        window.compare_raw_button.setChecked(True)
        assert window.canvas._compare_raw is True
        for key, btn in window.presets.items():
            btn.click()
            assert not window.canvas._compare_raw
            assert window.canvas.filter_key == key
            assert window.canvas.display_rgb().shape == window.source_rgb.shape
            assert not btn.icon().isNull()
        window.compare_raw_button.click()
        assert window.canvas.display_rgb() is window.source_rgb
        window.compare_raw_button.click()
        assert window.canvas.hide_stale
        assert window.sidebar.isHidden()
        assert window.impact_button.isEnabled()
        window.presets["none"].click()
        assert not window.canvas.hide_stale
        assert not window.impact_button.isEnabled()
        window.canvas.set_zoom_100()
        assert window.zoom_pct_button.text() == "100%"
        window.canvas.zoom_in()
        assert window.canvas.zoom_percent > 100
        window.canvas.fit_to_view()

        # Save Image & Coordinates CSV
        annotated_path = tmp_path / "annotated_out.png"
        csv_path = tmp_path / "sar_coords.csv"
        def select_export(*args, **kwargs):
            assert "SAR" not in kwargs["suggested_path"].name.upper()
            assert "SAR" not in kwargs["title"].upper()
            return (annotated_path if "PNG" in kwargs["file_filter"] else csv_path, True)

        monkeypatch.setattr("app.window.choose_save_path", select_export)
        window.export_annotated_frame()
        window.export_sar_csv()

        assert annotated_path.is_file()
        assert csv_path.is_file()
        df = pd.read_csv(csv_path)
        assert all("SAR" not in col.upper() for col in df.columns)
        assert list(df["target_id"]) == ["Person 1", "Person 2"]
        assert list(df["status"]) == ["Needs Review", "Confirmed"]
        assert str(df.loc[0, "model_sha256"]) == window._model_integrity.actual_digest
    finally:
        window.close()


def test_video_smart_target_timeline_next_target_and_csv_export(
    tmp_path: Path,
    monkeypatch,
) -> None:
    video_path = tmp_path / "sar_clip.avi"
    if not _write_video(video_path):
        import pytest

        pytest.skip("Installed OpenCV backend cannot create MJPG test videos.")

    # Frame 0: empty, Frame 1: review-band 0.35, Frame 2: high-conf 0.85
    fake_model = _FakeSequenceModel(
        [
            ([], []),
            ([[20, 25, 38, 48]], [0.35]),
            ([[55, 28, 76, 54]], [0.85]),
        ]
    )
    monkeypatch.setattr(detector, "_load_model", lambda _path: fake_model)

    window = AquaRescueWindow()
    try:
        window.open_video(video_path)
        assert window.input_mode == "video"
        assert window.video_info is not None
        for control in (window.timeline, window.timestamp_label, window.play_pause_button, window.next_target_button):
            assert not control.isHidden()
        assert window.play_pause_button.isEnabled()
        assert window.timeline.isEnabled()

        window.run_analysis()
        assert wait_until(
            lambda: window._video_analysis_complete and window._video_worker is None
        )
        # Auto-jumped to first frame with detections (frame 1)
        assert window.current_frame_index == 1
        assert window.timeline._markers == {1: "review", 2: "high"}
        assert window.next_target_button.isEnabled()
        assert window.sidebar.detected_value.text() == "1"
        assert window.sidebar.review_value.text() == "1"

        # Jump to next target -> frame 2
        window.jump_to_next_target()
        assert window.current_frame_index == 2
        assert window.sidebar.detected_value.text() == "1"
        assert window.sidebar.confirmed_value.text() == "0"

        # Export CSV across all video frames
        csv_path = tmp_path / "video_sar_coords.csv"
        monkeypatch.setattr(
            "app.window.choose_save_path",
            lambda *_args, **_kwargs: (csv_path, True),
        )
        window.export_sar_csv()
        df = pd.read_csv(csv_path)
        assert list(df["frame_number"]) == [2, 3]
        assert list(df["confidence_band"]) == ["human_review", "high_confidence"]
    finally:
        window.close()
