"""Headless startup and layout checks for the AquaRescue 2.1 workstation."""

from app.window import AquaRescueWindow


def test_main_window_starts_without_fake_metrics(
    qt_application,
) -> None:
    window = AquaRescueWindow()
    try:
        window.resize(1240, 740)
        window.show()
        qt_application.processEvents()

        from PySide6.QtWidgets import QWidget
        from PySide6.QtGui import QAction
        for widget in [window, *window.findChildren(QWidget), *window.findChildren(QAction)]:
            for key in ("text", "windowTitle", "toolTip", "statusTip", "accessibleName"):
                assert "SAR" not in str(widget.property(key)).upper()
        assert window.windowTitle() == "AquaRescue 2.1"
        assert window.sidebar.width() == 364

        # Command bar defaults and zero-overlap geometry check
        assert window.choose_file.isVisible() and window.sidebar.isHidden()
        assert not hasattr(window, "high_altitude_profile_button")
        assert window.analyze_button.text() == "Analyze"
        assert not window.analyze_button.isEnabled()
        assert "Weights verified" == window.telemetry_label.text()
        assert window._model_integrity.verified is True

        # Zero fake initial KPIs
        assert window.sidebar.detected_value.text() == "0"
        assert window.sidebar.confirmed_value.text() == "0"
        assert window.sidebar.review_value.text() == "0"
        assert window.sidebar.tab_all.text() == "All"
        assert window.sidebar.tab_review.text() == "Needs Review"
        assert window.sidebar.tab_confirmed.text() == "Confirmed"
        assert not window.sidebar.export_frame_button.isEnabled()
        assert not window.sidebar.export_csv_button.isEnabled()
    finally:
        window.close()
