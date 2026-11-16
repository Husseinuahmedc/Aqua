"""Small UI adapter for independently selecting candidate proposal cues."""

from PySide6.QtCore import QSignalBlocker, Signal
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFormLayout,
    QGroupBox,
    QPushButton,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from core.rescue.pipeline import RescueConfig


class RescueControls(QGroupBox):
    """Visible method switches and broad component-size controls."""

    parameters_changed = Signal()

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__("Person detector and DIP comparison", parent)
        layout = QVBoxLayout(self)
        detector_fields = QFormLayout()
        self.detector_fields = detector_fields
        self.backend_selector = QComboBox()
        self.backend_selector.addItem("YOLO person detection (default)", "yolo")
        self.backend_selector.addItem("Traditional DIP candidates", "dip")
        self.confidence = QDoubleSpinBox()
        self.confidence.setRange(0.01, 1.0)
        self.confidence.setSingleStep(0.05)
        self.confidence.setValue(0.25)
        self.review_threshold = QDoubleSpinBox()
        self.review_threshold.setRange(0.01, 1.0)
        self.review_threshold.setSingleStep(0.05)
        self.review_threshold.setValue(0.60)
        self.preprocessing = QComboBox()
        for label, mode in (("Original image (baseline)", "original"),
                            ("Gaussian denoising", "gaussian"),
                            ("CLAHE contrast", "clahe"),
                            ("Gaussian + CLAHE", "gaussian_clahe")):
            self.preprocessing.addItem(label, mode)
        self.tiling = QCheckBox("Overlapping tiles for small people (slower)")
        detector_fields.addRow("Detector", self.backend_selector)
        detector_fields.addRow("Minimum model confidence", self.confidence)
        detector_fields.addRow("Higher-confidence threshold", self.review_threshold)
        detector_fields.addRow("YOLO preprocessing", self.preprocessing)
        detector_fields.addRow(self.tiling)
        layout.addLayout(detector_fields)
        for control in (self.backend_selector, self.preprocessing):
            control.currentIndexChanged.connect(self.parameters_changed)
        for control in (self.confidence, self.review_threshold):
            control.valueChanged.connect(self.parameters_changed)
        self.tiling.toggled.connect(self.parameters_changed)
        self.backend_selector.currentIndexChanged.connect(self._update_backend_controls)
        self.dip_panel = QWidget()
        dip_layout = QVBoxLayout(self.dip_panel)
        dip_layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self.dip_panel)
        self.method_checkboxes: dict[str, QCheckBox] = {}
        for method, description in (
            ("color", "Local Lab color contrast"),
            ("intensity", "Local grayscale intensity contrast"),
            ("texture", "Local texture differences"),
            ("edge", "Canny edge-region proposals"),
            ("adaptive", "Adaptive threshold · both polarities"),
        ):
            checkbox = QCheckBox(description)
            checkbox.setChecked(True)
            checkbox.toggled.connect(self.parameters_changed)
            self.method_checkboxes[method] = checkbox
            dip_layout.addWidget(checkbox)
        fields = QFormLayout()
        self.min_area = QSpinBox()
        self.min_area.setRange(1, 100_000)
        self.min_area.setValue(9)
        self.min_area.setSuffix(" px")
        self.max_area_fraction = QDoubleSpinBox()
        self.max_area_fraction.setRange(0.001, 1.0)
        self.max_area_fraction.setDecimals(3)
        self.max_area_fraction.setSingleStep(0.01)
        self.max_area_fraction.setValue(0.2)
        self.min_area.valueChanged.connect(self.parameters_changed)
        self.max_area_fraction.valueChanged.connect(self.parameters_changed)
        fields.addRow("Minimum region area", self.min_area)
        fields.addRow("Maximum frame-area fraction", self.max_area_fraction)
        dip_layout.addLayout(fields)

        self.reset_button = QPushButton("Restore default parameters")
        self.reset_button.clicked.connect(self.reset_defaults)
        layout.addWidget(self.reset_button)
        self._update_backend_controls()

    def _update_backend_controls(self, *_args) -> None:
        yolo = self.backend_selector.currentData() == "yolo"
        for control in (self.confidence, self.review_threshold, self.preprocessing, self.tiling):
            control.setEnabled(yolo)
            self.detector_fields.setRowVisible(control, yolo)
        self.dip_panel.setVisible(not yolo)
        for control in (*self.method_checkboxes.values(), self.min_area, self.max_area_fraction):
            control.setEnabled(not yolo)

    def reset_defaults(self) -> None:
        """Restore the default RescueConfig method switches and area bounds."""
        defaults = RescueConfig()
        for control, value in ((self.confidence, defaults.yolo_confidence),
                               (self.review_threshold, defaults.yolo_review_threshold)):
            with QSignalBlocker(control):
                control.setValue(value)
        with QSignalBlocker(self.backend_selector):
            self.backend_selector.setCurrentIndex(0)
        with QSignalBlocker(self.preprocessing):
            self.preprocessing.setCurrentIndex(0)
        with QSignalBlocker(self.tiling):
            self.tiling.setChecked(False)
        self._update_backend_controls()
        for name, checkbox in self.method_checkboxes.items():
            with QSignalBlocker(checkbox):
                checkbox.setChecked(name in defaults.methods)
        with QSignalBlocker(self.min_area):
            self.min_area.setValue(defaults.min_area_pixels)
        with QSignalBlocker(self.max_area_fraction):
            self.max_area_fraction.setValue(defaults.max_area_fraction)
        self.parameters_changed.emit()

    def config(self) -> RescueConfig:
        """Build validated explicit core settings from current controls."""
        methods = tuple(
            name for name, checkbox in self.method_checkboxes.items() if checkbox.isChecked()
        )
        if self.backend_selector.currentData() == "yolo" and not methods:
            methods = RescueConfig().methods
        return RescueConfig(
            backend=self.backend_selector.currentData(),
            yolo_confidence=self.confidence.value(),
            yolo_review_threshold=self.review_threshold.value(),
            yolo_preprocessing=self.preprocessing.currentData(),
            yolo_tiling=self.tiling.isChecked(),
            methods=methods,
            min_area_pixels=self.min_area.value(),
            max_area_fraction=self.max_area_fraction.value(),
        )

    def set_enabled(self, enabled: bool) -> None:
        """Disable control changes while a snapshot is processing."""
        self.setEnabled(enabled)
