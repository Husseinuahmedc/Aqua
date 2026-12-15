"""Live comparison of independent checkpoints on one immutable RGB frame."""
from dataclasses import replace

from PySide6.QtCore import Qt, QThread, Signal
from PySide6.QtGui import QColor
from PySide6.QtWidgets import (
    QAbstractItemView, QButtonGroup, QDialog, QHBoxLayout, QHeaderView,
    QLabel, QPushButton, QTableWidget, QTableWidgetItem, QVBoxLayout,
)

from app.components.optical_canvas import OpticalCanvasWidget
from app.components.sar_models import STANDARD_FLOOD_PROFILE, TriageTarget
from core.resources import resource_path
from core.rescue.yolo_detector import detect_people_rgb, verify_model_sha256

MODELS = {
    "Original": "baseline",
    "V1": "best_v1_initial",
    "V2": "yolo11n",
    "Cloud": "best_v3_cloud",
    "Amir": "best_amir",
}


RUN_ORDER = ("V2", *(key for key in MODELS if key != "V2"))


def predict(rgb, name):
    path = resource_path(f"models/{MODELS[name]}.pt")
    digest = path.with_suffix(".sha256")
    if not digest.is_file() or not verify_model_sha256(path, digest).verified:
        raise ValueError(f"{name} integrity check failed")
    config = replace(STANDARD_FLOOD_PROFILE.to_rescue_config(), yolo_model_path=str(path))
    return detect_people_rgb(rgb, image_id=name, frame_index=0, config=config)


def overlap(a, b):
    x, y, w, h = a
    u, v, s, t = b
    area = max(0, min(x+w, u+s)-max(x, u)) * max(0, min(y+h, v+t)-max(y, v))
    return area / max(1, w*h+s*t-area)


def match(results, order=RUN_ORDER):
    """Use V2 as the first anchor, then retain unmatched detections as new rows."""
    rows = []
    for name in order:
        boxes = results.get(name, ())
        pairs = [(overlap(next(iter(row.values())).bbox, box.bbox), i, j)
                 for i, row in enumerate(rows) for j, box in enumerate(boxes)]
        used = set()
        for score, i, j in sorted(pairs, reverse=True):
            if score < 0.50:
                break
            if name not in rows[i] and j not in used:
                rows[i][name] = boxes[j]
                used.add(j)
        rows.extend({name: box} for j, box in enumerate(boxes) if j not in used)
    return rows


class ComparisonWorker(QThread):
    result = Signal(str, object, str)

    def __init__(self, rgb, parent):
        super().__init__(parent)
        self.frame = rgb

    def run(self):
        for name in RUN_ORDER:
            if self.isInterruptionRequested():
                return
            try:
                self.result.emit(name, predict(self.frame, name), "")
            except Exception as exc:
                self.result.emit(name, (), str(exc))


class ComparisonDialog(QDialog):
    def __init__(self, rgb, source, parent, correction="Natural"):
        super().__init__(parent)
        self.setWindowTitle("AquaRescue   /   Compare models")
        self.resize(1240, 725)
        self.setMinimumSize(980, 560)
        self.results, self.errors, self.rows = {}, {}, []
        self.active = "V2"
        self.frame = rgb.copy()
        layout = QVBoxLayout(self)
        layout.setContentsMargins(20, 18, 20, 18)
        layout.setSpacing(14)
        title = QLabel("Compare models")
        title.setStyleSheet("font:600 23px 'Segoe UI'")
        layout.addWidget(title)
        caption = QLabel(f"{source[:65]}     •     Same frame     /     960 px     /     25% cutoff     /     {correction}")
        caption.setTextFormat(Qt.TextFormat.PlainText)
        layout.addWidget(caption)
        strip = QHBoxLayout()
        self.buttons = {}
        group = QButtonGroup(self)
        for name, label in zip(MODELS, ("Original YOLO11n", "V1 · Flood", "V2 · Active", "V3 · Cloud", "Amir - AFO"), strict=True):
            btn = QPushButton(label)
            btn.setMinimumHeight(40)
            btn.setCheckable(True)
            btn.setChecked(name == "V2")
            btn.setCursor(Qt.CursorShape.PointingHandCursor)
            btn.setStyleSheet("QPushButton:checked { background:#35d3bc; color:#09242a; font-weight:700; }")
            btn.clicked.connect(lambda checked=False, key=name: self.show_model(key))
            group.addButton(btn)
            self.buttons[name] = btn
            strip.addWidget(btn)
        layout.addLayout(strip)
        body = QHBoxLayout()
        self.canvas = OpticalCanvasWidget()
        self.canvas.set_frame(self.frame, reset_view=True)
        self.canvas.setAcceptDrops(False)
        self.canvas.target_selected.connect(self.pick)
        body.addWidget(self.canvas, 1)
        detail = QVBoxLayout()
        self.status = QLabel()
        self.status.setWordWrap(True)
        self.status.setStyleSheet("font:600 16px 'Segoe UI';color:#54dfc4")
        detail.addWidget(self.status)
        self.table = QTableWidget(0, 1 + len(MODELS))
        self.table.setFixedWidth(492)
        self.table.setHorizontalHeaderLabels(["Region", *MODELS])
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        self.table.verticalHeader().hide()
        self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.setStyleSheet("QTableWidget {gridline-color:#263e49;selection-background-color:#20494e;} QHeaderView::section {background:#213947;color:white;padding:7px;border:0;}")
        self.table.currentCellChanged.connect(self.focus_row)
        detail.addWidget(self.table)
        note = QLabel("Rows match boxes by overlap (IoU ≥ 0.50). A dash means no matching box passed the cutoff. Scores are model confidence, not measured accuracy.")
        note.setFixedWidth(492)
        note.setWordWrap(True)
        note.setStyleSheet("color:#afc1cf;font-size:13px")
        detail.addWidget(note)
        body.addLayout(detail)
        layout.addLayout(body, 1)
        footer = QHBoxLayout()
        self.progress = QLabel("Running V2…")
        footer.addWidget(self.progress, 1)
        close = QPushButton("Back to review")
        close.clicked.connect(self.reject)
        footer.addWidget(close)
        layout.addLayout(footer)
        self.worker = ComparisonWorker(self.frame, self)
        self.worker.result.connect(self.receive)
        self.show_model("V2")
        self.worker.start()

    def done(self, code):
        self.worker.requestInterruption()
        self.worker.wait()
        super().done(code)

    def receive(self, name, boxes, error):
        if error:
            self.errors[name] = error
        else:
            self.results[name] = boxes
        self.rows = match(self.results)
        self.table.blockSignals(True)
        self.table.setRowCount(len(self.rows))
        for i, row in enumerate(self.rows):
            self.table.setItem(i, 0, QTableWidgetItem(f"#{i+1}"))
            for col, model in enumerate(MODELS, 1):
                text = "Error" if model in self.errors else "—" if model in self.results else "…"
                if model in row:
                    text = f"{row[model].detection_confidence:.1%}"
                cell = QTableWidgetItem(text)
                cell.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
                if model in row:
                    cell.setForeground(QColor("#61e6cb" if row[model].detection_confidence >= .5 else "#ffc466"))
                self.table.setItem(i, col, cell)
        self.table.blockSignals(False)
        count = len(self.results)+len(self.errors)
        self.progress.setText(f"{count} / {len(MODELS)} evaluated   •   Select a model to switch overlays")
        self.show_model(self.active)

    def show_model(self, name):
        self.active = name
        self.buttons[name].setChecked(True)
        text = self.errors.get(name, "Waiting for inference…")
        if name in self.results:
            text = f"{name}    /    {len(self.results[name])} detections"
        self.status.setText(text)
        self.canvas.set_targets([TriageTarget(f"#{i+1}", row[name])
                                 for i, row in enumerate(self.rows) if name in row])
        self.focus_row(self.table.currentRow())

    def focus_row(self, i, *args):
        box = self.rows[i].get(self.active) if 0 <= i < len(self.rows) else None
        self.canvas.set_selected_id(box.candidate_id if box else None)

    def pick(self, identifier):
        for i, row in enumerate(self.rows):
            if self.active in row and row[self.active].candidate_id == identifier:
                self.table.selectRow(i)
                return
