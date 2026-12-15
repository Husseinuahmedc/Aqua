"""Compare V2 on the same original and corrected pixels."""
from PySide6.QtCore import QThread, Signal, Qt
from PySide6.QtWidgets import (QDialog, QHBoxLayout, QVBoxLayout, QLabel, QPushButton,
                               QTableWidget, QTableWidgetItem, QHeaderView, QAbstractItemView)
from app.components.comparison import match, predict
from app.components.optical_canvas import OpticalCanvasWidget
from app.components.sar_models import TriageTarget
from core.preprocessing.flood import FILTERS, enhance


class PairWorker(QThread):
    ready = Signal(object)
    error = Signal(str)

    def run(self):
        try:
            self.ready.emit([predict(frame, "V2") for frame in self.parent().frames])
        except Exception as exc:
            self.error.emit(str(exc))


class FilterDialog(QDialog):
    def __init__(self, rgb, key, strength, parent):
        super().__init__(parent)
        self.setWindowTitle("Filter impact • V2")
        self.resize(1230, 790)
        self.frames = [rgb.copy(), enhance(rgb, key, strength)]
        main = QVBoxLayout(self)
        main.setContentsMargins(22, 18, 22, 18)
        main.setSpacing(12)
        title = QLabel("Filter impact")
        title.setStyleSheet("font:600 24px 'Segoe UI'")
        main.addWidget(title)
        main.addWidget(QLabel(f"V2    /    960 px    /    25% confidence cutoff       •       {FILTERS[key][1]}"))
        panels = QHBoxLayout()
        self.views, self.headers = [], []
        for i, text in enumerate(["Original", f"{FILTERS[key][0]}   {strength}%"]):
            col = QVBoxLayout()
            label = QLabel(text)
            label.setStyleSheet("font:600 16px 'Segoe UI'; color:#72e6d2")
            col.addWidget(label)
            self.headers.append(label)
            view = OpticalCanvasWidget()
            view.setMinimumSize(320, 205)
            view.setAcceptDrops(False)
            view.set_frame(self.frames[i], reset_view=True)
            view.target_selected.connect(lambda ident, idx=i: self.pick(idx, ident))
            self.views.append(view)
            col.addWidget(view, 1)
            panels.addLayout(col, 1)
        main.addLayout(panels, 3)
        self.summary = QLabel("Running the same detector twice…")
        self.summary.setWordWrap(True)
        main.addWidget(self.summary)
        self.table = QTableWidget(0, 4)
        self.table.setHorizontalHeaderLabels(["Region", "Original", "Filtered", "Change"])
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        self.table.verticalHeader().hide()
        self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.setStyleSheet("QTableWidget {gridline-color:#284050;selection-background-color:#24505a} QHeaderView::section {background:#1b3444;color:white;padding:6px;border:0}")
        self.table.currentCellChanged.connect(self.focus)
        main.addWidget(self.table, 1)
        footer = QHBoxLayout()
        footer.addWidget(QLabel("Boxes matched at IoU ≥ 0.50. Changes are confidence points, not accuracy. Check unmatched boxes visually."), 1)
        back = QPushButton("Back to review")
        back.clicked.connect(self.reject)
        footer.addWidget(back)
        main.addLayout(footer)
        self.rows = []
        self.worker = PairWorker(self)
        self.worker.ready.connect(self.present)
        self.worker.error.connect(self.summary.setText)
        self.worker.start()

    def present(self, results):
        self.rows = match(dict(zip(("Before", "After"), results)), ("Before", "After"))
        same = sum(len(r) == 2 for r in self.rows)
        self.summary.setText(f"{same} matched     •     {len(results[1])-same} filtered only     •     {len(results[0])-same} original only")
        for j, key in enumerate(("Before", "After")):
            targets = [TriageTarget(f"#{i+1}", row[key]) for i,row in enumerate(self.rows) if key in row]
            self.headers[j].setText(self.headers[j].text()+f"    /    {len(targets)} detections")
            self.views[j].set_targets(targets)
        self.table.setRowCount(len(self.rows))
        for i, row in enumerate(self.rows):
            a, b = row.get("Before"), row.get("After")
            diff = (f"{100*(b.detection_confidence-a.detection_confidence):+.1f} pp" if a and b
                    else "Filtered only" if b else "Original only")
            for j, value in enumerate([f"#{i+1}", *[f"{x.detection_confidence:.1%}" if x else "—" for x in (a,b)], diff]):
                cell = QTableWidgetItem(value)
                cell.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
                self.table.setItem(i, j, cell)

    def pick(self, idx, ident):
        key = ("Before", "After")[idx]
        for i, row in enumerate(self.rows):
            if key in row and row[key].candidate_id == ident:
                self.table.selectRow(i)
                return

    def focus(self, i, *args):
        for view, key in zip(self.views, ("Before", "After")):
            candidate = self.rows[i].get(key) if i >= 0 else None
            view.set_selected_id(candidate.candidate_id if candidate else None)

    def done(self, code):
        self.worker.wait()
        super().done(code)
