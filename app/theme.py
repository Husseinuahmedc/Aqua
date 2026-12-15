"""AquaRescue precision dark tactical workstation theme and vector icons."""

from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QColor, QIcon, QPainter, QPainterPath, QPen, QPixmap
from PySide6.QtWidgets import QApplication


COLORS = {
    # AquaRescue Primary Tokens
    "bg_obsidian": "#0C1923",
    "bg_surface": "#122431",
    "bg_control": "#1C3342",
    "bg_control_hover": "#1B2C37",
    "border_hairline": "#284252",
    "border_active": "#2B4150",
    "teal": "#35D3BC",
    "teal_hover": "#14B8A6",
    "teal_pressed": "#0D9488",
    "teal_soft": "rgba(14, 165, 164, 0.16)",
    "emerald": "#10B981",
    "emerald_soft": "rgba(16, 185, 129, 0.15)",
    "amber": "#F59E0B",
    "amber_soft": "rgba(245, 158, 11, 0.15)",
    "danger": "#EF4444",
    "danger_soft": "rgba(239, 68, 68, 0.14)",
    "text_primary": "#F1F5F9",
    "text_secondary": "#94A3B8",
    "text_muted": "#98ABBC",
    "cyan_telemetry": "#38BDF8",
    # Backward-compatible aliases for preserved components
    "canvas": "#0C1923",
    "surface": "#122431",
    "side_surface": "#1C3342",
    "ink": "#F1F5F9",
    "muted": "#98ABBC",
    "border": "#284252",
    "accent": "#35D3BC",
    "accent_hover": "#14B8A6",
    "accent_soft": "#162A30",
    "caution": "#F59E0B",
    "caution_surface": "#251E13",
    "error": "#EF4444",
    "success": "#10B981",
    "disabled_surface": "#0E161C",
    "pressed_surface": "#1A333A",
    "header": "#122431",
    "header_text": "#F1F5F9",
    "header_secondary": "#94A3B8",
}

UI_FONT_FAMILY = '"Segoe UI", "Plus Jakarta Sans", sans-serif'
MONO_FONT_FAMILY = '"Segoe UI"'


def create_sar_app_icon(size: int = 64) -> QIcon:
    """Render a crisp vector radar-wave reticle icon as a QIcon."""
    icon = QIcon()
    for px in (16, 24, 32, 48, 64, size):
        pixmap = QPixmap(px, px)
        pixmap.fill(Qt.GlobalColor.transparent)
        painter = QPainter(pixmap)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)

        # Rounded obsidian badge background
        margin = px * 0.06
        rect = QRectF(margin, margin, px - 2 * margin, px - 2 * margin)
        painter.setBrush(QColor("#0C1923"))
        painter.setPen(QPen(QColor("#284252"), max(1.0, px * 0.04)))
        painter.drawRoundedRect(rect, px * 0.22, px * 0.22)

        # Radar arcs
        cx, cy = px * 0.5, px * 0.56
        for frac, alpha in ((0.22, 230), (0.36, 150)):
            r = px * frac
            pen = QPen(QColor(14, 165, 164, alpha), max(1.2, px * 0.065), Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap)
            painter.setPen(pen)
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.drawArc(QRectF(cx - r, cy - r, 2 * r, 2 * r), 25 * 16, 130 * 16)

        # Water horizon wave
        wave = QPainterPath()
        y_base = px * 0.70
        wave.moveTo(px * 0.20, y_base)
        wave.cubicTo(
            QPointF(px * 0.35, y_base - px * 0.08),
            QPointF(px * 0.45, y_base + px * 0.08),
            QPointF(px * 0.58, y_base),
        )
        wave.cubicTo(
            QPointF(px * 0.68, y_base - px * 0.06),
            QPointF(px * 0.75, y_base + px * 0.04),
            QPointF(px * 0.80, y_base - px * 0.02),
        )
        painter.setPen(QPen(QColor("#14B8A6"), max(1.2, px * 0.065), Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
        painter.drawPath(wave)

        # Center target dot
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QColor("#10B981"))
        dot_r = max(1.2, px * 0.06)
        painter.drawEllipse(QPointF(cx, cy), dot_r, dot_r)
        painter.end()
        icon.addPixmap(pixmap)
    return icon


def apply_application_theme(application: QApplication) -> None:
    """Apply the AquaRescue precision dark tactical theme to Qt."""
    application.setStyle("Fusion")
    application.setStyleSheet(
        f"""
        QMainWindow, QWidget {{
            background-color: {COLORS['bg_obsidian']};
            color: {COLORS['text_primary']};
            font-family: {UI_FONT_FAMILY};
            font-size: 14px;
        }}
        QLabel {{
            background: transparent;
            color: {COLORS['text_primary']};
        }}
        QLabel#mutedText {{
            color: {COLORS['text_muted']};
        }}
        QLabel#monoTelemetry {{
            font-family: {MONO_FONT_FAMILY};
            color: {COLORS['text_secondary']};
        }}
        QWidget#topCommandBar {{
            background-color: {COLORS['bg_surface']};
            border-bottom: 1px solid {COLORS['border_hairline']};
        }}
        QLabel#brandTitle {{
            font-size: 14px;
            font-weight: 700;
            letter-spacing: 0.8px;
            color: {COLORS['text_primary']};
        }}
        QLabel#brandBadge {{
            font-family: {MONO_FONT_FAMILY};
            font-size: 10px;
            font-weight: 600;
            letter-spacing: 0.9px;
            color: {COLORS['text_secondary']};
            background-color: {COLORS['bg_control']};
            border: 1px solid {COLORS['border_hairline']};
            border-radius: 8px;
            padding: 3px 7px;
        }}
        QFrame#profileSwitcher {{
            background-color: {COLORS['bg_obsidian']};
            border: 1px solid {COLORS['border_hairline']};
            border-radius: 5px;
        }}
        QPushButton#profileSegment {{
            background-color: transparent;
            color: {COLORS['text_muted']};
            border: 1px solid transparent;
            border-radius: 8px;
            padding: 4px 10px;
            font-size: 13px;
            font-weight: 600;
            min-height: 20px;
        }}
        QPushButton#profileSegment:hover {{
            color: {COLORS['text_primary']};
            background-color: {COLORS['bg_control']};
        }}
        QPushButton#profileSegment:checked {{
            background-color: {COLORS['bg_control']};
            color: {COLORS['teal_hover']};
            border: 1px solid {COLORS['teal']};
        }}
        QFrame#telemetryPill {{
            background-color: {COLORS['bg_control']};
            border: 1px solid {COLORS['border_hairline']};
            border-radius: 5px;
        }}
        QPushButton {{
            background-color: {COLORS['bg_control']};
            color: {COLORS['text_primary']};
            border: 1px solid {COLORS['border_hairline']};
            border-radius: 8px;
            padding: 5px 11px;
            font-weight: 600;
            min-height: 20px;
        }}
        QPushButton:hover {{
            background-color: {COLORS['bg_control_hover']};
            border-color: {COLORS['border_active']};
        }}
        QPushButton:pressed {{
            background-color: {COLORS['bg_surface']};
        }}
        QPushButton:checked {{
            background-color: rgba(14, 165, 164, 0.16);
            color: {COLORS['teal_hover']};
            border-color: {COLORS['teal']};
        }}
        QPushButton:disabled {{
            background-color: {COLORS['disabled_surface']};
            color: {COLORS['text_muted']};
            border-color: {COLORS['border_hairline']};
        }}
        QPushButton#primaryAction {{
            background-color: {COLORS['teal']};
            color: #061316;
            border: 1px solid {COLORS['teal']};
            font-weight: 700;
            padding: 5px 14px;
        }}
        QPushButton#primaryAction:hover {{
            background-color: {COLORS['teal_hover']};
            border-color: {COLORS['teal_hover']};
        }}
        QPushButton#primaryAction:pressed {{
            background-color: {COLORS['teal_pressed']};
        }}
        QPushButton#primaryAction:disabled {{
            background-color: #13393B;
            color: #4D7375;
            border-color: #19474A;
        }}
        QPushButton#cancelAction {{
            background-color: rgba(239, 68, 68, 0.16);
            color: #FCA5A5;
            border: 1px solid {COLORS['danger']};
            font-weight: 700;
            padding: 5px 12px;
        }}
        QPushButton#cancelAction:hover {{
            background-color: rgba(239, 68, 68, 0.28);
        }}
        QWidget#metadataStrip {{
            background-color: #0E171D;
            border-bottom: 1px solid {COLORS['border_hairline']};
        }}
        QWidget#bottomControlBar {{
            background-color: {COLORS['bg_surface']};
            border-top: 1px solid {COLORS['border_hairline']};
        }}
        QWidget#bottomControlBar QPushButton {{
            padding: 4px 8px;
            font-size: 13px;
            min-height: 18px;
        }}
        QWidget#triageSidebar {{
            background-color: {COLORS['bg_surface']};
            border-left: 1px solid {COLORS['border_hairline']};
        }}
        QFrame#kpiCard {{
            background-color: {COLORS['bg_control']};
            border: 1px solid {COLORS['border_hairline']};
            border-radius: 5px;
        }}
        QPushButton#filterTab {{
            background-color: transparent;
            color: {COLORS['text_muted']};
            border: none;
            border-bottom: 2px solid transparent;
            border-radius: 0px;
            padding: 6px 8px;
            font-size: 13px;
            font-weight: 600;
        }}
        QPushButton#filterTab:hover {{
            color: {COLORS['text_primary']};
        }}
        QPushButton#filterTab:checked {{
            background-color: transparent;
            color: {COLORS['text_primary']};
            border: none;
            border-bottom: 2px solid {COLORS['teal']};
        }}
        QFrame#targetRow {{
            background-color: {COLORS['bg_surface']};
            border-bottom: 1px solid {COLORS['border_hairline']};
        }}
        QFrame#targetRow[selected="true"] {{
            background-color: {COLORS['bg_control']};
            border-left: 2px solid {COLORS['teal']};
        }}
        QFrame#loupeBox {{
            background-color: {COLORS['bg_obsidian']};
            border: 1px solid {COLORS['border_hairline']};
            border-radius: 8px;
        }}
        QPushButton#confirmBtn {{
            background-color: rgba(16, 185, 129, 0.14);
            color: {COLORS['emerald']};
            border: 1px solid {COLORS['emerald']};
            border-radius: 8px;
            padding: 4px 8px;
            font-size: 13px;
            font-weight: 700;
        }}
        QPushButton#confirmBtn:hover {{
            background-color: rgba(16, 185, 129, 0.25);
        }}
        QPushButton#dismissBtn {{
            background-color: {COLORS['bg_obsidian']};
            color: {COLORS['text_secondary']};
            border: 1px solid {COLORS['border_hairline']};
            border-radius: 8px;
            padding: 4px 8px;
            font-size: 13px;
            font-weight: 600;
        }}
        QPushButton#dismissBtn:hover {{
            color: #FCA5A5;
            border-color: {COLORS['danger']};
            background-color: rgba(239, 68, 68, 0.14);
        }}
        QWidget#exportFooter {{
            background-color: {COLORS['bg_surface']};
            border-top: 1px solid {COLORS['border_hairline']};
        }}
        QPushButton#exportCsvBtn {{
            background-color: {COLORS['bg_control']};
            color: {COLORS['teal_hover']};
            border: 1px solid {COLORS['teal']};
            border-radius: 8px;
            padding: 7px 12px;
            font-weight: 700;
        }}
        QPushButton#exportCsvBtn:hover {{
            background-color: rgba(14, 165, 164, 0.16);
        }}
        QPushButton#exportCsvBtn:disabled {{
            background-color: {COLORS['disabled_surface']};
            color: {COLORS['text_muted']};
            border-color: {COLORS['border_hairline']};
        }}
        QScrollArea {{
            border: none;
            background-color: {COLORS['bg_surface']};
        }}
        QScrollArea > QWidget > QWidget {{
            background-color: {COLORS['bg_surface']};
        }}
        QScrollBar:vertical {{
            background: {COLORS['bg_surface']};
            width: 8px;
            margin: 0px;
        }}
        QScrollBar::handle:vertical {{
            background: {COLORS['border_hairline']};
            border-radius: 8px;
            min-height: 24px;
        }}
        QScrollBar::handle:vertical:hover {{
            background: {COLORS['border_active']};
        }}
        QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {{
            height: 0px;
        }}
        QToolTip {{
            background-color: {COLORS['bg_control']};
            color: {COLORS['text_primary']};
            border: 1px solid {COLORS['border_active']};
            padding: 6px 8px;
            font-family: {MONO_FONT_FAMILY};
            font-size: 13px;
        }}
        QMessageBox {{
            background-color: {COLORS['bg_surface']};
            color: {COLORS['text_primary']};
        }}
        """
    )

    application.setStyleSheet(application.styleSheet() + """
        QWidget#topCommandBar { background:#f8fafc; border-bottom:1px solid #dae3e9; }
        #topCommandBar QLabel#brandTitle {color:#12333b;font-size:20px; letter-spacing:0px;}
        #topCommandBar QPushButton {min-height:24px; border:1px solid #c9d6dc; background:white;color:#213941;padding:5px 18px;border-radius:9px;}
        #topCommandBar QPushButton:hover {background:#e2efef;}
        #topCommandBar QPushButton#primaryAction {background:#087a71;color:white;border-color:#087a71;}
        #topCommandBar QPushButton#primaryAction:hover {background:#07665e;}
        #topCommandBar QPushButton#cancelAction {background:#fee2e2;color:#991b1b;}
        #topCommandBar QFrame#telemetryPill {border:0;background:#e3eeec;}
        #topCommandBar QFrame#telemetryPill QLabel {color:#155e54;}
        #filmstrip, #bottomControlBar, #metadataStrip {background:#16212c;border:none;}
        #filmstrip QLabel {color:#cedbe2;font-size:12px;}
        #filmstrip QToolButton {background:#202f3a;color:#d0dae1;border:2px solid transparent;border-radius:8px;font-size:12px;}
        #filmstrip QToolButton:checked {background:#163e40;color:#89f7df;border-color:#3ed9bc;font-weight:600;}
        #filmstrip QToolButton:hover {border-color:#8cd5ce;}
        #filmstrip QSlider::groove:horizontal {height:5px;border-radius:2px;background:#405261;}
        #filmstrip QSlider::sub-page:horizontal {background:#34d5b6;}
        #filmstrip QSlider::handle:horizontal {width:14px;margin:-5px 0;background:#f2fafa;border-radius:7px;}
        #welcome {background:#122431;border:1px solid #30515b;border-radius:24px;}
        #welcome QPushButton {border-radius:10px;}
        #bottomControlBar QPushButton {padding:4px 7px; font-size:12px;}
        #triageSidebar QPushButton#filterTab {padding:4px 6px;}
        #triageSidebar QFrame#targetRow {border-radius:9px;}
    """)
