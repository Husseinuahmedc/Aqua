"""AquaRescue 2.0 desktop application entry point."""

import ctypes
import logging
import os
from pathlib import Path
import sys
import tempfile

from core.resources import is_frozen


def _configure_frozen_stdio_and_logging() -> None:
    """Prevent NoneType stdout/stderr crashes in --noconsole PyInstaller builds."""
    if sys.stdout is None:
        sys.stdout = open(os.devnull, "w", encoding="utf-8")
    if sys.stderr is None:
        sys.stderr = open(os.devnull, "w", encoding="utf-8")

    handlers: list[logging.Handler] = []
    if is_frozen():
        log_dir = Path(os.environ.get("LOCALAPPDATA") or tempfile.gettempdir()) / "AquaRescue"
        log_dir.mkdir(parents=True, exist_ok=True)
        handlers.append(logging.FileHandler(log_dir / "aquarescue.log", encoding="utf-8"))
    else:
        handlers.append(logging.StreamHandler())

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        handlers=handlers,
    )


def _set_windows_app_id() -> None:
    if sys.platform == "win32":
        try:
            ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID(
                "AquaRescue.2.0"
            )
        except Exception:
            pass


def main() -> int:
    """Create and run the AquaRescue 2.0 AquaRescue workstation."""
    os.environ.setdefault("YOLO_AUTOINSTALL", "false")
    os.environ.setdefault("YOLO_OFFLINE", "true")
    _configure_frozen_stdio_and_logging()
    _set_windows_app_id()

    from PySide6.QtGui import QFont
    from PySide6.QtWidgets import QApplication, QStyleFactory

    from app.theme import apply_application_theme, create_sar_app_icon
    from app.window import AquaRescueWindow

    style_override = os.environ.get("QT_STYLE_OVERRIDE")
    available_styles = {name.casefold() for name in QStyleFactory.keys()}
    if style_override and style_override.casefold() not in available_styles:
        logging.warning(
            "Qt style override %r is unavailable; AquaRescue will use Fusion.",
            style_override,
        )
        os.environ.pop("QT_STYLE_OVERRIDE", None)

    existing_app = QApplication.instance()
    application = (
        existing_app
        if isinstance(existing_app, QApplication)
        else QApplication(sys.argv)
    )
    application.setApplicationName("AquaRescue 2.0")
    application.setOrganizationName("AquaRescue")
    application.setWindowIcon(create_sar_app_icon())
    application.setFont(QFont("Segoe UI", 10))
    apply_application_theme(application)

    window = AquaRescueWindow()
    window.show()
    return application.exec()


if __name__ == "__main__":
    raise SystemExit(main())
