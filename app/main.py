"""AquaRescue 2.4 desktop application entry point."""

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
    """Create and run the AquaRescue 2.4 AquaRescue workstation."""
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
    application.setApplicationName("AquaRescue 2.4")
    application.setOrganizationName("AquaRescue")
    application.setWindowIcon(create_sar_app_icon())
    application.setFont(QFont("Segoe UI", 10))
    apply_application_theme(application)

    if "--self-test" in sys.argv:
        try:
            logging.info("Opening test window")
            window = AquaRescueWindow()
            window.close()
            import torch
            import torchvision
            import numpy as np
            from app.components.sar_models import STANDARD_FLOOD_PROFILE
            from core.rescue.yolo_detector import detect_people_rgb
            from core.preprocessing.flood import FILTERS, enhance
            logging.info("Checking native NMS")
            keep = torchvision.ops.nms(torch.tensor([[0.,0.,8.,8.],[0.,0.,8.,8.]]),
                                       torch.tensor([0.9, 0.8]), 0.5)
            if keep.tolist() != [0]:
                raise RuntimeError("Native NMS failed")
            sample = np.zeros((480, 640, 3), np.uint8)
            if "--sample" in sys.argv:
                import cv2
                sample = cv2.cvtColor(cv2.imread(sys.argv[sys.argv.index("--sample")+1]), cv2.COLOR_BGR2RGB)
            from app.components.filter_impact import FilterDialog
            for key in FILTERS:
                enhance(sample, key)
            logging.info("Running V2")
            detections = detect_people_rgb(sample, image_id="check", frame_index=0,
                                            config=STANDARD_FLOOD_PROFILE.to_rescue_config())
            from app.components.comparison import MODELS, predict
            for name in MODELS:
                boxes = predict(sample, name)
                logging.info("Tested %s with %d detections", name, len(boxes))
            logging.info("Self-test passed. Native NMS and inference completed with %d candidates", len(detections))
            if "--sample" in sys.argv and not detections:
                return 3
            return 0
        except Exception:
            logging.exception("Portable inference self-test failed")
            return 2

    window = AquaRescueWindow()
    window.show()
    return application.exec()


if __name__ == "__main__":
    from multiprocessing import freeze_support
    freeze_support()
    if "--self-test" in sys.argv:
        import faulthandler
        trace = Path(os.environ.get("LOCALAPPDATA") or tempfile.gettempdir()) / "AquaRescue"
        trace.mkdir(exist_ok=True, parents=True)
        diagnostic = (trace / "diagnostics.log").open("w")
        faulthandler.dump_traceback_later(35, repeat=True, file=diagnostic)
        os.environ["QT_QPA_PLATFORM"] = "offscreen"
        os.environ.setdefault("OMP_NUM_THREADS", "2")

    raise SystemExit(main())
