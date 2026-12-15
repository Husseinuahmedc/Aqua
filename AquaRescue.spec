# -*- mode: python ; coding: utf-8 -*-
"""PyInstaller spec for AquaRescue 2.4 standalone Windows build."""

import os
from pathlib import Path
from PyInstaller.utils.hooks import collect_data_files, collect_submodules

os.environ["YOLO_AUTOINSTALL"] = "false"
os.environ["YOLO_OFFLINE"] = "true"

PROJECT_ROOT = Path(SPECPATH)

datas = [
    (str(PROJECT_ROOT / "models" / "yolo11n.pt"), "models"),
    (str(PROJECT_ROOT / "models" / "yolo11n.sha256"), "models"),
]
for name in ("baseline", "best_v1_initial", "best_v3_cloud", "best_amir"):
    for suffix in (".pt", ".sha256"):
        datas.append((str(PROJECT_ROOT / "models" / (name + suffix)), "models"))
datas += collect_data_files("ultralytics")

hiddenimports = [
    *collect_submodules(
        "ultralytics",
        filter=lambda name: not any(
            skip in name for skip in (".trackers", ".solutions", ".hub")
        ),
    ),
    "cv2",
    "numpy",
    "pandas",
    "PIL",
    "scipy",
    "PySide6.QtCore",
    "PySide6.QtGui",
    "PySide6.QtWidgets",
]

excludes = [
    "pytest",
    "PySide6.Qt3DAnimation",
    "PySide6.Qt3DCore",
    "PySide6.Qt3DExtras",
    "PySide6.Qt3DInput",
    "PySide6.Qt3DLogic",
    "PySide6.Qt3DRender",
    "PySide6.QtCharts",
    "PySide6.QtDataVisualization",
    "PySide6.QtDesigner",
    "PySide6.QtHelp",
    "PySide6.QtMultimedia",
    "PySide6.QtMultimediaWidgets",
    "PySide6.QtPdf",
    "PySide6.QtPdfWidgets",
    "PySide6.QtQml",
    "PySide6.QtQuick",
    "PySide6.QtQuick3D",
    "PySide6.QtQuickWidgets",
    "PySide6.QtWebEngineCore",
    "PySide6.QtWebEngineQuick",
    "PySide6.QtWebEngineWidgets",
]

# Torchvision loads its native ops by filename. Both _C and _C_stable exist across releases.
from importlib.util import find_spec
from PyInstaller.utils.hooks import copy_metadata
tv = Path(find_spec("torchvision").origin).parent
extensions = [(str(p), "torchvision") for p in tv.glob("*.pyd")]
if not any(tv.glob("_C*.pyd")):
    raise RuntimeError("Torchvision native operations are missing")
datas += copy_metadata("torchvision") + copy_metadata("torch") + copy_metadata("ultralytics")

a = Analysis(
    [str(PROJECT_ROOT / "app" / "main.py")],
    pathex=[str(PROJECT_ROOT)],
    binaries=extensions,
    datas=datas,
    hiddenimports=hiddenimports,
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=excludes,
    noarchive=False,
    optimize=0,
)

pyz = PYZ(a.pure)

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name="AquaRescue",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    console=False,  # Equivalent to --noconsole --windowed (zero terminal window)
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
    icon=str(PROJECT_ROOT / "assets" / "aquarescue.ico"),
)

coll = COLLECT(
    exe,
    a.binaries,
    a.datas,
    strip=False,
    upx=False,
    upx_exclude=[],
    name="AquaRescue",
)
