@echo off
setlocal enabledelayedexpansion

echo ============================================================================
echo   Building AquaRescue 2.4 Standalone Windows Executable
echo ============================================================================

cd /d "%~dp0"

if not exist ".\venv\Scripts\python.exe" (
    echo [ERROR] Virtual environment not found at .\venv\Scripts\python.exe
    exit /b 1
)

if not exist "models\yolo11n.pt" (
    echo [ERROR] Model weights missing: models\yolo11n.pt
    exit /b 1
)

if not exist "models\yolo11n.sha256" (
    echo [ERROR] Model SHA-256 digest missing: models\yolo11n.sha256
    exit /b 1
)

echo [1/3] Running PyInstaller (--noconsole --windowed via AquaRescue.spec)...
.\venv\Scripts\python.exe -m PyInstaller --noconfirm --clean AquaRescue.spec
if errorlevel 1 (
    echo [ERROR] PyInstaller build failed.
    exit /b 1
)

echo [2/3] Verifying bundled model weights and SHA-256 file...
if not exist "dist\AquaRescue\AquaRescue.exe" (
    echo [ERROR] Output binary missing: dist\AquaRescue\AquaRescue.exe
    exit /b 1
)
if not exist "dist\AquaRescue\_internal\models\yolo11n.pt" (
    echo [ERROR] Bundled weights missing from _internal\models\yolo11n.pt
    exit /b 1
)
if not exist "dist\AquaRescue\_internal\models\yolo11n.sha256" (
    echo [ERROR] Bundled SHA-256 missing from _internal\models\yolo11n.sha256
    exit /b 1
)

echo [3/3] Build succeeded!
echo Standalone executable ready: dist\AquaRescue\AquaRescue.exe
exit /b 0
