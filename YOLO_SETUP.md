# YOLO person detection

Rescue Analysis defaults to a pretrained COCO YOLO11n person detector. Both photographs and recorded-video frames use the selected detector. Open Advanced settings to switch between YOLO and Traditional DIP, change confidence thresholds, compare original/Gaussian/CLAHE inputs, or enable overlapping tiles. Water Analysis remains a separate DIP experiment.

This is the current baseline before the proposed AquaRescue 2.0 redesign. Its model, processing methods and defaults may change following evaluation.

## Install and launch

From the project folder in Windows PowerShell, with Python 3.13 installed:

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-lock.txt --timeout 300 --retries 10
.\.venv\Scripts\python.exe -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu --timeout 300 --retries 10
.\.venv\Scripts\python.exe -m pip install -r requirements-yolo.txt --timeout 300 --retries 10
.\.venv\Scripts\python.exe -m pip check
```

If the project virtual environment and original dependencies already exist, use that environment and install the CPU Torch/Torchvision packages and `requirements-yolo.txt`. These commands do not require activating the environment or changing PowerShell execution policy. The original dependency lock remains unchanged; this setup is not a new fully pinned combined environment lock.

Download official detection weights into the expected location:

```powershell
New-Item -ItemType Directory -Force -Path models | Out-Null
Invoke-WebRequest -Uri 'https://github.com/ultralytics/assets/releases/download/v8.3.0/yolo11n.pt' -OutFile 'models\yolo11n.pt'
$aquaExpectedHash = '0ebbc80d4a7680d14987a577cd21342b65ecfd94632bd9a8da63ae6417644ee1'
if ((Get-FileHash -LiteralPath 'models\yolo11n.pt' -Algorithm SHA256).Hash -ne $aquaExpectedHash) { throw 'Model checksum mismatch; do not use this download.' }
.\.venv\Scripts\python.exe -m app.main
```

The expected SHA256 is also saved in `models/yolo11n.sha256`. The application uses local weights and explicitly selects CPU inference. It reports missing weights/packages rather than downloading a model or silently falling back to DIP. Installing a GPU package alone will not change this CPU setting. Training is not implemented in the desktop interface. Model and library licenses apply to their use and redistribution.

## Scores and review

The model has not been fine-tuned for this project or validated for flood survivors. All detections retain a human-review decision. Higher-confidence and needs-review bands use the model score and an adjustable review threshold, initially 0.60; these are not calibrated probabilities or human confirmation. No detections does not establish that nobody is present. Video frame counts do not establish unique people; existing tracking remains experimental.

YOLO filters for COCO class 0 (`person`) only. It does not explicitly classify debris or floating objects. The original image remains unchanged, and boxes map to original-image coordinates. The table, selected-person details and CSV/JSON exports distinguish model confidence from traditional DIP rule scores. Exports include confidence bands and the model path, while exported configuration records thresholds and preprocessing.

## Processing experiments

Keep original images as the baseline. CLAHE operates on LAB luminance with an 8x8 grid and clip limit 2. Gaussian filtering uses a 3x3 kernel. Optional tiles use 25% overlap plus a full-image pass, followed by global nonmaximum suppression. Tile-edge duplicates and suppression of nearby people remain possible.

These operations are experimental alternatives. Evaluate whether they improve detection rather than relying on a visible image change. Select confidence, review and IoU thresholds using labelled development scenes. Compare identical held-out scenes, keeping neighboring video frames in the same split. Record precision, recall, F1, counting error and processing time, including misses and false alarms. The GUI Evaluation tab measures water-mask agreement; it is not a YOLO accuracy dashboard.

## Software checks

```powershell
.\.venv\Scripts\python.exe -m pip check
.\.venv\Scripts\python.exe -m pytest
```

Mocked model tests verify software behavior. Real-model inference and labelled-scene evaluation are separate checks.

## Sources

- [Ultralytics YOLO11 documentation](https://docs.ultralytics.com/models/yolo11/)
- [Prediction documentation](https://docs.ultralytics.com/modes/predict/)
- [Official model download](https://github.com/ultralytics/assets/releases/download/v8.3.0/yolo11n.pt)
- [Original AquaRescue project](https://github.com/Husseinuahmedc/Aqua)
