# AquaRescue — YOLO baseline

AquaRescue is a local desktop prototype for reviewing people in aerial photographs and recorded videos. **Rescue Analysis defaults to a pretrained Ultralytics YOLO11n person detector.** It displays bounding boxes, detection scores, counts and review records. Traditional Digital Image Processing (DIP) candidate generation remains an alternative, with separate Water Analysis and water-mask Evaluation workspaces.

This snapshot preserves the current working baseline before the planned AquaRescue 2.0 redesign. It is based on [Husseinuahmedc/Aqua](https://github.com/Husseinuahmedc/Aqua), with the local YOLO integration and startup fixes added. The earlier product description in `PRODUCT.md` describes the original DIP prototype.

## Windows setup

The local YOLO baseline has been exercised on Windows with Python 3.13. Use the commands below from the project folder in PowerShell. They call the virtual environment directly, so activation and execution-policy changes are unnecessary.

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-lock.txt --timeout 300 --retries 10
.\.venv\Scripts\python.exe -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu --timeout 300 --retries 10
.\.venv\Scripts\python.exe -m pip install -r requirements-yolo.txt --timeout 300 --retries 10
.\.venv\Scripts\python.exe -m pip check
```

`requirements-lock.txt` preserves the original project's pinned dependencies; `requirements-yolo.txt` adds the pinned Ultralytics version. PyTorch and Torchvision are installed from the official CPU index. The application's current detector explicitly uses CPU inference, even on a computer with an NVIDIA GPU. This is not a GPU-training setup.

Download the official detection weights and verify the file:

```powershell
New-Item -ItemType Directory -Force -Path models | Out-Null
Invoke-WebRequest -Uri 'https://github.com/ultralytics/assets/releases/download/v8.3.0/yolo11n.pt' -OutFile 'models\yolo11n.pt'
$aquaExpectedHash = '0ebbc80d4a7680d14987a577cd21342b65ecfd94632bd9a8da63ae6417644ee1'
if ((Get-FileHash -LiteralPath 'models\yolo11n.pt' -Algorithm SHA256).Hash -ne $aquaExpectedHash) { throw 'Model checksum mismatch; do not use this download.' }
```

Model weights and datasets are not downloaded by the app. The app reports a missing model or missing packages rather than silently switching to DIP. Model and library licenses apply to their use and redistribution. See [YOLO_SETUP.md](YOLO_SETUP.md) for settings, output interpretation and experiments.

## Run and use

```powershell
.\.venv\Scripts\python.exe -m app.main
```

1. In **Rescue Analysis**, open a photograph or recorded video and click **Analyze**.
2. Compare the original image/frame with the highlighted detections and inspect the candidate table.
3. Select a detection to inspect its confidence and details, record a human review decision, and export review records to CSV or JSON.
4. Open **Advanced settings** to select YOLO or Traditional DIP, adjust thresholds, compare original/Gaussian/CLAHE inputs, or enable overlapping tiles for small people.

YOLO detects the `person` class only. Traditional DIP produces heuristic Potential Person, Floating Object and Unknown Candidate regions. **Water Analysis** performs separate water-region experiments. **Evaluation** compares water masks with reference masks; it does not measure YOLO person-detection accuracy.

## Interpretation and limitations

- YOLO11n is pretrained on COCO. No project fine-tuning or dataset-level flood-survivor accuracy has been established.
- Confidence scores and higher-confidence/review bands are not calibrated probabilities of a person being a survivor. A human review decision is separate from the model prediction.
- DIP rule scores describe heuristic measurements and are not model-confidence probabilities. Enhancement and tiling require controlled evaluation; their presence does not establish improvement.
- Counts over video frames are not unique-person totals. Tracking is experimental. No detections does not establish that a scene contains nobody.
- People can be missed, and debris or other objects can cause false detections. Results support review rather than establish rescue status.
- Video support depends on the local OpenCV codecs. Water coverage is a pixel percentage, not geographic area or proof of flooding.

## Software checks

```powershell
.\.venv\Scripts\python.exe -m pytest
```

The tests cover software behavior, including mocked YOLO outputs. They do not establish detector accuracy. Run real-image checks and a labelled, independently held-out evaluation before making performance claims.
