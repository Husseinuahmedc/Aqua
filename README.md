# AquaRescue (v1.5) — Flood & Water Rescue Person Detection

**AquaRescue** is a search-and-rescue computer vision desktop application and training pipeline designed to detect stranded people in floodwaters and aerial imagery using **Ultralytics YOLO11n** alongside optional Digital Image Processing (DIP) context and human-in-the-loop review.

---

## Sequential Repository Structure

The repository is organized sequentially from curated dataset splits through training, fine-tuned weights, evaluation metrics, and the desktop application:

| Stage | Path | Description |
| :--- | :--- | :--- |
| **01. Dataset** | `dataset/` | Cleaned YOLOv11 flood-rescue dataset (`train`, `valid`, `test`) with unified class `0: person` and relative `data.yaml`. |
| **02. Visual QC** | `dataset_preview/` | Sampled training images with ground-truth bounding boxes exported for visual label verification. |
| **03. Pipeline** | `pipeline/01_clean_train_eval.py` | End-to-end Python script for GPU verification, dataset filtering, preview generation, fine-tuning, and evaluation. |
| **04. Weights** | `models/best.pt` & `models/yolo11n.pt` | Fine-tuned YOLO11n weights trained locally on NVIDIA RTX 3050, verified with `models/yolo11n.sha256`. |
| **05. Benchmarks** | `results/evaluation_comparison.txt` | Quantitative comparison report (Pretrained `YOLO11n` vs. Fine-Tuned `AquaRescue`) on the held-out `test` split. |
| **06. Desktop GUI** | `app/` & `core/` | Interactive search-and-rescue analysis application supporting still images, recorded videos, confidence triage, and CSV/JSON export. |
| **07. Tests & Tools** | `tests/` & `tools/` | Automated software checks (`pytest`) and offline evaluation utilities. |

---

## Dataset Curation Summary

* **Task & Class Definition:** Single-class human detection (`0: person`) tailored for flood and water-rescue scenes.
* **Automated Filtering (`Stage 2`):** Removed empty water background images and filtered out noisy/ambiguous micro-boxes (`normalized area < 0.00015`).
* **Final Curated Splits:**
  * **Train:** `339` images
  * **Validation:** `51` images
  * **Test (Held-Out):** `15` images (`60` person instances)
  * **Total:** `405` verified flood images containing `2,089` person annotations

---

## Training & Evaluation Results (Phase 2B)

* **Hardware & Config:** NVIDIA GeForce RTX 3050 Laptop GPU (`6 GB VRAM`, CUDA `12.6`), `imgsz=960`, `batch=8`, `50 epochs`, AdamW optimizer (`2.88 GB` peak VRAM, `10.2 ms` GPU inference per frame).
* **Held-Out Test Benchmark (`15` scenes, `60` instances):**

| Metric | Pretrained (`YOLO11n`) | Fine-Tuned (`AquaRescue`) | Change |
| :--- | :---: | :---: | :---: |
| **Precision** | `79.82%` | **`80.96%`** | `+1.14%` |
| **mAP@50-95** | `33.87%` | **`34.77%`** | `+0.90%` |
| **mAP@50** | `82.29%` | `74.53%` | `-7.76%` |
| **Recall** | `72.53%` | `63.80%` | `-8.73%` |

### Operational Calibration Notes
* **Confidence Threshold (`0.25`):** Standard street-level thresholds (`0.60`) miss small aerial victims. Calibrating the desktop GUI detector to `0.25` recovers distant and partially submerged survivors while separating detections into **Higher Confidence** and **Needs Closer Review** bands for human verification.
* **Optional Tiling:** Enabling **25% Overlapping Tiles** in *Advanced settings* improves small-target sensitivity on wide-area UAV frames.

---

## Quick Start

### 1. Launch the Desktop Application
From the project root in Windows PowerShell:

```powershell
.\venv\Scripts\python.exe -m app.main
```

### 2. Re-Run the Automated Cleaning, Training & Evaluation Pipeline
```powershell
.\venv\Scripts\python.exe pipeline\01_clean_train_eval.py
```

### 3. Run Software Verification Checks
```powershell
.\venv\Scripts\python.exe -m pip check
.\venv\Scripts\python.exe -m pytest
```