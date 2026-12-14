# AquaRescue (v2.0) — Aerial & Flood Search-and-Rescue Person Detection

**AquaRescue** is a search-and-rescue (SAR) computer vision desktop application and continual fine-tuning pipeline designed to detect stranded victims and swimmers across floodwaters and high-altitude UAV imagery using **Ultralytics YOLO11n** paired with calibrated confidence triage and human-in-the-loop verification.

---

## Sequential Repository Structure

The repository is organized chronologically from curated datasets through multi-stage fine-tuning scripts, verified weights, evaluation benchmarks, and the desktop GUI:

| Stage | Path | Description |
| :--- | :--- | :--- |
| **01. Base Dataset** | `dataset/` | Initial curated flood-rescue dataset (`405` images, `2,089` person instances) with unified class `0: person` and fixed held-out test benchmark. |
| **02. Visual QC** | `dataset_preview/` | Sampled training frames with ground-truth bounding boxes exported for visual annotation verification. |
| **03. Pipeline Scripts** | `pipeline/` | Reproducible training & evaluation scripts:<br>• `01_clean_train_eval.py` — Initial flood fine-tuning (`v1`)<br>• `02_merge_and_finetune_v2.py` — Multi-source UAV + flood merging & continual fine-tuning (`v2`)<br>• `03_team_continue_train.py` — Sequential team continual training (`v3_ahmed` → `v4_ammer`) |
| **04. Model Checkpoints** | `models/` | Versioned model weights and cryptographic integrity check:<br>• `best_v1_initial.pt` — Preserved Phase 2B flood model (`v1`)<br>• `best_v2.pt` — Continual UAV + flood model (`v2`, **`91.03% mAP@50`**)<br>• `yolo11n.pt` & `yolo11n.sha256` — Active desktop app weights and SHA-256 verification digest |
| **05. Benchmarks** | `results/` | Quantitative evaluation reports (`evaluation_comparison.txt`, `evaluation_v2_comparison.txt`, and `team_progression_report.txt`). |
| **06. Desktop App** | `app/` & `core/` | Interactive SAR desktop application supporting still images, recorded UAV video, confidence triage, and CSV/JSON export. |
| **07. Tests & Tools** | `tests/` & `tools/` | Automated verification checks (`pytest`) and offline analysis utilities. |

---

## Multi-Stage Dataset Curation (`v1` → `v2`)

To overcome high-altitude scale drops and cluttered flood environments without losing earlier flood-debris knowledge, **Stage v2** merged three complementary sources into a unified single-class corpus (`0: person`):

1. **Stage v1 Flood Corpus:** Close- and mid-range flood victims amid debris and submerged vehicles (`405` images).
2. **YOLO Floods Relief:** Aerial flood-relief scenes with turbid water and structural clutter.
3. **SeaDronesSee (UAV):** High-altitude (`40m–120m`) overhead maritime swimmer imagery.

* **Curation Safeguards:** Automated label mapping (`person`, `human`, `swimmer`, `floater` → `0: person`), empty water background filtering, small-target preservation (`normalized area >= 0.00005`), and 4K frame downscaling (`max 1600px`) for Windows memory stability.
* **Merged Dataset Splits (`dataset_v2`):**
  * **Train:** `1,776` clean images
  * **Validation:** `460` images (`6,709` person instances)
  * **Held-Out Test:** `225` images (`3,342` person instances)
  * **Total Curated Corpus:** `2,461` verified SAR images

---

## Quantitative Benchmark Results (`Stage v2`)

* **Hardware & Training Profile:** NVIDIA GeForce RTX 3050 Laptop GPU (`6 GB VRAM`, CUDA `12.6`), `imgsz=960`, `batch=8`, AdamW optimizer, warm-started directly from `models/best_v1_initial.pt` (`3.37 GB` peak VRAM, **`7.6 ms`** GPU inference per image).
* **Active Application Weight SHA-256:** `52199766b1d183d2aeb45c5a443764484b98360eb3d358f5b16499fab7e6cee8`

### Three-Way Held-Out Test Comparison (`225` images, `3,342` victim instances)

| Metric | Pretrained (`YOLO11n`) | Stage v1 (`405 Floods`) | Stage v2 (`Merged UAV + Flood`) | Net Gain vs. Pretrained |
| :--- | :---: | :---: | :---: | :---: |
| **Precision** | `12.86%` | `25.43%` | **`90.06%`** | **`+77.20%`** |
| **Recall** | `43.00%` | `11.10%` | **`85.64%`** | **`+42.64%`** |
| **mAP@50** | `13.84%` | `11.35%` | **`91.03%`** | **`+77.19%`** |
| **mAP@50-95** | `4.37%` | `3.61%` | **`46.60%`** | **`+42.23%`** |

### Operational Calibration
* **Calibrated SAR Confidence (`0.25`):** Street-level defaults (`0.60`) miss small overhead swimmers (`<3%` frame area). Operating at `0.25` recovers distant and partially submerged victims while triaging detections into **Higher Confidence** and **Requires Human Review** bands.

---

## Team Continual Fine-Tuning Progression

Subsequent team stages build sequentially on top of prior checkpoints using **Data Replay** (`pipeline/03_team_continue_train.py`):

1. **Stage v2 (Hussein — Complete):** Merged UAV + Flood baseline (`models/best_v2.pt` — `91.03% mAP@50`).
2. **Stage v3 (Ahmed — Next):** Continual fine-tuning on `Drone People Flood` starting from `best_v2.pt` → `models/best_v3_ahmed.pt`.
3. **Stage v4 (Amir — Final):** Continual fine-tuning on `AFO` floating-object UAV dataset starting from `best_v3_ahmed.pt` → `models/best_v4_ammer.pt`.

---

## Quick Start

### 1. Launch the Desktop Application
```powershell
.\venv\Scripts\python.exe -m app.main
```

### 2. Run Multi-Source Merging & Continual Training (`Stage v2`)
```powershell
.\venv\Scripts\python.exe pipeline\02_merge_and_finetune_v2.py
```

### 3. Run Team Sequential Training (`Stage v3` / `Stage v4`)
Extract the new YOLOv11 dataset into `raw_datasets\new_stage`, then run:
```powershell
# Stage v3 (Ahmed - builds on Hussein's best_v2.pt)
.\venv\Scripts\python.exe pipeline\03_team_continue_train.py --stage v3_ahmed

# Stage v4 (Amir - builds on Ahmed's best_v3_ahmed.pt)
.\venv\Scripts\python.exe pipeline\03_team_continue_train.py --stage v4_ammer
```

### 4. Run Software Verification Checks
```powershell
.\venv\Scripts\python.exe -m pip check
.\venv\Scripts\python.exe -m pytest
```