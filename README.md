# AquaRescue 2.0

**Hussein Ahmed** · [Husseinuahmedc/Aqua](https://github.com/Husseinuahmedc/Aqua/tree/version-1.5) · `version-1.5`

AquaRescue helps an operator find and review possible people in aerial flood images and video. The PySide6 desktop app runs YOLO11n locally. **V2 is the deployed checkpoint** after scoring 91.03% mAP@50 on the mixed test. A frame with no detections can still contain people.

[PowerPoint](docs/AquaRescue_Hussein_Presentation.pptx) · [Offline HTML deck](docs/AquaRescue_Hussein_Presentation.html) · [Benchmarks and architecture](docs/BENCHMARKS_AND_ARCHITECTURE.md)

## Run on Windows

From the repository root with the project virtual environment installed, launch the interface with the following command.

```powershell
.\venv\Scripts\python.exe -m app.main
```

1. Choose **Open Image** or **Open Video**. Start with **Flood Mode (0.25)**. Try **Small Swimmer (0.20 + Tile)** for distant people.
2. Select **Analyze**. Video adds playback, a timeline and **Next Person →**.
3. Inspect **Zoom Preview (4×)**, **Show Original** and **Enhance Contrast**. Green indicates confidence at or above 50%. Amber marks lower scores. Both require review.
4. Choose **Confirm** or **Remove**. Use **Save Image** for an annotated frame or **Save Report (CSV)** for retained detections. Video rows can repeat a person across frames.

## Test, build and launch

```powershell
.\venv\Scripts\python.exe -m pytest -q
cmd /c build_exe.bat
.\dist\AquaRescue\AquaRescue.exe
```

Local verification returned **147 passed**. The windowed build uses `console=False`. Distribute the full `dist\AquaRescue` directory, including `_internal`.

## Repository guide

| Path | Role |
| --- | --- |
| `pipeline/01_clean_train_eval.py` | Clean flood labels, train V1 and evaluate it |
| `pipeline/02_merge_and_finetune_v2.py` | Merge sources, continue from V1 and compare three checkpoints |
| `pipeline/prepare_cloud_zip.py` | Prepare cloud inputs and limit large image dimensions |
| `models/` | Checkpoints and the deployment digest |
| `results/` | Recorded comparisons for each stage |
| `app/` | Desktop controls, background workers, review queue and exports |
| `core/` | Detection, image processing, visualization and resource paths |
| `tests/` | Unit, integration and GUI checks |
| `docs/` | Presentation and technical reference |
| `AquaRescue.spec`, `build_exe.bat` | PyInstaller configuration and Windows build checks |

## Data and training

| Stage | Inputs | Procedure |
| --- | --- | --- |
| Pretrained | COCO YOLO11n | Evaluate person detections before adaptation. |
| V1 | 405 curated flood images, 2,089 person instances | Train for 50 epochs at 960 px on an RTX 3050 laptop GPU with 6 GB. Archive as `models/best_v1_initial.pt`. |
| V2 | Original floods, YOLO Floods Relief and SeaDronesSee | Start from V1. Retain flood examples and add maritime views from 40–120 m. Save `models/best_v2.pt`. |
| V3 Cloud | Imported checkpoint `exp.pt` | Compare `models/best_v3_cloud.pt` with V2 on the fixed mixed test before considering replacement. |

The curation scripts map human labels to `0: person`, prefix filenames by source and produce previews for visual checks. The repository inventory records 2,461 images after merging. Only the training partition supplies weight updates.

| Partition | Images | Purpose |
| --- | ---: | --- |
| Train | 1,776 | Fit model weights |
| Validation | 460 | Monitor training and tune settings |
| Test | 225 | Compare checkpoints on the same 3,342 labeled people |

Corpus totals and flight heights come from the repository inventory at commit `799e1db`. The evaluation reports below supply measured performance.

## Evaluation results

### Original flood test

The first test includes 15 images and 60 person instances. V1 raised precision by 1.14 percentage points but reduced recall by 8.73 points. These aggregate numbers cannot establish whether the model stopped flagging submerged vehicles.

| Checkpoint | Precision | Recall | mAP@50 | mAP@50–95 |
| --- | --- | --- | --- | --- |
| Pretrained | 79.82% | 72.53% | 82.29% | 33.87% |
| V1 | 80.96% | 63.80% | 74.53% | 34.77% |

[Original flood comparison](results/evaluation_comparison.txt)

### Mixed aerial and flood test

The mixed test includes 225 images and 3,342 person instances. At 960 px, V2 improved mAP@50 by **77.19 percentage points** over pretrained YOLO11n. The original three-way run provides the first three rows. The final two rows come from the later paired run.

| Checkpoint | Precision | Recall | mAP@50 | mAP@50–95 |
| --- | --- | --- | --- | --- |
| Pretrained | 12.86% | 43.00% | 13.84% | 4.37% |
| V1 | 25.43% | 11.10% | 11.35% | 3.61% |
| V2 | 90.06% | 85.64% | 91.03% | 46.60% |
| V2 rerun | 90.05% | 85.61% | 91.03% | 46.59% |
| V3 Cloud | 17.40% | 17.98% | 9.66% | 2.21% |

[Three-way evaluation](results/evaluation_v2_comparison.txt) · [V2 and V3 rerun](results/evaluation_v3_cloud_comparison.txt)

The paired run used Ultralytics 8.3.150 on an RTX 3050 with batch size 4 and zero workers. Inference averaged 17.2 ms per image for V2 and 8.4 ms for V3 in this run. These timings exclude decoding, review and rendering.

**Deployment decision.** Keep V2. V3 lost 81.37 percentage points of mAP@50 on the same images. The reported 83.9% cloud validation result used a different evaluation. The local reports do not establish the cloud validation size, training resolution or replay policy.

**Catastrophic forgetting** could explain the loss if later training displaced earlier skills. To test that hypothesis, repeat training from the same V2 checkpoint with and without data replay, meaning a sample of earlier flood and aerial examples mixed into each new training set. Hold resolution fixed first, then vary it separately. Check class mappings, checkpoint identity and split overlap before drawing conclusions.

## Active weights

The selected checkpoint is `models/best_v2.pt`. The deployment copies are `models/best.pt` and `models/yolo11n.pt`. The latter ships with `models/yolo11n.sha256`.

```text
52199766b1d183d2aeb45c5a443764484b98360eb3d358f5b16499fab7e6cee8
```

The recorded digest matches the V2 evaluation. A matching hash checks file identity against the reference. It says nothing about accuracy on unfamiliar scenes.

## Team continuation

The planned sequence is V2 → `v3_ahmed` → `v4_ammer`. The cloud experiment is separate. This checkout lacks `pipeline/03_team_continue_train.py`. The commands below describe the intended interface and will only work after the team adds that script.

```powershell
.\venv\Scripts\python.exe pipeline\03_team_continue_train.py --stage v3_ahmed
.\venv\Scripts\python.exe pipeline\03_team_continue_train.py --stage v4_ammer
```

Keep the previous release intact until the new candidate passes the same evaluation. Use a fresh holdout for an independent final estimate after repeated checkpoint selection.
