# AquaRescue 2.0 engineering reference

Hussein Ahmed · `version-1.5` · [Project guide](../README.md)

## How a frame moves through the workstation

1. **Load.** `app/window.py` routes an image or video to background workers. The viewport shows the filename, resolution and selected profile.
2. **Detect.** `app/components/sar_models.py` defines the profiles. `core/rescue/yolo_detector.py` runs person detection. Full-frame inference provides scene context. Tiling gives small people more pixels relative to each input.
3. **Inspect.** `app/components/optical_canvas.py` draws corner brackets and confidence labels. `app/components/triage_sidebar.py` uses the original frame for the 4× preview. Enlarging existing pixels cannot restore missing detail.
4. **Decide.** Review status remains separate from confidence. Confirming a person updates the count. Removing a candidate excludes it from active totals and exports.
5. **Export.** `app/exporting.py` writes retained detections, coordinates and review status. Video detections describe frames, so counting rows does not measure distinct survivors.

## Choosing a profile

| Control | Behavior | Trade-off |
| --- | --- | --- |
| Flood Mode (0.25) | Full frame at 960 px | Start here for a scene overview. Resizing can obscure distant swimmers. |
| Small Swimmer (0.20 + Tile) | Lower score cutoff and 640 px tiles with 25% overlap | Adjacent tiles provide context at edges. More passes and weaker candidates increase workload. |
| Show Original | Hide overlays | Check whether brackets obscure the subject. |
| Enhance Contrast | Apply CLAHE for display | Local contrast can reveal detail or exaggerate texture. Compare with the original. |

Green begins at 0.50. Amber covers retained detections below 0.50. Neither color automatically confirms a person. A stricter threshold can suppress weak detections, but the reports contain no threshold sweep or size-specific recall curve. These presets are operating choices.

## Windows memory and packaging

The V2 pipeline uses `workers=0` to avoid spawning additional loader processes and `cache=False` to avoid retaining the dataset in memory. In the separate cloud preparation path, `prepare_cloud_zip.py` proportionally resizes images whose longest side exceeds 1,600 px. That includes 4K inputs. This preprocessing limit differs from the detector input size and the 4× review magnification.

`core/resources.py` locates resources in source and frozen builds. PyInstaller collects the weights and digest under `_internal/models`. Check the packaged bytes against the source digest after rebuilding.

```powershell
$expected = (Get-Content models\yolo11n.sha256 -Raw).Trim()
foreach ($file in 'models\best_v2.pt','models\best.pt','models\yolo11n.pt','dist\AquaRescue\_internal\models\yolo11n.pt') {
    if ((Get-FileHash $file -Algorithm SHA256).Hash.ToLowerInvariant() -cne $expected) { throw "Weight mismatch in $file" }
}
```

## Active weights

The selected checkpoint is `models/best_v2.pt`. The deployment copies are `models/best.pt` and `models/yolo11n.pt`. The latter ships with `models/yolo11n.sha256`.

```text
52199766b1d183d2aeb45c5a443764484b98360eb3d358f5b16499fab7e6cee8
```

The recorded digest matches the V2 evaluation. A matching hash checks file identity against the reference. It says nothing about accuracy on unfamiliar scenes.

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

[Original flood comparison](../results/evaluation_comparison.txt)

### Mixed aerial and flood test

The mixed test includes 225 images and 3,342 person instances. At 960 px, V2 improved mAP@50 by **77.19 percentage points** over pretrained YOLO11n. The original three-way run provides the first three rows. The final two rows come from the later paired run.

| Checkpoint | Precision | Recall | mAP@50 | mAP@50–95 |
| --- | --- | --- | --- | --- |
| Pretrained | 12.86% | 43.00% | 13.84% | 4.37% |
| V1 | 25.43% | 11.10% | 11.35% | 3.61% |
| V2 | 90.06% | 85.64% | 91.03% | 46.60% |
| V2 rerun | 90.05% | 85.61% | 91.03% | 46.59% |
| V3 Cloud | 17.40% | 17.98% | 9.66% | 2.21% |

[Three-way evaluation](../results/evaluation_v2_comparison.txt) · [V2 and V3 rerun](../results/evaluation_v3_cloud_comparison.txt)

The paired run used Ultralytics 8.3.150 on an RTX 3050 with batch size 4 and zero workers. Inference averaged 17.2 ms per image for V2 and 8.4 ms for V3 in this run. These timings exclude decoding, review and rendering.

**Deployment decision.** Keep V2. V3 lost 81.37 percentage points of mAP@50 on the same images. The reported 83.9% cloud validation result used a different evaluation. The local reports do not establish the cloud validation size, training resolution or replay policy.

**Catastrophic forgetting** could explain the loss if later training displaced earlier skills. To test that hypothesis, repeat training from the same V2 checkpoint with and without data replay, meaning a sample of earlier flood and aerial examples mixed into each new training set. Hold resolution fixed first, then vary it separately. Check class mappings, checkpoint identity and split overlap before drawing conclusions.

## Reproduce the paired evaluation

Use the prepared mixed dataset and both checkpoints. Run from the repository root. The YAML uses a relative dataset root, so the command changes the working directory before validation. It leaves deployment copies untouched.

```powershell
@'
from pathlib import Path
import os
from ultralytics import YOLO

root = Path.cwd()
os.chdir(root / "dataset_v2")
for name in ("best_v2.pt", "best_v3_cloud.pt"):
    model = YOLO(str(root / "models" / name))
    result = model.val(data="data.yaml", split="test", imgsz=960,
                       batch=4, workers=0, plots=False,
                       project=str(root / "results"), name=Path(name).stem)
    print(name, result.results_dict, result.speed)
'@ | .\venv\Scripts\python.exe -
```

Precision measures the share of detections that match labels. Recall measures the share of labeled people found. mAP@50 summarizes precision across recall levels at an intersection-over-union threshold of 0.50. mAP@50–95 averages across stricter overlap thresholds. The gap between these metrics makes box placement worth checking on small people.

The recorded release decision is a manual comparison. The build script checks for packaged files and does not enforce a metric threshold. Before automating promotion, define minimum acceptable recall and precision, record the dataset manifest and retain the previous digest for rollback.

## Team continuation

The planned sequence is V2 → `v3_ahmed` → `v4_ammer`. The cloud experiment is separate. This checkout lacks `pipeline/03_team_continue_train.py`. The commands below describe the intended interface and will only work after the team adds that script.

```powershell
.\venv\Scripts\python.exe pipeline\03_team_continue_train.py --stage v3_ahmed
.\venv\Scripts\python.exe pipeline\03_team_continue_train.py --stage v4_ammer
```

Keep the previous release intact until the new candidate passes the same evaluation. Use a fresh holdout for an independent final estimate after repeated checkpoint selection.
