# AquaRescue 2.4

A Windows desktop application for reviewing people in aerial flood imagery and video. Detection runs locally with a fine-tuned YOLO11n model. Operators review every candidate before relying on the results. Empty frames can still contain people.

## Windows

Open [Releases](https://github.com/Husseinuahmedc/Aqua/releases) and choose **AquaRescue 2.4 for Windows** and download **AquaRescue-Windows.zip**. Choose **Extract All**, open the extracted AquaRescue folder and double-click **AquaRescue.exe**. Keep `_internal` beside the executable. To launch from the desktop, create a shortcut. GitHub’s source archive requires Python.

1. Select **Open image or video**, or drop a file into the window.
2. Select **Analyze**. One full-frame configuration handles both images and video at 960 px and a 0.25 confidence cutoff.
3. Inspect each proposed person with the 4× original crop. **Show Original** temporarily hides both boxes and filters.
4. Choose **Confirm** or **Remove**. Green denotes a score of at least 50%. Only human review confirms a detection.
5. Use **Save Image** or **Save Report (CSV)**. The report retains pending and confirmed candidates. A person can appear in multiple video frames.

## Live comparison

Choose **Compare models** after opening a photo or pausing a video. The comparison takes a copy of the current frame and runs all five checkpoints. Switch the overlay with the buttons above the image. Select a row to highlight a region. The main Analyze button always uses V2.

| Button | Model file | Purpose |
| --- | --- | --- |
| Original | baseline.pt | Pretrained YOLO11n |
| V1 | best_v1_initial.pt | Local flood training |
| V2 | yolo11n.pt | Active local mixed model, identical to best_v2.pt |
| V3 Cloud | best_v3_cloud.pt | Cloud experiment |
| Amir - AFO | best_amir.pt | V2 fine-tuned on aerial floating objects |

All five use the same selected filter and strength, 960 px input, class 0 and the same 25% cutoff. Rows start from V2 boxes. Remaining boxes join by greedy one-to-one IoU matching at 0.50 or form new rows. Overlap is an approximation, especially in crowds. A dash means no match, not zero confidence. Confidence alone cannot establish accuracy. Use the held-out evaluation for conclusions.

## Flood scene filters

Select a filter and adjust strength. Analyze uses those pixels for image and video detection. Changing the input hides outdated results until you restore the previous setting or analyze again. Before / after compares V2 on the current raw and corrected frame at a fixed threshold. Review decisions stay separate from this experiment. The 4× crop retains the original pixels. Save Image follows the preview. Natural is the default.

| Situation | Filter | Method |
| --- | --- | --- |
| Dark streets and buildings | Shadows | A luminance curve lifts darker tones preferentially. |
| Dazzling water | Reflections | Compress bright tones. A saturated reflection cannot reveal lost details. |
| Flat or hazy footage | Low contrast | CLAHE limits local histogram equalization to reduce noise amplification. |
| Slightly blurred edges | Sharpness | A thresholded unsharp mask boosts edge contrast. Compare against Natural because ripples can also become more prominent. |
| Grainy low-light footage | Noise | A bilateral filter smooths similar intensities. Check tiny people against the original. |

The Windows release pipeline unpacks the ZIP, creates the desktop window, checks native torchvision NMS and runs model inference before publishing.

## Data

| Collection | Images | Scope |
| --- | ---: | --- |
| Initial flood collection, including 19pakfloods | 405 | Curated V1 collection with 2,089 person labels |
| [YOLO Floods Relief](https://app.roboflow.com/hussein-u6mdn/yolo-floods-relief-niqwc/1) | 781 | Source inventory supplied by the team |
| [SeaDronesSee](https://universe.roboflow.com/datasetlabel/seadronessee-r8wdm) | 2,857 | Source inventory supplied by the team |

The merged V2 inventory contains **2,461 images** across 1,776 training, 460 validation and 225 test images. Source inventories precede selection and do not measure the final training split. The separate cloud preparation archive contains 4,648 training, 1,311 validation and 634 test images (6,593 total).

## Detection results

The mixed test set contains 225 images and 3,342 person annotations. The first three rows come from the original comparison. The final two rows use the same 960 px evaluation settings in a later paired run.

| Checkpoint | Precision | Recall | mAP@50 | mAP@50–95 |
| --- | ---: | ---: | ---: | ---: |
| Pretrained YOLO11n | 12.86% | 43.00% | 13.84% | 4.37% |
| V1 | 25.43% | 11.10% | 11.35% | 3.61% |
| **V2** | **90.06%** | **85.64%** | **91.03%** | **46.60%** |
| V2 paired run | 90.05% | 85.61% | 91.03% | 46.59% |
| Cloud candidate | 17.40% | 17.98% | 9.66% | 2.21% |

V2 remains active. Its mAP@50 exceeds the pretrained baseline by 77.19 percentage points. The cloud run reported 83.9% on a different validation set. The local test does not establish the cause of the regression. The original V1 flood-only test measured 80.96% precision on 15 images with 60 annotations.

## Development

Use a Windows virtual environment with PyTorch and torchvision installed. Install the CPU build of PyTorch on machines without CUDA. Run these commands from the repository root.

```powershell
.\venv\Scripts\python.exe -m pip install -r requirements.txt
.\venv\Scripts\python.exe -m app.main
.\venv\Scripts\python.exe -m pytest -q
cmd /c build_exe.bat
```

The build produces `dist/AquaRescue/AquaRescue.exe`. The application checks `models/yolo11n.pt` against `models/yolo11n.sha256`. The training scripts in `pipeline/` require separate datasets and initial checkpoints. Run them in an isolated training copy because they can replace the deployed weights.

## Training

Hussein Ahmed completed two local runs and one cloud run. Amir continued training from the verified V2 checkpoint on [AFO](https://huggingface.co/datasets/jgasienica/afo-dataset) for 15 epochs at 960 px with batch size 4. The run used AdamW, an initial learning rate of 0.0002 and 10 frozen layers.

| AFO split | Images | Person boxes | Images without people |
| --- | ---: | ---: | ---: |
| Training | 2,787 | 22,272 | 1,255 |
| Validation | 339 | 4,391 | 125 |
| Test | 514 | 6,511 | 153 |

### AFO validation

| Checkpoint | Precision | Recall | mAP@50 | mAP@50-95 |
| --- | ---: | ---: | ---: | ---: |
| V2 | 90.10% | 86.11% | 91.69% | 47.60% |
| Amir | 89.48% | 86.11% | 91.92% | 47.80% |

On these 339 validation images, Amir gained 0.23 percentage points in mAP@50. Recall stayed level and precision decreased. The run did not report a score on the 514 AFO test images or the mixed 225-image test. V2 remains the default until the mixed evaluation can be repeated. Select **Compare models** and **Amir - AFO** to inspect the new predictions.

See the [paired evaluation and checkpoint hashes](benchmarks/amir_afo.json) and [per-epoch log](benchmarks/amir_epochs.csv). The app checks the new checkpoint against `models/best_amir.sha256` before comparison.
