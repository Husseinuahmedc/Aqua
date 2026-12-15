"""
================================================================================
AquaRescue v2.0 - Dataset Merging & Continual Fine-Tuning Pipeline
================================================================================
Description:
    Safely continues fine-tuning on top of the Phase 2B model (v1) without
    overwriting previous weights, runs, or datasets:
    1. Archives existing 'models/best.pt' to 'models/best_v1_initial.pt'.
    2. Merges existing 'dataset/' + extracted new datasets inside 'raw_datasets/'
       using unique filename prefixes (zero filename collisions) into 'dataset_v2/'.
    3. Cleans & maps all human/swimmer labels ('person', 'swimmer', 'human',
       'floater') to class 0 ('person') and filters empty background frames.
    4. Generates 12 visual bounding-box previews in 'dataset_v2_preview/'.
    5. Benchmarks Pretrained YOLO11n and v1 model on the held-out test set.
    6. Continues training ON TOP OF 'models/best_v1_initial.pt' into a new run
       folder ('runs/detect/aquarescue_v2_merged') with VRAM OOM fallback.
    7. Saves 3-way benchmark report to 'results/evaluation_v2_comparison.txt',
       copies new weights to 'models/best_v2.pt', 'models/best.pt', and
       'models/yolo11n.pt', and updates 'models/yolo11n.sha256'.

Usage:
    python pipeline/02_merge_and_finetune_v2.py
================================================================================
"""

import sys
import shutil
import random
import hashlib
from pathlib import Path

try:
    import cv2
    import yaml
    import torch
    from ultralytics import YOLO
except ImportError as missing_err:
    print(f"[ERROR] Missing required dependency: {missing_err}")
    print("Please activate your virtual environment (venv) and install requirements.")
    sys.exit(1)


# ==============================================================================
# Project Paths & Hyperparameters
# ==============================================================================
BASE_DATASET_DIR = Path("dataset")               # Preserved v1 dataset (405 images)
RAW_DATASETS_DIR = Path("raw_datasets")          # Extract new ZIP files here
MERGED_DATASET_DIR = Path("dataset_v2")          # New unified dataset directory
MERGED_YAML_PATH = MERGED_DATASET_DIR / "data.yaml"
PREVIEW_DIR = Path("dataset_v2_preview")

MODELS_DIR = Path("models")
V1_WEIGHTS_BACKUP = MODELS_DIR / "best_v1_initial.pt"
V2_WEIGHTS_PATH = MODELS_DIR / "best_v2.pt"
ACTIVE_BEST_PATH = MODELS_DIR / "best.pt"
APP_MODEL_PATH = MODELS_DIR / "yolo11n.pt"
APP_HASH_PATH = MODELS_DIR / "yolo11n.sha256"

RESULTS_DIR = Path("results")
REPORT_V2_PATH = RESULTS_DIR / "evaluation_v2_comparison.txt"

RUN_PROJECT = "runs/detect"
RUN_NAME_V2 = "aquarescue_v2_merged"             # Separate run folder (keeps v1 safe)

# Lower area threshold to retain high-altitude SeaDronesSee swimmers
MIN_BOX_AREA = 0.00005

# Continual fine-tuning configuration for RTX 3050 (6GB VRAM) on Windows
TRAIN_EPOCHS = 40
TRAIN_PATIENCE = 12
IMAGE_SIZE = 960
DEFAULT_BATCH = 8
FALLBACK_BATCH = 4
NUM_WORKERS = 0  # Keep 0 on Windows to avoid WinError 1455 paging file exhaustion


# ==============================================================================
# 1. Verify CUDA GPU & Archive v1 Weights
# ==============================================================================
def check_gpu_and_backup_v1() -> int | str:
    """Checks GPU availability and backs up v1 weights so they are never lost."""
    print("\n" + "=" * 74)
    print("[STAGE 1] Checking GPU & Archiving Initial v1 Model Weights")
    print("=" * 74)

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    # Backup v1 weights before starting v2 training
    if not V1_WEIGHTS_BACKUP.exists():
        if ACTIVE_BEST_PATH.exists():
            shutil.copy2(ACTIVE_BEST_PATH, V1_WEIGHTS_BACKUP)
            print(f"[OK] Backed up initial v1 model to: {V1_WEIGHTS_BACKUP}")
        else:
            raise FileNotFoundError(
                "[ERROR] 'models/best.pt' not found! Cannot continue training without v1 weights."
            )
    else:
        print(f"[OK] Initial v1 backup already preserved at: {V1_WEIGHTS_BACKUP}")

    if torch.cuda.is_available():
        gpu_name = torch.cuda.get_device_name(0)
        vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
        print(f"[OK] CUDA GPU enabled: {gpu_name} ({vram_gb:.1f} GB VRAM)")
        return 0
    else:
        print("[WARN] CUDA GPU not available! Falling back to CPU.")
        return "cpu"


# ==============================================================================
# 2. Discover, Clean & Merge Multiple Datasets Safely
# ==============================================================================
def detect_human_class_ids(yaml_file: Path) -> list[int]:
    """Reads a dataset's data.yaml and returns class IDs representing people/swimmers."""
    with open(yaml_file, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    raw_names = cfg.get("names", {})
    if isinstance(raw_names, list):
        names_map = {i: str(name) for i, name in enumerate(raw_names)}
    elif isinstance(raw_names, dict):
        names_map = {int(k): str(v) for k, v in raw_names.items()}
    else:
        return []

    target_keywords = ["person", "human", "swimmer", "floater", "people", "victim", "survivor"]
    matched_ids = [
        cid for cid, cname in names_map.items()
        if any(kw in cname.lower() for kw in target_keywords)
    ]

    if not matched_ids and len(names_map) == 1:
        matched_ids = [list(names_map.keys())[0]]

    print(f"    -> Source '{yaml_file.parent.name}' classes: {names_map} | Selected IDs: {matched_ids}")
    return matched_ids


def merge_and_clean_datasets() -> str:
    """
    Merges 'dataset/' and all extracted datasets inside 'raw_datasets/' into
    'dataset_v2/', prefixing filenames to prevent collisions and filtering out
    non-human classes and empty water images.
    """
    print("\n" + "=" * 74)
    print("[STAGE 2] Merging & Cleaning Multi-Source Datasets into 'dataset_v2'")
    print("=" * 74)

    sources: list[tuple[str, Path]] = []

    if (BASE_DATASET_DIR / "data.yaml").exists():
        sources.append(("v1", BASE_DATASET_DIR))

    if RAW_DATASETS_DIR.exists():
        for sub in sorted(RAW_DATASETS_DIR.iterdir()):
            if sub.is_dir() and (sub / "data.yaml").exists():
                clean_prefix = "".join(ch if ch.isalnum() else "_" for ch in sub.name)[:14]
                sources.append((clean_prefix, sub))

    if len(sources) < 2:
        raise FileNotFoundError(
            f"[ERROR] Found only {len(sources)} dataset source(s). "
            f"Please extract your downloaded ZIPs into '{RAW_DATASETS_DIR}/' first!"
        )

    # Rebuild merged dataset cleanly while leaving original folders untouched
    if MERGED_DATASET_DIR.exists():
        shutil.rmtree(MERGED_DATASET_DIR)

    for split in ["train", "valid", "test"]:
        (MERGED_DATASET_DIR / split / "images").mkdir(parents=True, exist_ok=True)
        (MERGED_DATASET_DIR / split / "labels").mkdir(parents=True, exist_ok=True)

    kept_counts = {"train": 0, "valid": 0, "test": 0}
    removed_total = 0
    total_instances = 0

    for idx, (prefix, src_dir) in enumerate(sources):
        unique_prefix = f"ds{idx}_{prefix}"
        person_ids = detect_human_class_ids(src_dir / "data.yaml")
        if not person_ids:
            print(f"[WARN] Skipping '{src_dir}': no human/swimmer class found.")
            continue

        for raw_split in ["train", "valid", "val", "test"]:
            src_img_dir = src_dir / raw_split / "images"
            src_lbl_dir = src_dir / raw_split / "labels"
            if not src_img_dir.exists() or not src_lbl_dir.exists():
                continue

            target_split = "valid" if raw_split == "val" else raw_split
            dst_img_dir = MERGED_DATASET_DIR / target_split / "images"
            dst_lbl_dir = MERGED_DATASET_DIR / target_split / "labels"

            for img_path in src_img_dir.glob("*.*"):
                if img_path.suffix.lower() not in [".jpg", ".jpeg", ".png", ".webp", ".bmp"]:
                    continue

                lbl_path = src_lbl_dir / f"{img_path.stem}.txt"
                valid_lines = []

                if lbl_path.exists():
                    with open(lbl_path, "r", encoding="utf-8") as lf:
                        for line in lf:
                            parts = line.strip().split()
                            if len(parts) != 5:
                                continue
                            try:
                                cid = int(float(parts[0]))
                                x, y, w, h = map(float, parts[1:])
                            except ValueError:
                                continue

                            if cid in person_ids and (w * h) >= MIN_BOX_AREA:
                                valid_lines.append(f"0 {x:.6f} {y:.6f} {w:.6f} {h:.6f}")

                if valid_lines:
                    new_stem = f"{unique_prefix}_{img_path.stem}"
                    dst_img = dst_img_dir / f"{new_stem}{img_path.suffix.lower()}"
                    dst_lbl = dst_lbl_dir / f"{new_stem}.txt"

                    shutil.copy2(img_path, dst_img)
                    with open(dst_lbl, "w", encoding="utf-8") as out_lf:
                        out_lf.write("\n".join(valid_lines) + "\n")

                    kept_counts[target_split] += 1
                    total_instances += len(valid_lines)
                else:
                    removed_total += 1

    has_test = kept_counts["test"] > 0
    eval_split = "test" if has_test else "valid"

    merged_yaml = {
        "path": str(MERGED_DATASET_DIR.resolve()),
        "train": "train/images",
        "val": "valid/images",
        "test": "test/images" if has_test else "valid/images",
        "names": {0: "person"},
    }
    with open(MERGED_YAML_PATH, "w", encoding="utf-8") as yf:
        yaml.dump(merged_yaml, yf, sort_keys=False)

    total_kept = sum(kept_counts.values())
    print("\n[OK] Merged Dataset Summary (dataset_v2):")
    print(f"     - Train images      : {kept_counts['train']}")
    print(f"     - Validation images : {kept_counts['valid']}")
    print(f"     - Test images       : {kept_counts['test']}")
    print(f"     - Total kept        : {total_kept} images ({total_instances} person instances)")
    print(f"     - Empty/noise dropped: {removed_total} images")

    if kept_counts["train"] == 0:
        raise RuntimeError("[ERROR] No training images found in dataset_v2!")

    return eval_split


# ==============================================================================
# 3. Generate Visual Label Previews
# ==============================================================================
def generate_preview(sample_count: int = 12) -> None:
    """Exports random labeled images from dataset_v2 for visual verification."""
    print("\n" + "=" * 74)
    print("[STAGE 3] Generating Visual Bounding-Box Previews (dataset_v2_preview)")
    print("=" * 74)

    train_img_dir = MERGED_DATASET_DIR / "train" / "images"
    train_lbl_dir = MERGED_DATASET_DIR / "train" / "labels"

    all_images = list(train_img_dir.glob("*.*"))
    if not all_images:
        return

    PREVIEW_DIR.mkdir(parents=True, exist_ok=True)
    for old in PREVIEW_DIR.glob("*.*"):
        old.unlink(missing_ok=True)

    selected = random.sample(all_images, min(sample_count, len(all_images)))
    for img_path in selected:
        img = cv2.imread(str(img_path))
        if img is None:
            continue
        h, w = img.shape[:2]
        lbl_path = train_lbl_dir / f"{img_path.stem}.txt"
        if lbl_path.exists():
            with open(lbl_path, "r", encoding="utf-8") as lf:
                for line in lf:
                    parts = line.strip().split()
                    if len(parts) != 5:
                        continue
                    _, xc, yc, bw, bh = map(float, parts)
                    x1 = int((xc - bw / 2.0) * w)
                    y1 = int((yc - bh / 2.0) * h)
                    x2 = int((xc + bw / 2.0) * w)
                    y2 = int((yc + bh / 2.0) * h)
                    cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 0), 2)
        cv2.imwrite(str(PREVIEW_DIR / img_path.name), img)

    print(f"[OK] Saved {len(selected)} preview images to: {PREVIEW_DIR.resolve()}")


# ==============================================================================
# 4. Evaluate Any Checkpoint on Target Split
# ==============================================================================
def evaluate_checkpoint(weights_path: str, yaml_path: Path, split_name: str, device: int | str) -> dict:
    """Runs validation metrics for a given model checkpoint."""
    model = YOLO(weights_path)
    metrics = model.val(
        data=str(yaml_path),
        split=split_name,
        imgsz=IMAGE_SIZE,
        device=device,
        workers=NUM_WORKERS,
        verbose=False,
    )
    return {
        "Precision": float(metrics.box.mp),
        "Recall": float(metrics.box.mr),
        "mAP50": float(metrics.box.map50),
        "mAP50_95": float(metrics.box.map),
    }


# ==============================================================================
# 5. Continual Fine-Tuning ON TOP OF v1 Weights
# ==============================================================================
def continue_training_v2(device: int | str) -> Path:
    """
    Loads 'models/best_v1_initial.pt' as starting weights and fine-tunes on
    'dataset_v2' into a separate run directory ('aquarescue_v2_merged').
    """
    print("\n" + "=" * 74)
    print("[STAGE 4] Continuing Fine-Tuning ON TOP OF v1 Weights (best_v1_initial.pt)")
    print("=" * 74)

    batch_size = DEFAULT_BATCH
    while True:
        try:
            print(f"[INFO] Starting weights : {V1_WEIGHTS_BACKUP}")
            print(f"[INFO] Training config  : imgsz={IMAGE_SIZE}, batch={batch_size}, epochs={TRAIN_EPOCHS}")

            # Load v1 trained weights (NOT yolo11n.pt and NOT resume=True)
            model = YOLO(str(V1_WEIGHTS_BACKUP))
            model.train(
                data=str(MERGED_YAML_PATH),
                epochs=TRAIN_EPOCHS,
                patience=TRAIN_PATIENCE,
                imgsz=IMAGE_SIZE,
                batch=batch_size,
                device=device,
                workers=NUM_WORKERS,
                cache=False,
                amp=True,
                seed=42,
                project=RUN_PROJECT,
                name=RUN_NAME_V2,
                exist_ok=True,
            )
            break
        except RuntimeError as runtime_err:
            if "out of memory" in str(runtime_err).lower() and batch_size > FALLBACK_BATCH:
                print(f"\n[WARN] CUDA OOM with batch={batch_size}. Retrying with batch={FALLBACK_BATCH}...")
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                batch_size = FALLBACK_BATCH
            else:
                raise

    best_v2_run = Path(RUN_PROJECT) / RUN_NAME_V2 / "weights" / "best.pt"
    if not best_v2_run.exists():
        raise FileNotFoundError(f"[ERROR] v2 weights not found at: {best_v2_run}")

    return best_v2_run


# ==============================================================================
# 6. Compute SHA-256 Hash Helper
# ==============================================================================
def write_sha256(file_path: Path, hash_dest: Path) -> str:
    """Writes lowercase SHA256 digest of file_path to hash_dest."""
    sha256 = hashlib.sha256()
    with open(file_path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            sha256.update(chunk)
    digest = sha256.hexdigest().lower()
    hash_dest.write_text(digest + "\n", encoding="utf-8")
    return digest


# ==============================================================================
# Main Entry Point
# ==============================================================================
def main():
    try:
        # 1. Check GPU & safely archive v1 model
        device = check_gpu_and_backup_v1()

        # 2. Merge & clean datasets into dataset_v2
        eval_split = merge_and_clean_datasets()

        # 3. Generate visual QC previews
        generate_preview(sample_count=12)

        # 4. Evaluate Pretrained YOLO11n & v1 Model on merged test split before v2 training
        print("\n" + "=" * 74)
        print(f"[EVAL] Benchmarking Pretrained & v1 Models on dataset_v2 ({eval_split})...")
        print("=" * 74)
        base_scores = evaluate_checkpoint("yolo11n.pt", MERGED_YAML_PATH, eval_split, device)
        v1_scores = evaluate_checkpoint(str(V1_WEIGHTS_BACKUP), MERGED_YAML_PATH, eval_split, device)

        # 5. Continue fine-tuning on top of v1 weights
        best_v2_run_weights = continue_training_v2(device)

        # 6. Evaluate new v2 model
        print("\n" + "=" * 74)
        print(f"[STAGE 5] Evaluating New v2 Model on dataset_v2 ({eval_split})...")
        print("=" * 74)
        v2_scores = evaluate_checkpoint(str(best_v2_run_weights), MERGED_YAML_PATH, eval_split, device)

        # 7. Save v2 weights & update desktop application weights + SHA-256
        shutil.copy2(best_v2_run_weights, V2_WEIGHTS_PATH)
        shutil.copy2(best_v2_run_weights, ACTIVE_BEST_PATH)
        shutil.copy2(best_v2_run_weights, APP_MODEL_PATH)
        new_hash = write_sha256(APP_MODEL_PATH, APP_HASH_PATH)

        # 8. Write 3-way comparison report
        report_lines = [
            "======================================================================================",
            "         AquaRescue 3-Way Model Evaluation (Pretrained vs v1 vs v2 Merged)",
            "======================================================================================",
            f"Evaluation Dataset : dataset_v2 ({eval_split} split)",
            f"v1 Weights Backup  : {V1_WEIGHTS_BACKUP}",
            f"v2 Weights Saved   : {V2_WEIGHTS_PATH}",
            f"App Active SHA256  : {new_hash}",
            "--------------------------------------------------------------------------------------",
            f"{'Metric':<14} | {'Pretrained YOLO11n':<20} | {'v1 (405 Floods)':<20} | {'v2 (Merged UAV+Flood)':<22}",
            "--------------------------------------------------------------------------------------",
            f"{'Precision':<14} | {base_scores['Precision']*100:>18.2f}% | {v1_scores['Precision']*100:>18.2f}% | {v2_scores['Precision']*100:>20.2f}%",
            f"{'Recall':<14} | {base_scores['Recall']*100:>18.2f}% | {v1_scores['Recall']*100:>18.2f}% | {v2_scores['Recall']*100:>20.2f}%",
            f"{'mAP@50':<14} | {base_scores['mAP50']*100:>18.2f}% | {v1_scores['mAP50']*100:>18.2f}% | {v2_scores['mAP50']*100:>20.2f}%",
            f"{'mAP@50-95':<14} | {base_scores['mAP50_95']*100:>18.2f}% | {v1_scores['mAP50_95']*100:>18.2f}% | {v2_scores['mAP50_95']*100:>20.2f}%",
            "======================================================================================",
        ]
        report_text = "\n".join(report_lines)
        print("\n" + report_text)

        REPORT_V2_PATH.write_text(report_text + "\n", encoding="utf-8")

        print("\n[SUCCESS] v2 Continual Fine-Tuning Completed Successfully!")
        print(f"[INFO] v1 Model Safely Preserved : {V1_WEIGHTS_BACKUP.resolve()}")
        print(f"[INFO] v2 Model Active in App    : {APP_MODEL_PATH.resolve()}")
        print(f"[INFO] 3-Way Benchmark Report    : {REPORT_V2_PATH.resolve()}")

    except Exception as exc:
        print(f"\n[ERROR] v2 Pipeline failed:\n{exc}")
        sys.exit(1)


if __name__ == "__main__":
    main()
