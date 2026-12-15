"""
================================================================================
AquaRescue - Cloud Dataset Preparation & Packaging Utility
================================================================================
Description:
    Prepares any downloaded Roboflow / YOLO ZIP archive for Ultralytics Platform
    cloud fine-tuning on top of 'best_v2.pt':
    1. Automatically locates the latest ZIP in your Downloads folder (or --zip).
    2. Filters out non-human classes (boats, buoys, etc.) and remaps all human
       classes ('person', 'swimmer', 'floater', 'human') to class 0 ('person').
    3. Removes empty background water images and downscales oversized >1600px
       frames for faster cloud upload.
    4. Ensures a valid validation split exists and writes a portable data.yaml.
    5. Packs everything into 'cloud_dataset_ready.zip' ready for Ultralytics.

Usage:
    python pipeline/prepare_cloud_zip.py
    # Or specify a custom zip file:
    python pipeline/prepare_cloud_zip.py --zip "my_dataset.zip"
================================================================================
"""

import sys
import random
import shutil
import zipfile
import argparse
from pathlib import Path

try:
    import cv2
    import yaml
except ImportError as err:
    print(f"[ERROR] Missing dependency: {err}")
    print("Activate your venv first: .\\venv\\Scripts\\activate")
    sys.exit(1)


WORK_EXTRACT_DIR = Path("raw_datasets/_cloud_extract")
WORK_CLEAN_DIR = Path("raw_datasets/_cloud_clean")
OUTPUT_ZIP_PATH = Path("cloud_dataset_ready.zip")
MIN_BOX_AREA = 0.00004
MAX_IMAGE_DIM = 1600


def find_latest_download_zip() -> Path:
    downloads = Path.home() / "Downloads"
    zips = sorted(downloads.glob("*.zip"), key=lambda p: p.stat().st_mtime, reverse=True)
    if not zips:
        raise FileNotFoundError(f"[ERROR] No .zip files found in {downloads}")
    return zips[0]


def detect_human_ids(yaml_path: Path) -> list[int]:
    with open(yaml_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    raw_names = cfg.get("names", {})
    if isinstance(raw_names, list):
        names_map = {i: str(n) for i, n in enumerate(raw_names)}
    elif isinstance(raw_names, dict):
        names_map = {int(k): str(v) for k, v in raw_names.items()}
    else:
        return []

    print(f"[INFO] Original dataset classes: {names_map}")
    keywords = ["person", "human", "swimmer", "floater", "people", "victim", "survivor"]
    ids = [cid for cid, name in names_map.items() if any(k in name.lower() for k in keywords)]

    if not ids and len(names_map) == 1:
        ids = [list(names_map.keys())[0]]

    print(f"[OK] Selected human/swimmer class IDs to map -> 0 (person): {ids}")
    return ids


def prepare_cloud_dataset(zip_path: Path) -> None:
    print("=" * 72)
    print(f"[STEP 1] Extracting archive: {zip_path.name}")
    print("=" * 72)

    for folder in (WORK_EXTRACT_DIR, WORK_CLEAN_DIR):
        if folder.exists():
            shutil.rmtree(folder)
        folder.mkdir(parents=True, exist_ok=True)

    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(WORK_EXTRACT_DIR)

    yaml_files = list(WORK_EXTRACT_DIR.rglob("data.yaml"))
    if not yaml_files:
        raise FileNotFoundError("[ERROR] Could not find data.yaml inside the ZIP archive!")
    src_root = yaml_files[0].parent

    person_ids = detect_human_ids(yaml_files[0])
    if not person_ids:
        raise ValueError("[ERROR] No human/swimmer class found in data.yaml!")

    print("\n" + "=" * 72)
    print("[STEP 2] Filtering Humans, Remapping Class 0 & Optimizing Resolution")
    print("=" * 72)

    for split in ("train", "valid", "test"):
        (WORK_CLEAN_DIR / split / "images").mkdir(parents=True, exist_ok=True)
        (WORK_CLEAN_DIR / split / "labels").mkdir(parents=True, exist_ok=True)

    kept_counts = {"train": 0, "valid": 0, "test": 0}
    dropped_count = 0
    total_boxes = 0

    for raw_split in ("train", "valid", "val", "test"):
        img_dir = src_root / raw_split / "images"
        lbl_dir = src_root / raw_split / "labels"
        if not img_dir.exists() or not lbl_dir.exists():
            continue

        dst_split = "valid" if raw_split == "val" else raw_split
        dst_img_dir = WORK_CLEAN_DIR / dst_split / "images"
        dst_lbl_dir = WORK_CLEAN_DIR / dst_split / "labels"

        for img_path in img_dir.glob("*.*"):
            if img_path.suffix.lower() not in (".jpg", ".jpeg", ".png", ".webp", ".bmp"):
                continue

            lbl_path = lbl_dir / f"{img_path.stem}.txt"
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
                dst_img = dst_img_dir / f"{img_path.stem}.jpg"
                dst_lbl = dst_lbl_dir / f"{img_path.stem}.txt"

                img = cv2.imread(str(img_path))
                if img is None:
                    continue

                ih, iw = img.shape[:2]
                if max(ih, iw) > MAX_IMAGE_DIM:
                    scale = MAX_IMAGE_DIM / float(max(ih, iw))
                    img = cv2.resize(
                        img,
                        (int(iw * scale), int(ih * scale)),
                        interpolation=cv2.INTER_AREA,
                    )

                cv2.imwrite(str(dst_img), img, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
                dst_lbl.write_text("\n".join(valid_lines) + "\n", encoding="utf-8")
                kept_counts[dst_split] += 1
                total_boxes += len(valid_lines)
            else:
                dropped_count += 1

    # Ensure valid split is not empty (auto-split 10% from train if needed)
    if kept_counts["valid"] == 0 and kept_counts["train"] > 10:
        train_imgs = list((WORK_CLEAN_DIR / "train" / "images").glob("*.jpg"))
        random.seed(42)
        val_sample = random.sample(train_imgs, max(1, int(len(train_imgs) * 0.1)))
        for p in val_sample:
            lbl = WORK_CLEAN_DIR / "train" / "labels" / f"{p.stem}.txt"
            shutil.move(str(p), str(WORK_CLEAN_DIR / "valid" / "images" / p.name))
            if lbl.exists():
                shutil.move(str(lbl), str(WORK_CLEAN_DIR / "valid" / "labels" / lbl.name))
            kept_counts["train"] -= 1
            kept_counts["valid"] += 1

    has_test = kept_counts["test"] > 0
    clean_yaml = {
        "path": ".",
        "train": "train/images",
        "val": "valid/images",
        "names": {0: "person"},
    }
    if has_test:
        clean_yaml["test"] = "test/images"

    with open(WORK_CLEAN_DIR / "data.yaml", "w", encoding="utf-8") as yf:
        yaml.dump(clean_yaml, yf, sort_keys=False)

    print(f"[OK] Train images : {kept_counts['train']}")
    print(f"[OK] Valid images : {kept_counts['valid']}")
    print(f"[OK] Test images  : {kept_counts['test']}")
    print(f"[OK] Total people : {total_boxes} instances (dropped {dropped_count} empty/non-human images)")

    print("\n" + "=" * 72)
    print(f"[STEP 3] Creating upload-ready ZIP: {OUTPUT_ZIP_PATH}")
    print("=" * 72)

    if OUTPUT_ZIP_PATH.exists():
        OUTPUT_ZIP_PATH.unlink()

    with zipfile.ZipFile(OUTPUT_ZIP_PATH, "w", compression=zipfile.ZIP_DEFLATED) as zout:
        for file_path in WORK_CLEAN_DIR.rglob("*"):
            if file_path.is_file():
                arcname = file_path.relative_to(WORK_CLEAN_DIR).as_posix()
                zout.write(file_path, arcname=arcname)

    # Clean up temporary working directories
    shutil.rmtree(WORK_EXTRACT_DIR, ignore_errors=True)
    shutil.rmtree(WORK_CLEAN_DIR, ignore_errors=True)

    size_mb = OUTPUT_ZIP_PATH.stat().st_size / (1024 * 1024)
    print(f"\n[SUCCESS] Ready to upload to Ultralytics Platform!")
    print(f"[FILE] {OUTPUT_ZIP_PATH.resolve()} ({size_mb:.1f} MB)")


def main():
    parser = argparse.ArgumentParser(description="Prepare Roboflow ZIP for Ultralytics Cloud")
    parser.add_argument("--zip", type=str, default=None, help="Path to downloaded dataset .zip")
    args = parser.parse_args()

    try:
        target_zip = Path(args.zip) if args.zip else find_latest_download_zip()
        if not target_zip.exists():
            raise FileNotFoundError(f"[ERROR] File not found: {target_zip}")
        prepare_cloud_dataset(target_zip)
    except Exception as exc:
        print(f"\n{exc}")
        sys.exit(1)


if __name__ == "__main__":
    main()