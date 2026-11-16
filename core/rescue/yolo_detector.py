"""Local YOLO person inference shared by image and recorded-video workers."""

from functools import lru_cache
from pathlib import Path
from threading import RLock
import math
import os

import cv2
import numpy as np

from core.rescue.candidates import Candidate

_LOCK = RLock()
DEFAULT_MODEL = Path(__file__).resolve().parents[2] / "models" / "yolo11n.pt"


@lru_cache(maxsize=2)
def _load_model(path: str):
    if not Path(path).is_file():
        raise RuntimeError(f"YOLO model is missing: {path}. See YOLO_SETUP.md.")
    try:
        os.environ.setdefault("YOLO_CONFIG_DIR", str(DEFAULT_MODEL.parent.parent / ".yolo-config"))
        from ultralytics import YOLO
    except ImportError as exc:
        raise RuntimeError("YOLO packages are missing. See YOLO_SETUP.md.") from exc
    model = YOLO(path)
    if model.task != "detect" or model.names.get(0) != "person":
        raise ValueError("Choose a COCO YOLO detection checkpoint with person class 0.")
    return model


def _starts(length: int, tile: int, overlap: float) -> list[int]:
    if length <= tile:
        return [0]
    step = max(1, int(tile * (1.0 - overlap)))
    return sorted(set(range(0, length - tile + 1, step)) | {length - tile})


def _prepare_bgr(image_rgb, mode):
    image = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR)
    if "gaussian" in mode:
        image = cv2.GaussianBlur(image, (3, 3), 0)
    if "clahe" in mode:
        lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
        lab[:, :, 0] = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(lab[:, :, 0])
        image = cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)
    return image


def detect_people_rgb(image_rgb, *, image_id, frame_index, config):
    """Return person boxes in original coordinates, without changing input.

    All people remain unconfirmed. A confidence band only prioritizes review.
    The cached model and its predictor are protected across Qt worker threads.
    """
    image = _prepare_bgr(image_rgb, config.yolo_preprocessing)
    height, width = image.shape[:2]
    model_path = str(Path(config.yolo_model_path or DEFAULT_MODEL).resolve())
    regions = [(0, 0, width, height)]
    tile = config.yolo_tile_size
    if config.yolo_tiling and (width > tile or height > tile):
        regions.extend((x, y, min(x + tile, width), min(y + tile, height))
                       for y in _starts(height, tile, 0.25)
                       for x in _starts(width, tile, 0.25))
    boxes, scores = [], []
    with _LOCK:
        model = _load_model(model_path)
        for x, y, right, bottom in regions:
            result = model.predict(
                source=image[y:bottom, x:right], classes=[0],
                conf=config.yolo_confidence, iou=config.fusion_iou_threshold,
                imgsz=config.yolo_image_size, device="cpu", verbose=False,
                save=False, max_det=300,
            )[0]
            if result.boxes is None:
                continue
            coordinates = result.boxes.xyxy.cpu().numpy()
            confidences = result.boxes.conf.cpu().numpy()
            classes = result.boxes.cls.cpu().numpy()
            for coords, score, cls in zip(coordinates, confidences, classes):
                if int(cls) != 0 or not np.isfinite(coords).all() or not math.isfinite(float(score)):
                    continue
                if score < config.yolo_confidence:
                    continue
                x1 = max(0, min(width, math.floor(float(coords[0]) + x)))
                y1 = max(0, min(height, math.floor(float(coords[1]) + y)))
                x2 = max(0, min(width, math.ceil(float(coords[2]) + x)))
                y2 = max(0, min(height, math.ceil(float(coords[3]) + y)))
                if x2 <= x1 or y2 <= y1:
                    continue
                boxes.append([x1, y1, x2 - x1, y2 - y1])
                scores.append(float(score))
    if not boxes:
        return ()
    # Global NMS merges full-image and overlapping-tile predictions.
    keep = np.asarray(cv2.dnn.NMSBoxes(
        boxes, scores, config.yolo_confidence, config.fusion_iou_threshold,
    )).reshape(-1)
    candidates = []
    for number, index in enumerate(keep, 1):
        x, y, w, h = boxes[int(index)]
        confidence = scores[int(index)]
        band = "higher_confidence" if confidence >= config.yolo_review_threshold else "needs_review"
        candidates.append(Candidate(
            candidate_id=f"{image_id}#candidate-{number:04d}",
            image_id=image_id, frame_index=frame_index, bbox=(x, y, w, h),
            center=(x + w / 2.0, y + h / 2.0), area_pixels=w * h,
            category="person-like", features={"detector_confidence": confidence},
            rule_score=confidence, source_methods=("yolo",),
            detection_confidence=confidence, confidence_band=band,
            detector_model=model_path,
        ))
    return tuple(candidates)
