"""Local YOLO person inference shared by image and recorded-video workers."""

from dataclasses import dataclass
from functools import lru_cache
import hashlib
import math
import os
from pathlib import Path
import tempfile
from threading import RLock

import cv2
import numpy as np

from core.rescue.candidates import Candidate
from core.resources import is_frozen, resource_path

_LOCK = RLock()
DEFAULT_MODEL = resource_path("models/yolo11n.pt")
DEFAULT_SHA256 = resource_path("models/yolo11n.sha256")


@dataclass(frozen=True)
class ModelIntegrityReport:
    """Result of verifying local YOLO weights against their SHA-256 digest."""

    verified: bool
    model_path: Path
    sha256_path: Path
    expected_digest: str
    actual_digest: str
    error: str | None = None


def compute_file_sha256(path: Path | str) -> str:
    """Compute the lowercase hexadecimal SHA-256 digest of a file."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest().lower()


def verify_model_sha256(
    model_path: Path | str | None = None,
    sha256_path: Path | str | None = None,
) -> ModelIntegrityReport:
    """Verify YOLO weights against the expected SHA-256 checksum file."""
    resolved_model = Path(model_path) if model_path is not None else resource_path("models/yolo11n.pt")
    resolved_sha = Path(sha256_path) if sha256_path is not None else resource_path("models/yolo11n.sha256")
    if not resolved_model.is_file():
        return ModelIntegrityReport(
            verified=False,
            model_path=resolved_model,
            sha256_path=resolved_sha,
            expected_digest="",
            actual_digest="",
            error=f"YOLO model weights not found: {resolved_model}",
        )
    if not resolved_sha.is_file():
        return ModelIntegrityReport(
            verified=False,
            model_path=resolved_model,
            sha256_path=resolved_sha,
            expected_digest="",
            actual_digest="",
            error=f"SHA-256 digest file not found: {resolved_sha}",
        )
    expected = resolved_sha.read_text(encoding="utf-8").strip().split()[0].lower()
    actual = compute_file_sha256(resolved_model)
    if actual != expected:
        return ModelIntegrityReport(
            verified=False,
            model_path=resolved_model,
            sha256_path=resolved_sha,
            expected_digest=expected,
            actual_digest=actual,
            error=(
                f"Model SHA-256 verification failed for {resolved_model.name}: "
                f"expected {expected}, got {actual}."
            ),
        )
    return ModelIntegrityReport(
        verified=True,
        model_path=resolved_model,
        sha256_path=resolved_sha,
        expected_digest=expected,
        actual_digest=actual,
    )


def _yolo_config_dir() -> Path:
    """Return a writable Ultralytics config directory for source and frozen runs."""
    if is_frozen():
        base = Path(os.environ.get("LOCALAPPDATA") or tempfile.gettempdir())
        config_dir = base / "AquaRescue" / ".yolo-config"
    else:
        config_dir = resource_path(".yolo-config")
    config_dir.mkdir(parents=True, exist_ok=True)
    return config_dir


@lru_cache(maxsize=1)
def _select_inference_device() -> int | str:
    """Use CUDA GPU 0 when available, otherwise fall back cleanly to CPU."""
    try:
        import torch

        if torch.cuda.is_available() and torch.cuda.device_count() > 0:
            return 0
    except Exception:
        pass
    return "cpu"


def active_compute_label() -> str:
    """Return a short human-readable label describing the active compute device."""
    device = _select_inference_device()
    if device == "cpu":
        return "CPU"
    try:
        import torch

        return f"CUDA · {torch.cuda.get_device_name(0)}"
    except Exception:
        return "CUDA GPU"


@lru_cache(maxsize=2)
def _load_model(path: str):
    model_path = Path(path)
    if not model_path.is_file():
        raise RuntimeError(f"YOLO model is missing: {path}. See YOLO_SETUP.md.")
    default_resolved = resource_path("models/yolo11n.pt").resolve()
    sha_sidecar = model_path.with_suffix(".sha256")
    if model_path.resolve() == default_resolved:
        report = verify_model_sha256(model_path, resource_path("models/yolo11n.sha256"))
        if not report.verified:
            raise RuntimeError(report.error or "YOLO model SHA-256 verification failed.")
    elif sha_sidecar.is_file():
        report = verify_model_sha256(model_path, sha_sidecar)
        if not report.verified:
            raise RuntimeError(report.error or "YOLO model SHA-256 verification failed.")
    try:
        os.environ.setdefault("YOLO_CONFIG_DIR", str(_yolo_config_dir()))
        os.environ.setdefault("YOLO_AUTOINSTALL", "false")
        os.environ.setdefault("YOLO_OFFLINE", "true")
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
    if config.flood_filter != "none" and config.filter_strength:
        from core.preprocessing.flood import enhance
        image_rgb = enhance(image_rgb, config.flood_filter, config.filter_strength)
    image = _prepare_bgr(image_rgb, config.yolo_preprocessing)
    height, width = image.shape[:2]
    model_path = str(Path(config.yolo_model_path or resource_path("models/yolo11n.pt")).resolve())
    regions = [(0, 0, width, height)]
    tile = config.yolo_tile_size
    if config.yolo_tiling and (width > tile or height > tile):
        regions.extend((x, y, min(x + tile, width), min(y + tile, height))
                       for y in _starts(height, tile, 0.25)
                       for x in _starts(width, tile, 0.25))
    boxes, scores = [], []
    device = _select_inference_device()
    with _LOCK:
        model = _load_model(model_path)
        for x, y, right, bottom in regions:
            result = model.predict(
                source=image[y:bottom, x:right], classes=[0],
                conf=config.yolo_confidence, iou=config.fusion_iou_threshold,
                imgsz=config.yolo_image_size, device=device, verbose=False,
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
