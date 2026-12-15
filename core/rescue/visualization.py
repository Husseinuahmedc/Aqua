"""RGB candidate overlays, CLAHE enhancement, and ROI loupe helpers."""

from typing import Iterable, Mapping, Protocol

import cv2
import numpy as np

from core.preprocessing.validation import validate_image
from core.rescue.candidates import Candidate, format_category_label

_CATEGORY_COLORS_RGB = {
    "person-like": (212, 91, 46),
    "floating-object-like": (24, 117, 145),
    "unknown": (151, 103, 24),
}
_SELECTED_HIGHLIGHT_RGB = (19, 122, 112)
_SELECTED_OUTER_RGB = (255, 255, 255)

EMERALD_RGB = (16, 185, 129)
AMBER_RGB = (245, 158, 11)
OBSIDIAN_RGB = (11, 18, 23)


class TacticalTargetLike(Protocol):
    """Minimal protocol required to render tactical reticles on an RGB frame."""

    target_id: str
    candidate: Candidate


def apply_clahe_rgb(
    image_rgb: np.ndarray,
    *,
    clip_limit: float = 2.2,
    tile_grid_size: tuple[int, int] = (8, 8),
) -> np.ndarray:
    """Apply LAB luminance CLAHE contrast enhancement without mutating input."""
    validate_image(image_rgb, "RGB")
    lab = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2LAB)
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_grid_size)
    lab[:, :, 0] = clahe.apply(lab[:, :, 0])
    return cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)


def extract_roi_loupe_rgb(
    image_rgb: np.ndarray,
    bbox: tuple[int, int, int, int],
    *,
    zoom: float = 4.0,
    output_size: tuple[int, int] = (104, 104),
) -> np.ndarray:
    """Extract a zoomed ROI crop centered on ``bbox`` from raw uncompressed RGB pixels."""
    validate_image(image_rgb, "RGB")
    img_h, img_w = image_rgb.shape[:2]
    out_w, out_h = output_size
    x, y, w, h = bbox
    cx = x + w / 2.0
    cy = y + h / 2.0

    # Ensure at least the target box plus water context is visible; for small
    # swimmers this yields a true 4.0x magnification inside the loupe frame.
    pad_x = max(6, int(round(w * 0.28)))
    pad_y = max(6, int(round(h * 0.28)))
    min_src_w = max(w + 2 * pad_x, int(round(out_w / zoom)))
    min_src_h = max(h + 2 * pad_y, int(round(out_h / zoom)))
    src_side = max(min_src_w, min_src_h)
    src_w = min(img_w, max(1, src_side))
    src_h = min(img_h, max(1, src_side))

    left = int(round(cx - src_w / 2.0))
    top = int(round(cy - src_h / 2.0))
    left = max(0, min(img_w - src_w, left))
    top = max(0, min(img_h - src_h, top))
    crop = image_rgb[top : top + src_h, left : left + src_w]

    scale = min(zoom, out_w / max(1, crop.shape[1]), out_h / max(1, crop.shape[0]))
    resized_w = max(1, min(out_w, int(round(crop.shape[1] * scale))))
    resized_h = max(1, min(out_h, int(round(crop.shape[0] * scale))))
    interp = cv2.INTER_CUBIC if scale >= 1.0 else cv2.INTER_AREA
    zoomed = cv2.resize(crop, (resized_w, resized_h), interpolation=interp)

    canvas = np.full((out_h, out_w, 3), OBSIDIAN_RGB, dtype=np.uint8)
    offset_x = (out_w - resized_w) // 2
    offset_y = (out_h - resized_h) // 2
    canvas[offset_y : offset_y + resized_h, offset_x : offset_x + resized_w] = zoomed
    return canvas


def draw_tactical_reticles_rgb(
    image_rgb: np.ndarray,
    targets: Iterable[TacticalTargetLike | Mapping[str, object]],
    *,
    selected_candidate_id: str | None = None,
    high_conf_threshold: float = 0.50,
) -> np.ndarray:
    """Render AquaRescue open-corner reticles onto a high-res RGB copy."""
    validate_image(image_rgb, "RGB")
    overlay = image_rgb.copy()
    height_px, width_px = overlay.shape[:2]
    scale = max(1.0, min(width_px, height_px) / 900.0)
    thickness = max(2, int(round(2.0 * scale)))
    font_scale = 0.46 * scale

    for target in targets:
        if isinstance(target, Mapping):
            target_id = str(target["target_id"])
            candidate: Candidate = target["candidate"]  # type: ignore[assignment]
        else:
            target_id = target.target_id
            candidate = target.candidate
        if candidate.review_status == "false_alarm":
            continue

        x, y, w, h = candidate.bbox
        x1 = max(0, min(width_px - 1, x))
        y1 = max(0, min(height_px - 1, y))
        x2 = max(x1 + 1, min(width_px - 1, x + w - 1))
        y2 = max(y1 + 1, min(height_px - 1, y + h - 1))
        bw = x2 - x1
        bh = y2 - y1

        conf = candidate.detection_confidence if candidate.detection_confidence is not None else candidate.rule_score
        is_high = conf >= high_conf_threshold
        color = EMERALD_RGB if is_high else AMBER_RGB
        is_selected = candidate.candidate_id == selected_candidate_id

        bracket = max(int(round(8 * scale)), min(int(round(20 * scale)), int(min(bw, bh) * 0.28)))
        # Subtle dark outline behind brackets so reticles pop over bright sun glare.
        outline_thick = thickness + 2
        for px, py, dx, dy in (
            (x1, y1, 1, 1),
            (x2, y1, -1, 1),
            (x1, y2, 1, -1),
            (x2, y2, -1, -1),
        ):
            cv2.line(overlay, (px, py), (px + dx * bracket, py), OBSIDIAN_RGB, outline_thick, cv2.LINE_AA)
            cv2.line(overlay, (px, py), (px, py + dy * bracket), OBSIDIAN_RGB, outline_thick, cv2.LINE_AA)
            cv2.line(overlay, (px, py), (px + dx * bracket, py), color, thickness, cv2.LINE_AA)
            cv2.line(overlay, (px, py), (px, py + dy * bracket), color, thickness, cv2.LINE_AA)

        pct = int(round(conf * 100))

        pill_text = f"{target_id} | {pct}%"
        (text_w, text_h), baseline = cv2.getTextSize(
            pill_text, cv2.FONT_HERSHEY_SIMPLEX, font_scale, max(1, int(round(scale)))
        )
        pad_x = max(5, int(round(6 * scale)))
        pad_y = max(3, int(round(4 * scale)))
        pill_w = text_w + pad_x * 2
        pill_h = text_h + pad_y * 2
        pill_x = max(2, min(width_px - pill_w - 2, x1))
        pill_y = y1 - pill_h - max(4, int(round(4 * scale)))
        if pill_y < 2:
            pill_y = min(height_px - pill_h - 2, y2 + max(4, int(round(4 * scale))))

        solid_pill = is_high or is_selected
        if solid_pill:
            cv2.rectangle(overlay, (pill_x, pill_y), (pill_x + pill_w, pill_y + pill_h), color, -1)
            text_color = OBSIDIAN_RGB
        else:
            cv2.rectangle(overlay, (pill_x, pill_y), (pill_x + pill_w, pill_y + pill_h), OBSIDIAN_RGB, -1)
            cv2.rectangle(overlay, (pill_x, pill_y), (pill_x + pill_w, pill_y + pill_h), color, max(1, thickness - 1))
            text_color = color
        cv2.putText(
            overlay,
            pill_text,
            (pill_x + pad_x, pill_y + pad_y + text_h - baseline // 2 + 1),
            cv2.FONT_HERSHEY_SIMPLEX,
            font_scale,
            text_color,
            max(1, int(round(1.3 * scale))),
            cv2.LINE_AA,
        )
    return overlay


def draw_candidate_boxes_rgb(
    image_rgb: np.ndarray,
    candidates: tuple[Candidate, ...],
    *,
    selected_candidate_id: str | None = None,
) -> np.ndarray:
    """Draw labeled candidate boxes on a new RGB array without mutating input.

    When ``selected_candidate_id`` matches a candidate, that region is drawn
    with a high-contrast double border and its readable category label so the
    human reviewer can locate it immediately.
    """
    validate_image(image_rgb, "RGB")
    overlay = image_rgb.copy()
    height_px, width_px = overlay.shape[:2]
    selected_entry: tuple[int, Candidate] | None = None

    for index, candidate in enumerate(candidates, start=1):
        if candidate.candidate_id == selected_candidate_id:
            selected_entry = (index, candidate)
            continue
        x, y, width, height = candidate.bbox
        color = _CATEGORY_COLORS_RGB[candidate.category]
        if candidate.detection_confidence is not None:
            color = (22, 170, 100) if candidate.confidence_band == "higher_confidence" else (225, 145, 25)
        cv2.rectangle(
            overlay,
            (x, y),
            (x + width - 1, y + height - 1),
            color,
            2,
        )
        cv2.putText(
            overlay,
            (f"C{index} {candidate.detection_confidence:.0%}"
             if candidate.detection_confidence is not None else f"C{index}"),
            (x, max(12, y - 4)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            color,
            1,
            cv2.LINE_AA,
        )

    if selected_entry is not None:
        index, candidate = selected_entry
        x, y, width, height = candidate.bbox
        x1 = max(0, x - 2)
        y1 = max(0, y - 2)
        x2 = min(width_px - 1, x + width + 1)
        y2 = min(height_px - 1, y + height + 1)
        cv2.rectangle(overlay, (x1, y1), (x2, y2), _SELECTED_OUTER_RGB, 4)
        cv2.rectangle(
            overlay,
            (x, y),
            (x + width - 1, y + height - 1),
            _SELECTED_HIGHLIGHT_RGB,
            2,
        )
        label = f"C{index} {format_category_label(candidate.category)}"
        cv2.putText(
            overlay,
            label,
            (x, max(14, y - 6)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.48,
            _SELECTED_HIGHLIGHT_RGB,
            2,
            cv2.LINE_AA,
        )
    return overlay
