"""Unit tests for AquaRescue 2.0 resource paths, SHA-256 verification, and visual helpers."""

from pathlib import Path
import sys

import numpy as np

from core.rescue.candidates import Candidate
from core.rescue.visualization import (
    apply_clahe_rgb,
    draw_tactical_reticles_rgb,
    extract_roi_loupe_rgb,
)
from core.rescue.yolo_detector import verify_model_sha256
from core.resources import is_frozen, resource_path


def test_resource_path_supports_source_and_meipass(tmp_path: Path, monkeypatch) -> None:
    source_model = resource_path("models/yolo11n.pt")
    assert source_model.is_file()
    assert not is_frozen()

    bundled_dir = tmp_path / "bundle_root"
    (bundled_dir / "models").mkdir(parents=True)
    fake_pt = bundled_dir / "models" / "yolo11n.pt"
    fake_pt.write_bytes(b"weights")

    monkeypatch.setattr(sys, "_MEIPASS", str(bundled_dir), raising=False)
    assert is_frozen()
    assert resource_path("models/yolo11n.pt") == fake_pt


def test_verify_model_sha256_passes_and_detects_mismatch(tmp_path: Path) -> None:
    report = verify_model_sha256()
    assert report.verified is True
    assert len(report.actual_digest) == 64
    assert report.actual_digest == report.expected_digest

    bad_pt = tmp_path / "corrupt.pt"
    bad_sha = tmp_path / "corrupt.sha256"
    bad_pt.write_bytes(b"tampered")
    bad_sha.write_text("0" * 64, encoding="utf-8")
    failed = verify_model_sha256(bad_pt, bad_sha)
    assert failed.verified is False
    assert "failed" in (failed.error or "").lower()


def test_clahe_loupe_and_tactical_reticle_rendering() -> None:
    rgb = np.full((120, 160, 3), (40, 80, 110), dtype=np.uint8)
    rgb[50:66, 70:86] = (230, 120, 40)
    original = rgb.copy()

    clahe = apply_clahe_rgb(rgb)
    assert clahe.shape == rgb.shape
    assert clahe.dtype == np.uint8
    assert np.array_equal(rgb, original)

    loupe = extract_roi_loupe_rgb(rgb, (70, 50, 16, 16), zoom=4.0, output_size=(104, 104))
    assert loupe.shape == (104, 104, 3)
    assert loupe.dtype == np.uint8
    assert np.array_equal(rgb, original)

    active = Candidate(
        candidate_id="c1",
        image_id="img",
        frame_index=None,
        bbox=(70, 50, 16, 16),
        center=(78.0, 58.0),
        area_pixels=256,
        category="person-like",
        features={},
        rule_score=0.82,
        source_methods=("yolo",),
        review_status="needs_review",
        detection_confidence=0.82,
        confidence_band="higher_confidence",
    )
    dismissed = Candidate(
        candidate_id="c2",
        image_id="img",
        frame_index=None,
        bbox=(10, 10, 12, 12),
        center=(16.0, 16.0),
        area_pixels=144,
        category="person-like",
        features={},
        rule_score=0.25,
        source_methods=("yolo",),
        review_status="false_alarm",
        detection_confidence=0.25,
        confidence_band="needs_review",
    )

    annotated = draw_tactical_reticles_rgb(
        rgb,
        [
            {"target_id": "Person 1", "candidate": active},
            {"target_id": "Person 2", "candidate": dismissed},
        ],
    )
    assert annotated.shape == rgb.shape
    # Active target region is annotated, dismissed target region remains untouched
    assert not np.array_equal(annotated[40:72, 65:95], original[40:72, 65:95])
    assert np.array_equal(annotated[8:26, 8:26], original[8:26, 8:26])
