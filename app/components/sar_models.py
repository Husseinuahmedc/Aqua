"""Shared data models and calibrated detection profiles for AquaRescue 2.0."""

from dataclasses import dataclass, replace
from typing import Mapping, Sequence

from core.rescue.candidates import Candidate, CandidateReviewStatus
from core.rescue.pipeline import RescueConfig
from core.rescue.video import TrackedCandidate

HIGH_CONFIDENCE_THRESHOLD = 0.50


@dataclass(frozen=True)
class DetectionProfile:
    """Calibrated inference preset selectable from the top command bar."""

    key: str
    label: str
    metadata_badge: str
    confidence: float
    review_threshold: float
    image_size: int
    tiling: bool
    tile_size: int = 640
    description: str = ""

    def to_rescue_config(self) -> RescueConfig:
        """Build a validated core RescueConfig matching this preset."""
        return RescueConfig(
            backend="yolo",
            yolo_confidence=self.confidence,
            yolo_review_threshold=self.review_threshold,
            yolo_image_size=self.image_size,
            yolo_preprocessing="original",
            yolo_tiling=self.tiling,
            yolo_tile_size=self.tile_size,
        )


STANDARD_FLOOD_PROFILE = DetectionProfile(
    key="standard_flood",
    label="Flood Mode (0.25)",
    metadata_badge="Flood Mode",
    confidence=0.25,
    review_threshold=HIGH_CONFIDENCE_THRESHOLD,
    image_size=960,
    tiling=False,
    description="Default calibrated profile: conf 0.25, full-frame 960px inference.",
)

HIGH_ALTITUDE_PROFILE = DetectionProfile(
    key="high_altitude",
    label="Small Swimmer (0.20 + Tile)",
    metadata_badge="Small Swimmer",
    confidence=0.20,
    review_threshold=HIGH_CONFIDENCE_THRESHOLD,
    image_size=960,
    tiling=True,
    tile_size=640,
    description="High-altitude maritime sweep: conf 0.20 + 25% overlapping 640px tiles.",
)

DETECTION_PROFILES: tuple[DetectionProfile, ...] = (
    STANDARD_FLOOD_PROFILE,
    HIGH_ALTITUDE_PROFILE,
)


@dataclass(frozen=True)
class TriageTarget:
    """UI triage wrapper pairing a Candidate with its sorted target label."""

    target_id: str
    candidate: Candidate
    frame_index: int | None = None
    timestamp_ms: float | None = None
    track_id: str = ""
    persistence_frames: int = 1

    @property
    def candidate_id(self) -> str:
        return self.candidate.candidate_id

    @property
    def confidence(self) -> float:
        if self.candidate.detection_confidence is not None:
            return float(self.candidate.detection_confidence)
        return float(self.candidate.rule_score)

    @property
    def is_high_confidence(self) -> bool:
        return self.confidence >= HIGH_CONFIDENCE_THRESHOLD

    @property
    def review_status(self) -> CandidateReviewStatus:
        return self.candidate.review_status

    @property
    def is_confirmed(self) -> bool:
        return self.candidate.review_status == "confirmed"

    @property
    def is_dismissed(self) -> bool:
        return self.candidate.review_status == "false_alarm"

    @property
    def is_pending_review(self) -> bool:
        return self.candidate.review_status == "needs_review"

    def with_status(self, status: CandidateReviewStatus) -> "TriageTarget":
        return replace(
            self,
            candidate=replace(self.candidate, review_status=status),
        )

    def to_export_mapping(self) -> dict[str, object]:
        return {
            "target_id": self.target_id,
            "candidate": self.candidate,
            "frame_index": self.frame_index if self.frame_index is not None else self.candidate.frame_index,
            "timestamp_ms": self.timestamp_ms,
            "track_id": self.track_id,
        }


def _candidate_sort_key(candidate: Candidate) -> tuple[float, int, int, str]:
    conf = (
        float(candidate.detection_confidence)
        if candidate.detection_confidence is not None
        else float(candidate.rule_score)
    )
    x, y, _w, _h = candidate.bbox
    return (-conf, y, x, candidate.candidate_id)


def build_triage_targets(
    candidates: Sequence[Candidate],
    *,
    frame_index: int | None = None,
    timestamp_ms: float | None = None,
    track_lookup: Mapping[str, tuple[str, int]] | None = None,
) -> tuple[TriageTarget, ...]:
    """Sort candidates by confidence descending and assign Person 1, Person 2, ... IDs."""
    ordered = sorted(candidates, key=_candidate_sort_key)
    lookup = track_lookup or {}
    targets: list[TriageTarget] = []
    for idx, candidate in enumerate(ordered, start=1):
        track_id, persistence = lookup.get(candidate.candidate_id, ("", 1))
        targets.append(
            TriageTarget(
                target_id=f"Person {idx}",
                candidate=candidate,
                frame_index=frame_index if frame_index is not None else candidate.frame_index,
                timestamp_ms=timestamp_ms,
                track_id=track_id,
                persistence_frames=persistence,
            )
        )
    return tuple(targets)


def build_triage_targets_from_tracked(
    tracked: Sequence[TrackedCandidate],
    *,
    frame_index: int,
    timestamp_ms: float | None = None,
) -> tuple[TriageTarget, ...]:
    """Create sorted TriageTarget entries from one video frame's tracked detections."""
    track_lookup = {
        item.candidate.candidate_id: (item.track_id, item.persistence_frames)
        for item in tracked
    }
    candidates = [item.candidate for item in tracked]
    return build_triage_targets(
        candidates,
        frame_index=frame_index,
        timestamp_ms=timestamp_ms,
        track_lookup=track_lookup,
    )
