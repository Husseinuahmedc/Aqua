"""Detector adapter contracts independent of model quality or downloads."""
from types import SimpleNamespace

import numpy as np
import pytest

from core.rescue import yolo_detector as detector
from core.rescue.candidates import describe_candidate_reasoning
from core.rescue.pipeline import RescueConfig, analyze_rescue_image


class Tensor:
    def __init__(self, values):
        self.values = np.asarray(values)
    def cpu(self):
        return self
    def numpy(self):
        return self.values


class FakeModel:
    def __init__(self, boxes):
        self.boxes = boxes
        self.calls = []
    def predict(self, **kwargs):
        self.calls.append(kwargs)
        return [SimpleNamespace(boxes=self.boxes)]


def boxes(xyxy=(), conf=(), cls=()):
    return SimpleNamespace(xyxy=Tensor(xyxy), conf=Tensor(conf), cls=Tensor(cls))


def test_person_filter_clipping_nms_color_order_and_review_bands(monkeypatch):
    model = FakeModel(boxes(
        [[-3, -2, 18.2, 25.6], [-2, -1, 18, 25], [30, 20, 48, 45],
         [10, 10, 20, 20], [20, 20, 20, 20]],
        [.91, .80, .41, .95, .99], [0, 0, 0, 2, 0]))
    monkeypatch.setattr(detector, '_load_model', lambda _: model)
    rgb = np.zeros((50, 60, 3), dtype=np.uint8)
    rgb[:, :] = [200, 80, 30]
    original = rgb.copy()
    result = analyze_rescue_image(rgb, image_id='photo', config=RescueConfig(backend='yolo'))
    assert np.array_equal(rgb, original)
    assert model.calls[0]['source'][0, 0].tolist() == [30, 80, 200]
    assert model.calls[0]['classes'] == [0]
    assert len(result.candidates) == 2
    first, second = result.candidates
    assert first.bbox == (0, 0, 19, 26)
    assert first.confidence_band == 'higher_confidence'
    assert second.confidence_band == 'needs_review'
    assert first.review_status == second.review_status == 'needs_review'
    assert first.to_record()['rule_score'] is None
    assert first.to_record()['detection_confidence'] == .91
    assert 'YOLO' in describe_candidate_reasoning(first)


def test_no_detections_returns_empty_without_dip_fallback(monkeypatch):
    monkeypatch.setattr(detector, '_load_model', lambda _: FakeModel(boxes()))
    result = analyze_rescue_image(np.zeros((60, 80, 3), np.uint8), config=RescueConfig(backend='yolo'))
    assert result.candidates == ()


def test_tiles_map_boxes_back_to_original_coordinates(monkeypatch):
    class TileModel:
        calls = 0
        def predict(self, **kwargs):
            self.calls += 1
            # Only a detection in the final tile, whose origin is x=36.
            b = boxes([[2, 3, 12, 15]], [.8], [0]) if self.calls == 3 else boxes()
            return [SimpleNamespace(boxes=b)]
    model = TileModel()
    monkeypatch.setattr(detector, '_load_model', lambda _: model)
    result = analyze_rescue_image(
        np.zeros((50, 100, 3), np.uint8),
        config=RescueConfig(backend='yolo', yolo_tiling=True, yolo_tile_size=64),
    )
    assert model.calls == 3
    assert result.candidates[0].bbox == (38, 3, 10, 12)


@pytest.mark.parametrize('kwargs', [
    {'yolo_confidence': float('nan')}, {'yolo_confidence': 0},
    {'yolo_review_threshold': .1}, {'yolo_preprocessing': 'bad'},
    {'backend': 'unknown'}, {'yolo_tile_size': 0},
])
def test_invalid_detector_settings(kwargs):
    with pytest.raises(ValueError):
        RescueConfig(**kwargs)


def test_single_detector_for_images_and_video():
    from app.components.sar_models import STANDARD_FLOOD_PROFILE
    config = STANDARD_FLOOD_PROFILE.to_rescue_config()
    assert config.backend == "yolo"
    assert config.yolo_confidence == 0.25
    assert config.yolo_image_size == 960
    assert not config.yolo_tiling
