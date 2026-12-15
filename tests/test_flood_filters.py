import numpy as np
import pytest
from core.preprocessing.flood import enhance, FILTERS


@pytest.mark.parametrize("key", FILTERS)
def test_view_filters_preserve_source_and_dimensions(key):
    frame = np.random.default_rng(2).integers(0, 256, (61, 92, 3), dtype=np.uint8)
    original = frame.copy()
    out = enhance(frame, key)
    assert out.shape == frame.shape and out.dtype == frame.dtype
    assert np.array_equal(original, frame)
    assert np.array_equal(enhance(frame, key, 0), original)
    assert np.array_equal(out, frame) == (key == "none")


def test_water_and_shadow_tone_curves():
    ramp = np.repeat(np.arange(256, dtype=np.uint8)[None, :, None], 3, axis=2)
    for key in ("reflection", "shadow"):
        values = enhance(ramp, key)[0, :, 0].astype(int)
        assert np.all(np.diff(values) >= 0)
        if key == "reflection":
            assert values[240] < 220 and values[20] == 20
        else:
            assert values[40] > 55 and values[250] == 250


def test_noise_filter_retains_large_edge():
    image = np.random.default_rng(1).normal(50, 6, (120, 160)).astype(np.uint8)
    image[:, 80:] += 120
    out = enhance(np.repeat(image[:, :, None], 3, axis=2), "noise")
    assert out[:, :75].std() < image[:, :75].std()
    assert out[:, 80].mean() - out[:, 79].mean() > 100

def test_yolo_receives_corrected_pixels(monkeypatch):
    from types import SimpleNamespace
    from core.rescue import yolo_detector as detector
    from core.rescue.pipeline import RescueConfig
    captured = []
    class Fake:
        def predict(self, source, **kwargs):
            captured.append(source.copy())
            return [SimpleNamespace(boxes=None)]
    monkeypatch.setattr(detector, "_load_model", lambda _: Fake())
    monkeypatch.setattr(detector, "_select_inference_device", lambda: "cpu")
    frame = np.full((100, 100, 3), (25, 42, 50), dtype=np.uint8)
    for strength in (0, 35, 75):
        config = RescueConfig(backend="yolo", flood_filter="shadow", filter_strength=strength)
        detector.detect_people_rgb(frame, image_id="sample", frame_index=0, config=config)
        assert np.array_equal(captured[-1], enhance(frame, "shadow", strength)[:, :, ::-1])
    assert captured[0].mean() < captured[1].mean() < captured[2].mean()
