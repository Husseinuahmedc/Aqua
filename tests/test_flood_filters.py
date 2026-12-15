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
