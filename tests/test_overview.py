"""Testy przeglądu przebiegu: żaden szczyt nie może zginąć."""

import numpy as np
import pytest

from audioscope import signals
from audioscope.analyzers import OverviewAnalyzer
from audioscope.engine import analyze_array

FS = 48000


def overview(x, block_size=65536, **kwargs):
    (r,) = analyze_array(x, FS, [OverviewAnalyzer(**kwargs)], block_size=block_size)
    return r


def test_short_transient_is_kept():
    x = np.zeros(10 * FS)
    x[123456] = 0.98  # pojedyncza krótka próbka (transjent)
    x[400000] = -0.7
    r = overview(x)
    assert r.maximum.max() == pytest.approx(0.98)
    assert r.minimum.min() == pytest.approx(-0.7)
    assert r.times_s[np.argmax(r.maximum[:, 0])] == pytest.approx(2.57, abs=0.01)


def test_number_of_points_and_values():
    x = signals.sine(1000, 0.5, 2.0, FS)
    r = overview(x, resolution_s=0.01)
    assert r.maximum.shape == (200, 1)
    assert np.allclose(r.maximum, 0.5, atol=1e-3)
    assert np.allclose(r.minimum, -0.5, atol=1e-3)


def test_stereo_channels_separate():
    x = signals.stereo(signals.sine(1000, 0.5, 1.0, FS), signals.sine(1000, 0.25, 1.0, FS))
    r = overview(x)
    assert r.maximum[:, 0].max() == pytest.approx(0.5, abs=1e-3)
    assert r.maximum[:, 1].max() == pytest.approx(0.25, abs=1e-3)


@pytest.mark.parametrize("block_size", [64, 1000, 4096])
def test_result_does_not_depend_on_block_size(block_size):
    x = signals.stereo(signals.white_noise(0.2, 2.37, FS, seed=1), signals.pink_noise(0.1, 2.37, FS, seed=2))
    ref = overview(x, block_size=len(x))
    r = overview(x, block_size=block_size)
    assert np.array_equal(r.minimum, ref.minimum) and np.array_equal(r.maximum, ref.maximum)
