import numpy as np
import pytest

from audioscope import signals

FS = 48000


def test_sine_has_requested_length_and_amplitude():
    x = signals.sine(1000, 0.5, 1.0, FS)
    assert len(x) == FS
    assert np.isclose(np.max(np.abs(x)), 0.5)


def test_square_has_no_zero_samples():
    x = signals.square(1000, 0.5, 1.0, FS)
    assert np.all(np.abs(x) == 0.5)


@pytest.mark.parametrize("make", [signals.white_noise, signals.pink_noise])
def test_noise_has_requested_rms(make):
    x = make(0.1, 2.0, FS, seed=1)
    assert np.isclose(np.sqrt(np.mean(x ** 2)), 0.1)


def test_stereo_shape_and_channel_order():
    left = np.ones(10)
    right = -np.ones(10)
    x = signals.stereo(left, right)
    assert x.shape == (10, 2)
    assert np.all(x[:, 0] == 1) and np.all(x[:, 1] == -1)


def test_stereo_rejects_different_lengths():
    with pytest.raises(ValueError):
        signals.stereo(np.ones(10), np.ones(11))
