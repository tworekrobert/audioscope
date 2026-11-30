"""Testy analizatora stereo na przypadkach wzorcowych (eksperyment E2)."""

import math

import numpy as np
import pytest

from audioscope import signals
from audioscope.analyzers import StereoAnalyzer
from audioscope.engine import analyze_array

FS = 48000


def stereo_of(left, right, block_size=65536, **kwargs):
    (r,) = analyze_array(signals.stereo(left, right), FS, [StereoAnalyzer(**kwargs)], block_size=block_size)
    return r


def test_identical_channels_are_mono():
    x = signals.pink_noise(0.1, 2.0, FS, seed=1)
    r = stereo_of(x, x)
    assert r.correlation == pytest.approx(1.0, abs=1e-9)
    assert r.balance_db == pytest.approx(0.0, abs=1e-9)


def test_inverted_polarity_is_minus_one():
    x = signals.pink_noise(0.1, 2.0, FS, seed=1)
    assert stereo_of(x, -x).correlation == pytest.approx(-1.0, abs=1e-9)


def test_independent_noise_is_near_zero():
    r = stereo_of(signals.white_noise(0.1, 5.0, FS, seed=1), signals.white_noise(0.1, 5.0, FS, seed=2))
    assert abs(r.correlation) < 0.02


def test_sine_and_cosine_are_uncorrelated():
    # Ten sam ton przesunięty o ćwierć okresu (90 stopni): korelacja 0
    left = signals.sine(1000, 0.5, 1.0, FS)
    right = signals.sine(1000, 0.5, 1.0, FS, phase_rad=np.pi / 2)
    assert abs(stereo_of(left, right).correlation) < 1e-6


def test_balance_left_louder_by_6_db():
    x = signals.sine(1000, 1.0, 1.0, FS)
    assert stereo_of(0.5 * x, 0.25 * x).balance_db == pytest.approx(6.02, abs=0.01)


def test_one_silent_channel():
    x = signals.sine(1000, 0.5, 1.0, FS)
    r = stereo_of(x, np.zeros_like(x))
    assert math.isnan(r.correlation)
    assert r.balance_db == math.inf


def test_silence_is_undefined():
    r = stereo_of(np.zeros(FS), np.zeros(FS))
    assert math.isnan(r.correlation) and math.isnan(r.balance_db)


def test_mono_file_has_no_stereo_values():
    (r,) = analyze_array(signals.sine(1000, 0.5, 1.0, FS), FS, [StereoAnalyzer()])
    assert r.is_stereo is False
    assert math.isnan(r.correlation)


def test_series_follows_changes():
    # 2 s jak mono, potem 2 s w przeciwfazie: okna 400 ms
    x = signals.pink_noise(0.1, 4.0, FS, seed=5)
    half = len(x) // 2
    right = np.concatenate([x[:half], -x[half:]])
    r = stereo_of(x, right)
    assert len(r.correlation_series) == 10
    assert np.allclose(r.correlation_series[:5], 1.0)
    assert np.allclose(r.correlation_series[5:], -1.0)
    # Całość: pół na pół, więc blisko 0 (nie dokładnie 0, bo szum różowy
    # ma w obu połówkach trochę inną energię)
    assert r.correlation == pytest.approx(0.0, abs=0.15)


@pytest.mark.parametrize("block_size", [64, 1000, 4096, 65536])
def test_result_does_not_depend_on_block_size(block_size):
    left = signals.pink_noise(0.1, 3.3, FS, seed=1)
    right = 0.7 * left + signals.white_noise(0.05, 3.3, FS, seed=2)
    ref = stereo_of(left, right, block_size=len(left))
    r = stereo_of(left, right, block_size=block_size)
    assert r.correlation == pytest.approx(ref.correlation, abs=1e-12)
    assert np.allclose(r.correlation_series, ref.correlation_series, atol=1e-12, rtol=0)
    assert np.allclose(r.balance_series_db, ref.balance_series_db, atol=1e-9, rtol=0)
