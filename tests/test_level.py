"""Testy analizatora poziomu na sygnałach o znanym wyniku (eksperyment E2).

Tolerancja 0,01 dB: dużo mniej, niż jest w stanie usłyszeć człowiek,
i wystarczająco dużo, żeby nie przeszkadzały błędy zaokrągleń.
"""

import math

import numpy as np
import pytest

from audioscope import signals
from audioscope.analyzers import LevelAnalyzer
from audioscope.engine import analyze_array

FS = 48000
TOL_DB = 0.01


def measure(signal, **kwargs):
    (result,) = analyze_array(signal, FS, [LevelAnalyzer(**kwargs)])
    return result


def test_sine_peak_rms_and_crest():
    r = measure(signals.sine(1000, 0.5, 1.0, FS))
    assert abs(r.peak_dbfs[0] - (-6.02)) < TOL_DB
    assert abs(r.rms_dbfs[0] - (-9.03)) < TOL_DB
    assert abs(r.crest_db[0] - 3.01) < TOL_DB


def test_square_crest_is_zero():
    r = measure(signals.square(1000, 0.5, 1.0, FS))
    assert abs(r.crest_db[0]) < TOL_DB


def test_silence_is_minus_inf_and_crest_undefined():
    r = measure(signals.silence(1.0, FS))
    assert r.peak_dbfs[0] == -math.inf
    assert r.rms_dbfs[0] == -math.inf
    assert math.isnan(r.crest_db[0])


def test_stereo_channels_are_measured_separately():
    x = signals.stereo(signals.sine(1000, 0.5, 1.0, FS), signals.sine(1000, 0.25, 1.0, FS))
    r = measure(x)
    assert abs(r.peak_dbfs[0] - (-6.02)) < TOL_DB
    assert abs(r.peak_dbfs[1] - (-12.04)) < TOL_DB


def test_time_series_has_one_value_per_window():
    r = measure(signals.sine(1000, 0.5, 1.0, FS), window_s=0.1)
    assert r.rms_series.shape == (10, 1)
    assert np.allclose(r.times_s, np.arange(10) * 0.1)
    assert np.all(np.abs(r.rms_series_dbfs - (-9.03)) < TOL_DB)


def test_partial_last_window_is_kept():
    r = measure(signals.sine(1000, 0.5, 1.05, FS), window_s=0.1)
    assert r.rms_series.shape == (11, 1)


def test_time_series_follows_level_changes():
    # 0,5 s ciszy, potem 0,5 s sinusa: pierwsze 5 okien -inf, kolejne -9,03 dBFS
    x = np.concatenate([signals.silence(0.5, FS), signals.sine(1000, 0.5, 0.5, FS)])
    r = measure(x, window_s=0.1)
    assert np.all(r.rms_series_dbfs[:5, 0] == -math.inf)
    assert np.all(np.abs(r.rms_series_dbfs[5:, 0] - (-9.03)) < TOL_DB)


def test_invalid_window_is_rejected():
    with pytest.raises(ValueError):
        LevelAnalyzer(window_s=0)
