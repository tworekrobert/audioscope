"""Testy analizatora true peak (ITU-R BS.1770, aneks 2)."""

import numpy as np
import pytest

from audioscope import signals
from audioscope.analyzers import LevelAnalyzer, TruePeakAnalyzer
from audioscope.analyzers.truepeak import BS1770_TRUE_PEAK_PHASES
from audioscope.engine import analyze_array


def measure(x, fs, block=4096):
    x = np.asarray(x, dtype=float)
    if x.ndim == 1:
        x = x[:, np.newaxis]
    analyzer = TruePeakAnalyzer()
    analyzer.start(fs, x.shape[1])
    for i in range(0, len(x), block):
        analyzer.process(x[i:i + block])
    return analyzer.result()


def test_filter_coefficients_are_symmetric_between_phases():
    # Fazy 2 i 3 to odwrócone fazy 1 i 0 (filtr o liniowej fazie)
    assert np.array_equal(BS1770_TRUE_PEAK_PHASES[3], BS1770_TRUE_PEAK_PHASES[0][::-1])
    assert np.array_equal(BS1770_TRUE_PEAK_PHASES[2], BS1770_TRUE_PEAK_PHASES[1][::-1])


@pytest.mark.parametrize("fs", [44100, 48000, 96000])
def test_peak_between_samples_is_found(fs):
    # Sinus fs/4 z fazą 45°: każda próbka ma 0.707 amplitudy, a szczyt leży między próbkami.
    # Zwykły peak pokazuje -3 dB za mało, true peak powinien być blisko -6.02 dB (amplituda 0.5).
    x = signals.sine(fs / 4, 0.5, 1.0, fs, phase_rad=np.pi / 4)
    sample_peak_db = 20 * np.log10(np.max(np.abs(x)))
    tp = measure(x, fs).max_dbtp
    assert sample_peak_db == pytest.approx(-9.03, abs=0.01)
    assert -6.4 < tp < -5.8  # tolerancja testów EBU Tech 3341: +0.2 / -0.4 dB


def test_true_peak_is_never_below_sample_peak():
    fs = 48000
    x = signals.pink_noise(0.2, 3.0, fs, seed=3)
    tp = measure(x, fs).true_peak[0]
    assert tp >= np.max(np.abs(x))


def test_slow_sine_true_peak_equals_sample_peak():
    fs = 48000
    x = signals.sine(100, 0.5, 1.0, fs)
    # Filtr z normy ma w paśmie niewielkie zafalowania (ok. 0.01 dB)
    assert measure(x, fs).max_dbtp == pytest.approx(-6.02, abs=0.05)


def test_result_does_not_depend_on_block_size():
    fs = 44100
    x = signals.demo_song(fs)[: fs * 10]
    reference = measure(x, fs, block=len(x)).true_peak
    for block in (1, 64, 1000, 4096):
        if block == 1:
            part = x[: fs // 2]
            assert np.array_equal(measure(part, fs, block=1).true_peak,
                                  measure(part, fs, block=len(part)).true_peak)
        else:
            assert np.array_equal(measure(x, fs, block=block).true_peak, reference)


def test_channels_are_measured_separately():
    fs = 48000
    left = signals.sine(1000, 0.5, 1.0, fs)
    right = signals.sine(1000, 0.25, 1.0, fs)
    tp = measure(signals.stereo(left, right), fs).true_peak_dbtp
    assert tp[0] == pytest.approx(-6.02, abs=0.05)
    assert tp[1] == pytest.approx(-12.04, abs=0.05)


def test_silence_gives_minus_infinity():
    fs = 48000
    result = measure(signals.silence(1.0, fs), fs)
    assert result.max_dbtp == -np.inf


def test_peak_at_the_very_end_is_not_lost():
    fs = 48000
    x = np.zeros(fs)
    x[-1] = 0.5
    assert measure(x, fs).max_dbtp >= 20 * np.log10(0.5)


def test_single_impulse_is_not_below_sample_peak():
    # Sam filtr z normy pokazałby impuls ok. 0.25 dB za nisko (środkowy współczynnik 0.972)
    fs = 48000
    x = np.zeros(fs)
    x[1000] = 0.5
    assert measure(x, fs).max_dbtp == pytest.approx(20 * np.log10(0.5), abs=1e-9)


def test_works_with_engine_together_with_level():
    fs = 48000
    x = signals.sine(fs / 4, 0.5, 1.0, fs, phase_rad=np.pi / 4)
    level, tp = analyze_array(x, fs, [LevelAnalyzer(), TruePeakAnalyzer()])
    assert tp.max_dbtp > level.peak_dbfs[0] + 2.5
