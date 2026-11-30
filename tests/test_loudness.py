"""Testy analizatora LUFS.

1. Przypadki wzorcowe: sygnały, dla których wynik znamy z normy.
2. Sekwencje odtworzone według opisu testów EBU Tech 3341 (przypadki 1-5,
   głośność zintegrowana, tolerancja +/-0,1 LU) oraz maksima M i S dla krótkich
   dźwięków przesuniętych względem siatki 100 ms (jak testy 10 i 13). Oficjalne
   pliki EBU sprawdza eksperyment E1.
3. Niezależność od rozmiaru bloku (eksperyment E3).
"""

import math

import numpy as np
import pytest

from audioscope import signals
from audioscope.analyzers import LoudnessAnalyzer
from audioscope.engine import analyze_array

TOL_LU = 0.1  # tolerancja EBU Tech 3341 dla głośności zintegrowanej


def sine_stereo(level_dbfs, duration_s, fs, freq=1000):
    """Sinus stereo o szczycie level_dbfs w obu kanałach (konwencja testów EBU)."""
    x = signals.sine(freq, 10 ** (level_dbfs / 20), duration_s, fs)
    return signals.stereo(x, x)


def sequence(parts, fs):
    """Sklejka odcinków [(poziom dBFS, czas s), ...] sinusa 1 kHz stereo."""
    return np.concatenate([sine_stereo(level, dur, fs) for level, dur in parts])


def loudness(x, fs, block_size=65536):
    (r,) = analyze_array(x, fs, [LoudnessAnalyzer()], block_size=block_size)
    return r


# --- 1. Przypadki wzorcowe -------------------------------------------------

@pytest.mark.parametrize("fs", [44100, 48000, 96000])
def test_sine_minus_23_dbfs_gives_minus_23_lufs(fs):
    r = loudness(sine_stereo(-23, 20, fs), fs)
    assert abs(r.integrated_lufs - (-23.0)) < TOL_LU


def test_one_channel_silent_is_3_lu_quieter():
    fs = 48000
    x = signals.sine(1000, 10 ** (-23 / 20), 20, fs)
    r = loudness(signals.stereo(x, np.zeros_like(x)), fs)
    assert abs(r.integrated_lufs - (-26.0)) < TOL_LU


def test_bass_is_measured_quieter_than_1k():
    # Ten sam peak, ale 50 Hz "liczy się" słabiej przez filtr K (ok. 4,6 LU)
    fs = 48000
    diff = loudness(sine_stereo(-23, 20, fs), fs).integrated_lufs - loudness(
        sine_stereo(-23, 20, fs, freq=50), fs
    ).integrated_lufs
    assert 4.0 < diff < 5.2


def test_silence_is_minus_inf():
    fs = 48000
    r = loudness(np.zeros((10 * fs, 2)), fs)
    assert r.integrated_lufs == -math.inf


def test_too_short_recording_has_no_blocks():
    fs = 48000
    r = loudness(sine_stereo(-23, 0.3, fs), fs)  # krócej niż jedno okno 400 ms
    assert r.integrated_lufs == -math.inf
    assert len(r.momentary_lufs) == 0


def test_momentary_and_short_term_of_steady_tone():
    fs = 48000
    r = loudness(sine_stereo(-23, 10, fs), fs)
    assert np.all(np.abs(r.momentary_lufs - (-23.0)) < TOL_LU)
    assert np.all(np.abs(r.short_term_lufs - (-23.0)) < TOL_LU)
    # okna kończą się co 100 ms; pierwsze momentary po 0,4 s, pierwsze short-term po 3 s
    assert math.isclose(r.momentary_times_s[0], 0.4)
    assert math.isclose(r.short_term_times_s[0], 3.0)
    assert len(r.momentary_lufs) == 97 and len(r.short_term_lufs) == 71


def test_mono_file():
    fs = 48000
    x = signals.sine(1000, 10 ** (-23 / 20), 20, fs)
    r = loudness(x, fs)  # jeden kanał o wadze 1,0: połowa energii stereo
    assert abs(r.integrated_lufs - (-26.0)) < TOL_LU


# --- 2. Sekwencje według EBU Tech 3341 ------------------------------------

TECH_3341_CASES = {
    "1: sinus -23 dBFS": ([(-23, 20)], -23.0),
    "2: sinus -33 dBFS": ([(-33, 20)], -33.0),
    "3: -36 / -23 / -36": ([(-36, 10), (-23, 60), (-36, 10)], -23.0),
    "4: -72 / -36 / -23 / -36 / -72": ([(-72, 10), (-36, 10), (-23, 60), (-36, 10), (-72, 10)], -23.0),
    "5: -26 / -20 / -26": ([(-26, 20), (-20, 20.1), (-26, 20)], -23.0),
}


@pytest.mark.parametrize("name", list(TECH_3341_CASES))
@pytest.mark.parametrize("fs", [44100, 48000])
def test_tech_3341_integrated(name, fs):
    parts, expected = TECH_3341_CASES[name]
    r = loudness(sequence(parts, fs), fs)
    assert abs(r.integrated_lufs - expected) < TOL_LU


def burst(offset_s, tone_s, fs, level=-23.0):
    """Cisza offset_s, ton tone_s, 1 s ciszy (jak pliki testów 10 i 13 z Tech 3341)."""
    silence = lambda d: np.zeros((int(round(d * fs)), 2))  # noqa: E731
    return np.concatenate([silence(offset_s), sine_stereo(level, tone_s, fs), silence(1.0)])


@pytest.mark.parametrize("offset_ms", [0, 20, 40, 60, 80])
def test_max_momentary_of_burst_between_grid_points(offset_ms):
    # Test 13 z Tech 3341: ton 400 ms przesunięty o offset; maks. M = -23 LUFS.
    # Przy oknach tylko co 100 ms przesunięcie 40 ms dawało -23,45 LUFS.
    fs = 48000
    r = loudness(burst(offset_ms / 1000, 0.4, fs), fs)
    assert abs(r.max_momentary_lufs - (-23.0)) < TOL_LU


@pytest.mark.parametrize("offset_ms", [0, 150, 450, 1350])
def test_max_short_term_of_burst_between_grid_points(offset_ms):
    # Test 10 z Tech 3341: ton 3 s przesunięty o offset; maks. S = -23 LUFS.
    fs = 48000
    r = loudness(burst(offset_ms / 1000, 3.0, fs), fs)
    assert abs(r.max_short_term_lufs - (-23.0)) < TOL_LU


# --- 3. Niezależność od rozmiaru bloku -------------------------------------

@pytest.mark.parametrize("block_size", [64, 1000, 4096, 65536])
def test_result_does_not_depend_on_block_size(block_size):
    fs = 48000
    x = signals.stereo(
        signals.pink_noise(0.1, 7.3, fs, seed=3), signals.white_noise(0.05, 7.3, fs, seed=4)
    )
    reference = loudness(x, fs, block_size=len(x))
    r = loudness(x, fs, block_size=block_size)
    assert math.isclose(r.integrated_lufs, reference.integrated_lufs, abs_tol=1e-9)
    assert np.allclose(r.momentary_lufs, reference.momentary_lufs, atol=1e-9, rtol=0)
    assert np.allclose(r.short_term_lufs, reference.short_term_lufs, atol=1e-9, rtol=0)
    assert math.isclose(r.max_momentary_lufs, reference.max_momentary_lufs, abs_tol=1e-9)
    assert math.isclose(r.max_short_term_lufs, reference.max_short_term_lufs, abs_tol=1e-9)
