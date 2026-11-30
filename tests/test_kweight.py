"""Testy filtra K: zgodność z normą i kształt charakterystyki częstotliwościowej."""

import numpy as np
import pytest
from scipy import signal

from audioscope.kweight import BS1770_48K, k_filter


def gain_db(samplerate, freq_hz):
    _, h = signal.sosfreqz(k_filter(samplerate), worN=[freq_hz], fs=samplerate)
    return 20 * np.log10(abs(h[0]))


def test_48k_matches_numbers_from_standard():
    assert np.allclose(k_filter(48000), BS1770_48K, atol=1e-12)


@pytest.mark.parametrize("samplerate", [44100, 48000, 96000])
def test_curve_looks_like_hearing(samplerate):
    # Charakterystyka: bas stłumiony, 1 kHz prawie bez zmian, góra podbita o ok. 4 dB
    assert gain_db(samplerate, 30) < -7
    assert abs(gain_db(samplerate, 1000) - 0.69) < 0.02
    assert abs(gain_db(samplerate, 10000) - 4.0) < 0.1


def test_same_curve_at_44k_and_48k():
    for f in [50, 100, 1000, 5000, 15000]:
        assert abs(gain_db(44100, f) - gain_db(48000, f)) < 0.05
