"""Testy widma na sygnałach o znanym wyniku (eksperyment E2)."""

import numpy as np
import pytest

from audioscope import signals
from audioscope.spectrum import spectrum_of_array, spectrum_of_file

FS = 48000
N = 4096
BIN_HZ = FS / N  # 11,71875 Hz


def peak(result, channel=0):
    """Częstotliwość i poziom (dBFS) najwyższego prążka."""
    db = result.amplitude_dbfs[:, channel]
    i = int(np.argmax(db))
    return result.freqs_hz[i], db[i]


@pytest.mark.parametrize("window", ["boxcar", "hann", "hamming", "blackmanharris"])
def test_tone_on_bin_shows_true_level(window):
    x = signals.sine(100 * BIN_HZ, 0.5, 1.0, FS)
    f, db = peak(spectrum_of_array(x, FS, 0.5, window=window))
    assert f == pytest.approx(100 * BIN_HZ)
    assert db == pytest.approx(-6.02, abs=0.01)


@pytest.mark.parametrize("window, expected_db", [("boxcar", -9.94), ("hann", -7.44)])
def test_tone_between_bins_loses_level_depending_on_window(window, expected_db):
    # Ton w połowie między prążkami: bez okna "chudnie" o ok. 3,9 dB, z Hannem o ok. 1,4 dB
    x = signals.sine(100.5 * BIN_HZ, 0.5, 1.0, FS)
    _, db = peak(spectrum_of_array(x, FS, 0.5, window=window, averages=1))
    assert db == pytest.approx(expected_db, abs=0.05)


def test_dc_is_not_doubled():
    r = spectrum_of_array(np.full(FS, 0.5), FS, 0.5)
    assert r.amplitude_dbfs[0, 0] == pytest.approx(-6.02, abs=0.01)


def test_resolution():
    r = spectrum_of_array(np.zeros(FS), FS, 0.5)
    assert r.resolution_hz == pytest.approx(BIN_HZ)
    assert len(r.freqs_hz) == N // 2 + 1
    assert r.freqs_hz[-1] == pytest.approx(FS / 2)


def test_averaging_smooths_noise():
    x = signals.white_noise(0.1, 4.0, FS, seed=1)
    one = spectrum_of_array(x, FS, 2.0, averages=1).amplitude_dbfs[50:1500, 0]
    many = spectrum_of_array(x, FS, 2.0, averages=16).amplitude_dbfs[50:1500, 0]
    assert np.std(many) < 0.5 * np.std(one)


def test_white_noise_is_flat():
    x = signals.white_noise(0.1, 4.0, FS, seed=2)
    db = spectrum_of_array(x, FS, 2.0, averages=16).amplitude_dbfs[:, 0]
    low = np.mean(db[20:200])  # ok. 230 Hz - 2,3 kHz
    high = np.mean(db[1000:1800])  # ok. 11,7 kHz - 21 kHz
    assert abs(low - high) < 1.0


def test_antiphase_stereo_does_not_disappear():
    tone = signals.sine(100 * BIN_HZ, 0.5, 1.0, FS)
    r = spectrum_of_array(signals.stereo(tone, -tone), FS, 0.5)
    assert np.max(r.combined_dbfs) == pytest.approx(-6.02, abs=0.01)


def test_position_selects_part_of_song():
    first = signals.sine(1000, 0.5, 1.0, FS)
    second = signals.sine(3000, 0.5, 1.0, FS)
    x = np.concatenate([first, second])
    f1, _ = peak(spectrum_of_array(x, FS, 0.5))
    f2, _ = peak(spectrum_of_array(x, FS, 1.5))
    assert abs(f1 - 1000) < BIN_HZ and abs(f2 - 3000) < BIN_HZ


def test_edges_and_short_signal():
    x = signals.sine(1000, 0.5, 2.0, FS)
    for position in [0.0, 2.0, 99.0]:  # początek, koniec, poza nagraniem
        r = spectrum_of_array(x, FS, position)
        assert r.averages == 8
    short = signals.sine(1000, 0.5, 1000 / FS, FS)  # 1000 próbek, mniej niż ramka
    r = spectrum_of_array(short, FS, 0.0)
    assert r.averages == 1
    assert abs(peak(r)[0] - 1000) < BIN_HZ


def test_file_gives_same_result_as_array(tmp_path):
    x = signals.stereo(signals.pink_noise(0.1, 3.0, FS, seed=3), signals.sine(440, 0.3, 3.0, FS))
    path = tmp_path / "test.wav"
    signals.write_wav(path, x, FS, subtype="FLOAT")
    from_file = spectrum_of_file(path, 1.7)
    from_array = spectrum_of_array(x.astype(np.float32).astype(np.float64), FS, 1.7)
    assert np.allclose(from_file.amplitude, from_array.amplitude, atol=1e-12)


@pytest.mark.parametrize("kwargs", [{"fft_size": 1000}, {"fft_size": 128}, {"window": "trojkat"}, {"averages": 0}])
def test_invalid_parameters(kwargs):
    with pytest.raises(ValueError):
        spectrum_of_array(np.zeros(FS), FS, **kwargs)
