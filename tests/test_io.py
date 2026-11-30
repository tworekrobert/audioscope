"""Testy odczytu plików: różne formaty próbek, częstotliwości i błędne pliki."""

import numpy as np
import pytest

from audioscope import signals
from audioscope.analyzers import LevelAnalyzer
from audioscope.engine import analyze_file
from audioscope.io import AudioFileError, open_audio, read_blocks

# Największy błąd zapisu próbki dla danego formatu (pół kroku kwantyzacji z zapasem)
SUBTYPE_TOLERANCE = {"PCM_16": 1 / 2 ** 15, "PCM_24": 1 / 2 ** 23, "FLOAT": 1e-7}


@pytest.mark.parametrize("subtype", ["PCM_16", "PCM_24", "FLOAT"])
@pytest.mark.parametrize("samplerate", [44100, 48000, 96000])
@pytest.mark.parametrize("channels", [1, 2])
def test_reads_back_what_was_written(tmp_path, subtype, samplerate, channels):
    x = signals.sine(997, 0.5, 0.5, samplerate)
    if channels == 2:
        x = signals.stereo(x, -x)
    path = tmp_path / "test.wav"
    signals.write_wav(path, x, samplerate, subtype=subtype)

    info = open_audio(path)
    assert info.samplerate == samplerate
    assert info.channels == channels
    assert info.frames == len(x)
    assert info.subtype == subtype

    read = np.concatenate(list(read_blocks(path, block_size=1000)))
    assert read.shape == (len(x), channels)
    assert np.max(np.abs(read - x.reshape(len(x), channels))) <= SUBTYPE_TOLERANCE[subtype]


@pytest.mark.parametrize("subtype", ["PCM_16", "PCM_24"])
@pytest.mark.parametrize("channels", [1, 2])
def test_flac_is_read(tmp_path, subtype, channels):
    # FLAC to format bezstratny: po odczycie próbki są takie same jak w WAV o tej samej rozdzielczości
    x = signals.sine(997, 0.5, 0.5, 44100)
    if channels == 2:
        x = signals.stereo(x, 0.5 * x)
    path = tmp_path / "test.flac"
    signals.write_wav(path, x, 44100, subtype=subtype)

    info = open_audio(path)
    assert info.format == "FLAC"
    assert info.channels == channels
    assert info.frames == len(x)

    read = np.concatenate(list(read_blocks(path, block_size=1000)))
    assert np.max(np.abs(read - x.reshape(len(x), channels))) <= SUBTYPE_TOLERANCE[subtype]


def test_missing_file(tmp_path):
    with pytest.raises(AudioFileError):
        open_audio(tmp_path / "nie_ma_mnie.wav")


def test_corrupted_file(tmp_path):
    path = tmp_path / "zepsuty.wav"
    path.write_bytes(b"to nie jest plik audio" * 100)
    with pytest.raises(AudioFileError):
        open_audio(path)


def test_empty_file(tmp_path):
    path = tmp_path / "pusty.wav"
    signals.write_wav(path, np.zeros((0, 1)), 48000)
    with pytest.raises(AudioFileError):
        open_audio(path)


def test_more_than_two_channels_is_rejected(tmp_path):
    path = tmp_path / "surround.wav"
    signals.write_wav(path, np.zeros((480, 3)), 48000)
    with pytest.raises(AudioFileError):
        open_audio(path)


def test_nan_samples_are_rejected(tmp_path):
    path = tmp_path / "nan.wav"
    x = signals.sine(1000, 0.5, 0.5, 48000)
    x[1234] = np.nan
    signals.write_wav(path, x, 48000, subtype="FLOAT")
    with pytest.raises(AudioFileError):
        list(read_blocks(path))


def test_analyze_file_end_to_end(tmp_path):
    path = tmp_path / "sinus.wav"
    signals.write_wav(path, signals.sine(1000, 0.5, 2.0, 48000), 48000, subtype="FLOAT")
    info, (level,) = analyze_file(path, [LevelAnalyzer()])
    assert abs(info.duration_s - 2.0) < 1e-9
    assert abs(level.peak_dbfs[0] - (-6.02)) < 0.01
    assert abs(level.rms_dbfs[0] - (-9.03)) < 0.01
