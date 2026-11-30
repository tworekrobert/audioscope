"""Testy raportu gotowości do publikacji."""

import math

import numpy as np
import pytest

from audioscope import signals
from audioscope.publication import (
    INFO, OK, PROFILES, WARNING,
    evaluate_platform, negative_correlation_segments, platform_gain, readiness_report,
)
from audioscope.report import analyze

SPOTIFY = PROFILES["spotify"]
YOUTUBE = PROFILES["youtube"]


def test_loud_master_is_turned_down_to_target():
    assert platform_gain(SPOTIFY, -8.0, -0.5) == pytest.approx(-6.0)
    assert platform_gain(YOUTUBE, -8.0, -0.5) == pytest.approx(-6.0)


def test_spotify_example_from_documentation():
    # Spotify for Artists: utwór -20 LUFS ze szczytem -5 dB zostanie podniesiony
    # tylko do -16 LUFS, żeby szczyt nie przekroczył -1 dB.
    assert platform_gain(SPOTIFY, -20.0, -5.0) == pytest.approx(4.0)
    assert evaluate_platform(SPOTIFY, -20.0, -5.0).level_after_lufs == pytest.approx(-16.0)


def test_quiet_track_with_headroom_reaches_target():
    assert platform_gain(SPOTIFY, -18.0, -10.0) == pytest.approx(4.0)


def test_quiet_track_is_not_turned_up_where_platform_does_not():
    assert platform_gain(YOUTUBE, -20.0, -10.0) == 0.0


def test_track_already_above_limit_is_not_turned_up():
    assert platform_gain(SPOTIFY, -16.0, 0.5) == 0.0


def test_silent_track_gets_no_gain():
    assert platform_gain(SPOTIFY, -math.inf, -math.inf) == 0.0


def test_loud_master_needs_lower_true_peak_on_spotify():
    result = evaluate_platform(SPOTIFY, -9.0, -1.5)
    assert result.true_peak_limit_dbtp == -2.0 and not result.true_peak_ok
    result = evaluate_platform(SPOTIFY, -16.0, -1.5)
    assert result.true_peak_limit_dbtp == -1.0 and result.true_peak_ok


def test_negative_correlation_segments_are_merged():
    times = np.arange(10) * 0.1
    series = np.array([1, 1, -0.5, -0.2, 1, np.nan, -1, -1, 0.5, -0.1])
    segments = negative_correlation_segments(times, series, 0.4)
    assert [(round(a, 6), round(b, 6)) for a, b in segments] == [(0.2, 0.4), (0.6, 0.8), (0.9, 1.3)]


def test_no_negative_correlation():
    assert negative_correlation_segments(np.arange(3), np.ones(3), 0.4) == []


def items_by_category(items, category):
    return [item for item in items if item.category == category]


def test_report_of_demo_song_finds_phase_problem(tmp_path):
    path = tmp_path / "demo.wav"
    signals.write_wav(path, signals.demo_song(44100), 44100, subtype="FLOAT")
    items = readiness_report(analyze(path))
    mono = items_by_category(items, "Mono")
    assert mono[0].status == WARNING
    assert "0:30.0–0:34.0" in mono[0].message
    assert items_by_category(items, "Widmo")[0].status == INFO
    # Każdy serwis ma pozycję o głośności; true peak to jedna pozycja dla wszystkich
    assert len([i for i in items if i.category == "Głośność"]) == len(PROFILES) + 1
    assert items_by_category(items, "True peak")[0].status == OK
    assert any("wartość orientacyjna" in item.message for item in items)


def test_report_of_clipped_file(tmp_path):
    fs = 48000
    x = np.clip(signals.sine(997, 1.5, 3.0, fs), -1.0, 1.0)
    path = tmp_path / "przester.wav"
    signals.write_wav(path, signals.stereo(x, x), fs, subtype="FLOAT")
    items = readiness_report(analyze(path))
    clip = items_by_category(items, "Przester")
    assert clip[0].status == WARNING
    tp = items_by_category(items, "True peak")
    assert len(tp) == 1 and tp[0].status == WARNING
    assert "Spotify (-2 dBTP)" in tp[0].message and "powyżej 0 dBTP" in tp[0].message
    assert items_by_category(items, "Mono")[0].status == OK


def test_report_of_quiet_mono_file(tmp_path):
    fs = 48000
    path = tmp_path / "cichy.wav"
    signals.write_wav(path, signals.sine(1000, 10 ** (-23 / 20), 5.0, fs), fs, subtype="FLOAT")
    items = readiness_report(analyze(path))
    assert items_by_category(items, "Mono")[0].message.startswith("Plik mono")
    spotify = [i for i in items if i.category == "Głośność" and i.message.startswith("Spotify")][0]
    # Sinus -23 dBFS w jednym kanale to -26 LUFS; zapas do -1 dBTP wystarcza na pełne +12 dB
    assert "podgłośniony o 12.0 dB" in spotify.message
    assert items_by_category(items, "Przester")[0].status == OK


def test_report_of_silence(tmp_path):
    fs = 48000
    path = tmp_path / "cisza.wav"
    signals.write_wav(path, signals.silence(2.0, fs), fs, subtype="FLOAT")
    items = readiness_report(analyze(path))
    assert len(items) == 1 and items[0].status == WARNING


def test_apple_turn_up_behaviour_is_reported_as_unknown(tmp_path):
    fs = 48000
    path = tmp_path / "cichy.wav"
    x = signals.sine(1000, 10 ** (-23 / 20), 5.0, fs)
    signals.write_wav(path, signals.stereo(x, x), fs, subtype="FLOAT")
    items = readiness_report(analyze(path))
    apple = [i for i in items if i.category == "Głośność" and i.message.startswith("Apple")][0]
    youtube = [i for i in items if i.category == "Głośność" and i.message.startswith("YouTube")][0]
    assert "nie podaje" in apple.message
    assert "tylko ścisza" in youtube.message
