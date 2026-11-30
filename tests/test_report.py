"""Testy pełnej analizy i panelu wyników (to, co pokazuje interfejs)."""

import math

import numpy as np

from audioscope import signals
from audioscope.report import analyze, fmt, format_duration, summary_rows

FS = 48000


def test_full_analysis_of_stereo_file(tmp_path):
    x = signals.sine(1000, 10 ** (-23 / 20), 12.0, FS)
    path = tmp_path / "sinus.wav"
    signals.write_wav(path, signals.stereo(x, x), FS, subtype="FLOAT")
    progress = []
    report = analyze(path, on_progress=progress.append)
    assert abs(report.loudness.integrated_lufs - (-23.0)) < 0.1
    assert report.stereo.correlation > 0.999
    assert len(report.overview.times_s) == 1200
    assert progress[-1] == 1.0

    rows = dict(summary_rows(report))
    assert rows["Plik"] == "sinus.wav"
    assert rows["Głośność zintegrowana"].startswith("-22.9") or rows["Głośność zintegrowana"].startswith("-23.0")
    assert rows["Korelacja L/R"] == "1.00"
    assert rows["Długość"] == "0:12.00"


def test_mono_file_rows(tmp_path):
    path = tmp_path / "mono.wav"
    signals.write_wav(path, signals.sine(1000, 0.5, 2.0, FS), FS, subtype="FLOAT")
    rows = dict(summary_rows(analyze(path)))
    assert rows["Stereo"] == "plik mono"
    assert "Peak Mono" in rows


def test_formatting():
    assert fmt(math.nan) == "-"
    assert fmt(-math.inf, "LUFS") == "-inf LUFS"
    assert fmt(-23.456, "LUFS") == "-23.46 LUFS"
    assert fmt(np.float64(0.5)) == "0.50"
    assert format_duration(75.5) == "1:15.50"
