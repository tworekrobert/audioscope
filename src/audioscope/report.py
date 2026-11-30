"""Pełna analiza pliku i tekst wyników: wspólne dla interfejsu graficznego i testów.

Wszystkie pomiary są wykonywane w jednym przebiegu, a wyniki zebrane
w jednym obiekcie. Interfejs tylko je pokazuje.

Ten moduł nie zależy od biblioteki okienkowej, więc da się go przetestować
automatycznie bez otwierania okna.
"""

import math
from dataclasses import dataclass

import numpy as np

from .analyzers import (
    LevelAnalyzer, LevelResult,
    LoudnessAnalyzer, LoudnessResult,
    OverviewAnalyzer, OverviewResult,
    StereoAnalyzer, StereoResult,
    TruePeakAnalyzer, TruePeakResult,
)
from .engine import analyze_file
from .io import AudioInfo


@dataclass(frozen=True)
class AnalysisReport:
    info: AudioInfo
    level: LevelResult
    loudness: LoudnessResult
    stereo: StereoResult
    overview: OverviewResult
    true_peak: TruePeakResult


def analyze(path, on_progress=None):
    """Analizuje plik wszystkimi analizatorami w jednym przebiegu."""
    info, (level, loudness, stereo, overview, true_peak) = analyze_file(
        path,
        [LevelAnalyzer(), LoudnessAnalyzer(), StereoAnalyzer(), OverviewAnalyzer(), TruePeakAnalyzer()],
        on_progress=on_progress,
    )
    return AnalysisReport(info, level, loudness, stereo, overview, true_peak)


def fmt(value, unit="", decimals=2):
    """Liczba do wyświetlenia: brak wyniku jako "-", cisza jako "-inf"."""
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return "-"
    value = float(value)
    if math.isinf(value):
        text = "-inf" if value < 0 else "+inf"
    else:
        text = f"{value:.{decimals}f}"
    return f"{text} {unit}".strip()


def format_duration(seconds):
    minutes, sec = divmod(seconds, 60)
    return f"{int(minutes)}:{sec:05.2f}"


def summary_rows(report):
    """Wiersze panelu wyników: lista par (nazwa, wartość) gotowych do wyświetlenia."""
    info, level, loud, stereo = report.info, report.level, report.loudness, report.stereo
    names = ["L", "R"] if info.channels == 2 else ["Mono"]
    rows = [
        ("Plik", info.path.name),
        ("Format", f"{info.format} {info.subtype}, {info.samplerate} Hz, "
                   f"{'stereo' if info.channels == 2 else 'mono'}"),
        ("Długość", format_duration(info.duration_s)),
        ("Głośność zintegrowana", fmt(loud.integrated_lufs, "LUFS")),
        ("Maks. momentary (400 ms)", fmt(loud.max_momentary_lufs, "LUFS")),
        ("Maks. short-term (3 s)", fmt(loud.max_short_term_lufs, "LUFS")),
    ]
    for i, name in enumerate(names):
        rows.append((f"Peak {name}", fmt(level.peak_dbfs[i], "dBFS")))
    for i, name in enumerate(names):
        rows.append((f"True peak {name}", fmt(report.true_peak.true_peak_dbtp[i], "dBTP")))
    for i, name in enumerate(names):
        rows.append((f"RMS {name}", fmt(level.rms_dbfs[i], "dBFS")))
    for i, name in enumerate(names):
        rows.append((f"Crest factor {name}", fmt(level.crest_db[i], "dB")))
    if stereo.is_stereo:
        series = stereo.correlation_series
        lowest = float(np.nanmin(series)) if np.any(~np.isnan(series)) else math.nan
        rows += [
            ("Korelacja L/R", fmt(stereo.correlation)),
            ("Najniższa korelacja (400 ms)", fmt(lowest)),
            ("Balans L/R (+ = lewy)", fmt(stereo.balance_db, "dB")),
        ]
    else:
        rows.append(("Stereo", "plik mono"))
    return rows
