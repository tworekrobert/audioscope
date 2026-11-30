"""Eksperyment E3: niezależność wyników od rozmiaru bloków.

Utwór demonstracyjny (40 s) jest analizowany blokami po 64, 1000, 4096
i 65 536 próbek, a wyniki są porównywane z analizą całego nagrania jako
jednego bloku.

Użycie:
    python experiments/e3_niezaleznosc_blokow.py
Wynik: tabela na ekranie i plik experiments/output/e3_wyniki.csv.
"""

import csv
import dataclasses
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from audioscope import signals  # noqa: E402
from audioscope.analyzers import (  # noqa: E402
    LevelAnalyzer, LoudnessAnalyzer, OverviewAnalyzer, StereoAnalyzer, TruePeakAnalyzer)
from audioscope.engine import analyze_array  # noqa: E402

BLOCK_SIZES = [64, 1000, 4096, 65536]
FIELDS = {
    "poziom szczytowy [dB]": ("LevelResult", "peak", True),
    "RMS [dB]": ("LevelResult", "rms", True),
    "głośność zintegrowana [LU]": ("LoudnessResult", "integrated_lufs", False),
    "głośność chwilowa [LU]": ("LoudnessResult", "momentary_lufs", False),
    "maks. głośność chwilowa [LU]": ("LoudnessResult", "max_momentary_lufs", False),
    "true peak [dB]": ("TruePeakResult", "true_peak", True),
    "korelacja w czasie": ("StereoResult", "correlation_series", False),
    "przebieg (min/max)": ("OverviewResult", "maximum", False),
}


def run(x, fs, block_size):
    results = analyze_array(x, fs, [LevelAnalyzer(), LoudnessAnalyzer(), StereoAnalyzer(),
                                    OverviewAnalyzer(), TruePeakAnalyzer()], block_size=block_size)
    return {type(r).__name__: r for r in results}


def max_diff(a, b, in_db):
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    if in_db:
        a, b = 20 * np.log10(a), 20 * np.log10(b)
    ok = np.isfinite(a) & np.isfinite(b)
    return float(np.max(np.abs(a[ok] - b[ok]))) if ok.any() else 0.0


def main():
    fs = 44100
    x = signals.demo_song(fs)
    reference = run(x, fs, len(x))
    rows = []
    for name, (cls, field, in_db) in FIELDS.items():
        worst = 0.0
        for bs in BLOCK_SIZES:
            r = run(x, fs, bs)
            worst = max(worst, max_diff(getattr(r[cls], field), getattr(reference[cls], field), in_db))
        rows.append((name, worst))
        print(f"{name:<32} {worst:.2e}")
    out = Path(__file__).resolve().parent / "output"
    out.mkdir(exist_ok=True)
    with open(out / "e3_wyniki.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["wielkosc", "najwieksza_roznica"])
        w.writerows([(n, f"{v:.3e}") for n, v in rows])


if __name__ == "__main__":
    main()
