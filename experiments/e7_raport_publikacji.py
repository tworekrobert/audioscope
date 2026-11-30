"""Eksperyment E7: raport gotowości do publikacji dla folderu utworów.

Dla każdego pliku: głośność zintegrowana, true peak, szczyt próbek, zmiana
głośności w każdym serwisie, ocena true peak względem zaleceń serwisów,
przester i fragmenty z ujemną korelacją. Pliki są oznaczane U1, U2, ...
w kolejności alfabetycznej nazw (tytuły utworów nie są podawane).

Użycie:
    python experiments/e7_raport_publikacji.py FOLDER_Z_UTWORAMI
Wynik: tabela na ekranie, pełne raporty tekstowe i plik
experiments/output/e7_wyniki.csv.
"""

import csv
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from audioscope.publication import (  # noqa: E402
    PROFILES, WARNING, evaluate_platform, negative_correlation_segments, readiness_report)
from audioscope.report import analyze  # noqa: E402

OUT = Path(__file__).resolve().parent / "output" / "e7_wyniki.csv"


def main():
    if len(sys.argv) != 2:
        print(__doc__)
        return 1
    folder = Path(sys.argv[1])
    files = sorted(folder.glob("*.wav")) + sorted(folder.glob("*.flac"))
    rows = []
    for number, path in enumerate(files, start=1):
        label = f"U{number}"
        report = analyze(path)
        loud, tp, level, stereo = report.loudness, report.true_peak, report.level, report.stereo
        integrated, peak = loud.integrated_lufs, tp.max_dbtp
        row = {
            "utwor": label,
            "dlugosc_s": f"{report.info.duration_s:.1f}",
            "integrated_lufs": f"{integrated:.2f}",
            "true_peak_dbtp": f"{peak:.2f}",
            "sample_peak_dbfs": f"{float(np.max(level.peak_dbfs)):.2f}",
        }
        for key, profile in PROFILES.items():
            result = evaluate_platform(profile, integrated, peak)
            row[f"{key}_zmiana_db"] = f"{result.gain_db:+.1f}"
            row[f"{key}_tp_ok"] = "tak" if result.true_peak_ok else "nie"
        if stereo.is_stereo:
            segments = negative_correlation_segments(
                stereo.times_s, stereo.correlation_series, stereo.window_s)
            row["ujemna_korelacja_s"] = f"{sum(b - a for a, b in segments):.1f}"
            row["ujemna_korelacja_fragmenty"] = len(segments)
            row["korelacja"] = f"{stereo.correlation:.2f}"
        items = readiness_report(report)
        row["uwagi"] = sum(item.status == WARNING for item in items)
        rows.append(row)

        print(f"\n=== {label} ({report.info.duration_s:.0f} s) ===")
        for item in items:
            print(f"  [{item.status:<5}] {item.category:<10} {item.message}")

    OUT.parent.mkdir(exist_ok=True)
    with open(OUT, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    print("\nPodsumowanie")
    cols = ["utwor", "integrated_lufs", "true_peak_dbtp", "sample_peak_dbfs", "spotify_zmiana_db",
            "spotify_tp_ok", "apple_zmiana_db", "ujemna_korelacja_s", "uwagi"]
    print("  ".join(f"{c:>18}" for c in cols))
    for row in rows:
        print("  ".join(f"{str(row.get(c, '-')):>18}" for c in cols))
    print(f"\nZapisano {OUT}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
