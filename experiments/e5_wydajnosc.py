"""Eksperyment E5: wydajność silnika blokowego.

Dla nagrań stereo 44,1 kHz (16 bit) o długości 1, 10, 30 i 60 minut mierzone są:
- czas pełnej analizy (poziom, LUFS, stereo, przegląd przebiegu),
- ile razy szybciej niż czas trwania nagrania (współczynnik czasu rzeczywistego),
- szczytowe zużycie pamięci przez obliczenia (tracemalloc).

Oczekiwany wynik: czas rośnie liniowo z długością, a pamięć jest prawie stała,
bo w pamięci jest naraz tylko jeden blok.

Użycie:
    python experiments/e5_wydajnosc.py [FOLDER_TYMCZASOWY]
Pliki testowe są tworzone w folderze tymczasowym i usuwane po pomiarze.
Wynik: tabela na ekranie i plik experiments/output/e5_wyniki.csv.
"""

import csv
import platform
import sys
import tempfile
import time
import tracemalloc
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import soundfile as sf  # noqa: E402

from audioscope.report import analyze  # noqa: E402

FS = 44100
DURATIONS_MIN = [1, 10, 30, 60]


def write_test_file(path, minutes):
    """Zapisuje nagranie kawałkami (żeby samo przygotowanie nie zużywało pamięci)."""
    rng = np.random.default_rng(0)
    chunk = FS * 10  # po 10 s
    total = int(minutes * 60 * FS)
    with sf.SoundFile(str(path), "w", samplerate=FS, channels=2, subtype="PCM_16") as f:
        written = 0
        while written < total:
            n = min(chunk, total - written)
            t = (written + np.arange(n)) / FS
            tone = 0.3 * np.sin(2 * np.pi * 110 * t)[:, np.newaxis]
            f.write(tone + 0.05 * rng.standard_normal((n, 2)))
            written += n


def main():
    folder = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(tempfile.gettempdir())
    print(f"System: {platform.system()} {platform.release()}, Python {platform.python_version()}, "
          f"procesor: {platform.processor() or platform.machine()}")
    rows = []
    for minutes in DURATIONS_MIN:
        path = folder / f"audioscope_e5_{minutes}min.wav"
        write_test_file(path, minutes)
        tracemalloc.start()
        start = time.perf_counter()
        report = analyze(path)
        elapsed = time.perf_counter() - start
        _, peak = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        size_mb = path.stat().st_size / 2 ** 20
        path.unlink()
        rows.append({
            "dlugosc_min": minutes,
            "rozmiar_pliku_mb": round(size_mb, 1),
            "czas_s": round(elapsed, 2),
            "szybciej_niz_czas_rzeczywisty": round(minutes * 60 / elapsed, 1),
            "szczyt_pamieci_mb": round(peak / 2 ** 20, 1),
            "lufs": round(report.loudness.integrated_lufs, 2),
        })
        r = rows[-1]
        print(f"{minutes:>3} min  plik {r['rozmiar_pliku_mb']:>7.1f} MB  czas {r['czas_s']:>7.2f} s  "
              f"x{r['szybciej_niz_czas_rzeczywisty']:>6.1f}  pamięć {r['szczyt_pamieci_mb']:>6.1f} MB")

    out = Path(__file__).resolve().parent / "output"
    out.mkdir(exist_ok=True)
    with open(out / "e5_wyniki.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"\nZapisano {out / 'e5_wyniki.csv'}")


if __name__ == "__main__":
    main()
