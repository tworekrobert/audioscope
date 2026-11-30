"""Eksperyment E1: pomiar oficjalnych plików EBU Loudness Test Set (v05).

Zestaw zawiera sygnały opisane w EBU Tech 3341. Dla każdego znamy wynik,
który miernik zgodny z normą musi pokazać (tolerancja ±0,1 LU).

Zakres AudioScope: głośność M, S, I dla mono i stereo (testy 1-5, 7-14)
oraz true peak (testy 15-23, tolerancja +0,2 / -0,4 dB według Tech 3341).
Poza zakresem jest test 6 (plik 5.0; program przyjmuje tylko mono i stereo
i odrzuca go czytelnym komunikatem).

Użycie:
    python experiments/e1_zestaw_ebu.py FOLDER_Z_ROZPAKOWANYM_ZESTAWEM
Wynik: tabela na ekranie i plik experiments/output/e1_wyniki.csv.
Pliki EBU nie są częścią repozytorium (licencja: tylko testy techniczne).
"""

import csv
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from audioscope.analyzers import LoudnessAnalyzer, TruePeakAnalyzer  # noqa: E402
from audioscope.analyzers.loudness import (  # noqa: E402
    MOMENTARY_SEGMENTS, SHORT_TERM_SEGMENTS, energy_to_lufs)
from audioscope.engine import analyze_file  # noqa: E402
from audioscope.io import AudioFileError  # noqa: E402

TOL = 0.1
TP_TOL_UP, TP_TOL_DOWN = 0.2, 0.4  # true peak: dopuszczalne +0,2 / -0,4 dB
# Testy true peak z Tech 3341: (numer, oczekiwany szczyt w dBTP)
TRUE_PEAK_TESTS = [(15, -6.0), (16, -6.0), (17, -6.0), (18, -6.0), (19, 3.0),
                   (20, 0.0), (21, 0.0), (22, 0.0), (23, 0.0)]
OUT = Path(__file__).resolve().parent / "output" / "e1_wyniki.csv"


def find(folder, prefix):
    """Plik o danej nazwie początkowej (część plików w zestawie ma końcówkę .wav.wav)."""
    hits = sorted(p for p in folder.iterdir() if p.name.startswith(prefix))
    if len(hits) != 1:
        raise FileNotFoundError(f"{prefix}: znaleziono {len(hits)} plików")
    return hits[0]


def loudness(path):
    _, (r,) = analyze_file(path, [LoudnessAnalyzer()])
    return r


def fine_series(path, n_segments):
    """Wszystkie okna co 10 ms (M: 40 odcinków, S: 300), w LUFS, z czasami końca okien.

    Testy 11 i 14 sprawdzają kolejne odczyty miernika, więc potrzebna jest pełna
    siatka 10 ms, a nie tylko serii co 100 ms używanej na wykresach.
    """
    analyzer = LoudnessAnalyzer()
    analyze_file(path, [analyzer])
    energies, times = analyzer._windows(n_segments)
    return energy_to_lufs(energies), times


def worst(values, expected):
    """Największa odchyłka od wartości oczekiwanej (w LU)."""
    v = np.asarray(values, dtype=float)
    return float(np.max(np.abs(v - expected)))


def per_segment_max(series, times, starts, tone_len, window_len):
    """Maks. wartość okien nachodzących na każdy ton (okno kończy się w (start, start+ton+okno))."""
    out = []
    for s in starts:
        mask = (times > s) & (times < s + tone_len + window_len)
        out.append(float(np.max(series[mask])))
    return np.array(out)


def main():
    if len(sys.argv) != 2:
        print(__doc__)
        sys.exit(1)
    folder = Path(sys.argv[1])
    rows = []

    def add(test, what, measured, expected, dev, note=""):
        ok = "tak" if dev <= TOL + 1e-9 else "nie"
        rows.append([test, what, measured, expected, f"{dev:.3f}", ok, note])
        print(f"{test:>4}  {what:<38} {measured:>22}  oczek. {expected:<18} odch. {dev:.3f}  {ok}  {note}")

    # Testy 1-2: stały ton, wszystkie trzy wskazania
    for test, prefix, exp in [(1, "seq-3341-1-", -23.0), (2, "seq-3341-2-", -33.0)]:
        r = loudness(find(folder, prefix))
        add(test, "I", f"{r.integrated_lufs:.2f}", f"{exp:.1f}", abs(r.integrated_lufs - exp))
        add(test, "M (wszystkie okna)", f"{np.min(r.momentary_lufs):.2f}…{np.max(r.momentary_lufs):.2f}",
            f"{exp:.1f}", worst(r.momentary_lufs, exp))
        add(test, "S (wszystkie okna)", f"{np.min(r.short_term_lufs):.2f}…{np.max(r.short_term_lufs):.2f}",
            f"{exp:.1f}", worst(r.short_term_lufs, exp))

    # Testy 3-5, 7, 8: głośność zintegrowana (bramkowanie, materiał rzeczywisty)
    for test, prefix in [(3, "seq-3341-3-"), (4, "seq-3341-4-"), (5, "seq-3341-5-"),
                         (7, "seq-3341-7_"), (8, "seq-3341-2011-8_")]:
        r = loudness(find(folder, prefix))
        add(test, "I", f"{r.integrated_lufs:.2f}", "-23.0", abs(r.integrated_lufs + 23))

    # Test 6: 5.0 - poza zakresem (wagi kanałów surround)
    try:
        r = loudness(find(folder, "seq-3341-6-5channels"))
        add(6, "I (5.0)", f"{r.integrated_lufs:.2f}", "-23.0", abs(r.integrated_lufs + 23))
    except AudioFileError as e:
        rows.append([6, "I (5.0)", "-", "-23.0", "-", "poza zakresem", str(e)])
        print(f"   6  poza zakresem: {e}")

    # Test 9: S stałe po 3 s
    r = loudness(find(folder, "seq-3341-9-"))
    s = r.short_term_lufs[r.short_term_times_s >= 3.0]
    add(9, "S po 3 s", f"{np.min(s):.2f}…{np.max(s):.2f}", "-23.0", worst(s, -23))

    # Test 10: 20 plików, maks. S
    vals = [loudness(find(folder, f"seq-3341-10-{i}-")).max_short_term_lufs for i in range(1, 21)]
    add(10, "maks. S, 20 plików", f"{min(vals):.2f}…{max(vals):.2f}", "-23.0", worst(vals, -23))

    # Test 11: jeden plik, 20 tonów 3 s o poziomach -38…-19
    series, times = fine_series(find(folder, "seq-3341-11-"), SHORT_TERM_SEGMENTS)
    starts = [6 * i + 0.15 * i for i in range(20)]
    got = per_segment_max(series, times, starts, 3.0, 3.0)
    exp = np.arange(-38.0, -18.0)
    add(11, "maks. S, 20 kolejnych tonów", f"odch. {np.min(got - exp):+.2f}…{np.max(got - exp):+.2f}",
        "-38…-19", float(np.max(np.abs(got - exp))))

    # Test 12: M stałe po 1 s
    r = loudness(find(folder, "seq-3341-12-"))
    m = r.momentary_lufs[r.momentary_times_s >= 1.0]
    add(12, "M po 1 s", f"{np.min(m):.2f}…{np.max(m):.2f}", "-23.0", worst(m, -23))

    # Test 13: 20 plików, maks. M
    vals13 = [loudness(find(folder, f"seq-3341-13-{i}-")).max_momentary_lufs for i in range(1, 21)]
    add(13, "maks. M, 20 plików", f"{min(vals13):.2f}…{max(vals13):.2f}", "-23.0", worst(vals13, -23))

    # Test 14: jeden plik, 20 tonów 400 ms o poziomach -38…-19
    series, times = fine_series(find(folder, "seq-3341-14-"), MOMENTARY_SEGMENTS)
    starts = [0.8 * i + 0.02 * i for i in range(20)]
    got14 = per_segment_max(series, times, starts, 0.4, 0.4)
    add(14, "maks. M, 20 kolejnych tonów", f"odch. {np.min(got14 - exp):+.2f}…{np.max(got14 - exp):+.2f}",
        "-38…-19", float(np.max(np.abs(got14 - exp))))

    # Testy 15-23: true peak (tolerancja niesymetryczna)
    for test, exp_tp in TRUE_PEAK_TESTS:
        _, (tp,) = analyze_file(find(folder, f"seq-3341-{test}-"), [TruePeakAnalyzer()])
        measured = tp.max_dbtp
        diff = measured - exp_tp
        ok = "tak" if -TP_TOL_DOWN - 1e-9 <= diff <= TP_TOL_UP + 1e-9 else "nie"
        rows.append([test, "true peak [dBTP]", f"{measured:.2f}", f"{exp_tp:.1f}", f"{diff:+.3f}", ok,
                     "tolerancja +0,2/-0,4 dB"])
        print(f"{test:>4}  {'true peak [dBTP]':<38} {measured:>22.2f}  oczek. {exp_tp:<18.1f} odch. {diff:+.3f}  {ok}")

    print("\nTest 13, maks. M dla kolejnych plików:", " ".join(f"{v:.2f}" for v in vals13))
    print("Test 14, odchyłki:", " ".join(f"{v:+.2f}" for v in got14 - exp))

    OUT.parent.mkdir(exist_ok=True)
    with open(OUT, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["test", "wskazanie", "zmierzone", "oczekiwane", "odchylka", "w_tolerancji", "uwagi"])
        w.writerows(rows)
    print(f"\nZapisano {OUT}")


if __name__ == "__main__":
    main()
