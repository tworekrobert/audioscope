"""Eksperyment E4: porównanie głośności zintegrowanej i true peak AudioScope z ffmpeg.

ffmpeg ma własną, niezależną implementację EBU R 128 (filtr "ebur128").
Zgodność wyników obu programów dla tych samych plików jest mocnym argumentem
za poprawnością pomiaru.

Użycie:
    python experiments/e4_porownanie_ffmpeg.py FOLDER_Z_WAV
    python experiments/e4_porownanie_ffmpeg.py --syntetyczne FOLDER
        (najpierw tworzy w FOLDER zestaw sygnałów testowych, potem porównuje)
    python experiments/e4_porownanie_ffmpeg.py FOLDER --csv e4_utwory.csv
        (wynik do innego pliku CSV, np. dla własnych utworów)

True peak: ffmpeg liczy go inaczej niż norma (przepróbkowanie biblioteką
swresample do 192 kHz zamiast filtra z aneksu 2 BS.1770), więc małe różnice
są oczekiwane, szczególnie dla mocno przesterowanych masterów (dużo energii
blisko połowy częstotliwości próbkowania). Za próg zgodności przyjęto 0,4 dB,
czyli dolną granicę tolerancji z Tech 3341. Porównanie true peak jest
informacyjne: nie wpływa na kod wyjścia programu.

Pliki ciche (np. pusty ślad z eksportu stemów) nie mają żadnego fragmentu
powyżej bramki -70 LUFS: AudioScope podaje wtedy -inf, a ffmpeg -70,0 (dolna
granica jego skali). Takie pliki są pomijane w statystyce.

Wymaga programu ffmpeg dostępnego w wierszu poleceń.
Wynik: tabela na ekranie i plik experiments/output/e4_wyniki.csv.
"""

import csv
import re
import subprocess
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from audioscope import signals  # noqa: E402
from audioscope.analyzers import LoudnessAnalyzer, TruePeakAnalyzer  # noqa: E402
from audioscope.engine import analyze_file  # noqa: E402

TOLERANCE_LU = 0.1
TOLERANCE_TP_DB = 0.4


def ffmpeg_measure(path):
    """Głośność zintegrowana [LUFS] i true peak [dBTP] według ffmpeg.

    Używane są ostatnie wartości lavfi.r128.I i lavfi.r128.true_peak (ffmpeg
    podaje szczyt jako największą dotychczasową wartość, liniowo).
    """
    cmd = [
        "ffmpeg", "-hide_banner", "-nostats", "-i", str(path),
        "-af", "ebur128=peak=true:metadata=1,ametadata=mode=print",
        "-f", "null", "-",
    ]
    out = subprocess.run(cmd, capture_output=True, text=True).stderr
    values = re.findall(r"lavfi\.r128\.I=(-?[\d.]+|-inf|nan)", out)
    peaks = re.findall(r"lavfi\.r128\.true_peak=([\d.]+)", out)
    if not values or not peaks:
        raise RuntimeError(f"ffmpeg nie zwrócił wyniku dla {path}")
    peak = float(peaks[-1])
    return float(values[-1]), (20 * np.log10(peak) if peak > 0 else -np.inf)


def make_synthetic_set(folder):
    """Zestaw sygnałów przypominających muzykę: szumy, rytm, bas, dynamika, cisza."""
    folder.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(7)

    def beat(fs, seconds):
        """Prosty "bit": stopa 55 Hz co 0,5 s, hi-hat z szumu co 0,25 s, pad."""
        n = int(seconds * fs)
        t = np.arange(n) / fs
        x = np.zeros(n)
        for start in np.arange(0, seconds, 0.5):
            i = int(start * fs)
            k = np.arange(min(int(0.4 * fs), n - i)) / fs
            x[i:i + len(k)] += 0.6 * np.sin(2 * np.pi * 55 * k) * np.exp(-k * 8)
        for start in np.arange(0.25, seconds, 0.5):
            i = int(start * fs)
            m = min(int(0.05 * fs), n - i)
            x[i:i + m] += 0.15 * rng.standard_normal(m) * np.exp(-np.arange(m) / (0.01 * fs))
        pad = 0.05 * (np.sin(2 * np.pi * 220 * t) + np.sin(2 * np.pi * 277.2 * t) + np.sin(2 * np.pi * 329.6 * t))
        return x + pad * (0.6 + 0.4 * np.sin(2 * np.pi * 0.25 * t))

    def song(fs):
        """Ciche intro 5 s, głośna część 25 s, ciche outro 5 s."""
        body = beat(fs, 25)
        intro = 0.05 * signals.pink_noise(0.2, 5, fs, seed=1)
        outro = 0.1 * beat(fs, 5)
        mono = np.concatenate([intro, body, outro])
        return signals.stereo(mono, 0.9 * mono + 0.02 * rng.standard_normal(len(mono)))

    cases = {
        "01_szum_rozowy_48k.wav": (signals.stereo(signals.pink_noise(0.1, 30, 48000, 1), signals.pink_noise(0.1, 30, 48000, 2)), 48000),
        "02_szum_bialy_48k.wav": (signals.stereo(signals.white_noise(0.05, 30, 48000, 3), signals.white_noise(0.05, 30, 48000, 4)), 48000),
        "03_bit_48k.wav": (signals.stereo(beat(48000, 30), beat(48000, 30)), 48000),
        "04_bit_44k.wav": (signals.stereo(beat(44100, 30), beat(44100, 30)), 44100),
        "05_utwor_z_intro_48k.wav": (song(48000), 48000),
        "06_utwor_z_intro_44k.wav": (song(44100), 44100),
        "07_rozne_kanaly_48k.wav": (signals.stereo(signals.pink_noise(0.1, 30, 48000, 5), signals.sine(200, 0.2, 30, 48000)), 48000),
        "08_sweep_48k.wav": None,  # uzupełniane niżej
        "09_szum_rozowy_96k.wav": (signals.stereo(signals.pink_noise(0.1, 20, 96000, 6), signals.pink_noise(0.1, 20, 96000, 7)), 96000),
        "10_sam_bas_44k.wav": (signals.stereo(signals.sine(45, 0.5, 30, 44100), signals.sine(45, 0.5, 30, 44100)), 44100),
        "11_sinus_mono_48k.wav": (signals.sine(1000, 10 ** (-23 / 20), 20, 48000), 48000),
        "12_szum_rozowy_mono_48k.wav": (signals.pink_noise(0.1, 30, 48000, 8), 48000),
    }
    t = np.arange(30 * 48000) / 48000
    sweep = 0.3 * np.sin(2 * np.pi * 20 * 30 / np.log(1000) * (np.exp(t / 30 * np.log(1000)) - 1))
    cases["08_sweep_48k.wav"] = (signals.stereo(sweep, sweep), 48000)

    for name, (x, fs) in cases.items():
        signals.write_wav(folder / name, x, fs, subtype="FLOAT")


def main():
    args = sys.argv[1:]
    csv_name = "e4_wyniki.csv"
    if "--csv" in args:
        i = args.index("--csv")
        csv_name = args[i + 1]
        del args[i:i + 2]
    if not args:
        print(__doc__)
        return 1
    if args[0] == "--syntetyczne":
        folder = Path(args[1])
        make_synthetic_set(folder)
    else:
        folder = Path(args[0])

    rows = []
    for path in sorted(folder.glob("*.wav")) + sorted(folder.glob("*.flac")):
        _, (ours, tp) = analyze_file(path, [LoudnessAnalyzer(), TruePeakAnalyzer()])
        ref, ref_tp = ffmpeg_measure(path)
        if not np.isfinite(ours.integrated_lufs) and (not np.isfinite(ref) or ref <= -70.0):
            # Nic powyżej bramki -70 LUFS: AudioScope podaje -inf, ffmpeg -70 (swoje minimum)
            print(f"{path.name}: brak sygnału powyżej -70 LUFS w obu programach, pominięto")
            continue
        diff = ours.integrated_lufs - ref
        tp_diff = tp.max_dbtp - ref_tp
        rows.append((path.name, ours.integrated_lufs, ref, diff, abs(diff) <= TOLERANCE_LU,
                     tp.max_dbtp, ref_tp, tp_diff, abs(tp_diff) <= TOLERANCE_TP_DB))

    print(f"{'Plik':<40} {'I nasze':>8} {'ffmpeg':>8} {'różn.':>7}   {'TP nasze':>8} {'ffmpeg':>7} {'różn.':>6}  Wynik")
    for name, ours, ref, diff, ok, tp, ref_tp, tp_diff, tp_ok in rows:
        verdict = "OK" if ok and tp_ok else ("I POZA TOL." if not ok else "TP POZA TOL.")
        print(f"{name:<40} {ours:8.3f} {ref:8.3f} {diff:+7.3f}   {tp:8.2f} {ref_tp:7.2f} {tp_diff:+6.2f}  {verdict}")
    diffs = np.array([abs(r[3]) for r in rows])
    tp_diffs = np.array([abs(r[7]) for r in rows])
    print(f"\nPlików: {len(rows)}; głośność: średnia różnica {diffs.mean():.3f} LU, największa {diffs.max():.3f} LU")
    print(f"True peak: średnia różnica {tp_diffs.mean():.3f} dB, największa {tp_diffs.max():.3f} dB")

    out = Path(__file__).resolve().parent / "output"
    out.mkdir(exist_ok=True)
    with open(out / csv_name, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["plik", "audioscope_lufs", "ffmpeg_lufs", "roznica_lu", "w_tolerancji",
                         "audioscope_dbtp", "ffmpeg_dbtp", "roznica_tp_db", "tp_w_tolerancji"])
        writer.writerows([(n, f"{a:.3f}", f"{b:.3f}", f"{d:+.3f}", ok, f"{t:.3f}", f"{rt:.3f}", f"{td:+.3f}", tok)
                          for n, a, b, d, ok, t, rt, td, tok in rows])
    return 0 if all(r[4] for r in rows) else 2


if __name__ == "__main__":
    sys.exit(main())
