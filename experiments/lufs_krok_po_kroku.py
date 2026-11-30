"""Pomiar głośności krok po kroku: wynik po każdym z czterech kroków algorytmu BS.1770.

Skrypt demonstracyjny, niezależny od modułów aplikacji.

Użycie (w folderze projektu, z aktywnym .venv):
    python experiments\\lufs_krok_po_kroku.py                 # przykłady na sygnałach testowych
    python experiments\\lufs_krok_po_kroku.py "C:\\utwor.wav"   # wskazany plik
"""

import sys

import numpy as np
from scipy import signal

# Krok 1: filtr K z normy ITU-R BS.1770.
# Dwie sekcje: półka wysokich częstotliwości (+4 dB) i filtr górnoprzepustowy (ok. 100 Hz).
# Współczynniki z normy (dla 48 kHz).
K_FILTER_48K = np.array([
    [1.53512485958697, -2.69169618940638, 1.19839281085285, 1.0, -1.69065929318241, 0.73248077421585],
    [1.0, -2.0, 1.0, 1.0, -1.99004745483398, 0.99007225036621],
])
FS = 48000


def to_db(x):
    return 10 * np.log10(x) if x > 0 else float("-inf")


def explain(name, x):
    """x: tablica (próbki, kanały) przy 48 kHz."""
    print(f"\n=== {name} ===")

    # Punkt wyjścia: zwykły RMS (jak w level.py), suma energii kanałów
    energy = np.sum(np.mean(x ** 2, axis=0))
    print(f"0. Punkt wyjścia: energia L+R bez filtrowania:   {to_db(energy):7.2f} dB")

    # Krok 1: filtr K
    y = signal.sosfilt(K_FILTER_48K, x, axis=0)
    energy_k = np.sum(np.mean(y ** 2, axis=0))
    print(f"1. Po filtrze K:                                 {to_db(energy_k):7.2f} dB"
          f"   (zmiana {to_db(energy_k) - to_db(energy):+.2f} dB)")

    # Krok 2: kawałki po 400 ms, co 100 ms (zachodzą na siebie)
    block, hop = int(0.4 * FS), int(0.1 * FS)
    starts = range(0, len(y) - block + 1, hop)
    blocks = np.array([np.sum(np.mean(y[s:s + block] ** 2, axis=0)) for s in starts])
    loud = np.array([-0.691 + to_db(b) for b in blocks])
    print(f"2. Kawałków 400 ms: {len(blocks)}; najcichszy {loud.min():7.2f}, najgłośniejszy {loud.max():7.2f} LUFS")
    no_gate = -0.691 + to_db(np.mean(blocks))
    print(f"   Średnia ze wszystkich kawałków (bez bramki):  {no_gate:7.2f} LUFS")

    # Krok 3: bramkowanie bezwzględne i względne
    gate1 = loud > -70  # bramka bezwzględna: prawie cisza
    rel = -0.691 + to_db(np.mean(blocks[gate1])) - 10  # bramka względna: 10 dB pod średnią
    gate2 = gate1 & (loud > rel)
    print(f"3. Bramka -70 LUFS odrzuca {np.sum(~gate1)} kawałków; bramka względna ({rel:.1f} LUFS) "
          f"odrzuca kolejne {np.sum(gate1 & ~gate2)}")

    # Krok 4: średnia z pozostałych + kalibracja -0,691
    result = -0.691 + to_db(np.mean(blocks[gate2]))
    print(f"4. WYNIK: głośność zintegrowana:                 {result:7.2f} LUFS")
    return result


def load(path):
    import soundfile as sf

    x, fs = sf.read(path, dtype="float64", always_2d=True)
    if fs != FS:  # przepróbkowanie do 48 kHz
        x = signal.resample_poly(x, FS // np.gcd(FS, fs), fs // np.gcd(FS, fs), axis=0)
    return x


def main():
    if len(sys.argv) > 1:
        explain(sys.argv[1], load(sys.argv[1]))
        print("\nWynik odpowiada głośności zintegrowanej (Integrated) w mierniku EBU R 128.")
        return

    t = np.arange(10 * FS) / FS
    amp = 10 ** (-23 / 20)  # sinus o szczycie -23 dBFS
    sine1k = amp * np.sin(2 * np.pi * 1000 * t)
    sine50 = amp * np.sin(2 * np.pi * 50 * t)
    explain("Sinus 1 kHz, -23 dBFS, stereo (test EBU: oczekiwane -23,0 LUFS)",
            np.column_stack([sine1k, sine1k]))
    explain("Sinus 50 Hz, ten sam poziom: bas brzmi ciszej, więc LUFS niższy",
            np.column_stack([sine50, sine50]))
    with_silence = np.concatenate([np.zeros(10 * FS), sine1k])
    explain("10 s ciszy, potem sinus 1 kHz: bramka ignoruje ciszę",
            np.column_stack([with_silence, with_silence]))


if __name__ == "__main__":
    main()
