"""Eksperyment E6: jak okno i długość ramki wpływają na widmo.

Dla każdego okna i każdej długości ramki mierzone są, na sinusach o znanym poziomie:

- rozdzielczość: odstęp prążków w Hz i czas trwania ramki w ms,
- błąd poziomu w najgorszym przypadku: ton dokładnie między prążkami
  (energia tonu dzieli się na dwa prążki, więc jego poziom jest zaniżony),
- rozlewanie się tonu: poziom 10 prążków obok głośnego tonu (im niżej, tym
  lepiej widać ciche składowe tuż obok głośnych),
- rozdzielenie dwóch tonów odległych o 2 prążki.

Wynik uzasadnia ustawienia domyślne aplikacji.

Użycie:
    python experiments/e6_ustawienia_widma.py
Wynik: tabela na ekranie i plik experiments/output/e6_wyniki.csv.
"""

import csv
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from audioscope.spectrum import WINDOWS, frame_amplitude  # noqa: E402

FS = 48000
SIZES = [1024, 2048, 4096, 8192]
TRUE_DBFS = 20 * np.log10(0.5)  # sinus o szczycie 0,5 = -6,02 dBFS


def db(a):
    return 20 * np.log10(np.maximum(a, 1e-12))


def tone(freq, n, amp=0.5):
    return (amp * np.sin(2 * np.pi * freq * np.arange(n) / FS))[:, np.newaxis]


def measure(window, n):
    bin_hz = FS / n
    k = n // 16  # ton w okolicy 3 kHz dla 1024 próbek, niżej dla dłuższych ramek

    # 1) Najgorszy błąd poziomu: ton w połowie między prążkami
    mid = frame_amplitude(tone((k + 0.5) * bin_hz, n), n, window)[:, 0]
    worst_error = TRUE_DBFS - db(mid.max())

    # 2) Rozlewanie: poziom 10 prążków od tonu leżącego między prążkami, względem szczytu
    spill = db(mid[k + 10]) - db(mid.max())

    # 3) Dwa tony odległe o 2 prążki: jak głęboki "dołek" widać między nimi?
    #    Głęboki dołek = dwa osobne szczyty; płytki = szczyty się zlewają.
    #    Widmo jest liczone 8 razy gęściej (dopełnienie zerami), żeby oddać jego
    #    kształt, a tony są sumowane mocą, żeby wynik nie zależał od ich faz.
    dense, spacing = 8, 2.0
    i1, i2 = int(round((k + 0.3) * dense)), int(round((k + 0.3 + spacing) * dense))
    power = (frame_amplitude(tone((k + 0.3) * bin_hz, n), n * dense, window)[:, 0] ** 2
             + frame_amplitude(tone((k + 0.3 + spacing) * bin_hz, n), n * dense, window)[:, 0] ** 2)
    two = 10 * np.log10(power)
    dip = min(two[i1], two[i2]) - two[i1:i2 + 1].min()

    return {
        "okno": window,
        "ramka": n,
        "rozdzielczosc_hz": bin_hz,
        "czas_ramki_ms": 1000 * n / FS,
        "najgorszy_blad_db": worst_error,
        "rozlewanie_10_prazkow_db": spill,
        "dolek_miedzy_tonami_db": dip,
    }


def main():
    rows = [measure(w, n) for w in WINDOWS for n in SIZES]
    print(f"{'Okno':<15}{'Ramka':>6}{'Hz/prążek':>11}{'ms':>7}{'Błąd max':>10}{'Rozlewanie':>12}{'Dołek 2 tonów':>15}")
    for r in rows:
        print(
            f"{r['okno']:<15}{r['ramka']:>6}{r['rozdzielczosc_hz']:>11.2f}{r['czas_ramki_ms']:>7.1f}"
            f"{r['najgorszy_blad_db']:>9.2f} dB{r['rozlewanie_10_prazkow_db']:>9.1f} dB{r['dolek_miedzy_tonami_db']:>12.1f} dB"
        )
    out = Path(__file__).resolve().parent / "output"
    out.mkdir(exist_ok=True)
    with open(out / "e6_wyniki.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
