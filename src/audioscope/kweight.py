"""Filtr K z normy ITU-R BS.1770: ważenie częstotliwościowe przed pomiarem głośności.

Filtr składa się z dwóch sekcji drugiego rzędu:
  1. półka wysokich częstotliwości: około +4 dB w górnej części pasma,
  2. filtr górnoprzepustowy tłumiący pasmo poniżej około 100 Hz.

Norma podaje współczynniki tylko dla 48 kHz. Pliki muzyczne są często
w 44,1 kHz, więc współczynniki są wyznaczane dla dowolnej częstotliwości
próbkowania.

Robi to funkcja k_filter(). Parametry pasm (częstotliwość, wzmocnienie, dobroć)
i sposób przeliczenia pochodzą z biblioteki libebur128 (licencja MIT),
która jest referencyjną implementacją EBU R 128. Test w tests/test_kweight.py
sprawdza, że dla 48 kHz wynik jest identyczny z liczbami z normy.
"""

import numpy as np

# Liczby filtra dla 48 kHz wprost z normy ITU-R BS.1770 (do testu porównawczego)
BS1770_48K = np.array([
    [1.53512485958697, -2.69169618940638, 1.19839281085285, 1.0, -1.69065929318241, 0.73248077421585],
    [1.0, -2.0, 1.0, 1.0, -1.99004745483398, 0.99007225036621],
])

# Parametry sekcji: częstotliwość [Hz], wzmocnienie [dB], dobroć Q
_SHELF_FREQ = 1681.974450955533
_SHELF_GAIN_DB = 3.999843853973347
_SHELF_Q = 0.7071752369554196
_HIGHPASS_FREQ = 38.13547087602444
_HIGHPASS_Q = 0.5003270373238773


def k_filter(samplerate):
    """Zwraca filtr K dla podanej częstotliwości próbkowania.

    Wynik to dwie sekcje filtra w formacie SciPy "sos" (każdy wiersz to jedna sekcja),
    gotowe do użycia w scipy.signal.sosfilt.
    """
    if samplerate <= 0:
        raise ValueError("Częstotliwość próbkowania musi być dodatnia.")

    # Sekcja 1: półka wysokich częstotliwości
    k = np.tan(np.pi * _SHELF_FREQ / samplerate)
    vh = 10 ** (_SHELF_GAIN_DB / 20)
    vb = vh ** 0.4996667741545416
    a0 = 1 + k / _SHELF_Q + k * k
    shelf = [
        (vh + vb * k / _SHELF_Q + k * k) / a0,
        2 * (k * k - vh) / a0,
        (vh - vb * k / _SHELF_Q + k * k) / a0,
        1.0,
        2 * (k * k - 1) / a0,
        (1 - k / _SHELF_Q + k * k) / a0,
    ]

    # Sekcja 2: filtr górnoprzepustowy
    k = np.tan(np.pi * _HIGHPASS_FREQ / samplerate)
    a0 = 1 + k / _HIGHPASS_Q + k * k
    highpass = [
        1.0,
        -2.0,
        1.0,
        1.0,
        2 * (k * k - 1) / a0,
        (1 - k / _HIGHPASS_Q + k * k) / a0,
    ]

    return np.array([shelf, highpass])
