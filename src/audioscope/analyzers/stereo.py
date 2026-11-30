"""Analizator stereo: korelacja L/R i balans, dla całości i w czasie.

- korelacja: +1 = mono (L i R identyczne), około 0 = kanały niezależne,
  -1 = przeciwfaza (po zsumowaniu do mono sygnał znika);
- balans: różnica poziomów RMS lewego i prawego kanału w dB.
  Plus = głośniej po lewej.

Korelacja jest liczona jako r = sum(L*R) / sqrt(sum(L*L) * sum(R*R)).
Wystarczy przechowywać trzy sumy, więc analizator działa blok po bloku,
bez trzymania nagrania w pamięci.
"""

from dataclasses import dataclass

import numpy as np

from ..engine import SeriesBuffer, WindowSplitter


def correlation(sum_ll, sum_rr, sum_lr):
    """Korelacja z trzech sum. Gdy któryś kanał jest cichy, wynik jest nieokreślony (NaN)."""
    sum_ll, sum_rr, sum_lr = (np.asarray(v, dtype=np.float64) for v in (sum_ll, sum_rr, sum_lr))
    denominator = np.sqrt(sum_ll * sum_rr)
    with np.errstate(divide="ignore", invalid="ignore"):
        r = np.where(denominator > 0, sum_lr / denominator, np.nan)
    r = np.clip(r, -1.0, 1.0)  # zabezpieczenie przed błędami zaokrągleń
    return float(r) if r.ndim == 0 else r


def balance_db(sum_ll, sum_rr):
    """Balans L/R w dB. Plus = głośniej po lewej; cisza w jednym kanale = +/-inf."""
    sum_ll, sum_rr = (np.asarray(v, dtype=np.float64) for v in (sum_ll, sum_rr))
    with np.errstate(divide="ignore", invalid="ignore"):
        b = 10 * np.log10(sum_ll / sum_rr)
    b = np.where((sum_ll == 0) & (sum_rr == 0), np.nan, b)
    return float(b) if b.ndim == 0 else b


@dataclass(frozen=True)
class StereoResult:
    """Wynik analizy stereo. Dla pliku mono is_stereo == False, a wartości to NaN."""

    is_stereo: bool
    correlation: float
    balance_db: float
    window_s: float
    times_s: np.ndarray  # początek każdego okna
    correlation_series: np.ndarray
    balance_series_db: np.ndarray


class StereoAnalyzer:
    """Liczy korelację i balans dla całego nagrania oraz w oknach (domyślnie 400 ms).

    Okno 400 ms jest wystarczająco krótkie, żeby widać było zmiany w utworze,
    i wystarczająco długie, żeby wskazanie nie zmieniało się gwałtownie.
    """

    def __init__(self, window_s=0.4):
        if window_s <= 0:
            raise ValueError("Długość okna musi być dodatnia.")
        self.window_s = window_s

    def start(self, samplerate, channels):
        self.samplerate = samplerate
        self.is_stereo = channels == 2
        self.window_len = max(1, int(round(self.window_s * samplerate)))
        self._splitter = WindowSplitter(self.window_len)
        self._total = np.zeros(3)  # [suma L*L, suma R*R, suma L*R] dla całości
        self._window = np.zeros(3)  # to samo dla bieżącego okna
        self._windows = SeriesBuffer(3)  # gotowe okna

    @staticmethod
    def _sums(piece):
        left, right = piece[:, 0], piece[:, 1]
        return np.array([np.dot(left, left), np.dot(right, right), np.dot(left, right)])

    def process(self, block):
        if not self.is_stereo:
            return  # mono: nie ma czego porównywać
        self._total += self._sums(block)
        for piece, closes_window in self._splitter.split(block):
            self._window += self._sums(piece)
            if closes_window:
                self._windows.append(self._window.copy())
                self._window = np.zeros(3)

    def result(self):
        if not self.is_stereo:
            empty = np.array([])
            return StereoResult(False, np.nan, np.nan, self.window_len / self.samplerate, empty, empty, empty)

        partial = self._splitter.filled > 0  # niedomknięte ostatnie okno
        w = self._windows.array(self._window if partial else None)
        return StereoResult(
            is_stereo=True,
            correlation=correlation(*self._total),
            balance_db=balance_db(self._total[0], self._total[1]),
            window_s=self.window_len / self.samplerate,
            times_s=np.arange(len(w)) * self.window_len / self.samplerate,
            correlation_series=correlation(w[:, 0], w[:, 1], w[:, 2]),
            balance_series_db=balance_db(w[:, 0], w[:, 1]),
        )
