"""Przegląd przebiegu: dane do narysowania waveformu długiego nagrania.

Wykres ma około 1000-2000 pikseli szerokości, a godzinny plik ma ponad 170 milionów
próbek. Rysowanie wszystkich próbek byłoby bardzo wolne, a pobieranie co setnej
próbki gubiłoby krótkie transjenty.

Dlatego dla każdego krótkiego odcinka (domyślnie 10 ms) zapamiętywana jest tylko
najniższa i najwyższa próbka. Z tych par rysuje się obwiednię przebiegu, na
której żaden szczyt nie ginie. Godzina nagrania to wtedy 360 000 par na kanał,
z którymi biblioteka wykresów radzi sobie płynnie. Przy bardzo dużym
przybliżeniu interfejs czyta rzeczywiste próbki z pliku.
"""

from dataclasses import dataclass

import numpy as np

from ..engine import SeriesBuffer, WindowSplitter


@dataclass(frozen=True)
class OverviewResult:
    resolution_s: float
    times_s: np.ndarray  # początek każdego kawałka
    minimum: np.ndarray  # kształt (kawałki, kanały)
    maximum: np.ndarray  # kształt (kawałki, kanały)


class OverviewAnalyzer:
    """Zapamiętuje minimum i maksimum próbek w kolejnych kawałkach nagrania."""

    def __init__(self, resolution_s=0.01):
        if resolution_s <= 0:
            raise ValueError("Rozdzielczość musi być dodatnia.")
        self.resolution_s = resolution_s

    def start(self, samplerate, channels):
        self.samplerate = samplerate
        self.channels = channels
        self.chunk_len = max(1, int(round(self.resolution_s * samplerate)))
        self._splitter = WindowSplitter(self.chunk_len)
        self._min = np.full(channels, np.inf)
        self._max = np.full(channels, -np.inf)
        self._mins = SeriesBuffer(channels)
        self._maxs = SeriesBuffer(channels)

    def process(self, block):
        for piece, closes_chunk in self._splitter.split(block):
            self._min = np.minimum(self._min, piece.min(axis=0))
            self._max = np.maximum(self._max, piece.max(axis=0))
            if closes_chunk:
                self._mins.append(self._min)
                self._maxs.append(self._max)
                self._min = np.full(self.channels, np.inf)
                self._max = np.full(self.channels, -np.inf)

    def result(self):
        partial = self._splitter.filled > 0  # niedomknięty ostatni kawałek
        mins = self._mins.array(self._min if partial else None)
        maxs = self._maxs.array(self._max if partial else None)
        n = len(mins)
        return OverviewResult(
            resolution_s=self.chunk_len / self.samplerate,
            times_s=np.arange(n) * self.chunk_len / self.samplerate,
            minimum=mins,
            maximum=maxs,
        )
