"""Analizator poziomu: sample peak i RMS, dla całego nagrania i w czasie.

- peak to największa wartość bezwzględna próbki, czyli odległość od pełnej skali (0 dBFS);
- RMS to wartość skuteczna sygnału (miara energii);
- crest factor to różnica peak - RMS w dB. Mocno skompresowany materiał
  ma mały crest factor.

Wzory (N = liczba próbek, x[n] = próbka):
    peak = max |x[n]|
    RMS  = sqrt( (x[0]^2 + x[1]^2 + ... + x[N-1]^2) / N )

Wyniki są liczone osobno dla każdego kanału.
"""

from dataclasses import dataclass

import numpy as np

from ..engine import SeriesBuffer, WindowSplitter
from ..units import amplitude_to_dbfs


@dataclass(frozen=True)
class LevelResult:
    """Wynik pomiaru poziomu. Wartości liniowe (1.0 = 0 dBFS), osobno dla kanałów."""

    samplerate: int
    channels: int
    frames: int
    peak: np.ndarray  # kształt (kanały,)
    rms: np.ndarray  # kształt (kanały,)
    window_s: float  # długość okna w przebiegu czasowym
    times_s: np.ndarray  # początek każdego okna w sekundach, kształt (okna,)
    peak_series: np.ndarray  # kształt (okna, kanały)
    rms_series: np.ndarray  # kształt (okna, kanały)

    @property
    def peak_dbfs(self):
        return amplitude_to_dbfs(self.peak)

    @property
    def rms_dbfs(self):
        return amplitude_to_dbfs(self.rms)

    @property
    def crest_db(self):
        """Peak minus RMS w dB. Dla ciszy wynik jest nieokreślony (NaN)."""
        with np.errstate(divide="ignore", invalid="ignore"):
            ratio = self.peak / self.rms
        return np.where(self.rms > 0, amplitude_to_dbfs(ratio), np.nan)

    @property
    def peak_series_dbfs(self):
        return amplitude_to_dbfs(self.peak_series)

    @property
    def rms_series_dbfs(self):
        return amplitude_to_dbfs(self.rms_series)


class LevelAnalyzer:
    """Liczy peak i RMS dla całości oraz w kolejnych oknach czasu.

    window_s to długość okna przebiegu czasowego (domyślnie 100 ms).
    Okna nie nachodzą na siebie i są liczone od początku nagrania,
    więc ich granice nie zależą od tego, jak plik pocięto na bloki.
    Ostatnie okno może być krótsze, jeśli nagranie się w nim kończy.
    """

    def __init__(self, window_s=0.1):
        if window_s <= 0:
            raise ValueError("Długość okna musi być dodatnia.")
        self.window_s = window_s

    def start(self, samplerate, channels):
        self.samplerate = samplerate
        self.channels = channels
        self.window_len = max(1, int(round(self.window_s * samplerate)))
        self._splitter = WindowSplitter(self.window_len)

        # Liczniki dla całego nagrania
        self._peak = np.zeros(channels)
        self._sum_sq = np.zeros(channels)
        self._count = 0

        # Liczniki dla bieżącego (jeszcze niedomkniętego) okna
        self._win_peak = np.zeros(channels)
        self._win_sum_sq = np.zeros(channels)
        self._win_count = 0

        # Gotowe, zamknięte okna
        self._peak_series = SeriesBuffer(channels)
        self._rms_series = SeriesBuffer(channels)

    def process(self, block):
        # 1) Całe nagranie: aktualizujemy maksimum i sumę kwadratów
        self._peak = np.maximum(self._peak, np.max(np.abs(block), axis=0))
        self._sum_sq += np.sum(block ** 2, axis=0)
        self._count += len(block)

        # 2) Przebieg w czasie: blok może zaczynać się w środku okna
        #    i kończyć w środku kolejnego, więc WindowSplitter dzieli go
        #    na kawałki, z których każdy mieści się w jednym oknie.
        for piece, closes_window in self._splitter.split(block):
            self._win_peak = np.maximum(self._win_peak, np.max(np.abs(piece), axis=0))
            self._win_sum_sq += np.sum(piece ** 2, axis=0)
            self._win_count += len(piece)
            if closes_window:
                self._close_window()

    def _close_window(self):
        self._peak_series.append(self._win_peak.copy())
        self._rms_series.append(np.sqrt(self._win_sum_sq / self._win_count))
        self._win_peak = np.zeros(self.channels)
        self._win_sum_sq = np.zeros(self.channels)
        self._win_count = 0

    def result(self):
        if self._count == 0:
            raise ValueError("Analizator nie dostał żadnych próbek.")

        partial = self._win_count > 0  # niedomknięte ostatnie okno
        peak_series = self._peak_series.array(self._win_peak if partial else None)
        rms_series = self._rms_series.array(
            np.sqrt(self._win_sum_sq / self._win_count) if partial else None
        )
        n_windows = len(peak_series)
        return LevelResult(
            samplerate=self.samplerate,
            channels=self.channels,
            frames=self._count,
            peak=self._peak.copy(),
            rms=np.sqrt(self._sum_sq / self._count),
            window_s=self.window_len / self.samplerate,
            times_s=np.arange(n_windows) * self.window_len / self.samplerate,
            peak_series=peak_series,
            rms_series=rms_series,
        )
