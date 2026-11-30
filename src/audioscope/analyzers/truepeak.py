"""Analizator true peak według ITU-R BS.1770, aneks 2.

Miernik szczytowy uwzględnia tylko zapisane próbki. Sygnał odtworzony przez
przetwornik C/A może jednak między próbkami przekroczyć najwyższą z nich,
nawet powyżej 0 dBFS. Serwisy streamingowe (np. Spotify) podają limity
szczytów w dBTP.

Algorytm z normy:
  1. Nadpróbkowanie 4 razy (dla 48 kHz: do 192 kHz) filtrem interpolującym
     z normy. Filtr ma 4 fazy po 12 współczynników; każda faza wyznacza sygnał
     w innym miejscu między dwiema zapisanymi próbkami.
  2. Największa wartość bezwzględna ze wszystkich nadpróbkowanych próbek.
  3. Zamiana na decybele: wynik w dBTP (dB true peak).
Cztery fazy filtra z normy liczą sygnał w punktach przesuniętych o 1/8, 3/8,
5/8 i 7/8 odstępu między próbkami, czyli żaden z nich nie trafia dokładnie
w zapisaną próbkę. Dlatego pojedynczy krótki impuls potrafi wyjść o ok.
0,25 dB niżej niż zwykły peak. Prawdziwy szczyt nie może być niższy od
najwyższej próbki, więc wynikiem jest większa z dwóch wartości:
interpolowanej i zwykłego peaku (tak samo robi biblioteka libebur128).
Norma zaleca też tłumienie o 12,04 dB przed filtrem, ale tylko dla obliczeń
na liczbach całkowitych. Obliczenia są wykonywane na liczbach
zmiennoprzecinkowych, więc nie jest potrzebne.

Filtr pamięta 11 ostatnich próbek każdego kanału między blokami (stan),
dzięki czemu wynik nie zależy od podziału pliku na bloki.
"""

from dataclasses import dataclass

import numpy as np
from scipy import signal

from ..units import amplitude_to_dbfs

OVERSAMPLING = 4

# Współczynniki filtra interpolującego z ITU-R BS.1770-5, aneks 2 (4 fazy x 12)
BS1770_TRUE_PEAK_PHASES = np.array([
    [0.0017089843750, 0.0109863281250, -0.0196533203125, 0.0332031250000,
     -0.0594482421875, 0.1373291015625, 0.9721679687500, -0.1022949218750,
     0.0476074218750, -0.0266113281250, 0.0148925781250, -0.0083007812500],
    [-0.0291748046875, 0.0292968750000, -0.0517578125000, 0.0891113281250,
     -0.1665039062500, 0.4650878906250, 0.7797851562500, -0.2003173828125,
     0.1015625000000, -0.0582275390625, 0.0330810546875, -0.0189208984375],
    [-0.0189208984375, 0.0330810546875, -0.0582275390625, 0.1015625000000,
     -0.2003173828125, 0.7797851562500, 0.4650878906250, -0.1665039062500,
     0.0891113281250, -0.0517578125000, 0.0292968750000, -0.0291748046875],
    [-0.0083007812500, 0.0148925781250, -0.0266113281250, 0.0476074218750,
     -0.1022949218750, 0.9721679687500, 0.1373291015625, -0.0594482421875,
     0.0332031250000, -0.0196533203125, 0.0109863281250, 0.0017089843750],
])


@dataclass(frozen=True)
class TruePeakResult:
    """Wynik pomiaru true peak. Wartości liniowe (1.0 = 0 dBTP), osobno dla kanałów."""

    samplerate: int
    channels: int
    true_peak: np.ndarray  # kształt (kanały,)

    @property
    def true_peak_dbtp(self):
        return amplitude_to_dbfs(self.true_peak)

    @property
    def max_dbtp(self):
        """Największy true peak ze wszystkich kanałów, w dBTP."""
        return float(amplitude_to_dbfs(np.max(self.true_peak))) if len(self.true_peak) else -np.inf


class TruePeakAnalyzer:
    """Liczy true peak dla całego nagrania, osobno dla każdego kanału."""

    def start(self, samplerate, channels):
        self.samplerate = samplerate
        self.channels = channels
        taps = BS1770_TRUE_PEAK_PHASES.shape[1]
        # Stan filtra dla każdej fazy: (faza, taps-1, kanały)
        self._state = np.zeros((OVERSAMPLING, taps - 1, channels))
        self._peak = np.zeros(channels)
        self._done = 0  # ile próbek już przetworzono

    def process(self, block):
        if not len(block):
            return
        # Zwykły peak próbek jest dolną granicą prawdziwego szczytu
        candidates = [block]
        for phase in range(OVERSAMPLING):
            y, self._state[phase] = signal.lfilter(
                BS1770_TRUE_PEAK_PHASES[phase], [1.0], block, axis=0, zi=self._state[phase]
            )
            candidates.append(y)
        for values in candidates:
            # max(|y|) bez tworzenia tablicy |y|: większa z wartości max(y) i -min(y)
            self._peak = np.maximum(self._peak, np.maximum(values.max(axis=0), -values.min(axis=0)))
        self._done += len(block)

    def result(self):
        # Ostatnie próbki nagrania: filtr potrzebuje jeszcze 11 "przyszłych" próbek,
        # więc dopychamy ciszę, żeby nie zgubić szczytu tuż przed końcem pliku.
        taps = BS1770_TRUE_PEAK_PHASES.shape[1]
        if self._done:
            self.process(np.zeros((taps - 1, self.channels)))
            self._done -= taps - 1
        return TruePeakResult(
            samplerate=self.samplerate,
            channels=self.channels,
            true_peak=self._peak.copy(),
        )
