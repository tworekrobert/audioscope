"""Analizator głośności LUFS według ITU-R BS.1770 i EBU R 128.

Pomiar składa się z czterech kroków:

  1. filtr K (moduł kweight),
  2. energia (średnia kwadratów próbek) w oknach 400 ms i 3 s,
  3. bramkowanie bezwzględne (-70 LUFS) i względne (-10 LU),
  4. zamiana na LUFS z kalibracją -0,691.

Odcinki 10 ms
-------------
Norma definiuje okna 400 ms przesuwane co 100 ms (momentary) i okna 3 s
(short-term). Zamiast przechowywać całe nagranie, analizator dzieli je na
odcinki 10 ms i dla każdego odcinka zapamiętuje tylko sumę kwadratów. Wtedy:

  okno 400 ms = 40 ostatnich odcinków,
  okno 3 s    = 300 ostatnich odcinków.

Wykresy i bramkowanie używają okien co 100 ms (co 10. okno), zgodnie
z normą. Maksima M i S są jednak liczone ze wszystkich okien co 10 ms:
eksperyment E1 na oficjalnych plikach EBU (testy 13 i 14 z Tech 3341)
pokazał, że przy oknach tylko co 100 ms krótki dźwięk, który zaczyna się
między oknami, jest zaniżany nawet o 0,45 LU.

Kanały: lewy i prawy mają wagę 1,0 (zgodnie z normą dla stereo). Plik mono
jest mierzony jako jeden kanał o wadze 1,0.
"""

from dataclasses import dataclass

import numpy as np
from scipy import signal

from ..engine import SeriesBuffer
from ..kweight import k_filter

ABSOLUTE_GATE_LUFS = -70.0  # bramka 1: wszystko ciszej to praktycznie cisza
RELATIVE_GATE_LU = -10.0  # bramka 2: 10 LU poniżej średniej głośności
CALIBRATION = -0.691  # kalibracja miernika według ITU-R BS.1770
SEGMENT_S = 0.01  # odcinek 10 ms
STEP_SEGMENTS = 10  # okna dla wykresów i bramkowania co 10 odcinków = 100 ms
MOMENTARY_SEGMENTS = 40  # 40 x 10 ms = 400 ms
SHORT_TERM_SEGMENTS = 300  # 300 x 10 ms = 3 s


def energy_to_lufs(energy):
    """Zamienia energię (średnią kwadratów po filtrze K) na LUFS. Cisza to -inf."""
    e = np.asarray(energy, dtype=np.float64)
    with np.errstate(divide="ignore"):
        lufs = CALIBRATION + 10 * np.log10(e)
    lufs = np.where(e > 0, lufs, -np.inf)
    return float(lufs) if lufs.ndim == 0 else lufs


@dataclass(frozen=True)
class LoudnessResult:
    """Wynik pomiaru głośności.

    integrated_lufs   jedna wartość dla całego nagrania
    momentary_lufs    głośność z ostatnich 400 ms, co 100 ms
    short_term_lufs   głośność z ostatnich 3 s, co 100 ms
    *_times_s         czas KOŃCA każdego okna w sekundach
    max_*_lufs        największa wartość z okien przesuwanych co 10 ms
    """

    samplerate: int
    channels: int
    integrated_lufs: float
    momentary_lufs: np.ndarray
    momentary_times_s: np.ndarray
    short_term_lufs: np.ndarray
    short_term_times_s: np.ndarray
    max_momentary_lufs: float
    max_short_term_lufs: float


def integrated_from_blocks(block_energies):
    """Krok 3 i 4: bramkowanie i średnia z bloków 400 ms.

    block_energies: energia każdego okna 400 ms (już po filtrze K, suma kanałów).
    """
    energies = np.asarray(block_energies, dtype=np.float64)
    if len(energies) == 0:
        return -np.inf

    loudness = energy_to_lufs(energies)

    # Bramka 1: wyrzucamy praktycznie ciszę
    above_absolute = loudness > ABSOLUTE_GATE_LUFS
    if not np.any(above_absolute):
        return -np.inf

    # Bramka 2: wyrzucamy bloki o 10 LU cichsze od średniej z tego, co zostało
    relative_gate = energy_to_lufs(np.mean(energies[above_absolute])) + RELATIVE_GATE_LU
    kept = above_absolute & (loudness > relative_gate)

    # Krok 4: średnia energii z pozostałych bloków, zamieniona na LUFS
    return energy_to_lufs(np.mean(energies[kept]))


class LoudnessAnalyzer:
    """Liczy LUFS momentary, short-term i integrated w jednym przebiegu nagrania."""

    def start(self, samplerate, channels):
        self.samplerate = samplerate
        self.channels = channels
        self.segment_len = int(round(SEGMENT_S * samplerate))

        # Krok 1: filtr K z zachowaniem stanu, żeby wynik nie zależał od granic bloków
        self._sos = k_filter(samplerate)
        self._filter_state = np.zeros((self._sos.shape[0], 2, channels))

        # Bieżący, niedokończony odcinek 10 ms: suma kwadratów i liczba próbek
        self._partial_sum = 0.0
        self._partial_len = 0

        # Suma kwadratów każdego gotowego odcinka (zsumowana po kanałach z wagą 1,0)
        self._segments = SeriesBuffer(1)

    def process(self, block):
        # Krok 1: filtr K (stan przechodzi z bloku na blok)
        filtered, self._filter_state = signal.sosfilt(
            self._sos, block, axis=0, zi=self._filter_state
        )

        # Krok 2: kwadrat próbek zsumowany po kanałach (waga 1,0 dla L i R)
        energy = np.sum(filtered ** 2, axis=1)
        n = self.segment_len
        pos = 0

        # Dokończenie odcinka zaczętego w poprzednim bloku
        if self._partial_len:
            take = energy[:n - self._partial_len]
            self._partial_sum += float(np.sum(take))
            self._partial_len += len(take)
            pos = len(take)
            if self._partial_len == n:
                self._segments.append([self._partial_sum])
                self._partial_sum, self._partial_len = 0.0, 0

        # Pełne odcinki w środku bloku: wszystkie naraz (bez pętli po odcinkach)
        full = (len(energy) - pos) // n
        if full:
            sums = energy[pos:pos + full * n].reshape(full, n).sum(axis=1)
            self._segments.extend(sums[:, np.newaxis])
            pos += full * n

        # Początek odcinka, który skończy się w następnym bloku
        rest = energy[pos:]
        if len(rest):
            self._partial_sum += float(np.sum(rest))
            self._partial_len += len(rest)

    def _windows(self, n_segments):
        """Energia okien złożonych z n_segments ostatnich odcinków, co jeden odcinek (10 ms)."""
        seg = self._segments.array()[:, 0]
        if len(seg) < n_segments:
            return np.array([]), np.array([])
        # Okno kończące się na odcinku i = suma odcinków i-n+1 ... i.
        # Każde okno sumujemy osobno (a nie przez odejmowanie sum narastających),
        # żeby cicha końcówka po długim głośnym utworze nie traciła dokładności.
        windows = np.lib.stride_tricks.sliding_window_view(seg, n_segments)
        energies = windows.sum(axis=1) / (n_segments * self.segment_len)
        end_times = np.arange(n_segments, len(seg) + 1) * self.segment_len / self.samplerate
        return energies, end_times

    @staticmethod
    def _every_100_ms(energies, times):
        """Co 10. okno: okna kończące się w 0,4 s, 0,5 s, ... (siatka z normy)."""
        return energies[::STEP_SEGMENTS], times[::STEP_SEGMENTS]

    def result(self):
        # Niepełny ostatni odcinek jest pomijany: norma liczy tylko pełne okna
        m_fine, m_fine_t = self._windows(MOMENTARY_SEGMENTS)
        s_fine, s_fine_t = self._windows(SHORT_TERM_SEGMENTS)
        momentary_energy, momentary_times = self._every_100_ms(m_fine, m_fine_t)
        short_energy, short_times = self._every_100_ms(s_fine, s_fine_t)
        return LoudnessResult(
            samplerate=self.samplerate,
            channels=self.channels,
            integrated_lufs=integrated_from_blocks(momentary_energy),
            momentary_lufs=energy_to_lufs(momentary_energy),
            momentary_times_s=momentary_times,
            short_term_lufs=energy_to_lufs(short_energy),
            short_term_times_s=short_times,
            max_momentary_lufs=float(energy_to_lufs(np.max(m_fine))) if len(m_fine) else -np.inf,
            max_short_term_lufs=float(energy_to_lufs(np.max(s_fine))) if len(s_fine) else -np.inf,
        )
