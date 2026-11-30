"""Widmo amplitudowe fragmentu nagrania (FFT).

Moduł pobiera krótki fragment z wybranego miejsca nagrania i wyznacza poziom
poszczególnych częstotliwości w dBFS.

Ustawienia domyślne (uzasadnione eksperymentem E6):

1. Długość ramki (fft_size, domyślnie 4096 próbek): dłuższa ramka daje lepszą
   rozdzielczość częstotliwościową kosztem rozdzielczości czasowej. Przy 48 kHz:
   11,7 Hz na prążek, ramka trwa 85 ms.
2. Okno Hanna: łagodnie wygasza krawędzie fragmentu i ogranicza przeciek widmowy.
3. Skala dBFS: sinus o szczycie 0,5 daje -6,02 dBFS, tak jak miernik szczytowy.
4. Uśrednianie (domyślnie 8 ramek zachodzących na siebie w połowie, metoda
   Welcha): wygładza widmo szumu.
5. Łączenie kanałów L i R: średnia mocy, a nie suma próbek, więc sygnał
   w przeciwfazie nie znika z wykresu.

Widmo jest liczone na żądanie dla miejsca wskazanego przez użytkownika, więc nie
przechodzi przez silnik blokowy: z pliku czytany jest tylko potrzebny fragment.
"""

from dataclasses import dataclass

import numpy as np
from scipy import signal

from .engine import as_2d
from .io import open_audio, read_segment

DEFAULT_FFT_SIZE = 4096
DEFAULT_WINDOW = "hann"
DEFAULT_AVERAGES = 8
WINDOWS = ("boxcar", "hann", "hamming", "blackmanharris")  # boxcar = brak okna
FLOOR_AMPLITUDE = 1e-10  # -200 dBFS: "podłoga" wykresu zamiast -inf


@dataclass(frozen=True)
class SpectrumResult:
    samplerate: int
    fft_size: int
    window: str
    averages: int  # ile ramek faktycznie uśredniono
    position_s: float  # środek analizowanego fragmentu
    freqs_hz: np.ndarray  # kształt (prążki,)
    amplitude: np.ndarray  # liniowo, 1.0 = 0 dBFS, kształt (prążki, kanały)

    @property
    def resolution_hz(self):
        """Odstęp między prążkami (fs / N)."""
        return self.samplerate / self.fft_size

    @property
    def amplitude_dbfs(self):
        return 20 * np.log10(np.maximum(self.amplitude, FLOOR_AMPLITUDE))

    @property
    def combined_dbfs(self):
        """Jedna krzywa dla L i R: średnia mocy kanałów (przeciwfaza nie znika)."""
        combined = np.sqrt(np.mean(self.amplitude ** 2, axis=1))
        return 20 * np.log10(np.maximum(combined, FLOOR_AMPLITUDE))


def _check(fft_size, window, averages):
    if fft_size < 256 or fft_size > 65536 or fft_size & (fft_size - 1):
        raise ValueError("Długość ramki FFT musi być potęgą dwójki od 256 do 65536.")
    if window not in WINDOWS:
        raise ValueError(f"Nieznane okno: {window}. Dostępne: {', '.join(WINDOWS)}.")
    if averages < 1:
        raise ValueError("Liczba uśrednianych ramek musi być co najmniej 1.")


def frame_amplitude(frame, fft_size, window=DEFAULT_WINDOW):
    """Widmo amplitudowe jednej ramki (próbki, kanały) w skali liniowej.

    Krótsza ramka (np. bardzo krótki plik) jest dopełniana zerami do fft_size.
    """
    n = len(frame)
    w = signal.get_window(window, n, fftbins=True)
    spectrum = np.fft.rfft(frame * w[:, np.newaxis], n=fft_size, axis=0)
    # Normalizacja: dzielimy przez sumę okna, żeby amplituda tonu wyszła w dBFS.
    # Mnożymy przez 2, bo energia tonu dzieli się na dwie "połówki" widma;
    # wyjątkiem są składowa stała (0 Hz) i częstotliwość Nyquista.
    amplitude = np.abs(spectrum) * 2.0 / np.sum(w)
    amplitude[0] /= 2.0
    if fft_size % 2 == 0:
        amplitude[-1] /= 2.0
    return amplitude


def _averaged(x, samplerate, center_frame, fft_size, window, averages):
    """Uśrednia moc z kilku ramek zachodzących na siebie w połowie, wokół center_frame."""
    hop = fft_size // 2
    span = fft_size + hop * (averages - 1)
    start = int(round(center_frame - span / 2))
    start = max(0, min(start, len(x) - span))  # nie wychodzimy poza nagranie
    segment = x[start:start + span]

    frames = [segment[i:i + fft_size] for i in range(0, max(1, len(segment) - fft_size + 1), hop)]
    frames = frames[:averages]
    power = np.mean([frame_amplitude(f, fft_size, window) ** 2 for f in frames], axis=0)
    return np.sqrt(power), len(frames)


def spectrum_of_array(signal_array, samplerate, position_s=0.0, fft_size=DEFAULT_FFT_SIZE,
                      window=DEFAULT_WINDOW, averages=DEFAULT_AVERAGES):
    """Widmo sygnału z pamięci w okolicy chwili position_s (w sekundach)."""
    _check(fft_size, window, averages)
    x = as_2d(signal_array)
    if len(x) == 0:
        raise ValueError("Pusty sygnał.")
    center = position_s * samplerate
    amplitude, used = _averaged(x, samplerate, center, fft_size, window, averages)
    return SpectrumResult(
        samplerate=samplerate,
        fft_size=fft_size,
        window=window,
        averages=used,
        position_s=position_s,
        freqs_hz=np.fft.rfftfreq(fft_size, d=1.0 / samplerate),
        amplitude=amplitude,
    )


def spectrum_of_file(path, position_s=0.0, fft_size=DEFAULT_FFT_SIZE,
                     window=DEFAULT_WINDOW, averages=DEFAULT_AVERAGES):
    """Widmo pliku w okolicy chwili position_s. Czyta z dysku tylko potrzebny fragment."""
    _check(fft_size, window, averages)
    info = open_audio(path)
    span = fft_size + (fft_size // 2) * (averages - 1)
    start = int(round(position_s * info.samplerate - span / 2))
    start = max(0, min(start, info.frames - span))
    segment = read_segment(path, start, span)
    # Środek względem wczytanego fragmentu
    local_position = position_s - start / info.samplerate
    result = spectrum_of_array(segment, info.samplerate, local_position, fft_size, window, averages)
    return SpectrumResult(
        samplerate=result.samplerate,
        fft_size=result.fft_size,
        window=result.window,
        averages=result.averages,
        position_s=position_s,
        freqs_hz=result.freqs_hz,
        amplitude=result.amplitude,
    )
