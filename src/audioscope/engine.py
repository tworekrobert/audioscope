"""Silnik blokowy: przepuszcza nagranie przez wszystkie analizatory w jednym przebiegu.

Plik jest czytany blokami, a każdy blok trafia kolejno do wszystkich
analizatorów (poziom, głośność, stereo...). Jeden przebieg pliku daje
wyniki wszystkich pomiarów.

Każdy analizator implementuje interfejs Analyzer:

    start(samplerate, channels)  przygotowanie do nowego nagrania (zerowanie liczników)
    process(block)               przetworzenie kolejnego bloku próbek
    result()                     wynik po ostatnim bloku

Wynik nie może zależeć od tego, jak nagranie zostało podzielone na bloki.
"""

from typing import Any, Protocol

import numpy as np

from .io import DEFAULT_BLOCK_SIZE, open_audio, read_blocks


class Analyzer(Protocol):
    """Wspólny interfejs wszystkich analizatorów."""

    def start(self, samplerate: int, channels: int) -> None: ...

    def process(self, block: np.ndarray) -> None: ...

    def result(self) -> Any: ...


class WindowSplitter:
    """Tnie kolejne bloki na okna o stałej długości, liczone od początku nagrania.

    Bloki mogą zaczynać się i kończyć w dowolnym miejscu okna, a granice okien
    pozostają te same, więc okna pomiarowe nie zależą od rozmiaru bloku.

    Używają tego wszystkie analizatory, które liczą coś "co X milisekund".
    """

    def __init__(self, window_len):
        if window_len <= 0:
            raise ValueError("Długość okna musi być dodatnia.")
        self.window_len = window_len
        self.filled = 0  # ile próbek ma już bieżące, niedomknięte okno

    def split(self, block):
        """Dzieli blok na kawałki mieszczące się w jednym oknie.

        Zwraca pary (kawałek, czy_zamyka_okno). Analizator dodaje kawałek do
        bieżącego okna, a gdy czy_zamyka_okno == True, zapisuje gotowe okno.
        """
        pos = 0
        while pos < len(block):
            piece = block[pos:pos + self.window_len - self.filled]
            pos += len(piece)
            self.filled += len(piece)
            closes = self.filled == self.window_len
            if closes:
                self.filled = 0
            yield piece, closes


class SeriesBuffer:
    """Rosnąca tablica wierszy (np. jeden wiersz na każde okno 100 ms).

    Zamiast listy setek tysięcy małych tablic (każda z dużym narzutem pamięci)
    trzymana jest jedna duża tablica, podwajana, gdy się zapełni.
    """

    def __init__(self, width):
        self._data = np.empty((1024, width))
        self._size = 0

    def append(self, row):
        if self._size == len(self._data):
            bigger = np.empty((2 * len(self._data), self._data.shape[1]))
            bigger[:self._size] = self._data
            self._data = bigger
        self._data[self._size] = row
        self._size += 1

    def extend(self, rows):
        """Dopisuje wiele wierszy naraz (tablica o kształcie (n, szerokość))."""
        rows = np.asarray(rows, dtype=np.float64)
        need = self._size + len(rows)
        if need > len(self._data):
            capacity = len(self._data)
            while capacity < need:
                capacity *= 2
            bigger = np.empty((capacity, self._data.shape[1]))
            bigger[:self._size] = self._data[:self._size]
            self._data = bigger
        self._data[self._size:need] = rows
        self._size = need

    def __len__(self):
        return self._size

    def array(self, extra_row=None):
        """Kopia zebranych wierszy (opcjonalnie z jednym dodatkowym na końcu)."""
        rows = self._data[:self._size]
        if extra_row is not None:
            rows = np.vstack([rows, np.asarray(extra_row, dtype=np.float64)[np.newaxis, :]])
        return rows.copy()


def as_2d(signal):
    """Sprowadza sygnał do kształtu (próbki, kanały); mono 1D staje się (próbki, 1)."""
    x = np.asarray(signal, dtype=np.float64)
    if x.ndim == 1:
        return x[:, np.newaxis]
    if x.ndim != 2:
        raise ValueError("Sygnał musi mieć kształt (próbki,) albo (próbki, kanały).")
    return x


def blocks_from_array(signal, block_size):
    """Tnie sygnał z pamięci na bloki, tak jak read_blocks tnie plik.

    Dzięki temu testy mogą sprawdzać analizatory na wygenerowanych
    sygnałach, bez zapisywania plików na dysk.
    """
    if block_size <= 0:
        raise ValueError("Rozmiar bloku musi być dodatni.")
    x = as_2d(signal)
    for start in range(0, len(x), block_size):
        yield x[start:start + block_size]


def run(blocks, analyzers, samplerate, channels, total_frames=None, on_progress=None):
    """Przepuszcza bloki przez analizatory i zwraca listę ich wyników.

    blocks        bloki o kształcie (próbki, kanały), np. z read_blocks
    analyzers     lista analizatorów; wyniki wracają w tej samej kolejności
    total_frames  długość nagrania w próbkach, potrzebna tylko do postępu
    on_progress   opcjonalna funkcja wywoływana z ułamkiem 0.0-1.0
                  (pasek postępu w interfejsie)
    """
    for analyzer in analyzers:
        analyzer.start(samplerate, channels)

    done = 0
    for block in blocks:
        block = as_2d(block)
        if block.shape[1] != channels:
            raise ValueError(
                f"Blok ma {block.shape[1]} kanałów, a oczekiwano {channels}."
            )
        if len(block) == 0:
            continue
        for analyzer in analyzers:
            analyzer.process(block)
        done += len(block)
        if on_progress is not None and total_frames:
            on_progress(min(done / total_frames, 1.0))

    return [analyzer.result() for analyzer in analyzers]


def analyze_array(signal, samplerate, analyzers, block_size=DEFAULT_BLOCK_SIZE):
    """Analiza sygnału z pamięci (używana głównie w testach)."""
    x = as_2d(signal)
    return run(blocks_from_array(x, block_size), analyzers, samplerate, x.shape[1])


def analyze_file(path, analyzers, block_size=DEFAULT_BLOCK_SIZE, on_progress=None):
    """Analiza pliku audio: zwraca (AudioInfo, lista wyników analizatorów)."""
    info = open_audio(path)
    results = run(
        read_blocks(path, block_size),
        analyzers,
        info.samplerate,
        info.channels,
        total_frames=info.frames,
        on_progress=on_progress,
    )
    return info, results
