"""Odczyt pliku audio blokami, z walidacją.

Najpierw sprawdzane jest, czy plik da się otworzyć i jakie ma parametry
(częstotliwość próbkowania, liczba kanałów, długość). Potem plik jest czytany
blokami, zamiast ładowania całości do pamięci.
"""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import soundfile as sf

SUPPORTED_CHANNELS = (1, 2)
DEFAULT_BLOCK_SIZE = 65536


class AudioFileError(Exception):
    """Plik nie istnieje, jest uszkodzony albo ma nieobsługiwany format.

    Interfejs pokazuje użytkownikowi treść tego błędu, więc komunikaty
    piszemy zrozumiałym językiem, a nie kodami biblioteki.
    """


@dataclass(frozen=True)
class AudioInfo:
    """Metadane pliku: wszystko, co wiemy o nim przed analizą."""

    path: Path
    samplerate: int  # próbek na sekundę, np. 44100 lub 48000
    channels: int  # 1 = mono, 2 = stereo
    frames: int  # liczba próbek w jednym kanale
    format: str  # kontener, np. "WAV" albo "FLAC"
    subtype: str  # format próbek, np. "PCM_16", "PCM_24", "FLOAT"

    @property
    def duration_s(self):
        """Długość nagrania w sekundach."""
        return self.frames / self.samplerate


def open_audio(path):
    """Sprawdza plik i zwraca jego metadane (AudioInfo).

    Rzuca AudioFileError, gdy pliku nie ma, nie da się go odczytać,
    jest pusty albo ma więcej niż dwa kanały.
    """
    path = Path(path)
    if not path.is_file():
        raise AudioFileError(f"Nie znaleziono pliku: {path}")

    try:
        info = sf.info(str(path))
    except (RuntimeError, OSError) as exc:
        # soundfile zgłasza uszkodzony lub nieznany format jako RuntimeError
        raise AudioFileError(
            f"Nie udało się odczytać pliku {path.name}. "
            "Plik jest uszkodzony albo ma nieobsługiwany format."
        ) from exc

    if info.channels not in SUPPORTED_CHANNELS:
        raise AudioFileError(
            f"Plik {path.name} ma {info.channels} kanałów. "
            "Obsługiwane są tylko pliki mono i stereo."
        )
    if info.frames <= 0:
        raise AudioFileError(f"Plik {path.name} nie zawiera żadnych próbek.")
    if info.samplerate <= 0:
        raise AudioFileError(f"Plik {path.name} ma nieprawidłową częstotliwość próbkowania.")

    return AudioInfo(
        path=path,
        samplerate=int(info.samplerate),
        channels=int(info.channels),
        frames=int(info.frames),
        format=str(info.format),
        subtype=str(info.subtype),
    )


def read_segment(path, start_frame, n_frames):
    """Czyta krótki fragment pliku: n_frames próbek od próbki start_frame.

    Używa tego widmo, które potrzebuje tylko kilku tysięcy próbek z wybranego
    miejsca utworu. Fragment jest przycinany do długości pliku; wynik ma kształt
    (próbki, kanały).
    """
    info = open_audio(path)
    start = int(min(max(0, start_frame), info.frames))
    count = int(max(0, min(n_frames, info.frames - start)))
    data, _ = sf.read(str(path), start=start, frames=count, dtype="float64", always_2d=True)
    data = np.asarray(data)
    if not np.all(np.isfinite(data)):
        raise AudioFileError(f"Plik {info.path.name} zawiera niepoprawne próbki (NaN lub Inf).")
    return data


def read_blocks(path, block_size=DEFAULT_BLOCK_SIZE):
    """Czyta plik po kawałku i oddaje kolejne bloki próbek.

    Każdy blok to tablica (próbki, kanały) z wartościami od -1.0 do 1.0
    (format float64), niezależnie od tego, czy plik był 16-, 24- czy 32-bitowy.
    Ostatni blok może być krótszy. W pamięci jest naraz tylko jeden blok.

    Pliki 32-bit float mogą zawierać uszkodzone próbki (NaN lub nieskończoność),
    np. po błędzie w łańcuchu efektów. Takie wartości zepsułyby każdy pomiar,
    więc odczyt jest przerywany z czytelnym komunikatem.
    """
    if block_size <= 0:
        raise ValueError("Rozmiar bloku musi być dodatni.")
    info = open_audio(path)  # walidacja przed czytaniem
    for block in sf.blocks(str(path), blocksize=block_size, dtype="float64", always_2d=True):
        block = np.asarray(block)
        if not np.all(np.isfinite(block)):
            raise AudioFileError(
                f"Plik {info.path.name} zawiera niepoprawne próbki (NaN lub Inf)."
            )
        yield block
