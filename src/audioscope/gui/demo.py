"""Tworzy plik demonstracyjny examples/demo.wav (jeśli go nie ma) i zwraca jego ścieżkę."""

import sys
from pathlib import Path

from .. import signals

DEMO_PATH = Path(__file__).resolve().parents[3] / "examples" / "demo.wav"


def ensure_demo(path=DEMO_PATH):
    path = Path(path)
    if not path.is_file():
        path.parent.mkdir(parents=True, exist_ok=True)
        signals.write_wav(path, signals.demo_song(44100), 44100, subtype="PCM_24")
    return path


if __name__ == "__main__":
    print(ensure_demo())
    sys.exit(0)
