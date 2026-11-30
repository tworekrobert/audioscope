"""Uruchamianie analizy z wiersza poleceń.

Użycie:
    python -m audioscope sciezka/do/pliku.wav
    python -m audioscope sciezka/do/pliku.wav --widmo 30
        (dodatkowo 5 najmocniejszych częstotliwości w okolicy 30. sekundy)
"""

import argparse
import math
import sys

import numpy as np

from .analyzers import LevelAnalyzer, LoudnessAnalyzer, StereoAnalyzer, TruePeakAnalyzer
from .engine import analyze_file
from .io import AudioFileError
from .spectrum import spectrum_of_file

CHANNEL_NAMES = {1: ["Mono"], 2: ["L", "R"]}


def _fmt_db(value):
    if math.isnan(value):
        return "     -"
    if math.isinf(value):
        return "  -inf" if value < 0 else "  +inf"
    return f"{value:6.2f}"


def _strongest_peaks(result, count=5):
    """Najmocniejsze lokalne szczyty widma (częstotliwość, dBFS)."""
    db = result.combined_dbfs
    is_peak = (db[1:-1] > db[:-2]) & (db[1:-1] >= db[2:])
    idx = np.where(is_peak)[0] + 1
    idx = idx[np.argsort(db[idx])[::-1][:count]]
    return [(result.freqs_hz[i], db[i]) for i in sorted(idx)]


def main(argv=None):
    parser = argparse.ArgumentParser(prog="audioscope", description="Analiza pliku audio")
    parser.add_argument("path", help="plik WAV lub FLAC")
    parser.add_argument("--widmo", type=float, metavar="SEKUNDA",
                        help="pokaż najmocniejsze częstotliwości w tym miejscu utworu")
    args = parser.parse_args(argv)

    try:
        info, (level, loudness, stereo, true_peak) = analyze_file(
            args.path, [LevelAnalyzer(), LoudnessAnalyzer(), StereoAnalyzer(), TruePeakAnalyzer()]
        )
        spectrum = spectrum_of_file(args.path, args.widmo) if args.widmo is not None else None
    except AudioFileError as exc:
        print(f"Błąd: {exc}", file=sys.stderr)
        return 1

    print(f"Plik:      {info.path.name}")
    print(f"Format:    {info.format}, {info.subtype}")
    print(f"Próbkow.:  {info.samplerate} Hz, kanały: {info.channels}")
    print(f"Długość:   {info.duration_s:.2f} s")
    print()
    print("Kanał   Peak [dBFS]   True peak [dBTP]   RMS [dBFS]   Crest [dB]")
    names = CHANNEL_NAMES.get(info.channels, [str(i) for i in range(info.channels)])
    for i, name in enumerate(names):
        print(
            f"{name:<6}  {_fmt_db(level.peak_dbfs[i]):>11}   {_fmt_db(true_peak.true_peak_dbtp[i]):>16}   "
            f"{_fmt_db(level.rms_dbfs[i]):>10}   {_fmt_db(level.crest_db[i]):>10}"
        )
    print()
    print("Głośność (ITU-R BS.1770 / EBU R 128)")
    print(f"Integrated:          {_fmt_db(loudness.integrated_lufs)} LUFS")
    print(f"Max momentary:       {_fmt_db(loudness.max_momentary_lufs)} LUFS")
    print(f"Max short-term:      {_fmt_db(loudness.max_short_term_lufs)} LUFS")
    print()
    if stereo.is_stereo:
        print("Stereo")
        print(f"Korelacja L/R:       {_fmt_db(stereo.correlation)}   (+1 mono, 0 szeroko, -1 przeciwfaza)")
        print(f"Najniższa w czasie:  {_fmt_db(np.nanmin(stereo.correlation_series) if np.any(~np.isnan(stereo.correlation_series)) else math.nan)}")
        print(f"Balans L/R:          {_fmt_db(stereo.balance_db)} dB  (plus = głośniej po lewej)")
    else:
        print("Stereo: plik mono, brak pomiarów stereo")

    if spectrum is not None:
        print()
        print(f"Widmo w okolicy {args.widmo:.1f} s (ramka {spectrum.fft_size}, okno {spectrum.window}, "
              f"{spectrum.resolution_hz:.1f} Hz na prążek)")
        for freq, db in _strongest_peaks(spectrum):
            print(f"  {freq:8.1f} Hz   {db:7.2f} dBFS")

    return 0


if __name__ == "__main__":
    sys.exit(main())
