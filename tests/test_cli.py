"""Testy analizy z wiersza poleceń (wymaganie WF8)."""

from audioscope import signals
from audioscope.cli import main


def make_file(tmp_path):
    path = tmp_path / "demo.wav"
    signals.write_wav(path, signals.demo_song(44100), 44100, subtype="PCM_16")
    return path


def test_cli_prints_all_measurements(tmp_path, capsys):
    assert main([str(make_file(tmp_path))]) == 0
    out = capsys.readouterr().out
    for text in ["Peak [dBFS]", "True peak [dBTP]", "Integrated:", "Max momentary:", "Korelacja L/R:", "Balans L/R:"]:
        assert text in out


def test_cli_spectrum_option(tmp_path, capsys):
    assert main([str(make_file(tmp_path)), "--widmo", "10"]) == 0
    assert "Hz" in capsys.readouterr().out


def test_cli_reports_bad_file(tmp_path, capsys):
    path = tmp_path / "zly.wav"
    path.write_bytes(b"to nie jest plik audio")
    assert main([str(path)]) == 1
    assert "Błąd:" in capsys.readouterr().err
