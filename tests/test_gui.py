"""Test "dymny" interfejsu: czy okno się tworzy i pokazuje poprawne wyniki.

Uruchamia się bez wyświetlania okna (tryb offscreen). Jeśli biblioteki
okienkowe nie są zainstalowane, test jest pomijany.
"""

import os
import time

import numpy as np
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
pytest.importorskip("PySide6")
pytest.importorskip("pyqtgraph")

from PySide6.QtWidgets import QApplication, QMessageBox  # noqa: E402

from audioscope import signals  # noqa: E402
from audioscope.report import analyze  # noqa: E402

FS = 44100


@pytest.fixture(scope="module")
def app():
    return QApplication.instance() or QApplication([])


@pytest.fixture
def demo_file(tmp_path):
    path = tmp_path / "demo.wav"
    signals.write_wav(path, signals.demo_song(FS), FS, subtype="FLOAT")
    return path


def wait_until(app, condition, timeout_s=30):
    start = time.time()
    while not condition() and time.time() - start < timeout_s:
        app.processEvents()
        time.sleep(0.02)
    return condition()


def test_window_shows_results(app, demo_file):
    from audioscope.gui.main_window import MainWindow

    window = MainWindow()
    window.show_report(analyze(demo_file))
    texts = window.metric_texts()
    assert texts["Plik"] == "demo.wav"
    assert texts["Głośność zintegrowana"].endswith("LUFS")
    assert window.spectrum_result is not None

    # Raport gotowości: w demo jest 4 s w przeciwfazie (30-34 s)
    rows = window.report_texts()
    mono = [r for r in rows if r[1] == "Mono" and r[0] == "UWAGA"]
    assert len(mono) == 1 and "0:30.0" in mono[0][2]
    assert "uwag" in window.tabs.tabText(0)
    assert rows[0][0] == "UWAGA"  # uwagi na początku listy

    # Klik w 10. sekundzie (bit): w widmie powinna dominować stopa 55 Hz
    window.set_position(10.0)
    spectrum = window.spectrum_result
    loudest = spectrum.freqs_hz[np.argmax(spectrum.combined_dbfs)]
    assert 40 < loudest < 70
    window.close()


def test_screenshots_are_saved(app, demo_file, tmp_path):
    from audioscope.gui.main_window import MainWindow

    window = MainWindow()
    window.show_report(analyze(demo_file))
    saved = window.save_screenshots(tmp_path / "rysunki")
    assert len(saved) == 4 and all(p.stat().st_size > 1000 for p in saved)
    window.close()


def test_analysis_runs_in_background(app, demo_file):
    from audioscope.gui.main_window import MainWindow

    window = MainWindow()
    window.load(str(demo_file))
    assert wait_until(app, lambda: window.report is not None and not window.is_busy)
    assert window.report.info.channels == 2
    window.close()


def test_bad_file_shows_message(app, tmp_path, monkeypatch):
    from audioscope.gui.main_window import MainWindow

    messages = []
    monkeypatch.setattr(QMessageBox, "warning", lambda *args: messages.append(args[2]))
    bad = tmp_path / "zepsuty.wav"
    bad.write_bytes(b"to nie jest audio" * 100)
    window = MainWindow()
    window.load(str(bad))
    assert wait_until(app, lambda: bool(messages) and not window.is_busy)
    assert "zepsuty.wav" in messages[0]
    window.close()
