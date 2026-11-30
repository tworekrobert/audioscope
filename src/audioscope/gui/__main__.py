"""Uruchomienie interfejsu.

    python -m audioscope.gui [plik.wav]
    python -m audioscope.gui plik.wav --zrzuty FOLDER
        (analizuje plik, zapisuje zrzuty okna z każdą zakładką i kończy;
         przydatne do rysunków w pracy)
"""

import argparse
import sys

from PySide6.QtCore import QTimer
from PySide6.QtWidgets import QApplication

from .main_window import MainWindow


def main(argv=None):
    argv = sys.argv if argv is None else argv
    parser = argparse.ArgumentParser(prog="audioscope.gui")
    parser.add_argument("path", nargs="?", help="plik WAV lub FLAC do otwarcia")
    parser.add_argument("--zrzuty", metavar="FOLDER", help="zapisz zrzuty okna i zakończ")
    args = parser.parse_args(argv[1:])

    app = QApplication.instance() or QApplication(argv[:1])
    window = MainWindow()
    window.show()
    if args.path:
        window.load(args.path)

    if args.zrzuty:
        def try_save():
            if window.report is not None and not window.is_busy:
                for path in window.save_screenshots(args.zrzuty):
                    print(path)
                app.quit()
            else:
                QTimer.singleShot(200, try_save)

        QTimer.singleShot(500, try_save)
    return app.exec()


if __name__ == "__main__":
    sys.exit(main())
