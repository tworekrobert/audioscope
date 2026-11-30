"""Główne okno aplikacji.

Układ okna:

  - u góry przebieg całego utworu; kliknięcie ustawia żółty znacznik,
    a widmo jest liczone dla tego miejsca,
  - pod nim zakładki: raport gotowości do publikacji (pierwsza) i wykresy
    w czasie: głośność LUFS, poziom, stereo,
  - na dole widmo w miejscu znacznika,
  - po prawej panel z wynikami liczbowymi.

Analiza pliku działa w osobnym wątku, żeby okno nie blokowało się przy długich
plikach.
"""

from pathlib import Path

import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import QObject, Qt, QThread, Signal, Slot
from PySide6.QtGui import QBrush, QColor
from PySide6.QtWidgets import (
    QAbstractItemView, QComboBox, QFileDialog, QFormLayout, QGroupBox, QHBoxLayout,
    QHeaderView, QLabel, QMainWindow, QMessageBox, QProgressBar, QPushButton, QSpinBox,
    QSplitter, QTableWidget, QTableWidgetItem, QTabWidget, QVBoxLayout, QWidget,
)

from ..io import AudioFileError
from ..publication import INFO, OK, WARNING, readiness_report
from ..report import analyze, fmt, summary_rows
from ..spectrum import DEFAULT_AVERAGES, DEFAULT_FFT_SIZE, DEFAULT_WINDOW, WINDOWS, spectrum_of_file

CHANNEL_COLORS = [(70, 150, 255), (255, 140, 50)]  # L niebieski, R pomarańczowy
CHANNEL_NAMES = {1: ["Mono"], 2: ["L", "R"]}
FFT_SIZES = [1024, 2048, 4096, 8192, 16384]
STATUS_COLORS = {OK: (60, 170, 90), WARNING: (230, 140, 30), INFO: (130, 130, 130)}


def finite(values):
    """-inf (cisza) i NaN zamieniamy na przerwę w wykresie."""
    v = np.asarray(values, dtype=np.float64)
    return np.where(np.isfinite(v), v, np.nan)


def warnings_text(count):
    """1 uwaga, 2-4 uwagi, 5 uwag, 22 uwagi (odmiana jak w języku polskim)."""
    if count == 1:
        return "1 uwaga"
    if count % 10 in (2, 3, 4) and count % 100 not in (12, 13, 14):
        return f"{count} uwagi"
    return f"{count} uwag"


class AnalysisWorker(QObject):
    """Analiza pliku w osobnym wątku. Wynik wraca sygnałem do okna."""

    progress = Signal(float)
    finished = Signal(object)
    failed = Signal(str)

    def __init__(self, path):
        super().__init__()
        self.path = path

    @Slot()
    def run(self):
        try:
            report = analyze(self.path, on_progress=self.progress.emit)
        except AudioFileError as exc:
            self.failed.emit(str(exc))
            return
        except Exception as exc:  # nieoczekiwany błąd: pokazujemy, zamiast zamykać program
            self.failed.emit(f"Nieoczekiwany błąd podczas analizy: {exc}")
            return
        self.finished.emit(report)


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("AudioScope")
        self.resize(1400, 900)
        self.setAcceptDrops(True)  # można przeciągnąć plik z Eksploratora
        pg.setConfigOptions(antialias=True)

        self.report = None
        self.path = None
        self.spectrum_result = None
        self._thread = None
        self._worker = None
        self._wave_items = []

        # --- Pasek u góry: otwieranie pliku i postęp ---
        self.open_button = QPushButton("Otwórz plik…")
        self.open_button.clicked.connect(self.open_dialog)
        self.file_label = QLabel("Otwórz plik WAV lub FLAC albo przeciągnij go na okno.")
        self.progress = QProgressBar()
        self.progress.setRange(0, 1000)
        self.progress.setMaximumWidth(300)
        self.progress.hide()
        top = QHBoxLayout()
        top.addWidget(self.open_button)
        top.addWidget(self.file_label, 1)
        top.addWidget(self.progress)

        # --- Waveform całego utworu ---
        self.wave_plot = self._make_plot("Amplituda", "")
        self.wave_plot.setYRange(-1.05, 1.05)
        self.wave_plot.setDownsampling(auto=True, mode="peak")
        self.wave_plot.setClipToView(True)
        self.cursor = pg.InfiniteLine(angle=90, movable=True, pen=pg.mkPen((240, 210, 40), width=2))
        self.cursor.hide()
        self.wave_plot.addItem(self.cursor)
        self.cursor.sigPositionChangeFinished.connect(self._on_cursor_moved)
        self.wave_plot.scene().sigMouseClicked.connect(self._on_wave_clicked)

        # --- Zakładki z przebiegami w czasie ---
        self.loud_plot = self._make_plot("Głośność", "LUFS")
        self.loud_plot.addLegend(offset=(10, 10))
        self.level_plot = self._make_plot("Poziom", "dBFS")
        self.level_plot.addLegend(offset=(10, 10))
        self.corr_plot = self._make_plot("Korelacja L/R", "")
        self.corr_plot.setYRange(-1.05, 1.05)
        self.balance_plot = self._make_plot("Balans L/R", "dB")
        for plot in (self.loud_plot, self.level_plot, self.corr_plot, self.balance_plot):
            plot.setXLink(self.wave_plot)  # przewijanie i zoom razem z waveformem
        stereo_tab = QWidget()
        stereo_layout = QVBoxLayout(stereo_tab)
        stereo_layout.setContentsMargins(0, 0, 0, 0)
        stereo_layout.addWidget(self.corr_plot)
        stereo_layout.addWidget(self.balance_plot)
        self.report_table = QTableWidget(0, 3)
        self.report_table.setHorizontalHeaderLabels(["Status", "Obszar", "Opis"])
        self.report_table.verticalHeader().hide()
        self.report_table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.report_table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.report_table.setWordWrap(True)
        header = self.report_table.horizontalHeader()
        header.setSectionResizeMode(0, QHeaderView.ResizeMode.ResizeToContents)
        header.setSectionResizeMode(1, QHeaderView.ResizeMode.ResizeToContents)
        header.setSectionResizeMode(2, QHeaderView.ResizeMode.Stretch)
        self.report_items = []
        self.tabs = QTabWidget()
        self.tabs.addTab(self.report_table, "Gotowość do publikacji")
        self.tabs.addTab(self.loud_plot, "Głośność (LUFS)")
        self.tabs.addTab(self.level_plot, "Poziom (peak, RMS)")
        self.tabs.addTab(stereo_tab, "Stereo")

        # --- Widmo w miejscu znacznika ---
        self.spec_plot = pg.PlotWidget()
        self.spec_plot.showGrid(x=True, y=True, alpha=0.3)
        self.spec_plot.setLogMode(x=True, y=False)
        self.spec_plot.setLabel("bottom", "Częstotliwość [Hz]")
        # Opisy osi częstotliwości: 20, 50, 100 ... 20k
        self.spec_plot.getAxis("bottom").setTicks([[
            (np.log10(f), label) for f, label in [
                (20, "20"), (50, "50"), (100, "100"), (200, "200"), (500, "500"),
                (1000, "1k"), (2000, "2k"), (5000, "5k"), (10000, "10k"), (20000, "20k"),
            ]
        ]])
        self.spec_plot.setLabel("left", "Amplituda", "dBFS")
        self.spec_plot.setYRange(-120, 0)
        self.spec_plot.addLegend(offset=(10, 10))
        self.spec_title = QLabel("Widmo: kliknij na waveformie, żeby wybrać miejsce.")
        self.fft_combo = QComboBox()
        self.fft_combo.addItems([str(n) for n in FFT_SIZES])
        self.fft_combo.setCurrentText(str(DEFAULT_FFT_SIZE))
        self.window_combo = QComboBox()
        self.window_combo.addItems(list(WINDOWS))
        self.window_combo.setCurrentText(DEFAULT_WINDOW)
        self.avg_spin = QSpinBox()
        self.avg_spin.setRange(1, 32)
        self.avg_spin.setValue(DEFAULT_AVERAGES)
        for widget in (self.fft_combo, self.window_combo):
            widget.currentTextChanged.connect(self.update_spectrum)
        self.avg_spin.valueChanged.connect(self.update_spectrum)
        controls = QHBoxLayout()
        controls.addWidget(self.spec_title, 1)
        controls.addWidget(QLabel("Ramka:"))
        controls.addWidget(self.fft_combo)
        controls.addWidget(QLabel("Okno:"))
        controls.addWidget(self.window_combo)
        controls.addWidget(QLabel("Uśrednianie:"))
        controls.addWidget(self.avg_spin)
        spectrum_box = QWidget()
        spectrum_layout = QVBoxLayout(spectrum_box)
        spectrum_layout.setContentsMargins(0, 0, 0, 0)
        spectrum_layout.addLayout(controls)
        spectrum_layout.addWidget(self.spec_plot)

        # --- Panel wyników po prawej ---
        self.metrics_form = QFormLayout()
        metrics_box = QGroupBox("Wyniki")
        metrics_box.setLayout(self.metrics_form)
        metrics_box.setMinimumWidth(320)

        # --- Złożenie okna ---
        plots = QSplitter(Qt.Orientation.Vertical)
        plots.addWidget(self.wave_plot)
        plots.addWidget(self.tabs)
        plots.addWidget(spectrum_box)
        plots.setSizes([220, 330, 250])
        main = QSplitter(Qt.Orientation.Horizontal)
        main.addWidget(plots)
        main.addWidget(metrics_box)
        main.setSizes([1050, 350])
        central = QWidget()
        layout = QVBoxLayout(central)
        layout.addLayout(top)
        layout.addWidget(main, 1)
        self.setCentralWidget(central)

    @staticmethod
    def _make_plot(left_label, left_unit):
        plot = pg.PlotWidget()
        plot.showGrid(x=True, y=True, alpha=0.3)
        plot.setLabel("bottom", "Czas", "s")
        plot.setLabel("left", left_label, left_unit)
        return plot

    # ------------------------------------------------------------------
    # Otwieranie pliku i analiza w tle
    # ------------------------------------------------------------------

    def open_dialog(self):
        path, _ = QFileDialog.getOpenFileName(
            self, "Otwórz plik audio", "", "Pliki audio (*.wav *.flac);;Wszystkie pliki (*)"
        )
        if path:
            self.load(path)

    def dragEnterEvent(self, event):
        if event.mimeData().hasUrls():
            event.acceptProposedAction()

    def dropEvent(self, event):
        urls = event.mimeData().urls()
        if urls:
            self.load(urls[0].toLocalFile())

    def load(self, path):
        """Uruchamia analizę pliku w osobnym wątku."""
        if self._thread is not None:
            return  # poprzednia analiza jeszcze trwa
        self.file_label.setText(f"Analiza: {Path(path).name}…")
        self.progress.setValue(0)
        self.progress.show()
        self.open_button.setEnabled(False)

        self._thread = QThread(self)
        self._worker = AnalysisWorker(path)
        self._worker.moveToThread(self._thread)
        self._thread.started.connect(self._worker.run)
        self._worker.progress.connect(self._on_progress)
        self._worker.finished.connect(self._on_finished)
        self._worker.failed.connect(self._on_failed)
        self._worker.finished.connect(self._thread.quit)
        self._worker.failed.connect(self._thread.quit)
        self._thread.finished.connect(self._on_thread_done)
        self._thread.start()

    @Slot(float)
    def _on_progress(self, fraction):
        self.progress.setValue(int(fraction * 1000))

    @Slot(object)
    def _on_finished(self, report):
        self.show_report(report)

    @Slot(str)
    def _on_failed(self, message):
        self.file_label.setText("Nie udało się otworzyć pliku.")
        QMessageBox.warning(self, "Nie udało się otworzyć pliku", message)

    @Slot()
    def _on_thread_done(self):
        self.progress.hide()
        self.open_button.setEnabled(True)
        self._worker.deleteLater()
        self._thread.deleteLater()
        self._worker = None
        self._thread = None

    @property
    def is_busy(self):
        return self._thread is not None

    # ------------------------------------------------------------------
    # Wyświetlanie wyników
    # ------------------------------------------------------------------

    def show_report(self, report):
        """Pokazuje wyniki gotowej analizy (wołane po zakończeniu wątku i w testach)."""
        self.report = report
        self.path = report.info.path
        self.file_label.setText(str(self.path))
        self._show_waveform(report)
        self._show_time_series(report)
        self._show_metrics(report)
        self._show_readiness(report)

        # Znacznik startowo w najgłośniejszym miejscu utworu
        loud = report.loudness
        start = 0.0
        if len(loud.momentary_lufs) and np.any(np.isfinite(loud.momentary_lufs)):
            start = float(loud.momentary_times_s[int(np.nanargmax(finite(loud.momentary_lufs)))]) - 0.2
        self.cursor.setBounds((0, report.info.duration_s))
        self.cursor.show()
        self.set_position(max(0.0, start))
        self.wave_plot.setXRange(0, report.info.duration_s, padding=0.01)

    def _show_waveform(self, report):
        for item in self._wave_items:
            self.wave_plot.removeItem(item)
        self._wave_items = []
        ov = report.overview
        for ch in range(ov.minimum.shape[1]):
            color = CHANNEL_COLORS[ch % 2]
            upper = pg.PlotDataItem(ov.times_s, ov.maximum[:, ch], pen=pg.mkPen(color))
            lower = pg.PlotDataItem(ov.times_s, ov.minimum[:, ch], pen=pg.mkPen(color))
            fill = pg.FillBetweenItem(upper, lower, brush=pg.mkBrush(*color, 90))
            for item in (fill, upper, lower):
                self.wave_plot.addItem(item)
                self._wave_items.append(item)

    def _show_time_series(self, report):
        names = CHANNEL_NAMES.get(report.info.channels, ["?"] * report.info.channels)
        loud = report.loudness
        self.loud_plot.clear()
        self.loud_plot.plot(loud.momentary_times_s, finite(loud.momentary_lufs), connect="finite",
                            pen=pg.mkPen((120, 200, 255)), name="Momentary (400 ms)")
        self.loud_plot.plot(loud.short_term_times_s, finite(loud.short_term_lufs), connect="finite",
                            pen=pg.mkPen((255, 200, 60), width=2), name="Short-term (3 s)")
        if np.isfinite(loud.integrated_lufs):
            self.loud_plot.addItem(pg.InfiniteLine(
                pos=loud.integrated_lufs, angle=0, pen=pg.mkPen((255, 90, 90), style=Qt.PenStyle.DashLine),
                label=f"Integrated {loud.integrated_lufs:.1f} LUFS", labelOpts={"position": 0.9},
            ))

        level = report.level
        self.level_plot.clear()
        for ch, name in enumerate(names):
            color = CHANNEL_COLORS[ch % 2]
            self.level_plot.plot(level.times_s, finite(level.peak_series_dbfs[:, ch]), connect="finite",
                                 pen=pg.mkPen(color), name=f"Peak {name}")
            self.level_plot.plot(level.times_s, finite(level.rms_series_dbfs[:, ch]), connect="finite",
                                 pen=pg.mkPen(color, style=Qt.PenStyle.DashLine), name=f"RMS {name}")

        stereo = report.stereo
        self.corr_plot.clear()
        self.balance_plot.clear()
        if stereo.is_stereo:
            self.corr_plot.plot(stereo.times_s, finite(stereo.correlation_series), connect="finite",
                                pen=pg.mkPen((120, 220, 120), width=2))
            self.corr_plot.addItem(pg.InfiniteLine(pos=0, angle=0, pen=pg.mkPen((150, 150, 150))))
            self.balance_plot.plot(stereo.times_s, finite(stereo.balance_series_db), connect="finite",
                                   pen=pg.mkPen((200, 160, 255), width=2))
            self.balance_plot.addItem(pg.InfiniteLine(pos=0, angle=0, pen=pg.mkPen((150, 150, 150))))

    def _show_metrics(self, report):
        while self.metrics_form.rowCount():
            self.metrics_form.removeRow(0)
        for name, value in summary_rows(report):
            label = QLabel(value)
            label.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
            self.metrics_form.addRow(QLabel(name + ":"), label)

    def _show_readiness(self, report):
        # Najpierw uwagi, potem to, co w porządku, na końcu informacje:
        # użytkownik najpierw widzi, co wymaga poprawy przed publikacją
        order = {WARNING: 0, OK: 1, INFO: 2}
        self.report_items = sorted(readiness_report(report), key=lambda item: order[item.status])
        self.report_table.setRowCount(len(self.report_items))
        for row, item in enumerate(self.report_items):
            status = QTableWidgetItem(item.status)
            status.setForeground(QBrush(QColor(*STATUS_COLORS[item.status])))
            font = status.font()
            font.setBold(True)
            status.setFont(font)
            cells = [status, QTableWidgetItem(item.category), QTableWidgetItem(item.message)]
            for column, cell in enumerate(cells):
                self.report_table.setItem(row, column, cell)
        self.report_table.resizeRowsToContents()
        warnings = sum(item.status == WARNING for item in self.report_items)
        label = "Gotowość do publikacji"
        self.tabs.setTabText(0, f"{label} ({warnings_text(warnings)})" if warnings else f"{label} (OK)")

    def report_texts(self):
        """Pozycje raportu jako lista (status, obszar, opis) - używane w testach."""
        return [tuple(self.report_table.item(r, c).text() for c in range(3))
                for r in range(self.report_table.rowCount())]

    def save_screenshots(self, folder):
        """Zapisuje zrzuty okna z każdą zakładką (rysunki do pracy)."""
        from PySide6.QtWidgets import QApplication

        folder = Path(folder)
        folder.mkdir(parents=True, exist_ok=True)
        names = ["okno_publikacja.png", "okno_glosnosc.png", "okno_poziom.png", "okno_stereo.png"]
        saved = []
        for index, name in enumerate(names):
            self.tabs.setCurrentIndex(index)
            QApplication.processEvents()
            path = folder / name
            self.grab().save(str(path))
            saved.append(path)
        self.tabs.setCurrentIndex(0)
        return saved

    def metric_texts(self):
        """Zawartość panelu wyników jako słownik (używane w testach)."""
        texts = {}
        for row in range(self.metrics_form.rowCount()):
            name = self.metrics_form.itemAt(row, QFormLayout.ItemRole.LabelRole).widget().text().rstrip(":")
            value = self.metrics_form.itemAt(row, QFormLayout.ItemRole.FieldRole).widget().text()
            texts[name] = value
        return texts

    # ------------------------------------------------------------------
    # Znacznik i widmo
    # ------------------------------------------------------------------

    def _on_wave_clicked(self, event):
        if self.report is None or event.button() != Qt.MouseButton.LeftButton:
            return
        view = self.wave_plot.getPlotItem().vb
        if not view.sceneBoundingRect().contains(event.scenePos()):
            return
        self.set_position(view.mapSceneToView(event.scenePos()).x())

    def _on_cursor_moved(self):
        self.update_spectrum()

    def set_position(self, seconds):
        """Ustawia znacznik w danej chwili utworu i przelicza widmo."""
        if self.report is None:
            return
        seconds = min(max(0.0, float(seconds)), self.report.info.duration_s)
        self.cursor.setValue(seconds)
        self.update_spectrum()

    def update_spectrum(self, *_):
        if self.path is None:
            return
        position = float(self.cursor.value())
        try:
            result = spectrum_of_file(
                self.path, position,
                fft_size=int(self.fft_combo.currentText()),
                window=self.window_combo.currentText(),
                averages=self.avg_spin.value(),
            )
        except (AudioFileError, ValueError) as exc:
            self.spec_title.setText(f"Widmo niedostępne: {exc}")
            return
        self.spectrum_result = result
        freqs = result.freqs_hz[1:]  # pomijamy 0 Hz (oś logarytmiczna)
        names = CHANNEL_NAMES.get(result.amplitude.shape[1], ["?"] * result.amplitude.shape[1])
        self.spec_plot.clear()
        for ch, name in enumerate(names):
            self.spec_plot.plot(freqs, result.amplitude_dbfs[1:, ch],
                                pen=pg.mkPen(CHANNEL_COLORS[ch % 2]), name=name)
        self.spec_plot.setXRange(np.log10(20), np.log10(result.samplerate / 2), padding=0)
        self.spec_title.setText(
            f"Widmo w {fmt(position, 's')} (okno {result.window}, "
            f"{result.resolution_hz:.1f} Hz na prążek, uśrednione ramki: {result.averages})"
        )
