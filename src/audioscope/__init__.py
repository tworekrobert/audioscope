"""AudioScope: analizator parametrów poziomu, głośności, widma i stereo sygnału audio.

Układ pakietu:

- units      przeliczanie amplitudy na decybele (dBFS)
- signals    generator sygnałów wzorcowych do testów (sinus, szumy, cisza)
- io         odczyt pliku audio kawałek po kawałku, z walidacją
- kweight    filtr K (ważenie częstotliwościowe) z normy ITU-R BS.1770
- engine     silnik blokowy: przepuszcza plik przez wszystkie analizatory
- analyzers  analizatory: poziom, głośność (LUFS), true peak, stereo, przegląd przebiegu
- spectrum   widmo FFT w wybranym miejscu nagrania
- report     pełna analiza i tekst panelu wyników
- publication raport gotowości do publikacji (Spotify, YouTube, Apple Music)
- cli        uruchamianie analizy z wiersza poleceń
- gui        interfejs graficzny (PySide6 + PyQtGraph)
"""

__version__ = "1.1.0"
