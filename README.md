# AudioScope

Aplikacja desktopowa do analizy parametrów stereo i widmowych sygnału audio. Projekt powstał w ramach pracy inżynierskiej „Projekt i implementacja aplikacji desktopowej do analizy parametrów stereo i widmowych sygnału audio” na Politechnice Wrocławskiej (Wydział Informatyki i Telekomunikacji, 2026). Repozytorium zawiera kod aplikacji, testy automatyczne, skrypty eksperymentów E1–E7 z rozdziału 5 pracy wraz z wynikami oraz zrzuty ekranu.

Celem jest narzędzie pomiarowe, którego wyniki są zdefiniowane normami (ITU-R BS.1770, EBU R 128) i zweryfikowane testami, a które na ich podstawie sprawdza, czy master jest gotowy do publikacji w serwisach streamingowych (Spotify, YouTube, Apple Music).

## Stan projektu (wersja 1.1)

| Moduł | Stan |
| --- | --- |
| Generator sygnałów testowych (`signals`) | gotowy |
| Odczyt plików WAV/FLAC z walidacją (`io`) | gotowy |
| Silnik blokowy (`engine`) | gotowy |
| Poziom: peak, RMS, crest factor, przebieg w czasie (`analyzers/level`) | gotowy |
| Filtr K dla 44,1 / 48 / 96 kHz (`kweight`) | gotowy |
| Głośność LUFS momentary, short-term, integrated (`analyzers/loudness`) | gotowy; zgodny z ffmpeg do 0,01 LU |
| Widmo FFT w wybranym miejscu, okno Hann, uśrednianie (`spectrum`) | gotowy; ustawienia uzasadnione eksperymentem E6 |
| True peak według BS.1770, aneks 2 (`analyzers/truepeak`) | gotowy; testy EBU 15–23 w tolerancji, porównany z ffmpeg |
| Raport gotowości do publikacji (`publication`) | gotowy; Spotify (oficjalne zalecenia), YouTube i Apple Music (wartości orientacyjne) |
| Stereo: korelacja L/R i balans, całość i w czasie (`analyzers/stereo`) | gotowy |
| Przegląd przebiegu min/max do rysowania (`analyzers/overview`) | gotowy |
| Interfejs graficzny PySide6 + PyQtGraph (`gui`) | gotowy; sprawdzony na Windows 11 |

## Instalacja

Wymagany Python 3.11 lub nowszy ([python.org](https://www.python.org/downloads/)). Aplikacja była uruchamiana i mierzona na Windows 11; obliczenia i testy bez interfejsu sprawdzono także na Linuksie.

Windows:

```bat
git clone https://github.com/tworekrobert/audioscope.git
cd audioscope
py -m venv .venv
.venv\Scripts\activate
pip install -e ".[dev]"
```

Linux / macOS:

```sh
git clone https://github.com/tworekrobert/audioscope.git
cd audioscope
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
```

## Uruchomienie

Testy automatyczne (166 testów; 4 testy interfejsu wymagają środowiska graficznego):

```bat
pytest
```

Aplikacja z interfejsem:

```bat
python -m audioscope.gui sciezka\do\pliku.wav
python -m audioscope.gui.demo
```

Bez ścieżki okno otwiera się puste, a plik wybiera się przyciskiem „Otwórz plik...”. Drugie polecenie tworzy 40-sekundowe nagranie demonstracyjne `examples/demo.wav` (syntetyczne, z celowo dodanym fragmentem w przeciwfazie) i wypisuje jego ścieżkę. Na Windowsie dwuklik na `uruchom_aplikacje.bat` otwiera aplikację od razu z tym nagraniem, a przeciągnięcie pliku WAV/FLAC na ten plik otwiera wskazany plik.

Analiza pliku z wiersza poleceń:

```bat
python -m audioscope sciezka\do\pliku.wav
python -m audioscope sciezka\do\pliku.wav --widmo 30
```

Pliki .bat (Windows) uruchamiają gotowe zestawy poleceń w środowisku `.venv`: `uruchom_testy.bat` (przygotowanie środowiska i testy), `uruchom_aplikacje.bat`, `zrzuty_ekranu.bat` (rysunki z `docs/rysunki`), `lufs_demo.bat` (pomiar głośności krok po kroku, `experiments/lufs_krok_po_kroku.py`), `eksperymenty.bat` (E5, E6) i `eksperymenty_weryfikacja.bat` (E1, E3, E4, E5, E7 na danych z jednego folderu).

## Eksperymenty

Numeracja jak w rozdziale 5 pracy. Wyniki użyte w pracy są w `experiments/output/`.

| Nr | Eksperyment | Polecenie | Dane wejściowe |
| --- | --- | --- | --- |
| E1 | zgodność z EBU Tech 3341 | `python experiments/e1_zestaw_ebu.py FOLDER` | EBU Loudness Test Set v05 (pliki do EBU Tech 3341), do pobrania ze strony EBU; warunki udostępnienia pozwalają na użycie tylko do testów technicznych, dlatego plików nie ma w repozytorium |
| E2 | sygnały wzorcowe | `pytest` | sygnały generowane przez moduł `signals` |
| E3 | niezależność od podziału na bloki | `python experiments/e3_niezaleznosc_blokow.py` | nagranie demonstracyjne, tworzone automatycznie |
| E4 | porównanie z FFmpeg | `python experiments/e4_porownanie_ffmpeg.py --syntetyczne FOLDER` lub `... FOLDER_Z_WAV` | program `ffmpeg` w PATH; sygnały syntetyczne tworzy skrypt w podanym folderze; utwory i ślady autora (U1–U8) nie są publiczne |
| E5 | wydajność | `python experiments/e5_wydajnosc.py [FOLDER]` | nagrania testowe 1–60 min tworzone przez skrypt (domyślnie w folderze tymczasowym) |
| E6 | parametry analizy widmowej | `python experiments/e6_ustawienia_widma.py` | sinusy generowane przez skrypt |
| E7 | raport dla utworów autora | `python experiments/e7_raport_publikacji.py FOLDER` | utwory autora (U1–U8), niepubliczne; wyniki w `experiments/output/e7_wyniki.csv` |

E1, E3, E5 i E6 można więc w pełni powtórzyć (E1 po pobraniu zestawu EBU), E4 na sygnałach syntetycznych, a E4 dla utworów i E7 tylko na własnych nagraniach.

## Struktura

```text
src/audioscope/                             kod aplikacji
tests/                                      testy automatyczne (pytest)
experiments/                                skrypty eksperymentów E1–E7 (E1: zestaw EBU, E4: porównanie z ffmpeg, E7: raport publikacji)
experiments/output/                         wyniki i dzienniki eksperymentów użyte w pracy
experiments/output_powtorzenie_2026-11-29/  powtórzenie pomiaru wydajności E5 (29.11.2026)
examples/                                   nagranie demonstracyjne (tworzone przez audioscope.gui.demo, poza repozytorium)
docs/rysunki/                               zrzuty ekranu okna aplikacji
```
