# AudioScope

Aplikacja desktopowa do analizy parametrów stereo i widmowych sygnału audio. Projekt powstaje w ramach pracy inżynierskiej na Politechnice Wrocławskiej (Wydział Informatyki i Telekomunikacji).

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

## Instalacja (Windows)

Wymagany Python 3.11 lub nowszy ([python.org](https://www.python.org/downloads/)).

```bat
cd audioscope
py -m venv .venv
.venv\Scripts\activate
pip install -e ".[dev]"
```

## Uruchomienie

Testy automatyczne:

```bat
pytest
```

Aplikacja z interfejsem: dwuklik na `uruchom_aplikacje.bat` (utwór demonstracyjny) albo przeciągnięcie pliku WAV/FLAC na ten plik. Zrzuty ekranu do pracy: `zrzuty_ekranu.bat`. Eksperymenty E5 i E6: `eksperymenty.bat`; E1, E3, E4, E5 i E7 (wymagają danych spoza repozytorium): `eksperymenty_weryfikacja.bat`.

Analiza pliku z wiersza poleceń:

```bat
python -m audioscope sciezka\do\pliku.wav
python -m audioscope sciezka\do\pliku.wav --widmo 30
```

## Struktura

```text
src/audioscope/                             kod aplikacji
tests/                                      testy automatyczne (pytest)
experiments/                                skrypty eksperymentów E1–E7 (E1: zestaw EBU, E4: porównanie z ffmpeg, E7: raport publikacji)
experiments/output/                         wyniki i dzienniki eksperymentów użyte w pracy
experiments/output_powtorzenie_2026-11-29/  powtórzenie pomiaru wydajności E5 (29.11.2026)
examples/                                   nagranie demonstracyjne (tworzone przy pierwszym uruchomieniu)
docs/rysunki/                               zrzuty ekranu okna aplikacji
```
