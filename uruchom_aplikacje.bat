@echo off
setlocal
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
  echo Najpierw uruchom uruchom_testy.bat, zeby przygotowac srodowisko.
  pause
  exit /b 1
)
".venv\Scripts\python.exe" -m pip install -q -e ".[dev]"
rem Dwuklik: program z utworem demonstracyjnym.
rem Przeciagniecie pliku WAV/FLAC na ten plik: program ze wskazanym plikiem.
set "PLIK=%~1"
if "%PLIK%"=="" for /f "delims=" %%p in ('".venv\Scripts\python.exe" -m audioscope.gui.demo') do set "PLIK=%%p"
".venv\Scripts\python.exe" -m audioscope.gui "%PLIK%"
if errorlevel 1 pause
