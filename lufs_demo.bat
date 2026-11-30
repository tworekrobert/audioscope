@echo off
setlocal
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
  echo Najpierw uruchom uruchom_testy.bat, zeby przygotowac srodowisko.
  pause
  exit /b 1
)
rem Dwuklik: przyklady na sygnalach testowych.
rem Przeciagniecie pliku WAV na ten plik: analiza wskazanego pliku.
".venv\Scripts\python.exe" experiments\lufs_krok_po_kroku.py %1
pause
