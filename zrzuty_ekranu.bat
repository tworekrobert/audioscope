@echo off
setlocal
cd /d "%~dp0"
rem Zapisuje zrzuty okna programu (rysunki do pracy) do docs\rysunki
for /f "delims=" %%p in ('".venv\Scripts\python.exe" -m audioscope.gui.demo') do set "PLIK=%%p"
".venv\Scripts\python.exe" -m audioscope.gui "%PLIK%" --zrzuty docs\rysunki
pause
