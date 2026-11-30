@echo off
setlocal
cd /d "%~dp0"
rem Eksperymenty, ktore da sie uruchomic na tym komputerze (E5 wydajnosc, E6 ustawienia widma)
".venv\Scripts\python.exe" experiments\e6_ustawienia_widma.py
echo.
".venv\Scripts\python.exe" experiments\e5_wydajnosc.py
pause
