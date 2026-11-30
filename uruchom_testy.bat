@echo off
setlocal
cd /d "%~dp0"
where py >nul 2>nul
if errorlevel 1 (
  echo Nie znaleziono programu py. Zainstaluj Python 3.11 lub nowszy z python.org.
  pause
  exit /b 1
)
if not exist ".venv\Scripts\python.exe" (
  echo Tworzenie srodowiska Python...
  py -3 -m venv .venv
  if errorlevel 1 goto error
)
echo Instalacja bibliotek...
".venv\Scripts\python.exe" -m pip install -q -e ".[dev]"
if errorlevel 1 goto error
".venv\Scripts\python.exe" -m pytest
pause
exit /b 0
:error
echo Wystapil blad. Sprawdz komunikaty powyzej.
pause
exit /b 1
