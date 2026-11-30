@echo off
setlocal
cd /d "%~dp0"
rem Eksperymenty E1, E3, E4, E5 i E7 na Windowsie (dane w Pobrane\audioscope_dane, poza repozytorium)
set "PATH=%USERPROFILE%\Downloads\audioscope_dane\ffmpeg;%PATH%;%LOCALAPPDATA%\Microsoft\WinGet\Links"
set "DANE=%USERPROFILE%\Downloads\audioscope_dane"
set "OUT=experiments\output"
set "PY=.venv\Scripts\python.exe"
if exist %OUT%\eksperymenty_gotowe.txt del %OUT%\eksperymenty_gotowe.txt
ffmpeg -version > %OUT%\ffmpeg_wersja.log 2>&1
"%PY%" -c "import platform,sys,soundfile,numpy,scipy;print(platform.platform(),sys.version,soundfile.__version__,numpy.__version__,scipy.__version__)" > %OUT%\srodowisko_windows.log 2>&1
echo E1...
"%PY%" experiments\e1_zestaw_ebu.py "%DANE%\ebu" > %OUT%\e1_windows.log 2>&1
echo E3...
"%PY%" experiments\e3_niezaleznosc_blokow.py > %OUT%\e3_windows.log 2>&1
echo E4 syntetyczne...
"%PY%" experiments\e4_porownanie_ffmpeg.py --syntetyczne "%DANE%\syntetyczne" > %OUT%\e4_syntetyczne_windows.log 2>&1
echo E4 utwory...
"%PY%" experiments\e4_porownanie_ffmpeg.py "%DANE%\utwory" --csv e4_utwory.csv > %OUT%\e4_utwory_windows.log 2>&1
echo E4 stemy...
"%PY%" experiments\e4_porownanie_ffmpeg.py "%DANE%\stemy" --csv e4_stemy.csv > %OUT%\e4_stemy_windows.log 2>&1
echo E7 raport publikacji...
"%PY%" experiments\e7_raport_publikacji.py "%DANE%\utwory" > %OUT%\e7_windows.log 2>&1
echo E5 wydajnosc (kilka minut)...
"%PY%" experiments\e5_wydajnosc.py > %OUT%\e5_windows.log 2>&1
echo GOTOWE > %OUT%\eksperymenty_gotowe.txt
echo Gotowe. Mozna zamknac to okno.
