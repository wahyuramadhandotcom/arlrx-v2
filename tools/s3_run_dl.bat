@echo off
rem Deep-learning comparators on the reference machine (Windows), after the design was frozen (D16).
rem Run from the repository root after src\ and tools\ are committed. Can be stopped (Ctrl+C) and
rem started again at any time. Optional argument: maximum hours in this session, e.g.  tools\s3_run_dl.bat 10
set PY=.venv\Scripts\python.exe
set PYDL=.venv-dl\Scripts\python.exe
set H=%1
if "%H%"=="" set H=1000
%PYDL% -W ignore tools\s3_31_dl_check.py || exit /b 1
%PYDL% -W ignore tools\s3_30_dl_run.py --max-hours %H% || exit /b 1
%PY% -W ignore tools\s3_40_dl_analyse.py || exit /b 1
