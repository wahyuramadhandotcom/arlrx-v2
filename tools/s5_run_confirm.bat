@echo off
rem Stage 5: confirmation run on the reference machine (Windows), D25. Run from the repository root.
rem Works only after the tag prereg-v2, with src\ and tools\ committed. Can be stopped (Ctrl+C) and
rem started again at any time; finished jobs are kept.
rem Optional argument: maximum hours in this session, e.g.  tools\s5_run_confirm.bat 10
setlocal
set H=%1
if "%H%"=="" set H=1000
.venv\Scripts\python.exe tools\s5_run_confirm.py %H% || exit /b 1
