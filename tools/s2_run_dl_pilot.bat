@echo off
rem Stage 2, deep-learning comparators only: environment .venv-dl and runtime pilot (D9, D13).
rem Run from the repository root. Needs internet. Safe to run again after an interruption.
set PYD=.venv-dl\Scripts\python.exe
if not exist %PYD% .venv\Scripts\python.exe -m venv .venv-dl
%PYD% -m pip install --retries 10 --timeout 60 -r requirements-dl.txt || exit /b 1
%PYD% tools\s2_20_dl_runtime_pilot.py --models tide,nhits,lstm || exit /b 1
%PYD% tools\s2_20_dl_runtime_pilot.py --models chronos
