@echo off
rem Stage 3 ablation on the reference machine (Windows). Run from the repository root after
rem src\ and tools\ are committed. Can be stopped (Ctrl+C) and started again at any time.
rem Optional argument: maximum hours of fitting in this session, e.g.  tools\s3_run_ablation.bat 10
set PY=.venv\Scripts\python.exe
set H=%1
if "%H%"=="" set H=1000
%PY% tools\s3_10_ablation_run.py --check-ok
if errorlevel 1 (
  %PY% tools\s0_verify_manifests.py || exit /b 1
  %PY% -W ignore tools\s3_00_ablation_check.py --data pharma_weekly pharma_daily m5 rossmann favorita || exit /b 1
)
%PY% -W ignore tools\s3_10_ablation_run.py --max-hours %H% || exit /b 1
%PY% -W ignore tools\s3_20_ablation_analyse.py || exit /b 1
