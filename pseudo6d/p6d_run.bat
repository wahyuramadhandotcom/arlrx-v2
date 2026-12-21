@echo off
rem Step 6d (decision D27): the confirmation chain (tree runner, registered analysis with Holm
rem and the claim rule, re-run comparison) on pseudo-confirmation data built from the
rem development data. Exploratory. Documentation: docs\stage5_pseudo_split.md
rem
rem   pseudo6d\p6d_run.bat [hours]     at most about [hours] in this session
rem
rem Start the same command again to continue after a time limit or an interruption.
setlocal
cd /d "%~dp0.."
set "PY=.venv\Scripts\python.exe"
if not exist "%PY%" (
  echo .venv not found: run tools\s0_setup_and_check.bat first
  exit /b 1
)
"%PY%" -W ignore pseudo6d\p6d_run.py check-ok
if errorlevel 1 (
  echo.
  echo Running the code checks of step 6d first ^(pseudo6d\p6d_check.py, about 20 to 40 minutes^).
  "%PY%" -W ignore pseudo6d\p6d_check.py
  if errorlevel 1 (
    echo Stopped: a check of step 6d failed; see results\pseudo6d\p6d_check_windows.json
    exit /b 1
  )
)
"%PY%" -W ignore pseudo6d\p6d_run.py all %1
exit /b %errorlevel%
