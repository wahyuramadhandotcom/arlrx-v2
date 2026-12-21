@echo off
setlocal
rem Re-run by a co-author, step 1 (docs\rerun_guide.md): the registered confirmation jobs and their
rem comparison with the results of the reference machine. Available from the tag prereg-v2 on.
rem Usage:  tools\r1_rerun_confirm.bat <surname> [maximum hours in this session]
if "%~1"=="" (echo usage: tools\r1_rerun_confirm.bat ^<surname^> [hours] & exit /b 1)
set OUT=results\rerun_%~1
if not exist %OUT%\environment_windows.json (echo run tools\r0_rerun_setup.bat %~1 first & exit /b 1)
git merge-base --is-ancestor prereg-v2 HEAD 2> nul || (echo this clone does not contain the tag prereg-v2 & exit /b 1)
if not exist tools\s5_run_confirm.bat (echo the confirmation code is not part of this version yet & exit /b 1)
call tools\s5_run_confirm.bat %2 || exit /b 1
.venv\Scripts\python.exe tools\s5_90_compare_rerun.py --out %OUT%
if errorlevel 2 if not errorlevel 3 (echo. & echo Not all jobs are done yet. Run the same command again to continue. & exit /b 0)
if errorlevel 1 exit /b 1
echo.
echo Step 1 finished. Send the folder %OUT% to the corresponding author.
