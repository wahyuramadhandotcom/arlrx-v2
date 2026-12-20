@echo off
setlocal
rem Re-run by a co-author, step 0 (docs\rerun_guide.md): environment, code of the earlier study,
rem confirmation data downloaded by the co-author, code checks. Run from the root of a fresh clone.
rem Usage:  tools\r0_rerun_setup.bat <surname>
if "%~1"=="" (echo usage: tools\r0_rerun_setup.bat ^<surname^> & exit /b 1)
set OUT=results\rerun_%~1
if not exist %OUT% mkdir %OUT%
py -3.10 -c "import sys; v=sys.version.split()[0]; print('Python', v); sys.exit(v != '3.10.11')" || (echo Python 3.10.11 is required, see docs\rerun_guide.md & exit /b 1)
git rev-parse HEAD > %OUT%\commit.txt
git describe --tags --always >> %OUT%\commit.txt
git status --porcelain --untracked-files=no > %OUT%\git_status.txt

rem 1) code of the earlier study (public), at its archived tag
if not exist external\signal-aware-gating\src\sag (
  git clone --branch results-v1 --recurse-submodules https://github.com/wahyuramadhandotcom/signal-aware-gating.git external\signal-aware-gating || exit /b 1
)
git -C external\signal-aware-gating rev-parse HEAD >> %OUT%\commit.txt

rem 2) the two Python environments, pinned versions
if not exist .venv\Scripts\python.exe py -3.10 -m venv .venv
.venv\Scripts\python.exe -m pip install --upgrade pip
.venv\Scripts\python.exe -m pip install -r requirements.txt || exit /b 1
if not exist .venv-dl\Scripts\python.exe py -3.10 -m venv .venv-dl
.venv-dl\Scripts\python.exe -m pip install --upgrade pip
.venv-dl\Scripts\python.exe -m pip install -r requirements-dl.txt || exit /b 1
.venv\Scripts\python.exe tools\s0_record_environment.py
copy /y results\stage0\environment_windows.json %OUT%\ > nul

rem 3) confirmation data, downloaded here and checked against the registered checksums
.venv\Scripts\python.exe tools\s1_fetch_confirm.py --dataset all || exit /b 1
copy /y results\stage1\download_log.csv %OUT%\ > nul

rem 4) code checks on synthetic data (the records of the reference machine are replaced by this machine's)
del /q results\stage3\ablation_check_windows.json results\stage3\dl_check_windows.json 2> nul
.venv\Scripts\python.exe -W ignore tools\s3_00_ablation_check.py || exit /b 1
.venv-dl\Scripts\python.exe -W ignore tools\s3_31_dl_check.py || exit /b 1
copy /y results\stage3\ablation_check_windows.json %OUT%\ > nul
copy /y results\stage3\dl_check_windows.json %OUT%\ > nul
echo.
echo Step 0 finished. Send the folder %OUT% to the corresponding author.
