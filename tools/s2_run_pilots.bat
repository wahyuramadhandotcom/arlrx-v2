@echo off
rem Stage 2 on the reference machine (Windows). Run from the repository root.
rem Part 1 uses .venv (main environment); part 2 uses .venv-dl (deep-learning comparators only).
set PY=.venv\Scripts\python.exe
%PY% tools\s2_00_component_check.py || exit /b 1
%PY% tools\s2_10_gate_pilot.py || exit /b 1
%PY% tools\s2_12_selection_pilot.py || exit /b 1
for %%D in (m5 pharma_daily pharma_weekly rossmann favorita) do (
  %PY% -W ignore tools\s2_11_component_pilot.py --dataset %%D || exit /b 1
)
for %%D in (m5 rossmann favorita) do (
  %PY% -W ignore tools\s2_11_component_pilot.py --dataset %%D --stage1 main --modes hybrid,feature,direct --leaves 127 || exit /b 1
)
%PY% -W ignore tools\s2_11_component_pilot.py --dataset m5 --stage1 main --modes hybrid,direct --learner xgboost --leaves 6 || exit /b 1
for %%D in (pharma_daily pharma_weekly m5 rossmann favorita) do (
  %PY% -W ignore tools\s2_13_improvement_pilot.py --dataset %%D || exit /b 1
  %PY% -W ignore tools\s2_13_improvement_pilot.py --dataset %%D --report || exit /b 1
)
if not exist .venv-dl\Scripts\python.exe %PY% -m venv .venv-dl
.venv-dl\Scripts\python.exe -m pip install --upgrade pip
.venv-dl\Scripts\python.exe -m pip install -r requirements-dl.txt || exit /b 1
.venv-dl\Scripts\python.exe tools\s2_20_dl_runtime_pilot.py
