@echo off
rem Stage 0 on the reference machine (Windows). Run from the repository root.
rem 1) install the pinned packages into .venv  2) record the environment  3) check the data manifests
if not exist .venv\Scripts\python.exe python -m venv .venv
.venv\Scripts\python.exe -m pip install --upgrade pip
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe tools\s0_record_environment.py
.venv\Scripts\python.exe tools\s0_verify_manifests.py
