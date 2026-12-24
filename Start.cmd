@echo off
cd /d "%~dp0"
python -c "import sys; sys.path.append('.agentlibs'); import flask, sklearn, pypdf, numpy, requests, optuna" 2>nul || python -m pip install -r requirements.txt
python launch.py
if errorlevel 1 pause
