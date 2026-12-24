@echo off
cd /d "%~dp0"
python -c "import torch" 2>nul || python -m pip install torch
if errorlevel 1 goto fail
python -m pip install -r requirements.txt
if errorlevel 1 goto fail
python -m pip install --target .libs --upgrade --no-deps transformers==4.57.6 huggingface-hub==0.36.2 tokenizers==0.22.2 safetensors==0.8.0 regex
if errorlevel 1 goto fail
python -m pip install tqdm packaging pyyaml fsspec filelock
if errorlevel 1 goto fail
python setup_retrieval.py
if errorlevel 1 goto fail
echo Models ready. Start ReplicaAI with Start.cmd.
pause
exit /b 0
:fail
echo Setup failed. Check the messages above.
pause
exit /b 1
