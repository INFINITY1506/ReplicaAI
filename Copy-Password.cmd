@echo off
powershell.exe -NoProfile -File "%~dp0Private.ps1" -CopyPassword
pause
