@echo off
cd /d "%~dp0"
echo ============================================================
echo   AgroVision AI - Plant Disease Classification Website
echo   Starting server... please wait ~15 seconds for PyTorch
echo ============================================================
python run.py --host 0.0.0.0 --port 8000 --open-browser
pause
