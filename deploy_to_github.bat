@echo off
cd /d "%~dp0"
echo ============================================================
echo   AgroVision AI - Upload Full Project to GitHub
echo   Create a token at: https://github.com/settings/tokens/new
echo   (Classic token: check "repo" scope)
echo ============================================================
set /p REPO_NAME=Enter GitHub repository name [agrovision-plant-disease]: 
if "%REPO_NAME%"=="" set REPO_NAME=agrovision-plant-disease
python push_to_github.py --repo "%REPO_NAME%"
pause
