@echo off
REM start_all.bat — spawn worker windows + app window using conda env
REM Edit ENVNAME and WORKERS below if needed

SET ENVNAME=pipeline
SET WORKERS=5

REM ensure we are in the script directory
cd /d %~dp0

echo Starting %WORKERS% workers using conda env: %ENVNAME%

for /L %%i in (1,1,%WORKERS%) do (
  start "worker-%%i" cmd /k "conda activate %ENVNAME% && cd /d %~dp0 && python worker.py"
  timeout /t 1 >nul
)

REM start flask app in new window
start "pipeline-app" cmd /k "conda activate %ENVNAME% && cd /d %~dp0 && python app.py"

echo Launched %WORKERS% workers and Flask app. Check the new windows.
pause
