@echo off
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
    echo No se encontro el entorno .venv. Segui los pasos de INSTRUCCIONES.txt.
    pause
    exit /b 1
)
.venv\Scripts\python.exe app.py
pause
