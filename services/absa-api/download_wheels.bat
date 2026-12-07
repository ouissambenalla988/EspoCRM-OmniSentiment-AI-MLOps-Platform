@echo off
echo ============================================================
echo  Telechargement de TOUTES les wheels (Linux x86_64, Python 3.11)
echo  Utilise le reseau de votre machine Windows (pas Docker)
echo ============================================================
echo.

if not exist "wheels" mkdir wheels

echo [1/2] Torch CPU + dependances...
pip download --dest wheels --platform manylinux2014_x86_64 --platform manylinux_2_17_x86_64 --platform manylinux_2_28_x86_64 --platform manylinux_2_27_x86_64 --platform linux_x86_64 --python-version 311 --only-binary=:all: "torch==2.4.1+cpu" --extra-index-url https://download.pytorch.org/whl/cpu

echo.
echo [2/2] Transformers + FastAPI + toutes les dependances...
pip download --dest wheels --platform manylinux2014_x86_64 --platform manylinux_2_17_x86_64 --platform manylinux_2_28_x86_64 --platform manylinux_2_27_x86_64 --platform linux_x86_64 --python-version 311 --only-binary=:all: transformers==4.44.2 fastapi==0.115.0 uvicorn==0.30.6 prometheus-client==0.21.0 prometheus-fastapi-instrumentator==7.0.0

echo.
echo ============================================================
echo  Termine ! Verifiez le dossier wheels\ :
dir wheels\*.whl /b
echo.
echo  Lancez maintenant:
echo  docker compose up -d --build fastapi-absa
echo ============================================================
pause
