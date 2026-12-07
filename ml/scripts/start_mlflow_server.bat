@echo off
echo ============================================
echo   OmniSentiment - MLflow Server (Python local)
echo ============================================
echo.

cd /d "%~dp0\.."

echo Verification de Python...
python --version >nul 2>&1
if errorlevel 1 (
    echo [ERREUR] Python n'est pas installe ou pas dans le PATH.
    echo Installez Python depuis https://www.python.org/downloads/
    echo Cochez "Add Python to PATH" pendant l'installation.
    pause
    exit /b 1
)

echo Installation de MLflow si necessaire...
pip show mlflow >nul 2>&1
if errorlevel 1 (
    echo MLflow non trouve, installation en cours...
    pip install mlflow
)

echo.
echo Demarrage de MLflow server...
echo.

if not exist "mlflow\store" mkdir "mlflow\store"
if not exist "mlflow\artifacts" mkdir "mlflow\artifacts"

echo ============================================
echo   MLflow Server demarre !
echo   UI:  http://localhost:5000
echo ============================================
echo.
echo Prochaine etape : exposer via Cloudflare Tunnel
echo    Ouvrez un 2eme terminal et lancez:
echo    cloudflared tunnel --url http://localhost:5000
echo    Puis collez l'URL trycloudflare.com dans le notebook Colab.
echo.
echo Pour arreter : Ctrl+C
echo.

mlflow server ^
    --backend-store-uri sqlite:///mlflow/store/mlflow.db ^
    --default-artifact-root mlflow-artifacts:/ ^
    --artifacts-destination ./mlflow/artifacts ^
    --serve-artifacts ^
    --host 0.0.0.0 ^
    --port 5000 ^
    --allowed-hosts "localhost:5000,127.0.0.1:5000,*.trycloudflare.com" ^
    --cors-allowed-origins "http://localhost:5000,http://127.0.0.1:5000,https://*.trycloudflare.com"
