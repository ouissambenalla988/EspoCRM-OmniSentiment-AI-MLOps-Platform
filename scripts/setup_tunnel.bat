@echo off
echo ============================================
echo   OmniSentiment - Cloudflare Tunnel
echo ============================================
echo.
echo Prerequis:
echo   Installer cloudflared: https://developers.cloudflare.com/cloudflare-one/connections/connect-networks/downloads/
echo.
echo Demarrage du tunnel vers MLflow (port 5000)...
echo L'URL https://xxx.trycloudflare.com s'affichera ci-dessous.
echo Copiez-la dans la variable MLFLOW_TRACKING_URI du notebook Colab.
echo.
echo ============================================
echo.

cloudflared tunnel --url http://localhost:5000
