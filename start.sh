#!/bin/bash
set -e

# Pastikan working directory selalu berada di direktori aplikasi (/app atau lokasi skrip)
if [ -d "/app" ]; then
    cd /app
else
    cd "$(dirname "$0")"
fi

echo "[STARTUP] Working directory: $(pwd)"

echo "[STARTUP] Starting FastAPI backend (v8 SigLIP-First Pipeline) on http://127.0.0.1:8000..."
uvicorn app_yoloworld_v8_type_aware:app --host 127.0.0.1 --port 8000 &

echo "[STARTUP] Starting Streamlit UI demo on http://127.0.0.1:8501..."
streamlit run streamlit_app_v8.py \
    --server.port 8501 \
    --server.address 127.0.0.1 \
    --server.headless true \
    --server.enableCORS false \
    --server.enableXsrfProtection false \
    --browser.gatherUsageStats false &

echo "[STARTUP] Starting Nginx on port 7860..."
exec nginx -c /app/nginx.conf -g "daemon off;"
