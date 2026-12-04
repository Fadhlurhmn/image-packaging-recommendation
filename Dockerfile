# Dockerfile for Hugging Face Spaces (FastAPI + Streamlit + Nginx)
FROM python:3.11-slim

# Prevent interactive prompts & Python buffering
ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PORT=7860

WORKDIR /app

# Install system dependencies (git, OpenCV headless dependencies, Nginx, curl)
RUN apt-get update && apt-get install -y --no-install-recommends \
    git \
    nginx \
    curl \
    libgl1 \
    libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

# Configure open permissions for Nginx temporary and log directories
RUN mkdir -p /var/log/nginx /var/lib/nginx /run /tmp /tmp/client_temp /tmp/proxy_temp_path && \
    chmod -R 777 /var/log/nginx /var/lib/nginx /run /tmp

# Copy requirements & install Python dependencies
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Pre-download Hugging Face & CLIP models to cache during docker build
# This prevents space 30-minute timeout on container boot!
RUN python -c "from transformers import AutoModel, AutoTokenizer; \
from sentence_transformers import SentenceTransformer; \
import clip; \
AutoModel.from_pretrained('facebook/dinov2-base'); \
AutoTokenizer.from_pretrained('google/siglip-base-patch16-224'); \
AutoModel.from_pretrained('google/siglip-base-patch16-224'); \
SentenceTransformer('intfloat/multilingual-e5-base'); \
clip.load('ViT-B/32', device='cpu')"

# Copy entire repository
COPY . .

# Pre-download / Cache MobileSAM weights during build if not present
RUN python -c "import os, urllib.request; \
p = 'mobile_sam.pt'; \
(not os.path.exists(p) or os.path.getsize(p) < 10000000) and urllib.request.urlretrieve('https://github.com/ChaoningZhang/MobileSAM/raw/master/weights/mobile_sam.pt', p)"

# Warm-up YOLO-World with classes so text projection and weights are cached during build
RUN python -c "from ultralytics import YOLOWorld; from pipeline_v8_extractor import FALLBACK_CONTAINER_CLASSES; m = YOLOWorld('yolov8l-worldv2.pt'); m.set_classes(FALLBACK_CONTAINER_CLASSES)"

# Ensure start.sh has executable permission
RUN chmod +x /app/start.sh

# Hugging Face Spaces mandatory port
EXPOSE 7860

# Start multi-service via start.sh
CMD ["/bin/bash", "/app/start.sh"]
