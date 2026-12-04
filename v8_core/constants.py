# -*- coding: utf-8 -*-
"""
v8_core.constants: Model names, vector dimensions, and system configuration.
"""

import os
import torch
import numpy as np

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

DINOV2_NAME = "facebook/dinov2-base"
SIGLIP_MODEL_NAME = "google/siglip-base-patch16-224"
TBIR_MODEL_NAME = "google/siglip-base-patch16-224"
E5_MODEL_NAME = "intfloat/multilingual-e5-base"
YOLO_WORLD_MODEL_NAME = "yolov8l-worldv2.pt"
MOBILESAM_MODEL_NAME = "mobile_sam.pt"

DINO_DIM = 768
FOURIER_DIM = 20
DIAMETER_SIG_DIM = 32
MACRO_GEOM_DIM = 12

BOTTLE_MONOLITHIC_DIM = 1600            # 1536 (DINOv2 CLS+Patch) + 32 (Diameter) + 20 (Fourier) + 12 (Macro Geom)
CUP_COMPOSITE_DIM = 1572                # Rim (786) + Base (786) via L2 norm
TRAY_COMPOSITE_DIM = 1550               # 1536 (CLS + Masked Patch) + 14 Shape

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD  = np.array([0.229, 0.224, 0.225], dtype=np.float32)

PACKAGING_CATEGORY_NAMES = ["bottle", "cup", "tray", "closure", "lid"]

FINAL_K = 5
RRF_K = 60

CACHE_EMB_FILE_V8 = "e5_vectors_v8.npy"
CACHE_META_FILE_V8 = "metadata_cache_v8.pkl"

# Hugging Face Storage Bucket & Token
HF_BUCKET_ID = os.environ.get("HF_BUCKET_ID", "Fadhlu/botol")
HF_QDRANT_BUCKET_ID = os.environ.get("HF_QDRANT_BUCKET_ID", "Fadhlu/packaging-recommendation-database")
HF_CACHE_DIR = os.environ.get("HF_CACHE_DIR", os.path.join("static", "catalog"))
AUTO_SYNC_HF_BUCKET = os.environ.get("AUTO_SYNC_HF_BUCKET", "1").lower() in ("1", "true", "yes")
AUTO_SYNC_QDRANT_BUCKET = os.environ.get("AUTO_SYNC_QDRANT_BUCKET", "1").lower() in ("1", "true", "yes")

# Qdrant Remote Cloud / Local
QDRANT_URL = os.environ.get("QDRANT_URL")
QDRANT_API_KEY = os.environ.get("QDRANT_API_KEY")
QDRANT_FALLBACK_V6 = "bottle-recommendation-qdrant-v6"

COLLECTION_MAP_V8 = {
    "bottle": "bottle_v7_storage",
    "jar": "bottle_v7_storage",
    "cup": "cup_v6_storage",
    "tray": "tray_v6_storage",
    "closure": "closure_v1_storage",
    "closeru": "closure_v1_storage",
    "lid": "lid_v1_storage"
}
