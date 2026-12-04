# -*- coding: utf-8 -*-
"""
v8_core.api: FastAPI application instance, lifespan events, middleware, and HTTP routing endpoints.
"""

import os
import io
import time
import pickle
import numpy as np
import torch
from contextlib import asynccontextmanager
from typing import Optional, Dict, Any

from fastapi import FastAPI, UploadFile, File, Form, Request, HTTPException
from fastapi.responses import JSONResponse, FileResponse
from fastapi.middleware.cors import CORSMiddleware
from transformers import AutoImageProcessor, AutoModel
from sentence_transformers import SentenceTransformer
from ultralytics import YOLOWorld, SAM
from rank_bm25 import BM25Okapi

from .constants import (
    DEVICE,
    DINOV2_NAME,
    TBIR_MODEL_NAME,
    E5_MODEL_NAME,
    YOLO_WORLD_MODEL_NAME,
    MOBILESAM_MODEL_NAME,
    FINAL_K,
    CACHE_EMB_FILE_V8,
    CACHE_META_FILE_V8,
    AUTO_SYNC_HF_BUCKET,
    AUTO_SYNC_QDRANT_BUCKET,
    COLLECTION_MAP_V8,
    HF_CACHE_DIR,
)
from .models_state import MODELS
from .geometry import clean_mask
from .extractor import sync_hf_bucket_catalog, resolve_image_path
from .qdrant_manager import sync_qdrant_from_hf_bucket, get_qdrant_client
from .search_engine import execute_tbir_search
from .inference import (
    resolve_model_path,
    run_v8_pipeline_on_image,
    decode_image_bytes_or_string,
    extract_and_index_new_product,
    sanitize_json_value,
)




async def startup_event():
    """Startup initialization: Models, Qdrant client, and TBIR search cache."""
    print("=" * 70)
    print("🚀 [STARTUP] Initializing Packaging Recommendation Pipeline v8...")
    print(f"   Device               : {DEVICE}")
    print(f"   DINOv2 Backbone      : {DINOV2_NAME}")
    print(f"   TBIR / Zero-Shot     : {TBIR_MODEL_NAME} (SigLIP Base)")
    print(f"   Text Embedding       : {E5_MODEL_NAME} (Multilingual E5)")
    print("=" * 70)

    if AUTO_SYNC_QDRANT_BUCKET:
        try:
            print("[STARTUP] Checking Hugging Face Storage Bucket for Qdrant database...")
            token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGINGFACE_HUB_TOKEN")
            sync_qdrant_from_hf_bucket(token=token)
        except Exception as e_q_sync:
            print(f"[WARN] Qdrant bucket sync error: {e_q_sync}")

    if AUTO_SYNC_HF_BUCKET:
        try:
            print("[STARTUP] Checking Hugging Face Storage Bucket for image catalog...")
            token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGINGFACE_HUB_TOKEN")
            sync_hf_bucket_catalog(token=token)
        except Exception as e_sync:
            print(f"[WARN] Catalog bucket sync error: {e_sync}")

    print("[STARTUP] Connecting to Qdrant...")
    client = get_qdrant_client()
    if client is not None:
        try:
            cols = [c.name for c in client.get_collections().collections]
            print(f"[STARTUP] Qdrant connected. Collections: {cols}")
        except Exception as e:
            print(f"[WARN] Connected to Qdrant but failed to list collections: {e}")
    else:
        print(f"[WARN] Failed to connect to Qdrant: {MODELS.get('qdrant_error')}")

    try:
        print(f"[STARTUP] Loading DINOv2 ({DINOV2_NAME})...")
        MODELS["dino"] = AutoModel.from_pretrained(DINOV2_NAME).to(DEVICE).eval()
        print("  DINOv2 loaded.")
    except Exception as e:
        print(f"  [ERROR] DINOv2 load failed: {e}")

    try:
        print(f"[STARTUP] Loading SigLIP ({TBIR_MODEL_NAME})...")
        MODELS["tbir_processor"] = AutoImageProcessor.from_pretrained(TBIR_MODEL_NAME)
        MODELS["tbir_model"] = AutoModel.from_pretrained(TBIR_MODEL_NAME).to(DEVICE).eval()
        print("  SigLIP loaded.")
    except Exception as e:
        print(f"  [ERROR] SigLIP load failed: {e}")

    try:
        print(f"[STARTUP] Loading Multilingual-E5 ({E5_MODEL_NAME})...")
        MODELS["e5_model"] = SentenceTransformer(E5_MODEL_NAME, device=DEVICE)
        print("  Multilingual-E5 loaded.")
    except Exception as e:
        print(f"  [WARN] Multilingual-E5 load failed: {e}")

    try:
        yolo_path = resolve_model_path(YOLO_WORLD_MODEL_NAME)
        if yolo_path:
            print(f"[STARTUP] Loading YOLO-World ({yolo_path})...")
            MODELS["yolo"] = YOLOWorld(yolo_path)
            print("  YOLO-World loaded.")
    except Exception as e:
        print(f"  [WARN] YOLO-World load failed: {e}")

    try:
        sam_path = resolve_model_path(MOBILESAM_MODEL_NAME)
        if sam_path:
            print(f"[STARTUP] Loading MobileSAM ({sam_path})...")
            MODELS["sam"] = SAM(sam_path)
            print("  MobileSAM loaded.")
        else:
            print("  [WARN] mobile_sam.pt not found. Fallback segmentation active.")
    except Exception as e:
        print(f"  [WARN] MobileSAM load failed: {e}")

    print("[STARTUP] Initializing TBIR Search Cache & BM25 Index...")
    try:
        docs = []
        payloads = []
        p_ids = []
        p_types = []
        p_cols = []

        if client is not None:
            for typ, col in COLLECTION_MAP_V8.items():
                if typ in ("closeru", "jar"):
                    continue
                try:
                    recs, _ = client.scroll(col, limit=10000, with_payload=True, with_vectors=False)
                    for r in recs:
                        p = r.payload or {}
                        p_name = p.get("ProductName") or p.get("productname") or ""
                        p_func = p.get("ProductFunction") or ""
                        tags = p.get("Tags") or ""
                        cat = p.get("CategoryName") or typ
                        txt = f"{p_name} {p_func} {tags} {cat}".strip().lower()
                        docs.append(txt)
                        payloads.append(p)
                        p_ids.append(r.id)
                        p_types.append(p.get("Type") or typ)
                        p_cols.append(col)
                except Exception as e_col:
                    print(f"  [WARN] Scroll failed on '{col}': {e_col}")

        MODELS["tbir_docs"] = docs
        MODELS["tbir_payloads"] = payloads
        MODELS["tbir_ids"] = p_ids
        MODELS["tbir_types"] = p_types
        MODELS["tbir_collections"] = p_cols

        if docs:
            tok = [d.split() for d in docs]
            MODELS["bm25_index"] = BM25Okapi(tok)

            if os.path.exists(CACHE_EMB_FILE_V8):
                try:
                    MODELS["e5_vectors"] = np.load(CACHE_EMB_FILE_V8)
                    print(f"  Loaded cached E5 vectors ({len(MODELS['e5_vectors'])} rows).")
                except Exception:
                    pass

            if MODELS.get("e5_vectors") is None and MODELS.get("e5_model") is not None:
                print(f"  Computing E5 embeddings for {len(docs)} documents...")
                passages = [f"passage: {d}" for d in docs]
                e5_vecs = MODELS["e5_model"].encode(passages, batch_size=64, normalize_embeddings=True, show_progress_bar=False)
                MODELS["e5_vectors"] = np.array(e5_vecs, dtype=np.float32)
                try:
                    np.save(CACHE_EMB_FILE_V8, MODELS["e5_vectors"])
                except Exception:
                    pass
        print(f"[STARTUP] TBIR Cache ready. Total indexed items: {len(docs)}.")
    except Exception as e_cache:
        print(f"[WARN] TBIR cache init failed: {e_cache}")

    print("=" * 70)
    print("✅ [STARTUP] Pipeline v8 Ready!")
    print("=" * 70)


@asynccontextmanager
async def lifespan(app: FastAPI):
    await startup_event()
    yield


app = FastAPI(
    title="Packaging Recommendation System v8 (SigLIP-First Type Routing & Focused YOLO-World Localization)",
    version="8.0.0",
    description="Zero-shot dynamic categorization and type-aware multimodal retrieval for bottles, cups, trays, closures, and lids.",
    lifespan=lifespan
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health")
def health():
    return {
        "status": "healthy",
        "pipeline_version": "v8",
        "device": DEVICE,
        "models_loaded": {
            "dinov2": "dino" in MODELS,
            "siglip": "tbir_model" in MODELS and "tbir_processor" in MODELS,
            "yolo_world": "yolo" in MODELS,
            "mobilesam": "sam" in MODELS,
            "multilingual_e5": "e5_model" in MODELS,
            "qdrant_client": MODELS.get("qdrant_client") is not None
        }
    }


@app.get("/api/v8/image/{img_path:path}")
async def get_catalog_image(img_path: str):
    """Mengambil file citra katalog lokal atau mendownload secara on-demand dari HF Storage Bucket."""
    resolved = resolve_image_path(img_path)
    if resolved and os.path.exists(resolved):
        media_type = "image/webp" if resolved.lower().endswith(".webp") else "image/png"
        return FileResponse(resolved, media_type=media_type)

    hf_token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGINGFACE_HUB_TOKEN")
    hf_bucket = os.environ.get("HF_BUCKET_ID", "Fadhlu/botol")

    rel_p = img_path.lstrip("/")
    dest_local = os.path.join(HF_CACHE_DIR, rel_p.replace("/", os.sep))

    try:
        from huggingface_hub import HfApi
        api = HfApi()
        os.makedirs(os.path.dirname(dest_local), exist_ok=True)
        api.download_bucket_files(
            bucket_id=hf_bucket,
            files=[(rel_p, dest_local)],
            token=hf_token
        )
        if os.path.exists(dest_local):
            media_type = "image/webp" if dest_local.lower().endswith(".webp") else "image/png"
            return FileResponse(dest_local, media_type=media_type)
    except Exception as e:
        print(f"[WARN] Gagal download on-demand citra '{rel_p}' dari bucket '{hf_bucket}': {e}")

    raise HTTPException(status_code=404, detail=f"Citra katalog tidak ditemukan: '{img_path}'.")


@app.get("/api/v8/config")
async def api_config():
    """Mengembalikan informasi konfigurasi server."""
    client = get_qdrant_client()
    cols = []
    if client is not None:
        try:
            cols = [c.name for c in client.get_collections().collections]
        except Exception:
            pass
    return {
        "pipeline_version": "v8",
        "device": DEVICE,
        "collections": cols,
        "collection_map": COLLECTION_MAP_V8,
        "qdrant_status": "connected" if client is not None else "disconnected",
        "qdrant_error": MODELS.get("qdrant_error")
    }


@app.post("/recommend")
async def recommend(request: Request):
    """
    Endpoint rekomendasi universal Pipeline v8:
    Mendukung multipart/form-data (upload file) dan application/json (URL/base64).
    """
    content_type = request.headers.get("content-type", "")

    img_bgr = None
    type_override = None
    subtype_override = None
    top_k = FINAL_K

    if "multipart/form-data" in content_type:
        form = await request.form()
        file_obj = form.get("file") or form.get("image")
        if file_obj and hasattr(file_obj, "read"):
            content = await file_obj.read()
            img_bgr = decode_image_bytes_or_string(content)
        type_override = form.get("type_override") or form.get("category_override")
        subtype_override = form.get("subtype_override")
        top_k = int(form.get("top_k", FINAL_K))
    elif "application/json" in content_type:
        body = await request.json()
        img_val = body.get("image") or body.get("image_url") or body.get("image_b64") or body.get("url")
        if img_val:
            img_bgr = decode_image_bytes_or_string(img_val)
        type_override = body.get("type_override") or body.get("category_override")
        subtype_override = body.get("subtype_override")
        top_k = int(body.get("top_k", FINAL_K))
    else:
        raise HTTPException(
            status_code=400,
            detail=f"Content-Type tidak didukung: {content_type}. Gunakan 'multipart/form-data' atau 'application/json'."
        )

    if img_bgr is None or img_bgr.size == 0:
        raise HTTPException(status_code=400, detail="Citra tidak ditemukan atau gagal didekode.")

    try:
        result = run_v8_pipeline_on_image(
            img_bgr=img_bgr,
            type_override=type_override,
            subtype_override=subtype_override,
            top_k=top_k
        )
        return JSONResponse(content=result)
    except Exception as e:
        import traceback
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=f"Pipeline error: {str(e)}")


@app.get("/search/text")
async def search_text(
    q: str,
    type: str = "all",
    top_k: int = FINAL_K
):
    """Endpoint pencarian TBIR berbasis query teks (SigLIP + BM25 + Multilingual-E5 RRF)."""
    if not q or not q.strip():
        raise HTTPException(status_code=400, detail="Parameter query 'q' tidak boleh kosong.")
    try:
        res = execute_tbir_search(query=q.strip(), type_filter=type, top_k=top_k)
        return JSONResponse(content=res)
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Text search error: {str(e)}")


@app.post("/index/product")
async def index_product(request: Request):
    """Endpoint ekstraksi fitur & indexing produk baru ke Qdrant (bypasses detection)."""
    try:
        payload = await request.json()
    except Exception:
        raise HTTPException(status_code=400, detail="Invalid JSON payload.")

    try:
        res = extract_and_index_new_product(payload)
        return JSONResponse(content=res)
    except HTTPException:
        raise
    except Exception as e:
        import traceback
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=f"Indexing error: {str(e)}")
