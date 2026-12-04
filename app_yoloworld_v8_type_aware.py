# -*- coding: utf-8 -*-
"""
app_yoloworld_v8_type_aware.py: Backward-compatible re-export module and FastAPI server entrypoint.
"""

import os
from v8_core.constants import (
    DEVICE,
    DINOV2_NAME,
    SIGLIP_MODEL_NAME,
    TBIR_MODEL_NAME,
    E5_MODEL_NAME,
    YOLO_WORLD_MODEL_NAME,
    MOBILESAM_MODEL_NAME,
    DINO_DIM,
    FOURIER_DIM,
    DIAMETER_SIG_DIM,
    MACRO_GEOM_DIM,
    BOTTLE_MONOLITHIC_DIM,
    CUP_COMPOSITE_DIM,
    TRAY_COMPOSITE_DIM,
    IMAGENET_MEAN,
    IMAGENET_STD,
    PACKAGING_CATEGORY_NAMES,
    FINAL_K,
    RRF_K,
    COLLECTION_MAP_V8,
    HF_BUCKET_ID,
    HF_QDRANT_BUCKET_ID,
    HF_CACHE_DIR,
    QDRANT_URL,
    QDRANT_API_KEY,
)

from v8_core.models_state import MODELS

from v8_core.qdrant_manager import (
    get_default_qdrant_path,
    sync_qdrant_from_hf_bucket,
    get_qdrant_client,
    safe_query_points,
    query_qdrant_type_aware_v8,
    allocate_qdrant_ids,
)

from v8_core.search_engine import (
    tokenize_bm25,
    detect_semantic_intent,
    execute_tbir_search,
)

from v8_core.inference import (
    resolve_model_path,
    sanitize_json_value,
    extract_raw_url,
    format_recommendations,
    decode_image_bytes_or_string,
    run_v8_pipeline_on_image,
    _run_pipeline_core,
    extract_and_index_new_product,
)

from v8_core.api import (
    app,
    startup_event,
    health,
    get_catalog_image,
    api_config,
    recommend,
    search_text,
    index_product,
)

if __name__ == "__main__":
    import uvicorn
    port = int(os.environ.get("PORT", 8000))
    host = os.environ.get("HOST", "0.0.0.0")
    print(f"Starting Packaging Recommendation v8 FastAPI on {host}:{port}...")
    uvicorn.run("app_yoloworld_v8_type_aware:app", host=host, port=port, reload=False)
