# -*- coding: utf-8 -*-
"""
v8_core: Modular Core Package for Packaging Recommendation Pipeline v8
"""

from .constants import (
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
)

from .taxonomy import (
    TIER1_BODY_PROMPTS,
    TIER1_ACCESSORY_PROMPTS,
    TIER2_CONTAINER_PROMPTS,
    TIER2_ACCESSORY_PROMPTS,
    FALLBACK_CONTAINER_CLASSES,
    FOCUSED_YOLO_CLASSES,
    BOTTLE_FUNCTION_DOMAINS,
    BOTTLE_FUNCTION_KEYWORDS,
    BOTTLE_DOMAIN_TO_CATEGORY,
    BOTTLE_DOMAIN_TITLES,
    JAR_SUBTYPE_PROMPTS,
    JAR_KEY_ALIAS,
    JAR_SPECIFIC_DOMAINS,
    TRAY_FUNCTION_DOMAINS,
    TRAY_FUNCTION_KEYWORDS,
    TRAY_DOMAIN_TITLES,
    TRAY_DOMAIN_ICONS,
    TRAY_INTENT_BM25_QUERY,
    TRAY_KEY_ALIAS,
    CUP_KEY_ALIAS,
    CUP_GENERAL_BEVERAGE_TERMS,
    CUP_SUBTYPES,
    COMPANION_CATEGORY_MAP,
)

from .geometry import (
    clean_mask,
    get_fast_bounding_ar,
    inspect_packaging_geometry,
    refine_mask_remove_hands,
    align_upright_pca,
    pad_square,
    extract_composite_subcrops,
    prepare_bottle_monolithic_crop,
    extract_bottle_diameter_signature,
    extract_bottle_macro_geometry,
    prepare_tray_crop,
    split_cup_zones,
    extract_tray_shape_14d,
    compute_fourier_descriptors,
    detect_food_in_cavity,
    get_mask_from_no_bg,
    preprocess_no_bg_image,
)

from .classifier import (
    get_router_text_embeddings,
    classify_packaging_type_siglip,
    get_focused_yolo_classes,
    classify_bottle_function_intent,
    detect_bottle_or_jar_subtype,
    classify_tray_function_intent,
)

from .extractor import (
    get_hf_auth_token,
    sync_hf_bucket_catalog,
    resolve_image_path,
    extract_dinov2_masked_patch_features,
    extract_dinov2_zone_features,
    extract_siglip_tbir_features,
    extract_pipeline_v8_features,
)

from .models_state import MODELS

from .qdrant_manager import (
    get_default_qdrant_path,
    sync_qdrant_from_hf_bucket,
    get_qdrant_client,
    safe_query_points,
    query_qdrant_type_aware_v8,
    allocate_qdrant_ids,
    find_existing_points_by_product,
)

from .search_engine import (
    tokenize_bm25,
    detect_semantic_intent,
    execute_tbir_search,
)

from .inference import (
    resolve_model_path,
    sanitize_json_value,
    extract_raw_url,
    format_recommendations,
    decode_image_bytes_or_string,
    run_v8_pipeline_on_image,
    _run_pipeline_core,
    extract_and_index_new_product,
)

from .api import app
