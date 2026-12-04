# -*- coding: utf-8 -*-
"""
pipeline_v8_extractor.py: Backward-compatible re-export module for v8_core components.
"""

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
)

from v8_core.taxonomy import (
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

from v8_core.geometry import (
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

from v8_core.classifier import (
    get_router_text_embeddings,
    classify_packaging_type_siglip,
    get_focused_yolo_classes,
    classify_bottle_function_intent,
    detect_bottle_or_jar_subtype,
    classify_tray_function_intent,
)

from v8_core.extractor import (
    get_hf_auth_token,
    sync_hf_bucket_catalog,
    resolve_image_path,
    extract_dinov2_masked_patch_features,
    extract_dinov2_zone_features,
    extract_siglip_tbir_features,
    extract_pipeline_v8_features,
)
