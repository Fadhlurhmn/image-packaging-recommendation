# -*- coding: utf-8 -*-
"""
v8_core.inference: Core visual pipeline execution, post-processing, formatters, and batch indexing.
"""

import os
import re
import cv2
import json
import base64
import time
import math
import requests
import numpy as np
import torch
from typing import List, Optional, Any, Dict, Tuple
from fastapi import HTTPException
from qdrant_client import QdrantClient
from qdrant_client.http import models as qmodels

from .constants import (
    DEVICE,
    FINAL_K,
    HF_BUCKET_ID,
    COLLECTION_MAP_V8,
)
from .taxonomy import (
    FOCUSED_YOLO_CLASSES,
    BOTTLE_FUNCTION_DOMAINS,
    BOTTLE_FUNCTION_KEYWORDS,
    BOTTLE_DOMAIN_TITLES,
    JAR_KEY_ALIAS,
    JAR_SPECIFIC_DOMAINS,
    TRAY_INTENT_BM25_QUERY,
    TRAY_KEY_ALIAS,
    TRAY_DOMAIN_TITLES,
    CUP_KEY_ALIAS,
    CUP_GENERAL_BEVERAGE_TERMS,
    CUP_SUBTYPES,
    COMPANION_CATEGORY_MAP,
)
from .models_state import MODELS
from .geometry import (
    clean_mask,
    inspect_packaging_geometry,
    refine_mask_remove_hands,
    extract_composite_subcrops,
    get_mask_from_no_bg,
    preprocess_no_bg_image,
)
from .classifier import (
    classify_packaging_type_siglip,
    get_focused_yolo_classes,
    classify_bottle_function_intent,
    detect_bottle_or_jar_subtype,
)
from .extractor import (
    resolve_image_path,
    extract_pipeline_v8_features,
)
from .qdrant_manager import (
    get_qdrant_client,
    query_qdrant_type_aware_v8,
    allocate_qdrant_ids,
    find_existing_points_by_product,
    safe_query_points,
)
from .search_engine import detect_semantic_intent


def resolve_model_path(filename: str) -> Optional[str]:
    """Mencari lokasi fisik file model di calon direktori lokal, container, dan Hugging Face Hub."""
    if not filename:
        return None
    candidates = [
        filename,
        os.path.join(os.path.dirname(os.path.abspath(__file__)), filename),
        os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), filename),
        os.path.join(os.path.dirname(os.path.abspath(__file__)), "weights", filename),
        os.path.join(".", filename),
        os.path.join(".", "weights", filename),
        os.path.join("/data", filename),
        os.path.join("/data", "weights", filename),
        os.path.join("/app", filename),
        os.path.join("/app/weights", filename),
    ]
    for c in candidates:
        if os.path.exists(c) and os.path.getsize(c) > 0:
            return os.path.abspath(c)

    hf_token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGINGFACE_HUB_TOKEN")
    hf_bucket = os.environ.get("HF_BUCKET_ID", "Fadhlu/botol")
    try:
        from huggingface_hub import HfApi
        api = HfApi()
        dest_local = os.path.join("weights", filename)
        os.makedirs("weights", exist_ok=True)
        api.download_bucket_files(
            bucket_id=hf_bucket,
            files=[(f"weights/{filename}", dest_local)],
            token=hf_token
        )
        if os.path.exists(dest_local) and os.path.getsize(dest_local) > 0:
            return os.path.abspath(dest_local)
    except Exception:
        pass

    return None


def sanitize_json_value(val: Any) -> Any:
    """Membersihkan nilai NaN atau Infinity menjadi None agar valid JSON."""
    if isinstance(val, float):
        if math.isnan(val) or math.isinf(val):
            return None
        return val
    elif isinstance(val, dict):
        return {k: sanitize_json_value(v) for k, v in val.items()}
    elif isinstance(val, (list, tuple)):
        return [sanitize_json_value(v) for v in val]
    elif isinstance(val, np.generic):
        return sanitize_json_value(val.item())
    return val


def extract_raw_url(html_or_url: Optional[str]) -> Optional[str]:
    """Mengekstrak URL dari tag HTML href atau string URL mentah."""
    if not html_or_url:
        return None
    s = str(html_or_url).strip()
    match = re.search(r'href=[\'"]([^\'"]+)[\'"]', s)
    if match:
        return match.group(1)
    if s.startswith("http://") or s.startswith("https://"):
        return s
    return None


def is_jar_product(item_payload: Dict[str, Any]) -> bool:
    """Mendeteksi apakah suatu produk adalah jar (toples) berdasarkan nama atau kategori."""
    pname = str(item_payload.get("ProductName") or "").lower()
    pcat = str(item_payload.get("CategoryName") or "").lower()
    ptype = str(item_payload.get("Type") or "").lower()
    return (pcat == "jar" or ptype == "jar" or "jar" in pname or "toples" in pname)


def clean_base_product_name(product_name: str) -> str:
    """Membersihkan ukuran/volume/leher untuk mendapatkan Base Product Name."""
    s = str(product_name or "").strip()
    s = re.sub(r'\b\d+(\.\d+)?\s*(ml|l|liter|gr|gram|oz|cc)\b|\b\d+[-/]\d+\b|\bD\d+\b', '', s, flags=re.I)
    return re.sub(r'\s+', ' ', s).strip(" ,-_").lower()


def find_siblings_for_top1(
    client: QdrantClient,
    top1_item: Dict[str, Any],
    top1_point_id: Optional[Any],
    detected_type: str,
    total_needed: int = 5
) -> List[Dict[str, Any]]:
    """
    Mencari 5 produk sibling dari hasil Top-1:
    - Jalur 1 (Lexical Siblings): Mengambil produk dengan base name sama (maks 3 jika ada).
    - Jalur 2 (Visual Nearest-Neighbors): Mengambil tetangga vektor terdekat dari Qdrant (mengisi sisa kuota s/d 5).
    Jika Jalur 1 tidak memiliki produk, Jalur 2 mengisi penuh 5 produk.

    STRICT CATEGORY ISOLATION:
    Jika Top-1 adalah Botol, Sibling (Jalur 1 & Jalur 2) WAJIB murni Botol (Jar dilarang masuk).
    Jika Top-1 adalah Jar, Sibling WAJIB murni Jar (Botol dilarang masuk).
    """
    if not client or not top1_item:
        return []

    target_type = detected_type.strip().lower() if detected_type else "bottle"
    target_col = COLLECTION_MAP_V8.get(target_type, "bottle_v7_storage")

    pname = str(top1_item.get("ProductName") or "").strip()
    base_name = clean_base_product_name(pname)
    top1_pname_lower = pname.lower()

    # Tentukan domain top-1: apakah jar atau botol murni
    top1_is_jar = is_jar_product(top1_item) or (target_type == "jar")

    siblings: List[Dict[str, Any]] = []
    seen_names = {top1_pname_lower}
    seen_ids = set()
    if top1_point_id is not None:
        seen_ids.add(top1_point_id)

    # Helper filter kompatibilitas botol vs jar
    def is_compatible_subtype(cand_payload: Dict[str, Any]) -> bool:
        if target_type in ("bottle", "jar"):
            cand_is_jar = is_jar_product(cand_payload)
            if top1_is_jar and not cand_is_jar:
                return False  # Top-1 Jar tapi kandidat Botol -> Tolak
            if not top1_is_jar and cand_is_jar:
                return False  # Top-1 Botol tapi kandidat Jar -> Tolak
        return True

    # -------------------------------------------------------------
    # JALUR 1: LEXICAL SIBLINGS (Base Name sama di koleksi Qdrant)
    # -------------------------------------------------------------
    lexical_candidates = []
    if base_name:
        try:
            scroll_res, _ = client.scroll(
                collection_name=target_col,
                limit=3000,
                with_payload=True,
                with_vectors=False
            )
            for rec in scroll_res:
                cand_payload = rec.payload or {}
                cand_name = str(cand_payload.get("ProductName") or "").strip()
                cand_name_lower = cand_name.lower()
                if not cand_name or cand_name_lower in seen_names:
                    continue

                if not is_compatible_subtype(cand_payload):
                    continue

                if clean_base_product_name(cand_name) == base_name:
                    seen_names.add(cand_name_lower)
                    seen_ids.add(rec.id)
                    lexical_candidates.append({
                        "id": rec.id,
                        "score": 1.0,
                        "sibling_type": "lexical_family",
                        "item": cand_payload
                    })
        except Exception as e_lex:
            print(f"[WARN] Gagal mencari lexical siblings di Qdrant: {e_lex}")

    # Ambil maksimal 3 jika ada
    if lexical_candidates:
        take_lex = min(3, len(lexical_candidates))
        siblings.extend(lexical_candidates[:take_lex])

    # -------------------------------------------------------------
    # JALUR 2: VISUAL NEAREST-NEIGHBORS (Vektor CBIR Qdrant)
    # Mengisi sisa kuota hingga total_needed (misal 5 - 3 = 2, atau 5 jika lexical kosong)
    # -------------------------------------------------------------
    remaining = total_needed - len(siblings)
    if remaining > 0 and top1_point_id is not None:
        try:
            pt_recs = client.retrieve(
                collection_name=target_col,
                ids=[top1_point_id],
                with_vectors=True
            )
            if pt_recs and pt_recs[0].vector is not None:
                pt_vec = pt_recs[0].vector
                query_vec = None
                using_vec = "cbir"
                if isinstance(pt_vec, dict):
                    if "cbir" in pt_vec:
                        query_vec = pt_vec["cbir"]
                        using_vec = "cbir"
                    elif "cbir_global" in pt_vec:
                        query_vec = pt_vec["cbir_global"]
                        using_vec = "cbir_global"
                    elif pt_vec:
                        first_k = next(iter(pt_vec.keys()))
                        query_vec = pt_vec[first_k]
                        using_vec = first_k
                elif isinstance(pt_vec, (list, np.ndarray)):
                    query_vec = list(pt_vec)

                if query_vec is not None:
                    neighbor_hits = safe_query_points(
                        client=client,
                        collection_name=target_col,
                        query_vec=query_vec,
                        using_name=using_vec,
                        limit=remaining + 80,
                        with_payload=True
                    )
                    for hit in neighbor_hits:
                        if hit.id in seen_ids:
                            continue
                        cand_payload = hit.payload or {}
                        cand_name = str(cand_payload.get("ProductName") or "").strip()
                        cand_name_lower = cand_name.lower()
                        if not cand_name or cand_name_lower in seen_names:
                            continue

                        if not is_compatible_subtype(cand_payload):
                            continue

                        seen_names.add(cand_name_lower)
                        seen_ids.add(hit.id)
                        siblings.append({
                            "id": hit.id,
                            "score": round(float(hit.score), 4),
                            "sibling_type": "visual_neighbor",
                            "item": cand_payload
                        })
                        if len(siblings) >= total_needed:
                            break
        except Exception as e_vis:
            print(f"[WARN] Gagal mencari visual neighbor siblings di Qdrant: {e_vis}")

    return siblings[:total_needed]


def format_recommendations(raw_results: List[Dict[str, Any]], top_k: int = FINAL_K) -> List[Dict[str, Any]]:
    """Format hasil rekomendasi untuk dikonsumsi frontend Streamlit & client API."""
    formatted = []
    seen_products = set()
    for r in raw_results:
        item = dict(r.get("item", {})) if r.get("item") else {}
        p_name = str(item.get("ProductName") or "").strip().lower()
        if p_name and p_name in seen_products:
            continue
        if p_name:
            seen_products.add(p_name)

        clean_url = extract_raw_url(item.get("ProductDetailUrl"))
        if clean_url:
            item["clean_detail_url"] = clean_url
            item["sopra_url"] = clean_url

        raw_img = item.get("image_path", "")
        clean_p = raw_img.replace("\\", "/").strip()
        clean_lower = clean_p.lower()

        folder_prefix = "bottles"
        target_ext = ".webp"

        if "/tray/" in clean_lower or clean_lower.startswith("tray/") or "tray" in str(item.get("Type", "")).lower() or "tray" in str(r.get("_route", "")).lower():
            folder_prefix = "tray"
            target_ext = ".webp"
            if not item.get("Type"):
                item["Type"] = "tray"
        elif "/cup/" in clean_lower or clean_lower.startswith("cup/") or "cup" in str(item.get("Type", "")).lower() or "cup" in str(r.get("_route", "")).lower():
            folder_prefix = "cup"
            target_ext = ".webp"
            if not item.get("Type"):
                item["Type"] = "cup"
        elif (
            "/closure/" in clean_lower or "/closeru/" in clean_lower or clean_lower.startswith("closeru/")
            or clean_lower.startswith("closure/") or "closure" in str(item.get("Type", "")).lower()
            or "closeru" in str(item.get("Type", "")).lower() or "closure" in str(r.get("_route", "")).lower()
            or "closeru" in str(r.get("_route", "")).lower() or "closure" in str(item.get("CategoryName", "")).lower()
        ):
            folder_prefix = "Closeru"
            target_ext = ".png"
            if not item.get("Type"):
                item["Type"] = "closure"
        elif "/lid/" in clean_lower or clean_lower.startswith("lid/") or "lid" in str(item.get("Type", "")).lower() or "lid" in str(r.get("_route", "")).lower() or "lid" in str(item.get("CategoryName", "")).lower():
            folder_prefix = "lid"
            target_ext = ".png"
            if not item.get("Type"):
                item["Type"] = "lid"
        else:
            folder_prefix = "bottles"
            target_ext = ".webp"
            if not item.get("Type"):
                item["Type"] = "bottle"

        fn_clean = os.path.basename(clean_p)
        master_stem_clean = re.sub(r'_aug_[a-zA-Z0-9_]+$', '', os.path.splitext(fn_clean)[0])
        sub = os.path.basename(os.path.dirname(clean_p))
        if sub.lower() in ("static", "catalog", "data_botol", "botol", "foto produk", "cup_image", "tray_image", "closeru", "closure", "lid", "tray", "cup", "bottles"):
            sub = None
        sub_part = f"{sub}/" if sub else ""
        bucket_rel = f"{folder_prefix}/{sub_part}{master_stem_clean}{target_ext}"

        item["bucket_image_path"] = bucket_rel
        item["hf_bucket_uri"] = f"hf://buckets/{HF_BUCKET_ID}/{bucket_rel}"

        resolved_img = resolve_image_path(raw_img) or resolve_image_path(bucket_rel)
        if resolved_img and os.path.exists(resolved_img):
            item["local_image_path"] = resolved_img
            try:
                rel_static = os.path.relpath(resolved_img, ".").replace("\\", "/")
                if not rel_static.startswith("/"):
                    rel_static = "/" + rel_static
                item["catalog_image_url"] = rel_static
            except Exception:
                item["catalog_image_url"] = f"/api/v8/image/{bucket_rel}"
        else:
            item["catalog_image_url"] = f"/api/v8/image/{bucket_rel}"

        formatted.append({
            "id": r.get("id"),
            "score": r.get("score"),
            "route": r.get("_route"),
            "sibling_type": r.get("sibling_type"),
            "item": item
        })
        if len(formatted) >= top_k:
            break
    return formatted


def decode_image_bytes_or_string(raw_val: Any) -> Optional[np.ndarray]:
    """Universal Decoder: bytes, HTTP/HTTPS URL, base64 data URI, pure base64, path file lokal."""
    if raw_val is None:
        return None
    if isinstance(raw_val, (bytes, bytearray)):
        return cv2.imdecode(np.frombuffer(raw_val, np.uint8), cv2.IMREAD_UNCHANGED)
    if not isinstance(raw_val, str):
        return None

    raw_img = raw_val.strip()
    if raw_img.startswith("="):
        raw_img = raw_img.lstrip("=").strip()
    raw_img = raw_img.strip("'\"")
    if not raw_img:
        return None

    url_match = re.search(r"https?://[^\s'\"<>]+", raw_img)
    if url_match:
        target_url = url_match.group(0)
        try:
            resp = requests.get(target_url, timeout=15, headers={"User-Agent": "PackagingRecommendation/8.0"})
            if resp.status_code == 200:
                return cv2.imdecode(np.frombuffer(resp.content, np.uint8), cv2.IMREAD_UNCHANGED)
        except Exception as e:
            print(f"[WARN] Gagal download dari URL {target_url}: {e}")

    if "data:image" in raw_img and "," in raw_img:
        b64_part = raw_img.split(",", 1)[1]
        pad_needed = len(b64_part) % 4
        if pad_needed:
            b64_part += "=" * (4 - pad_needed)
        try:
            decoded = base64.b64decode(b64_part)
            return cv2.imdecode(np.frombuffer(decoded, np.uint8), cv2.IMREAD_UNCHANGED)
        except Exception:
            pass

    if os.path.exists(raw_img) and os.path.isfile(raw_img):
        try:
            return cv2.imread(raw_img, cv2.IMREAD_UNCHANGED)
        except Exception:
            pass

    try:
        pad_needed = len(raw_img) % 4
        padded_b64 = raw_img + ("=" * (4 - pad_needed) if pad_needed else "")
        decoded = base64.b64decode(padded_b64)
        res = cv2.imdecode(np.frombuffer(decoded, np.uint8), cv2.IMREAD_UNCHANGED)
        if res is not None:
            return res
    except Exception:
        pass

    return None


def run_v8_pipeline_on_image(
    img_bgr: np.ndarray,
    type_override: Optional[str] = None,
    subtype_override: Optional[str] = None,
    top_k: int = FINAL_K
) -> Dict[str, Any]:
    """Eksekusi Pipeline v8 Lengkap dalam torch.inference_mode."""
    t_start = time.perf_counter()
    with torch.inference_mode():
        return _run_pipeline_core(img_bgr, type_override, subtype_override, top_k, t_start)


def _run_pipeline_core(
    img_bgr: np.ndarray,
    type_override: Optional[str] = None,
    subtype_override: Optional[str] = None,
    top_k: int = FINAL_K,
    t_start: float = 0.0
) -> Dict[str, Any]:
    if t_start <= 0.0:
        t_start = time.perf_counter()
    stage_timings: Dict[str, float] = {}

    t_sub = time.perf_counter()
    raw_mask = None
    if len(img_bgr.shape) == 3 and img_bgr.shape[2] == 4:
        alpha = img_bgr[:, :, 3]
        if np.sum(alpha == 0) > 100:
            raw_mask = (alpha > 10).astype(np.uint8) * 255
            bgr_3ch = img_bgr[:, :, :3].copy()
            bgr_3ch[alpha < 10] = (255, 255, 255)
            img_bgr = bgr_3ch
        else:
            img_bgr = img_bgr[:, :, :3]

    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    H_orig, W_orig = img_rgb.shape[:2]

    tbir_proc = MODELS.get("tbir_processor")
    tbir_mod = MODELS.get("tbir_model")
    dino_model = MODELS.get("dino")
    stage_timings["preprocess"] = round((time.perf_counter() - t_sub) * 1000.0, 2)

    # STAGE 1: SIGLIP ZERO-SHOT CATEGORIZATION
    t_sub = time.perf_counter()
    if type_override:
        detected_type = type_override.lower().strip()
        cat_conf = 1.0
        cat_scores = {detected_type: 1.0}
        tier_tag = "Override"
        has_accessory_assembly = False
    elif subtype_override:
        sub_c = subtype_override.lower().strip()
        norm_sub = TRAY_KEY_ALIAS.get(sub_c, sub_c)
        norm_jar = JAR_KEY_ALIAS.get(sub_c, sub_c)
        norm_cup = CUP_KEY_ALIAS.get(sub_c, sub_c)
        if norm_sub in TRAY_INTENT_BM25_QUERY or norm_sub == "clean_empty_tray":
            detected_type = "tray"
            cat_conf = 1.0
            cat_scores = {"tray": 1.0}
            tier_tag = "Override (via SubType)"
            has_accessory_assembly = False
        elif norm_jar in JAR_SPECIFIC_DOMAINS or sub_c in ("jar", "toples"):
            detected_type = "jar"
            cat_conf = 1.0
            cat_scores = {"jar": 1.0}
            tier_tag = "Override (via Jar SubType)"
            has_accessory_assembly = False
        elif norm_cup in CUP_SUBTYPES or sub_c in CUP_GENERAL_BEVERAGE_TERMS:
            detected_type = "cup"
            cat_conf = 1.0
            cat_scores = {"cup": 1.0}
            tier_tag = "Override (via Cup SubType)"
            has_accessory_assembly = False
        elif sub_c in BOTTLE_FUNCTION_DOMAINS or sub_c in BOTTLE_FUNCTION_KEYWORDS or sub_c in ("bottle", "clean_empty_container"):
            detected_type = "bottle"
            cat_conf = 1.0
            cat_scores = {detected_type: 1.0}
            tier_tag = "Override (via SubType)"
            has_accessory_assembly = False
        else:
            sig_res = classify_packaging_type_siglip(
                img_rgb=img_rgb,
                tbir_processor=tbir_proc,
                tbir_model=tbir_mod,
                device=DEVICE
            )
            detected_type, cat_conf, cat_scores, tier_tag, has_accessory_assembly = sig_res
    else:
        sig_res = classify_packaging_type_siglip(
            img_rgb=img_rgb,
            tbir_processor=tbir_proc,
            tbir_model=tbir_mod,
            device=DEVICE
        )
        detected_type, cat_conf, cat_scores, tier_tag, has_accessory_assembly = sig_res
    stage_timings["stage1_categorization"] = round((time.perf_counter() - t_sub) * 1000.0, 2)

    # STAGE 2: FOCUSED YOLO-WORLD LOCALIZATION
    t_sub = time.perf_counter()
    det_box = None
    yolo_conf = 0.0
    detected_class = detected_type
    detection_method = "yolo_focused"
    detected_container_hint = None

    if "yolo" in MODELS:
        try:
            img_area = float(H_orig * W_orig)
            def box_rank(b):
                cf = float(b.conf[0].item())
                xy = b.xyxy[0].cpu().numpy()
                ar = max(1.0, float((xy[2] - xy[0]) * (xy[3] - xy[1])))
                return cf * ((ar / img_area) ** 0.3)

            if detected_type in ("closure", "lid") and not type_override:
                if detected_type == "closure":
                    check_container_classes = FOCUSED_YOLO_CLASSES["bottle"][:4] + FOCUSED_YOLO_CLASSES["jar"][:3]
                    check_accessory_classes = FOCUSED_YOLO_CLASSES["closure"]
                else:
                    check_container_classes = FOCUSED_YOLO_CLASSES["cup"][:3] + FOCUSED_YOLO_CLASSES["tray"][:3]
                    check_accessory_classes = FOCUSED_YOLO_CLASSES["lid"]

                all_check_classes = check_accessory_classes + check_container_classes
                MODELS["yolo"].set_classes(all_check_classes)
                dual_res = MODELS["yolo"].predict(img_rgb, conf=0.02, imgsz=640, verbose=False)

                found_container_b = None
                found_accessory_b = None

                if dual_res and len(dual_res[0].boxes) > 0:
                    for b in dual_res[0].boxes:
                        cls_idx = int(b.cls[0].item())
                        cls_name = MODELS["yolo"].names[cls_idx]
                        if cls_name in check_container_classes:
                            if found_container_b is None or box_rank(b) > box_rank(found_container_b):
                                found_container_b = b
                        elif cls_name in check_accessory_classes:
                            if found_accessory_b is None or box_rank(b) > box_rank(found_accessory_b):
                                found_accessory_b = b

                is_container_assembly = False
                if found_container_b is not None:
                    c_xy = found_container_b.xyxy[0].cpu().numpy()
                    c_h = c_xy[3] - c_xy[1]
                    cls_idx = int(found_container_b.cls[0].item())
                    container_cls_name = MODELS["yolo"].names[cls_idx].lower()
                    if "jar" in container_cls_name:
                        detected_container_hint = "jar"
                    elif any(w in container_cls_name for w in ["bottle", "liquid", "container"]):
                        detected_container_hint = "bottle"
                    elif "tray" in container_cls_name:
                        detected_container_hint = "tray"
                    elif "cup" in container_cls_name:
                        detected_container_hint = "cup"

                    if found_accessory_b is not None:
                        a_xy = found_accessory_b.xyxy[0].cpu().numpy()
                        a_h = a_xy[3] - a_xy[1]
                        if c_h >= a_h * 1.25:
                            is_container_assembly = True
                    else:
                        is_container_assembly = True

                    if is_container_assembly:
                        det_box = c_xy
                        yolo_conf = float(found_container_b.conf[0].item())
                        detected_class = MODELS["yolo"].names[int(found_container_b.cls[0].item())]
                        if detected_type == "closure":
                            detected_type = "jar" if "jar" in detected_class.lower() else "bottle"
                        else:
                            detected_type = "tray" if "tray" in detected_class.lower() else "cup"
                        cat_scores[detected_type] = max(cat_scores.get(detected_type, 0.0), 0.88)
                        cat_conf = max(cat_conf, yolo_conf)
                        has_accessory_assembly = True
                        detection_method = "yolo_container_verified_gate"
                        tier_tag = f"Container Verified ({detected_type.capitalize()} with Accessory)"

                if not is_container_assembly and found_accessory_b is not None:
                    a_xy = found_accessory_b.xyxy[0].cpu().numpy()
                    ax1, ay1, ax2, ay2 = a_xy
                    a_h = ay2 - ay1
                    a_w = ax2 - ax1
                    top_ratio = ay1 / max(1.0, float(H_orig))
                    height_ratio = a_h / max(1.0, float(H_orig))
                    space_below = (H_orig - ay2) / max(1.0, float(H_orig))
                    img_ar = float(H_orig) / max(1.0, float(W_orig))

                    if top_ratio <= 0.28 and height_ratio <= 0.35 and space_below >= 0.45 and img_ar >= 0.95:
                        is_container_assembly = True
                        det_box = np.array([
                            max(0, int(ax1 - a_w * 1.2)),
                            max(0, int(ay1 - 5)),
                            min(W_orig, int(ax2 + a_w * 1.2)),
                            min(H_orig, int(H_orig * 0.95))
                        ], dtype=np.float32)
                        yolo_conf = float(found_accessory_b.conf[0].item())
                        detected_class = "transparent packaging container"
                        if detected_type == "closure":
                            detected_type = "bottle"
                            detected_container_hint = "bottle"
                        else:
                            detected_type = "cup"
                            detected_container_hint = "cup"
                        cat_scores[detected_type] = max(cat_scores.get(detected_type, 0.0), 0.85)
                        cat_conf = max(cat_conf, yolo_conf)
                        has_accessory_assembly = True
                        detection_method = "spatial_top_cap_anchor_gate"
                        tier_tag = f"Top-Cap Assembly Verified ({detected_type.capitalize()})"

                if not is_container_assembly and found_accessory_b is not None:
                    det_box = found_accessory_b.xyxy[0].cpu().numpy()
                    yolo_conf = float(found_accessory_b.conf[0].item())
                    detected_class = MODELS["yolo"].names[int(found_accessory_b.cls[0].item())]
                    detection_method = "yolo_standalone_accessory"

            if det_box is None:
                focused_classes = get_focused_yolo_classes(detected_type)
                MODELS["yolo"].set_classes(focused_classes)

                results = MODELS["yolo"].predict(img_rgb, conf=0.03, imgsz=640, verbose=False)
                if results and len(results[0].boxes) > 0:
                    best_b = max(results[0].boxes, key=box_rank)
                    det_box = best_b.xyxy[0].cpu().numpy()
                    yolo_conf = float(best_b.conf[0].item())
                    detected_class = MODELS["yolo"].names[int(best_b.cls[0].item())]
                else:
                    from .taxonomy import FALLBACK_CONTAINER_CLASSES
                    MODELS["yolo"].set_classes(FALLBACK_CONTAINER_CLASSES)
                    fb_res = MODELS["yolo"].predict(img_rgb, conf=0.02, imgsz=640, verbose=False)
                    if fb_res and len(fb_res[0].boxes) > 0:
                        best_b = max(fb_res[0].boxes, key=box_rank)
                        det_box = best_b.xyxy[0].cpu().numpy()
                        yolo_conf = float(best_b.conf[0].item())
                        detected_class = MODELS["yolo"].names[int(best_b.cls[0].item())]
                        detection_method = "yolo_generic_fallback"
        except Exception as e:
            print(f"[WARN] Error Focused YOLO-World: {e}")
    stage_timings["stage2_yolo_detection"] = round((time.perf_counter() - t_sub) * 1000.0, 2)

    # STAGE 3: SEGMENTASI MOBILESAM
    t_sub = time.perf_counter()
    if raw_mask is None and "sam" in MODELS:
        try:
            if det_box is not None:
                sam_res = MODELS["sam"].predict(img_rgb, bboxes=[det_box], imgsz=384, verbose=False)
                if sam_res and sam_res[0].masks is not None:
                    m_cand = (sam_res[0].masks.data[0].cpu().numpy() > 0).astype(np.uint8) * 255
                    if np.sum(m_cand > 0) > 100:
                        raw_mask = m_cand
            else:
                pts = [
                    [W_orig // 2, H_orig // 2],
                    [5, 5],
                    [W_orig - 5, 5],
                    [5, H_orig - 5],
                    [W_orig - 5, H_orig - 5]
                ]
                lbls = [1, 0, 0, 0, 0]
                sam_res = MODELS["sam"].predict(img_rgb, points=pts, labels=lbls, imgsz=384, verbose=False)
                if sam_res and sam_res[0].masks is not None:
                    m_cand = (sam_res[0].masks.data[0].cpu().numpy() > 0).astype(np.uint8) * 255
                    if np.sum(m_cand > 0) > 100:
                        raw_mask = m_cand
                        detection_method = "sam_center_point_fallback"
        except Exception as e:
            print(f"[WARN] MobileSAM gagal: {e}")

    if raw_mask is None or np.sum(raw_mask > 0) < 100:
        _, raw_mask = get_mask_from_no_bg(img_rgb)
        detection_method = "otsu_contrast_fallback"

    clean_m = clean_mask(raw_mask)

    if det_box is None:
        cnts, _ = cv2.findContours(clean_m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if cnts:
            c = max(cnts, key=cv2.contourArea)
            bx, by, bw, bh = cv2.boundingRect(c)
            det_box = np.array([bx, by, bx + bw, by + bh], dtype=np.float32)
        else:
            det_box = np.array([int(W_orig * 0.02), int(H_orig * 0.02), int(W_orig * 0.98), int(H_orig * 0.98)], dtype=np.float32)
    stage_timings["stage3_sam_segmentation"] = round((time.perf_counter() - t_sub) * 1000.0, 2)

    # STAGE 4: GEOMETRY SANITY INSPECTOR
    t_sub = time.perf_counter()
    geom_info = inspect_packaging_geometry(detected_type, det_box, clean_m)
    ar_val = float(geom_info.get("aspect_ratio") or 1.0)

    if not type_override and detected_type == "lid" and ar_val >= 0.80:
        detected_type = "cup"
        cat_conf = max(cat_conf, 0.80)
        geom_info = inspect_packaging_geometry(detected_type, det_box, clean_m)
    elif not type_override and detected_type == "lid" and cat_scores.get("tray", 0.0) >= 0.15 and ar_val <= 0.85:
        detected_type = "tray"
        cat_conf = max(cat_conf, 0.80)
        geom_info = inspect_packaging_geometry(detected_type, det_box, clean_m)
    elif not type_override and detected_type in ("closure", "lid") and ar_val >= 1.35 and cat_scores.get("cup", 0.0) < 0.20:
        detected_type = "bottle"
        cat_conf = max(cat_conf, 0.80)
        geom_info = inspect_packaging_geometry(detected_type, det_box, clean_m)
    elif not type_override and detected_type == "tray" and ar_val >= 1.65:
        detected_type = "bottle"
        cat_conf = max(cat_conf, 0.80)
        geom_info = inspect_packaging_geometry(detected_type, det_box, clean_m)
    elif not type_override and detected_type == "cup" and ar_val >= 1.75:
        detected_type = "bottle"
        cat_conf = max(cat_conf, 0.85)
        geom_info = inspect_packaging_geometry(detected_type, det_box, clean_m)

    mask_nohands = refine_mask_remove_hands(clean_m, det_box, detected_type)

    cutout_b64 = None
    try:
        cutout_rgba = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2RGBA)
        cutout_rgba[:, :, 3] = mask_nohands
        _, png_buf = cv2.imencode(".png", cv2.cvtColor(cutout_rgba, cv2.COLOR_RGBA2BGRA))
        cutout_b64 = "data:image/png;base64," + base64.b64encode(png_buf).decode("utf-8")
    except Exception as e:
        print(f"[WARN] Gagal membuat background removal: {e}")
    stage_timings["stage4_geometry_refinement"] = round((time.perf_counter() - t_sub) * 1000.0, 2)

    # STAGE 5: EKSTRAKSI FITUR V8
    t_sub = time.perf_counter()
    feat_res = extract_pipeline_v8_features(
        img_rgb=img_rgb,
        mask_clean=mask_nohands,
        detected_type=detected_type,
        dino_model=dino_model,
        tbir_processor=tbir_proc,
        tbir_model=tbir_mod
    )
    stage_timings["stage5_feature_extraction"] = round((time.perf_counter() - t_sub) * 1000.0, 2)

    # STAGE 6: INTENT & SUBTYPE CLASSIFICATION
    t_sub = time.perf_counter()
    bottle_intent = "clean_empty_container"
    bottle_intent_conf = 1.0
    bottle_intent_scores = {}
    sub_type = "bottle"
    jar_conf = 0.0
    mouth_ratio = 1.0
    jar_meta = {}
    if detected_type in ("bottle", "jar"):
        sub_clean = (subtype_override or "").lower().strip()
        norm_jar_intent = JAR_KEY_ALIAS.get(sub_clean, sub_clean)
        if detected_type == "jar" or sub_clean in ("jar", "toples") or norm_jar_intent in JAR_SPECIFIC_DOMAINS:
            sub_type = "jar"
            jar_conf = 1.0
            mouth_ratio = 1.0
            jar_meta = {"manual_override": True, "source": "type_override" if detected_type == "jar" else "subtype_override"}
        elif sub_clean == "bottle":
            sub_type = "bottle"
            jar_conf = 0.0
            mouth_ratio = 0.5
            jar_meta = {"manual_override": True, "source": "subtype_override"}
        else:
            sub_type, jar_conf, mouth_ratio, jar_meta = detect_bottle_or_jar_subtype(
                img_rgb=img_rgb,
                mask=mask_nohands,
                tbir_processor=tbir_proc,
                tbir_model=tbir_mod,
                device=DEVICE
            )

        if norm_jar_intent in BOTTLE_FUNCTION_DOMAINS or norm_jar_intent in BOTTLE_FUNCTION_KEYWORDS:
            bottle_intent = norm_jar_intent
            bottle_intent_conf = 1.0
            bottle_intent_scores = {norm_jar_intent: 1.0}
        elif sub_clean in BOTTLE_FUNCTION_DOMAINS or sub_clean in BOTTLE_FUNCTION_KEYWORDS:
            bottle_intent = sub_clean
            bottle_intent_conf = 1.0
            bottle_intent_scores = {bottle_intent: 1.0}
        else:
            bottle_intent, bottle_intent_conf, bottle_intent_scores = classify_bottle_function_intent(
                img_rgb=img_rgb,
                tbir_processor=tbir_proc,
                tbir_model=tbir_mod,
                device=DEVICE
            )

    tray_intent = "clean_empty_tray"
    tray_intent_conf = 1.0
    tray_intent_scores = {}
    if detected_type == "tray":
        sub_clean = (subtype_override or "").lower().strip()
        norm_tray_intent = TRAY_KEY_ALIAS.get(sub_clean, sub_clean) if sub_clean else ""
        if norm_tray_intent in TRAY_INTENT_BM25_QUERY or norm_tray_intent == "clean_empty_tray":
            tray_intent = norm_tray_intent
            tray_intent_conf = 1.0
            tray_intent_scores = {tray_intent: 1.0}
            semantic_intent = tray_intent
            intent_conf = 1.0
        else:
            tray_intent, tray_intent_conf, tray_intent_scores = detect_semantic_intent(img_rgb)
            if tray_intent != "clean_empty_tray" and tray_intent_conf >= 0.35:
                semantic_intent = tray_intent
                intent_conf = tray_intent_conf
            else:
                semantic_intent = "clean_empty_tray"
                intent_conf = tray_intent_conf if tray_intent == "clean_empty_tray" else 1.0
    else:
        semantic_intent = "clean_empty_tray"
        intent_conf = 1.0

    if detected_type == "cup":
        sub_clean = (subtype_override or "").lower().strip()
        norm_cup = CUP_KEY_ALIAS.get(sub_clean, sub_clean)
        if norm_cup in CUP_SUBTYPES:
            sub_type = norm_cup
        else:
            meta = feat_res.get("meta") or {}
            upright_m = meta.get("upright_mask")
            c_u = False
            geom_ar = geom_info.get("aspect_ratio") or 1.5
            shape_tag = geom_info.get("shape_tag") or "standard"
            if upright_m is not None:
                h_m, _ = upright_m.shape[:2]
                bot_crop = upright_m[int(h_m * 0.85):, :]
                c_bot, _ = cv2.findContours(bot_crop, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                if c_bot:
                    c_max = max(c_bot, key=cv2.contourArea)
                    hull = cv2.convexHull(c_max)
                    c_area = float(cv2.contourArea(c_max))
                    h_area = float(cv2.contourArea(hull)) if len(hull) > 2 else c_area
                    solidity = c_area / max(1.0, h_area)
                    if solidity < 0.88:
                        c_u = True
            if c_u:
                sub_type = "u_shape"
            elif geom_ar <= 1.15 or shape_tag == "dessert_pudding_cup":
                sub_type = "yogurt_cup"
            else:
                sub_type = "flat_bottom"

    if detected_type in ("closure", "lid", "closeru") and subtype_override:
        sub_clean = subtype_override.lower().strip()
        if sub_clean in ("bottle", "jar", "cup", "tray"):
            detected_container_hint = sub_clean

    if detected_type in ("bottle", "jar"):
        detected_container_hint = "jar" if (detected_type == "jar" or sub_type == "jar") else "bottle"
    stage_timings["stage6_intent_subtype"] = round((time.perf_counter() - t_sub) * 1000.0, 2)

    # STAGE 7: RETRIEVAL & SEARCH QDRANT
    t_sub = time.perf_counter()
    client = get_qdrant_client()
    recommendations = []
    if client is not None:
        raw_recs = query_qdrant_type_aware_v8(
            client=client,
            feat_res=feat_res,
            detected_type=detected_type,
            top_k=top_k,
            semantic_intent=semantic_intent,
            bottle_intent=bottle_intent,
            bottle_intent_conf=bottle_intent_conf,
            sub_type=sub_type,
            mouth_ratio=mouth_ratio,
            container_type=detected_container_hint
        )
        recommendations = format_recommendations(raw_recs, top_k=top_k)
    stage_timings["stage7_qdrant_search"] = round((time.perf_counter() - t_sub) * 1000.0, 2)

    # STAGE 8: GUARDIAN FALLBACK (DUAL ROUTE)
    t_sub = time.perf_counter()
    is_composite_dual_route = False
    companion_category = COMPANION_CATEGORY_MAP.get(detected_type, "closure")
    companion_recommendations = []
    subcrops_b64 = {}

    should_trigger_dual = False
    if detected_type in ("bottle", "jar"):
        should_trigger_dual = bool(has_accessory_assembly or (cat_scores.get("closure", 0.0) >= 0.12))
        companion_category = "closure"
    elif detected_type in ("cup", "tray"):
        should_trigger_dual = bool(has_accessory_assembly or (cat_scores.get("lid", 0.0) >= 0.12))
        companion_category = "lid"
    elif detected_type in ("closure", "lid"):
        body_score_sum = cat_scores.get("bottle", 0.0) + cat_scores.get("cup", 0.0) + cat_scores.get("tray", 0.0)
        should_trigger_dual = bool(body_score_sum >= 0.12 or detected_container_hint is not None)
        if detected_type == "closure":
            companion_category = detected_container_hint if (detected_container_hint in ("bottle", "jar")) else "bottle"
        else:
            companion_category = detected_container_hint if (detected_container_hint in ("cup", "tray")) else ("cup" if cat_scores.get("cup", 0.0) >= cat_scores.get("tray", 0.0) else "tray")

    if should_trigger_dual and client is not None:
        try:
            subcrop_res = extract_composite_subcrops(img_rgb, det_box, detected_type)
            is_composite_dual_route = True

            for crop_key, crop_arr in [("body_crop", subcrop_res["raw_body_crop"]), ("accessory_crop", subcrop_res["raw_accessory_crop"])]:
                try:
                    _, c_buf = cv2.imencode(".jpg", cv2.cvtColor(crop_arr, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 85])
                    subcrops_b64[crop_key] = "data:image/jpeg;base64," + base64.b64encode(c_buf).decode("utf-8")
                except Exception:
                    pass

            if detected_type in ("bottle", "jar", "cup", "tray"):
                comp_crop = subcrop_res["accessory_crop"]
                mask_comp = np.ones((comp_crop.shape[0], comp_crop.shape[1]), dtype=np.uint8) * 255
                feat_comp = extract_pipeline_v8_features(
                    img_rgb=comp_crop,
                    mask_clean=mask_comp,
                    detected_type=companion_category,
                    dino_model=dino_model,
                    tbir_processor=tbir_proc,
                    tbir_model=tbir_mod
                )
                parent_container = "jar" if (detected_type == "bottle" and sub_type == "jar") else detected_type
                raw_comp_recs = query_qdrant_type_aware_v8(
                    client=client,
                    feat_res=feat_comp,
                    detected_type=companion_category,
                    top_k=top_k,
                    container_type=parent_container
                )
                companion_recommendations = format_recommendations(raw_comp_recs, top_k=top_k)
            else:
                comp_crop = subcrop_res["body_crop"]
                mask_comp = np.ones((comp_crop.shape[0], comp_crop.shape[1]), dtype=np.uint8) * 255
                feat_comp = extract_pipeline_v8_features(
                    img_rgb=comp_crop,
                    mask_clean=mask_comp,
                    detected_type=companion_category,
                    dino_model=dino_model,
                    tbir_processor=tbir_proc,
                    tbir_model=tbir_mod
                )
                comp_intent = "clean_empty_container"
                comp_intent_conf = 1.0
                comp_sub_type = companion_category
                comp_mouth_ratio = 1.0
                if companion_category in ("bottle", "jar"):
                    comp_intent, comp_intent_conf, _ = classify_bottle_function_intent(
                        img_rgb=comp_crop,
                        tbir_processor=tbir_proc,
                        tbir_model=tbir_mod,
                        device=DEVICE
                    )
                    comp_sub_type, _, comp_mouth_ratio, _ = detect_bottle_or_jar_subtype(
                        img_rgb=comp_crop,
                        mask=mask_comp,
                        tbir_processor=tbir_proc,
                        tbir_model=tbir_mod,
                        device=DEVICE
                    )

                raw_comp_recs = query_qdrant_type_aware_v8(
                    client=client,
                    feat_res=feat_comp,
                    detected_type=companion_category,
                    top_k=top_k,
                    bottle_intent=comp_intent,
                    bottle_intent_conf=comp_intent_conf,
                    sub_type=comp_sub_type,
                    mouth_ratio=comp_mouth_ratio
                )
                companion_recommendations = format_recommendations(raw_comp_recs, top_k=top_k)
        except Exception as e:
            print(f"[WARN] Guardian Fallback Dual Route eksekusi gagal: {e}")
    stage_timings["stage8_guardian_dual_route"] = round((time.perf_counter() - t_sub) * 1000.0, 2)

    # STAGE 9: SIBLINGS INJECTION FOR TOP-1 (Lexical + Visual Nearest-Neighbor)
    t_sub = time.perf_counter()
    top1_siblings = []
    if recommendations and client is not None:
        try:
            top1_rec = recommendations[0]
            top1_item = top1_rec.get("item", {})
            top1_id = top1_rec.get("id")
            raw_sibs = find_siblings_for_top1(
                client=client,
                top1_item=top1_item,
                top1_point_id=top1_id,
                detected_type=detected_type,
                total_needed=5
            )
            top1_siblings = format_recommendations(raw_sibs, top_k=len(raw_sibs))
        except Exception as e_sib:
            print(f"[WARN] Error saat ekstraksi siblings top-1: {e_sib}")
    stage_timings["stage9_top1_siblings"] = round((time.perf_counter() - t_sub) * 1000.0, 2)

    latency_ms = round((time.perf_counter() - t_start) * 1000.0, 1)
    summary_str = " | ".join(f"{k}: {v}ms" for k, v in stage_timings.items())
    print(f"[TIMER v8] Total: {latency_ms}ms | {summary_str}")

    return sanitize_json_value({
        "status": "success",
        "pipeline_version": "v8",
        "qdrant_status": "connected" if client is not None else "disconnected",
        "qdrant_error": MODELS.get("qdrant_error"),
        "latency_ms": latency_ms,
        "stage_timings_ms": stage_timings,
        "routing": {
            "routed_category": "jar" if (detected_type in ("bottle", "jar") and (detected_type == "jar" or sub_type == "jar")) else detected_type,
            "master_category": "bottle" if detected_type == "jar" else detected_type,
            "sub_type": (bottle_intent if (detected_type in ("bottle", "jar") and bottle_intent != "clean_empty_container") else sub_type) if detected_type in ("bottle", "jar") else (sub_type if detected_type == "cup" else (semantic_intent if detected_type == "tray" else None)),
            "subtype_override": subtype_override,
            "jar_confidence": round(jar_conf, 3) if detected_type in ("bottle", "jar") else None,
            "mouth_ratio": round(mouth_ratio, 3) if detected_type in ("bottle", "jar") else None,
            "router_model": "SigLIP (Zero-Shot Image-to-Text) + Native Mouth-to-Body Geometry",
            "confidence": round(cat_conf, 3),
            "all_scores": {k: round(v, 4) for k, v in cat_scores.items()},
            "active_route": (
                f"Rute B ({TRAY_DOMAIN_TITLES.get(semantic_intent, semantic_intent)} TBIR + BM25)"
                if (detected_type == "tray" and semantic_intent in TRAY_INTENT_BM25_QUERY) else (
                    "Rute A (Visual Clean CBIR)" if detected_type == "tray" else (
                        f"Rute Jar Toples Bermulut Lebar ({BOTTLE_DOMAIN_TITLES.get(bottle_intent, bottle_intent)})"
                        if (detected_type in ("bottle", "jar") and (detected_type == "jar" or sub_type == "jar"))
                        else (
                            f"Rute Fungsional Botol ({BOTTLE_DOMAIN_TITLES.get(bottle_intent, bottle_intent)})"
                            if (detected_type == "bottle" and bottle_intent != "clean_empty_container" and bottle_intent_conf >= 0.35)
                            else (
                                "Rute Visual Monolithic 1600-d" if detected_type in ("bottle", "jar") else (
                                    f"Rute Dual-Zone Cup 1550-d ({str(sub_type or 'Rim + Base').replace('_', ' ').title()})" if detected_type == "cup" else f"{detected_type.capitalize()} Pipeline"
                                )
                            )
                        )
                    )
                )
            )
        },
        "detection": {
            "method": detection_method,
            "detected_class": detected_class,
            "confidence": round(yolo_conf, 3),
            "bbox": [int(x) for x in det_box] if det_box is not None else None,
            "shape_descriptor": geom_info.get("shape_tag"),
            "aspect_ratio": geom_info.get("aspect_ratio"),
            "taper": geom_info.get("taper"),
            "cutout_image_b64": cutout_b64
        },
        "semantic_intent": {
            "intent": semantic_intent,
            "title": TRAY_DOMAIN_TITLES.get(semantic_intent, semantic_intent),
            "confidence": round(intent_conf, 3),
            "scores": {k: round(v, 4) for k, v in tray_intent_scores.items()}
        } if detected_type == "tray" else None,
        "bottle_function_intent": {
            "intent": bottle_intent,
            "title": BOTTLE_DOMAIN_TITLES.get(bottle_intent, bottle_intent),
            "confidence": round(bottle_intent_conf, 3),
            "scores": {k: round(v, 4) for k, v in bottle_intent_scores.items()}
        } if detected_type in ("bottle", "jar") else None,
        "jar_subtype_info": {
            "sub_type": sub_type,
            "jar_confidence": round(jar_conf, 3),
            "mouth_ratio": round(mouth_ratio, 3),
            "meta": jar_meta
        } if detected_type in ("bottle", "jar") else None,
        "is_composite_dual_route": is_composite_dual_route,
        "companion_category": companion_category if is_composite_dual_route else None,
        "companion_recommendations_count": len(companion_recommendations),
        "companion_recommendations": companion_recommendations,
        "composite_crops_b64": subcrops_b64 if is_composite_dual_route else None,
        "top1_siblings_count": len(top1_siblings),
        "top1_siblings": top1_siblings,
        "recommendations_count": len(recommendations),
        "recommendations": recommendations
    })


def extract_and_index_new_product(payload_data: Dict[str, Any]) -> Dict[str, Any]:
    """Ekstraksi Fitur & Indexing Produk Baru (Bypass Detection & Segmentation)."""
    from rank_bm25 import BM25Okapi

    t_start = time.perf_counter()
    stage_timings: Dict[str, float] = {}

    t_stage = time.perf_counter()
    client = get_qdrant_client()
    if client is None:
        raise HTTPException(
            status_code=503,
            detail=f"Database Qdrant tidak terhubung: {MODELS.get('qdrant_error')}"
        )

    dino_model = MODELS.get("dino")
    tbir_processor = MODELS.get("tbir_processor")
    tbir_model = MODELS.get("tbir_model")
    if dino_model is None or tbir_processor is None or tbir_model is None:
        raise HTTPException(
            status_code=500,
            detail="Model vision DINOv2 atau SigLIP belum siap di memori."
        )

    raw_cat = str(payload_data.get("CategoryName") or payload_data.get("category") or "").strip()
    raw_type = str(payload_data.get("Type") or payload_data.get("type") or "").strip()
    lookup_key = (raw_type or raw_cat or "bottle").lower()

    if lookup_key in ("bottle", "jar"):
        target_col = "bottle_v7_storage"
        pipeline_type = "bottle"
        default_type = "bottle"
    elif lookup_key == "cup":
        target_col = "cup_v6_storage"
        pipeline_type = "cup"
        default_type = "cup"
    elif lookup_key == "tray":
        target_col = "tray_v6_storage"
        pipeline_type = "tray"
        default_type = "tray"
    elif lookup_key in ("closure", "closeru"):
        target_col = "closure_v1_storage"
        pipeline_type = "closure"
        default_type = "closure"
    elif lookup_key == "lid":
        target_col = "lid_v1_storage"
        pipeline_type = "lid"
        default_type = "lid"
    else:
        target_col = COLLECTION_MAP_V8.get(lookup_key, "bottle_v7_storage")
        pipeline_type = "bottle"
        default_type = "bottle"

    if payload_data.get("collection_name"):
        target_col = str(payload_data["collection_name"]).strip()
    elif payload_data.get("target_collection"):
        target_col = str(payload_data["target_collection"]).strip()

    other_images = (
        payload_data.get("OtherImages")
        or payload_data.get("otherimages")
        or payload_data.get("other_images")
        or payload_data.get("images")
    )

    if isinstance(other_images, str):
        clean_str = other_images.strip()
        if clean_str.startswith("[") and clean_str.endswith("]"):
            try:
                other_images = json.loads(clean_str)
            except Exception:
                other_images = [s.strip() for s in clean_str.strip("[]").split(",") if s.strip()]
        else:
            other_images = [s.strip() for s in clean_str.split(",") if s.strip()]

    if not other_images:
        single = payload_data.get("image") or payload_data.get("image_url")
        if single:
            other_images = [single]
        else:
            raise HTTPException(
                status_code=400,
                detail="Field 'OtherImages' wajib disertakan dan tidak boleh kosong."
            )

    if not isinstance(other_images, list):
        other_images = [other_images]

    EXCLUDE_PAYLOAD_KEYS = {
        "ranking", "totalshared", "total_shared",
        "totalviews", "total_views", "otherimages",
        "other_images", "images", "collection_name", "target_collection"
    }

    base_payload = {}
    for k, v in payload_data.items():
        if k.lower() in EXCLUDE_PAYLOAD_KEYS:
            continue
        base_payload[k] = v

    product_name = base_payload.get("ProductName") or payload_data.get("ProductName") or f"Produk {base_payload.get('ProductCode', '')}"
    product_code = base_payload.get("ProductCode") or payload_data.get("ProductCode") or "-"
    product_neck = base_payload.get("ProductNeck", "-")
    product_func = base_payload.get("ProductFunction", "-")
    tags = base_payload.get("Tags", "-")
    color_name = base_payload.get("ColorName", "-")
    category_name = base_payload.get("CategoryName") or raw_cat or ("Jar" if lookup_key == "jar" else default_type.capitalize())
    price = base_payload.get("Price", 0)
    product_img_url = base_payload.get("ProductImageUrl", "")

    base_payload["Type"] = base_payload.get("Type") or default_type
    base_payload["ProductName"] = product_name
    base_payload["ProductCode"] = product_code
    base_payload["ProductNeck"] = product_neck
    base_payload["ProductFunction"] = product_func
    base_payload["Tags"] = tags
    base_payload["CategoryName"] = category_name
    base_payload["ColorName"] = color_name
    base_payload["Price"] = price
    base_payload["ProductImageUrl"] = product_img_url
    base_payload["Weight"] = float(base_payload.get("Weight") or 0.0)
    base_payload["Length"] = float(base_payload.get("Length") or 0.0)
    base_payload["Width"] = float(base_payload.get("Width") or 0.0)
    base_payload["Height"] = float(base_payload.get("Height") or 0.0)
    base_payload["ProductVolume"] = int(base_payload.get("ProductVolume") or 0)
    base_payload["Material"] = base_payload.get("Material", "-")
    base_payload["PackagingDimension"] = base_payload.get("PackagingDimension", "-")
    base_payload["Notes"] = base_payload.get("Notes")
    base_payload["ProductSafety"] = base_payload.get("ProductSafety", "Food Grade, Halal")
    base_payload["ProductDetailUrl"] = base_payload.get("ProductDetailUrl", "")
    base_payload["subfolder"] = base_payload.get("subfolder") or product_code or product_name
    base_payload["is_augmented"] = False
    base_payload["aug_kind"] = "original"
    base_payload["pipeline_version"] = "v8"
    if pipeline_type == "bottle":
        base_payload["bottle_mode"] = "monolithic"
    base_payload["_is_excel_matched"] = True
    base_payload["_matched_product_name"] = product_name

    # Cek apakah produk sudah ada di collection berdasarkan ProductCode / ProductName
    existing_points = find_existing_points_by_product(
        client=client,
        collection_name=target_col,
        product_code=product_code,
        product_name=product_name
    )
    existing_ids = [p.id for p in existing_points if p.id is not None]

    num_images = len(other_images)
    allocated_ids: List[int] = []

    if existing_ids:
        # UPDATE: Pakai kembali ID lama yang sudah ada
        allocated_ids.extend(existing_ids[:num_images])
        # Jika gambar baru lebih banyak daripada ID lama, alokasikan tambahan ID baru
        if len(allocated_ids) < num_images:
            needed = num_images - len(allocated_ids)
            allocated_ids.extend(allocate_qdrant_ids(client, count=needed))
        # Jika gambar baru lebih sedikit, hapus ID lama sisanya agar tidak meninggalkan data basi
        elif len(existing_ids) > num_images:
            excess_ids = existing_ids[num_images:]
            try:
                client.delete(
                    collection_name=target_col,
                    points_selector=qmodels.PointIdsList(points=excess_ids)
                )
            except Exception as e_del:
                print(f"[WARN] Gagal menghapus point berlebih saat update: {e_del}")
    else:
        # INSERT: Produk baru, alokasikan ID baru
        allocated_ids = allocate_qdrant_ids(client, count=num_images)

    stage_timings["prep_and_id_allocation"] = round((time.perf_counter() - t_stage) * 1000.0, 2)

    points_to_upsert = []
    indexed_details = []
    failed_images = []

    t_stage = time.perf_counter()
    with torch.inference_mode():
        for idx, img_item in enumerate(other_images):
            assigned_id = allocated_ids[idx]
            try:
                img_raw = decode_image_bytes_or_string(img_item)
                if img_raw is None or img_raw.size == 0:
                    failed_images.append({
                        "index": idx,
                        "source": str(img_item)[:120],
                        "error": "Gagal mendekode citra"
                    })
                    continue

                img_rgb, mask_clean = preprocess_no_bg_image(img_raw)

                feat_res = extract_pipeline_v8_features(
                    img_rgb=img_rgb,
                    mask_clean=mask_clean,
                    detected_type=pipeline_type,
                    dino_model=dino_model,
                    tbir_processor=tbir_processor,
                    tbir_model=tbir_model
                )

                cbir_vec = feat_res.get("composite_vector")
                if cbir_vec is None:
                    failed_images.append({
                        "index": idx,
                        "source": str(img_item)[:120],
                        "error": "Gagal mengekstrak vektor CBIR DINOv2"
                    })
                    continue

                vector_dict = {
                    "cbir": cbir_vec.tolist()
                }
                if feat_res.get("tbir_vector") is not None:
                    vector_dict["tbir"] = feat_res["tbir_vector"].tolist()

                if (target_col == "cup_v6_storage" or pipeline_type == "cup") and "named_vectors" in feat_res:
                    named = feat_res["named_vectors"]
                    if "cbir_rim" in named:
                        vector_dict["cbir_rim"] = named["cbir_rim"].tolist()
                    if "cbir_base" in named:
                        vector_dict["cbir_base"] = named["cbir_base"].tolist()

                if isinstance(img_item, str):
                    clean_str = img_item.split("?")[0].rstrip("/")
                    fname = os.path.basename(clean_str)
                    if not fname or "." not in fname:
                        fname = f"{product_code}_{assigned_id}.webp"
                else:
                    fname = f"{product_code}_{assigned_id}.webp"

                pt_payload = dict(base_payload)
                pt_payload["base_filename"] = fname
                pt_payload["augmented_filename"] = fname
                pt_payload["image_path"] = str(img_item) if isinstance(img_item, str) else fname
                pt_payload["local_image_path"] = str(img_item) if isinstance(img_item, str) else fname
                meta_res = feat_res.get("meta") or {}
                pt_payload["pca_angle"] = float(meta_res.get("pca_angle", 0.0))

                points_to_upsert.append(qmodels.PointStruct(
                    id=assigned_id,
                    vector=vector_dict,
                    payload=pt_payload
                ))

                indexed_details.append({
                    "id": assigned_id,
                    "filename": fname,
                    "image_source": str(img_item)[:120],
                    "cbir_dim": len(cbir_vec),
                    "tbir_dim": len(vector_dict.get("tbir", []))
                })

            except Exception as e_img:
                failed_images.append({
                    "index": idx,
                    "source": str(img_item)[:120],
                    "error": str(e_img)
                })

    stage_timings["feature_extraction"] = round((time.perf_counter() - t_stage) * 1000.0, 2)

    if points_to_upsert:
        t_stage = time.perf_counter()
        try:
            client.upsert(
                collection_name=target_col,
                points=points_to_upsert
            )
        except Exception as e_q:
            raise HTTPException(
                status_code=500,
                detail=f"Gagal melakukan upsert ke Qdrant koleksi '{target_col}': {e_q}"
            )
        stage_timings["qdrant_upsert"] = round((time.perf_counter() - t_stage) * 1000.0, 2)

        t_stage = time.perf_counter()
        try:
            tbir_docs = MODELS.get("tbir_docs")
            e5_model = MODELS.get("e5_model")
            if tbir_docs is not None:
                doc_text = f"{product_name} {product_func} {tags} {category_name}".strip().lower()

                # Buat index lookup ID untuk update in-memory
                upserted_id_set = {pt.id for pt in points_to_upsert}
                # Hapus item lama yang cocok dengan id upserted atau dihapus
                retained_indices = [
                    i for i, pid in enumerate(MODELS["tbir_ids"])
                    if pid not in upserted_id_set and (not existing_ids or pid not in existing_ids)
                ]
                MODELS["tbir_docs"] = [MODELS["tbir_docs"][i] for i in retained_indices]
                MODELS["tbir_ids"] = [MODELS["tbir_ids"][i] for i in retained_indices]
                MODELS["tbir_payloads"] = [MODELS["tbir_payloads"][i] for i in retained_indices]
                MODELS["tbir_types"] = [MODELS["tbir_types"][i] for i in retained_indices]
                MODELS["tbir_collections"] = [MODELS["tbir_collections"][i] for i in retained_indices]
                if MODELS.get("e5_vectors") is not None and len(MODELS["e5_vectors"]) > 0:
                    MODELS["e5_vectors"] = MODELS["e5_vectors"][retained_indices]

                new_e5_vecs = []
                for pt in points_to_upsert:
                    MODELS["tbir_docs"].append(doc_text)
                    MODELS["tbir_ids"].append(pt.id)
                    MODELS["tbir_payloads"].append(pt.payload)
                    MODELS["tbir_types"].append(default_type)
                    MODELS["tbir_collections"].append(target_col)
                    if e5_model is not None:
                        try:
                            ev = e5_model.encode([f"passage: {doc_text}"], normalize_embeddings=True)[0]
                            new_e5_vecs.append(ev)
                        except Exception:
                            pass

                if new_e5_vecs:
                    new_arr = np.array(new_e5_vecs, dtype=np.float32)
                    if MODELS.get("e5_vectors") is not None and len(MODELS["e5_vectors"]) > 0:
                        MODELS["e5_vectors"] = np.vstack([MODELS["e5_vectors"], new_arr])
                    else:
                        MODELS["e5_vectors"] = new_arr

                tokenized = [doc.split() for doc in MODELS["tbir_docs"]]
                MODELS["bm25_index"] = BM25Okapi(tokenized) if tokenized else None
        except Exception as e_sync:
            print(f"[WARN] Sinkronisasi cache in-memory TBIR: {e_sync}")
        stage_timings["cache_sync"] = round((time.perf_counter() - t_stage) * 1000.0, 2)

    latency_ms = round((time.perf_counter() - t_start) * 1000.0, 1)
    summary_str = " | ".join(f"{k}: {v}ms" for k, v in stage_timings.items())
    print(f"[TIMER INDEX] Total: {latency_ms}ms | {summary_str}")

    return sanitize_json_value({
        "status": "success",
        "message": f"Berhasil mengekstrak & mengindeks {len(points_to_upsert)} citra ke Qdrant '{target_col}'.",
        "target_collection": target_col,
        "type": default_type,
        "category_name": category_name,
        "product_code": product_code,
        "product_name": product_name,
        "total_requested": len(other_images),
        "total_indexed": len(points_to_upsert),
        "total_failed": len(failed_images),
        "indexed_points": indexed_details,
        "failed_images": failed_images,
        "latency_ms": latency_ms,
        "stage_timings_ms": stage_timings
    })
