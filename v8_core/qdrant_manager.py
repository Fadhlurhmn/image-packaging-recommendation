# -*- coding: utf-8 -*-
"""
v8_core.qdrant_manager: Qdrant client connection, sync from HF bucket, and type-aware vector queries.
"""

import os
import shutil
import threading
import requests
import numpy as np
from typing import List, Optional, Any, Dict
from qdrant_client import QdrantClient
from qdrant_client.http import models as qmodels

from .constants import (
    QDRANT_URL,
    QDRANT_API_KEY,
    COLLECTION_MAP_V8,
    FINAL_K,
    RRF_K,
)
from .taxonomy import (
    BOTTLE_FUNCTION_KEYWORDS,
    BOTTLE_DOMAIN_TO_CATEGORY,
    CUP_KEY_ALIAS,
    TRAY_INTENT_BM25_QUERY,
)
from .models_state import MODELS

_QDRANT_ID_LOCK = threading.Lock()


def get_default_qdrant_path() -> str:
    """Mengembalikan path direktori Qdrant lokal writable."""
    env_path = os.environ.get("QDRANT_V8_PATH")
    if env_path and not env_path.startswith("/data"):
        return env_path

    if os.path.exists("/app"):
        target_dir = "/app/bottle-recommendation-qdrant-v7"
    else:
        target_dir = os.path.abspath("bottle-recommendation-qdrant-v7")

    os.makedirs(target_dir, exist_ok=True)
    return target_dir


def sync_qdrant_from_hf_bucket(
    bucket_id: str = "Fadhlu/packaging-recommendation-database",
    target_dir: str = "bottle-recommendation-qdrant-v7",
    token: Optional[str] = None
) -> int:
    """Sinkronisasi database Qdrant dari Hugging Face Storage Bucket."""
    tree_url = f"https://huggingface.co/api/buckets/{bucket_id}/tree"
    headers = {"Authorization": f"Bearer {token}"} if token else {}

    try:
        r = requests.get(tree_url, headers=headers, timeout=15)
        if r.status_code != 200:
            print(f"[QDRANT BUCKET] Melewati sinkronisasi (Status {r.status_code} dari bucket '{bucket_id}')")
            return 0

        items = r.json()
        if not isinstance(items, list):
            return 0

        updated_count = 0
        prefix_to_strip = "bottle-recommendation-qdrant-v7/"

        for item in items:
            if item.get("type") != "file":
                continue
            r_path = item.get("path", "")
            r_size = item.get("size", 0)

            rel_path = r_path
            if r_path.startswith(prefix_to_strip):
                rel_path = r_path[len(prefix_to_strip):]

            l_path = os.path.join(target_dir, rel_path.replace("/", os.sep))

            if os.path.exists(l_path) and os.path.getsize(l_path) == r_size:
                continue

            print(f"[QDRANT BUCKET SYNC] Mengunduh: {r_path} ({r_size / (1024*1024):.2f} MB)...")
            dl_url = f"https://huggingface.co/buckets/{bucket_id}/resolve/{r_path}"
            os.makedirs(os.path.dirname(l_path), exist_ok=True)
            tmp_path = l_path + ".tmp"

            with requests.get(dl_url, headers=headers, stream=True, timeout=120) as resp:
                resp.raise_for_status()
                with open(tmp_path, "wb") as f:
                    for chunk in resp.iter_content(chunk_size=1024 * 1024):
                        if chunk:
                            f.write(chunk)

            if os.path.exists(l_path):
                os.remove(l_path)
            os.rename(tmp_path, l_path)
            updated_count += 1
            print(f"[QDRANT BUCKET SYNC] Berhasil diperbarui: {rel_path}")

        if updated_count > 0:
            print(f"[QDRANT BUCKET SYNC] Selesai. {updated_count} berkas database diperbarui.")
        return updated_count
    except Exception as e:
        print(f"[WARN] Gagal sinkronisasi Qdrant dari bucket '{bucket_id}': {e}")
        return 0


def get_qdrant_client() -> Optional[QdrantClient]:
    """Mengambil atau menghubungkan ulang Qdrant Client secara dinamis."""
    client = MODELS.get("qdrant_client")
    if client is not None:
        try:
            _ = client.get_collections()
            return client
        except Exception:
            pass

    if QDRANT_URL:
        try:
            client = QdrantClient(url=QDRANT_URL, api_key=QDRANT_API_KEY)
            MODELS["qdrant_client"] = client
            MODELS["qdrant_error"] = None
            return client
        except Exception as e:
            MODELS["qdrant_client"] = None
            MODELS["qdrant_error"] = str(e)
            return None

    db_path = get_default_qdrant_path()
    try:
        client = QdrantClient(path=db_path)
        MODELS["qdrant_client"] = client
        MODELS["qdrant_error"] = None
        return client
    except Exception as e:
        MODELS["qdrant_client"] = None
        MODELS["qdrant_error"] = str(e)
        return None


def safe_query_points(
    client: QdrantClient,
    collection_name: str,
    query_vec: List[float],
    using_name: str,
    limit: int,
    with_payload: bool = True
) -> List[Any]:
    """Query Qdrant points dengan fallback search."""
    try:
        if hasattr(client, "query_points"):
            res = client.query_points(
                collection_name=collection_name,
                query=query_vec,
                using=using_name,
                limit=limit,
                with_payload=with_payload
            )
            return res.points
        else:
            return client.search(
                collection_name=collection_name,
                query_vector=(using_name, query_vec),
                limit=limit,
                with_payload=with_payload
            )
    except Exception:
        try:
            return client.search(
                collection_name=collection_name,
                query_vector=(using_name, query_vec),
                limit=limit,
                with_payload=with_payload
            )
        except Exception as e2:
            print(f"[QDRANT ERROR] Query gagal: {e2}")
            return []


def query_qdrant_type_aware_v8(
    client: QdrantClient,
    feat_res: Dict[str, Any],
    detected_type: str = "bottle",
    top_k: int = FINAL_K,
    semantic_intent: str = "clean",
    bottle_intent: str = "clean_empty_container",
    bottle_intent_conf: float = 1.0,
    sub_type: str = "bottle",
    mouth_ratio: float = 1.0,
    container_type: Optional[str] = None
) -> List[Dict[str, Any]]:
    """Query retrieval type-aware v8 untuk bottle, jar, cup, tray, closure, lid."""
    from rank_bm25 import BM25Okapi

    norm_type = (detected_type or "bottle").lower().strip()
    col_name = COLLECTION_MAP_V8.get(norm_type, "bottle_v7_storage")

    existing_cols = [c.name for c in client.get_collections().collections]
    if col_name not in existing_cols:
        fallback_col = f"{norm_type}_v6_storage"
        if fallback_col in existing_cols:
            col_name = fallback_col
        else:
            print(f"[WARN] Koleksi '{col_name}' tidak ditemukan di Qdrant.")
            return []

    # 1. BOTTLE & JAR ROUTE: MONOLITHIC 1600-DIM + AR MATCHING + JAR AFFINITY
    if norm_type in ("bottle", "jar"):
        comp_vec = feat_res.get("composite_vector")
        if comp_vec is None:
            return []

        hits = safe_query_points(
            client=client,
            collection_name=col_name,
            query_vec=comp_vec.tolist(),
            using_name="cbir",
            limit=max(60, top_k * 10),
            with_payload=True
        )
        if not hits:
            return []

        meta = feat_res.get("meta") or {}
        upright_m = meta.get("upright_mask")
        q_ar = 1.0
        if upright_m is not None:
            rw = np.sum(upright_m > 0, axis=1)
            cw = np.sum(upright_m > 0, axis=0)
            v_rows = np.where(rw > 0)[0]
            v_cols = np.where(cw > 0)[0]
            if len(v_rows) > 5 and len(v_cols) > 5:
                box_h = float(v_rows[-1] - v_rows[0] + 1)
                box_w = float(v_cols[-1] - v_cols[0] + 1)
                q_ar = box_h / max(1.0, box_w)

        has_semantic_boost = (
            bottle_intent != "clean_empty_container" and
            bottle_intent_conf >= 0.35 and
            bottle_intent in BOTTLE_FUNCTION_KEYWORDS
        )
        target_keywords = BOTTLE_FUNCTION_KEYWORDS.get(bottle_intent, []) if has_semantic_boost else []
        expected_cat = BOTTLE_DOMAIN_TO_CATEGORY.get(bottle_intent, "").lower() if has_semantic_boost else ""

        is_jar_query = (norm_type == "jar" or sub_type == "jar")
        ranked = []
        for h in hits:
            v_score = float(h.score)
            p = h.payload or {}
            h_val = float(p.get("Height") or 0.0)
            d_val = float(p.get("Diameter") or p.get("Width") or 0.0)
            cand_ar = 1.0
            if h_val > 0.0 and d_val > 0.0:
                cand_ar = h_val / max(1.0, d_val)
                ar_diff = abs(q_ar - cand_ar) / max(q_ar, cand_ar)
                ar_sim = float(np.exp(-2.0 * ar_diff))
            else:
                ar_sim = 1.0

            cand_func = str(p.get("ProductFunction") or "").lower()
            cand_cat = str(p.get("CategoryName") or "").lower()
            cand_name = str(p.get("ProductName") or "").lower()
            cand_neck = str(p.get("ProductNeck") or "").lower()
            is_cand_jar = (cand_cat == "jar" or "jar" in cand_name)

            if is_jar_query:
                if is_cand_jar:
                    jar_affinity = 1.0
                elif any(k in cand_neck for k in ["85-88", "50-55", "60-57", "93-85", "106-103", "140-137", "d90", "d108", "wide"]):
                    jar_affinity = 0.8
                elif any(k in cand_neck for k in ["18-415", "24-410", "28-400", "pco", "amdk"]):
                    jar_affinity = 0.0
                else:
                    jar_affinity = 0.3 if cand_ar <= 1.8 else 0.0

                if has_semantic_boost:
                    cand_search_text = f"{cand_func} {cand_name} {str(p.get('Tags') or '')}".lower()
                    kw_match = any(kw in cand_search_text for kw in target_keywords)
                    cat_match = (expected_cat in cand_cat) if expected_cat else False
                    func_score = 1.0 if kw_match else (0.8 if cat_match else 0.0)
                    fused_score = 0.50 * v_score + 0.20 * jar_affinity + 0.30 * func_score
                    route_tag = f"jar_semantic_boost_{bottle_intent}"
                else:
                    func_score = 0.0
                    fused_score = 0.65 * v_score + 0.35 * jar_affinity
                    route_tag = "jar_wide_mouth_1600d"
            elif has_semantic_boost:
                kw_match = any(kw in cand_func for kw in target_keywords)
                cat_match = (expected_cat in cand_cat) if expected_cat else False
                func_score = 1.0 if kw_match else (0.8 if cat_match else 0.0)
                bottle_penalty = 0.60 if is_cand_jar else 1.0
                fused_score = (0.60 * v_score + 0.40 * func_score) * bottle_penalty
                route_tag = f"bottle_semantic_boost_{bottle_intent}"
            else:
                func_score = 0.0
                bottle_penalty = 0.60 if is_cand_jar else 1.0
                fused_score = (1.00 * v_score) * bottle_penalty
                route_tag = "bottle_monolithic_1600d"

            ranked.append({
                "id": h.id,
                "item": h.payload,
                "score": round(max(0.0, fused_score), 4),
                "_raw_score": v_score,
                "_ar_sim": round(ar_sim, 4),
                "_func_score": round(func_score, 4),
                "_route": route_tag
            })

        ranked.sort(key=lambda x: x["score"], reverse=True)
        return ranked[:max(35, top_k * 6)]

    # 2. CUP ROUTE: DUAL-ZONE (Rim + Base) + U-Shape Curvature Bonus
    elif norm_type == "cup":
        weights = {"rim": 0.55, "base": 0.45}
        named_vecs = feat_res.get("named_vectors") or {}
        comp_vec = feat_res.get("composite_vector")

        rrf_scores = {}
        payload_store = {}

        if comp_vec is not None:
            c_hits = safe_query_points(client, col_name, comp_vec.tolist(), "cbir", max(60, top_k * 12), True)
            for r_idx, h in enumerate(c_hits):
                pid = h.id
                payload_store[pid] = h.payload
                rrf_scores[pid] = rrf_scores.get(pid, 0.0) + (0.50 / (RRF_K + (r_idx + 1)))

        for z_name, w_z in weights.items():
            vec_key = f"cbir_{z_name}"
            if vec_key in named_vecs:
                z_hits = safe_query_points(client, col_name, named_vecs[vec_key].tolist(), vec_key, max(60, top_k * 12), True)
                for r_idx, h in enumerate(z_hits):
                    pid = h.id
                    payload_store[pid] = h.payload
                    rrf_scores[pid] = rrf_scores.get(pid, 0.0) + (w_z / (RRF_K + (r_idx + 1)))

        if not rrf_scores:
            return []

        import cv2
        meta = feat_res.get("meta") or {}
        upright_m = meta.get("upright_mask")
        norm_cup_sub = CUP_KEY_ALIAS.get(str(sub_type or "").lower().strip(), str(sub_type or "").lower().strip())
        is_u_shape = norm_cup_sub == "u_shape"
        is_yogurt = norm_cup_sub == "yogurt_cup"
        is_flat = norm_cup_sub == "flat_bottom"

        if not is_u_shape and not is_yogurt and upright_m is not None:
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
                    is_u_shape = True

        ranked = []
        for pid, r_score in rrf_scores.items():
            p = payload_store.get(pid, {})
            p_name = str(p.get("ProductName") or "").lower()
            p_func = str(p.get("ProductFunction") or "").lower()
            combined_text = f"{p_name} {p_func}"
            sub_bonus = 0.0

            if is_u_shape:
                if "u-shape" in p_name or "u cup" in p_name or "round bottom" in p_name or "u shape" in p_name:
                    sub_bonus = 0.025
                else:
                    sub_bonus = -0.015
            elif is_yogurt:
                if any(w in combined_text for w in ["yogurt", "yoghurt", "dessert", "pudding", "puding", "es krim", "ryc", "8 oz"]):
                    sub_bonus = 0.030
                else:
                    sub_bonus = -0.020
            elif is_flat:
                if "u-shape" in p_name or "ryc" in p_name or "yogurt" in p_name:
                    sub_bonus = -0.015
                else:
                    sub_bonus = 0.010

            ranked.append({
                "id": pid,
                "item": p,
                "score": round(float(r_score + sub_bonus), 4),
                "_route": "cup_dual_zone_rrf"
            })

        ranked.sort(key=lambda x: x["score"], reverse=True)
        return ranked[:max(35, top_k * 6)]

    # 3. TRAY ROUTE: SMART BRANCHING (CLEAN vs FOOD INTENT)
    elif norm_type == "tray":
        try:
            from .search_engine import tokenize_bm25
            if semantic_intent in TRAY_INTENT_BM25_QUERY:
                tbir_vec = feat_res.get("tbir_vector")
                if tbir_vec is None:
                    return []

                tbir_hits = safe_query_points(
                    client=client,
                    collection_name=col_name,
                    query_vec=tbir_vec.tolist(),
                    using_name="tbir",
                    limit=1500,
                    with_payload=True
                )
                if not tbir_hits:
                    return []

                doc_tokens = []
                valid_hits = []
                for h in tbir_hits:
                    p = h.payload or {}
                    func_text = f"{p.get('ProductFunction') or ''} {p.get('Tags') or ''} {p.get('ProductName') or ''} {p.get('Notes') or ''}"
                    tokens = tokenize_bm25(func_text)
                    if tokens:
                        doc_tokens.append(tokens)
                        valid_hits.append(h)

                if not valid_hits:
                    return []

                bm25 = BM25Okapi(doc_tokens)
                q_intent_text = TRAY_INTENT_BM25_QUERY[semantic_intent]
                bm25_scores = bm25.get_scores(tokenize_bm25(q_intent_text))
                max_bm25 = float(np.max(bm25_scores)) if len(bm25_scores) > 0 and np.max(bm25_scores) > 0 else 1.0
                norm_bm25 = [float(s / max_bm25) for s in bm25_scores]

                ranked = []
                for idx, h in enumerate(valid_hits):
                    v_score = float(h.score)
                    b_score = norm_bm25[idx]
                    fused_score = 0.65 * v_score + 0.35 * b_score
                    ranked.append({
                        "id": h.id,
                        "item": h.payload,
                        "score": round(max(0.0, fused_score), 4),
                        "_raw_score": v_score,
                        "_bm25_score": round(b_score, 4),
                        "_intent": semantic_intent,
                        "_route": "food_intent_siglip_bm25"
                    })

                ranked.sort(key=lambda x: x["score"], reverse=True)
                return ranked[:max(50, top_k * 10)]
            else:
                comp_vec = feat_res.get("composite_vector")
                if comp_vec is None:
                    return []

                hits = safe_query_points(
                    client=client,
                    collection_name=col_name,
                    query_vec=comp_vec.tolist(),
                    using_name="cbir",
                    limit=max(100, top_k * 15),
                    with_payload=True
                )
                if not hits:
                    return []

                meta = feat_res.get("meta") or {}
                upright_m = meta.get("upright_mask")
                q_ar = 1.0
                if upright_m is not None:
                    rw = np.sum(upright_m > 0, axis=1)
                    cw = np.sum(upright_m > 0, axis=0)
                    v_rows = np.where(rw > 0)[0]
                    v_cols = np.where(cw > 0)[0]
                    if len(v_rows) > 5 and len(v_cols) > 5:
                        box_h = float(v_rows[-1] - v_rows[0] + 1)
                        box_w = float(v_cols[-1] - v_cols[0] + 1)
                        q_ar = max(box_w, box_h) / max(1.0, min(box_w, box_h))

                ranked = []
                for h in hits:
                    v_score = float(h.score)
                    p = h.payload or {}
                    l_val = float(p.get("Length") or 0.0)
                    w_val = float(p.get("Width") or 0.0)
                    cand_ar = max(l_val, w_val) / max(1.0, min(l_val, w_val)) if (l_val > 0.0 and w_val > 0.0) else 1.0

                    ar_diff = abs(q_ar - cand_ar) / max(q_ar, cand_ar)
                    ar_sim = float(np.exp(-2.0 * ar_diff))
                    fused_score = 0.75 * v_score + 0.25 * ar_sim
                    ranked.append({
                        "id": h.id,
                        "item": h.payload,
                        "score": round(max(0.0, fused_score), 4),
                        "_raw_score": v_score,
                        "_ar_sim": round(ar_sim, 4),
                        "_route": "clean_cbir_aspect_ratio"
                    })

                ranked.sort(key=lambda x: x["score"], reverse=True)
                return ranked[:max(50, top_k * 10)]
        except Exception as e:
            print(f"[SEARCH ERROR TRAY v8] {e}")
            return []

    # 4. CLOSURE & LID ROUTE: VISUAL DINOv2 (768-D) + PRODUCTFUNCTION BOOST
    elif norm_type in ("closure", "closeru", "lid"):
        try:
            comp_vec = feat_res.get("composite_vector")
            if comp_vec is None:
                return []

            hits = safe_query_points(
                client=client,
                collection_name=col_name,
                query_vec=comp_vec.tolist(),
                using_name="cbir",
                limit=max(50, top_k * 10),
                with_payload=True
            )
            if not hits:
                return []

            c_type_clean = (container_type or "").lower().strip()
            ranked = []
            for h in hits:
                p = h.payload or {}
                cand_func = str(p.get("ProductFunction") or "").lower()
                cand_name = str(p.get("ProductName") or "").lower()
                v_score = float(h.score)

                func_boost = 1.0
                if c_type_clean == "jar":
                    if "toples" in cand_func or "jar" in cand_func or "jar" in cand_name:
                        func_boost = 1.30
                    elif "botol" in cand_func:
                        func_boost = 0.60
                elif c_type_clean == "bottle":
                    if "botol" in cand_func:
                        func_boost = 1.25
                    elif "toples" in cand_func or "jar" in cand_func:
                        func_boost = 0.60
                elif c_type_clean == "cup":
                    if "cup" in cand_func or "gelas" in cand_func:
                        func_boost = 1.30
                    elif "tray" in cand_func or "mika" in cand_func:
                        func_boost = 0.60
                elif c_type_clean == "tray":
                    if "tray" in cand_func or "mika" in cand_func:
                        func_boost = 1.30
                    elif "cup" in cand_func:
                        func_boost = 0.60

                final_score = v_score * func_boost
                ranked.append({
                    "id": h.id,
                    "item": h.payload,
                    "score": round(max(0.0, final_score), 4),
                    "_raw_score": v_score,
                    "_route": f"{norm_type}_cbir_dinov2_boosted_{c_type_clean}" if c_type_clean else f"{norm_type}_cbir_dinov2_768d"
                })
            ranked.sort(key=lambda x: x["score"], reverse=True)
            return ranked[:max(35, top_k * 6)]
        except Exception as e:
            print(f"[SEARCH ERROR {norm_type.upper()} v8] {e}")
            return []

    return []


def find_existing_points_by_product(
    client: QdrantClient,
    collection_name: str,
    product_code: Optional[str] = None,
    product_name: Optional[str] = None
) -> List[Any]:
    """
    Mencari point-point yang sudah ada di Qdrant berdasarkan ProductCode atau ProductName.
    Memungkinkan update/replace titik tanpa menghasilkan duplikasi.
    """
    clean_code = str(product_code or "").strip()
    clean_name = str(product_name or "").strip()

    if not clean_code and not clean_name:
        return []

    conditions = []
    if clean_code and clean_code != "-":
        conditions.append(
            qmodels.FieldCondition(
                key="ProductCode",
                match=qmodels.MatchValue(value=clean_code)
            )
        )
    if clean_name:
        conditions.append(
            qmodels.FieldCondition(
                key="ProductName",
                match=qmodels.MatchValue(value=clean_name)
            )
        )

    for cond in conditions:
        try:
            scroll_res, _ = client.scroll(
                collection_name=collection_name,
                scroll_filter=qmodels.Filter(must=[cond]),
                limit=100,
                with_payload=True,
                with_vectors=False
            )
            if scroll_res:
                return scroll_res
        except Exception:
            pass

    return []


def allocate_qdrant_ids(client: QdrantClient, count: int = 1) -> List[int]:
    """Mengalokasikan range ID baru di atas ID maksimum di seluruh koleksi Qdrant."""
    with _QDRANT_ID_LOCK:
        cur_id = MODELS.get("next_qdrant_id")
        if cur_id is None:
            max_id = 0
            target_cols = [
                "bottle_v7_storage", "cup_v6_storage", "tray_v6_storage",
                "closure_v1_storage", "lid_v1_storage"
            ]
            for col in target_cols:
                try:
                    recs, _ = client.scroll(col, limit=10000, with_payload=False, with_vectors=False)
                    ids = [r.id for r in recs if isinstance(r.id, int)]
                    if ids:
                        max_id = max(max_id, max(ids))
                except Exception:
                    pass
            cur_id = (max_id + 1) if max_id > 0 else 10000

        assigned = list(range(cur_id, cur_id + count))
        MODELS["next_qdrant_id"] = cur_id + count
        return assigned
