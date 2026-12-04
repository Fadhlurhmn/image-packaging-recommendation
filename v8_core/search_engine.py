# -*- coding: utf-8 -*-
"""
v8_core.search_engine: TBIR search (SigLIP + BM25 + Multilingual-E5 RRF Fusion) and semantic intent.
"""

import re
import time
import numpy as np
import torch
import torch.nn.functional as F
from typing import List, Dict, Any, Tuple
from fastapi import HTTPException

from .constants import DEVICE, FINAL_K, COLLECTION_MAP_V8
from .models_state import MODELS
from .classifier import classify_tray_function_intent


def tokenize_bm25(text: str) -> List[str]:
    """Tokenisasi teks sederhana untuk BM25 Okapi."""
    clean_text = re.sub(r'[^a-zA-Z0-9\s]', ' ', str(text).lower())
    return [t for t in clean_text.split() if len(t) > 1]


def detect_semantic_intent(img_rgb: np.ndarray) -> Tuple[str, float, Dict[str, float]]:
    """Zero-Shot Multimodal Semantic Intent Detection via SigLIP Prompt Ensembling."""
    tbir_proc = MODELS.get("tbir_processor")
    tbir_mod = MODELS.get("tbir_model")
    if tbir_proc is None or tbir_mod is None:
        return "clean_empty_tray", 1.0, {"clean_empty_tray": 1.0}
    try:
        return classify_tray_function_intent(img_rgb, tbir_proc, tbir_mod, DEVICE)
    except Exception as e:
        print(f"[WARN] Semantic intent error: {e}")
        return "clean_empty_tray", 1.0, {"clean_empty_tray": 1.0}


def execute_tbir_search(
    query: str,
    type_filter: str = "all",
    top_k: int = FINAL_K
) -> Dict[str, Any]:
    """
    Eksekusi TBIR Hybrid RRF (SigLIP + BM25 + Multilingual-E5).
    Mendukung 5 Kategori: Bottle, Cup, Tray, Closure, Lid, atau All.
    """
    from .qdrant_manager import get_qdrant_client, safe_query_points
    from .inference import sanitize_json_value, format_recommendations

    t_start = time.perf_counter()
    stage_timings: Dict[str, float] = {}

    t_filter_clean = type_filter.strip().lower() if type_filter else "all"
    if t_filter_clean == "closeru":
        t_filter_clean = "closure"

    client = get_qdrant_client()
    tbir_processor = MODELS.get("tbir_processor")
    tbir_model = MODELS.get("tbir_model")
    e5_model = MODELS.get("e5_model")
    bm25_index = MODELS.get("bm25_index")
    e5_vectors = MODELS.get("e5_vectors")
    db_qdrant_ids = MODELS.get("tbir_ids") or []
    db_payloads = MODELS.get("tbir_payloads") or []
    db_types = MODELS.get("tbir_types") or []
    db_collections = MODELS.get("tbir_collections") or []

    # 1. SigLIP Cross-Modal Search
    t_stage = time.perf_counter()
    tbir_hits_dict = {}
    tbir_order = []
    if client and tbir_processor and tbir_model:
        try:
            inputs = tbir_processor(text=[query], padding="max_length", truncation=True, return_tensors="pt").to(DEVICE)
            with torch.no_grad():
                if hasattr(tbir_model, 'get_text_features'):
                    tbir_feat = tbir_model.get_text_features(**inputs)
                else:
                    tbir_feat = tbir_model(**inputs)
                if hasattr(tbir_feat, 'pooler_output') and tbir_feat.pooler_output is not None:
                    tbir_feat = tbir_feat.pooler_output
                elif hasattr(tbir_feat, 'text_embeds') and tbir_feat.text_embeds is not None:
                    tbir_feat = tbir_feat.text_embeds
                elif hasattr(tbir_feat, 'last_hidden_state') and tbir_feat.last_hidden_state is not None:
                    tbir_feat = tbir_feat.last_hidden_state[:, 0, :]
                tbir_vec = F.normalize(tbir_feat, p=2, dim=-1)[0].cpu().numpy().tolist()

            target_cols = []
            if t_filter_clean in COLLECTION_MAP_V8:
                target_cols = [COLLECTION_MAP_V8[t_filter_clean]]
            elif t_filter_clean in ("all", "auto", ""):
                target_cols = list(set(COLLECTION_MAP_V8.values()))

            for col in target_cols:
                try:
                    hits = safe_query_points(
                        client=client,
                        collection_name=col,
                        query_vec=tbir_vec,
                        using_name="tbir",
                        limit=150,
                        with_payload=True
                    )
                    for h in hits:
                        key = (col, h.id)
                        tbir_hits_dict[key] = h
                        tbir_order.append((key, float(h.score)))
                except Exception as e_col:
                    print(f"[WARN] SigLIP search error on '{col}': {e_col}")

            tbir_order.sort(key=lambda x: x[1], reverse=True)
        except Exception as e_siglip:
            print(f"[WARN] SigLIP encoding failed: {e_siglip}")
    stage_timings["siglip_search"] = round((time.perf_counter() - t_stage) * 1000.0, 2)

    # 2. Filter data cache berdasarkan Type
    t_stage = time.perf_counter()
    if t_filter_clean and t_filter_clean != "all":
        if t_filter_clean == "jar":
            valid_indices = [
                i for i, t in enumerate(db_types)
                if t == "bottle" and (
                    str(db_payloads[i].get("CategoryName", "")).strip().lower() == "jar"
                    or "jar" in str(db_payloads[i].get("Subtype", "")).strip().lower()
                    or "jar" in str(db_payloads[i].get("ProductName", "")).strip().lower()
                )
            ]
        else:
            valid_indices = [
                i for i, t in enumerate(db_types)
                if t == t_filter_clean or (t_filter_clean == "closure" and t in ("closure", "closeru"))
            ]
    else:
        valid_indices = list(range(len(db_payloads)))

    if not valid_indices:
        raise HTTPException(status_code=404, detail=f"Tidak ada produk yang cocok dengan tipe '{t_filter_clean}'.")
    stage_timings["type_filtering"] = round((time.perf_counter() - t_stage) * 1000.0, 2)

    # 3. BM25 Lexical Search
    t_stage = time.perf_counter()
    bm25_ranks = np.full(len(valid_indices), len(valid_indices) + 1, dtype=np.int32)
    if bm25_index is not None:
        try:
            bm25_q = query.lower().split()
            bm25_scores = np.array(bm25_index.get_scores(bm25_q), dtype=np.float32)
            bm25_sub = bm25_scores[valid_indices]
            bm25_order = np.argsort(-bm25_sub)
            bm25_ranks[bm25_order] = np.arange(1, len(valid_indices) + 1)
        except Exception as e_bm25:
            print(f"[WARN] BM25 calculation error: {e_bm25}")
    stage_timings["bm25_search"] = round((time.perf_counter() - t_stage) * 1000.0, 2)

    # 4. Multilingual-E5 Dense Semantic Search
    t_stage = time.perf_counter()
    e5_ranks = np.full(len(valid_indices), len(valid_indices) + 1, dtype=np.int32)
    if e5_model is not None and e5_vectors is not None:
        try:
            q_e5 = e5_model.encode([f"query: {query}"], normalize_embeddings=True)[0]
            e5_sub_vecs = e5_vectors[valid_indices]
            e5_scores = np.dot(e5_sub_vecs, q_e5)
            e5_order = np.argsort(-e5_scores)
            e5_ranks[e5_order] = np.arange(1, len(valid_indices) + 1)
        except Exception as e_e5:
            print(f"[WARN] E5 calculation error: {e_e5}")
    stage_timings["e5_dense_search"] = round((time.perf_counter() - t_stage) * 1000.0, 2)

    # 5. SigLIP Ranks Mapping & RRF Fusion
    t_stage = time.perf_counter()
    k_rrf = 60
    tbir_ranks = np.full(len(valid_indices), len(valid_indices) + 1, dtype=np.int32)
    key_to_sub = {(db_collections[idx], db_qdrant_ids[idx]): i for i, idx in enumerate(valid_indices)}

    for rank_i, (k_tuple, _) in enumerate(tbir_order):
        if k_tuple in key_to_sub:
            tbir_ranks[key_to_sub[k_tuple]] = rank_i + 1

    # 6. Reciprocal Rank Fusion (RRF)
    rrf_scores = (1.0 / (k_rrf + bm25_ranks)) + (1.0 / (k_rrf + e5_ranks)) + (1.0 / (k_rrf + tbir_ranks))
    final_order = np.argsort(-rrf_scores)[:top_k]
    stage_timings["rrf_fusion"] = round((time.perf_counter() - t_stage) * 1000.0, 2)

    # 7. Format Output
    t_stage = time.perf_counter()
    results = []
    raw_for_formatting = []
    for rank_pos in final_order:
        act_idx = valid_indices[rank_pos]
        q_id = db_qdrant_ids[act_idx]
        col_src = db_collections[act_idx]
        payload = dict(db_payloads[act_idx])
        img_url = payload.get("ProductImageUrl") or payload.get("image_path") or ""
        prod_name = payload.get("ProductName") or payload.get("productname") or payload.get("class_name") or f"Produk #{q_id}"
        rrf_s = float(round(rrf_scores[rank_pos], 4))

        raw_for_formatting.append({
            "id": q_id,
            "score": rrf_s,
            "item": payload,
            "_route": col_src
        })

        results.append({
            "id": q_id,
            "collection": col_src,
            "score": rrf_s,
            "product_name": prod_name,
            "product_image_url": img_url,
            "type": payload.get("Type") or db_types[act_idx],
            "class_name": payload.get("class_name") or payload.get("base_class") or "-",
            "subfolder": payload.get("subfolder") or "-",
            "image_path": payload.get("image_path") or "",
            "metadata": payload
        })

    formatted_cards = format_recommendations(raw_for_formatting)
    stage_timings["format_output"] = round((time.perf_counter() - t_stage) * 1000.0, 2)

    latency_ms = round((time.perf_counter() - t_start) * 1000.0, 1)
    summary_str = " | ".join(f"{k}: {v}ms" for k, v in stage_timings.items())
    print(f"[TIMER TBIR] Total: {latency_ms}ms | {summary_str}")

    return sanitize_json_value({
        "status": "success",
        "search_type": "TBIR Hybrid RRF (SigLIP + BM25 + Multilingual-E5)",
        "query": query,
        "type_filter": t_filter_clean,
        "latency_ms": latency_ms,
        "stage_timings_ms": stage_timings,
        "total_results": len(results),
        "results": results,
        "formatted_recommendations": formatted_cards
    })
