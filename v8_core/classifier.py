# -*- coding: utf-8 -*-
"""
v8_core.classifier: SigLIP zero-shot classifiers, prompt caches, bottle/tray/jar intent probes.
"""

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from typing import Dict, Any, Tuple, Optional, List

from .constants import DEVICE, PACKAGING_CATEGORY_NAMES
from .taxonomy import (
    TIER1_BODY_PROMPTS,
    TIER1_ACCESSORY_PROMPTS,
    TIER2_CONTAINER_PROMPTS,
    TIER2_ACCESSORY_PROMPTS,
    FALLBACK_CONTAINER_CLASSES,
    FOCUSED_YOLO_CLASSES,
    BOTTLE_FUNCTION_DOMAINS,
    JAR_SUBTYPE_PROMPTS,
    TRAY_FUNCTION_DOMAINS,
)
from .geometry import get_fast_bounding_ar

_ROUTER_TEXT_CACHE: Dict[str, Any] = {}


def get_router_text_embeddings(processor: Any, model: Any, device: str = DEVICE) -> Dict[str, Any]:
    global _ROUTER_TEXT_CACHE
    if _ROUTER_TEXT_CACHE.get("initialized") and _ROUTER_TEXT_CACHE.get("device") == device:
        return _ROUTER_TEXT_CACHE

    with torch.no_grad():
        # 1. Tier 1 (Body vs Accessory)
        in_b = processor(text=TIER1_BODY_PROMPTS, padding="max_length", return_tensors="pt").to(device)
        in_a = processor(text=TIER1_ACCESSORY_PROMPTS, padding="max_length", return_tensors="pt").to(device)

        out_b = model.get_text_features(in_b["input_ids"]) if hasattr(model, 'get_text_features') else model(**in_b).text_embeds
        out_a = model.get_text_features(in_a["input_ids"]) if hasattr(model, 'get_text_features') else model(**in_a).text_embeds

        emb_b = out_b.pooler_output if hasattr(out_b, "pooler_output") else out_b
        emb_a = out_a.pooler_output if hasattr(out_a, "pooler_output") else out_a

        emb_b = F.normalize(emb_b.mean(dim=0, keepdim=True), p=2, dim=-1)
        emb_a = F.normalize(emb_a.mean(dim=0, keepdim=True), p=2, dim=-1)
        tier1_matrix = torch.cat([emb_b, emb_a], dim=0)

        # 2. Tier 2 Container
        t2c_embs = []
        c_names = ["bottle", "cup", "tray"]
        for cname in c_names:
            inp = processor(text=TIER2_CONTAINER_PROMPTS[cname], padding="max_length", return_tensors="pt").to(device)
            out = model.get_text_features(inp["input_ids"]) if hasattr(model, 'get_text_features') else model(**inp).text_embeds
            emb = out.pooler_output if hasattr(out, "pooler_output") else out
            t2c_embs.append(F.normalize(emb.mean(dim=0, keepdim=True), p=2, dim=-1))
        t2c_matrix = torch.cat(t2c_embs, dim=0)

        # 3. Tier 2 Accessory
        t2a_embs = []
        a_names = ["closure", "lid"]
        for aname in a_names:
            inp = processor(text=TIER2_ACCESSORY_PROMPTS[aname], padding="max_length", return_tensors="pt").to(device)
            out = model.get_text_features(inp["input_ids"]) if hasattr(model, 'get_text_features') else model(**inp).text_embeds
            emb = out.pooler_output if hasattr(out, "pooler_output") else out
            t2a_embs.append(F.normalize(emb.mean(dim=0, keepdim=True), p=2, dim=-1))
        t2a_matrix = torch.cat(t2a_embs, dim=0)

        _ROUTER_TEXT_CACHE = {
            "tier1_matrix": tier1_matrix,
            "t2c_matrix": t2c_matrix,
            "t2a_matrix": t2a_matrix,
            "initialized": True,
            "device": device
        }
    return _ROUTER_TEXT_CACHE


def classify_packaging_type_siglip(
    img_rgb: np.ndarray,
    tbir_processor: Any,
    tbir_model: Any,
    device: str = DEVICE
) -> Tuple[str, float, Dict[str, float], str, bool]:
    """
    Hierarchical 2-Tier Multi-Prompt SigLIP Routing.
    Mengembalikan (detected_type, cat_conf, cat_scores, tier_tag, has_accessory_assembly).
    """
    if tbir_processor is None or tbir_model is None:
        return "bottle", 0.5, {c: (0.5 if c == "bottle" else 0.125) for c in PACKAGING_CATEGORY_NAMES}, "Fallback", False

    try:
        t_cache = get_router_text_embeddings(tbir_processor, tbir_model, device)
        ar = get_fast_bounding_ar(img_rgb)
        pil_img = Image.fromarray(img_rgb)
        inputs = tbir_processor(images=pil_img, return_tensors="pt").to(device)

        with torch.no_grad():
            if hasattr(tbir_model, "get_image_features"):
                img_res = tbir_model.get_image_features(inputs["pixel_values"])
                img_emb = img_res.pooler_output if hasattr(img_res, "pooler_output") else img_res
            else:
                out = tbir_model(**inputs)
                img_emb = out.image_embeds if hasattr(out, "image_embeds") else out.last_hidden_state[:, 0, :]
            img_emb = F.normalize(img_emb, p=2, dim=-1)

            # Tier 1: Body vs Accessory
            logits1 = (img_emb @ t_cache["tier1_matrix"].T) * 100.0
            p1 = logits1.softmax(dim=-1)[0].cpu().numpy()
            body_prob, acc_prob = float(p1[0]), float(p1[1])

            if ar >= 1.05:
                is_body = True
            elif ar <= 0.38:
                is_body = False if acc_prob >= 0.40 else True
            else:
                is_body = (body_prob >= acc_prob)

            has_accessory_assembly = bool(is_body and (acc_prob >= 0.15))

            if is_body:
                logits2 = (img_emb @ t_cache["t2c_matrix"].T) * 100.0
                p2 = logits2.softmax(dim=-1)[0].cpu().numpy()
                c_names = ["bottle", "cup", "tray"]
                win_idx = int(np.argmax(p2))
                pred = c_names[win_idx]
                conf = float(p2[win_idx])

                if pred == "cup" and ar >= 1.75:
                    pred = "bottle"
                    conf = max(conf, float(p2[0]))

                scores = {
                    "bottle": float(p2[0]),
                    "cup": float(p2[1]),
                    "tray": float(p2[2]),
                    "closure": round(float(acc_prob * 0.5), 4),
                    "lid": round(float(acc_prob * 0.5), 4)
                }
                return pred, conf, scores, "Container Body", has_accessory_assembly
            else:
                logits2 = (img_emb @ t_cache["t2a_matrix"].T) * 100.0
                p2 = logits2.softmax(dim=-1)[0].cpu().numpy()
                a_names = ["closure", "lid"]
                win_idx = int(np.argmax(p2))
                pred = a_names[win_idx]
                conf = float(p2[win_idx])

                if pred == "closure" and ar <= 0.30 and p2[1] >= 0.25:
                    pred = "lid"
                    conf = float(p2[1])
                elif pred == "lid" and ar >= 0.65:
                    pred = "closure"
                    conf = float(p2[0])

                scores = {
                    "bottle": 0.05,
                    "cup": 0.05,
                    "tray": 0.05,
                    "closure": float(p2[0]),
                    "lid": float(p2[1])
                }
                return pred, conf, scores, "Standalone Accessory", False
    except Exception as e:
        print(f"[WARN] Error klasifikasi Hierarchical SigLIP v8: {e}")
        return "bottle", 0.5, {c: (0.5 if c == "bottle" else 0.125) for c in PACKAGING_CATEGORY_NAMES}, "Fallback", False


def get_focused_yolo_classes(category: str) -> List[str]:
    """Mengambil daftar prompt kelas YOLO-World terfokus untuk kategori terpilih."""
    norm = (category or "bottle").lower().strip()
    return FOCUSED_YOLO_CLASSES.get(norm, FALLBACK_CONTAINER_CLASSES)


def classify_bottle_function_intent(
    img_rgb: np.ndarray,
    tbir_processor: Any,
    tbir_model: Any,
    device: str = DEVICE
) -> Tuple[str, float, Dict[str, float]]:
    """
    Mengevaluasi konteks semantik fungsi produk botol menggunakan SigLIP Zero-Shot Prompt Ensembling.
    Mengembalikan: (best_domain_key, confidence, all_domain_scores)
    """
    if tbir_processor is None or tbir_model is None:
        return "clean_empty_container", 1.0, {"clean_empty_container": 1.0}

    try:
        pil_img = Image.fromarray(img_rgb)
        domain_keys = list(BOTTLE_FUNCTION_DOMAINS.keys())
        domain_mean_embs = []

        with torch.no_grad():
            for d_key in domain_keys:
                p_list = BOTTLE_FUNCTION_DOMAINS[d_key]
                inp_txt = tbir_processor(text=p_list, padding="max_length", return_tensors="pt").to(device)
                if hasattr(tbir_model, "get_text_features"):
                    t_res = tbir_model.get_text_features(inp_txt["input_ids"])
                    t_emb = t_res if isinstance(t_res, torch.Tensor) else (t_res.pooler_output if hasattr(t_res, "pooler_output") else t_res)
                else:
                    out_txt = tbir_model(**inp_txt)
                    t_emb = out_txt.text_embeds if hasattr(out_txt, "text_embeds") else out_txt.last_hidden_state[:, 0, :]
                t_emb = F.normalize(t_emb, p=2, dim=-1)
                mean_t = F.normalize(t_emb.mean(dim=0, keepdim=True), p=2, dim=-1)
                domain_mean_embs.append(mean_t)

            stacked_txt = torch.cat(domain_mean_embs, dim=0)

            inp_img = tbir_processor(images=pil_img, return_tensors="pt").to(device)
            if hasattr(tbir_model, "get_image_features"):
                i_res = tbir_model.get_image_features(inp_img["pixel_values"])
                i_emb = i_res if isinstance(i_res, torch.Tensor) else (i_res.pooler_output if hasattr(i_res, "pooler_output") else i_res)
            else:
                out_img = tbir_model(**inp_img)
                i_emb = out_img.image_embeds if hasattr(out_img, "image_embeds") else out_img.last_hidden_state[:, 0, :]

            i_emb = F.normalize(i_emb, p=2, dim=-1)
            logits = (i_emb @ stacked_txt.T) * 100.0
            probs = logits.softmax(dim=-1)[0].cpu().numpy()

        best_idx = int(np.argmax(probs))
        scores = {dom: float(probs[i]) for i, dom in enumerate(domain_keys)}
        return domain_keys[best_idx], float(probs[best_idx]), scores
    except Exception as e:
        print(f"[WARN] Error klasifikasi intent fungsi botol SigLIP: {e}")
        return "clean_empty_container", 1.0, {"clean_empty_container": 1.0}


def detect_bottle_or_jar_subtype(
    img_rgb: np.ndarray,
    mask: np.ndarray,
    tbir_processor: Any,
    tbir_model: Any,
    device: str = DEVICE
) -> Tuple[str, float, float, Dict[str, Any]]:
    """
    Mendeteksi sub-tipe antara 'jar' (Toples bermulut lebar) vs 'bottle' (Botol leher sempit).
    Menggabungkan Geometri Native & SigLIP Multimodal Contrastive Probe.
    """
    mouth_ratio = 0.5
    ar_val = 2.0
    if mask is not None and np.sum(mask > 0) > 100:
        cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if cnts:
            c = max(cnts, key=cv2.contourArea)
            bx, by, bw, bh = cv2.boundingRect(c)
            ar_val = float(bh) / max(1.0, float(bw))
            crop_m = mask[by:by+bh, bx:bx+bw]
            h_c = crop_m.shape[0]
            s_top = np.sum(crop_m[:max(1, int(h_c * 0.15))] > 0, axis=1)
            s_mid = np.sum(crop_m[int(h_c * 0.45):int(h_c * 0.55)] > 0, axis=1)
            top_w = float(np.mean(s_top)) if len(s_top) > 0 else 1.0
            mid_w = float(np.mean(s_mid)) if len(s_mid) > 0 else 1.0
            mouth_ratio = top_w / max(1.0, mid_w)

    jar_prob = 0.5
    bot_prob = 0.5
    if tbir_processor is not None and tbir_model is not None and img_rgb is not None:
        try:
            pil_img = Image.fromarray(img_rgb)
            inputs = tbir_processor(text=JAR_SUBTYPE_PROMPTS, images=pil_img, padding="max_length", return_tensors="pt").to(device)
            with torch.no_grad():
                i_out = tbir_model.get_image_features(inputs["pixel_values"])
                t_out = tbir_model.get_text_features(inputs["input_ids"])
                i_emb = i_out.pooler_output if hasattr(i_out, "pooler_output") else i_out
                t_emb = t_out.pooler_output if hasattr(t_out, "pooler_output") else t_out
                im_emb = F.normalize(i_emb, p=2, dim=-1)
                tx_emb = F.normalize(t_emb, p=2, dim=-1)
                logits = (im_emb @ tx_emb.T) * 100.0
                probs = logits.softmax(dim=-1)[0].cpu().numpy()
                jar_prob = float(probs[0])
                bot_prob = float(probs[1])
        except Exception as e:
            print(f"[WARN] Error sub-type SigLIP probe: {e}")

    geom_is_jar = (mouth_ratio >= 0.72 and ar_val <= 1.80)
    siglip_is_jar = (jar_prob >= 0.70 and ar_val <= 1.95)

    if ar_val > 2.05:
        sub_type = "bottle"
        conf = bot_prob
    elif (geom_is_jar and jar_prob >= 0.35) or siglip_is_jar or (mouth_ratio >= 0.78 and ar_val <= 1.65):
        sub_type = "jar"
        conf = max(jar_prob, 0.75) if geom_is_jar else jar_prob
    else:
        sub_type = "bottle"
        conf = bot_prob

    meta = {
        "sub_type": sub_type,
        "jar_prob": round(jar_prob, 4),
        "bot_prob": round(bot_prob, 4),
        "mouth_ratio": round(mouth_ratio, 4),
        "aspect_ratio": round(ar_val, 4),
        "geom_is_jar": bool(geom_is_jar),
        "siglip_is_jar": bool(siglip_is_jar)
    }
    return sub_type, float(conf), float(mouth_ratio), meta


def classify_tray_function_intent(
    img_rgb: np.ndarray,
    tbir_processor: Any,
    tbir_model: Any,
    device: str = DEVICE
) -> Tuple[str, float, Dict[str, float]]:
    """
    Mengevaluasi konteks semantik fungsi produk tray/clamshell menggunakan SigLIP Zero-Shot Prompt Ensembling.
    Mengembalikan: (best_domain_key, confidence, all_domain_scores)
    """
    if tbir_processor is None or tbir_model is None:
        return "clean_empty_tray", 1.0, {"clean_empty_tray": 1.0}

    try:
        pil_img = Image.fromarray(img_rgb)
        domain_keys = list(TRAY_FUNCTION_DOMAINS.keys())
        domain_mean_embs = []

        with torch.no_grad():
            for d_key in domain_keys:
                p_list = TRAY_FUNCTION_DOMAINS[d_key]
                inp_txt = tbir_processor(text=p_list, padding="max_length", return_tensors="pt").to(device)
                if hasattr(tbir_model, "get_text_features"):
                    t_res = tbir_model.get_text_features(inp_txt["input_ids"])
                    t_emb = t_res if isinstance(t_res, torch.Tensor) else (t_res.pooler_output if hasattr(t_res, "pooler_output") else t_res)
                else:
                    out_txt = tbir_model(**inp_txt)
                    t_emb = out_txt.text_embeds if hasattr(out_txt, "text_embeds") else out_txt.last_hidden_state[:, 0, :]
                t_emb = F.normalize(t_emb, p=2, dim=-1)
                mean_t = F.normalize(t_emb.mean(dim=0, keepdim=True), p=2, dim=-1)
                domain_mean_embs.append(mean_t)

            stacked_txt = torch.cat(domain_mean_embs, dim=0)

            inp_img = tbir_processor(images=pil_img, return_tensors="pt").to(device)
            if hasattr(tbir_model, "get_image_features"):
                i_res = tbir_model.get_image_features(inp_img["pixel_values"])
                i_emb = i_res if isinstance(i_res, torch.Tensor) else (i_res.pooler_output if hasattr(i_res, "pooler_output") else i_res)
            else:
                out_img = tbir_model(**inp_img)
                i_emb = out_img.image_embeds if hasattr(out_img, "image_embeds") else out_img.last_hidden_state[:, 0, :]

            i_emb = F.normalize(i_emb, p=2, dim=-1)
            logits = (i_emb @ stacked_txt.T) * 100.0
            probs = logits.softmax(dim=-1)[0].cpu().numpy()

        best_idx = int(np.argmax(probs))
        scores = {dom: float(probs[i]) for i, dom in enumerate(domain_keys)}
        return domain_keys[best_idx], float(probs[best_idx]), scores
    except Exception as e:
        print(f"[WARN] Error klasifikasi intent fungsi tray SigLIP: {e}")
        return "clean_empty_tray", 1.0, {"clean_empty_tray": 1.0}
