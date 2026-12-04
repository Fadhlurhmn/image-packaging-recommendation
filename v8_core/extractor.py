# -*- coding: utf-8 -*-
"""
v8_core.extractor: DINOv2 and SigLIP feature extraction, HF cache sync, and image path resolution.
"""

import os
import re
import cv2
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from typing import Dict, Any, Tuple, Optional, List

from .constants import (
    DEVICE,
    DINO_DIM,
    BOTTLE_MONOLITHIC_DIM,
    IMAGENET_MEAN,
    IMAGENET_STD,
    HF_BUCKET_ID,
    HF_CACHE_DIR,
)
from .geometry import (
    pad_square,
    clean_mask,
    prepare_bottle_monolithic_crop,
    extract_bottle_diameter_signature,
    compute_fourier_descriptors,
    extract_bottle_macro_geometry,
    split_cup_zones,
    prepare_tray_crop,
    extract_tray_shape_14d,
    detect_food_in_cavity,
)

try:
    from huggingface_hub import get_token as hf_get_token
except ImportError:
    hf_get_token = lambda: None


def get_hf_auth_token(token: Optional[str] = None) -> Optional[str]:
    """Mengambil auth token Hugging Face secara otomatis."""
    return token or os.environ.get("HF_TOKEN") or os.environ.get("HUGGINGFACE_HUB_TOKEN") or (hf_get_token() if callable(hf_get_token) else None)


def sync_hf_bucket_catalog(
    bucket_id: str = HF_BUCKET_ID,
    target_dir: str = HF_CACHE_DIR,
    token: Optional[str] = None,
    prefix: Optional[str] = None
) -> int:
    """Sinkronisasi otomatis seluruh citra katalog dari Hugging Face Storage Bucket ke disk lokal."""
    auth_token = get_hf_auth_token(token)
    try:
        from huggingface_hub import HfApi
        api = HfApi()

        os.makedirs(target_dir, exist_ok=True)
        items = list(api.list_bucket_tree(bucket_id=bucket_id, prefix=prefix, token=auth_token))

        download_pairs = []
        for it in items:
            if getattr(it, "is_dir", False):
                continue
            r_path = it.path
            l_path = os.path.join(target_dir, r_path.replace("/", os.sep))
            if not os.path.exists(l_path) or os.path.getsize(l_path) == 0:
                os.makedirs(os.path.dirname(l_path), exist_ok=True)
                download_pairs.append((r_path, l_path))

        if not download_pairs:
            return 0

        chunk_size = 200
        for i in range(0, len(download_pairs), chunk_size):
            chunk = download_pairs[i:i + chunk_size]
            api.download_bucket_files(bucket_id=bucket_id, files=chunk, token=auth_token)

        return len(download_pairs)
    except Exception as e:
        print(f"[WARN] Gagal sinkronisasi HF Bucket '{bucket_id}': {e}")
        return 0


def resolve_image_path(raw_path: str, base_dir: Optional[str] = None) -> Optional[str]:
    """
    Mencari lokasi fisik dari path citra yang tercatat di payload Qdrant.
    Mendukung resolusi multi-tier: lokal, docker, static/catalog, dan on-demand HF bucket download.
    """
    if not raw_path:
        return None
    cleaned = raw_path.replace("\\", "/").strip()
    if os.path.exists(cleaned):
        return os.path.abspath(cleaned)

    rel_catalog = cleaned
    if cleaned.startswith("static/catalog/"):
        rel_catalog = cleaned[len("static/catalog/"):].lstrip("/")

    fn = os.path.basename(cleaned)
    stem, ext = os.path.splitext(fn)

    master_stem = re.sub(r'_aug_[a-zA-Z0-9_]+$', '', stem)
    fn_master_webp = f"{master_stem}.webp"
    fn_master_png = f"{master_stem}.png"
    fn_webp = f"{stem}.webp"
    sub = os.path.basename(os.path.dirname(cleaned))
    if sub.lower() in ("static", "catalog", "data_botol", "botol", "foto produk", "cup_image", "tray_image"):
        sub = None

    search_dirs = [
        base_dir,
        os.path.join("static", "catalog"),
        os.path.join("static", "catalog", "bottles"),
        os.path.join("static", "catalog", "Closeru"),
        os.path.join("static", "catalog", "cup"),
        os.path.join("static", "catalog", "lid"),
        os.path.join("static", "catalog", "tray"),
        os.path.join("static", "catalog", "closure"),
        os.path.join("static", "catalog", "trays"),
        os.path.join("static", "catalog", "cups"),
        os.path.join("static"),
        "bottles",
        "Closeru",
        "cup",
        "lid",
        "tray",
        os.path.join(".", "bottles"),
        os.path.join(".", "Closeru"),
        os.path.join(".", "cup"),
        os.path.join(".", "lid"),
        os.path.join(".", "tray"),
        os.path.join("/data", "bottles"),
        os.path.join("/data", "Closeru"),
        os.path.join("/data", "cup"),
        os.path.join("/data", "lid"),
        os.path.join("/data", "tray"),
        os.path.join("/app", "bottles"),
        os.path.join("/app", "Closeru"),
        os.path.join("/app", "cup"),
        os.path.join("/app", "lid"),
        os.path.join("/app", "tray"),
        os.path.join("/data", "static", "catalog", "bottles"),
        os.path.join("/data", "static", "catalog", "Closeru"),
        os.path.join("/data", "static", "catalog", "cup"),
        os.path.join("/data", "static", "catalog", "lid"),
        os.path.join("/data", "static", "catalog", "tray"),
        os.path.join("/data", "static", "catalog"),
        os.path.join("/data", "catalog"),
        os.path.join("/data"),
        os.path.join("/app", "static", "catalog", "bottles"),
        os.path.join("/app", "static", "catalog", "Closeru"),
        os.path.join("/app", "static", "catalog", "cup"),
        os.path.join("/app", "static", "catalog", "lid"),
        os.path.join("/app", "static", "catalog", "tray"),
        os.path.join("/app", "static", "catalog"),
        os.path.join("/app", "static"),
        os.path.join("tray_image", "Tray"),
        os.path.join("cup_image", "Cup"),
        "tray_image",
        "cup_image",
        ".",
        "data_botol",
        os.path.join(".", "cup_image"),
        os.path.join(".", "tray_image"),
        os.path.join(".", "data_botol"),
    ]

    for sd in search_dirs:
        if not sd or not os.path.exists(sd):
            continue
        candidates = [
            os.path.join(sd, rel_catalog),
            os.path.join(sd, sub, fn_master_webp) if sub else None,
            os.path.join(sd, fn_master_webp),
            os.path.join(sd, sub, fn_master_png) if sub else None,
            os.path.join(sd, fn_master_png),
            os.path.join(sd, "Closeru", sub, fn) if sub else None,
            os.path.join(sd, "Closeru", fn),
            os.path.join(sd, "lid", sub, fn) if sub else None,
            os.path.join(sd, "lid", fn),
            os.path.join(sd, "bottles", fn_master_webp),
            os.path.join(sd, "cup", sub, fn_master_webp) if sub else None,
            os.path.join(sd, "cup", fn_master_webp),
            os.path.join(sd, "tray", sub, fn_master_webp) if sub else None,
            os.path.join(sd, "tray", fn_master_webp),
            os.path.join(sd, sub, fn) if sub else None,
            os.path.join(sd, fn),
            os.path.join(sd, "Closeru", sub, f"{master_stem}{ext}") if sub else None,
            os.path.join(sd, "Closeru", f"{master_stem}{ext}"),
            os.path.join(sd, "lid", f"{master_stem}{ext}"),
            os.path.join(sd, "Tray", sub, f"{master_stem}{ext}") if sub else None,
            os.path.join(sd, "Cup", sub, f"{master_stem}{ext}") if sub else None,
            os.path.join(sd, "Botol", sub, f"{master_stem}{ext}") if sub else None,
        ]
        for cand in candidates:
            if cand and os.path.exists(cand) and os.path.getsize(cand) > 0:
                return os.path.abspath(cand)

    hf_bucket = os.environ.get("HF_BUCKET_ID", "Fadhlu/botol")
    hf_token = get_hf_auth_token()

    hf_candidates = []
    for cat_root in ("bottles/", "Closeru/", "cup/", "lid/", "tray/"):
        if rel_catalog.startswith(cat_root):
            hf_candidates.append(rel_catalog)
            break
        elif rel_catalog.lower().startswith(cat_root.lower()):
            hf_candidates.append(cat_root + rel_catalog.split("/", 1)[1])
            break

    hf_candidates.extend([
        f"bottles/{fn_master_webp}",
        f"bottles/{fn_webp}",
        f"bottles/{fn}",
        f"Closeru/{sub}/{fn}" if sub else None,
        f"Closeru/{sub}/{fn_master_png}" if sub else None,
        f"Closeru/{fn}",
        f"Closeru/{fn_master_png}",
        f"Closeru/{fn_master_webp}",
        f"lid/{sub}/{fn}" if sub else None,
        f"lid/{fn}",
        f"lid/{fn_master_png}",
        f"lid/{fn_master_webp}",
        f"cup/{sub}/{fn_master_webp}" if sub else None,
        f"cup/{fn_master_webp}",
        f"cup/{fn_webp}",
        f"cup/{fn}",
        f"tray/{sub}/{fn_master_webp}" if sub else None,
        f"tray/{fn_master_webp}",
        f"tray/{fn_webp}",
        f"tray/{fn}",
    ])

    seen_cands = set()
    clean_hf_candidates = []
    for c in hf_candidates:
        if c and c not in seen_cands:
            seen_cands.add(c)
            clean_hf_candidates.append(c)

    for hf_c in clean_hf_candidates:
        local_cached = os.path.join(HF_CACHE_DIR, hf_c.replace("/", os.sep))
        if os.path.exists(local_cached) and os.path.getsize(local_cached) > 0:
            return os.path.abspath(local_cached)

    try:
        from huggingface_hub import HfApi
        api = HfApi()
        for hf_c in clean_hf_candidates:
            dest_local = os.path.join(HF_CACHE_DIR, hf_c.replace("/", os.sep))
            os.makedirs(os.path.dirname(dest_local), exist_ok=True)
            try:
                api.download_bucket_files(
                    bucket_id=hf_bucket,
                    files=[(hf_c, dest_local)],
                    token=hf_token
                )
                if os.path.exists(dest_local) and os.path.getsize(dest_local) > 0:
                    return os.path.abspath(dest_local)
            except Exception:
                continue
    except Exception:
        pass

    return None


def normalize_adaptive_grayscale_clahe(crop_rgb: np.ndarray, crop_mask: Optional[np.ndarray] = None) -> np.ndarray:
    """
    Normalisasi adaptif untuk citra kemasan yang berwarna pekat / gelap (misal botol hijau/amber/hitam di ruangan minim cahaya).
    Menghilangkan bias warna gelap terhadap DINOv2 dan mempertegas kontras geometri/siluet leher dan bodi.
    Citra studio bening transparan tetap dipertahankan dalam format RGB aslinya.
    """
    if crop_rgb is None or crop_rgb.size == 0:
        return crop_rgb

    hsv = cv2.cvtColor(crop_rgb, cv2.COLOR_RGB2HSV)
    mask_fg = (crop_mask > 0) if (crop_mask is not None and np.sum(crop_mask > 0) > 10) else (np.mean(crop_rgb, axis=2) < 240)
    if np.sum(mask_fg) == 0:
        return crop_rgb

    mean_sat = float(np.mean(hsv[:, :, 1][mask_fg]))
    mean_val = float(np.mean(hsv[:, :, 2][mask_fg]))

    # Aktifkan jika berwarna jenuh (mean_sat > 40) atau underexposed/gelap (mean_val < 110)
    if mean_sat > 40.0 or mean_val < 110.0:
        gray = cv2.cvtColor(crop_rgb, cv2.COLOR_RGB2GRAY)
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        norm_gray = clahe.apply(gray)
        if crop_mask is not None and np.sum(crop_mask > 0) > 0:
            norm_gray[crop_mask == 0] = 255
        return cv2.cvtColor(norm_gray, cv2.COLOR_GRAY2RGB)

    return crop_rgb


@torch.no_grad()
def extract_dinov2_masked_patch_features(
    crop_rgb: np.ndarray,
    crop_mask: np.ndarray,
    dino_model: Any,
    input_size: int = 448
) -> np.ndarray:
    """DINOv2 Masked Patch Pooling (1536-dim): CLS Token (768-d) + Masked Patch Pooling (768-d)."""
    if dino_model is None:
        return np.zeros(DINO_DIM * 2, dtype=np.float32)

    # Terapkan normalisasi adaptif jika kueri memiliki bias warna gelap/pekat
    norm_input_rgb = normalize_adaptive_grayscale_clahe(crop_rgb, crop_mask)

    sq_rgb = cv2.resize(pad_square(norm_input_rgb, value=255), (input_size, input_size), interpolation=cv2.INTER_AREA)
    sq_mask = cv2.resize(pad_square(crop_mask, value=0), (input_size, input_size), interpolation=cv2.INTER_NEAREST)

    norm_rgb = (sq_rgb.astype(np.float32) / 255.0 - IMAGENET_MEAN) / IMAGENET_STD
    tensor = torch.from_numpy(norm_rgb.transpose(2, 0, 1)).unsqueeze(0).float().to(DEVICE)

    out = dino_model(pixel_values=tensor).last_hidden_state
    cls_token = out[:, 0, :]
    patch_tokens = out[:, 1:, :]

    grid_size = input_size // 14
    mask_small = cv2.resize(sq_mask, (grid_size, grid_size), interpolation=cv2.INTER_NEAREST)
    fg_mask = (mask_small.reshape(-1) > 0).astype(np.float32)

    k_erode = max(3, int(grid_size * 0.15))
    inner_mask_small = cv2.erode(mask_small, cv2.getStructuringElement(cv2.MORPH_RECT, (k_erode, k_erode)))
    flange_mask_small = ((mask_small > 0) & (inner_mask_small == 0)).astype(np.float32)

    has_food = False
    if np.sum(inner_mask_small > 0) > 10:
        inner_mask_full = cv2.resize(inner_mask_small, (input_size, input_size), interpolation=cv2.INTER_NEAREST)
        inner_pixels = sq_rgb[inner_mask_full > 0]
        if len(inner_pixels) > 50:
            std_rgb = float(np.std(inner_pixels, axis=0).mean())
            hsv = cv2.cvtColor(sq_rgb, cv2.COLOR_RGB2HSV)
            mean_sat = float(np.mean(hsv[:, :, 1][inner_mask_full > 0]))
            if std_rgb > 25.0 or mean_sat > 25.0:
                has_food = True

    if has_food and np.sum(flange_mask_small) > 5:
        flange_flat = flange_mask_small.reshape(-1)
        inner_flat = (inner_mask_small.reshape(-1) > 0).astype(np.float32)
        weight_flat = 0.85 * flange_flat + 0.15 * inner_flat
        w_tensor = torch.from_numpy(weight_flat).unsqueeze(0).unsqueeze(-1).to(DEVICE)
        masked_patches = patch_tokens * w_tensor
        patch_avg = masked_patches.sum(dim=1) / (w_tensor.sum(dim=1) + 1e-6)
    elif np.sum(fg_mask) > 5:
        fg_tensor = torch.from_numpy(fg_mask).unsqueeze(0).unsqueeze(-1).to(DEVICE)
        masked_patches = patch_tokens * fg_tensor
        patch_avg = masked_patches.sum(dim=1) / (fg_tensor.sum(dim=1) + 1e-6)
    else:
        patch_avg = patch_tokens.mean(dim=1)

    cls_norm = F.normalize(cls_token, p=2, dim=1)
    patch_norm = F.normalize(patch_avg, p=2, dim=1)

    fused = torch.cat([cls_norm, patch_norm], dim=1)
    return F.normalize(fused, p=2, dim=1)[0].cpu().numpy().astype(np.float32)


@torch.no_grad()
def extract_dinov2_zone_features(
    crop_rgb: np.ndarray,
    crop_mask: np.ndarray,
    dino_model: Any,
    input_size: int = 224
) -> np.ndarray:
    """Ekstraksi CLS Token DINOv2 (768-dim) untuk zona lokal cup."""
    if dino_model is None:
        return np.zeros(DINO_DIM, dtype=np.float32)
    sq_rgb = cv2.resize(pad_square(crop_rgb, value=255), (input_size, input_size), interpolation=cv2.INTER_AREA)
    norm_rgb = (sq_rgb.astype(np.float32) / 255.0 - IMAGENET_MEAN) / IMAGENET_STD
    tensor = torch.from_numpy(norm_rgb.transpose(2, 0, 1)).unsqueeze(0).float().to(DEVICE)
    out = dino_model(pixel_values=tensor).last_hidden_state
    cls_token = out[:, 0, :]
    return F.normalize(cls_token, p=2, dim=1)[0].cpu().numpy().astype(np.float32)


@torch.no_grad()
def extract_siglip_tbir_features(
    img_rgb: np.ndarray,
    tbir_processor: Any,
    tbir_model: Any
) -> np.ndarray:
    """Ekstraksi TBIR SigLIP 768-dim untuk query multimodal atau visual."""
    pil_img = Image.fromarray(img_rgb)
    inputs = tbir_processor(images=pil_img, return_tensors="pt").to(DEVICE)

    if hasattr(tbir_model, "get_image_features"):
        out = tbir_model.get_image_features(**inputs)
    else:
        out = tbir_model(**inputs)

    if isinstance(out, torch.Tensor):
        feat = out
    elif hasattr(out, "image_embeds") and out.image_embeds is not None:
        feat = out.image_embeds
    elif hasattr(out, "pooler_output") and out.pooler_output is not None:
        feat = out.pooler_output
    else:
        feat = out.last_hidden_state[:, 0, :]

    return F.normalize(feat, p=2, dim=-1)[0].cpu().numpy().astype(np.float32)


def extract_pipeline_v8_features(
    img_rgb: np.ndarray,
    mask_clean: np.ndarray,
    detected_type: str = "bottle",
    dino_model: Optional[Any] = None,
    tbir_processor: Optional[Any] = None,
    tbir_model: Optional[Any] = None
) -> Dict[str, Any]:
    """
    Ekstraksi Fitur Lengkap Pipeline v8:
    - Bottle : Monolithic Full Contour (1600-d)
    - Cup    : Dual-Zone Rim + Base (1550-d)
    - Tray   : DINOv2 Masked Patch + 14-d Shape (1550-d)
    - TBIR   : SigLIP (768-d)
    """
    norm_type = (detected_type or "bottle").lower().strip()
    if norm_type == "closeru":
        norm_type = "closure"
    if norm_type not in {"bottle", "cup", "tray", "closure", "lid"}:
        norm_type = "bottle"

    h_img, w_img = img_rgb.shape[:2] if img_rgb is not None else (600, 600)
    fallback_dim = BOTTLE_MONOLITHIC_DIM if norm_type == "bottle" else (768 if norm_type in ("closure", "lid") else 1550)
    fallback_result = {
        "type": norm_type,
        "named_vectors": {},
        "composite_vector": np.zeros(fallback_dim, dtype=np.float32),
        "tbir_vector": None,
        "meta": {
            "visual_boxes": {
                "global": {"bbox": [0, 0, w_img, h_img], "color": "#10B981", "label": norm_type.capitalize()}
            },
            "upright_rgb": img_rgb if img_rgb is not None else np.zeros((600, 600, 3), dtype=np.uint8),
            "upright_mask": mask_clean if mask_clean is not None else np.zeros((600, 600), dtype=np.uint8)
        }
    }

    try:
        if img_rgb is None or img_rgb.size == 0:
            return fallback_result

        contours, _ = cv2.findContours(mask_clean, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if contours:
            c = max(contours, key=cv2.contourArea)
            bx, by, bw, bh = cv2.boundingRect(c)
            if bw > 5 and bh > 5:
                crop_rgb = img_rgb[by:by+bh, bx:bx+bw]
                crop_mask = mask_clean[by:by+bh, bx:bx+bw]
            else:
                crop_rgb = img_rgb
                crop_mask = mask_clean
        else:
            crop_rgb = img_rgb
            crop_mask = np.ones(img_rgb.shape[:2], dtype=np.uint8) * 255

        result: Dict[str, Any] = {
            "type": norm_type,
            "named_vectors": {},
            "composite_vector": None,
            "tbir_vector": None,
            "meta": {}
        }

        # A. BOTOL: OPSI B MONOLITHIC FULL CONTOUR (1600-dim)
        if norm_type == "bottle":
            crops, meta = prepare_bottle_monolithic_crop(crop_rgb, crop_mask)
            cr_rgb, cr_mask = crops.get("global", (crop_rgb, crop_mask))

            dino_masked = extract_dinov2_masked_patch_features(cr_rgb, cr_mask, dino_model, input_size=448)
            diam_sig = extract_bottle_diameter_signature(cr_mask, n_samples=32)
            fourier_desc = compute_fourier_descriptors(cr_mask, n_descriptors=20)
            macro_geom = extract_bottle_macro_geometry(cr_mask)

            fused_1600 = np.hstack([
                np.sqrt(0.70) * dino_masked,
                np.sqrt(0.15) * diam_sig,
                np.sqrt(0.10) * fourier_desc,
                np.sqrt(0.05) * macro_geom
            ])
            comp = (fused_1600 / (np.linalg.norm(fused_1600) + 1e-8)).astype(np.float32)
            result["named_vectors"]["cbir_global"] = comp
            result["composite_vector"] = comp
            result["meta"] = meta

        # B. CUP: RIM + BASE DUAL-ZONE (1550-dim)
        elif norm_type == "cup":
            crops, meta = split_cup_zones(crop_rgb, crop_mask)
            zone_order = ["rim", "base"]
            fused_parts = []

            for z in zone_order:
                cr_rgb, cr_mask = crops.get(z, (crop_rgb, crop_mask))
                dino_v = extract_dinov2_zone_features(cr_rgb, cr_mask, dino_model)
                fourier_v = compute_fourier_descriptors(cr_mask, 18)

                zone_v = np.hstack([np.sqrt(0.85) * dino_v, np.sqrt(0.15) * fourier_v])
                zone_v = (zone_v / (np.linalg.norm(zone_v) + 1e-8)).astype(np.float32)
                result["named_vectors"][f"cbir_{z}"] = zone_v
                fused_parts.append(np.sqrt(0.50) * zone_v)

            comp = np.hstack(fused_parts)
            result["composite_vector"] = (comp / (np.linalg.norm(comp) + 1e-8)).astype(np.float32)
            result["meta"] = meta

        # C. TRAY: MONOLITHIC + 14-d SHAPE (1550-dim)
        elif norm_type == "tray":
            crops, meta = prepare_tray_crop(crop_rgb, crop_mask)
            cr_rgb, cr_mask = crops.get("global", (crop_rgb, crop_mask))

            dino_masked = extract_dinov2_masked_patch_features(cr_rgb, cr_mask, dino_model, input_size=448)
            shape_14 = extract_tray_shape_14d(cr_mask)

            fused = np.hstack([np.sqrt(0.75) * dino_masked, np.sqrt(0.25) * shape_14])
            comp = (fused / (np.linalg.norm(fused) + 1e-8)).astype(np.float32)

            result["named_vectors"]["cbir_global"] = comp
            result["composite_vector"] = comp
            result["meta"] = meta

        # D. CLOSURE & LID: DINOv2 CLS TOKEN 768-DIM
        elif norm_type in ("closure", "lid"):
            sq_rgb = cv2.resize(pad_square(crop_rgb, value=255), (224, 224), interpolation=cv2.INTER_AREA)
            norm_rgb = (sq_rgb.astype(np.float32) / 255.0 - IMAGENET_MEAN) / IMAGENET_STD
            tensor = torch.from_numpy(norm_rgb.transpose(2, 0, 1)).unsqueeze(0).float().to(DEVICE)
            out = dino_model(pixel_values=tensor).last_hidden_state
            cls_token = out[:, 0, :]
            dino_cls = F.normalize(cls_token, p=2, dim=1)[0].cpu().numpy().astype(np.float32)

            result["named_vectors"]["cbir_global"] = dino_cls
            result["composite_vector"] = dino_cls
            result["meta"] = {
                "visual_boxes": {
                    "global": {
                        "bbox": [0, 0, w_img, h_img],
                        "color": "#F59E0B" if norm_type == "closure" else "#EC4899",
                        "label": "Closeru (Cap)" if norm_type == "closure" else "Lid (Cup Cover)"
                    }
                },
                "upright_rgb": img_rgb,
                "upright_mask": mask_clean
            }

        has_food, std_c, sat_c = detect_food_in_cavity(crop_rgb, crop_mask)
        if result["meta"] is not None:
            result["meta"]["has_food"] = has_food
            result["meta"]["cavity_std_rgb"] = std_c
            result["meta"]["cavity_mean_sat"] = sat_c

        if tbir_processor is not None and tbir_model is not None:
            target_tbir_img = crop_rgb if (crop_rgb is not None and crop_rgb.size > 0) else img_rgb
            result["tbir_vector"] = extract_siglip_tbir_features(target_tbir_img, tbir_processor, tbir_model)

        if result["composite_vector"] is None:
            result["composite_vector"] = fallback_result["composite_vector"]
        if not result["meta"]:
            result["meta"] = fallback_result["meta"]

        return result
    except Exception as e:
        print(f"[ERROR] Ekstraksi fitur v8 gagal: {e}")
        return fallback_result
