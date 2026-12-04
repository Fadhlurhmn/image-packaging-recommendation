# -*- coding: utf-8 -*-
"""
v8_core.geometry: Mask cleaning, contour processing, PCA alignment, zone splitting, and geometric feature extraction.
"""

import cv2
import numpy as np
from typing import Dict, Any, Tuple, Optional, List
from .constants import MACRO_GEOM_DIM


def clean_mask(mask: np.ndarray) -> np.ndarray:
    """Membersihkan noise mask: thresholding, closing, dan mengambil komponen terbesar."""
    if mask is None or np.sum(mask > 0) == 0:
        return np.zeros((100, 100), dtype=np.uint8)

    binary = (mask > 127).astype(np.uint8) * 255
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    closed = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel, iterations=2)

    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(closed, connectivity=8)
    if num_labels <= 1:
        return closed

    max_idx = 1 + np.argmax(stats[1:, cv2.CC_STAT_AREA])
    return (labels == max_idx).astype(np.uint8) * 255


def get_fast_bounding_ar(img_rgb: np.ndarray) -> float:
    """Menghitung aspect ratio (H/W) kontur secara instan melalui downsampling."""
    H, W = img_rgb.shape[:2]
    scale = 300.0 / max(H, W) if max(H, W) > 300 else 1.0
    if scale < 1.0:
        small = cv2.resize(img_rgb, (int(W * scale), int(H * scale)), interpolation=cv2.INTER_AREA)
    else:
        small = img_rgb
    gray = cv2.cvtColor(small, cv2.COLOR_RGB2GRAY)
    border_px = np.concatenate([gray[0, :], gray[-1, :], gray[:, 0], gray[:, -1]])
    if np.mean(border_px) > 220:
        _, thresh = cv2.threshold(gray, 235, 255, cv2.THRESH_BINARY_INV)
    else:
        blurred = cv2.GaussianBlur(gray, (5, 5), 0)
        _, thresh = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    cnts, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if cnts:
        c = max(cnts, key=cv2.contourArea)
        bx, by, bw, bh = cv2.boundingRect(c)
        if bw > 10 and bh > 10:
            return float(bh) / float(bw)
    return float(H) / float(W)


def inspect_packaging_geometry(
    detected_type: str,
    box: Optional[np.ndarray],
    mask: np.ndarray
) -> Dict[str, Any]:
    """
    Inspeksi geometri kemasan (Aspect Ratio, Taper, Convexity) sebagai deskriptor bentuk
    tanpa membelokkan/menimpa rute kategori utama yang sudah diputuskan SigLIP.
    """
    final_type = (detected_type or "bottle").lower().strip()
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return {"shape_tag": "unknown", "aspect_ratio": 1.0, "taper": 1.0}

    c = max(contours, key=cv2.contourArea)
    bx, by, bw, bh = cv2.boundingRect(c)
    if bw < 5 or bh < 5:
        return {"shape_tag": "tiny", "aspect_ratio": 1.0, "taper": 1.0}

    ar = float(bh) / float(bw)

    crop_m = mask[by:by+bh, bx:bx+bw]
    h_c = crop_m.shape[0]
    s_top = np.sum(crop_m[:max(1, int(h_c * 0.15))] > 0, axis=1)
    s_bot = np.sum(crop_m[int(h_c * 0.85):] > 0, axis=1)
    w_top = float(np.mean(s_top)) if len(s_top) > 0 else 1.0
    w_bot = float(np.mean(s_bot)) if len(s_bot) > 0 else 1.0
    taper = (w_top / max(1.0, w_bot))

    shape_tag = "standard"
    if final_type == "bottle":
        if ar <= 0.85:
            shape_tag = "squat_wide_jar"  # Toples/jar ceper
        elif ar > 2.2:
            shape_tag = "tall_slender_bottle"
    elif final_type == "cup":
        if taper > 1.3:
            shape_tag = "conical_drink_cup"
        elif ar <= 0.8:
            shape_tag = "dessert_pudding_cup"
    elif final_type == "tray":
        if ar <= 0.6:
            shape_tag = "wide_shallow_tray"
        else:
            shape_tag = "deep_meal_container"

    return {
        "shape_tag": shape_tag,
        "aspect_ratio": round(ar, 3),
        "taper": round(taper, 3),
        "bbox": [int(bx), int(by), int(bw), int(bh)]
    }


def refine_mask_remove_hands(
    mask: np.ndarray,
    box: Optional[np.ndarray] = None,
    packaging_type: str = "bottle"
) -> np.ndarray:
    """Menghilangkan jari/tangan pegangan menggunakan morphological opening."""
    if mask is None or np.sum(mask > 0) == 0:
        return mask

    clean_m = clean_mask(mask)
    if packaging_type == "tray":
        return clean_m

    k_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    opened = cv2.morphologyEx(clean_m, cv2.MORPH_OPEN, k_open, iterations=1)
    return clean_mask(opened)


def align_upright_pca(img_rgb: np.ndarray, mask: np.ndarray) -> Tuple[np.ndarray, np.ndarray, float]:
    """Menyelaraskan orientasi kemasan tegak lurus vertikal menggunakan PCA."""
    coords = np.column_stack(np.where(mask > 0))
    if len(coords) < 100:
        return img_rgb, mask, 0.0

    mean, eigvec = cv2.PCACompute(coords.astype(np.float32), mean=np.empty((0)))
    angle_rad = np.arctan2(eigvec[0, 0], eigvec[0, 1])
    angle_deg = float(np.degrees(angle_rad))

    rot_angle = angle_deg - 90.0 if angle_deg > 0 else angle_deg + 90.0
    if abs(rot_angle) < 2.0:
        return img_rgb, mask, 0.0

    h, w = mask.shape
    center = (float(mean[0, 1]), float(mean[0, 0]))
    M = cv2.getRotationMatrix2D(center, rot_angle, 1.0)

    rot_rgb = cv2.warpAffine(img_rgb, M, (w, h), flags=cv2.INTER_LINEAR, borderValue=(255, 255, 255))
    rot_mask = cv2.warpAffine(mask, M, (w, h), flags=cv2.INTER_NEAREST, borderValue=0)
    return rot_rgb, clean_mask(rot_mask), float(rot_angle)


def pad_square(img: np.ndarray, value: int = 255) -> np.ndarray:
    """Pad citra atau mask menjadi bujursangkar (persegi)."""
    h, w = img.shape[:2]
    if h == w:
        return img
    max_dim = max(h, w)
    top = (max_dim - h) // 2
    bottom = max_dim - h - top
    left = (max_dim - w) // 2
    right = max_dim - w - left

    if len(img.shape) == 3:
        return cv2.copyMakeBorder(img, top, bottom, left, right, cv2.BORDER_CONSTANT, value=[value]*3)
    return cv2.copyMakeBorder(img, top, bottom, left, right, cv2.BORDER_CONSTANT, value=value)


def extract_composite_subcrops(
    img_rgb: np.ndarray,
    det_box: Optional[np.ndarray],
    detected_type: str = "bottle"
) -> Dict[str, Any]:
    """
    Guardian Fallback RoI Splitter (Composite Packaging: Container + Accessory).
    Membagi kemasan komposit utuh menjadi 2 RoI terfokus: Body Crop dan Accessory Crop.
    """
    H, W = img_rgb.shape[:2]
    if det_box is not None and len(det_box) >= 4:
        bx1, by1, bx2, by2 = [int(v) for v in det_box[:4]]
        bx1, by1 = max(0, bx1), max(0, by1)
        bx2, by2 = min(W, bx2), min(H, by2)
    else:
        bx1, by1, bx2, by2 = 0, 0, W, H

    bw = max(10, bx2 - bx1)
    bh = max(10, by2 - by1)
    norm = (detected_type or "bottle").lower().strip()

    if norm in ("bottle", "jar"):
        h_cap = int(bh * 0.28)
        y_cap_start = by1
        y_cap_end = min(by2, by1 + h_cap)

        if norm == "bottle":
            cx = (bx1 + bx2) // 2
            w_cap = int(bw * 0.65)
            x_cap_start = max(0, cx - w_cap // 2)
            x_cap_end = min(W, cx + w_cap // 2)
        else:
            x_cap_start, x_cap_end = bx1, bx2

        y_body_start = min(by2 - 10, by1 + int(bh * 0.15))
        y_body_end = by2
        x_body_start, x_body_end = bx1, bx2

    elif norm == "cup":
        h_lid = int(bh * 0.22)
        y_cap_start = by1
        y_cap_end = min(by2, by1 + h_lid)
        x_cap_start, x_cap_end = bx1, bx2

        y_body_start = min(by2 - 10, by1 + int(bh * 0.10))
        y_body_end = by2
        x_body_start, x_body_end = bx1, bx2

    elif norm == "tray":
        h_lid = int(bh * 0.30)
        y_cap_start = by1
        y_cap_end = min(by2, by1 + h_lid)
        x_cap_start, x_cap_end = bx1, bx2

        y_body_start = min(by2 - 10, by1 + int(bh * 0.15))
        y_body_end = by2
        x_body_start, x_body_end = bx1, bx2

    elif norm in ("closure", "lid"):
        y_cap_start = by1
        y_cap_end = by2
        x_cap_start, x_cap_end = bx1, bx2

        if (H - by2) > int(bh * 0.5):
            y_body_start = min(H - 10, by1 + int(bh * 0.40))
            y_body_end = H
            cx = (bx1 + bx2) // 2
            w_body = max(bw * 2, int(W * 0.7))
            x_body_start = max(0, cx - w_body // 2)
            x_body_end = min(W, cx + w_body // 2)
        else:
            y_body_start = by1
            y_body_end = by2
            x_body_start = bx1
            x_body_end = bx2
    else:
        y_cap_start, y_cap_end = by1, min(by2, by1 + int(bh * 0.25))
        x_cap_start, x_cap_end = bx1, bx2
        y_body_start, y_body_end = by1, by2
        x_body_start, x_body_end = bx1, bx2

    accessory_crop = img_rgb[y_cap_start:y_cap_end, x_cap_start:x_cap_end]
    body_crop = img_rgb[y_body_start:y_body_end, x_body_start:x_body_end]

    if accessory_crop.size == 0 or accessory_crop.shape[0] < 5 or accessory_crop.shape[1] < 5:
        accessory_crop = img_rgb[by1:by2, bx1:bx2]
    if body_crop.size == 0 or body_crop.shape[0] < 5 or body_crop.shape[1] < 5:
        body_crop = img_rgb[by1:by2, bx1:bx2]

    acc_padded = pad_square(accessory_crop, value=255)
    body_padded = pad_square(body_crop, value=255)

    return {
        "accessory_crop": acc_padded,
        "body_crop": body_padded,
        "raw_accessory_crop": accessory_crop,
        "raw_body_crop": body_crop,
        "accessory_box": [x_cap_start, y_cap_start, x_cap_end, y_cap_end],
        "body_box": [x_body_start, y_body_start, x_body_end, y_body_end]
    }


def prepare_bottle_monolithic_crop(
    img_rgb: np.ndarray,
    mask: np.ndarray
) -> Tuple[Dict[str, Tuple[np.ndarray, np.ndarray]], Dict[str, Any]]:
    """Menyelaraskan orientasi tegak botol dan mengambil crop monolitik penuh tanpa zonasi."""
    upright_rgb, upright_mask, pca_angle = align_upright_pca(img_rgb, mask)
    contours, _ = cv2.findContours(upright_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return {"global": (upright_rgb, upright_mask)}, {"pca_angle": 0.0}

    c = max(contours, key=cv2.contourArea)
    bx, by, bw, bh = cv2.boundingRect(c)

    h_c = max(10, bh)
    s_top = np.sum(upright_mask[by:by+int(h_c*0.20), bx:bx+bw] > 0, axis=1)
    s_bot = np.sum(upright_mask[by+int(h_c*0.80):by+bh, bx:bx+bw] > 0, axis=1)
    top_w = float(np.mean(s_top)) if len(s_top) > 0 else 1.0
    bot_w = float(np.mean(s_bot)) if len(s_bot) > 0 else 1.0

    is_upside_down = False
    if top_w > bot_w * 1.35:
        upright_rgb = cv2.rotate(upright_rgb, cv2.ROTATE_180)
        upright_mask = clean_mask(cv2.rotate(upright_mask, cv2.ROTATE_180))
        is_upside_down = True
        contours, _ = cv2.findContours(upright_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        c = max(contours, key=cv2.contourArea)
        bx, by, bw, bh = cv2.boundingRect(c)

    pad_y = int(bh * 0.02)
    pad_x = int(bw * 0.02)
    y1 = max(0, by - pad_y)
    y2 = min(upright_mask.shape[0], by + bh + pad_y)
    x1 = max(0, bx - pad_x)
    x2 = min(upright_mask.shape[1], bx + bw + pad_x)

    crop_rgb = upright_rgb[y1:y2, x1:x2]
    crop_mask = upright_mask[y1:y2, x1:x2]

    meta = {
        "pca_angle": float(pca_angle),
        "is_upside_down": is_upside_down,
        "upright_rgb": upright_rgb,
        "upright_mask": upright_mask,
        "visual_boxes": {
            "global": {
                "bbox": [x1, y1, x2, y2],
                "color": "#3B82F6",
                "label": "Bottle Monolithic"
            }
        }
    }
    return {"global": (crop_rgb, crop_mask)}, meta


def extract_bottle_diameter_signature(mask: np.ndarray, n_samples: int = 32) -> np.ndarray:
    """1D Diameter Signature: Mengukur diameter lebar kontur sepanjang sumbu vertikal botol."""
    if mask is None or np.sum(mask > 0) == 0:
        return np.zeros(n_samples, dtype=np.float32)

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return np.zeros(n_samples, dtype=np.float32)

    c = max(contours, key=cv2.contourArea)
    bx, by, bw, bh = cv2.boundingRect(c)
    if bh < 10 or bw < 5:
        return np.zeros(n_samples, dtype=np.float32)

    crop_m = mask[by:by+bh, bx:bx+bw]
    h_c = crop_m.shape[0]

    y_indices = np.linspace(0, h_c - 1, n_samples).astype(int)
    widths = []
    for y in y_indices:
        row = crop_m[y, :]
        nz = np.where(row > 0)[0]
        if len(nz) > 0:
            widths.append(float(nz[-1] - nz[0] + 1))
        else:
            widths.append(0.0)

    arr = np.array(widths, dtype=np.float32)
    max_w = float(np.max(arr)) if np.max(arr) > 0 else 1.0
    norm_sig = arr / max_w
    return (norm_sig / (np.linalg.norm(norm_sig) + 1e-8)).astype(np.float32)


def extract_bottle_macro_geometry(mask: np.ndarray) -> np.ndarray:
    """Rasio Geometri Makro Botol (12-dim): Aspect Ratio, Solidity, Extent, Curvature Moments."""
    if mask is None or np.sum(mask > 0) == 0:
        return np.zeros(MACRO_GEOM_DIM, dtype=np.float32)

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return np.zeros(MACRO_GEOM_DIM, dtype=np.float32)

    c = max(contours, key=cv2.contourArea)
    area = float(cv2.contourArea(c))
    bx, by, bw, bh = cv2.boundingRect(c)
    hull = cv2.convexHull(c)
    hull_area = float(cv2.contourArea(hull)) if len(hull) > 2 else area

    ar = float(bh) / max(1.0, float(bw))
    solidity = area / max(1.0, hull_area)
    extent = area / max(1.0, float(bw * bh))

    moments = cv2.moments(c)
    hu = cv2.HuMoments(moments).flatten()
    log_hu = -np.sign(hu) * np.log10(np.abs(hu) + 1e-10)
    hu_norm = log_hu[:7] / 20.0

    crop_m = mask[by:by+bh, bx:bx+bw]
    h_c = crop_m.shape[0]
    s_top = np.sum(crop_m[:max(1, int(h_c * 0.15))] > 0, axis=1)
    s_mid = np.sum(crop_m[int(h_c*0.45):int(h_c*0.55)] > 0, axis=1)
    s_bot = np.sum(crop_m[int(h_c * 0.85):] > 0, axis=1)
    top_w = float(np.mean(s_top)) if len(s_top) > 0 else 1.0
    mid_w = float(np.mean(s_mid)) if len(s_mid) > 0 else 1.0
    bot_w = float(np.mean(s_bot)) if len(s_bot) > 0 else 1.0

    neck_waist = top_w / max(1.0, mid_w)
    base_waist = bot_w / max(1.0, mid_w)

    macro_12 = np.array([
        ar / 4.0,
        solidity,
        extent,
        neck_waist,
        base_waist,
        hu_norm[0], hu_norm[1], hu_norm[2], hu_norm[3], hu_norm[4], hu_norm[5], hu_norm[6]
    ], dtype=np.float32)
    return (macro_12 / (np.linalg.norm(macro_12) + 1e-8)).astype(np.float32)


def prepare_tray_crop(
    img_rgb: np.ndarray,
    mask: np.ndarray
) -> Tuple[Dict[str, Tuple[np.ndarray, np.ndarray]], Dict[str, Any]]:
    """Menyelaraskan orientasi tray menggunakan minAreaRect untuk kemasan ceper/horizontal."""
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return {"global": (img_rgb, mask)}, {"angle": 0.0}

    c = max(contours, key=cv2.contourArea)
    rect = cv2.minAreaRect(c)
    (cx, cy), (rw, rh), angle = rect

    rot_angle = angle
    if rw < rh:
        rot_angle = angle + 90.0

    M = cv2.getRotationMatrix2D((cx, cy), rot_angle, 1.0)
    h, w = mask.shape
    rot_rgb = cv2.warpAffine(img_rgb, M, (w, h), flags=cv2.INTER_LINEAR, borderValue=(255, 255, 255))
    rot_mask = cv2.warpAffine(mask, M, (w, h), flags=cv2.INTER_NEAREST, borderValue=0)
    clean_rot_m = clean_mask(rot_mask)

    contours, _ = cv2.findContours(clean_rot_m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if contours:
        c2 = max(contours, key=cv2.contourArea)
        bx, by, bw, bh = cv2.boundingRect(c2)
        crop_rgb = rot_rgb[by:by+bh, bx:bx+bw]
        crop_mask = clean_rot_m[by:by+bh, bx:bx+bw]
    else:
        crop_rgb = rot_rgb
        crop_mask = clean_rot_m
        bx, by, bw, bh = 0, 0, w, h

    meta = {
        "angle": float(rot_angle),
        "upright_rgb": rot_rgb,
        "upright_mask": clean_rot_m,
        "visual_boxes": {
            "global": {
                "bbox": [bx, by, bx+bw, by+bh],
                "color": "#10B981",
                "label": "Tray Contour"
            }
        }
    }
    return {"global": (crop_rgb, crop_mask)}, meta


def split_cup_zones(
    img_rgb: np.ndarray,
    mask: np.ndarray
) -> Tuple[Dict[str, Tuple[np.ndarray, np.ndarray]], Dict[str, Any]]:
    """Partisi Cup menjadi 2 zona: Rim (30% atas) dan Base (70% bawah)."""
    upright_rgb, upright_mask, pca_angle = align_upright_pca(img_rgb, mask)
    contours, _ = cv2.findContours(upright_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return {"rim": (upright_rgb, upright_mask), "base": (upright_rgb, upright_mask)}, {}

    c = max(contours, key=cv2.contourArea)
    bx, by, bw, bh = cv2.boundingRect(c)

    h_c = max(10, bh)
    s_top = np.sum(upright_mask[by:by+int(h_c*0.20), bx:bx+bw] > 0, axis=1)
    s_bot = np.sum(upright_mask[by+int(h_c*0.80):by+bh, bx:bx+bw] > 0, axis=1)
    top_w = float(np.mean(s_top)) if len(s_top) > 0 else 1.0
    bot_w = float(np.mean(s_bot)) if len(s_bot) > 0 else 1.0

    is_upside_down = False
    if bot_w > top_w * 1.10:
        upright_rgb = cv2.rotate(upright_rgb, cv2.ROTATE_180)
        upright_mask = clean_mask(cv2.rotate(upright_mask, cv2.ROTATE_180))
        is_upside_down = True
        contours, _ = cv2.findContours(upright_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if contours:
            c = max(contours, key=cv2.contourArea)
            bx, by, bw, bh = cv2.boundingRect(c)

    y_split = by + int(bh * 0.30)
    rim_mask = np.zeros_like(upright_mask)
    base_mask = np.zeros_like(upright_mask)
    rim_mask[by:y_split, bx:bx+bw] = upright_mask[by:y_split, bx:bx+bw]
    base_mask[y_split:by+bh, bx:bx+bw] = upright_mask[y_split:by+bh, bx:bx+bw]

    crops = {
        "rim": (upright_rgb[by:y_split, bx:bx+bw], rim_mask[by:y_split, bx:bx+bw]),
        "base": (upright_rgb[y_split:by+bh, bx:bx+bw], base_mask[y_split:by+bh, bx:bx+bw])
    }
    meta = {
        "split_rim_pct": 30.0,
        "split_base_pct": 70.0,
        "pca_angle": float(pca_angle),
        "is_upside_down": is_upside_down,
        "upright_rgb": upright_rgb,
        "upright_mask": upright_mask,
        "visual_boxes": {
            "rim": {"bbox": [bx, by, bx+bw, y_split], "color": "#F59E0B", "label": "Cup Rim"},
            "base": {"bbox": [bx, y_split, bx+bw, by+bh], "color": "#3B82F6", "label": "Cup Base"}
        }
    }
    return crops, meta


def extract_tray_shape_14d(mask: np.ndarray) -> np.ndarray:
    """Ekstraksi 14 fitur bentuk geometris Z-Score untuk Tray."""
    if mask is None or np.sum(mask > 0) == 0:
        return np.zeros(14, dtype=np.float32)

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return np.zeros(14, dtype=np.float32)

    c = max(contours, key=cv2.contourArea)
    area = float(cv2.contourArea(c))
    perimeter = float(cv2.arcLength(c, True))
    bx, by, bw, bh = cv2.boundingRect(c)
    rect_area = float(bw * bh)
    hull = cv2.convexHull(c)
    hull_area = float(cv2.contourArea(hull)) if len(hull) > 2 else area

    circularity = (4.0 * np.pi * area) / max(1.0, (perimeter ** 2))
    aspect_ratio = float(bw) / max(1.0, float(bh))
    extent = area / max(1.0, rect_area)
    solidity = area / max(1.0, hull_area)

    moments = cv2.moments(c)
    hu = cv2.HuMoments(moments).flatten()
    log_hu = -np.sign(hu) * np.log10(np.abs(hu) + 1e-10)
    hu_norm = log_hu / 20.0

    inv_crop = cv2.bitwise_not(mask[by:by+bh, bx:bx+bw])
    n_labels, _, _, _ = cv2.connectedComponentsWithStats(inv_crop)
    num_compartments = float(min(5, max(1, n_labels - 1)))

    raw_14 = np.array([
        circularity, aspect_ratio / 3.0, extent, solidity,
        hu_norm[0], hu_norm[1], hu_norm[2], hu_norm[3], hu_norm[4], hu_norm[5], hu_norm[6],
        num_compartments / 5.0,
        perimeter / max(1.0, np.sqrt(area)),
        area / max(1.0, float(mask.shape[0] * mask.shape[1]))
    ], dtype=np.float32)

    norm_v = raw_14 / (np.linalg.norm(raw_14) + 1e-8)
    return norm_v.astype(np.float32)


def compute_fourier_descriptors(mask: np.ndarray, n_descriptors: int = 20) -> np.ndarray:
    """Fourier Descriptors untuk kontur 2D invariant scale & rotasi."""
    if mask is None or np.sum(mask > 0) == 0:
        return np.zeros(n_descriptors, dtype=np.float32)

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not contours:
        return np.zeros(n_descriptors, dtype=np.float32)

    c = max(contours, key=cv2.contourArea)
    if len(c) < n_descriptors:
        return np.zeros(n_descriptors, dtype=np.float32)

    pts = c[:, 0, :]
    complex_pts = pts[:, 0] + 1j * pts[:, 1]
    fft_res = np.fft.fft(complex_pts)
    magnitudes = np.abs(fft_res)

    if len(magnitudes) < 2 or magnitudes[1] == 0:
        return np.zeros(n_descriptors, dtype=np.float32)

    norm_desc = magnitudes[1:n_descriptors + 1] / magnitudes[1]
    if len(norm_desc) < n_descriptors:
        pad = np.zeros(n_descriptors - len(norm_desc), dtype=np.float32)
        norm_desc = np.concatenate([norm_desc, pad])

    return (norm_desc / (np.linalg.norm(norm_desc) + 1e-8)).astype(np.float32)


def detect_food_in_cavity(img_rgb: np.ndarray, mask: np.ndarray) -> Tuple[bool, float, float]:
    """Mendeteksi apakah terdapat makanan dalam wadah berdasarkan variansi warna & saturasi."""
    if mask is None or np.sum(mask > 0) < 100:
        return False, 0.0, 0.0

    k_erode = max(5, int(min(mask.shape[:2]) * 0.15))
    inner_mask = cv2.erode(mask, cv2.getStructuringElement(cv2.MORPH_RECT, (k_erode, k_erode)))
    if np.sum(inner_mask > 0) < 50:
        return False, 0.0, 0.0

    inner_pixels = img_rgb[inner_mask > 0]
    std_rgb = float(np.std(inner_pixels, axis=0).mean())
    hsv = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2HSV)
    sat = float(np.mean(hsv[:, :, 1][inner_mask > 0]))
    has_food = (std_rgb > 25.0 or sat > 25.0)
    return has_food, std_rgb, sat


def get_mask_from_no_bg(img_rgb: np.ndarray) -> Tuple[bool, np.ndarray]:
    """Mendeteksi foreground mask pada foto galeri SOPRA latar putih bersih."""
    gray = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY)
    border_px = np.concatenate([gray[0, :], gray[-1, :], gray[:, 0], gray[:, -1]])
    border_mean = float(np.mean(border_px))

    if border_mean > 240:
        _, mask_init = cv2.threshold(gray, 240, 255, cv2.THRESH_BINARY_INV)
        return True, clean_mask(mask_init)
    elif border_mean < 25:
        _, mask_init = cv2.threshold(gray, 25, 255, cv2.THRESH_BINARY)
        return True, clean_mask(mask_init)
    else:
        blurred = cv2.GaussianBlur(gray, (5, 5), 0)
        _, mask_init = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
        return False, clean_mask(mask_init)


def preprocess_no_bg_image(img_raw: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """
    Memproses citra no-background (BGRA transparan atau berlatar putih bersih)
    langsung menjadi img_rgb (latar belakang putih 255) dan mask_clean (biner 0/255),
    mem-bypass YOLO-World & MobileSAM sepenuhnya.
    """
    if img_raw is None or img_raw.size == 0:
        raise ValueError("Citra kosong atau tidak valid.")

    if len(img_raw.shape) == 3 and img_raw.shape[2] == 4:
        alpha = img_raw[:, :, 3].astype(np.float32) / 255.0
        mask_raw = (img_raw[:, :, 3] > 10).astype(np.uint8) * 255
        bgr = img_raw[:, :, :3].astype(np.float32)
        white_bg = np.ones_like(bgr) * 255.0
        alpha_3d = np.repeat(alpha[:, :, np.newaxis], 3, axis=2)
        comp_bgr = (bgr * alpha_3d + white_bg * (1.0 - alpha_3d)).astype(np.uint8)
        img_rgb = cv2.cvtColor(comp_bgr, cv2.COLOR_BGR2RGB)
    else:
        img_bgr = img_raw if len(img_raw.shape) == 3 else cv2.cvtColor(img_raw, cv2.COLOR_GRAY2BGR)
        img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        _, mask_raw = get_mask_from_no_bg(img_rgb)
        if mask_raw is None or np.sum(mask_raw > 0) < 100:
            gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
            mask_raw = (gray < 250).astype(np.uint8) * 255

    mask_clean = clean_mask(mask_raw)
    return img_rgb, mask_clean
