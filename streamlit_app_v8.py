# -*- coding: utf-8 -*-
"""
streamlit_app_v8.py
===================
Antarmuka Web Interaktif Streamlit Pipeline Rekomendasi Kemasan Generasi ke-8:
- Arsitektur SigLIP-First Zero-Shot Category Routing (Bottle, Cup, Tray).
- Focused YOLO-World Object Localization (3-5 kelas spesifik terfokus).
- Multi-Tier Fallback (Universal Container -> MobileSAM Center-Point -> Smart Otsu).
- Monolithic 1600-dim Bottle (Bebas dari kerapuhan zonasi leher/badan/pantat).
- Dual-Zone Rim + Base 1550-dim Cup & Smart Branching Tray.
- Visualisasi Probabilitas SigLIP, Metrik Geometri, dan Kartu Produk Katalog SOPRA.
- Mode Eksekusi Ganda: Remote FastAPI (Port 8002) atau Direct Engine (In-Memory).
"""

import os
import sys
import re
import cv2
import json
import base64
import hashlib
import time
import requests
import numpy as np
import torch
import streamlit as st
from PIL import Image

import pipeline_v8_extractor as p8

# =============================================================================
# 1. KONFIGURASI HALAMAN & STYLING MODERN
# =============================================================================
st.set_page_config(
    page_title="Packaging Recommendation v8 (SigLIP-First)",
    page_icon="✨",
    layout="wide",
    initial_sidebar_state="expanded"
)

@st.cache_data(ttl=60)
def find_running_api_url() -> str:
    """Mendeteksi otomatis port aktif FastAPI Pipeline v8 (8000, 8002, 8001)."""
    candidates = [
        os.environ.get("API_V8_URL"),
        os.environ.get("API_URL"),
        "http://127.0.0.1:8000",
        "http://127.0.0.1:8002",
        "http://127.0.0.1:8001"
    ]
    # Prioritaskan endpoint yang secara eksplisit merespons versi 8
    for url in candidates:
        if not url:
            continue
        try:
            r = requests.get(f"{url.rstrip('/')}/health", timeout=0.8)
            if r.status_code == 200:
                h_data = r.json()
                if str(h_data.get("version", "")).startswith("8"):
                    return url.rstrip('/')
        except Exception:
            pass

    # Fallback ke candidate apapun yang aktif
    for url in candidates:
        if not url:
            continue
        try:
            r = requests.get(f"{url.rstrip('/')}/health", timeout=0.8)
            if r.status_code == 200:
                return url.rstrip('/')
        except Exception:
            pass
    return os.environ.get("API_V8_URL", os.environ.get("API_URL", "http://127.0.0.1:8000"))

DEFAULT_API_URL = find_running_api_url()

st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&display=swap');

    html, body, [class*="css"] {
        font-family: 'Plus Jakarta Sans', sans-serif;
    }

    .main-header {
        background: linear-gradient(135deg, #090d16 0%, #1e1b4b 45%, #0f766e 100%);
        border-radius: 18px;
        padding: 24px 32px;
        color: white;
        margin-bottom: 24px;
        box-shadow: 0 12px 32px -5px rgba(0, 0, 0, 0.55);
        border: 1px solid rgba(255, 255, 255, 0.12);
    }
    .main-header h1 {
        font-size: 2.3rem;
        font-weight: 800;
        margin: 0;
        background: linear-gradient(to right, #38bdf8, #818cf8, #34d399);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
    }
    .main-header p {
        color: #94a3b8;
        font-size: 0.95rem;
        margin: 8px 0 0 0;
    }

    .badge-v8 {
        display: inline-block;
        background: rgba(56, 189, 248, 0.15);
        color: #38bdf8;
        border: 1px solid rgba(56, 189, 248, 0.4);
        padding: 4px 12px;
        border-radius: 20px;
        font-size: 0.75rem;
        font-weight: 700;
        margin-top: 10px;
        margin-right: 6px;
    }
    .badge-router {
        display: inline-block;
        background: rgba(16, 185, 129, 0.2);
        color: #6ee7b7;
        border: 1px solid rgba(16, 185, 129, 0.4);
        padding: 4px 12px;
        border-radius: 20px;
        font-size: 0.75rem;
        font-weight: 700;
        margin-top: 10px;
        margin-right: 6px;
    }

    .spec-card {
        background: #111827;
        border: 1px solid #1f2937;
        border-radius: 12px;
        padding: 10px 14px;
        margin-bottom: 8px;
    }
    .spec-title {
        color: #9ca3af;
        font-size: 0.70rem;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 0.5px;
    }
    .spec-value {
        color: #f3f4f6;
        font-size: 1.05rem;
        font-weight: 800;
        margin-top: 2px;
    }

    .product-card {
        background: #0f172a;
        border: 1px solid #1e293b;
        border-radius: 16px;
        overflow: hidden;
        margin-bottom: 12px;
        transition: transform 0.2s ease, border-color 0.2s ease, box-shadow 0.2s ease;
    }
    .product-card:hover {
        transform: translateY(-3px);
        border-color: #38bdf8;
        box-shadow: 0 10px 25px -5px rgba(56, 189, 248, 0.2);
    }
    .product-img-box {
        width: 100%;
        height: 220px;
        background: radial-gradient(circle at center, #1e293b 0%, #090d16 100%);
        border-bottom: 1px solid #1e293b;
        display: flex;
        align-items: center;
        justify-content: center;
        padding: 10px;
        box-sizing: border-box;
        overflow: hidden;
    }
    .product-img {
        max-height: 200px;
        max-width: 88%;
        width: auto;
        height: auto;
        object-fit: contain;
        filter: drop-shadow(0 6px 12px rgba(0, 0, 0, 0.45));
        transition: transform 0.25s ease;
    }
    .product-card:hover .product-img {
        transform: scale(1.05);
    }
    .product-body {
        padding: 12px 14px;
    }
    .score-badge {
        display: inline-block;
        background: linear-gradient(135deg, #0284c7, #0369a1);
        color: white;
        padding: 3px 10px;
        border-radius: 12px;
        font-size: 0.75rem;
        font-weight: 800;
        margin-bottom: 8px;
    }
    .product-title {
        color: #f8fafc;
        font-size: 0.98rem;
        font-weight: 700;
        line-height: 1.3;
        margin-bottom: 4px;
        white-space: nowrap;
        overflow: hidden;
        text-overflow: ellipsis;
    }
    .product-meta {
        color: #94a3b8;
        font-size: 0.78rem;
        margin-bottom: 8px;
        white-space: nowrap;
        overflow: hidden;
        text-overflow: ellipsis;
    }
    .product-func-tag {
        background: rgba(56, 189, 248, 0.10);
        border: 1px solid rgba(56, 189, 248, 0.25);
        border-radius: 6px;
        padding: 4px 8px;
        margin-bottom: 4px;
        font-size: 0.76rem;
        white-space: nowrap;
        overflow: hidden;
        text-overflow: ellipsis;
    }
    .grid-specs {
        display: grid;
        grid-template-columns: 1fr 1fr;
        gap: 6px;
        background: rgba(15, 23, 42, 0.7);
        padding: 10px;
        border-radius: 8px;
        font-size: 0.78rem;
        border: 1px solid rgba(255, 255, 255, 0.05);
        margin-bottom: 8px;
    }
    .grid-label {
        color: #64748b;
        font-weight: 600;
    }
    .grid-val {
        color: #e2e8f0;
        font-weight: 700;
        text-align: right;
        word-break: break-word;
    }
    .detail-btn {
        display: block;
        text-align: center;
        background: linear-gradient(135deg, #2563eb, #1d4ed8);
        color: white !important;
        padding: 8px 10px;
        border-radius: 8px;
        text-decoration: none;
        font-weight: 700;
        font-size: 0.80rem;
        margin-top: 6px;
        border: 1px solid rgba(255, 255, 255, 0.15);
        transition: background 0.2s ease, transform 0.1s ease;
    }
    .detail-btn:hover {
        background: linear-gradient(135deg, #1d4ed8, #1e40af);
        transform: translateY(-1px);
        text-decoration: none;
    }
</style>
""", unsafe_allow_html=True)

# HEADER
st.markdown("""
<div class="main-header">
    <h1>Rekomendasi Kemasan v8</h1>
    <p>Arsitektur Generasi ke-8: SigLIP-First Zero-Shot Router • Focused YOLO-World • Multi-Tier Fallback MobileSAM • Monolithic 1600-dim Bottle</p>
    <div>
        <span class="badge-v8">🚀 Pipeline v8</span>
        <span class="badge-router">🧠 SigLIP Category Classifier</span>
        <span class="badge-v8">🎯 Focused YOLO Localization</span>
        <span class="badge-v8">🛡️ Multi-Tier Fallback</span>
        <span class="badge-v8">⚡ Monolithic 1600-d</span>
    </div>
</div>
""", unsafe_allow_html=True)


# =============================================================================
# 2. CACHING MODEL LOKAL (DIRECT ENGINE FALLBACK)
# =============================================================================
@st.cache_resource(show_spinner="Memuat model Pipeline v8 ke RAM...")
def load_direct_v8_models():
    """Memuat model secara lokal jika memilih mode Direct Engine."""
    import app_yoloworld_v8_type_aware as app_v8
    import asyncio
    asyncio.run(app_v8.startup_event())
    return app_v8.MODELS


# =============================================================================
# 3. SIDEBAR CONTROLS & DIAGNOSTICS
# =============================================================================
with st.sidebar:
    st.header("⚙️ Konfigurasi Pipeline v8")

    execution_mode = st.radio(
        "Mode Eksekusi:",
        ["Remote FastAPI Server", "Direct Engine (In-Memory)"],
        index=0,
        help="Remote Server memanggil FastAPI v8 via HTTP. Direct Engine menjalankan inferensi langsung di memori Streamlit."
    )

    api_base_url = DEFAULT_API_URL
    if execution_mode.startswith("Remote"):
        api_base_url = st.text_input("FastAPI Base URL:", value=DEFAULT_API_URL, key="api_url_input")
        # Quick Health Check
        try:
            h_res = requests.get(f"{api_base_url}/health", timeout=2)
            if h_res.status_code == 200:
                h_data = h_res.json()
                st.success(f"🟢 Terhubung ke FastAPI v{h_data.get('version')} ({h_data.get('device')})")
            else:
                st.warning(f"🟡 Server merespons HTTP {h_res.status_code}")
        except Exception:
            st.error(f"🔴 Tidak dapat menghubungi FastAPI di {api_base_url}. Pastikan server menyala (`python app_yoloworld_v8_type_aware.py`).")

    st.markdown("---")
    st.subheader("🎯 Parameter Pencarian")

    type_override_choice = st.selectbox(
        "Paksa Kategori Kemasan (Override):",
        ["Auto-Detect (SigLIP Zero-Shot Router)", "Bottle", "Cup", "Tray", "Closure (Tutup Botol)", "Lid (Tutup Cup / Tray)"],
        index=0,
        help="Pilihan default adalah Auto-Detect di mana SigLIP secara cerdas menentukan rute kategori."
    )
    type_override_val = None
    if type_override_choice != "Auto-Detect (SigLIP Zero-Shot Router)":
        if "closure" in type_override_choice.lower():
            type_override_val = "closure"
        elif "lid" in type_override_choice.lower():
            type_override_val = "lid"
        else:
            type_override_val = type_override_choice.lower()

    top_k = st.slider("Jumlah Rekomendasi (Top-K):", min_value=1, max_value=15, value=5, step=1)

    st.markdown("---")
    st.subheader("ℹ️ Informasi Arsitektur v8")
    st.markdown("""
    - **SigLIP-First Router**: Mengunci kategori kemasan secara holistik sebelum crop.
    - **Focused YOLO**: Hanya memuat 3–5 kelas target kemasan (bebas tabrakan kelas).
    - **Multi-Tier Fallback**:
      1. YOLO Focused
      2. MobileSAM Center-Point
      3. Smart Contrast Otsu
    - **Monolithic Bottle**: 1600-dim (DINOv2 + Diameter Signature + Fourier + Macro Geom).
    """)


# =============================================================================
# 4. REUSABLE PRODUCT CARD RENDERER
# =============================================================================
def render_product_card_v8(item: dict, score: float, rank: int, expanded: bool = False, active_api_url: str = DEFAULT_API_URL):
    """Menampilkan kartu produk kemasan SOPRA terstruktur, rapi, dan proporsional."""
    p_name = item.get("ProductName", "Unknown Product")
    p_type = (item.get("Type") or item.get("CategoryName") or "Packaging").capitalize()
    p_cat = item.get("CategoryName", "-")
    p_neck = item.get("ProductNeck", "-")
    p_vol = item.get("ProductVolume", "-")
    p_mat = item.get("Material", "-")
    p_price = item.get("Price", 0)
    p_len = item.get("Length", 0)
    p_wid = item.get("Width", 0)
    p_hgt = item.get("Height", 0)
    p_img_url = item.get("ProductImageUrl")
    p_func = item.get("ProductFunction", "-")

    # Link SOPRA
    clean_url = item.get("clean_detail_url") or item.get("sopra_url") or ""
    if not clean_url and item.get("ProductDetailUrl"):
        raw_u = item.get("ProductDetailUrl")
        match = re.search(r'href=[\'"]([^\'"]+)[\'"]', raw_u)
        if match:
            clean_url = match.group(1)
        elif str(raw_u).startswith("http"):
            clean_url = str(raw_u)

    # Image Thumbnail Resolver (Base64 atau URL Proxy)
    img_src = None
    resolved_img = p8.resolve_image_path(item.get("image_path", ""))
    if not resolved_img and item.get("bucket_image_path"):
        resolved_img = p8.resolve_image_path(item.get("bucket_image_path"))

    if resolved_img and os.path.exists(resolved_img):
        try:
            with open(resolved_img, "rb") as f_img:
                b64_data = base64.b64encode(f_img.read()).decode("utf-8")
            ext = os.path.splitext(resolved_img)[1].lower().replace(".", "")
            if ext == "jpg":
                ext = "jpeg"
            mime = f"image/{ext}" if ext in ["png", "jpeg", "webp", "gif"] else "image/png"
            img_src = f"data:{mime};base64,{b64_data}"
        except Exception:
            img_src = None
    elif item.get("catalog_image_url"):
        cat_url = item.get("catalog_image_url")
        if cat_url.startswith("/"):
            local_cand = cat_url.lstrip("/")
            if os.path.exists(local_cand):
                try:
                    with open(local_cand, "rb") as f_img:
                        b64_data = base64.b64encode(f_img.read()).decode("utf-8")
                    ext_c = os.path.splitext(local_cand)[1].lower().replace(".", "")
                    mime_c = f"image/{ext_c}" if ext_c in ["png", "jpeg", "webp", "gif"] else "image/webp"
                    img_src = f"data:{mime_c};base64,{b64_data}"
                except Exception:
                    img_src = None
            else:
                img_src = f"{active_api_url.rstrip('/')}{cat_url}"
        else:
            img_src = cat_url
    elif item.get("bucket_image_path"):
        img_src = f"{active_api_url.rstrip('/')}/api/v8/image/{item.get('bucket_image_path')}"
    elif p_img_url:
        img_src = p_img_url

    try:
        p_price_f = float(p_price) if p_price else 0.0
        price_str = f"Rp {int(p_price_f):,}" if p_price_f > 0 else "-"
    except Exception:
        price_str = str(p_price) if p_price else "-"

    score_pct = score * 100.0 if score <= 1.0 else score
    badge_color = "#10b981" if score_pct >= 75.0 else ("#3b82f6" if score_pct >= 60.0 else "#f59e0b")

    img_html = f'<img src="{img_src}" alt="{p_name}" class="product-img" loading="lazy" />' if img_src else '<div style="color:#64748b; font-size:0.85rem; text-align:center;"><div style="font-size:2rem; margin-bottom:4px;">🧴</div>Catalog</div>'

    # Render Card Utama (Gambar Proporsional di Atas + Identitas Produk)
    st.markdown(f"""
    <div class="product-card">
        <div class="product-img-box">
            {img_html}
        </div>
        <div class="product-body">
            <span class="score-badge" style="background:{badge_color};">Rank #{rank} • Score: {score_pct:.1f}%</span>
            <div class="product-title" title="{p_name}">{p_name}</div>
            <div class="product-meta">{p_type} • {p_cat}</div>
            <div class="product-func-tag">
                <span style="color:#38bdf8; font-weight:700;">🎯 ProductFunction:</span> <span style="color:#6ee7b7; font-weight:800;">{p_func}</span>
            </div>
        </div>
    </div>
    """, unsafe_allow_html=True)

    # Section Hide / Unhide Informasi Spesifikasi
    with st.expander("ℹ️ Spesifikasi Lengkap", expanded=expanded):
        st.markdown(f"""
        <div class="grid-specs">
            <span class="grid-label">Volume:</span>
            <span class="grid-val">{p_vol} ml</span>
            <span class="grid-label">Fungsi:</span>
            <span class="grid-val" style="color:#6ee7b7;">{p_func}</span>
            <span class="grid-label">Neck Finish:</span>
            <span class="grid-val">{p_neck}</span>
            <span class="grid-label">Dimensi:</span>
            <span class="grid-val">{p_len} × {p_hgt} mm</span>
            <span class="grid-label">Material:</span>
            <span class="grid-val">{p_mat}</span>
            <span class="grid-label">Harga:</span>
            <span class="grid-val">{price_str}</span>
        </div>
        """, unsafe_allow_html=True)

        if clean_url:
            st.markdown(f'<a href="{clean_url}" target="_blank" class="detail-btn">🔗 Lihat Detail</a>', unsafe_allow_html=True)

        with st.expander("📋 Payload JSON", expanded=False):
            st.json({
                "ProductName": p_name,
                "ProductFunction": p_func,
                "CategoryName": p_cat,
                "Type": p_type,
                "Material": p_mat,
                "ProductVolume": p_vol,
                "ProductNeck": p_neck,
                "Dimensions": f"{p_len} x {p_wid} x {p_hgt} mm",
                "Price": price_str,
                "Score": round(float(score_pct), 2),
                "DetailUrl": clean_url
            })


# =============================================================================
# 5. MAIN NAVIGATION TABS
# =============================================================================
tab_cbir, tab_tbir, tab_api = st.tabs([
    "🖼️ Rekomendasi Gambar (CBIR v8)",
    "📝 Pencarian Teks (TBIR SigLIP)",
    "⚡ Integrasi API & n8n"
])


# =============================================================================
# TAB 1: CBIR (VISUAL SEARCH v8)
# =============================================================================
with tab_cbir:
    st.subheader("📥 Input Citra Kemasan")
    input_tab1, input_tab2, input_tab3, input_tab4 = st.tabs([
        "📁 Unggah Gambar", "📸 Kamera Langsung", "🔗 URL Gambar", "🧪 Contoh Kasus Uji"
    ])

    input_image_bytes = None

    with input_tab1:
        up_file = st.file_uploader("Unggah foto kemasan (botol, toples, cup, tray):", type=["png", "jpg", "jpeg", "webp"], key="cbir_v8_uploader")
        if up_file:
            input_image_bytes = up_file.getvalue()
            if "active_sample_bytes" in st.session_state:
                del st.session_state["active_sample_bytes"]

    with input_tab2:
        cam_file = st.camera_input("Ambil foto objek kemasan secara langsung:", key="cbir_v8_camera")
        if cam_file:
            input_image_bytes = cam_file.getvalue()
            if "active_sample_bytes" in st.session_state:
                del st.session_state["active_sample_bytes"]

    with input_tab3:
        url_in = st.text_input("Tautan URL / CDN Gambar:", placeholder="https://example.com/bottle.jpg", key="cbir_v8_url")
        if url_in and st.button("Unduh Gambar dari URL", key="btn_url_dl"):
            try:
                resp = requests.get(url_in.strip(), timeout=15)
                if resp.status_code == 200:
                    input_image_bytes = resp.content
                    st.session_state["active_sample_bytes"] = input_image_bytes
                    st.session_state["active_sample_name"] = "URL Image"
                    st.success("Gambar berhasil diunduh!")
                else:
                    st.error(f"Gagal mengunduh: HTTP {resp.status_code}")
            except Exception as e:
                st.error(f"Error unduh URL: {e}")

    with input_tab4:
        st.write("Pilih contoh kasus nyata untuk melihat performa Pipeline v8:")
        col_c0, col_c1, col_c2, col_c3, col_c4, col_c5, col_c6 = st.columns(7)
        sample_path = None
        with col_c0:
            if st.button("☕ TEMU", key="btn_sample_temu"):
                sample_path = r"scratch\temu_coffee_input.png"
        with col_c1:
            if st.button("🧴 Purell", key="btn_sample_bottle"):
                sample_path = r"scratch\case1_purell_sink_input.png"
        with col_c2:
            if st.button("🥤 Cup", key="btn_sample_cup"):
                sample_path = r"scratch\coffee_cup_input.png"
        with col_c3:
            if st.button("🍱 Cookies", key="btn_sample_cookies"):
                sample_path = r"scratch\food_test_cookies_tray.png"
        with col_c4:
            if st.button("📦 Tray", key="btn_sample_catalog"):
                sample_path = r"tray_image\Tray\Tray 120-55\Tray 120-55.png"
        with col_c5:
            if st.button("🟡 Cap AMDK", key="btn_sample_closer"):
                sample_path = r"static\catalog\Closeru\AMDK\Cap AMDK 30 Green.png"
        with col_c6:
            if st.button("🟣 Dome Lid", key="btn_sample_lid"):
                sample_path = r"static\catalog\lid\Dome Lid 93-38 C-Cut (10).png"

        if sample_path and os.path.exists(sample_path):
            with open(sample_path, "rb") as f:
                st.session_state["active_sample_bytes"] = f.read()
            st.session_state["active_sample_name"] = os.path.basename(sample_path)

        if not input_image_bytes and "active_sample_bytes" in st.session_state:
            input_image_bytes = st.session_state["active_sample_bytes"]
            st.info(f"Memuat sampel aktif: `{st.session_state.get('active_sample_name', '')}`")

    # PROSES INFERENSI
    if input_image_bytes is not None:
        st.markdown("---")

        query_sig = hashlib.md5(
            input_image_bytes +
            str(type_override_val).encode() +
            str(top_k).encode() +
            str(execution_mode).encode()
        ).hexdigest()

        col_act1, col_act2 = st.columns([6, 1.5])
        with col_act2:
            force_rerun = st.button("🔄 Analisis Ulang", key="btn_force_rerun_cbir")
            if force_rerun and "v8_cached_sig" in st.session_state:
                del st.session_state["v8_cached_sig"]

        res_data = None
        img_rgb = None

        if st.session_state.get("v8_cached_sig") == query_sig and "v8_cached_res" in st.session_state and not force_rerun:
            res_data = st.session_state["v8_cached_res"]
            img_rgb = st.session_state["v8_cached_rgb"]
        else:
            nparr = np.frombuffer(input_image_bytes, np.uint8)
            img_bgr = cv2.imdecode(nparr, cv2.IMREAD_UNCHANGED)

            if img_bgr is None:
                st.error("Format gambar tidak valid atau rusak.")
                st.stop()

            img_rgb = cv2.cvtColor(
                img_bgr[:, :, :3] if len(img_bgr.shape) == 3 and img_bgr.shape[2] == 4 else img_bgr,
                cv2.COLOR_BGR2RGB
            )

            with st.spinner("⏳ Menjalankan inferensi Pipeline v8 (SigLIP Classifier -> Focused YOLO -> MobileSAM -> CBIR Match)..."):
                t_start = time.time()

                if execution_mode.startswith("Remote"):
                    files = {"file": ("query.png", input_image_bytes, "image/png")}
                    data = {"type_override": type_override_val or "", "top_k": top_k}
                    url_candidates = [
                        f"{api_base_url.rstrip('/')}/recommend",
                        f"{api_base_url.rstrip('/')}/predict",
                        "http://127.0.0.1:8000/recommend",
                        "http://127.0.0.1:8000/predict",
                        "http://127.0.0.1:8002/recommend",
                        "http://127.0.0.1:8002/predict",
                    ]
                    success = False
                    for target_url in url_candidates:
                        try:
                            res = requests.post(target_url, files=files, data=data, timeout=35)
                            if res.status_code == 200:
                                res_data = res.json()
                                success = True
                                break
                        except Exception:
                            continue
                    if not success:
                        st.error(f"❌ Tidak dapat terhubung ke FastAPI server di {api_base_url}. Pastikan backend server v8 berjalan (`python .\\app_yoloworld_v8_type_aware.py`).")
                        st.stop()

                elif execution_mode == "Direct Engine (In-Memory)":
                    import app_yoloworld_v8_type_aware as app_v8
                    if not app_v8.MODELS:
                        load_direct_v8_models()

                    # Jika Qdrant disk sedang dikunci oleh proses backend FastAPI lain
                    if app_v8.MODELS.get("qdrant_client") is None:
                        st.info("ℹ️ Database Qdrant di disk sedang diakses eksklusif oleh proses FastAPI. Mengalihkan query ke server FastAPI...")
                        files = {"file": ("query.png", input_image_bytes, "image/png")}
                        data = {"type_override": type_override_val or "", "top_k": top_k}
                        for u in ["http://127.0.0.1:8002", "http://127.0.0.1:8000", "http://127.0.0.1:8001"]:
                            for ep in ["/recommend", "/predict"]:
                                try:
                                    r = requests.post(f"{u}{ep}", files=files, data=data, timeout=30)
                                    if r.status_code == 200:
                                        res_data = r.json()
                                        break
                                except Exception:
                                    pass
                            if res_data:
                                break

                    if not res_data:
                        res_data = app_v8.run_v8_pipeline_on_image(
                            img_bgr=img_bgr,
                            type_override=type_override_val,
                            top_k=top_k
                        )

                if res_data and res_data.get("status") == "success":
                    st.session_state["v8_cached_sig"] = query_sig
                    st.session_state["v8_cached_res"] = res_data
                    st.session_state["v8_cached_rgb"] = img_rgb

        if res_data and res_data.get("status") == "success":
            routing = res_data.get("routing", {})
            detection = res_data.get("detection", {})
            intent = res_data.get("semantic_intent", {})
            recommendations = res_data.get("recommendations", [])
            latency_ms = res_data.get("latency_ms", 0)

            routed_cat = routing.get("routed_category", "bottle")
            cat_conf = routing.get("confidence", 0.0) * 100.0
            all_scores = routing.get("all_scores", {})

            # DIAGNOSTIC PANEL (4 KOLOM)
            st.subheader("🔬 Hasil Diagnostik Cerdas Pipeline v8")
            col_d1, col_d2, col_d3, col_d4 = st.columns([1, 1, 1, 1.3])

            def _render_diag_img(img_data):
                try:
                    st.image(img_data, width="stretch")
                except TypeError:
                    st.image(img_data, use_container_width=True)

            with col_d1:
                st.markdown("**1. Citra Input Asli**")
                _render_diag_img(img_rgb)

            with col_d2:
                st.markdown("**2. Bounding Box & Objek (YOLO)**")
                box = detection.get("bbox")
                vis_box = img_rgb.copy()
                if box and len(box) == 4:
                    x1, y1, x2, y2 = [int(v) for v in box]
                    cv2.rectangle(vis_box, (x1, y1), (x2, y2), (16, 185, 129), 3)
                _render_diag_img(vis_box)

            with col_d3:
                st.markdown("**3. Background Removal (MobileSAM)**")
                cutout_b64 = detection.get("cutout_image_b64")
                if cutout_b64:
                    _render_diag_img(cutout_b64)
                else:
                    st.info("Mask background removal tidak tersedia.")

            with col_d4:
                st.markdown("**4. SigLIP Routing & Geometri**")
                cat_icons = {"bottle": "🧴", "jar": "🫙", "cup": "🥤", "tray": "🍱", "closure": "🔘", "lid": "🪙"}
                cat_badge_color = (
                    "#ec4899" if routed_cat == "jar" else (
                        "#38bdf8" if routed_cat == "bottle" else (
                            "#f59e0b" if routed_cat == "cup" else (
                                "#10b981" if routed_cat == "tray" else "#a855f7"
                            )
                        )
                    )
                )

                st.markdown(f"""
                <div class="spec-card">
                    <div class="spec-title">Kategori Terkunci (SigLIP)</div>
                    <div class="spec-value" style="color:{cat_badge_color};">{cat_icons.get(routed_cat, '📦')} {routed_cat.upper()} ({cat_conf:.1f}%)</div>
                </div>
                """, unsafe_allow_html=True)

                # Tampilkan Diagnostik Khusus Sub-Tipe Jar vs Botol
                jar_sub_data = res_data.get("jar_subtype_info")
                if jar_sub_data and jar_sub_data.get("sub_type"):
                    stype = jar_sub_data.get("sub_type")
                    j_conf = float(jar_sub_data.get("jar_confidence", 0.0)) * 100.0
                    m_ratio = float(jar_sub_data.get("mouth_ratio", 1.0))
                    is_jar = (stype == "jar")
                    st.markdown(f"""
                    <div class="spec-card" style="border-left: 4px solid {'#ec4899' if is_jar else '#38bdf8'};">
                        <div class="spec-title" style="color:{'#ec4899' if is_jar else '#38bdf8'};">🫙 Sub-Tipe Wadah (Mouth Ratio & SigLIP)</div>
                        <div class="spec-value" style="font-size:0.92rem; color:#f8fafc;">{'🫙 Toples / Jar (Mulut Lebar)' if is_jar else '🧴 Botol (Leher Sempit)'}</div>
                        <div style="font-size:0.75rem; color:#94a3b8; margin-top:2px;">Mouth Ratio: <b>{m_ratio:.2f}</b> | Prob Jar: <b>{j_conf:.1f}%</b></div>
                    </div>
                    """, unsafe_allow_html=True)

                # Tampilkan Diagnostik Fungsi Spesifik Botol vs Tray
                bottle_intent_data = res_data.get("bottle_function_intent")
                if routed_cat in ("bottle", "jar") and bottle_intent_data:
                    b_intent = bottle_intent_data.get("intent", "clean_empty_container")
                    b_title = bottle_intent_data.get("title", b_intent)
                    b_conf = float(bottle_intent_data.get("confidence", 1.0)) * 100.0
                    bottle_icons = {
                        "dishwashing_liquid": "🍽️",
                        "glass_cleaner_spray": "🧽",
                        "cooking_oil": "🍳",
                        "sauce_condiment": "🥫",
                        "honey_jam_syrup": "🍯",
                        "spices_seasoning": "🧂",
                        "cookies_biscuit": "🍪",
                        "wafer_roll_canister": "🥢",
                        "candy_sweets": "🍬",
                        "coffee_cold_brew": "☕",
                        "juice_smoothie": "🧃",
                        "milk_yogurt": "🥛",
                        "amdk_water": "💧",
                        "hand_sanitizer": "🧴",
                        "liquid_soap_bodywash": "🧼",
                        "shampoo_haircare": "💆",
                        "lotion_skincare": "✨",
                        "perfume_bodymist": "🌸",
                        "baby_oil_telon": "👶",
                        "capsule_tablet_pills": "💊",
                        "cough_syrup_liquid_med": "🧪",
                        "mouthwash": "🪥",
                        "agrochemical_fertilizer_pesticide": "🌱",
                        "automotive_battery_water": "🔋",
                        "clean_empty_container": "✨",
                    }
                    b_icon = bottle_icons.get(b_intent, "✨")
                    st.markdown(f"""
                    <div class="spec-card" style="border-left: 4px solid #38bdf8;">
                        <div class="spec-title" style="color:#38bdf8;">🎯 Fungsi Botol Terdeteksi (SigLIP)</div>
                        <div class="spec-value" style="font-size:0.92rem; color:#f8fafc;">{b_icon} {b_title}</div>
                        <div style="font-size:0.75rem; color:#6ee7b7; font-weight:700; margin-top:2px;">Tingkat Keyakinan: {b_conf:.1f}%</div>
                    </div>
                    """, unsafe_allow_html=True)
                elif routed_cat == "tray" and intent:
                    intent_key = intent.get('intent', 'clean_empty_tray')
                    intent_title = intent.get('title') or intent_key.replace('_', ' ').title()
                    intent_conf_val = float(intent.get('confidence', 1.0)) * 100.0
                    tray_icons = {
                        "raw_meat_poultry": "🥩",
                        "frozen_food_dimsum": "🥟",
                        "fresh_cut_fruits": "🍉",
                        "salad_vegetables": "🥗",
                        "disposable_plate": "🍽️",
                        "egg_tray": "🥚",
                        "brownies_lapis_cake": "🍫",
                        "chiffon_cake": "🍰",
                        "bread_bakery_pastry": "🥐",
                        "fried_rice_noodles_canteen": "🍜",
                        "bento_mealbox_catering": "🍱",
                        "dessert_pudding_jelly": "🍮",
                        "clean_empty_tray": "✨",
                    }
                    t_icon = tray_icons.get(intent_key, "🍱")
                    st.markdown(f"""
                    <div class="spec-card" style="border-left: 4px solid #10b981;">
                        <div class="spec-title" style="color:#10b981;">🍱 Fungsi Tray Terdeteksi (SigLIP)</div>
                        <div class="spec-value" style="font-size:0.92rem; color:#f8fafc;">{t_icon} {intent_title}</div>
                        <div style="font-size:0.75rem; color:#6ee7b7; font-weight:700; margin-top:2px;">Tingkat Keyakinan: {intent_conf_val:.1f}%</div>
                    </div>
                    """, unsafe_allow_html=True)

                method_name = detection.get("method", "yolo_focused")
                method_label = "🎯 YOLO Focused" if method_name == "yolo_focused" else (
                    "🛡️ SAM Center-Point Fallback" if "sam" in method_name else "🔍 Contrast Fallback"
                )

                st.markdown(f"""
                <div class="spec-card">
                    <div class="spec-title">Metode Lokalisasi & Bentuk</div>
                    <div class="spec-value" style="font-size:0.90rem;">{method_label} • <span style="color:#6ee7b7;">{detection.get('shape_descriptor', '-')}</span></div>
                </div>
                <div class="spec-card">
                    <div class="spec-title">Total Latensi Pipeline</div>
                    <div class="spec-value" style="font-size:0.95rem; color:#6ee7b7;">⚡ {latency_ms} ms</div>
                </div>
                """, unsafe_allow_html=True)

                # Expander Hide/Unhide untuk Probabilitas Semua Kategori & Aspect Ratio / Taper
                with st.expander("📊 Detail Probabilitas & Geometri (AR / Taper)", expanded=False):
                    st.markdown("**Probabilitas 3 Kategori Utama:**")
                    b_score = all_scores.get("bottle", 0.0)
                    c_score = all_scores.get("cup", 0.0)
                    t_score = all_scores.get("tray", 0.0)

                    st.write(f"🧴 **Bottle**: `{b_score*100:.1f}%`")
                    st.progress(float(min(1.0, b_score)))

                    st.write(f"🥤 **Cup**: `{c_score*100:.1f}%`")
                    st.progress(float(min(1.0, c_score)))

                    st.write(f"🍱 **Tray**: `{t_score*100:.1f}%`")
                    st.progress(float(min(1.0, t_score)))

                    if routed_cat == "bottle" and bottle_intent_data and bottle_intent_data.get("scores"):
                        st.markdown("---")
                        st.markdown("**Sub-Domain Botol (product_data_total.xlsx):**")
                        for d_k, d_v in sorted(bottle_intent_data["scores"].items(), key=lambda x: x[1], reverse=True)[:5]:
                            st.write(f"• `{d_k}`: `{d_v*100:.1f}%`")
                    elif routed_cat == "tray" and intent and intent.get("scores"):
                        st.markdown("---")
                        st.markdown("**Sub-Domain Tray (product_data_total.xlsx):**")
                        for d_k, d_v in sorted(intent["scores"].items(), key=lambda x: x[1], reverse=True)[:5]:
                            st.write(f"• `{d_k}`: `{d_v*100:.1f}%`")

                    st.markdown("---")
                    active_route = routing.get("active_route") or ("Rute B (Food Intent TBIR)" if routed_cat == "tray" else "Rute Visual CBIR")
                    st.markdown(f"""
                    <div style="font-size:0.80rem; color:#94a3b8; margin-bottom:6px;">
                        <strong>Eksekusi Rute:</strong> <span style="color:#38bdf8;">{active_route}</span>
                    </div>
                    <div style="font-size:0.80rem; color:#94a3b8;">
                        <strong>Aspect Ratio & Taper:</strong> <span style="color:#f8fafc;">AR: {detection.get('aspect_ratio', 1.0)} | Taper: {detection.get('taper', 1.0)}</span>
                    </div>
                    """, unsafe_allow_html=True)

            # REKOMENDASI PRODUK
            st.divider()

            # Cek apakah Guardian Fallback Dual Route aktif
            is_dual = res_data.get("is_composite_dual_route", False)
            companion_cat = res_data.get("companion_category", "closure")
            comp_recs = res_data.get("companion_recommendations", [])
            crops_b64 = res_data.get("composite_crops_b64") or {}

            if is_dual and comp_recs:
                st.markdown(f"""
                <div style="background: linear-gradient(135deg, rgba(16, 185, 129, 0.15) 0%, rgba(56, 189, 248, 0.15) 100%); border: 1px solid rgba(56, 189, 248, 0.35); border-radius: 12px; padding: 14px 20px; margin-bottom: 20px;">
                    <div style="font-size: 1.05rem; font-weight: 800; color: #38bdf8; display: flex; align-items: center; gap: 8px;">
                        🛡️ Guardian Fallback Aktif: Kemasan Komposit (Wadah + Tutup Terdeteksi)
                    </div>
                    <div style="font-size: 0.85rem; color: #cbd5e1; margin-top: 4px;">
                        Sistem mendeteksi kemasan utuh beserta penutupnya. Menjalankan <strong>Dual-Route Retrieval</strong>: Rekomendasi Badan Kemasan (<code>{routed_cat.upper()}</code>) dan Rekomendasi Tutup Pasangan (<code>{companion_cat.upper()}</code>) ditampilkan secara simultan.
                    </div>
                </div>
                """, unsafe_allow_html=True)

            col_rec_hdr, col_rec_toggle = st.columns([3, 1.3])
            with col_rec_hdr:
                header_title = f"🏆 Top Rekomendasi Badan Kemasan: {routed_cat.upper()}" if is_dual else f"🏆 Top Rekomendasi Produk Katalog: {routed_cat.upper()}"
                st.subheader(f"{header_title} ({len(recommendations)} ditemukan)")
            with col_rec_toggle:
                show_all_details = st.toggle("👁️ Buka Semua Spesifikasi", value=False, key="toggle_show_specs_cbir", help="Tampilkan rincian dimensi, volume, dan spesifikasi lengkap untuk seluruh kartu produk")

            if not recommendations:
                if res_data.get("qdrant_status") == "disconnected":
                    q_err = res_data.get("qdrant_error") or "Akses database disk terkunci oleh proses lain"
                    st.error(f"⚠️ **Database Vektor Qdrant Terputus:** {q_err}. Pastikan server backend FastAPI berjalan normal.")
                else:
                    st.warning(f"⚠️ Tidak ada produk serupa yang memenuhi kriteria batas kecocokan untuk kategori '{routed_cat.upper()}'.")
                    st.info("💡 **Tips:** Pastikan backend server v8 (`python app_yoloworld_v8_type_aware.py`) terhubung ke database `bottle-recommendation-qdrant-v7`.")
            else:
                n_cols = min(len(recommendations), 5)
                r_cols = st.columns(n_cols)
                for idx, rec in enumerate(recommendations):
                    with r_cols[idx % n_cols]:
                        render_product_card_v8(
                            item=rec.get("item", {}),
                            score=rec.get("score", 0.0),
                            rank=idx + 1,
                            expanded=show_all_details,
                            active_api_url=api_base_url
                        )

            # RENDER REKOMENDASI AKSESORIS PASANGAN (GUARDIAN FALLBACK)
            if is_dual and comp_recs:
                st.markdown("<br>", unsafe_allow_html=True)
                st.subheader(f"🔗 Rekomendasi Tutup / Aksesoris Pasangan: {companion_cat.upper()} ({len(comp_recs)} ditemukan)")
                n_comp_cols = min(len(comp_recs), 5)
                comp_cols = st.columns(n_comp_cols)
                for c_idx, c_rec in enumerate(comp_recs):
                    with comp_cols[c_idx % n_comp_cols]:
                        render_product_card_v8(
                            item=c_rec.get("item", {}),
                            score=c_rec.get("score", 0.0),
                            rank=c_idx + 1,
                            expanded=show_all_details,
                            active_api_url=api_base_url
                        )


# =============================================================================
# TAB 2: TBIR (TEXT & SEMANTIC SEARCH VIA SIGLIP)
# =============================================================================
with tab_tbir:
    st.subheader("📝 Pencarian Kemasan Berdasarkan Teks Semantik Hybrid (SigLIP + BM25 + Multilingual-E5 RRF)")
    st.markdown("""
    Cari produk kemasan langsung menggunakan deskripsi bahasa alami seperti:
    - *'botol hand sanitizer 500ml kepala pump'*
    - *'gelas kopi dingin boba 16 oz bening'*
    - *'mika bento sekat katering take away'*
    - *'tutup galon snap on ulir'*
    - *'flat lid cup d93 bening strawless'*
    """)

    col_q1, col_q2, col_q3 = st.columns([3, 1.3, 1])
    with col_q1:
        text_q = st.text_input("Deskripsi / Kata Kunci:", placeholder="Contoh: tutup botol pump 24/410 bening", key="tbir_v8_text")
    with col_q2:
        cat_choices = {
            "all": "Semua Kategori (All)",
            "bottle": "Botol (Bottle)",
            "cup": "Gelas / Cup (Cup)",
            "tray": "Mika / Tray (Tray)",
            "closure": "Tutup Botol (Closeru)",
            "lid": "Tutup Cup / Tray (Lid)"
        }
        cat_q = st.selectbox("Filter Kategori:", list(cat_choices.keys()), format_func=lambda x: cat_choices[x], key="tbir_v8_cat")
    with col_q3:
        top_k_t = st.slider("Jumlah Produk:", 1, 15, 5, key="tbir_v8_topk")

    if st.button("🔍 Cari Produk Relevan", type="primary", key="btn_tbir_search_v8"):
        if not text_q or not text_q.strip():
            st.warning("Silakan masukkan teks deskripsi produk.")
        else:
            with st.spinner("⏳ Menjalankan Tri-Modal TBIR Hybrid (SigLIP + BM25 + Multilingual-E5 RRF)..."):
                try:
                    recs_to_show = []
                    # 1. Coba panggil remote endpoint jika dalam mode Remote Server
                    if execution_mode.startswith("Remote"):
                        try:
                            resp = requests.post(
                                f"{api_base_url.rstrip('/')}/search/text",
                                json={
                                    "text_query": text_q.strip(),
                                    "query_text": text_q.strip(),
                                    "type_filter": cat_q,
                                    "top_k": top_k_t
                                },
                                timeout=20
                            )
                            if resp.status_code == 200:
                                data = resp.json()
                                if "formatted_recommendations" in data and data["formatted_recommendations"]:
                                    recs_to_show = [(r.get("item", {}), float(r.get("score", 0.0))) for r in data["formatted_recommendations"]]
                                elif "results" in data:
                                    recs_to_show = [(r.get("item") or r.get("metadata", {}), float(r.get("score", 0.0))) for r in data["results"]]
                        except Exception as e_rem:
                            st.info(f"Server remote belum merespons ({e_rem}). Menggunakan Direct Engine lokal...")

                    # 2. Fallback Direct Engine jika remote tidak aktif/gagal
                    if not recs_to_show:
                        import app_yoloworld_v8_type_aware as app_v8
                        if not app_v8.MODELS:
                            load_direct_v8_models()

                        res_dict = app_v8.execute_tbir_search(query=text_q.strip(), type_filter=cat_q, top_k=top_k_t)
                        if res_dict and "formatted_recommendations" in res_dict and res_dict["formatted_recommendations"]:
                            recs_to_show = [(r.get("item", {}), float(r.get("score", 0.0))) for r in res_dict["formatted_recommendations"]]
                        elif res_dict and "results" in res_dict:
                            recs_to_show = [(r.get("item") or r.get("metadata", {}), float(r.get("score", 0.0))) for r in res_dict["results"]]

                    if not recs_to_show:
                        st.info("Tidak ada hasil yang cocok dengan kata kunci tersebut.")
                    else:
                        col_tbir_hdr, col_tbir_toggle = st.columns([3, 1.3])
                        with col_tbir_hdr:
                            st.subheader(f"✨ Hasil Pencarian Teks untuk: *'{text_q}'*")
                        with col_tbir_toggle:
                            show_tbir_details = st.toggle("👁️ Buka Semua Spesifikasi", value=False, key="toggle_show_specs_tbir", help="Tampilkan rincian dimensi, volume, dan spesifikasi lengkap untuk seluruh kartu produk")
                        n_cols = min(len(recs_to_show), 5)
                        cols_h = st.columns(n_cols)
                        for idx, (p_item, p_score) in enumerate(recs_to_show):
                            with cols_h[idx % n_cols]:
                                render_product_card_v8(
                                    item=p_item,
                                    score=p_score,
                                    rank=idx + 1,
                                    expanded=show_tbir_details,
                                    active_api_url=api_base_url
                                )
                except Exception as ex:
                    st.error(f"Gagal melakukan pencarian teks: {ex}")


# =============================================================================
# TAB 3: INTEGRASI API & N8N
# =============================================================================
with tab_api:
    st.subheader("⚡ Dokumentasi Endpoint & Integrasi n8n (Pipeline v8)")
    st.markdown("""
    Pipeline v8 berjalan di FastAPI pada port **8002**. Endpoint ini siap dipanggil secara otomatis oleh workflow n8n atau aplikasi frontend.
    """)

    st.markdown("#### 1. cURL Contoh Pemanggilan:")
    st.code("""
curl -X POST "http://127.0.0.1:8002/recommend" \\
     -F "file=@/path/to/bottle.jpg" \\
     -F "top_k=5"
    """, language="bash")

    st.markdown("#### 2. Skema Output JSON Respons v8:")
    st.code("""
{
  "status": "success",
  "pipeline_version": "v8",
  "latency_ms": 78.4,
  "routing": {
    "routed_category": "bottle",
    "router_model": "SigLIP (Zero-Shot Image-to-Text)",
    "confidence": 0.9997,
    "all_scores": {
      "bottle": 0.9997,
      "cup": 0.0002,
      "tray": 0.0000
    }
  },
  "detection": {
    "method": "yolo_focused",
    "detected_class": "plastic beverage bottle",
    "confidence": 0.409,
    "bbox": [111, 35, 191, 222],
    "shape_descriptor": "tall_slender_bottle",
    "aspect_ratio": 2.333,
    "taper": 0.318
  },
  "semantic_intent": {
    "intent": "clean",
    "confidence": 0.132
  },
  "recommendations_count": 5,
  "recommendations": [
    {
      "id": "...",
      "score": 0.7667,
      "item": {
        "ProductCode": "...",
        "ProductName": "Slic 500 ml",
        "clean_detail_url": "https://solusi-pack.com/..."
      }
    }
  ]
}
    """, language="json")

    st.markdown("#### 3. Endpoint Pencarian Teks (TBIR SigLIP):")
    st.markdown("""
    Gunakan endpoint `/search_text` (atau `/search/tbir`) untuk mencari rekomendasi produk langsung dari teks deskripsi:
    """)
    st.code("""
curl -X POST "http://127.0.0.1:8002/search_text" \\
     -H "Content-Type: application/json" \\
     -d '{
       "query_text": "botol juice 500 ml tutup ulir",
       "type_filter": "bottle",
       "top_k": 5
     }'
    """, language="bash")

    st.markdown("#### 4. Panduan Node di n8n:")
    st.markdown("""
    **A. Rekomendasi Gambar (CBIR):**
    1. Tambahkan node **HTTP Request**.
    2. Set **Method**: `POST`.
    3. Set **URL**: `http://127.0.0.1:8002/recommend`.
    4. Set **Send Binary Data**: `true` (Key: `file`).
    5. Tambahkan form data: `top_k: 5`.
    6. Ambil hasil rekomendasi di `json.recommendations`.

    **B. Rekomendasi Teks (TBIR):**
    1. Tambahkan node **HTTP Request**.
    2. Set **Method**: `POST`.
    3. Set **URL**: `http://127.0.0.1:8002/search_text`.
    4. Set **Send Body**: `JSON`.
    5. JSON Body:
       ```json
       {
         "query_text": "{{ $json.message }}",
         "type_filter": "bottle",
         "top_k": 5
       }
       ```
    6. Ambil hasil rekomendasi di `json.results`.
    """)
