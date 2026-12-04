# `v8_core`

Modular implementation of the active Packaging Recommendation v8 pipeline.
The package is split by responsibility so the API, UI adapter, and retrieval
logic share the same inference implementation.

| File | Ringkasan |
|---|---|
| `constants.py` | Konfigurasi model, kategori, dimensi fitur, cache, dan koleksi. |
| `taxonomy.py` | Label/prompt kategori, subtype, dan intent domain kemasan. |
| `classifier.py` | SigLIP routing serta klasifikasi intent dan subtype. |
| `geometry.py` | Mask, crop, orientasi, fitur bentuk, dan geometri produk. |
| `extractor.py` | Ekstraksi DINOv2/SigLIP dan resolusi/sinkronisasi katalog. |
| `models_state.py` | State model serta cache bersama untuk satu proses aplikasi. |
| `qdrant_manager.py` | Koneksi, snapshot, query, dan ranking per koleksi Qdrant. |
| `search_engine.py` | Pencarian teks/vektor, multilingual E5, BM25, dan intent. |
| `inference.py` | Orkestrasi pipeline gambar dan pemformatan hasil. |
| `api.py` | Inisialisasi runtime dan endpoint FastAPI. |
| `__init__.py` | Ekspor API dan komponen package. |

Rincian kategori, alur data, environment, dan penggunaan snapshot ada di
[`../docs/V8_CORE.md`](../docs/V8_CORE.md). Ilustrasi proses:
[`../docs/cbir-v8-pipeline.svg`](../docs/cbir-v8-pipeline.svg).
