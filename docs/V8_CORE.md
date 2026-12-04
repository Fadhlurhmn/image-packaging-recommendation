# Dokumentasi `v8_core`

## Batas dan revision sumber

Package ini adalah implementasi yang dijalankan oleh FastAPI v8 dan UI Streamlit
di Hugging Face Space `Fadhlu/packaging-recommendation`, revision
`b5d20820fea26d5273498e1bd85108d9e5e94773`. Modul Python di `v8_core/` cocok
dengan source pada revision tersebut.

```text
Gambar
  -> SigLIP zero-shot routing dan subtype/intent
  -> YOLO-World localization; MobileSAM atau fallback untuk mask
  -> preprocessing/geometri dan ekstraksi fitur kategori
  -> pencarian pada koleksi Qdrant per kategori
  -> reranking visual/teks dan rekomendasi kompatibel
```

Alur ringkas per kategori ada pada [diagram CBIR](cbir-v8-pipeline.svg).

## Tanggung jawab modul

| Modul | Tanggung jawab |
|---|---|
| `constants.py` | Nama backbone, dimensi fitur, kategori, cache, konfigurasi bucket, dan pemetaan kategori-ke-koleksi. URL/key layanan eksternal dibaca dari environment. |
| `taxonomy.py` | Prompt SigLIP/YOLO, alias subtype, domain intent, kata kunci fungsi, dan peta kategori pasangan. |
| `classifier.py` | Klasifikasi kategori dan intent berbasis SigLIP serta pemilihan kelas YOLO yang terfokus. |
| `geometry.py` | Pembersihan/refinement mask, orientasi, crop zona, bentuk tray, tanda tangan diameter botol, Fourier descriptor, dan geometri makro. |
| `extractor.py` | Ekstraksi fitur DINOv2/SigLIP, sinkronisasi gambar katalog, dan resolusi path gambar. |
| `models_state.py` | State bersama untuk model, indeks pencarian, cache, dan klien Qdrant. |
| `qdrant_manager.py` | Klien Qdrant lokal/cloud, sync snapshot dari bucket, pemilihan koleksi, retrieval kategori, dan alokasi ID. |
| `search_engine.py` | Intent semantik, pencarian teks/vektor, E5/BM25, dan penggabungan ranking untuk query teks. |
| `inference.py` | Orkestrasi inference gambar end-to-end, route pasangan kemasan, pemformatan hasil, dan indexing produk baru. |
| `api.py` | Lifespan/startup model dan cache, endpoint FastAPI, health/config, katalog, rekomendasi, pencarian, dan indexing. |
| `__init__.py` | Permukaan ekspor package untuk API dan fungsi v8. |

Entrypoint di root:

- `app_yoloworld_v8_type_aware.py` mengekspor app FastAPI dari `v8_core.api`.
- `pipeline_v8_extractor.py` menyediakan ekspor kompatibilitas yang digunakan UI.
- `streamlit_app_v8.py` menyediakan UI; `start.sh` menjalankan FastAPI, Streamlit,
  dan Nginx pada satu container.

## Strategi fitur dan retrieval

1. **Routing dan lokalisasi** — SigLIP memilih kategori/intent. YOLO-World
   mempersempit pencarian kelas objek; untuk aksesori, pipeline juga memeriksa
   apakah aksesori terpasang pada wadah. MobileSAM membantu segmentasi; fallback
   preprocessing digunakan bila model segmentasi tidak tersedia.
2. **Bottle/jar** — vektor monolitik 1.600D menggabungkan fitur DINOv2 dengan
   tanda tangan diameter, Fourier, dan geometri makro. Ranking mempertimbangkan
   rasio bentuk, subtype jar, serta kecocokan intent fungsi.
3. **Cup** — representasi composite 1.572D berasal dari zona rim dan base.
   Composite dan named vectors dirangking dengan reciprocal-rank fusion;
   subtype seperti U-shape, yogurt, dan flat-bottom memberi penyesuaian ranking.
4. **Tray** — vektor 1.550D menggabungkan fitur DINOv2 dan 14 fitur bentuk.
   Tray bersih memakai CBIR plus kemiripan rasio aspek. Intent makanan memakai
   TBIR/SigLIP dan BM25 atas fungsi/tag produk.
5. **Closure/lid** — fitur visual DINOv2 768D dicari pada koleksi aksesori
   terpisah. Skor disesuaikan berdasarkan tipe wadah yang kompatibel; jalur
   dual-route dapat memberikan hasil wadah dan aksesori pasangan.

Pemetaan koleksi didefinisikan di `constants.py`: `jar` berbagi koleksi botol,
sedangkan cup, tray, closure, dan lid mempunyai koleksi tersendiri. Snapshot
Qdrant yang disertakan memiliki lima koleksi dan 5.482 point; cache
`e5_vectors_v8.npy` memiliki 5.482 baris berdimensi 768.

## Model, data, dan konfigurasi

- File lokal aktif: `yolov8l-worldv2.pt` dan `mobile_sam.pt`.
- Model Hub: `facebook/dinov2-base`, `google/siglip-base-patch16-224`, dan
  `intfloat/multilingual-e5-base`, diunduh saat runtime/build.
- Snapshot lokal Qdrant: `bottle-recommendation-qdrant-v7/`.
- Cache teks: `e5_vectors_v8.npy`; metadata produk untuk retrieval tersimpan di
  payload Qdrant. Kredensial layanan tidak ditambahkan sebagai file konfigurasi.
- Gambar katalog yang disertakan berada di `static/catalog/`.

Model dan checkpoint mengikuti ketentuan lisensi upstream masing-masing:

| Asset | Sumber |
|---|---|
| YOLO-World | [Ultralytics](https://github.com/ultralytics/ultralytics) |
| MobileSAM | [ChaoningZhang/MobileSAM](https://github.com/ChaoningZhang/MobileSAM) |
| DINOv2 | [facebook/dinov2-base](https://huggingface.co/facebook/dinov2-base) |
| SigLIP | [google/siglip-base-patch16-224](https://huggingface.co/google/siglip-base-patch16-224) |
| multilingual E5 | [intfloat/multilingual-e5-base](https://huggingface.co/intfloat/multilingual-e5-base) |

Environment penting:

| Variabel | Fungsi |
|---|---|
| `QDRANT_URL`, `QDRANT_API_KEY` | Jika `QDRANT_URL` tersedia, klien memakai Qdrant Cloud; jika tidak, gunakan database lokal. |
| `QDRANT_V8_PATH` | Override path database lokal; default di container adalah `/app/bottle-recommendation-qdrant-v7`. |
| `AUTO_SYNC_QDRANT_BUCKET` | Sinkronkan snapshot dari bucket saat startup; set `0` untuk memakai salinan lokal saja. |
| `AUTO_SYNC_HF_BUCKET` | Sinkronkan katalog dari bucket saat startup; set `0` untuk memakai file repo saja. |
| `HF_TOKEN` | Kredensial opsional untuk operasi bucket yang memerlukan autentikasi. Jangan commit nilainya. |

## Penggunaan snapshot lokal

Di container, tanpa `QDRANT_URL`, `get_qdrant_client()` membuka
`/app/bottle-recommendation-qdrant-v7`. Pada run lokal, path default berada di
folder kerja `bottle-recommendation-qdrant-v7`. Set kedua opsi sync ke `0` bila
ingin startup sepenuhnya memakai snapshot dan katalog dalam repo ini.

File `.pt`, `.sqlite`, `.npy`, dan `.pkl` menggunakan Git LFS. Gunakan `git lfs
pull` setelah clone sebelum menjalankan aplikasi. Jangan mengunggah kredensial
Qdrant/Hugging Face atau file environment lokal.
