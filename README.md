# Packaging Recommendation v8

Pipeline rekomendasi kemasan yang saat ini berjalan pada Hugging Face Space
[`Fadhlu/packaging-recommendation`](https://huggingface.co/spaces/Fadhlu/packaging-recommendation).
Source `v8_core` disalin dari revision `b5d20820fea26d5273498e1bd85108d9e5e94773`.
Repo ini dibatasi pada aplikasi v8, dependensi runtime, model yang digunakan,
snapshot Qdrant, cache embedding, dan gambar katalog yang diperlukan.

## Alur CBIR per kategori

![Diagram alur CBIR type-aware v8](docs/cbir-v8-pipeline.svg)

Setiap jenis kemasan menggunakan representasi visual dan strategi ranking yang
berbeda. Klasifikasi awal SigLIP dan lokalisasi YOLO-World memilih jalur yang
tepat; hasil tiap jalur dicari pada koleksi Qdrant yang sesuai.

| Kategori | Representasi CBIR | Penanganan khusus | Koleksi |
|---|---|---|---|
| Botol / jar | DINOv2 + geometri, 1.600 dimensi | Rasio tinggi-lebar, afinitas jar, dan intent fungsi | `bottle_v7_storage` |
| Cup | Zona rim + base, 1.572 dimensi | Named-vector retrieval dan reciprocal-rank fusion; bonus subtype | `cup_v6_storage` |
| Tray | DINOv2 + geometri, 1.550 dimensi | Cabang visual untuk tray bersih atau SigLIP/TBIR + BM25 untuk intent makanan | `tray_v6_storage` |
| Closure | DINOv2, 768 dimensi | Boost fungsi yang kompatibel dengan bottle/jar; dapat dipasangkan dengan wadah | `closure_v1_storage` |
| Lid | DINOv2, 768 dimensi | Boost fungsi yang kompatibel dengan cup/tray; dapat dipasangkan dengan wadah | `lid_v1_storage` |

Pencarian teks menggunakan SigLIP/TBIR, multilingual E5, dan BM25 sesuai jalurnya.
Detail pipeline dan tanggung jawab modul tersedia di [docs/V8_CORE.md](docs/V8_CORE.md).

## Isi repo

- `v8_core/` — classifier, preprocessing/geometri, ekstraksi fitur, retrieval,
  inference, dan API v8.
- `app_yoloworld_v8_type_aware.py`, `pipeline_v8_extractor.py`,
  `streamlit_app_v8.py` — entrypoint FastAPI serta UI yang dijalankan Space.
- `Dockerfile`, `start.sh`, `nginx.conf`, `requirements.txt` — konfigurasi
  runtime multi-service yang digunakan Space.
- `bottle-recommendation-qdrant-v7/` — snapshot lokal lima koleksi Qdrant.
- `e5_vectors_v8.npy` — cache embedding teks yang sejajar dengan snapshot Qdrant.
- `static/catalog/` — gambar katalog yang tersedia untuk kartu rekomendasi.
- `yolov8l-worldv2.pt`, `mobile_sam.pt` — bobot deteksi dan segmentasi yang
  dipakai pipeline. DINOv2, SigLIP, dan multilingual E5 diunduh dari Hugging Face
  saat runtime/build.

Snapshot Qdrant berisi 5.482 point: bottle 2.815, cup 222, tray 1.549,
closure 712, dan lid 184. Cache E5 berukuran `(5482, 768)`.

## Menjalankan

File model, vektor, dan SQLite dilacak dengan Git LFS. Pastikan Git LFS sudah
terpasang agar checkout memperoleh file biner lengkap:

```bash
git lfs install
git clone https://github.com/Fadhlurhmn/image-packaging-recommendation.git
cd image-packaging-recommendation
git lfs pull
docker build -t packaging-recommendation:v8 .
docker run --rm -p 7860:7860 \
  -e AUTO_SYNC_QDRANT_BUCKET=0 \
  -e AUTO_SYNC_HF_BUCKET=0 \
  packaging-recommendation:v8
```

Dengan `QDRANT_URL` tidak diatur, aplikasi menggunakan snapshot lokal di
`bottle-recommendation-qdrant-v7/`. Atur `QDRANT_URL` dan `QDRANT_API_KEY` jika
ingin menggunakan Qdrant Cloud. `HF_TOKEN` hanya dibutuhkan bila sinkronisasi
bucket Hugging Face diaktifkan; jangan simpan token atau API key di repo.

Layanan container berjalan pada port `7860`: UI di `/`, health check di
`/health`, dokumentasi API di `/docs`, rekomendasi gambar di `/recommend`, dan
pencarian teks di `/search/text`.

## Catatan data dan model

Snapshot Qdrant, cache embedding, dan gambar katalog di repo ini berasal dari
bucket Hugging Face yang menjadi sumber pipeline. Repo tujuan dapat dibaca
publik; data tersebut karenanya ikut tersedia secara publik. Bobot YOLO-World
dan MobileSAM serta model yang diunduh dari Hugging Face tetap tunduk pada
ketentuan lisensi masing-masing upstream. Periksa lisensi upstream sebelum
mendistribusikan ulang atau mengubah penggunaan model.
