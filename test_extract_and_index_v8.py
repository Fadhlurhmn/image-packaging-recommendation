# -*- coding: utf-8 -*-
"""
test_extract_and_index_v8.py
============================
Standalone test script to verify feature extraction and multi-category indexing
into a fresh, isolated Qdrant database instance with separated collections:
  - bottle_test_storage  (CBIR 1600-dim Monolithic + TBIR 768-dim SigLIP)
  - closeru_test_storage (CBIR 768-dim DINOv2 + TBIR 768-dim SigLIP)
  - cup_test_storage     (CBIR 1550-dim Composite + cbir_rim 786-d + cbir_base 786-d + TBIR 768-d)
  - lid_test_storage     (CBIR 768-dim DINOv2 + TBIR 768-dim SigLIP)
  - tray_test_storage    (CBIR 1550-dim Composite + TBIR 768-dim SigLIP)

Features:
- Bypasses background detection / segmentation (directly generates synthetic transparent/clean images).
- Tests comma-separated string parsing for 'OtherImages'.
- Validates exclusion of Ranking, TotalShared, TotalViews from metadata payloads.
- Validates full vector dimension compliance across all collections.
- Executes self-checks and cleans up test directory upon completion.
"""

import os
import shutil
import tempfile
import numpy as np
import cv2
import torch
from qdrant_client import QdrantClient
from qdrant_client.http import models as qmodels
from transformers import AutoImageProcessor, AutoModel

from v8_core.constants import (
    DEVICE,
    DINOV2_NAME,
    TBIR_MODEL_NAME,
    BOTTLE_MONOLITHIC_DIM,
    CUP_COMPOSITE_DIM,
    TRAY_COMPOSITE_DIM,
)
from v8_core.models_state import MODELS
from v8_core.inference import extract_and_index_new_product

# Test Collection Names
TEST_COLLECTIONS = {
    "bottle": "bottle_test_storage",
    "closeru": "closeru_test_storage",
    "cup": "cup_test_storage",
    "lid": "lid_test_storage",
    "tray": "tray_test_storage",
}


def create_synthetic_png_bytes(category: str, color=(200, 100, 50)) -> bytes:
    """Generate a clean RGBA test packaging image with transparent alpha background."""
    img = np.zeros((300, 300, 4), dtype=np.uint8)

    if category == "bottle":
        cv2.rectangle(img, (120, 30), (180, 80), (*color, 255), -1)      # neck
        cv2.rectangle(img, (90, 80), (210, 270), (*color, 255), -1)     # body
    elif category == "closeru":
        cv2.rectangle(img, (100, 120), (200, 180), (*color, 255), -1)    # cap
    elif category == "cup":
        pts = np.array([[80, 50], [220, 50], [180, 260], [120, 260]], np.int32)
        cv2.fillPoly(img, [pts], (*color, 255))                           # cup
    elif category == "lid":
        cv2.ellipse(img, (150, 150), (120, 35), 0, 0, 360, (*color, 255), -1)  # lid disk
    elif category == "tray":
        cv2.rectangle(img, (40, 100), (260, 200), (*color, 255), -1)    # tray base
    else:
        cv2.circle(img, (150, 150), 80, (*color, 255), -1)

    _, buf = cv2.imencode(".png", img)
    return buf.tobytes()


def setup_test_collections(client: QdrantClient):
    """Initialize fresh isolated collections with exact production vector configurations."""
    print("\n[SETUP] Initializing separated test collections in Qdrant...")

    # 1. Bottle: cbir=1600, tbir=768
    client.create_collection(
        collection_name=TEST_COLLECTIONS["bottle"],
        vectors_config={
            "cbir": qmodels.VectorParams(size=BOTTLE_MONOLITHIC_DIM, distance=qmodels.Distance.COSINE),
            "tbir": qmodels.VectorParams(size=768, distance=qmodels.Distance.COSINE),
        }
    )
    print(f"  Created '{TEST_COLLECTIONS['bottle']}' (cbir={BOTTLE_MONOLITHIC_DIM}, tbir=768)")

    # 2. Closeru: cbir=768, tbir=768
    client.create_collection(
        collection_name=TEST_COLLECTIONS["closeru"],
        vectors_config={
            "cbir": qmodels.VectorParams(size=768, distance=qmodels.Distance.COSINE),
            "tbir": qmodels.VectorParams(size=768, distance=qmodels.Distance.COSINE),
        }
    )
    print(f"  Created '{TEST_COLLECTIONS['closeru']}' (cbir=768, tbir=768)")

    # 3. Cup: cbir=1572, cbir_rim=786, cbir_base=786, tbir=768
    client.create_collection(
        collection_name=TEST_COLLECTIONS["cup"],
        vectors_config={
            "cbir": qmodels.VectorParams(size=CUP_COMPOSITE_DIM, distance=qmodels.Distance.COSINE),
            "cbir_rim": qmodels.VectorParams(size=786, distance=qmodels.Distance.COSINE),
            "cbir_base": qmodels.VectorParams(size=786, distance=qmodels.Distance.COSINE),
            "tbir": qmodels.VectorParams(size=768, distance=qmodels.Distance.COSINE),
        }
    )
    print(f"  Created '{TEST_COLLECTIONS['cup']}' (cbir={CUP_COMPOSITE_DIM}, named rim/base=786, tbir=768)")

    # 4. Lid: cbir=768, tbir=768
    client.create_collection(
        collection_name=TEST_COLLECTIONS["lid"],
        vectors_config={
            "cbir": qmodels.VectorParams(size=768, distance=qmodels.Distance.COSINE),
            "tbir": qmodels.VectorParams(size=768, distance=qmodels.Distance.COSINE),
        }
    )
    print(f"  Created '{TEST_COLLECTIONS['lid']}' (cbir=768, tbir=768)")

    # 5. Tray: cbir=1550, tbir=768
    client.create_collection(
        collection_name=TEST_COLLECTIONS["tray"],
        vectors_config={
            "cbir": qmodels.VectorParams(size=TRAY_COMPOSITE_DIM, distance=qmodels.Distance.COSINE),
            "tbir": qmodels.VectorParams(size=768, distance=qmodels.Distance.COSINE),
        }
    )
    print(f"  Created '{TEST_COLLECTIONS['tray']}' (cbir={TRAY_COMPOSITE_DIM}, tbir=768)")


def main():
    test_db_dir = tempfile.mkdtemp(prefix="qdrant_test_v8_")
    print(f"[TEST] Temporary Qdrant directory: {test_db_dir}")

    try:
        # 1. Connect fresh local Qdrant client
        client = QdrantClient(path=test_db_dir)
        MODELS["qdrant_client"] = client
        setup_test_collections(client)

        # 2. Load backbone models
        print("\n[TEST] Loading AI vision backbones...")
        MODELS["dino"] = AutoModel.from_pretrained(DINOV2_NAME).to(DEVICE).eval()
        MODELS["tbir_processor"] = AutoImageProcessor.from_pretrained(TBIR_MODEL_NAME)
        MODELS["tbir_model"] = AutoModel.from_pretrained(TBIR_MODEL_NAME).to(DEVICE).eval()
        print("  Vision models loaded successfully.")

        # 3. Create synthetic test images on disk
        temp_img_dir = tempfile.mkdtemp(prefix="test_imgs_")
        test_payloads = [
            {
                "Type": "bottle",
                "target_collection": TEST_COLLECTIONS["bottle"],
                "ProductName": "Test Bottle Mineral 500ml",
                "ProductCode": "BOT-500",
                "ProductFunction": "Air Mineral AMDK Minuman Segar",
                "Ranking": 1,
                "TotalShared": 99,
                "TotalViews": 5000,
            },
            {
                "Type": "closeru",
                "target_collection": TEST_COLLECTIONS["closeru"],
                "ProductName": "Test Closure Screw Cap 28mm",
                "ProductCode": "CAP-28",
                "ProductFunction": "Tutup botol air mineral",
                "Ranking": 5,
                "TotalShared": 12,
                "TotalViews": 300,
            },
            {
                "Type": "cup",
                "target_collection": TEST_COLLECTIONS["cup"],
                "ProductName": "Test Boba Cup 16oz Oval",
                "ProductCode": "CUP-16-OVAL",
                "ProductFunction": "Gelas minuman boba kopi dingin",
                "Ranking": 2,
                "TotalShared": 45,
                "TotalViews": 1200,
            },
            {
                "Type": "lid",
                "target_collection": TEST_COLLECTIONS["lid"],
                "ProductName": "Test Lid Flat Straw Slot",
                "ProductCode": "LID-FLAT",
                "ProductFunction": "Tutup cup gelas plastik",
                "Ranking": 10,
                "TotalShared": 0,
                "TotalViews": 50,
            },
            {
                "Type": "tray",
                "target_collection": TEST_COLLECTIONS["tray"],
                "ProductName": "Test Bento Food Tray 4 Comp",
                "ProductCode": "TRAY-BENTO-4",
                "ProductFunction": "Kemasan nasi kotak katering bento",
                "Ranking": 3,
                "TotalShared": 88,
                "TotalViews": 2100,
            },
        ]

        print("\n[TEST] Running extraction and indexing across all 5 packaging categories...")
        for item in test_payloads:
            cat = item["Type"]
            col = item["target_collection"]

            # Save two synthetic images for multi-image testing
            img1_path = os.path.join(temp_img_dir, f"{cat}_1.png")
            img2_path = os.path.join(temp_img_dir, f"{cat}_2.png")
            with open(img1_path, "wb") as f:
                f.write(create_synthetic_png_bytes(cat, color=(180, 50, 50)))
            with open(img2_path, "wb") as f:
                f.write(create_synthetic_png_bytes(cat, color=(50, 180, 50)))

            # Test comma-separated string parsing for OtherImages
            item["OtherImages"] = f"{img1_path}, {img2_path}"

            print(f"\n👉 Testing category: '{cat}' -> collection '{col}'")
            res = extract_and_index_new_product(item)

            assert res["status"] == "success", f"Extraction failed for {cat}: {res}"
            assert res["total_indexed"] == 2, f"Expected 2 indexed images, got {res['total_indexed']}"
            assert res["total_failed"] == 0, f"Expected 0 failed images, got {res['total_failed']}"
            print(f"  Indexed {res['total_indexed']} images in {res['latency_ms']} ms.")

            # Validate points in Qdrant
            points, _ = client.scroll(col, limit=10, with_payload=True, with_vectors=True)
            assert len(points) == 2, f"Collection {col} expected 2 points, found {len(points)}"

            pt = points[0]
            # 1. Check excluded keys
            payload = pt.payload
            assert "Ranking" not in payload and "ranking" not in payload, "Ranking was not excluded!"
            assert "TotalShared" not in payload and "totalshared" not in payload, "TotalShared was not excluded!"
            assert "TotalViews" not in payload and "totalviews" not in payload, "TotalViews was not excluded!"
            assert "OtherImages" not in payload and "otherimages" not in payload, "OtherImages was not excluded!"

            # 2. Check vector dimensions
            vecs = pt.vector
            assert "cbir" in vecs, "Missing 'cbir' vector!"
            assert "tbir" in vecs, "Missing 'tbir' vector!"

            cbir_dim = len(vecs["cbir"])
            tbir_dim = len(vecs["tbir"])
            assert tbir_dim == 768, f"Expected TBIR dimension 768, got {tbir_dim}"

            if cat == "bottle":
                assert cbir_dim == BOTTLE_MONOLITHIC_DIM, f"Expected bottle CBIR {BOTTLE_MONOLITHIC_DIM}, got {cbir_dim}"
            elif cat in ("closeru", "lid"):
                assert cbir_dim == 768, f"Expected {cat} CBIR 768, got {cbir_dim}"
            elif cat == "cup":
                assert cbir_dim == CUP_COMPOSITE_DIM, f"Expected cup CBIR {CUP_COMPOSITE_DIM}, got {cbir_dim}"
                assert "cbir_rim" in vecs and len(vecs["cbir_rim"]) == 786, "Missing or wrong cbir_rim dimension"
                assert "cbir_base" in vecs and len(vecs["cbir_base"]) == 786, "Missing or wrong cbir_base dimension"
            elif cat == "tray":
                assert cbir_dim == TRAY_COMPOSITE_DIM, f"Expected tray CBIR {TRAY_COMPOSITE_DIM}, got {cbir_dim}"

            print(f"  Verified vectors & payload for '{cat}'! (CBIR: {cbir_dim}-d, TBIR: {tbir_dim}-d)")

        shutil.rmtree(temp_img_dir, ignore_errors=True)

        print("\n" + "=" * 60)
        print("ALL TESTS PASSED SUCCESSFULLY! (5/5 Categories Verified)")
        print("=" * 60)

    finally:
        MODELS.clear()
        shutil.rmtree(test_db_dir, ignore_errors=True)


if __name__ == "__main__":
    main()
