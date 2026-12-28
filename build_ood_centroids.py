"""Compute L2-normalized class feature centroids for zero-retraining OOD gating.

Extracts GlobalAveragePooling2D embeddings from models/best_model.keras for
every image in data/splits/train/, averages per class, L2-normalizes, and saves
models/ood_centroids.npz (~65 KB). Also calibrates the similarity threshold on
data/splits/val/ (NOT test!) and verifies performance on test/ and ood_unlabeled/.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import tensorflow as tf
from PIL import Image, ImageFilter

import utils

ROOT = Path(__file__).resolve().parent
MODELS_DIR = ROOT / "models"
SPLITS_DIR = ROOT / "data" / "splits"
OOD_DIR = ROOT / "data" / "ood_unlabeled"


def embed_paths(embed_model: tf.keras.Model, paths: list[Path], img_size: tuple[int, int], norm_mode: str) -> np.ndarray:
    chunks = []
    for i in range(0, len(paths), 64):
        batch = np.array([
            utils.preprocess_for_model(utils.load_rgb_image(p), img_size, norm_mode)[0]
            for p in paths[i:i + 64]
        ])
        e = embed_model.predict(batch, verbose=0)
        e = e / (np.linalg.norm(e, axis=1, keepdims=True) + 1e-8)
        chunks.append(e)
    return np.vstack(chunks)


def main() -> None:
    cfg = json.loads((MODELS_DIR / "model_config.json").read_text(encoding="utf-8"))
    classes = json.loads((MODELS_DIR / "class_names.json").read_text(encoding="utf-8"))
    img_size = (int(cfg["img_size"][0]), int(cfg["img_size"][1]))
    norm_mode = cfg["norm_mode"]

    model = tf.keras.models.load_model(str(MODELS_DIR / cfg["model_file"]))
    gap_layer = next(l for l in model.layers if "global_average_pooling" in l.name.lower())
    embed_model = tf.keras.Model(model.input, gap_layer.output)

    print(f"Computing centroids using ALL train images across {len(classes)} classes...")
    centroids = []
    for cls in classes:
        ps = sorted((SPLITS_DIR / "train" / cls).glob("*.jpg"))
        embs = embed_paths(embed_model, ps, img_size, norm_mode)
        c = embs.mean(axis=0)
        c = c / (np.linalg.norm(c) + 1e-8)
        centroids.append(c)
    centroids_arr = np.vstack(centroids).astype(np.float32)

    out_path = MODELS_DIR / "ood_centroids.npz"
    np.savez_compressed(out_path, centroids=centroids_arr, class_names=np.array(classes))
    print(f"Saved {out_path} ({out_path.stat().st_size / 1024:.1f} KB), shape={centroids_arr.shape}")

    # Calibrate on validation set (never touch test for threshold selection!)
    val_paths = sorted((SPLITS_DIR / "val").rglob("*.jpg"))
    val_embs = embed_paths(embed_model, val_paths, img_size, norm_mode)
    val_sims = np.max(val_embs @ centroids_arr.T, axis=1)
    p1 = float(np.percentile(val_sims, 1))
    p2 = float(np.percentile(val_sims, 2))
    thr = round(p1 - 0.02, 2)  # ~99%+ recall on real pulse leaves
    print(f"VAL max cosine sim: min={val_sims.min():.3f}, p1={p1:.3f}, p2={p2:.3f}, p5={np.percentile(val_sims,5):.3f}, med={np.median(val_sims):.3f}")
    print(f"Chosen OOD similarity threshold (from val): {thr:.2f}")

    # Evaluate false-flag rate on real unseen test set
    test_paths = sorted((SPLITS_DIR / "test").rglob("*.jpg"))
    test_embs = embed_paths(embed_model, test_paths, img_size, norm_mode)
    test_sims = np.max(test_embs @ centroids_arr.T, axis=1)
    test_flagged = int(np.sum(test_sims < thr))
    print(f"REAL TEST SET flagged as OOD: {test_flagged}/{len(test_paths)} ({test_flagged/len(test_paths)*100:.1f}%)")

    # Verify synthetic non-leaves + Crocs (OOD #2)
    ood_paths = sorted(OOD_DIR.glob("*.jpg"))[:30]
    ood_embs = embed_paths(embed_model, ood_paths, img_size, norm_mode)
    ood_sims = np.max(ood_embs @ centroids_arr.T, axis=1)
    print(f"OOD unlabeled caught (first 30): {int(np.sum(ood_sims < thr))}/30 | OOD #2 (Crocs) sim={ood_sims[1]:.3f}")

    rng = np.random.default_rng(42)
    for label, img in [
        ("Random noise", Image.fromarray(rng.integers(0, 255, (224, 224, 3), dtype=np.uint8))),
        ("Solid gray", Image.new("RGB", (224, 224), (200, 200, 200))),
    ]:
        e = embed_model.predict(utils.preprocess_for_model(img, img_size, norm_mode), verbose=0)[0]
        sim = float(np.max((e / (np.linalg.norm(e) + 1e-8)) @ centroids_arr.T))
        print(f"  {label:<14} max_sim={sim:.3f} -> {'BLOCKED (OOD)' if sim < thr else 'PASS'}")

    # Persist threshold in model_config.json
    cfg["ood_centroids_file"] = "ood_centroids.npz"
    cfg["ood_sim_threshold"] = thr
    (MODELS_DIR / "model_config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")
    print(f"Updated model_config.json with ood_sim_threshold={thr:.2f}")


if __name__ == "__main__":
    main()
