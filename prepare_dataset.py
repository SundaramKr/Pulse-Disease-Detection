"""Prepare the core 3-crop pulse leaf dataset (Blackgram, Chickpea, Mungbean).

Aligned with Review 1 PPT Slides 12 & 14:
- Keeps raw downloads under Datasets/ completely untouched.
- Leaves Pigeonpea out for the separate Phase 3 extension.
- Performs 4 checks: image quality, label consistency, duplicate/conflict removal,
  and class imbalance reporting.
- Merges source splits, deduplicates by MD5 BEFORE splitting, then performs a
  stratified 70 / 15 / 15 train / val / test split with fixed seed=42.
- Exports:
    data/clean/<crop>/<disease_class>/      (full-res clean originals, Slide 12)
    data/splits/{train,val,test}/<label>/   (RGB 224x224, ready for fast training)
    data/ood_unlabeled/                     (unlabeled mungbean imgs for caution testing)
    metadata/dataset_manifest.csv
    metadata/class_names.json
    reports/class_distribution.png
    reports/dataset_summary.json
    pulse_splits_colab.zip                  (compact archive for Google Colab GPU)
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import zipfile
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageOps
from sklearn.model_selection import train_test_split

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
SEED = 42
IMG_SIZE = (224, 224)
MIN_SIDE = 100
IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

PROJECT_ROOT = Path(__file__).resolve().parent
RAW_ROOT = PROJECT_ROOT / "Datasets"
DATA_DIR = PROJECT_ROOT / "data"
CLEAN_DIR = DATA_DIR / "clean"
SPLITS_DIR = DATA_DIR / "splits"
OOD_DIR = DATA_DIR / "ood_unlabeled"
METADATA_DIR = PROJECT_ROOT / "metadata"
REPORTS_DIR = PROJECT_ROOT / "reports"
COLAB_ZIP = PROJECT_ROOT / "pulse_splits_colab.zip"

BLACKGRAM_MAP = {
    "Anthracnose 230": "anthracnose",
    "Healthy 220": "healthy",
    "Leaf Crinckle 150": "leaf_crinkle",
    "Powdery Mildew 180": "powdery_mildew",
    "Yellow Mosaic 220": "yellow_mosaic",
}

CHICKPEA_MAP = {
    "Healthy": "healthy",
    "High": "diseased",
    "Low": "diseased",
    "Meduim": "diseased",
    "Medium": "diseased",
}

MUNGBEAN_MAP = {
    "CERCOSPORA-LEAF-SPOT": "cercospora_leaf_spot",
    "HALO-BLIGHT": "halo_blight",
    "HEALTHY LEAF": "healthy",
    "POWDERY-MILDEW": "powdery_mildew",
    "TAN-SPOT": "tan_spot",
    "TOBACCO-STREAK-VIRUS": "tobacco_streak_virus",
}


@dataclass
class Sample:
    src_path: Path
    crop: str
    disease: str
    source_split: str
    source_name: str

    @property
    def label(self) -> str:
        return f"{self.crop}__{self.disease}"


def md5_file(path: Path) -> str:
    h = hashlib.md5()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 16), b""):
            h.update(chunk)
    return h.hexdigest()


def laplacian_variance_rgb(img: Image.Image) -> float:
    """Compute discrete Laplacian variance on grayscale image using NumPy."""
    gray = np.asarray(img.convert("L"), dtype=np.float64)
    if gray.shape[0] < 3 or gray.shape[1] < 3:
        return 0.0
    lap = (
        -4.0 * gray[1:-1, 1:-1]
        + gray[:-2, 1:-1]
        + gray[2:, 1:-1]
        + gray[1:-1, :-2]
        + gray[1:-1, 2:]
    )
    return float(np.var(lap))


def collect_blackgram() -> list[Sample]:
    base = RAW_ROOT / "Blackgram"
    samples: list[Sample] = []
    for folder_name, disease in BLACKGRAM_MAP.items():
        folder = base / folder_name
        if not folder.is_dir():
            raise FileNotFoundError(f"Expected Blackgram folder missing: {folder}")
        for p in sorted(folder.iterdir()):
            if p.is_file() and p.suffix.lower() in IMG_EXTS:
                samples.append(Sample(p, "blackgram", disease, "raw", f"Blackgram/{folder_name}"))
    return samples


def collect_chickpea_v1() -> list[Sample]:
    base = RAW_ROOT / "ChickPea.v1"
    samples: list[Sample] = []
    for split_name in ("train", "valid", "test"):
        split_dir = base / split_name
        if not split_dir.is_dir():
            continue
        for cls_dir in sorted(split_dir.iterdir()):
            if not cls_dir.is_dir():
                continue
            disease = CHICKPEA_MAP.get(cls_dir.name)
            if disease is None:
                print(f"  [WARN] Unmapped chickpea folder skipped: {cls_dir}")
                continue
            for p in sorted(cls_dir.iterdir()):
                if p.is_file() and p.suffix.lower() in IMG_EXTS:
                    samples.append(Sample(p, "chickpea", disease, split_name, f"ChickPea.v1/{split_name}/{cls_dir.name}"))
    return samples


def collect_mungbean() -> tuple[list[Sample], list[Path]]:
    base = RAW_ROOT / "Mungbean"
    samples: list[Sample] = []
    unlabeled: list[Path] = []
    for split_name in ("train", "valid", "test"):
        split_dir = base / split_name
        coco_path = split_dir / "_annotations.coco.json"
        if not coco_path.is_file():
            continue
        coco = json.loads(coco_path.read_text(encoding="utf-8"))
        cats = {c["id"]: c["name"] for c in coco.get("categories", [])}
        id_to_file = {im["id"]: im["file_name"] for im in coco.get("images", [])}
        img_classes: dict[int, set[str]] = defaultdict(set)
        for ann in coco.get("annotations", []):
            img_classes[ann["image_id"]].add(cats[ann["category_id"]])

        for img_id, fname in id_to_file.items():
            fpath = split_dir / fname
            if not fpath.is_file():
                continue
            cls_set = img_classes.get(img_id, set())
            if len(cls_set) == 0:
                unlabeled.append(fpath)
            elif len(cls_set) == 1:
                raw_cls = next(iter(cls_set))
                disease = MUNGBEAN_MAP.get(raw_cls)
                if disease is None:
                    unlabeled.append(fpath)
                    continue
                samples.append(Sample(fpath, "mungbean", disease, split_name, f"Mungbean/{split_name}/{raw_cls}"))
            else:
                print(f"  [WARN] Multi-class mungbean image skipped: {fpath} ({cls_set})")
    return samples, unlabeled


def reset_dir(path: Path) -> None:
    if path.exists():
        shutil.rmtree(path)
    path.mkdir(parents=True, exist_ok=True)


def save_chart(split_counts: dict[str, Counter], out_path: Path) -> None:
    labels = sorted({lbl for cnt in split_counts.values() for lbl in cnt})
    train_vals = [split_counts["train"].get(l, 0) for l in labels]
    val_vals = [split_counts["val"].get(l, 0) for l in labels]
    test_vals = [split_counts["test"].get(l, 0) for l in labels]

    y = np.arange(len(labels))
    fig, ax = plt.subplots(figsize=(11, 6.5))
    ax.barh(y, train_vals, color="#2E7D32", label="Train (70%)")
    ax.barh(y, val_vals, left=train_vals, color="#F9A825", label="Val (15%)")
    left_test = np.array(train_vals) + np.array(val_vals)
    ax.barh(y, test_vals, left=left_test, color="#1565C0", label="Test (15%)")

    for i, total in enumerate(left_test + np.array(test_vals)):
        ax.text(total + 5, i, str(total), va="center", fontsize=9, fontweight="bold")

    ax.set_yticks(y)
    ax.set_yticklabels([l.replace("__", " · ").replace("_", " ").title() for l in labels], fontsize=9.5)
    ax.invert_yaxis()
    ax.set_xlabel("Clean unique images")
    ax.set_title("Core 3-Crop Pulse Dataset Distribution (After Deduplication, Pre-Augmentation Split)", fontsize=12, fontweight="bold")
    ax.legend(loc="lower right")
    ax.grid(axis="x", linestyle="--", alpha=0.35)
    plt.tight_layout()
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def main() -> None:
    print("=== Step 1: Collecting core 3-crop datasets (Pigeonpea excluded) ===")
    all_samples: list[Sample] = []
    bg = collect_blackgram()
    cp = collect_chickpea_v1()
    mb, mb_unlabeled = collect_mungbean()
    all_samples.extend(bg + cp + mb)
    print(f"  Blackgram raw labeled: {len(bg)}")
    print(f"  ChickPea.v1 raw labeled: {len(cp)}")
    print(f"  Mungbean raw single-class labeled: {len(mb)} (unlabeled OOD saved separately: {len(mb_unlabeled)})")

    print("\n=== Step 2: Quality check, RGB validation & MD5 deduplication ===")
    hash_groups: dict[str, list[tuple[Sample, int, int, float]]] = defaultdict(list)
    corrupt_count = 0
    tiny_count = 0

    for s in all_samples:
        try:
            with Image.open(s.src_path) as im:
                im = ImageOps.exif_transpose(im)
                rgb = im.convert("RGB")
                w, h = rgb.size
                if min(w, h) < MIN_SIDE:
                    tiny_count += 1
                    continue
                blur = laplacian_variance_rgb(rgb)
        except Exception:
            corrupt_count += 1
            continue
        digest = md5_file(s.src_path)
        hash_groups[digest].append((s, w, h, blur))

    kept: list[tuple[Sample, str, int, int, float]] = []
    exact_dups_dropped = 0
    conflicting_dups_dropped = 0
    for digest, items in hash_groups.items():
        labels_in_group = {it[0].label for it in items}
        if len(labels_in_group) > 1:
            conflicting_dups_dropped += len(items)
            print(f"  [CONFLICT] Dropping {len(items)} identical files with labels {sorted(labels_in_group)}")
            continue
        # Keep the first occurrence only
        s, w, h, blur = items[0]
        kept.append((s, digest, w, h, blur))
        if len(items) > 1:
            exact_dups_dropped += len(items) - 1

    print(f"  Corrupt dropped: {corrupt_count}")
    print(f"  Tiny (<{MIN_SIDE}px) dropped: {tiny_count}")
    print(f"  Exact duplicate copies dropped: {exact_dups_dropped}")
    print(f"  Conflicting-label duplicate files dropped: {conflicting_dups_dropped}")
    print(f"  Total clean unique labeled images kept: {len(kept)}")

    blur_scores = sorted(item[4] for item in kept)
    print(f"  Blur score (Laplacian var) — min: {blur_scores[0]:.1f}, p5: {np.percentile(blur_scores, 5):.1f}, median: {np.median(blur_scores):.1f}, max: {blur_scores[-1]:.1f}")

    print("\n=== Step 3: Stratified 70 / 15 / 15 split (BEFORE augmentation) ===")
    labels_all = [item[0].label for item in kept]
    indices = np.arange(len(kept))
    idx_train, idx_temp = train_test_split(
        indices, test_size=0.30, random_state=SEED, stratify=labels_all
    )
    labels_temp = [labels_all[i] for i in idx_temp]
    idx_val, idx_test = train_test_split(
        idx_temp, test_size=0.50, random_state=SEED, stratify=labels_temp
    )
    split_assign: dict[int, str] = {}
    for i in idx_train:
        split_assign[int(i)] = "train"
    for i in idx_val:
        split_assign[int(i)] = "val"
    for i in idx_test:
        split_assign[int(i)] = "test"

    # Double-check ZERO hash overlap across splits
    split_hashes: dict[str, set[str]] = {"train": set(), "val": set(), "test": set()}
    for i, item in enumerate(kept):
        split_hashes[split_assign[i]].add(item[1])
    assert split_hashes["train"].isdisjoint(split_hashes["val"]), "Leakage train-val!"
    assert split_hashes["train"].isdisjoint(split_hashes["test"]), "Leakage train-test!"
    assert split_hashes["val"].isdisjoint(split_hashes["test"]), "Leakage val-test!"
    print("  Verified: 0 MD5 hash overlap across train / val / test!")

    print("\n=== Step 4: Writing clean/ , splits/ (224x224 RGB), ood_unlabeled/, manifest ===")
    reset_dir(CLEAN_DIR)
    reset_dir(SPLITS_DIR)
    reset_dir(OOD_DIR)
    METADATA_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    import csv
    class_names = sorted(set(labels_all))
    split_counts: dict[str, Counter] = {"train": Counter(), "val": Counter(), "test": Counter()}
    manifest_rows = []

    for i, (s, digest, w, h, blur) in enumerate(kept):
        split = split_assign[i]
        out_fname = f"{i:04d}_{digest[:8]}.jpg"

        # Save clean original (RGB JPEG quality 95) in Slide 12 structure
        clean_cls_dir = CLEAN_DIR / s.crop / s.disease
        clean_cls_dir.mkdir(parents=True, exist_ok=True)
        clean_out = clean_cls_dir / out_fname

        # Save resized 224x224 RGB model-ready copy in splits/
        split_cls_dir = SPLITS_DIR / split / s.label
        split_cls_dir.mkdir(parents=True, exist_ok=True)
        split_out = split_cls_dir / out_fname

        with Image.open(s.src_path) as im:
            rgb = ImageOps.exif_transpose(im).convert("RGB")
            rgb.save(clean_out, "JPEG", quality=95)
            resized = rgb.resize(IMG_SIZE, Image.Resampling.BILINEAR)
            resized.save(split_out, "JPEG", quality=95)

        split_counts[split][s.label] += 1
        manifest_rows.append({
            "id": i,
            "filename": out_fname,
            "crop": s.crop,
            "disease": s.disease,
            "label": s.label,
            "growth_stage": "unknown",
            "split": split,
            "orig_width": w,
            "orig_height": h,
            "blur_score": round(blur, 2),
            "md5": digest,
            "source_origin": s.source_name,
            "clean_path": str(clean_out.relative_to(PROJECT_ROOT)).replace("\\", "/"),
            "split_path": str(split_out.relative_to(PROJECT_ROOT)).replace("\\", "/"),
        })

    # Copy unique unlabeled mungbean images for OOD / caution-gate testing
    ood_seen: set[str] = set()
    labeled_hashes = set().union(*split_hashes.values())
    ood_saved = 0
    for p in mb_unlabeled:
        digest = md5_file(p)
        if digest in ood_seen or digest in labeled_hashes:
            continue
        ood_seen.add(digest)
        try:
            with Image.open(p) as im:
                rgb = ImageOps.exif_transpose(im).convert("RGB")
                rgb.save(OOD_DIR / f"ood_{ood_saved:03d}_{digest[:8]}.jpg", "JPEG", quality=90)
                ood_saved += 1
        except Exception:
            continue

    # Write manifest CSV
    manifest_path = METADATA_DIR / "dataset_manifest.csv"
    with manifest_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(manifest_rows[0].keys()))
        writer.writeheader()
        writer.writerows(manifest_rows)

    # Write class names JSON
    (METADATA_DIR / "class_names.json").write_text(json.dumps(class_names, indent=2), encoding="utf-8")

    # Compute class weights (inverse frequency balanced) for training reference
    train_total = sum(split_counts["train"].values())
    n_cls = len(class_names)
    class_weights = {
        cls: round(train_total / (n_cls * split_counts["train"][cls]), 4)
        for cls in class_names
    }

    # Build summary JSON
    summary = {
        "seed": SEED,
        "img_size": list(IMG_SIZE),
        "crops": ["blackgram", "chickpea", "mungbean"],
        "pigeonpea_status": "held out for Phase 3 extension (55 conflicting duplicate groups found in raw folder)",
        "num_classes": n_cls,
        "total_clean_images": len(kept),
        "ood_unlabeled_saved": ood_saved,
        "dropped": {
            "corrupt": corrupt_count,
            "tiny": tiny_count,
            "exact_duplicates": exact_dups_dropped,
            "conflicting_label_duplicates": conflicting_dups_dropped,
        },
        "splits_total": {k: sum(v.values()) for k, v in split_counts.items()},
        "per_class": {
            cls: {
                "train": split_counts["train"][cls],
                "val": split_counts["val"][cls],
                "test": split_counts["test"][cls],
                "total": sum(split_counts[s][cls] for s in ("train", "val", "test")),
                "train_class_weight": class_weights[cls],
            }
            for cls in class_names
        },
        "blur_percentiles": {
            "min": round(float(blur_scores[0]), 2),
            "p5": round(float(np.percentile(blur_scores, 5)), 2),
            "median": round(float(np.median(blur_scores)), 2),
            "p95": round(float(np.percentile(blur_scores, 95)), 2),
        },
    }
    (REPORTS_DIR / "dataset_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    # Save class distribution chart
    chart_path = REPORTS_DIR / "class_distribution.png"
    save_chart(split_counts, chart_path)

    # Zip splits/ + class_names.json for quick Google Colab upload
    print("\n=== Step 5: Creating compact pulse_splits_colab.zip ===")
    if COLAB_ZIP.exists():
        COLAB_ZIP.unlink()
    with zipfile.ZipFile(COLAB_ZIP, "w", compression=zipfile.ZIP_STORED) as zf:
        for p in sorted(SPLITS_DIR.rglob("*.jpg")):
            zf.write(p, arcname=str(p.relative_to(SPLITS_DIR.parent)).replace("\\", "/"))
        zf.write(METADATA_DIR / "class_names.json", arcname="class_names.json")
        zf.write(METADATA_DIR / "dataset_manifest.csv", arcname="dataset_manifest.csv")
    size_mb = COLAB_ZIP.stat().st_size / (1024 * 1024)
    print(f"  Created {COLAB_ZIP.name} ({size_mb:.1f} MB)")

    print("\n=== Final Split Counts (13 Classes) ===")
    print(f"{'Class':<36} {'Train':>6} {'Val':>5} {'Test':>5} {'Total':>6}")
    print("-" * 62)
    for cls in class_names:
        pc = summary["per_class"][cls]
        print(f"{cls:<36} {pc['train']:>6} {pc['val']:>5} {pc['test']:>5} {pc['total']:>6}")
    print("-" * 62)
    print(f"{'TOTAL':<36} {summary['splits_total']['train']:>6} {summary['splits_total']['val']:>5} {summary['splits_total']['test']:>5} {summary['total_clean_images']:>6}")
    print(f"\nOOD unlabeled mungbean test images saved: {ood_saved}")


if __name__ == "__main__":
    main()
