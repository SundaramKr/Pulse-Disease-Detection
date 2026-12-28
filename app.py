"""Streamlit inference UI for Pulse Leaf Disease Detection (Review 1 Slide 15).

Flow:
    1. User uploads a pulse leaf image (or picks a sample test image).
    2. Image validation & clarity/exposure quality check.
    3. Exact same RGB resize + normalization used during training.
    4. Saved best Keras model -> softmax probabilities.
    5. Confidence threshold gate (selected from validation results):
         - Above threshold: predicted crop/disease, confidence %, symptom summary.
         - Below threshold: caution message recommending an agricultural expert.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import streamlit as st

from utils import (
    DEFAULT_BLUR_THRESHOLD,
    check_image_quality,
    load_json,
    load_rgb_image,
    preprocess_for_model,
)

PROJECT_ROOT = Path(__file__).resolve().parent
MODELS_DIR = PROJECT_ROOT / "models"
METADATA_DIR = PROJECT_ROOT / "metadata"
REPORTS_DIR = PROJECT_ROOT / "reports"
TEST_SPLIT_DIR = PROJECT_ROOT / "data" / "splits" / "test"
OOD_DIR = PROJECT_ROOT / "data" / "ood_unlabeled"

DEFAULT_CONFIG: dict[str, Any] = {
    "model_file": "best_model.keras",
    "model_name": "Pending Colab Training",
    "norm_mode": "mobilenet_v2",
    "img_size": [224, 224],
    "confidence_threshold": 0.65,
    "blur_threshold": DEFAULT_BLUR_THRESHOLD,
    "ood_centroids_file": "ood_centroids.npz",
    "ood_sim_threshold": 0.62,
}

st.set_page_config(
    page_title="Pulse Leaf Disease Detector",
    page_icon="🌿",
    layout="wide",
)


@st.cache_resource(show_spinner="Loading trained model...")
def load_trained_model(model_path: str):
    import tensorflow as tf  # imported lazily so UI loads fast & gives clean error
    model = tf.keras.models.load_model(model_path)
    gap_layer = next(
        (l for l in model.layers if "global_average_pooling" in l.name.lower()),
        None,
    )
    if gap_layer is not None:
        return tf.keras.Model(model.input, [model.output, gap_layer.output]), True
    return model, False


@st.cache_data(show_spinner=False)
def load_ood_centroids(centroids_path: str) -> np.ndarray | None:
    p = Path(centroids_path)
    if not p.is_file():
        return None
    data = np.load(p, allow_pickle=False)
    return np.asarray(data["centroids"], dtype=np.float32)


def format_label(raw: str) -> str:
    return raw.replace("__", " · ").replace("_", " ").title()


def list_sample_images(max_per_bucket: int = 8) -> dict[str, Path]:
    samples: dict[str, Path] = {}
    if TEST_SPLIT_DIR.is_dir():
        for cls_dir in sorted(TEST_SPLIT_DIR.iterdir()):
            if not cls_dir.is_dir():
                continue
            imgs = sorted(cls_dir.glob("*.jpg"))
            if imgs:
                samples[f"Test · {format_label(cls_dir.name)}"] = imgs[0]
    if OOD_DIR.is_dir():
        ood_imgs = sorted(OOD_DIR.glob("*.jpg"))[:3]
        for idx, p in enumerate(ood_imgs, start=1):
            samples[f"Unlabeled OOD Sample #{idx}"] = p
    return samples


def main() -> None:
    config = {**DEFAULT_CONFIG, **(load_json(MODELS_DIR / "model_config.json", {}) or {})}
    class_names: list[str] = (
        load_json(MODELS_DIR / "class_names.json")
        or load_json(METADATA_DIR / "class_names.json")
        or []
    )
    disease_info: dict[str, dict[str, str]] = load_json(METADATA_DIR / "disease_info.json", {}) or {}
    model_path = MODELS_DIR / config["model_file"]

    # Header
    st.title("🌿 Pulse Leaf Disease Detector")
    st.caption(
        "Decision-support prototype for **Blackgram**, **Chickpea**, and **Mungbean** leaves. "
        "Provides preliminary visual screening only — **does not replace laboratory confirmation or an agricultural expert.**"
    )

    # Sidebar — model metadata & thresholds
    with st.sidebar:
        st.header("Model & Settings")
        model_ready = model_path.is_file()
        if model_ready:
            st.success(f"Loaded: `{config['model_file']}`")
        else:
            st.warning(
                "No trained model found in `models/` yet. "
                "Run `Pulse_Disease_Training_Colab.ipynb` on Colab GPU, download "
                "`pulse_model_bundle.zip`, and extract into `models/`."
            )

        st.markdown(
            f"- **Selected model:** {config.get('model_name', 'N/A')}\n"
            f"- **Input size:** `{config['img_size'][0]} × {config['img_size'][1]} × 3`\n"
            f"- **Normalization:** `{config['norm_mode']}`\n"
            f"- **Classes:** `{len(class_names)}`"
        )

        threshold = st.slider(
            "Confidence threshold (caution gate)",
            min_value=0.30,
            max_value=0.95,
            value=float(config.get("confidence_threshold", 0.65)),
            step=0.05,
            help="Default is chosen from validation results. Predictions below this show an expert-review caution.",
        )
        ood_centroids_path = MODELS_DIR / config.get("ood_centroids_file", "ood_centroids.npz")
        ood_ready = ood_centroids_path.is_file()
        sim_threshold = st.slider(
            "Leaf similarity threshold (OOD gate)",
            min_value=0.35,
            max_value=0.85,
            value=float(config.get("ood_sim_threshold", 0.62)),
            step=0.01,
            disabled=not ood_ready,
            help="Blocks non-leaf/unfamiliar objects whose feature embedding is far from all 13 trained pulse classes (even if softmax is overconfident).",
        )
        blur_threshold = st.slider(
            "Blur check threshold (Laplacian var)",
            min_value=5.0,
            max_value=120.0,
            value=float(config.get("blur_threshold", DEFAULT_BLUR_THRESHOLD)),
            step=5.0,
        )

        st.divider()
        st.markdown(
            "**Out of scope (Slide 9):**\n"
            "- Lab confirmation of pathogens\n"
            "- Chemical dosages or pesticide prescriptions\n"
            "- Diseases outside the trained classes\n"
            "- Field-scale surveillance / mapping"
        )

    # Main input section
    col_input, col_output = st.columns([1, 1.15], gap="large")

    with col_input:
        st.subheader("1. Provide a Leaf Image")
        crop_filter = st.radio(
            "Crop filter (optional — leave on Auto-detect if unsure):",
            options=["Auto-detect (All 3)", "Blackgram", "Chickpea", "Mungbean"],
            horizontal=True,
            help="If you already know the crop, filters disease probabilities to that crop's trained classes only (with a mismatch check if the image looks like a different crop).",
        )
        uploaded = st.file_uploader(
            "Drag & drop or browse a pulse leaf image",
            type=["jpg", "jpeg", "png", "webp", "bmp"],
        )

        sample_map = list_sample_images()
        chosen_sample = "— None —"
        if sample_map:
            chosen_sample = st.selectbox(
                "Or pick a quick demo image from your held-out test set:",
                options=["— None —", *sample_map.keys()],
            )

        image_source: Any = None
        source_label = ""
        if uploaded is not None:
            image_source = uploaded
            source_label = f"Uploaded: `{uploaded.name}`"
        elif chosen_sample != "— None —":
            image_source = sample_map[chosen_sample]
            source_label = f"Demo: **{chosen_sample}**"

        rgb = None
        quality = None
        if image_source is not None:
            try:
                rgb = load_rgb_image(image_source)
                quality = check_image_quality(rgb, blur_threshold=blur_threshold)
                st.image(rgb, caption=source_label, use_container_width=True)
                with st.expander("Image quality check details", expanded=not quality.passed):
                    q1, q2, q3 = st.columns(3)
                    q1.metric("Resolution", f"{quality.width}×{quality.height}")
                    q2.metric("Sharpness", f"{quality.blur_score:.1f}")
                    q3.metric("Brightness", f"{quality.mean_brightness:.0f}/255")
            except Exception as exc:
                st.error(f"Could not decode image file: {exc}")

    with col_output:
        st.subheader("2. Prediction & Guidance")
        if rgb is None:
            st.info("Upload a pulse leaf image or pick a demo sample on the left to run screening.")
        else:
            assert quality is not None
            if not quality.passed:
                for msg in quality.warnings:
                    st.warning(f"⚠️ {msg}")
                st.caption("Prediction will still run if a model is loaded, but treat the result cautiously.")

            if not model_ready:
                st.error(
                    f"Model file `{model_path}` not found yet. "
                    "Complete Colab training and place `best_model.keras` + `model_config.json` in `models/`."
                )
            elif not class_names:
                st.error("`class_names.json` is missing. Re-run `prepare_dataset.py` or extract your Colab bundle.")
            else:
                model_obj, has_embed = load_trained_model(str(model_path))
                centroids = load_ood_centroids(str(ood_centroids_path)) if has_embed and ood_ready else None
                img_size = (int(config["img_size"][0]), int(config["img_size"][1]))
                tensor = preprocess_for_model(rgb, img_size=img_size, norm_mode=config["norm_mode"])

                max_sim: float | None = None
                if has_embed:
                    raw_probs, raw_emb = model_obj.predict(tensor, verbose=0)
                    probs = np.asarray(raw_probs[0], dtype=np.float64)
                    if centroids is not None:
                        emb = np.asarray(raw_emb[0], dtype=np.float32)
                        emb = emb / (np.linalg.norm(emb) + 1e-8)
                        max_sim = float(np.max(emb @ centroids.T))
                else:
                    probs = np.asarray(model_obj.predict(tensor, verbose=0)[0], dtype=np.float64)

                probs_full = probs.copy()
                filter_active = crop_filter != "Auto-detect (All 3)"
                crop_key = crop_filter.lower()
                crop_indices = [
                    i for i, c in enumerate(class_names) if c.startswith(f"{crop_key}__")
                ] if filter_active else list(range(len(class_names)))

                raw_top_idx = int(np.argmax(probs_full))
                raw_top_crop = class_names[raw_top_idx].split("__")[0].title()
                crop_mass = float(np.sum(probs_full[crop_indices])) if filter_active else 1.0

                if filter_active and crop_mass > 0:
                    display_probs = np.zeros_like(probs_full)
                    display_probs[crop_indices] = probs_full[crop_indices] / crop_mass
                else:
                    display_probs = probs_full

                top_idx = int(np.argmax(display_probs))
                top_prob = float(display_probs[top_idx])
                top_class = class_names[top_idx]
                info = disease_info.get(top_class, {})
                crop_short = info.get("crop", format_label(top_class.split("__")[0])).split(" (")[0]

                is_ood = (max_sim is not None) and (max_sim < sim_threshold)
                crop_mismatch = filter_active and (crop_mass < 0.25)

                if is_ood:
                    st.error(
                        f"### 🚫 Non-Leaf / Unfamiliar Image Detected\n\n"
                        f"This image does not resemble any of the 13 trained pulse-leaf classes "
                        f"(**leaf similarity `{max_sim:.2f}` < `{sim_threshold:.2f}`**).\n\n"
                        "Please upload a clear, close-up photo of a **Blackgram**, **Chickpea**, or **Mungbean** leaf. "
                        "If this is a real pulse leaf, please consult an agricultural expert."
                    )
                    raw_info = disease_info.get(class_names[raw_top_idx], {})
                    st.caption(
                        f"Unconfirmed closed-set softmax guess (ignored): "
                        f"{raw_info.get('display_name', format_label(class_names[raw_top_idx]))} ({probs_full[raw_top_idx] * 100:.1f}%)."
                    )
                elif crop_mismatch:
                    raw_info = disease_info.get(class_names[raw_top_idx], {})
                    st.warning(
                        f"### ⚠️ Crop Filter Mismatch\n\n"
                        f"You selected **{crop_filter}**, but this image only has **`{crop_mass * 100:.1f}%`** "
                        f"total probability for {crop_filter}. The model thinks it looks much more like "
                        f"**{raw_top_crop}** (*{raw_info.get('display_name', format_label(class_names[raw_top_idx]))}*, "
                        f"`{probs_full[raw_top_idx] * 100:.1f}%`).\n\n"
                        "Switch the crop filter to **Auto-detect (All 3)** or double-check your uploaded image."
                    )
                elif top_prob >= threshold:
                    st.markdown(f"### {info.get('display_name', format_label(top_class))}")
                    c1, c2 = st.columns(2)
                    c1.metric("Crop", crop_short)
                    c2.metric(
                        "Confidence (filtered)" if filter_active else "Confidence",
                        f"{top_prob * 100:.1f}%",
                    )
                    st.progress(min(max(top_prob, 0.0), 1.0))
                    notes = []
                    if max_sim is not None:
                        notes.append(f"Leaf similarity: **{max_sim:.2f}** (threshold `{sim_threshold:.2f}`)")
                    if filter_active:
                        notes.append(f"Filtered to **{crop_filter}** classes (raw crop probability: `{crop_mass * 100:.1f}%`)")
                    if notes:
                        st.caption(" · ".join(notes))

                    st.markdown("#### About This Disease")
                    st.markdown(
                        f"**Crop:** {info.get('crop', 'N/A')}  \n"
                        f"**Condition:** {info.get('condition', format_label(top_class))}  \n"
                        f"**Typical symptoms:** {info.get('symptoms', 'No description available.')}  \n"
                        f"**Recommended next step:** {info.get('next_step', 'Consult an agricultural specialist for confirmation.')}"
                    )
                    if not quality.passed:
                        st.warning(
                            "Image quality warnings were triggered above. Consider re-taking the photo for a more reliable result."
                        )
                else:
                    sim_note = f", leaf similarity `{max_sim:.2f}`" if max_sim is not None else ""
                    reason = (
                        "This looks like a real pulse leaf, but symptoms overlap between multiple diseases."
                        if (max_sim is not None and max_sim >= sim_threshold)
                        else "It may be blurry, poorly lit, taken at an unusual angle, or outside the trained pulse disease classes."
                    )
                    st.warning(
                        f"### ⚠️ Low Confidence ({top_prob * 100:.1f}% < {threshold * 100:.0f}% threshold{sim_note})\n\n"
                        f"{reason}\n\n"
                        "**Please consult an agricultural expert or extension officer for assessment.**"
                    )
                    st.caption(
                        f"Closest candidate (unconfirmed): **{info.get('display_name', format_label(top_class))}** "
                        f"({top_prob * 100:.1f}%)."
                    )

                with st.expander("Top-3 Softmax Probabilities"):
                    order = [i for i in np.argsort(display_probs)[::-1] if i in crop_indices][:3]
                    df_top = pd.DataFrame(
                        [
                            {
                                "Class": disease_info.get(class_names[i], {}).get(
                                    "display_name", format_label(class_names[i])
                                ),
                                "Prob (%)": round(float(display_probs[i]) * 100, 2),
                            }
                            for i in order
                        ]
                    )
                    st.dataframe(df_top, hide_index=True, use_container_width=True)

    # Evaluation artifacts tab at bottom (if present)
    st.divider()
    with st.expander("View Saved Dataset & Model Evaluation Reports"):
        report_imgs = [
            ("Class Distribution (Cleaned Splits)", REPORTS_DIR / "class_distribution.png"),
            ("Training Curves (Baseline CNN vs MobileNetV2 vs EfficientNetV2B0)", REPORTS_DIR / "training_curves.png"),
            ("Test Set Confusion Matrix", REPORTS_DIR / "confusion_matrix.png"),
        ]
        found_any = False
        for title, p in report_imgs:
            if p.is_file():
                found_any = True
                st.markdown(f"**{title}**")
                st.image(str(p), use_container_width=True)
        comp_csv = REPORTS_DIR / "model_comparison.csv"
        if comp_csv.is_file():
            found_any = True
            st.markdown("**Model Comparison (Validation & Test)**")
            st.dataframe(pd.read_csv(comp_csv), hide_index=True, use_container_width=True)
        if not found_any:
            st.caption("No report images found yet. They will appear here once generated.")


if __name__ == "__main__":
    main()
