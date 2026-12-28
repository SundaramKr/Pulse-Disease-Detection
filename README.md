# 🌿 Pulse Leaf Disease Detection

An image-based decision-support prototype for identifying visible foliar diseases in **Blackgram**, **Chickpea**, and **Mungbean** using **TensorFlow/Keras** transfer learning and **Streamlit**.

> **Mini Project Work** · Course Code: `24AM5PWMPW`  
> **B.M.S. College of Engineering** — Dept. of Machine Learning (B.E. AI & ML)  
> **Team:** Suhas Thatha (`1BF24AI169`), Sundaram Kumar (`1BF24AI171`), Supraja V Rao (`1BF24AI172`)  
> **Faculty In-Charge:** Prof. Spoorti Admani

---

## Key Highlights

- **3 Core Pulse Crops, 13 Classes (`2,872` clean deduplicated images):**
  - **Blackgram (5):** Healthy, Anthracnose, Leaf Crinkle, Powdery Mildew, Yellow Mosaic
  - **Chickpea (2):** Healthy, Diseased *(severity levels merged)*
  - **Mungbean (6):** Healthy, Cercospora Leaf Spot, Halo Blight, Powdery Mildew, Tan Spot, Tobacco Streak Virus
  - *Pigeonpea is kept out as a planned Phase 3 extension.*
- **Leak-free evaluation:** All source splits were merged, MD5-deduplicated (`42` exact duplicates removed), and stratified **70 / 15 / 15** (`2,010 train / 431 val / 431 test`) **before** any augmentation (`0` hash overlap across splits).
- **3-Layer Inference Safety Gate (`app.py`):**
  1. **Image quality check** — resolution, blur (Laplacian variance), and brightness/exposure checks
  2. **OOD leaf-similarity gate** — cosine similarity against 13 L2-normalized MobileNetV2 `GlobalAveragePooling2D` centroids (`models/ood_centroids.npz`, validation-calibrated at `0.63`)
  3. **Confidence caution gate** — validation-selected threshold (`0.80`) flags uncertain predictions for expert review
- **Optional Crop Filter:** Farmers who know their crop can filter predictions to that crop's classes only, with a built-in crop-mismatch warning (`< 25%` raw crop probability mass).

---

## Model Comparison (`431` Unseen Test Images)

| Model | Val Loss | Val Acc | Val Macro-F1 | Test Loss | Test Acc | Test Macro-F1 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Baseline CNN (scratch) | `1.1110` | `63.11%` | `0.5758` | `1.1860` | `58.47%` | `0.5215` |
| **MobileNetV2 (deployed winner)** | **`0.2523`** | **`92.58%`** | **`0.9217`** | **`0.2224`** | **`92.34%`** | **`0.9193`** |
| EfficientNetV2B0 | `0.2666` | `90.26%` | `0.8975` | `0.2532` | `91.18%` | `0.9082` |

### Safety-Gate Audit (`val`-calibrated `sim ≥ 0.63`, `conf ≥ 0.80`)
- **Selective test accuracy (on accepted predictions):** **`365 / 376` (`97.07%`)**
- **Test model errors caught by gates:** **`22 / 33` (`66.7%`)**
- **Genuine test leaves wrongly flagged as OOD:** **`2 / 431` (`0.5%`)**
- **Unlabeled OOD set (`249` images):** `166` blocked as non-leaf (`66.7%`), `27` flagged low-confidence (`10.8%`). All `56` accepted images had high foliage coverage (`plant_frac ≥ 0.50`); visual inspection of the 36 lowest-foliage accepted images showed 34 were unannotated mungbean leaves and 2 were non-pulse green plants.

![Test Confusion Matrix](reports/confusion_matrix.png)

---

## Run Locally

```bash
pip install -r requirements.txt
streamlit run app.py
```

The app opens at `http://localhost:8501`.

---

## Deploy on Streamlit Community Cloud (Free)

1. Push this repository to **GitHub** (`.gitignore` excludes raw datasets and unused checkpoints so the repo stays ~23 MB — under GitHub's 100 MB limit).
2. Go to [share.streamlit.io](https://share.streamlit.io) and sign in with GitHub.
3. Click **New app**, select this repo and branch, and set **Main file path** to `app.py`.
4. Click **Deploy**.

> **Tip:** If Streamlit Cloud reports high memory usage during startup, swap `tensorflow>=2.15` for `tensorflow-cpu>=2.15` in `requirements.txt`.

---

## Repository Structure

```text
├── app.py                              # Streamlit inference UI + 3-layer safety gate + crop filter
├── utils.py                            # Shared RGB decode, quality check & preprocessing helpers
├── prepare_dataset.py                  # Dataset cleaning, MD5 deduplication & 70/15/15 splitter
├── build_ood_centroids.py              # Builds 13-class feature centroids for OOD gating
├── Pulse_Disease_Training_Colab.ipynb  # Google Colab GPU notebook (3-model benchmark)
├── requirements.txt
├── models/
│   ├── best_model.keras                # Deployed MobileNetV2 winner (~21 MB)
│   ├── ood_centroids.npz               # Normalized class embeddings for OOD gate (~59 KB)
│   ├── model_config.json               # Preprocessing mode & validation-derived thresholds
│   └── class_names.json                # 13 target class labels
├── metadata/
│   ├── class_names.json
│   ├── dataset_manifest.csv
│   └── disease_info.json               # Symptom descriptions (no pesticide dosages)
└── reports/
    ├── class_distribution.png
    ├── training_curves.png
    ├── confusion_matrix.png
    ├── model_comparison.csv
    ├── classification_report.json
    ├── dataset_summary.json
    ├── ood_audit_report.csv
    └── ood_accepted_contact_sheet.png
```

---

## Out of Scope & Disclaimer

This prototype supports **preliminary early awareness only**. It does **not** provide laboratory pathogen confirmation, chemical dosages or pesticide prescriptions, automated field surveillance, or identification of diseases outside the 13 trained classes. Always consult an agricultural specialist for confirmed diagnosis and treatment.

---

## Dataset Attribution

- **Blackgram:** Blackgram Plant Leaf Disease (BPLD) dataset (Talasila et al., Mendeley Data `10.17632/zfcv9fmrgv.3`)
- **Chickpea:** *Disease_ChickPea* v1 (Roboflow Universe, CC BY 4.0)
- **Mungbean:** *Mungbean Disease* v5 by Christopher Escalante (Roboflow Universe, CC BY 4.0)
