# NeuroScan AI

**Intelligent Brain Tumor Classification and Explainable MRI Analysis Using Computer Vision**

NeuroScan AI is an academic Computer Vision web application built entirely from scratch using React, TypeScript, Tailwind CSS, FastAPI, OpenCV, and a custom TensorFlow/Keras Convolutional Neural Network with genuine `GradientTape` Grad-CAM explainability.

> **Educational & Medical Disclaimer:** NeuroScan AI is an academic Computer Vision project developed for educational and research purposes. Its predictions are experimental and must not be used as a substitute for professional medical diagnosis. All results require interpretation by qualified medical professionals.

---

## 1. Project Objectives

- Build an end-to-end local web application for four-class brain MRI classification (**Glioma**, **Meningioma**, **Pituitary**, **No Tumor**).
- Apply a reproducible OpenCV/NumPy preprocessing pipeline shared identically between training and inference.
- Train a lightweight custom 4-block CNN without pretrained external backbones (no MobileNetV2, no external AI APIs).
- Compute calibrated four-class probability distributions and genuine `GradientTape` Grad-CAM visualizations.
- Maintain strict privacy: all processing runs locally and uploaded MRI images are never stored permanently or sent to external services.

---

## 2. Technology Stack

| Layer | Technologies |
| :--- | :--- |
| **Frontend** | React 18, TypeScript, Vite, Tailwind CSS, Recharts, Lucide React |
| **Backend** | Python, FastAPI, Uvicorn, Pydantic |
| **Computer Vision** | OpenCV (`cv2`), Pillow, NumPy |
| **Deep Learning** | TensorFlow, Keras (Custom Functional CNN) |
| **Explainability** | TensorFlow `GradientTape`, Grad-CAM (OpenCV `JET` colormap) |
| **Evaluation & Plots** | Scikit-learn, Matplotlib, Seaborn |
| **PDF Reports** | ReportLab (in-memory generation) |

---

## 3. Project Structure

```text
NeuroScan-AI/
├── frontend/                  # React + TypeScript + Vite + Tailwind CSS
│   ├── public/favicon.svg
│   ├── src/
│   │   ├── components/        # layout, analysis, results, charts, common
│   │   ├── pages/             # Overview, MRI Analysis, Results, Model & Metrics, About
│   │   ├── services/api.ts    # FastAPI HTTP client
│   │   ├── context/           # App status & localStorage history metadata
│   │   ├── hooks/             # Image validation & upload hook
│   │   ├── types/             # TypeScript API schemas
│   │   ├── utils/             # Constants & formatters
│   │   └── styles/index.css   # Sublime medical design tokens
│   ├── package.json
│   └── vite.config.ts
├── backend/
│   ├── app/
│   │   ├── main.py            # FastAPI entry point & startup model loader
│   │   ├── config.py          # Paths, class labels, constants
│   │   ├── routes/            # health.py, model_info.py, prediction.py
│   │   ├── services/          # preprocessing, model, gradcam, prediction, report
│   │   ├── schemas/           # Pydantic response models
│   │   └── utils/             # Strict image validation
│   ├── training/
│   │   ├── model.py           # Custom 4-block Functional API CNN
│   │   ├── dataset.py         # Dataset audit, leak check & tf.data loaders
│   │   ├── train.py           # Training loop with callbacks
│   │   └── evaluate.py        # Untouched test-set evaluation & plots
│   ├── saved_models/          # Put trained neuroscan_cnn.keras here
│   ├── outputs/               # Generated dataset & evaluation JSON artifacts
│   └── requirements.txt
├── dataset/
│   ├── Training/              # Extract Kaggle Training/ subfolders here
│   └── Testing/               # Extract Kaggle Testing/ subfolders here
├── notebooks/
│   └── NeuroScan_AI_Colab_Training.ipynb  # Optional GPU training notebook
├── reports/                   # Generated dataset_report.md & evaluation PNGs
└── tests/
    └── test_backend.py        # Automated pytest verification suite
```

---

## 4. Dataset Setup

Download the Kaggle Brain Tumor MRI Dataset manually:
https://www.kaggle.com/datasets/masoudnickparvar/brain-tumor-mri-dataset

Extract it so the directory layout matches:

```text
NeuroScan-AI/dataset/
├── Training/
│   ├── glioma/
│   ├── meningioma/
│   ├── pituitary/
│   └── notumor/
└── Testing/
    ├── glioma/
    ├── meningioma/
    ├── pituitary/
    └── notumor/
```

Run the dataset inspection and leak-detection audit (from `backend/`):

```powershell
python -m training.dataset
```

This creates:
- `backend/outputs/dataset_summary.json` (served by `/api/model-info`)
- `reports/dataset_report.md`

---

## 5. Custom CNN Architecture & Preprocessing

**Canonical Preprocessing (training & inference):**
1. Convert RGB input to single-channel grayscale via OpenCV (`cv2.cvtColor`).
2. Resize to `224 × 224` using `INTER_AREA` / `INTER_LINEAR`.
3. Apply gentle CLAHE contrast enhancement (`clipLimit=2.0`, `tileGridSize=(8, 8)`).
4. Stack back to 3-channel tensor `(224, 224, 3)` and scale pixels to `float32` in `[0.0, 1.0]`.

**Custom CNN (`NeuroScan_Custom_CNN`):**
- Block 1: `Conv2D(32, 3×3) → BatchNorm → ReLU → MaxPool(2×2)`
- Block 2: `Conv2D(64, 3×3) → BatchNorm → ReLU → MaxPool(2×2)`
- Block 3: `Conv2D(128, 3×3) → BatchNorm → ReLU → MaxPool(2×2)`
- Block 4: `Conv2D(256, 3×3, name='conv4_conv') → BatchNorm → ReLU` *(Grad-CAM target)*
- Head: `GlobalAveragePooling2D → Dropout(0.4) → Dense(128, ReLU) → Dropout(0.3) → Dense(4, Softmax)`

---

## 6. Model Training & Evaluation

### Local Training (Windows PowerShell)

```powershell
cd C:\Users\syedr\.gemini\antigravity\scratch\NeuroScan-AI\backend
.\.venv\Scripts\Activate.ps1
python -m training.train --epochs 25 --batch-size 32
python -m training.evaluate
```

### Google Colab GPU Alternative

If CPU training on your laptop is too slow, open `notebooks/NeuroScan_AI_Colab_Training.ipynb` in Google Colab, run it with a T4 GPU, and copy back:
- `neuroscan_cnn.keras` → `backend/saved_models/`
- `evaluation_metrics.json` → `backend/outputs/`
- `training_history.json` → `backend/outputs/`

---

## 7. Backend API Endpoints

| Method | Endpoint | Description |
| :--- | :--- | :--- |
| `GET` | `/api/health` | Backend readiness, model status, Grad-CAM layer, dataset presence |
| `GET` | `/api/model-info` | Architecture layers, training config, dataset summary & evaluation metrics |
| `POST` | `/api/predict` | Single-pass MRI preprocessing, 4-class CNN inference, and Grad-CAM |
| `POST` | `/api/gradcam` | Standalone Grad-CAM heatmap and overlay generation |
| `POST` | `/api/report` | Generates downloadable PDF analysis report in memory |

---

## 8. Running the Application (Two PowerShell Terminals)

### Terminal 1 — FastAPI Backend

```powershell
cd C:\Users\syedr\.gemini\antigravity\scratch\NeuroScan-AI\backend
.\.venv\Scripts\Activate.ps1
uvicorn app.main:app --host 127.0.0.1 --port 8000 --reload
```

### Terminal 2 — React Frontend

```powershell
cd C:\Users\syedr\.gemini\antigravity\scratch\NeuroScan-AI\frontend
npm run dev
```

Open `http://127.0.0.1:5173` in your browser.

---

## 9. Running Automated Tests

```powershell
cd C:\Users\syedr\.gemini\antigravity\scratch\NeuroScan-AI
.\backend\.venv\Scripts\python.exe -m pytest tests\test_backend.py -v
```

---

## 10. Privacy, Limitations & Troubleshooting

- **Privacy:** All MRI images are decoded and processed strictly in local memory. Only lightweight analysis metadata (timestamp, filename, predicted class, confidence, probabilities) is kept in browser `localStorage`.
- **Model Not Loaded (503):** Expected until `neuroscan_cnn.keras` is saved in `backend/saved_models/`. No fake predictions are ever generated.
- **Python 3.14 & TensorFlow:** Requires `tensorflow>=2.22.0` on Windows x64.
- **Clinical Limitations:** Curated 2D Kaggle slices do not represent hospital 3D DICOM studies. Grad-CAM indicates relative gradient influence and is not clinically verified tumor segmentation.
