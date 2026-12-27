# NeuroScan AI — Backend (FastAPI + TensorFlow/Keras)

Local Python backend providing:
- Strict MRI image validation (extension, size, magic-byte Pillow decoding)
- Shared OpenCV & NumPy preprocessing (`Grayscale → Resize 224×224 → CLAHE → [0, 1]`)
- Custom 4-block Convolutional Neural Network (`conv4_conv` for Grad-CAM)
- Genuine TensorFlow `GradientTape` Grad-CAM heatmap & overlay generation
- In-memory PDF report generation via ReportLab
- Dataset auditing, training, and untouched test-set evaluation scripts

## Setup (Windows PowerShell)

```powershell
cd backend
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## Dataset Inspection, Training & Evaluation

Place the Kaggle Brain Tumor MRI dataset under `NeuroScan-AI/dataset/` with `Training/` and `Testing/` subfolders (`glioma`, `meningioma`, `pituitary`, `notumor`).

```powershell
python -m training.dataset
python -m training.train --epochs 25 --batch-size 32
python -m training.evaluate
```

## Start API Server

```powershell
uvicorn app.main:app --host 127.0.0.1 --port 8000 --reload
```

Interactive OpenAPI docs: `http://127.0.0.1:8000/docs`
