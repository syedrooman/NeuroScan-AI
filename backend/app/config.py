"""Central configuration and shared constants for NeuroScan AI backend."""

from pathlib import Path

BACKEND_DIR = Path(__file__).resolve().parent.parent
PROJECT_ROOT = BACKEND_DIR.parent

SAVED_MODELS_DIR = BACKEND_DIR / "saved_models"
OUTPUTS_DIR = BACKEND_DIR / "outputs"
REPORTS_DIR = PROJECT_ROOT / "reports"
DATASET_DIR = PROJECT_ROOT / "dataset"
TRAIN_DIR = DATASET_DIR / "Training"
TEST_DIR = DATASET_DIR / "Testing"

DEFAULT_MODEL_PATH = SAVED_MODELS_DIR / "neuroscan_cnn.keras"
EVALUATION_METRICS_PATH = OUTPUTS_DIR / "evaluation_metrics.json"
DATASET_SUMMARY_PATH = OUTPUTS_DIR / "dataset_summary.json"
TRAINING_HISTORY_PATH = OUTPUTS_DIR / "training_history.json"

BACKEND_VERSION = "1.0.0"
MODEL_NAME = "NeuroScan-Custom-CNN"
MODEL_VERSION = "v1.0.0"
GRADCAM_LAYER_NAME = "conv4_conv"

INPUT_HEIGHT = 224
INPUT_WIDTH = 224
INPUT_CHANNELS = 3
INPUT_SHAPE = (INPUT_HEIGHT, INPUT_WIDTH, INPUT_CHANNELS)

# Canonical class ordering — must match training folder mapping exactly.
# Kaggle folder names: glioma, meningioma, notumor, pituitary
# Canonical display labels in fixed order:
CLASS_FOLDER_MAP = {
    "glioma": "Glioma",
    "meningioma": "Meningioma",
    "pituitary": "Pituitary",
    "notumor": "No Tumor",
}
CLASS_NAMES = ["Glioma", "Meningioma", "Pituitary", "No Tumor"]
FOLDER_NAMES = ["glioma", "meningioma", "pituitary", "notumor"]

MAX_UPLOAD_BYTES = 10 * 1024 * 1024  # 10 MB
ALLOWED_EXTENSIONS = {".jpg", ".jpeg", ".png"}
ALLOWED_PIL_FORMATS = {"JPEG", "PNG"}

EDUCATIONAL_DISCLAIMER = (
    "NeuroScan AI is an academic Computer Vision project developed for educational "
    "and research purposes. Its predictions are experimental and must not be used as "
    "a substitute for professional medical diagnosis. All results require "
    "interpretation by qualified medical professionals."
)

CLASS_INTERPRETATIONS = {
    "Glioma": (
        "The model assigned highest probability to the Glioma category based on learned "
        "spatial and intensity patterns from the Kaggle training corpus. This output is "
        "experimental and does not constitute a clinical diagnosis."
    ),
    "Meningioma": (
        "The model assigned highest probability to the Meningioma category based on learned "
        "spatial features resembling meningeal-origin training samples. This output is "
        "experimental and requires qualified medical evaluation."
    ),
    "Pituitary": (
        "The model assigned highest probability to the Pituitary category based on learned "
        "patterns associated with sellar-region training slices. This output is "
        "experimental and must not be used for clinical decisions."
    ),
    "No Tumor": (
        "The model assigned highest probability to the No Tumor category, indicating "
        "similarity to negative reference slices in the training dataset. This result "
        "cannot rule out pathology in real clinical imaging."
    ),
}
