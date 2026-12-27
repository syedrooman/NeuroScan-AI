"""Model lifecycle manager — loads the custom Keras CNN once at startup."""

import json
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from app.config import (
    CLASS_NAMES,
    DATASET_SUMMARY_PATH,
    DEFAULT_MODEL_PATH,
    EVALUATION_METRICS_PATH,
    GRADCAM_LAYER_NAME,
    INPUT_SHAPE,
    MODEL_NAME,
    MODEL_VERSION,
    TEST_DIR,
    TRAIN_DIR,
)

logger = logging.getLogger(__name__)


def get_expected_architecture_spec() -> List[Dict[str, Any]]:
    """Static architecture blueprint shown when no trained model file exists yet."""
    return [
        {"name": "input_mri", "type": "InputLayer", "output_shape": "(None, 224, 224, 3)", "params": 0},
        {"name": "conv1_conv", "type": "Conv2D (32, 3×3, s=2)", "output_shape": "(None, 112, 112, 32)", "params": 864},
        {"name": "conv1_bn", "type": "BatchNormalization", "output_shape": "(None, 112, 112, 32)", "params": 128},
        {"name": "conv1_pool", "type": "MaxPooling2D (2×2)", "output_shape": "(None, 56, 56, 32)", "params": 0},
        {"name": "conv2_conv", "type": "Conv2D (64, 3×3)", "output_shape": "(None, 56, 56, 64)", "params": 18432},
        {"name": "conv2_bn", "type": "BatchNormalization", "output_shape": "(None, 56, 56, 64)", "params": 256},
        {"name": "conv2_pool", "type": "MaxPooling2D (2×2)", "output_shape": "(None, 28, 28, 64)", "params": 0},
        {"name": "conv3_conv", "type": "Conv2D (128, 3×3)", "output_shape": "(None, 28, 28, 128)", "params": 73728},
        {"name": "conv3_bn", "type": "BatchNormalization", "output_shape": "(None, 28, 28, 128)", "params": 512},
        {"name": "conv3_pool", "type": "MaxPooling2D (2×2)", "output_shape": "(None, 14, 14, 128)", "params": 0},
        {"name": "conv4_conv", "type": "Conv2D (256, 3×3) [Grad-CAM]", "output_shape": "(None, 14, 14, 256)", "params": 294912},
        {"name": "conv4_bn", "type": "BatchNormalization", "output_shape": "(None, 14, 14, 256)", "params": 1024},
        {"name": "global_avg_pool", "type": "GlobalAveragePooling2D", "output_shape": "(None, 256)", "params": 0},
        {"name": "head_dropout", "type": "Dropout (0.4)", "output_shape": "(None, 256)", "params": 0},
        {"name": "head_dense", "type": "Dense (128, ReLU)", "output_shape": "(None, 128)", "params": 32896},
        {"name": "head_dense_dropout", "type": "Dropout (0.3)", "output_shape": "(None, 128)", "params": 0},
        {"name": "output_softmax", "type": "Dense (4, Softmax)", "output_shape": "(None, 4)", "params": 516},
    ]


class ModelService:
    def __init__(self, model_path: Path = DEFAULT_MODEL_PATH):
        self.model_path = model_path
        self.model = None
        self.model_loaded = False
        self.gradcam_layer_name: Optional[str] = None
        self.load_error: Optional[str] = None
        self.total_params: Optional[int] = None
        self.trainable_params: Optional[int] = None
        self.gradcam_model = None

    def load(self) -> None:
        """Load the trained Keras model once at application startup."""
        if not self.model_path.exists():
            self.model = None
            self.model_loaded = False
            self.gradcam_layer_name = None
            self.gradcam_model = None
            self.load_error = (
                f"Trained model file not found at '{self.model_path}'. "
                "Train the custom CNN before running live inference."
            )
            logger.warning(self.load_error)
            return

        try:
            import tensorflow as tf

            loaded = tf.keras.models.load_model(str(self.model_path))
            self.model = loaded
            self.model_loaded = True
            self.load_error = None

            self.gradcam_layer_name = self._detect_gradcam_layer(loaded)
            self.total_params = int(loaded.count_params())
            self.trainable_params = int(
                sum(tf.keras.backend.count_params(w) for w in loaded.trainable_weights)
            )

            # Build reusable GradientTape feature+output submodel
            if self.gradcam_layer_name:
                target_layer = loaded.get_layer(self.gradcam_layer_name)
                self.gradcam_model = tf.keras.Model(
                    inputs=loaded.inputs,
                    outputs=[target_layer.output, loaded.outputs[0]],
                )
            logger.info(
                "Loaded NeuroScan CNN from %s (params=%d, gradcam_layer=%s)",
                self.model_path,
                self.total_params,
                self.gradcam_layer_name,
            )
        except Exception as exc:
            self.model = None
            self.model_loaded = False
            self.gradcam_layer_name = None
            self.gradcam_model = None
            self.load_error = f"Failed to load Keras model: {exc}"
            logger.exception(self.load_error)

    @staticmethod
    def _detect_gradcam_layer(model) -> Optional[str]:
        """Locate the final Conv2D layer for Grad-CAM attribution."""
        layer_names = [layer.name for layer in model.layers]
        if GRADCAM_LAYER_NAME in layer_names:
            return GRADCAM_LAYER_NAME
        for layer in reversed(model.layers):
            if "conv" in layer.__class__.__name__.lower():
                return layer.name
        return None

    def get_layer_specs(self) -> List[Dict[str, Any]]:
        if not self.model_loaded or self.model is None:
            return get_expected_architecture_spec()

        specs: List[Dict[str, Any]] = []
        for layer in self.model.layers:
            try:
                shape = str(getattr(layer.output, "shape", ""))
            except Exception:
                shape = "—"
            specs.append(
                {
                    "name": layer.name,
                    "type": layer.__class__.__name__,
                    "output_shape": shape,
                    "params": int(layer.count_params()),
                }
            )
        return specs

    def dataset_is_present(self) -> bool:
        if not TRAIN_DIR.exists() or not TEST_DIR.exists():
            return False
        train_files = [p for p in TRAIN_DIR.rglob("*") if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png"}]
        test_files = [p for p in TEST_DIR.rglob("*") if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png"}]
        return len(train_files) > 0 and len(test_files) > 0

    def load_dataset_summary(self) -> Dict[str, Any]:
        if DATASET_SUMMARY_PATH.exists():
            try:
                return json.loads(DATASET_SUMMARY_PATH.read_text(encoding="utf-8"))
            except Exception:
                logger.warning("Failed to parse dataset_summary.json")
        return {
            "present": self.dataset_is_present(),
            "total_images": 0,
            "training_counts": {},
            "testing_counts": {},
            "formats": {},
            "corrupted_count": 0,
            "duplicate_count": 0,
            "train_test_overlap_count": 0,
            "notes": "Dataset summary not yet generated. Run `python -m training.dataset`.",
        }

    def load_evaluation_metrics(self) -> Optional[Dict[str, Any]]:
        if not EVALUATION_METRICS_PATH.exists():
            return None
        try:
            return json.loads(EVALUATION_METRICS_PATH.read_text(encoding="utf-8"))
        except Exception:
            logger.warning("Failed to parse evaluation_metrics.json")
            return None

    def get_training_config(self) -> Dict[str, Any]:
        return {
            "Input Size": f"{INPUT_SHAPE[0]} × {INPUT_SHAPE[1]} × {INPUT_SHAPE[2]}",
            "Architecture": "Custom 4-Block CNN (No Pretrained Backbone)",
            "Optimizer": "Adam (lr=1e-3, ReduceLROnPlateau)",
            "Loss Function": "Categorical Cross-Entropy",
            "Regularization": "BatchNorm + GlobalAvgPool + Dropout (0.4, 0.3)",
            "Preprocessing": "Grayscale → Resize 224×224 → CLAHE → [0, 1]",
            "Augmentation": "Train-only rotation, shift, zoom, horizontal flip",
            "Early Stopping": "Monitor val_loss (patience=6, restore_best_weights)",
            "Classes": ", ".join(CLASS_NAMES),
            "Framework": "TensorFlow / Keras",
            "Model Version": MODEL_VERSION,
        }

    def predict_with_gradcam_input(self, model_input) -> Tuple[List[float], Optional[Any]]:
        """Run a single forward pass returning probabilities (and conv maps if available)."""
        import numpy as np

        if not self.model_loaded or self.model is None:
            raise RuntimeError(self.load_error or "Model is not loaded.")

        preds = self.model.predict(model_input, verbose=0)
        probs = np.asarray(preds[0], dtype=np.float64)
        # Ensure numerical normalization
        total = float(probs.sum())
        if total > 0:
            probs = probs / total
        return probs.tolist(), None


model_service = ModelService()
