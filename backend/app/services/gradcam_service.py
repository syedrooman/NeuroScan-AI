"""Genuine Gradient-weighted Class Activation Mapping (Grad-CAM).

Uses TensorFlow GradientTape to compute exact gradients of the target class
logit/score with respect to the final convolutional layer's activations.
"""

import base64
import logging
from typing import Dict, Optional

import cv2
import numpy as np

from app.config import CLASS_NAMES

logger = logging.getLogger(__name__)

GRADCAM_EXPLANATION = (
    "Grad-CAM uses TensorFlow GradientTape to highlight spatial regions in the final "
    "convolutional layer that most influenced the model's predicted class score. Warm "
    "red/yellow tones indicate stronger positive activation influence; cool blue tones "
    "indicate weaker influence. It is an interpretability aid and does not provide "
    "clinically verified tumor localization or segmentation boundaries."
)


def _encode_rgb_png(rgb_image: np.ndarray) -> str:
    bgr = cv2.cvtColor(rgb_image, cv2.COLOR_RGB2BGR)
    ok, buf = cv2.imencode(".png", bgr)
    if not ok:
        raise ValueError("Failed to encode Grad-CAM PNG.")
    return base64.b64encode(buf.tobytes()).decode("ascii")


def generate_gradcam(
    model_service,
    model_input: np.ndarray,
    original_rgb: np.ndarray,
    class_index: int,
    alpha: float = 0.42,
) -> Dict[str, Optional[str]]:
    """Compute genuine Grad-CAM heatmap and overlay for the predicted class."""
    if not model_service.model_loaded or model_service.gradcam_model is None:
        return {
            "available": False,
            "target_layer": model_service.gradcam_layer_name,
            "target_class": CLASS_NAMES[class_index] if 0 <= class_index < len(CLASS_NAMES) else None,
            "heatmap_base64": None,
            "overlay_base64": None,
            "colormap": "OpenCV JET",
            "explanation": GRADCAM_EXPLANATION,
            "error": "Grad-CAM model is unavailable because no trained Keras model is loaded.",
        }

    try:
        import tensorflow as tf

        input_tensor = tf.convert_to_tensor(model_input, dtype=tf.float32)

        with tf.GradientTape() as tape:
            conv_outputs, predictions = model_service.gradcam_model(
                input_tensor, training=False
            )
            tape.watch(conv_outputs)
            target_score = predictions[:, class_index]

        # Gradients of target class score w.r.t. final conv feature maps
        grads = tape.gradient(target_score, conv_outputs)
        if grads is None:
            raise ValueError("GradientTape returned None for convolutional layer gradients.")

        # Global average pooling of gradients across spatial axes -> channel importance weights
        pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))

        # Weighted linear combination of forward activation maps
        conv_maps = conv_outputs[0]
        heatmap = conv_maps @ pooled_grads[..., tf.newaxis]
        heatmap = tf.squeeze(heatmap)

        # ReLU keeps only features with positive influence on the target class
        heatmap = tf.maximum(heatmap, 0.0)
        max_val = tf.reduce_max(heatmap)

        if float(max_val) > 1e-8:
            heatmap = heatmap / max_val
        heatmap_np = heatmap.numpy().astype(np.float32)

        # Resize heatmap smoothly to match original uploaded image dimensions
        orig_h, orig_w = original_rgb.shape[:2]
        heatmap_resized = cv2.resize(
            heatmap_np, (orig_w, orig_h), interpolation=cv2.INTER_CUBIC
        )
        heatmap_resized = np.clip(heatmap_resized, 0.0, 1.0)
        heatmap_uint8 = np.uint8(255 * heatmap_resized)

        # Apply scientific JET colormap (OpenCV outputs BGR -> convert to RGB)
        colormap_bgr = cv2.applyColorMap(heatmap_uint8, cv2.COLORMAP_JET)
        colormap_rgb = cv2.cvtColor(colormap_bgr, cv2.COLOR_BGR2RGB)

        # Blend overlay with original MRI scan
        base_rgb = original_rgb.astype(np.float32)
        overlay_rgb = (1.0 - alpha) * base_rgb + alpha * colormap_rgb.astype(np.float32)
        overlay_rgb = np.clip(overlay_rgb, 0, 255).astype(np.uint8)

        return {
            "available": True,
            "target_layer": model_service.gradcam_layer_name,
            "target_class": CLASS_NAMES[class_index],
            "heatmap_base64": _encode_rgb_png(colormap_rgb),
            "overlay_base64": _encode_rgb_png(overlay_rgb),
            "colormap": "OpenCV JET",
            "explanation": GRADCAM_EXPLANATION,
            "error": None,
        }
    except Exception as exc:
        logger.exception("Grad-CAM generation failed: %s", exc)
        return {
            "available": False,
            "target_layer": model_service.gradcam_layer_name,
            "target_class": CLASS_NAMES[class_index] if 0 <= class_index < len(CLASS_NAMES) else None,
            "heatmap_base64": None,
            "overlay_base64": None,
            "colormap": "OpenCV JET",
            "explanation": GRADCAM_EXPLANATION,
            "error": f"Grad-CAM computation failed: {exc}",
        }
