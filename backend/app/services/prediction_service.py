"""Combined MRI prediction & Grad-CAM analysis service."""

import time
import uuid
from datetime import datetime, timezone
from typing import Dict

import numpy as np
from PIL import Image

from app.config import (
    CLASS_INTERPRETATIONS,
    CLASS_NAMES,
    EDUCATIONAL_DISCLAIMER,
    MODEL_NAME,
    MODEL_VERSION,
)
from app.services.gradcam_service import generate_gradcam
from app.services.model_service import model_service
from app.services.preprocessing import (
    build_preprocessing_payload,
    preprocess_pil_image,
)


def run_single_pass_analysis(
    image: Image.Image,
    filename: str,
    file_size_bytes: int,
) -> Dict:
    """Execute preprocessing, single-pass CNN inference, and Grad-CAM attribution."""
    if not model_service.model_loaded or model_service.model is None:
        raise RuntimeError(
            model_service.load_error
            or "Custom CNN model is not loaded. Train the model before analyzing MRI scans."
        )

    start = time.perf_counter()

    # 1. Canonical OpenCV + NumPy preprocessing
    prep = preprocess_pil_image(image)

    # 2. Single-pass inference via gradcam_model (avoids duplicate forward pass)
    if model_service.gradcam_model is not None:
        import tensorflow as tf

        input_tensor = tf.convert_to_tensor(prep.model_input, dtype=tf.float32)
        with tf.GradientTape() as tape:
            conv_outputs, preds_tensor = model_service.gradcam_model(
                input_tensor, training=False
            )
            tape.watch(conv_outputs)
            probs_raw = preds_tensor[0].numpy().astype(np.float64)
            prob_sum = float(probs_raw.sum())
            probs = probs_raw / prob_sum if prob_sum > 0 else probs_raw
            pred_idx = int(np.argmax(probs))
            target_score = preds_tensor[:, pred_idx]

        # Compute genuine Grad-CAM right away from the same forward pass
        grads = tape.gradient(target_score, conv_outputs)
        gradcam_payload = _finalize_gradcam_from_tensors(
            conv_outputs, grads, prep.original_rgb, pred_idx, model_service.gradcam_layer_name
        )
    else:
        probs_list, _ = model_service.predict_with_gradcam_input(prep.model_input)
        probs = np.array(probs_list, dtype=np.float64)
        pred_idx = int(np.argmax(probs))
        gradcam_payload = generate_gradcam(
            model_service=model_service,
            model_input=prep.model_input,
            original_rgb=prep.original_rgb,
            class_index=pred_idx,
        )

    elapsed_ms = (time.perf_counter() - start) * 1000.0
    predicted_class = CLASS_NAMES[pred_idx]
    confidence = float(probs[pred_idx])
    probabilities_map = {
        CLASS_NAMES[i]: round(float(probs[i]), 6) for i in range(len(CLASS_NAMES))
    }

    return {
        "analysis_id": str(uuid.uuid4()),
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "filename": filename,
        "file_size_bytes": file_size_bytes,
        "predicted_class": predicted_class,
        "confidence": round(confidence, 6),
        "probabilities": probabilities_map,
        "model_version": MODEL_VERSION,
        "model_architecture": MODEL_NAME,
        "processing_time_ms": round(elapsed_ms, 2),
        "preprocessing": build_preprocessing_payload(prep),
        "gradcam": gradcam_payload,
        "interpretation": CLASS_INTERPRETATIONS.get(predicted_class, ""),
        "disclaimer": EDUCATIONAL_DISCLAIMER,
    }


def _finalize_gradcam_from_tensors(
    conv_outputs, grads, original_rgb: np.ndarray, pred_idx: int, layer_name: str | None
) -> Dict:
    import cv2
    import tensorflow as tf
    from app.services.gradcam_service import GRADCAM_EXPLANATION, _encode_rgb_png

    try:
        if grads is None:
            raise ValueError("GradientTape returned None for gradients.")
        pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))
        heatmap = tf.squeeze(conv_outputs[0] @ pooled_grads[..., tf.newaxis])
        heatmap = tf.maximum(heatmap, 0.0)
        max_val = tf.reduce_max(heatmap)
        if float(max_val) > 1e-8:
            heatmap = heatmap / max_val
        heatmap_np = np.clip(heatmap.numpy().astype(np.float32), 0.0, 1.0)

        orig_h, orig_w = original_rgb.shape[:2]
        resized = np.clip(
            cv2.resize(heatmap_np, (orig_w, orig_h), interpolation=cv2.INTER_CUBIC),
            0.0,
            1.0,
        )
        color_bgr = cv2.applyColorMap(np.uint8(255 * resized), cv2.COLORMAP_JET)
        color_rgb = cv2.cvtColor(color_bgr, cv2.COLOR_BGR2RGB)
        overlay_rgb = np.clip(
            0.58 * original_rgb.astype(np.float32) + 0.42 * color_rgb.astype(np.float32),
            0,
            255,
        ).astype(np.uint8)

        return {
            "available": True,
            "target_layer": layer_name,
            "target_class": CLASS_NAMES[pred_idx],
            "heatmap_base64": _encode_rgb_png(color_rgb),
            "overlay_base64": _encode_rgb_png(overlay_rgb),
            "colormap": "OpenCV JET",
            "explanation": GRADCAM_EXPLANATION,
            "error": None,
        }
    except Exception as exc:
        return {
            "available": False,
            "target_layer": layer_name,
            "target_class": CLASS_NAMES[pred_idx],
            "heatmap_base64": None,
            "overlay_base64": None,
            "colormap": "OpenCV JET",
            "explanation": GRADCAM_EXPLANATION,
            "error": f"Grad-CAM finalization failed: {exc}",
        }
