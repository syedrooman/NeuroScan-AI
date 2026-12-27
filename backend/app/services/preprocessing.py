"""Shared OpenCV + NumPy image preprocessing pipeline.

IMPORTANT: Both training (via training/dataset.py) and inference (via this module)
must invoke `preprocess_rgb_array` so preprocessing stays strictly identical.
"""

import base64
from dataclasses import dataclass
from typing import Tuple

import cv2
import numpy as np
from PIL import Image

from app.config import INPUT_HEIGHT, INPUT_SHAPE, INPUT_WIDTH


@dataclass
class PreprocessedMRI:
    original_rgb: np.ndarray          # H x W x 3 uint8
    grayscale: np.ndarray             # H x W uint8
    resized_gray: np.ndarray          # 224 x 224 uint8
    enhanced_gray: np.ndarray         # 224 x 224 uint8 (CLAHE light contrast enhancement)
    model_input: np.ndarray           # 1 x 224 x 224 x 3 float32 in [0, 1]
    original_dimensions: Tuple[int, int]  # (width, height)
    pixel_min: float
    pixel_max: float
    pixel_mean: float
    pixel_std: float


def _encode_png_base64(image_array: np.ndarray) -> str:
    """Encode an RGB or grayscale uint8 numpy array to a PNG base64 string."""
    if image_array.ndim == 2:
        encoded_source = image_array
    else:
        encoded_source = cv2.cvtColor(image_array, cv2.COLOR_RGB2BGR)
    ok, buffer = cv2.imencode(".png", encoded_source)
    if not ok:
        raise ValueError("Failed to encode image stage to PNG.")
    return base64.b64encode(buffer.tobytes()).decode("ascii")


def preprocess_rgb_array(
    rgb_array: np.ndarray,
    target_size: Tuple[int, int] = (INPUT_WIDTH, INPUT_HEIGHT),
    apply_clahe: bool = True,
) -> PreprocessedMRI:
    """Canonical preprocessing applied identically in training and inference.

    Steps:
    1. Convert RGB input to single-channel grayscale via OpenCV.
    2. Resize to (224, 224) using bilinear/area interpolation.
    3. Apply gentle CLAHE contrast normalization (clipLimit=2.0, tileGridSize=(8,8)).
    4. Convert back to 3-channel grayscale-RGB (224, 224, 3) for the CNN input.
    5. Scale pixel intensities from [0, 255] to float32 [0.0, 1.0].
    """
    if rgb_array.ndim == 2:
        original_rgb = cv2.cvtColor(rgb_array, cv2.COLOR_GRAY2RGB)
    else:
        original_rgb = rgb_array[:, :, :3].astype(np.uint8)

    orig_h, orig_w = original_rgb.shape[:2]

    # Step 1: Grayscale conversion
    grayscale = cv2.cvtColor(original_rgb, cv2.COLOR_RGB2GRAY)

    # Step 2: Spatial resize to CNN input dimensions
    interp = (
        cv2.INTER_AREA
        if (orig_w > target_size[0] or orig_h > target_size[1])
        else cv2.INTER_LINEAR
    )
    resized_gray = cv2.resize(grayscale, target_size, interpolation=interp)

    # Step 3: Gentle contrast enhancement via CLAHE (MRI intensity standardization)
    if apply_clahe:
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        enhanced_gray = clahe.apply(resized_gray)
    else:
        enhanced_gray = resized_gray.copy()

    # Step 4: Stack to 3-channel tensor & normalize to [0, 1]
    stacked_rgb = cv2.cvtColor(enhanced_gray, cv2.COLOR_GRAY2RGB)
    normalized = stacked_rgb.astype(np.float32) / 255.0
    model_input = np.expand_dims(normalized, axis=0)

    return PreprocessedMRI(
        original_rgb=original_rgb,
        grayscale=grayscale,
        resized_gray=resized_gray,
        enhanced_gray=enhanced_gray,
        model_input=model_input,
        original_dimensions=(orig_w, orig_h),
        pixel_min=float(normalized.min()),
        pixel_max=float(normalized.max()),
        pixel_mean=float(normalized.mean()),
        pixel_std=float(normalized.std()),
    )


def preprocess_pil_image(image: Image.Image) -> PreprocessedMRI:
    """Entry point for inference from a decoded Pillow RGB image."""
    rgb_array = np.array(image.convert("RGB"), dtype=np.uint8)
    return preprocess_rgb_array(rgb_array)


def build_preprocessing_payload(result: PreprocessedMRI) -> dict:
    """Serialize all 4 genuine preprocessing stage images for API response."""
    return {
        "original_base64": _encode_png_base64(result.original_rgb),
        "grayscale_base64": _encode_png_base64(result.grayscale),
        "resized_base64": _encode_png_base64(result.resized_gray),
        "normalized_base64": _encode_png_base64(result.enhanced_gray),
        "input_shape": list(INPUT_SHAPE),
        "original_dimensions": list(result.original_dimensions),
        "pixel_min": round(result.pixel_min, 4),
        "pixel_max": round(result.pixel_max, 4),
        "pixel_mean": round(result.pixel_mean, 4),
        "pixel_std": round(result.pixel_std, 4),
        "normalization_method": "Rescaled float32 pixel intensity to [0.0, 1.0] (÷ 255.0).",
        "enhancement_applied": "CLAHE contrast enhancement (clipLimit=2.0, grid=8×8).",
    }
