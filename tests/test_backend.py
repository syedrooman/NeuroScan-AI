"""Automated backend tests for NeuroScan AI.

Verifies:
- API health and model-info endpoints
- Strict upload validation (rejects bad extension, spoofed image, empty file, tiny image)
- Genuine OpenCV preprocessing pipeline output shapes and ranges
- Custom 4-block CNN Functional API graph and GradientTape Grad-CAM gradients
- In-memory PDF report generation via ReportLab

Note: These tests never place a fake/untrained model into backend/saved_models/.
"""

import io
import sys
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

BACKEND_DIR = Path(__file__).resolve().parent.parent / "backend"
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.config import CLASS_NAMES, GRADCAM_LAYER_NAME, INPUT_SHAPE
from app.main import app
from app.services.preprocessing import (
    build_preprocessing_payload,
    preprocess_pil_image,
)
from app.services.report_service import build_pdf_report


def _make_png_bytes(width: int = 128, height: int = 128, seed: int = 0) -> bytes:
    rng = np.random.default_rng(seed)
    arr = rng.integers(0, 255, size=(height, width, 3), dtype=np.uint8)
    buf = io.BytesIO()
    Image.fromarray(arr, mode="RGB").save(buf, format="PNG")
    return buf.getvalue()


client = TestClient(app)


def test_root_endpoint():
    res = client.get("/")
    assert res.status_code == 200
    body = res.json()
    assert body["service"] == "NeuroScan AI Backend"


def test_health_endpoint():
    res = client.get("/api/health")
    assert res.status_code == 200
    body = res.json()
    assert body["classes"] == CLASS_NAMES
    assert body["input_size"] == list(INPUT_SHAPE)
    assert body["status"] in ("ok", "degraded")


def test_model_info_endpoint():
    res = client.get("/api/model-info")
    assert res.status_code == 200
    body = res.json()
    assert body["num_classes"] == 4
    assert body["classes"] == CLASS_NAMES
    assert len(body["layers"]) >= 10
    assert "disclaimer" in body


def test_predict_rejects_when_model_not_loaded_or_validates_file():
    res = client.post(
        "/api/predict",
        files={"file": ("scan.png", _make_png_bytes(), "image/png")},
    )
    # Without a trained model on disk, backend must honestly return 503 (never fake predictions)
    assert res.status_code in (200, 503)


def test_validation_rejects_invalid_extension_and_spoofed_bytes():
    from fastapi import HTTPException, UploadFile
    import asyncio
    from app.utils.validation import validate_and_read_image

    async def _run(name: str, payload: bytes):
        upload = UploadFile(filename=name, file=io.BytesIO(payload))
        return await validate_and_read_image(upload)

    # Bad extension
    with pytest.raises(HTTPException) as exc1:
        asyncio.run(_run("malware.exe", b"MZ\x90\x00"))
    assert exc1.value.status_code == 400

    # Spoofed JPEG extension with plain text payload
    with pytest.raises(HTTPException) as exc2:
        asyncio.run(_run("fake_mri.jpg", b"not actually an image file"))
    assert exc2.value.status_code == 400

    # Empty file
    with pytest.raises(HTTPException) as exc3:
        asyncio.run(_run("empty.png", b""))
    assert exc3.value.status_code == 400

    # Too-small image (< 32x32)
    with pytest.raises(HTTPException) as exc4:
        asyncio.run(_run("tiny.png", _make_png_bytes(16, 16)))
    assert exc4.value.status_code == 400


def test_preprocessing_pipeline_contract():
    raw = _make_png_bytes(320, 240, seed=7)
    img = Image.open(io.BytesIO(raw)).convert("RGB")
    prep = preprocess_pil_image(img)

    assert prep.original_dimensions == (320, 240)
    assert prep.resized_gray.shape == (224, 224)
    assert prep.enhanced_gray.shape == (224, 224)
    assert prep.model_input.shape == (1, 224, 224, 3)
    assert prep.model_input.dtype == np.float32
    assert 0.0 <= prep.pixel_min <= prep.pixel_max <= 1.0

    payload = build_preprocessing_payload(prep)
    for key in ("original_base64", "grayscale_base64", "resized_base64", "normalized_base64"):
        assert len(payload[key]) > 100


def test_custom_cnn_and_gradcam_gradients_when_tf_available():
    tf = pytest.importorskip("tensorflow")
    from training.model import build_neuroscan_cnn
    from app.services.model_service import ModelService
    from app.services.gradcam_service import generate_gradcam

    cnn = build_neuroscan_cnn()
    assert GRADCAM_LAYER_NAME in [l.name for l in cnn.layers]

    # Attach in-memory only to verify genuine GradientTape math
    svc = ModelService()
    svc.model = cnn
    svc.model_loaded = True
    svc.gradcam_layer_name = GRADCAM_LAYER_NAME
    svc.gradcam_model = tf.keras.Model(
        inputs=cnn.inputs,
        outputs=[cnn.get_layer(GRADCAM_LAYER_NAME).output, cnn.outputs[0]],
    )

    raw = _make_png_bytes(200, 180, seed=11)
    img = Image.open(io.BytesIO(raw)).convert("RGB")
    prep = preprocess_pil_image(img)

    probs = cnn.predict(prep.model_input, verbose=0)[0]
    assert probs.shape == (4,)
    assert np.isclose(float(probs.sum()), 1.0, atol=1e-4)

    gc = generate_gradcam(svc, prep.model_input, prep.original_rgb, int(np.argmax(probs)))
    assert gc["available"] is True
    assert gc["target_layer"] == GRADCAM_LAYER_NAME
    assert gc["heatmap_base64"] is not None
    assert gc["overlay_base64"] is not None


def test_pdf_report_generation():
    raw = _make_png_bytes(128, 128, seed=3)
    img = Image.open(io.BytesIO(raw)).convert("RGB")
    prep = build_preprocessing_payload(preprocess_pil_image(img))
    sample_analysis = {
        "analysis_id": "12345678-test-analysis-id",
        "timestamp": "2026-12-27T12:00:00+00:00",
        "filename": "sample_mri.png",
        "file_size_bytes": len(raw),
        "predicted_class": "Glioma",
        "confidence": 0.72,
        "probabilities": {
            "Glioma": 0.72,
            "Meningioma": 0.14,
            "Pituitary": 0.08,
            "No Tumor": 0.06,
        },
        "model_version": "v1.0.0",
        "model_architecture": "NeuroScan-Custom-CNN",
        "processing_time_ms": 145.3,
        "preprocessing": prep,
        "gradcam": {
            "available": True,
            "target_layer": GRADCAM_LAYER_NAME,
            "target_class": "Glioma",
            "heatmap_base64": prep["original_base64"],
            "overlay_base64": prep["original_base64"],
            "colormap": "OpenCV JET",
            "explanation": "Sample explanation for PDF generation test.",
        },
        "interpretation": "Unit test interpretation text.",
        "disclaimer": "Academic educational disclaimer.",
    }
    pdf = build_pdf_report(sample_analysis)
    assert pdf.startswith(b"%PDF")
    assert len(pdf) > 2000
