"""MRI prediction, Grad-CAM, and PDF report routes."""

import numpy as np
from fastapi import APIRouter, File, HTTPException, UploadFile
from fastapi.responses import Response

from app.schemas.response import AnalysisResponseSchema, GradCAMOutputSchema
from app.services.gradcam_service import generate_gradcam
from app.services.model_service import model_service
from app.services.prediction_service import run_single_pass_analysis
from app.services.preprocessing import preprocess_pil_image
from app.services.report_service import build_pdf_report
from app.utils.validation import validate_and_read_image

router = APIRouter(prefix="/api", tags=["analysis"])


@router.post("/predict", response_model=AnalysisResponseSchema)
async def predict_mri(file: UploadFile = File(...)) -> AnalysisResponseSchema:
    """Validate uploaded MRI, run OpenCV preprocessing, CNN inference, and Grad-CAM."""
    if not model_service.model_loaded:
        raise HTTPException(
            status_code=503,
            detail=(
                "Custom CNN model is not loaded. Train the model and place "
                "'neuroscan_cnn.keras' inside backend/saved_models/ before calling /api/predict."
            ),
        )

    filename, raw_bytes, image = await validate_and_read_image(file)
    try:
        result = run_single_pass_analysis(
            image=image,
            filename=filename,
            file_size_bytes=len(raw_bytes),
        )
        return AnalysisResponseSchema(**result)
    finally:
        # Ensure decoded image object and raw bytes are released promptly
        image.close()
        del raw_bytes


@router.post("/gradcam", response_model=GradCAMOutputSchema)
async def gradcam_only(file: UploadFile = File(...)) -> GradCAMOutputSchema:
    """Standalone Grad-CAM endpoint returning heatmap and overlay for predicted class."""
    if not model_service.model_loaded:
        raise HTTPException(
            status_code=503,
            detail="Custom CNN model is not loaded. Grad-CAM requires a trained model.",
        )

    _, raw_bytes, image = await validate_and_read_image(file)
    try:
        prep = preprocess_pil_image(image)
        probs, _ = model_service.predict_with_gradcam_input(prep.model_input)
        pred_idx = int(np.argmax(probs))
        payload = generate_gradcam(
            model_service=model_service,
            model_input=prep.model_input,
            original_rgb=prep.original_rgb,
            class_index=pred_idx,
        )
        return GradCAMOutputSchema(**payload)
    finally:
        image.close()
        del raw_bytes


@router.post("/report")
async def generate_report(analysis: AnalysisResponseSchema) -> Response:
    """Generate a downloadable PDF analysis report purely in memory."""
    pdf_bytes = build_pdf_report(analysis.model_dump())
    safe_id = analysis.analysis_id[:8]
    return Response(
        content=pdf_bytes,
        media_type="application/pdf",
        headers={
            "Content-Disposition": f'attachment; filename="NeuroScan-AI-Report-{safe_id}.pdf"'
        },
    )
