"""Health check route."""

from fastapi import APIRouter

from app.config import (
    BACKEND_VERSION,
    CLASS_NAMES,
    EVALUATION_METRICS_PATH,
    INPUT_SHAPE,
    MODEL_VERSION,
)
from app.schemas.response import HealthResponseSchema
from app.services.model_service import model_service

router = APIRouter(prefix="/api", tags=["health"])


@router.get("/health", response_model=HealthResponseSchema)
def health_check() -> HealthResponseSchema:
    loaded = model_service.model_loaded
    return HealthResponseSchema(
        status="ok" if loaded else "degraded",
        backend_version=BACKEND_VERSION,
        model_loaded=loaded,
        model_version=MODEL_VERSION if loaded else None,
        model_path=str(model_service.model_path) if loaded else None,
        classes=CLASS_NAMES,
        input_size=INPUT_SHAPE,
        gradcam_layer=model_service.gradcam_layer_name,
        dataset_present=model_service.dataset_is_present(),
        evaluation_available=EVALUATION_METRICS_PATH.exists(),
        message=(
            "Backend and custom CNN model are ready for local inference."
            if loaded
            else (
                model_service.load_error
                or "Backend is running, but no trained Keras model is loaded yet."
            )
        ),
    )
