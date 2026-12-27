"""Model metadata and evaluation metrics route."""

from fastapi import APIRouter

from app.config import (
    CLASS_NAMES,
    EDUCATIONAL_DISCLAIMER,
    INPUT_SHAPE,
    MODEL_NAME,
    MODEL_VERSION,
)
from app.schemas.response import ModelInfoResponseSchema
from app.services.model_service import model_service

router = APIRouter(prefix="/api", tags=["model"])


@router.get("/model-info", response_model=ModelInfoResponseSchema)
def get_model_info() -> ModelInfoResponseSchema:
    return ModelInfoResponseSchema(
        model_loaded=model_service.model_loaded,
        model_name=MODEL_NAME,
        model_version=MODEL_VERSION,
        architecture_summary=(
            "4 sequential Conv2D blocks (32 → 64 → 128 → 256 filters) with ReLU, "
            "BatchNorm, MaxPooling, GlobalAveragePooling2D, Dropout, Dense(128), and Softmax(4)."
        ),
        input_shape=INPUT_SHAPE,
        num_classes=len(CLASS_NAMES),
        classes=CLASS_NAMES,
        total_parameters=model_service.total_params,
        trainable_parameters=model_service.trainable_params,
        gradcam_layer=model_service.gradcam_layer_name,
        layers=model_service.get_layer_specs(),
        training_config=model_service.get_training_config(),
        dataset_summary=model_service.load_dataset_summary(),
        evaluation=model_service.load_evaluation_metrics(),
        disclaimer=EDUCATIONAL_DISCLAIMER,
    )
