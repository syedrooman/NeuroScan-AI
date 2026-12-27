"""Pydantic response and request schemas."""

from typing import Dict, List, Optional, Tuple, Union
from pydantic import BaseModel, Field


class PreprocessingStagesSchema(BaseModel):
    original_base64: str
    grayscale_base64: str
    resized_base64: str
    normalized_base64: str
    input_shape: Tuple[int, int, int]
    original_dimensions: Tuple[int, int]
    pixel_min: float
    pixel_max: float
    pixel_mean: float
    pixel_std: float
    normalization_method: str
    enhancement_applied: str


class GradCAMOutputSchema(BaseModel):
    available: bool
    target_layer: Optional[str] = None
    target_class: Optional[str] = None
    heatmap_base64: Optional[str] = None
    overlay_base64: Optional[str] = None
    colormap: str = "OpenCV JET"
    explanation: str
    error: Optional[str] = None


class AnalysisResponseSchema(BaseModel):
    analysis_id: str
    timestamp: str
    filename: str
    file_size_bytes: int
    predicted_class: str
    confidence: float = Field(ge=0.0, le=1.0)
    probabilities: Dict[str, float]
    model_version: str
    model_architecture: str
    processing_time_ms: float
    preprocessing: PreprocessingStagesSchema
    gradcam: GradCAMOutputSchema
    interpretation: str
    disclaimer: str


class HealthResponseSchema(BaseModel):
    status: str
    backend_version: str
    model_loaded: bool
    model_version: Optional[str] = None
    model_path: Optional[str] = None
    classes: List[str]
    input_size: Tuple[int, int, int]
    gradcam_layer: Optional[str] = None
    dataset_present: bool
    evaluation_available: bool
    message: str


class LayerSpecSchema(BaseModel):
    name: str
    type: str
    output_shape: str
    params: int


class PerClassMetricSchema(BaseModel):
    precision: float
    recall: float
    f1_score: float
    support: int


class TrainingHistoryPointSchema(BaseModel):
    epoch: int
    accuracy: float
    val_accuracy: float
    loss: float
    val_loss: float


class EvaluationMetricsSchema(BaseModel):
    test_accuracy: float
    macro_precision: float
    macro_recall: float
    macro_f1: float
    weighted_f1: float
    test_loss: float
    total_test_samples: int
    confusion_matrix: List[List[int]]
    class_names: List[str]
    per_class: Dict[str, PerClassMetricSchema]
    training_history: List[TrainingHistoryPointSchema]
    evaluated_at: str
    final_train_accuracy: Optional[float] = None
    final_val_accuracy: Optional[float] = None
    final_train_loss: Optional[float] = None
    final_val_loss: Optional[float] = None


class DatasetSummarySchema(BaseModel):
    present: bool
    total_images: int = 0
    training_counts: Dict[str, int] = Field(default_factory=dict)
    testing_counts: Dict[str, int] = Field(default_factory=dict)
    formats: Dict[str, int] = Field(default_factory=dict)
    corrupted_count: int = 0
    duplicate_count: int = 0
    train_test_overlap_count: int = 0
    notes: Optional[str] = None


class ModelInfoResponseSchema(BaseModel):
    model_loaded: bool
    model_name: str
    model_version: str
    architecture_summary: str
    input_shape: Tuple[int, int, int]
    num_classes: int
    classes: List[str]
    total_parameters: Optional[int] = None
    trainable_parameters: Optional[int] = None
    gradcam_layer: Optional[str] = None
    layers: List[LayerSpecSchema]
    training_config: Dict[str, Union[str, int, float, bool]]
    dataset_summary: DatasetSummarySchema
    evaluation: Optional[EvaluationMetricsSchema] = None
    disclaimer: str
