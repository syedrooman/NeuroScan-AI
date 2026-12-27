export type PageId =
  | 'dashboard'
  | 'analyze'
  | 'results'
  | 'model'
  | 'about';

export type TumorClass = 'Glioma' | 'Meningioma' | 'Pituitary' | 'No Tumor';

export interface ClassProbabilities {
  Glioma: number;
  Meningioma: number;
  Pituitary: number;
  'No Tumor': number;
}

export interface PreprocessingStages {
  original_base64: string;
  grayscale_base64: string;
  resized_base64: string;
  normalized_base64: string;
  input_shape: [number, number, number];
  original_dimensions: [number, number];
  pixel_min: number;
  pixel_max: number;
  pixel_mean: number;
  pixel_std: number;
  normalization_method: string;
  enhancement_applied: string;
}

export interface GradCAMOutput {
  available: boolean;
  target_layer: string | null;
  target_class: string | null;
  heatmap_base64: string | null;
  overlay_base64: string | null;
  colormap: string;
  explanation: string;
  error?: string | null;
}

export interface AnalysisResponse {
  analysis_id: string;
  timestamp: string;
  filename: string;
  file_size_bytes: number;
  predicted_class: TumorClass;
  confidence: number;
  probabilities: ClassProbabilities;
  model_version: string;
  model_architecture: string;
  processing_time_ms: number;
  preprocessing: PreprocessingStages;
  gradcam: GradCAMOutput;
  interpretation: string;
  disclaimer: string;
}

export interface HealthResponse {
  status: 'ok' | 'degraded';
  backend_version: string;
  model_loaded: boolean;
  model_version: string | null;
  model_path: string | null;
  classes: TumorClass[];
  input_size: [number, number, number];
  gradcam_layer: string | null;
  dataset_present: boolean;
  evaluation_available: boolean;
  message: string;
}

export interface LayerSpec {
  name: string;
  type: string;
  output_shape: string;
  params: number;
}

export interface EvaluationMetrics {
  test_accuracy: number;
  macro_precision: number;
  macro_recall: number;
  macro_f1: number;
  weighted_f1: number;
  test_loss: number;
  total_test_samples: number;
  confusion_matrix: number[][];
  class_names: TumorClass[];
  per_class: Record<
    string,
    {
      precision: number;
      recall: number;
      f1_score: number;
      support: number;
    }
  >;
  training_history: {
    epoch: number;
    accuracy: number;
    val_accuracy: number;
    loss: number;
    val_loss: number;
  }[];
  evaluated_at: string;
  final_train_accuracy?: number;
  final_val_accuracy?: number;
  final_train_loss?: number;
  final_val_loss?: number;
}

export interface DatasetSummary {
  present: boolean;
  total_images: number;
  training_counts: Record<string, number>;
  testing_counts: Record<string, number>;
  formats: Record<string, number>;
  corrupted_count: number;
  duplicate_count: number;
  train_test_overlap_count: number;
  notes?: string;
}

export interface ModelInfoResponse {
  model_loaded: boolean;
  model_name: string;
  model_version: string;
  architecture_summary: string;
  input_shape: [number, number, number];
  num_classes: number;
  classes: TumorClass[];
  total_parameters: number | null;
  trainable_parameters: number | null;
  gradcam_layer: string | null;
  layers: LayerSpec[];
  training_config: Record<string, string | number | boolean>;
  dataset_summary: DatasetSummary;
  evaluation: EvaluationMetrics | null;
  disclaimer: string;
}

export interface HistoryEntry {
  analysis_id: string;
  timestamp: string;
  filename: string;
  file_size_bytes: number;
  predicted_class: TumorClass;
  confidence: number;
  probabilities: ClassProbabilities;
  model_version: string;
  processing_time_ms: number;
}
