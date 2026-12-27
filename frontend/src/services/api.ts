import type {
  AnalysisResponse,
  GradCAMOutput,
  HealthResponse,
  ModelInfoResponse,
} from '../types';

const API_BASE = import.meta.env.VITE_API_BASE_URL || '/api';

export class ApiError extends Error {
  status: number;
  constructor(message: string, status: number) {
    super(message);
    this.name = 'ApiError';
    this.status = status;
  }
}

async function handleResponse<T>(res: Response): Promise<T> {
  if (!res.ok) {
    let detail = `Request failed (${res.status})`;
    try {
      const data = await res.json();
      if (typeof data?.detail === 'string') {
        detail = data.detail;
      } else if (typeof data?.message === 'string') {
        detail = data.message;
      }
    } catch {
      // Keep fallback message
    }
    throw new ApiError(detail, res.status);
  }
  return res.json() as Promise<T>;
}

export async function fetchHealth(signal?: AbortSignal): Promise<HealthResponse> {
  const res = await fetch(`${API_BASE}/health`, { signal });
  return handleResponse<HealthResponse>(res);
}

export async function fetchModelInfo(signal?: AbortSignal): Promise<ModelInfoResponse> {
  const res = await fetch(`${API_BASE}/model-info`, { signal });
  return handleResponse<ModelInfoResponse>(res);
}

export async function analyzeMri(file: File, signal?: AbortSignal): Promise<AnalysisResponse> {
  const formData = new FormData();
  formData.append('file', file);
  const res = await fetch(`${API_BASE}/predict`, {
    method: 'POST',
    body: formData,
    signal,
  });
  return handleResponse<AnalysisResponse>(res);
}

export async function generateGradCam(file: File, signal?: AbortSignal): Promise<GradCAMOutput> {
  const formData = new FormData();
  formData.append('file', file);
  const res = await fetch(`${API_BASE}/gradcam`, {
    method: 'POST',
    body: formData,
    signal,
  });
  return handleResponse<GradCAMOutput>(res);
}

export async function downloadPdfReport(analysis: AnalysisResponse): Promise<Blob> {
  const res = await fetch(`${API_BASE}/report`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(analysis),
  });
  if (!res.ok) {
    let detail = `Failed to generate PDF report (${res.status})`;
    try {
      const data = await res.json();
      if (typeof data?.detail === 'string') detail = data.detail;
    } catch {
      // ignore
    }
    throw new ApiError(detail, res.status);
  }
  return res.blob();
}
