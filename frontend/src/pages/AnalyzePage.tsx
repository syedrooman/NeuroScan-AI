import { useRef, useState, type DragEvent } from 'react';
import {
  AlertCircle,
  ArrowRight,
  FileImage,
  Loader2,
  RefreshCcw,
  ScanLine,
  ShieldCheck,
  Trash2,
  Upload,
} from 'lucide-react';
import { PreprocessingPipeline } from '../components/analysis/PreprocessingPipeline';
import { DisclaimerBanner } from '../components/common/DisclaimerBanner';
import { SectionHeader } from '../components/common/SectionHeader';
import { StatusBadge } from '../components/common/StatusBadge';
import { useAppContext } from '../context/AppContext';
import { useImageUpload } from '../hooks/useImageUpload';
import { analyzeMri } from '../services/api';
import { formatBytes } from '../utils/format';

export function AnalyzePage() {
  const {
    health,
    setActivePage,
    currentAnalysis,
    setCurrentAnalysis,
    addToHistory,
  } = useAppContext();

  const {
    selected,
    validationError,
    setValidationError,
    validateAndLoad,
    clearImage,
  } = useImageUpload();

  const inputRef = useRef<HTMLInputElement | null>(null);
  const [dragging, setDragging] = useState(false);
  const [analyzing, setAnalyzing] = useState(false);
  const [stageLabel, setStageLabel] = useState<string>('');
  const [apiError, setApiError] = useState<string | null>(null);

  const handleDrop = (e: DragEvent<HTMLDivElement>) => {
    e.preventDefault();
    setDragging(false);
    setApiError(null);
    const file = e.dataTransfer.files?.[0];
    if (file) {
      validateAndLoad(file);
    }
  };

  const handleFileChange = (files: FileList | null) => {
    setApiError(null);
    const file = files?.[0];
    if (file) {
      validateAndLoad(file);
    }
    if (inputRef.current) {
      inputRef.current.value = '';
    }
  };

  const handleAnalyze = async () => {
    if (!selected) return;
    setApiError(null);
    setValidationError(null);
    setAnalyzing(true);
    setStageLabel('Validating & preprocessing MRI scan with OpenCV…');

    const stageTimer = window.setTimeout(() => {
      setStageLabel('Running custom CNN inference & computing Grad-CAM gradients…');
    }, 650);

    try {
      const result = await analyzeMri(selected.file);
      setCurrentAnalysis(result);
      addToHistory(result);
      setActivePage('results');
    } catch (err) {
      setApiError(
        err instanceof Error
          ? err.message
          : 'An unexpected error occurred during analysis.'
      );
    } finally {
      window.clearTimeout(stageTimer);
      setAnalyzing(false);
      setStageLabel('');
    }
  };

  const backendReady = Boolean(health?.model_loaded);

  return (
    <div className="space-y-6">
      <SectionHeader
        title="MRI Analysis"
        subtitle="Upload an axial, coronal, or sagittal brain MRI image for local preprocessing, four-class CNN inference, and Grad-CAM explainability."
        action={
          currentAnalysis && (
            <button
              type="button"
              onClick={() => setActivePage('results')}
              className="ns-btn-secondary text-xs"
            >
              View Last Result
              <ArrowRight className="h-3.5 w-3.5" />
            </button>
          )
        }
      />

      {/* Readiness notice */}
      {!health && (
        <div className="flex items-start gap-3 rounded-card border border-[#E6CACA] bg-[#F5EBEB]/70 px-4 py-3 text-sm text-[#6B3A3A]">
          <AlertCircle className="mt-0.5 h-4 w-4 shrink-0" />
          <div>
            <p className="font-medium">FastAPI Backend Unavailable</p>
            <p className="mt-0.5 text-xs">
              Start the local Python backend on <code className="rounded bg-white/80 px-1">http://127.0.0.1:8000</code> before submitting MRI scans.
            </p>
          </div>
        </div>
      )}

      {health && !health.model_loaded && (
        <div className="flex items-start gap-3 rounded-card border border-champagne/50 bg-champagne-soft/60 px-4 py-3 text-sm text-graphite">
          <AlertCircle className="mt-0.5 h-4 w-4 shrink-0 text-[#8B6F4A]" />
          <div>
            <p className="font-medium">Trained CNN Model Not Yet Loaded</p>
            <p className="mt-0.5 text-xs text-graphite-muted">
              No trained Keras model file was found in <code className="rounded bg-white px-1">backend/saved_models/</code>.
              Real predictions and Grad-CAM will remain disabled until you train the custom CNN on the Kaggle dataset (no fake predictions are ever generated).
            </p>
          </div>
        </div>
      )}

      {/* Upload & Preview Workbench */}
      <div className="grid grid-cols-1 gap-6 lg:grid-cols-12">
        <div className="ns-card p-5 sm:p-6 lg:col-span-7">
          <div className="flex items-center justify-between">
            <h2 className="font-display text-base font-semibold text-graphite">
              Scan Upload
            </h2>
            <StatusBadge tone="neutral">JPEG / PNG · Max 10 MB</StatusBadge>
          </div>

          <input
            ref={inputRef}
            type="file"
            accept=".jpg,.jpeg,.png,image/jpeg,image/png"
            className="hidden"
            onChange={(e) => handleFileChange(e.target.files)}
          />

          {!selected ? (
            <div
              onDragOver={(e) => {
                e.preventDefault();
                setDragging(true);
              }}
              onDragLeave={() => setDragging(false)}
              onDrop={handleDrop}
              onClick={() => inputRef.current?.click()}
              role="button"
              tabIndex={0}
              onKeyDown={(e) => {
                if (e.key === 'Enter' || e.key === ' ') {
                  e.preventDefault();
                  inputRef.current?.click();
                }
              }}
              className={`mt-4 flex min-h-[300px] cursor-pointer flex-col items-center justify-center rounded-card border border-dashed px-6 py-10 text-center transition-colors ${
                dragging
                  ? 'border-eucalyptus bg-sage/50'
                  : 'border-hairline bg-stone/40 hover:border-eucalyptus/60 hover:bg-sage-soft/40'
              }`}
            >
              <div className="flex h-12 w-12 items-center justify-center rounded-full border border-hairline bg-white text-eucalyptus shadow-subtle">
                <Upload className="h-5 w-5" />
              </div>
              <p className="mt-4 font-display text-sm font-semibold text-graphite">
                Drag and drop a brain MRI image here
              </p>
              <p className="mt-1 text-xs text-graphite-muted">
                or click to browse from your computer
              </p>
              <button
                type="button"
                onClick={(e) => {
                  e.stopPropagation();
                  inputRef.current?.click();
                }}
                className="ns-btn-secondary mt-5 text-xs"
              >
                Browse Files
              </button>
              <p className="mt-4 flex items-center gap-1.5 text-[11px] text-graphite-subtle">
                <ShieldCheck className="h-3.5 w-3.5 text-eucalyptus" />
                Processed locally in memory · Temporary files deleted after inference
              </p>
            </div>
          ) : (
            <div className="mt-4 space-y-4">
              <div className="relative overflow-hidden rounded-card border border-hairline bg-[#111513]">
                <img
                  src={selected.previewUrl}
                  alt="Selected MRI preview"
                  className="mx-auto max-h-[340px] w-full object-contain"
                />
              </div>

              <div className="flex flex-wrap items-center justify-between gap-2">
                <div className="flex items-center gap-2">
                  <button
                    type="button"
                    onClick={() => inputRef.current?.click()}
                    disabled={analyzing}
                    className="ns-btn-secondary px-3 py-2 text-xs"
                  >
                    <RefreshCcw className="h-3.5 w-3.5" />
                    Replace Image
                  </button>
                  <button
                    type="button"
                    onClick={() => {
                      clearImage();
                      setApiError(null);
                    }}
                    disabled={analyzing}
                    className="ns-btn-ghost px-3 py-2 text-xs text-[#6B3A3A] hover:bg-[#F5EBEB]"
                  >
                    <Trash2 className="h-3.5 w-3.5" />
                    Remove
                  </button>
                </div>

                <button
                  type="button"
                  onClick={handleAnalyze}
                  disabled={analyzing || !backendReady}
                  className="ns-btn-primary px-5 py-2.5 text-sm"
                >
                  {analyzing ? (
                    <>
                      <Loader2 className="h-4 w-4 animate-spin" />
                      Analyzing…
                    </>
                  ) : (
                    <>
                      <ScanLine className="h-4 w-4" />
                      Analyze MRI
                    </>
                  )}
                </button>
              </div>
            </div>
          )}

          {validationError && (
            <div
              className="mt-4 flex items-start gap-2.5 rounded-control border border-[#E6CACA] bg-[#F5EBEB] px-3.5 py-2.5 text-xs text-[#6B3A3A]"
              role="alert"
            >
              <AlertCircle className="mt-0.5 h-4 w-4 shrink-0" />
              <span>{validationError}</span>
            </div>
          )}

          {apiError && (
            <div
              className="mt-4 flex items-start gap-2.5 rounded-control border border-[#E6CACA] bg-[#F5EBEB] px-3.5 py-2.5 text-xs text-[#6B3A3A]"
              role="alert"
            >
              <AlertCircle className="mt-0.5 h-4 w-4 shrink-0" />
              <span>{apiError}</span>
            </div>
          )}

          {analyzing && (
            <div className="mt-4 rounded-control border border-sage bg-sage-soft/70 px-4 py-3">
              <div className="flex items-center gap-2.5 text-xs font-medium text-graphite">
                <Loader2 className="h-4 w-4 animate-spin text-eucalyptus" />
                <span>{stageLabel}</span>
              </div>
              <div className="mt-2 h-1.5 w-full overflow-hidden rounded-full bg-white">
                <div className="h-full w-2/3 animate-pulse rounded-full bg-eucalyptus" />
              </div>
            </div>
          )}
        </div>

        {/* File specs & pipeline summary */}
        <div className="flex flex-col gap-5 lg:col-span-5">
          <div className="ns-card p-5 sm:p-6">
            <div className="flex items-center gap-2.5">
              <FileImage className="h-4 w-4 text-eucalyptus" />
              <h2 className="font-display text-base font-semibold text-graphite">
                Image Metadata
              </h2>
            </div>

            {selected ? (
              <dl className="mt-4 divide-y divide-hairline text-xs">
                <div className="flex justify-between py-2.5">
                  <dt className="text-graphite-subtle">Filename</dt>
                  <dd className="max-w-[200px] truncate font-medium text-graphite">
                    {selected.file.name}
                  </dd>
                </div>
                <div className="flex justify-between py-2.5">
                  <dt className="text-graphite-subtle">Dimensions</dt>
                  <dd className="font-medium text-graphite">
                    {selected.width} × {selected.height} px
                  </dd>
                </div>
                <div className="flex justify-between py-2.5">
                  <dt className="text-graphite-subtle">File Size</dt>
                  <dd className="font-medium text-graphite">
                    {formatBytes(selected.file.size)}
                  </dd>
                </div>
                <div className="flex justify-between py-2.5">
                  <dt className="text-graphite-subtle">MIME Type</dt>
                  <dd className="font-medium text-graphite">
                    {selected.file.type || 'image/*'}
                  </dd>
                </div>
                <div className="flex justify-between py-2.5">
                  <dt className="text-graphite-subtle">CNN Input Target</dt>
                  <dd className="font-medium text-eucalyptus">224 × 224 × 3</dd>
                </div>
              </dl>
            ) : (
              <p className="mt-4 text-xs leading-relaxed text-graphite-muted">
                Select an MRI scan to verify its dimensions, file size, format, and
                readiness before sending it to the local FastAPI backend.
              </p>
            )}
          </div>

          <div className="ns-card-muted p-5">
            <h3 className="font-display text-sm font-semibold text-graphite">
              Backend Validation &amp; Privacy
            </h3>
            <ul className="mt-3 space-y-2 text-xs leading-relaxed text-graphite-muted">
              <li>• Magic-byte image decoding via Pillow (rejects spoofed extensions).</li>
              <li>• Consistent OpenCV grayscale, resize (224×224), and normalization.</li>
              <li>• Single-pass inference returns probabilities &amp; GradientTape Grad-CAM.</li>
              <li>• Uploaded image bytes are discarded immediately after processing.</li>
            </ul>
          </div>
        </div>
      </div>

      {/* Show preprocessing output from most recent real analysis if available */}
      {currentAnalysis && (
        <PreprocessingPipeline data={currentAnalysis.preprocessing} />
      )}

      <DisclaimerBanner compact />
    </div>
  );
}
