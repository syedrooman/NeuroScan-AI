import { useState } from 'react';
import {
  Clock,
  Download,
  FileBarChart2,
  Loader2,
  ScanLine,
} from 'lucide-react';
import { PreprocessingPipeline } from '../components/analysis/PreprocessingPipeline';
import { ProbabilityChart } from '../components/charts/ProbabilityChart';
import { DisclaimerBanner } from '../components/common/DisclaimerBanner';
import { EmptyState } from '../components/common/EmptyState';
import { SectionHeader } from '../components/common/SectionHeader';
import { StatusBadge } from '../components/common/StatusBadge';
import { GradCAMViewer } from '../components/results/GradCAMViewer';
import { useAppContext } from '../context/AppContext';
import { downloadPdfReport } from '../services/api';
import { CLASS_DESCRIPTIONS, CLASS_ORDER } from '../utils/constants';
import {
  downloadBlob,
  formatBytes,
  formatDurationMs,
  formatPercent,
  formatTimestamp,
} from '../utils/format';

export function ResultsPage() {
  const { currentAnalysis, setActivePage } = useAppContext();
  const [downloading, setDownloading] = useState(false);
  const [reportError, setReportError] = useState<string | null>(null);

  if (!currentAnalysis) {
    return (
      <div className="space-y-6">
        <SectionHeader
          title="Results Viewer"
          subtitle="Classification probabilities, preprocessing verification, and Grad-CAM explainability maps appear here after an MRI scan is analyzed."
        />
        <EmptyState
          icon={FileBarChart2}
          title="No Analysis Result Yet"
          description="Upload and analyze a brain MRI scan using the local custom CNN to inspect four-class probabilities, preprocessing stages, and GradientTape Grad-CAM visualizations."
          action={
            <button
              type="button"
              onClick={() => setActivePage('analyze')}
              className="ns-btn-primary"
            >
              <ScanLine className="h-4 w-4" />
              Go to MRI Analysis
            </button>
          }
        />
      </div>
    );
  }

  const handleDownloadPdf = async () => {
    setReportError(null);
    setDownloading(true);
    try {
      const blob = await downloadPdfReport(currentAnalysis);
      const safeName = currentAnalysis.analysis_id.slice(0, 8);
      downloadBlob(blob, `NeuroScan-AI-Report-${safeName}.pdf`);
    } catch (err) {
      setReportError(
        err instanceof Error ? err.message : 'Unable to generate PDF report.'
      );
    } finally {
      setDownloading(false);
    }
  };

  const isNoTumor = currentAnalysis.predicted_class === 'No Tumor';

  return (
    <div className="space-y-6">
      <SectionHeader
        title="Analysis Results"
        subtitle={`Completed ${formatTimestamp(currentAnalysis.timestamp)} · ${currentAnalysis.filename}`}
        action={
          <div className="flex flex-wrap items-center gap-2">
            <button
              type="button"
              onClick={() => setActivePage('analyze')}
              className="ns-btn-secondary text-xs"
            >
              <ScanLine className="h-3.5 w-3.5" />
              New Analysis
            </button>
            <button
              type="button"
              onClick={handleDownloadPdf}
              disabled={downloading}
              className="ns-btn-primary text-xs"
            >
              {downloading ? (
                <>
                  <Loader2 className="h-3.5 w-3.5 animate-spin" />
                  Generating PDF…
                </>
              ) : (
                <>
                  <Download className="h-3.5 w-3.5" />
                  Download PDF Report
                </>
              )}
            </button>
          </div>
        }
      />

      {reportError && (
        <div className="rounded-control border border-[#E6CACA] bg-[#F5EBEB] px-4 py-2.5 text-xs text-[#6B3A3A]">
          {reportError}
        </div>
      )}

      {/* Primary prediction summary */}
      <div className="grid grid-cols-1 gap-6 lg:grid-cols-12">
        <div className="ns-card flex flex-col justify-between p-6 lg:col-span-5">
          <div>
            <div className="flex items-center justify-between">
              <span className="ns-label">Predicted Classification</span>
              <StatusBadge tone={isNoTumor ? 'sage' : 'champagne'} dot>
                {isNoTumor ? 'No Lesion Pattern' : 'Tumor Category'}
              </StatusBadge>
            </div>
            <h2 className="mt-3 font-display text-3xl font-semibold tracking-tight text-graphite">
              {currentAnalysis.predicted_class}
            </h2>
            <p className="mt-1 text-sm text-eucalyptus font-medium">
              Confidence: {formatPercent(currentAnalysis.confidence, 2)}
            </p>
            <div className="mt-3 h-2 w-full overflow-hidden rounded-full bg-stone">
              <div
                className="h-full rounded-full bg-eucalyptus transition-all"
                style={{
                  width: `${Math.min(100, currentAnalysis.confidence * 100)}%`,
                }}
              />
            </div>

            <div className="mt-5 rounded-control border border-hairline bg-stone/60 p-3.5">
              <p className="text-[11px] font-medium uppercase tracking-wider text-graphite-subtle">
                Educational Interpretation
              </p>
              <p className="mt-1.5 text-xs leading-relaxed text-graphite-muted">
                {currentAnalysis.interpretation ||
                  CLASS_DESCRIPTIONS[currentAnalysis.predicted_class]?.educationalNote}
              </p>
            </div>
          </div>

          <dl className="mt-5 grid grid-cols-2 gap-3 border-t border-hairline pt-4 text-xs">
            <div>
              <dt className="text-graphite-subtle">Model Version</dt>
              <dd className="mt-0.5 font-medium text-graphite">
                {currentAnalysis.model_version}
              </dd>
            </div>
            <div>
              <dt className="text-graphite-subtle">Inference Time</dt>
              <dd className="mt-0.5 flex items-center gap-1 font-medium text-graphite">
                <Clock className="h-3 w-3 text-eucalyptus" />
                {formatDurationMs(currentAnalysis.processing_time_ms)}
              </dd>
            </div>
            <div>
              <dt className="text-graphite-subtle">Original Size</dt>
              <dd className="mt-0.5 font-medium text-graphite">
                {currentAnalysis.preprocessing.original_dimensions[0]} ×{' '}
                {currentAnalysis.preprocessing.original_dimensions[1]} px
              </dd>
            </div>
            <div>
              <dt className="text-graphite-subtle">File Size</dt>
              <dd className="mt-0.5 font-medium text-graphite">
                {formatBytes(currentAnalysis.file_size_bytes)}
              </dd>
            </div>
          </dl>
        </div>

        {/* Probability distribution */}
        <div className="ns-card p-6 lg:col-span-7">
          <div className="flex items-center justify-between">
            <div>
              <h2 className="font-display text-base font-semibold text-graphite">
                Class Probability Distribution
              </h2>
              <p className="mt-0.5 text-xs text-graphite-subtle">
                Softmax outputs across all four classification categories
              </p>
            </div>
            <span className="text-[11px] text-graphite-subtle">Sum ≈ 100.0%</span>
          </div>

          <div className="mt-4">
            <ProbabilityChart
              probabilities={currentAnalysis.probabilities}
              predictedClass={currentAnalysis.predicted_class}
            />
          </div>

          <div className="mt-4 grid grid-cols-2 gap-2.5 sm:grid-cols-4">
            {CLASS_ORDER.map((label) => {
              const prob = currentAnalysis.probabilities[label] ?? 0;
              const isPred = label === currentAnalysis.predicted_class;
              return (
                <div
                  key={label}
                  className={`rounded-control border p-2.5 ${
                    isPred
                      ? 'border-eucalyptus/40 bg-sage-soft/70'
                      : 'border-hairline bg-stone/40'
                  }`}
                >
                  <p className="text-[11px] text-graphite-subtle">{label}</p>
                  <p className="mt-0.5 font-display text-sm font-semibold text-graphite">
                    {formatPercent(prob, 2)}
                  </p>
                </div>
              );
            })}
          </div>
        </div>
      </div>

      {/* Grad-CAM Visualization */}
      <GradCAMViewer
        originalBase64={currentAnalysis.preprocessing.original_base64}
        gradcam={currentAnalysis.gradcam}
      />

      {/* Preprocessing Stages */}
      <PreprocessingPipeline data={currentAnalysis.preprocessing} />

      <DisclaimerBanner />
    </div>
  );
}
