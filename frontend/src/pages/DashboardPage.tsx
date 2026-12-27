import {
  Activity,
  ArrowRight,
  Brain,
  CheckCircle2,
  Clock,
  Cpu,
  History,
  ScanLine,
  Trash2,
} from 'lucide-react';
import { DisclaimerBanner } from '../components/common/DisclaimerBanner';
import { SectionHeader } from '../components/common/SectionHeader';
import { StatusBadge } from '../components/common/StatusBadge';
import { useAppContext } from '../context/AppContext';
import { CLASS_DESCRIPTIONS, CLASS_ORDER } from '../utils/constants';
import { formatPercent, formatTimestamp } from '../utils/format';

export function DashboardPage() {
  const {
    setActivePage,
    health,
    healthError,
    modelInfo,
    history,
    clearHistory,
  } = useAppContext();

  const evalMetrics = modelInfo?.evaluation ?? null;

  return (
    <div className="space-y-7">
      <SectionHeader
        title="NeuroScan AI"
        subtitle="Intelligent brain tumor classification and explainable MRI analysis powered by a custom Convolutional Neural Network and genuine Grad-CAM."
        action={
          <button
            type="button"
            onClick={() => setActivePage('analyze')}
            className="ns-btn-primary"
          >
            <ScanLine className="h-4 w-4" />
            Analyze MRI
          </button>
        }
      />

      {healthError && (
        <div className="rounded-card border border-[#E6CACA] bg-[#F5EBEB]/70 px-4 py-3 text-sm text-[#6B3A3A]">
          <strong>Backend unavailable:</strong> {healthError}. Start the FastAPI server
          on port 8000 to enable live MRI classification, Grad-CAM, and model metrics.
        </div>
      )}

      {/* Key metrics row — strictly derived from live app state */}
      <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 xl:grid-cols-4">
        <div className="ns-card p-5">
          <div className="flex items-center justify-between">
            <span className="ns-label">Local Analyses</span>
            <Activity className="h-4 w-4 text-eucalyptus" />
          </div>
          <p className="mt-3 font-display text-3xl font-semibold text-graphite">
            {history.length}
          </p>
          <p className="mt-1 text-xs text-graphite-subtle">
            Metadata only · images never persisted
          </p>
        </div>

        <div className="ns-card p-5">
          <div className="flex items-center justify-between">
            <span className="ns-label">Model Status</span>
            <Cpu className="h-4 w-4 text-eucalyptus" />
          </div>
          <div className="mt-3 flex items-center gap-2">
            {health?.model_loaded ? (
              <StatusBadge tone="sage" dot>
                Ready
              </StatusBadge>
            ) : health ? (
              <StatusBadge tone="champagne" dot>
                Not Trained
              </StatusBadge>
            ) : (
              <StatusBadge tone="danger" dot>
                Offline
              </StatusBadge>
            )}
          </div>
          <p className="mt-2 text-xs text-graphite-subtle">
            {health?.model_loaded && health.model_version
              ? `Version ${health.model_version}`
              : 'Train CNN to place .keras in saved_models/'}
          </p>
        </div>

        <div className="ns-card p-5">
          <div className="flex items-center justify-between">
            <span className="ns-label">Test Accuracy</span>
            <CheckCircle2 className="h-4 w-4 text-eucalyptus" />
          </div>
          <p className="mt-3 font-display text-3xl font-semibold text-graphite">
            {evalMetrics ? formatPercent(evalMetrics.test_accuracy, 1) : '—'}
          </p>
          <p className="mt-1 text-xs text-graphite-subtle">
            {evalMetrics
              ? `Evaluated on ${evalMetrics.total_test_samples} untouched scans`
              : 'Pending model evaluation'}
          </p>
        </div>

        <div className="ns-card p-5">
          <div className="flex items-center justify-between">
            <span className="ns-label">Target Classes</span>
            <Brain className="h-4 w-4 text-eucalyptus" />
          </div>
          <p className="mt-3 font-display text-3xl font-semibold text-graphite">4</p>
          <p className="mt-1 text-xs text-graphite-subtle">
            Input tensor: 224 × 224 × 3 RGB
          </p>
        </div>
      </div>

      {/* Main two-column section */}
      <div className="grid grid-cols-1 gap-6 lg:grid-cols-12">
        {/* Supported categories */}
        <div className="ns-card p-5 sm:p-6 lg:col-span-7">
          <div className="flex items-center justify-between">
            <div>
              <h2 className="font-display text-base font-semibold text-graphite">
                Supported MRI Categories
              </h2>
              <p className="mt-0.5 text-xs text-graphite-subtle">
                Four-class taxonomy from the Kaggle Brain Tumor MRI Dataset
              </p>
            </div>
            <button
              type="button"
              onClick={() => setActivePage('model')}
              className="ns-btn-ghost text-xs"
            >
              Architecture
              <ArrowRight className="h-3.5 w-3.5" />
            </button>
          </div>

          <div className="mt-4 grid grid-cols-1 gap-3 sm:grid-cols-2">
            {CLASS_ORDER.map((cls, index) => (
              <div
                key={cls}
                className="rounded-control border border-hairline bg-stone/50 p-4 transition-colors hover:bg-sage-soft/50"
              >
                <div className="flex items-center justify-between">
                  <span className="font-display text-sm font-semibold text-graphite">
                    {cls}
                  </span>
                  <span className="text-[11px] font-medium text-graphite-subtle">
                    0{index + 1}
                  </span>
                </div>
                <p className="mt-1 text-xs font-medium text-eucalyptus">
                  {CLASS_DESCRIPTIONS[cls].short}
                </p>
                <p className="mt-1.5 text-xs leading-relaxed text-graphite-muted">
                  {CLASS_DESCRIPTIONS[cls].detail}
                </p>
              </div>
            ))}
          </div>
        </div>

        {/* Evaluation snapshot + quick workflow */}
        <div className="flex flex-col gap-5 lg:col-span-5">
          <div className="ns-card p-5 sm:p-6">
            <h2 className="font-display text-base font-semibold text-graphite">
              Evaluation Summary
            </h2>
            <p className="mt-0.5 text-xs text-graphite-subtle">
              Untouched test split metrics (macro average)
            </p>
            {evalMetrics ? (
              <div className="mt-4 space-y-3">
                {[
                  { label: 'Precision', value: evalMetrics.macro_precision },
                  { label: 'Recall', value: evalMetrics.macro_recall },
                  { label: 'F1-Score', value: evalMetrics.macro_f1 },
                ].map((metric) => (
                  <div key={metric.label}>
                    <div className="flex items-center justify-between text-xs">
                      <span className="font-medium text-graphite">{metric.label}</span>
                      <span className="text-graphite-muted">
                        {formatPercent(metric.value, 2)}
                      </span>
                    </div>
                    <div className="mt-1.5 h-1.5 w-full overflow-hidden rounded-full bg-stone">
                      <div
                        className="h-full rounded-full bg-eucalyptus transition-all"
                        style={{ width: `${Math.min(100, metric.value * 100)}%` }}
                      />
                    </div>
                  </div>
                ))}
                <button
                  type="button"
                  onClick={() => setActivePage('model')}
                  className="ns-btn-secondary mt-3 w-full text-xs"
                >
                  Inspect Full Evaluation Report
                </button>
              </div>
            ) : (
              <div className="mt-4 rounded-control border border-hairline bg-stone/60 p-4 text-xs leading-relaxed text-graphite-muted">
                No evaluation metrics are displayed because the custom CNN has not yet
                been trained and evaluated on the untouched test dataset. Place the
                dataset in <code className="rounded bg-white px-1">dataset/</code> and
                run <code className="rounded bg-white px-1">train.py</code> and{' '}
                <code className="rounded bg-white px-1">evaluate.py</code>.
              </div>
            )}
          </div>

          <div className="ns-card-muted p-5">
            <h3 className="font-display text-sm font-semibold text-graphite">
              Analysis Workflow
            </h3>
            <ol className="mt-3 space-y-2 text-xs text-graphite-muted">
              <li className="flex items-start gap-2.5">
                <span className="mt-0.5 flex h-4 w-4 shrink-0 items-center justify-center rounded-full bg-sage text-[10px] font-semibold text-graphite">
                  1
                </span>
                Upload a JPEG or PNG brain MRI scan locally.
              </li>
              <li className="flex items-start gap-2.5">
                <span className="mt-0.5 flex h-4 w-4 shrink-0 items-center justify-center rounded-full bg-sage text-[10px] font-semibold text-graphite">
                  2
                </span>
                Inspect real OpenCV grayscale, resize, and normalization stages.
              </li>
              <li className="flex items-start gap-2.5">
                <span className="mt-0.5 flex h-4 w-4 shrink-0 items-center justify-center rounded-full bg-sage text-[10px] font-semibold text-graphite">
                  3
                </span>
                Review 4-class CNN probabilities, Grad-CAM maps, and export PDF.
              </li>
            </ol>
          </div>
        </div>
      </div>

      {/* Recent analysis history */}
      <div className="ns-card p-5 sm:p-6">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div className="flex items-center gap-2.5">
            <History className="h-4 w-4 text-eucalyptus" />
            <div>
              <h2 className="font-display text-base font-semibold text-graphite">
                Recent Analysis History
              </h2>
              <p className="text-xs text-graphite-subtle">
                Stored locally in browser storage (metadata only, no MRI images)
              </p>
            </div>
          </div>
          {history.length > 0 && (
            <button
              type="button"
              onClick={clearHistory}
              className="ns-btn-ghost text-xs text-[#6B3A3A] hover:bg-[#F5EBEB]"
            >
              <Trash2 className="h-3.5 w-3.5" />
              Clear History
            </button>
          )}
        </div>

        {history.length === 0 ? (
          <div className="mt-4 flex items-center justify-between rounded-control border border-hairline bg-stone/50 px-4 py-6 text-sm text-graphite-muted">
            <div className="flex items-center gap-3">
              <Clock className="h-4 w-4 text-graphite-subtle" />
              <span>No analyses recorded in this browser yet.</span>
            </div>
            <button
              type="button"
              onClick={() => setActivePage('analyze')}
              className="ns-btn-secondary px-3 py-1.5 text-xs"
            >
              Run First Analysis
            </button>
          </div>
        ) : (
          <div className="mt-4 overflow-x-auto">
            <table className="w-full min-w-[580px] text-left text-sm">
              <thead>
                <tr className="border-b border-hairline text-[11px] uppercase tracking-wider text-graphite-subtle">
                  <th className="pb-2.5 font-medium">Timestamp</th>
                  <th className="pb-2.5 font-medium">Filename</th>
                  <th className="pb-2.5 font-medium">Prediction</th>
                  <th className="pb-2.5 font-medium">Confidence</th>
                  <th className="pb-2.5 font-medium">Model</th>
                  <th className="pb-2.5 text-right font-medium">Runtime</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-hairline">
                {history.slice(0, 10).map((item) => (
                  <tr key={item.analysis_id} className="text-xs text-graphite">
                    <td className="py-3 text-graphite-muted">
                      {formatTimestamp(item.timestamp)}
                    </td>
                    <td className="max-w-[200px] truncate py-3 font-medium">
                      {item.filename}
                    </td>
                    <td className="py-3">
                      <StatusBadge
                        tone={item.predicted_class === 'No Tumor' ? 'sage' : 'champagne'}
                      >
                        {item.predicted_class}
                      </StatusBadge>
                    </td>
                    <td className="py-3 font-medium">
                      {formatPercent(item.confidence, 1)}
                    </td>
                    <td className="py-3 text-graphite-subtle">{item.model_version}</td>
                    <td className="py-3 text-right text-graphite-subtle">
                      {Math.round(item.processing_time_ms)} ms
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </div>

      <DisclaimerBanner />
    </div>
  );
}
