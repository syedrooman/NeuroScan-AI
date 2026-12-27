import { Cpu, Database, Layers, Loader2 } from 'lucide-react';
import { ConfusionMatrixGrid } from '../components/charts/ConfusionMatrixGrid';
import { TrainingCurvesChart } from '../components/charts/TrainingCurvesChart';
import { DisclaimerBanner } from '../components/common/DisclaimerBanner';
import { SectionHeader } from '../components/common/SectionHeader';
import { StatusBadge } from '../components/common/StatusBadge';
import { useAppContext } from '../context/AppContext';
import { formatPercent } from '../utils/format';

export function ModelInfoPage() {
  const { modelInfo, modelInfoLoading } = useAppContext();

  if (modelInfoLoading) {
    return (
      <div className="flex min-h-[300px] items-center justify-center">
        <div className="flex items-center gap-2.5 text-sm text-graphite-muted">
          <Loader2 className="h-4 w-4 animate-spin text-eucalyptus" />
          Loading model specification and evaluation artifacts…
        </div>
      </div>
    );
  }

  if (!modelInfo) {
    return (
      <div className="space-y-6">
        <SectionHeader
          title="Model & Evaluation"
          subtitle="Architecture specifications, training configuration, and untouched test-set metrics."
        />
        <div className="ns-card p-8 text-center text-sm text-graphite-muted">
          Unable to retrieve model metadata from the FastAPI backend. Ensure the backend
          server is running on port 8000.
        </div>
      </div>
    );
  }

  const evalData = modelInfo.evaluation;
  const ds = modelInfo.dataset_summary;

  return (
    <div className="space-y-6">
      <SectionHeader
        title="Model & Evaluation"
        subtitle="Custom lightweight Convolutional Neural Network built from scratch with TensorFlow/Keras (no pretrained external backbones)."
        action={
          <StatusBadge tone={modelInfo.model_loaded ? 'sage' : 'champagne'} dot>
            {modelInfo.model_loaded ? 'Model Loaded' : 'Not Yet Trained'}
          </StatusBadge>
        }
      />

      {/* Core specification cards */}
      <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 xl:grid-cols-4">
        <div className="ns-card p-5">
          <span className="ns-label">Model Version</span>
          <p className="mt-2 font-display text-xl font-semibold text-graphite">
            {modelInfo.model_version}
          </p>
          <p className="mt-1 text-xs text-graphite-subtle">{modelInfo.model_name}</p>
        </div>

        <div className="ns-card p-5">
          <span className="ns-label">Input Dimensions</span>
          <p className="mt-2 font-display text-xl font-semibold text-graphite">
            {modelInfo.input_shape.join(' × ')}
          </p>
          <p className="mt-1 text-xs text-graphite-subtle">
            {modelInfo.num_classes} softmax output classes
          </p>
        </div>

        <div className="ns-card p-5">
          <span className="ns-label">Parameters</span>
          <p className="mt-2 font-display text-xl font-semibold text-graphite">
            {modelInfo.total_parameters !== null
              ? modelInfo.total_parameters.toLocaleString()
              : '—'}
          </p>
          <p className="mt-1 text-xs text-graphite-subtle">
            {modelInfo.trainable_parameters !== null
              ? `${modelInfo.trainable_parameters.toLocaleString()} trainable`
              : 'Available after model build'}
          </p>
        </div>

        <div className="ns-card p-5">
          <span className="ns-label">Grad-CAM Target</span>
          <p className="mt-2 font-display text-xl font-semibold text-graphite">
            {modelInfo.gradcam_layer || 'conv4'}
          </p>
          <p className="mt-1 text-xs text-graphite-subtle">
            Final spatial convolutional layer
          </p>
        </div>
      </div>

      {/* Evaluation Metrics */}
      {evalData ? (
        <div className="space-y-5">
          <div className="grid grid-cols-2 gap-4 lg:grid-cols-5">
            {[
              { label: 'Test Accuracy', value: formatPercent(evalData.test_accuracy, 2) },
              { label: 'Macro Precision', value: formatPercent(evalData.macro_precision, 2) },
              { label: 'Macro Recall', value: formatPercent(evalData.macro_recall, 2) },
              { label: 'Macro F1-Score', value: formatPercent(evalData.macro_f1, 2) },
              { label: 'Test Loss', value: evalData.test_loss.toFixed(4) },
            ].map((item) => (
              <div key={item.label} className="ns-card p-4">
                <p className="ns-label">{item.label}</p>
                <p className="mt-2 font-display text-2xl font-semibold text-graphite">
                  {item.value}
                </p>
              </div>
            ))}
          </div>

          {evalData.training_history.length > 0 && (
            <TrainingCurvesChart history={evalData.training_history} />
          )}

          <div className="grid grid-cols-1 gap-6 lg:grid-cols-12">
            <div className="ns-card p-5 sm:p-6 lg:col-span-7">
              <h2 className="font-display text-base font-semibold text-graphite">
                Confusion Matrix (Test Set)
              </h2>
              <p className="mt-0.5 text-xs text-graphite-subtle">
                {evalData.total_test_samples} untouched evaluation images
              </p>
              <div className="mt-4">
                <ConfusionMatrixGrid
                  matrix={evalData.confusion_matrix}
                  classNames={evalData.class_names}
                />
              </div>
            </div>

            <div className="ns-card p-5 sm:p-6 lg:col-span-5">
              <h2 className="font-display text-base font-semibold text-graphite">
                Per-Class Report
              </h2>
              <p className="mt-0.5 text-xs text-graphite-subtle">
                Precision, recall, F1-score, and support
              </p>
              <div className="mt-4 overflow-x-auto">
                <table className="w-full text-left text-xs">
                  <thead>
                    <tr className="border-b border-hairline text-[11px] uppercase tracking-wider text-graphite-subtle">
                      <th className="pb-2 font-medium">Class</th>
                      <th className="pb-2 font-medium">Prec.</th>
                      <th className="pb-2 font-medium">Recall</th>
                      <th className="pb-2 font-medium">F1</th>
                      <th className="pb-2 text-right font-medium">N</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-hairline">
                    {evalData.class_names.map((cls) => {
                      const row = evalData.per_class[cls];
                      if (!row) return null;
                      return (
                        <tr key={cls} className="text-graphite">
                          <td className="py-2.5 font-medium">{cls}</td>
                          <td className="py-2.5">{formatPercent(row.precision, 1)}</td>
                          <td className="py-2.5">{formatPercent(row.recall, 1)}</td>
                          <td className="py-2.5 font-medium">
                            {formatPercent(row.f1_score, 1)}
                          </td>
                          <td className="py-2.5 text-right text-graphite-subtle">
                            {row.support}
                          </td>
                        </tr>
                      );
                    })}
                  </tbody>
                </table>
              </div>
            </div>
          </div>
        </div>
      ) : (
        <div className="ns-card border-dashed border-champagne/60 bg-champagne-soft/40 p-6">
          <h2 className="font-display text-base font-semibold text-graphite">
            Evaluation Metrics Pending
          </h2>
          <p className="mt-1.5 max-w-3xl text-xs leading-relaxed text-graphite-muted">
            Per NeuroScan AI scientific integrity rules, accuracy, precision, recall,
            F1-score, confusion matrix, and training curves are hidden until the model is
            actually trained and evaluated on the untouched Kaggle testing dataset.
          </p>
        </div>
      )}

      {/* Architecture table & training config */}
      <div className="grid grid-cols-1 gap-6 lg:grid-cols-12">
        <div className="ns-card p-5 sm:p-6 lg:col-span-7">
          <div className="flex items-center gap-2.5">
            <Layers className="h-4 w-4 text-eucalyptus" />
            <div>
              <h2 className="font-display text-base font-semibold text-graphite">
                CNN Architecture
              </h2>
              <p className="text-xs text-graphite-subtle">
                {modelInfo.architecture_summary}
              </p>
            </div>
          </div>
          <div className="mt-4 max-h-[380px] overflow-auto">
            <table className="w-full text-left text-xs">
              <thead className="sticky top-0 bg-white">
                <tr className="border-b border-hairline text-[11px] uppercase tracking-wider text-graphite-subtle">
                  <th className="pb-2 font-medium">Layer</th>
                  <th className="pb-2 font-medium">Type</th>
                  <th className="pb-2 font-medium">Output Shape</th>
                  <th className="pb-2 text-right font-medium">Params</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-hairline">
                {modelInfo.layers.map((layer) => (
                  <tr key={layer.name} className="text-graphite">
                    <td className="py-2 font-mono text-[11px] text-eucalyptus-dark">
                      {layer.name}
                    </td>
                    <td className="py-2">{layer.type}</td>
                    <td className="py-2 font-mono text-[11px] text-graphite-muted">
                      {layer.output_shape}
                    </td>
                    <td className="py-2 text-right text-graphite-subtle">
                      {layer.params.toLocaleString()}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>

        <div className="flex flex-col gap-5 lg:col-span-5">
          <div className="ns-card p-5 sm:p-6">
            <div className="flex items-center gap-2.5">
              <Cpu className="h-4 w-4 text-eucalyptus" />
              <h2 className="font-display text-base font-semibold text-graphite">
                Training Configuration
              </h2>
            </div>
            <dl className="mt-4 divide-y divide-hairline text-xs">
              {Object.entries(modelInfo.training_config).map(([key, value]) => (
                <div key={key} className="flex justify-between py-2">
                  <dt className="text-graphite-subtle">{key}</dt>
                  <dd className="font-medium text-graphite">{String(value)}</dd>
                </div>
              ))}
            </dl>
          </div>

          <div className="ns-card p-5 sm:p-6">
            <div className="flex items-center gap-2.5">
              <Database className="h-4 w-4 text-eucalyptus" />
              <h2 className="font-display text-base font-semibold text-graphite">
                Dataset Summary
              </h2>
            </div>
            {ds.present ? (
              <dl className="mt-4 space-y-2 text-xs">
                <div className="flex justify-between">
                  <dt className="text-graphite-subtle">Total Images</dt>
                  <dd className="font-medium text-graphite">
                    {ds.total_images.toLocaleString()}
                  </dd>
                </div>
                <div className="flex justify-between">
                  <dt className="text-graphite-subtle">Corrupted / Duplicates</dt>
                  <dd className="font-medium text-graphite">
                    {ds.corrupted_count} / {ds.duplicate_count}
                  </dd>
                </div>
                <div className="flex justify-between">
                  <dt className="text-graphite-subtle">Train–Test Overlap</dt>
                  <dd className="font-medium text-graphite">
                    {ds.train_test_overlap_count}
                  </dd>
                </div>
              </dl>
            ) : (
              <p className="mt-3 text-xs leading-relaxed text-graphite-muted">
                Dataset has not been placed in <code className="rounded bg-stone px-1">dataset/Training/</code> and{' '}
                <code className="rounded bg-stone px-1">dataset/Testing/</code> yet.
                Download the Kaggle Brain Tumor MRI Dataset manually and run{' '}
                <code className="rounded bg-stone px-1">python -m training.dataset</code>.
              </p>
            )}
          </div>
        </div>
      </div>

      <DisclaimerBanner compact />
    </div>
  );
}
