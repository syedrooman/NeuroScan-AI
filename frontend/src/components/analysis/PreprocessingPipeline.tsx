import { Layers } from 'lucide-react';
import type { PreprocessingStages } from '../../types';

export function PreprocessingPipeline({ data }: { data: PreprocessingStages }) {
  const steps = [
    {
      step: '01',
      title: 'Original MRI',
      meta: `${data.original_dimensions[0]} × ${data.original_dimensions[1]} px`,
      caption: 'Uploaded source scan preserved for visual comparison.',
      src: `data:image/png;base64,${data.original_base64}`,
    },
    {
      step: '02',
      title: 'Grayscale',
      meta: 'Single luminance channel',
      caption: 'Converted via OpenCV BGR-to-Gray to standardize intensity.',
      src: `data:image/png;base64,${data.grayscale_base64}`,
    },
    {
      step: '03',
      title: 'Resized',
      meta: `${data.input_shape[0]} × ${data.input_shape[1]} px`,
      caption: 'Spatial resampling matching CNN input tensor dimensions.',
      src: `data:image/png;base64,${data.resized_base64}`,
    },
    {
      step: '04',
      title: 'Normalized',
      meta: `[${data.pixel_min.toFixed(2)}, ${data.pixel_max.toFixed(2)}]`,
      caption: data.normalization_method,
      src: `data:image/png;base64,${data.normalized_base64}`,
    },
  ];

  return (
    <div className="ns-card p-5 sm:p-6">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div className="flex items-center gap-2.5">
          <div className="flex h-8 w-8 items-center justify-center rounded-lg bg-sage/70 text-graphite">
            <Layers className="h-4 w-4" />
          </div>
          <div>
            <h2 className="font-display text-base font-semibold text-graphite">
              Preprocessing Pipeline
            </h2>
            <p className="text-xs text-graphite-subtle">
              Actual OpenCV &amp; NumPy stages identical to training input
            </p>
          </div>
        </div>
        <div className="text-right text-xs text-graphite-subtle">
          <span>μ = {data.pixel_mean.toFixed(3)}</span>
          <span className="mx-2">·</span>
          <span>σ = {data.pixel_std.toFixed(3)}</span>
        </div>
      </div>

      <div className="mt-5 grid grid-cols-1 gap-4 sm:grid-cols-2 xl:grid-cols-4">
        {steps.map((s) => (
          <div
            key={s.step}
            className="flex flex-col overflow-hidden rounded-control border border-hairline bg-stone/50"
          >
            <div className="relative aspect-square w-full bg-[#111513]">
              <img
                src={s.src}
                alt={s.title}
                className="h-full w-full object-contain"
              />
              <span className="absolute left-2.5 top-2.5 rounded bg-graphite/80 px-2 py-0.5 text-[10px] font-medium tracking-wider text-porcelain">
                STEP {s.step}
              </span>
            </div>
            <div className="flex-1 p-3">
              <div className="flex items-baseline justify-between gap-2">
                <h3 className="font-display text-sm font-semibold text-graphite">
                  {s.title}
                </h3>
                <span className="text-[11px] font-medium text-eucalyptus">
                  {s.meta}
                </span>
              </div>
              <p className="mt-1 text-xs leading-relaxed text-graphite-muted">
                {s.caption}
              </p>
            </div>
          </div>
        ))}
      </div>
    </div>
  );
}
