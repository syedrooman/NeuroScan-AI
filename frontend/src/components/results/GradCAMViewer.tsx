import { useState } from 'react';
import { Eye, Flame, Layers2 } from 'lucide-react';
import type { GradCAMOutput } from '../../types';
import { StatusBadge } from '../common/StatusBadge';

type ViewMode = 'overlay' | 'heatmap' | 'original' | 'compare';

interface GradCAMViewerProps {
  originalBase64: string;
  gradcam: GradCAMOutput;
}

export function GradCAMViewer({ originalBase64, gradcam }: GradCAMViewerProps) {
  const [mode, setMode] = useState<ViewMode>('overlay');

  const modes: { id: ViewMode; label: string; icon: typeof Eye }[] = [
    { id: 'compare', label: 'Side by Side', icon: Layers2 },
    { id: 'overlay', label: 'Overlay', icon: Flame },
    { id: 'heatmap', label: 'Heatmap', icon: Flame },
    { id: 'original', label: 'Original', icon: Eye },
  ];

  const originalSrc = `data:image/png;base64,${originalBase64}`;
  const heatmapSrc = gradcam.heatmap_base64
    ? `data:image/png;base64,${gradcam.heatmap_base64}`
    : null;
  const overlaySrc = gradcam.overlay_base64
    ? `data:image/png;base64,${gradcam.overlay_base64}`
    : null;

  return (
    <div className="ns-card p-5 sm:p-6">
      <div className="flex flex-col gap-3 sm:flex-row sm:items-center sm:justify-between">
        <div>
          <div className="flex items-center gap-2">
            <h2 className="font-display text-base font-semibold text-graphite">
              Grad-CAM Explainability
            </h2>
            {gradcam.available ? (
              <StatusBadge tone="sage">GradientTape Verified</StatusBadge>
            ) : (
              <StatusBadge tone="champagne">Unavailable</StatusBadge>
            )}
          </div>
          <p className="mt-0.5 text-xs text-graphite-subtle">
            {gradcam.target_layer
              ? `Final conv layer: ${gradcam.target_layer} · Colormap: ${gradcam.colormap}`
              : 'Gradient-weighted class activation mapping'}
          </p>
        </div>

        {gradcam.available && (
          <div className="inline-flex flex-wrap gap-1 rounded-control border border-hairline bg-stone p-1">
            {modes.map((m) => (
              <button
                key={m.id}
                type="button"
                onClick={() => setMode(m.id)}
                className={`rounded-md px-2.5 py-1.5 text-xs font-medium transition-colors ${
                  mode === m.id
                    ? 'bg-white text-graphite shadow-subtle'
                    : 'text-graphite-muted hover:text-graphite'
                }`}
              >
                {m.label}
              </button>
            ))}
          </div>
        )}
      </div>

      {!gradcam.available ? (
        <div className="mt-5 rounded-control border border-hairline bg-stone/60 p-6 text-center text-sm text-graphite-muted">
          {gradcam.error || 'Grad-CAM visualization could not be generated for this request.'}
        </div>
      ) : (
        <>
          <div className="mt-5">
            {mode === 'compare' ? (
              <div className="grid grid-cols-1 gap-4 md:grid-cols-3">
                <div className="overflow-hidden rounded-control border border-hairline bg-[#111513]">
                  <div className="aspect-square w-full">
                    <img
                      src={originalSrc}
                      alt="Original MRI scan"
                      className="h-full w-full object-contain"
                    />
                  </div>
                  <div className="border-t border-hairline bg-stone px-3 py-2 text-xs font-medium text-graphite">
                    Original MRI
                  </div>
                </div>
                <div className="overflow-hidden rounded-control border border-hairline bg-[#111513]">
                  <div className="aspect-square w-full">
                    {heatmapSrc && (
                      <img
                        src={heatmapSrc}
                        alt="Raw Grad-CAM heatmap"
                        className="h-full w-full object-contain"
                      />
                    )}
                  </div>
                  <div className="border-t border-hairline bg-stone px-3 py-2 text-xs font-medium text-graphite">
                    Raw Grad-CAM Heatmap
                  </div>
                </div>
                <div className="overflow-hidden rounded-control border border-hairline bg-[#111513]">
                  <div className="aspect-square w-full">
                    {overlaySrc && (
                      <img
                        src={overlaySrc}
                        alt="Grad-CAM overlay on MRI"
                        className="h-full w-full object-contain"
                      />
                    )}
                  </div>
                  <div className="border-t border-hairline bg-stone px-3 py-2 text-xs font-medium text-graphite">
                    Overlay ({gradcam.target_class})
                  </div>
                </div>
              </div>
            ) : (
              <div className="mx-auto max-w-md overflow-hidden rounded-control border border-hairline bg-[#111513]">
                <div className="aspect-square w-full">
                  <img
                    src={
                      mode === 'original'
                        ? originalSrc
                        : mode === 'heatmap'
                        ? heatmapSrc || originalSrc
                        : overlaySrc || originalSrc
                    }
                    alt={`Grad-CAM ${mode} view`}
                    className="h-full w-full object-contain"
                  />
                </div>
                <div className="flex items-center justify-between border-t border-hairline bg-stone px-3.5 py-2 text-xs text-graphite">
                  <span className="font-medium">
                    {mode === 'original'
                      ? 'Original MRI'
                      : mode === 'heatmap'
                      ? 'Raw Grad-CAM Activation Map'
                      : 'Grad-CAM Overlay'}
                  </span>
                  <span className="text-graphite-subtle">
                    Class: {gradcam.target_class}
                  </span>
                </div>
              </div>
            )}
          </div>

          {/* Scientific heatmap legend (Jet colormap) */}
          <div className="mt-5 rounded-control border border-hairline bg-stone/60 p-3.5">
            <div className="flex items-center justify-between text-[11px] font-medium text-graphite-muted">
              <span>Low activation (0.0)</span>
              <span className="text-graphite">Relative Gradient-Weighted Influence</span>
              <span>High activation (1.0)</span>
            </div>
            <div
              className="mt-2 h-2.5 w-full rounded-full border border-hairline/80"
              style={{
                background:
                  'linear-gradient(90deg, #00007F 0%, #0000FF 15%, #00FFFF 40%, #FFFF00 68%, #FF0000 90%, #7F0000 100%)',
              }}
              aria-label="JET scientific colormap scale from low blue to high red"
            />
            <p className="mt-2.5 text-xs leading-relaxed text-graphite-muted">
              {gradcam.explanation}
            </p>
          </div>
        </>
      )}
    </div>
  );
}
