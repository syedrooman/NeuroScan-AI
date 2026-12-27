import { Menu, RefreshCw } from 'lucide-react';
import { useAppContext } from '../../context/AppContext';
import type { PageId } from '../../types';
import { StatusBadge } from '../common/StatusBadge';

const PAGE_LABELS: Record<PageId, string> = {
  dashboard: 'Research Overview',
  analyze: 'MRI Analysis Workbench',
  results: 'Classification & Grad-CAM Results',
  model: 'Model Architecture & Evaluation',
  about: 'Project Documentation',
};

export function Topbar({ onOpenMobile }: { onOpenMobile: () => void }) {
  const { activePage, health, healthLoading, refreshHealth, refreshModelInfo } =
    useAppContext();

  const handleRefresh = () => {
    void refreshHealth();
    void refreshModelInfo();
  };

  return (
    <header className="sticky top-0 z-30 flex h-16 items-center justify-between border-b border-hairline bg-porcelain/90 px-4 backdrop-blur-sm sm:px-6 lg:px-8">
      <div className="flex items-center gap-3">
        <button
          type="button"
          onClick={onOpenMobile}
          className="rounded-control border border-hairline bg-white p-2 text-graphite-muted hover:bg-stone lg:hidden"
          aria-label="Open navigation menu"
        >
          <Menu className="h-4 w-4" />
        </button>
        <div>
          <p className="text-[11px] font-medium uppercase tracking-wider text-graphite-subtle">
            NeuroScan AI
          </p>
          <p className="font-display text-sm font-semibold text-graphite">
            {PAGE_LABELS[activePage]}
          </p>
        </div>
      </div>

      <div className="flex items-center gap-2.5">
        {healthLoading ? (
          <StatusBadge tone="neutral" dot>
            Checking backend…
          </StatusBadge>
        ) : health?.model_loaded ? (
          <StatusBadge tone="sage" dot>
            Model Ready
          </StatusBadge>
        ) : health ? (
          <StatusBadge tone="champagne" dot>
            Awaiting Trained Model
          </StatusBadge>
        ) : (
          <StatusBadge tone="danger" dot>
            Backend Disconnected
          </StatusBadge>
        )}

        <button
          type="button"
          onClick={handleRefresh}
          className="ns-btn-secondary px-2.5 py-1.5 text-xs"
          title="Refresh backend and model status"
          disabled={healthLoading}
        >
          <RefreshCw className={`h-3.5 w-3.5 ${healthLoading ? 'animate-spin' : ''}`} />
          <span className="hidden sm:inline">Refresh</span>
        </button>
      </div>
    </header>
  );
}
