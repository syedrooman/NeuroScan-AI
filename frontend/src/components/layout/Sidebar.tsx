import {
  Activity,
  BookOpen,
  Cpu,
  FileBarChart2,
  LayoutDashboard,
  ScanLine,
  X,
} from 'lucide-react';
import { useAppContext } from '../../context/AppContext';
import type { PageId } from '../../types';

const NAV_ITEMS: { id: PageId; label: string; icon: typeof LayoutDashboard }[] = [
  { id: 'dashboard', label: 'Overview', icon: LayoutDashboard },
  { id: 'analyze', label: 'MRI Analysis', icon: ScanLine },
  { id: 'results', label: 'Results Viewer', icon: FileBarChart2 },
  { id: 'model', label: 'Model & Metrics', icon: Cpu },
  { id: 'about', label: 'About Project', icon: BookOpen },
];

interface SidebarProps {
  mobileOpen: boolean;
  onCloseMobile: () => void;
}

export function Sidebar({ mobileOpen, onCloseMobile }: SidebarProps) {
  const { activePage, setActivePage, health, currentAnalysis } = useAppContext();

  const handleSelect = (page: PageId) => {
    setActivePage(page);
    onCloseMobile();
  };

  const navContent = (
    <div className="flex h-full flex-col bg-stone/70">
      {/* Brand */}
      <div className="flex h-16 items-center justify-between border-b border-hairline px-5">
        <button
          type="button"
          onClick={() => handleSelect('dashboard')}
          className="flex items-center gap-3 text-left"
        >
          <div className="flex h-8 w-8 items-center justify-center rounded-lg bg-graphite text-porcelain">
            <Activity className="h-4 w-4 text-champagne" strokeWidth={2} />
          </div>
          <div>
            <p className="font-display text-[15px] font-semibold leading-none text-graphite">
              NeuroScan AI
            </p>
            <p className="mt-1 text-[11px] leading-none text-graphite-subtle">
              MRI Research Platform
            </p>
          </div>
        </button>
        <button
          type="button"
          onClick={onCloseMobile}
          className="rounded-md p-1 text-graphite-muted hover:bg-sage/60 lg:hidden"
          aria-label="Close navigation"
        >
          <X className="h-4 w-4" />
        </button>
      </div>

      {/* Navigation */}
      <nav className="flex-1 space-y-1 px-3 py-5" aria-label="Primary">
        <p className="ns-label px-3 pb-2">Workspace</p>
        {NAV_ITEMS.map((item) => {
          const Icon = item.icon;
          const isActive = activePage === item.id;
          const showDot = item.id === 'results' && currentAnalysis !== null;
          return (
            <button
              key={item.id}
              type="button"
              onClick={() => handleSelect(item.id)}
              className={`flex w-full items-center justify-between rounded-control px-3 py-2.5 text-sm font-medium transition-colors duration-150 ${
                isActive
                  ? 'bg-eucalyptus text-white shadow-subtle'
                  : 'text-graphite-muted hover:bg-sage/60 hover:text-graphite'
              }`}
              aria-current={isActive ? 'page' : undefined}
            >
              <span className="flex items-center gap-2.5">
                <Icon className="h-4 w-4 shrink-0" strokeWidth={1.8} />
                {item.label}
              </span>
              {showDot && (
                <span
                  className={`h-1.5 w-1.5 rounded-full ${
                    isActive ? 'bg-champagne' : 'bg-eucalyptus'
                  }`}
                />
              )}
            </button>
          );
        })}
      </nav>

      {/* Bottom local status summary */}
      <div className="border-t border-hairline p-4">
        <div className="rounded-control border border-hairline bg-white/80 p-3">
          <div className="flex items-center justify-between">
            <span className="text-[11px] font-medium uppercase tracking-wider text-graphite-subtle">
              Inference Mode
            </span>
            <span
              className={`h-2 w-2 rounded-full ${
                health?.model_loaded
                  ? 'bg-eucalyptus'
                  : health
                  ? 'bg-champagne'
                  : 'bg-[#9E5656]'
              }`}
            />
          </div>
          <p className="mt-1.5 text-xs font-medium text-graphite">
            {health?.model_loaded
              ? 'Local CNN Ready'
              : health
              ? 'Model Not Loaded'
              : 'Backend Offline'}
          </p>
          <p className="mt-0.5 text-[11px] text-graphite-subtle">
            100% local processing · No cloud upload
          </p>
        </div>
      </div>
    </div>
  );

  return (
    <>
      {/* Desktop sidebar */}
      <aside className="hidden w-64 shrink-0 border-r border-hairline lg:block">
        <div className="sticky top-0 h-screen">{navContent}</div>
      </aside>

      {/* Mobile drawer */}
      {mobileOpen && (
        <div className="fixed inset-0 z-50 lg:hidden">
          <div
            className="fixed inset-0 bg-graphite/25 backdrop-blur-[1px]"
            onClick={onCloseMobile}
            aria-hidden="true"
          />
          <aside className="relative z-10 h-full w-64 border-r border-hairline bg-stone shadow-elevated">
            {navContent}
          </aside>
        </div>
      )}
    </>
  );
}
