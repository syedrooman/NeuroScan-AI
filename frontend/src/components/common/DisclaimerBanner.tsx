import { Info } from 'lucide-react';
import { EDUCATIONAL_DISCLAIMER } from '../../utils/constants';

export function DisclaimerBanner({ compact = false }: { compact?: boolean }) {
  return (
    <div
      className={`flex items-start gap-3 rounded-card border border-hairline bg-stone/80 ${
        compact ? 'px-3.5 py-2.5' : 'px-4 py-3.5'
      }`}
      role="note"
      aria-label="Educational disclaimer"
    >
      <Info className="mt-0.5 h-4 w-4 shrink-0 text-eucalyptus" />
      <p className={`${compact ? 'text-xs' : 'text-[13px]'} leading-relaxed text-graphite-muted`}>
        <span className="font-medium text-graphite">Academic Notice: </span>
        {EDUCATIONAL_DISCLAIMER}
      </p>
    </div>
  );
}
