import type { ReactNode } from 'react';

type BadgeTone = 'neutral' | 'sage' | 'champagne' | 'danger' | 'eucalyptus';

interface StatusBadgeProps {
  tone?: BadgeTone;
  children: ReactNode;
  dot?: boolean;
}

const TONE_CLASSES: Record<BadgeTone, string> = {
  neutral: 'bg-stone text-graphite-muted border border-hairline',
  sage: 'bg-sage text-graphite border border-sage',
  eucalyptus: 'bg-eucalyptus/10 text-eucalyptus-dark border border-eucalyptus/25',
  champagne: 'bg-champagne-soft text-graphite border border-champagne/40',
  danger: 'bg-[#F5EBEB] text-[#6B3A3A] border border-[#E6CACA]',
};

const DOT_CLASSES: Record<BadgeTone, string> = {
  neutral: 'bg-graphite-subtle',
  sage: 'bg-eucalyptus',
  eucalyptus: 'bg-eucalyptus',
  champagne: 'bg-champagne',
  danger: 'bg-[#9E5656]',
};

export function StatusBadge({ tone = 'neutral', children, dot = false }: StatusBadgeProps) {
  return (
    <span className={`ns-badge ${TONE_CLASSES[tone]}`}>
      {dot && <span className={`h-1.5 w-1.5 rounded-full ${DOT_CLASSES[tone]}`} />}
      {children}
    </span>
  );
}
