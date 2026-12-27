'use client';

import * as React from 'react';
import {
  AlertTriangle,
  CheckCircle2,
  CircleSlash,
  Clock,
  HelpCircle,
  Loader2,
  XCircle,
  type LucideIcon,
} from 'lucide-react';
import { cn } from '@/lib/utils';

export type StatusType =
  | 'healthy'
  | 'warning'
  | 'critical'
  | 'active'
  | 'inactive'
  | 'online'
  | 'offline'
  | 'degraded'
  | 'down'
  | 'pending'
  | 'running'
  | 'completed'
  | 'confirmed'
  | 'failed'
  | 'uncertain'
  | 'expired';

export interface StatusIndicatorProps extends React.HTMLAttributes<HTMLSpanElement> {
  status: StatusType;
  label?: string;
  showDot?: boolean;
  showText?: boolean;
  announce?: boolean;
  size?: 'sm' | 'md';
}

interface StatusConfig {
  icon: LucideIcon;
  dot: string;
  text: string;
  label: string;
}

const TONE_EMERALD = {
  dot: 'bg-emerald-600 dark:bg-emerald-400',
  text: 'text-emerald-700 dark:text-emerald-400',
};

const TONE_AMBER = {
  dot: 'bg-amber-600 dark:bg-amber-400',
  text: 'text-amber-800 dark:text-amber-300',
};

const TONE_RED = {
  dot: 'bg-red-600 dark:bg-red-400',
  text: 'text-red-700 dark:text-red-400',
};

const TONE_BLUE = {
  dot: 'bg-blue-600 dark:bg-blue-400',
  text: 'text-blue-700 dark:text-blue-400',
};

const TONE_NEUTRAL = {
  dot: 'bg-slate-500 dark:bg-slate-400',
  text: 'text-slate-700 dark:text-slate-300',
};

const TONE_UNCERTAIN = {
  dot: 'bg-uncertain',
  text: 'text-uncertain',
};

const statusConfig: Record<StatusType, StatusConfig> = {
  healthy: { icon: CheckCircle2, ...TONE_EMERALD, label: 'Healthy' },
  warning: { icon: AlertTriangle, ...TONE_AMBER, label: 'Warning' },
  critical: { icon: XCircle, ...TONE_RED, label: 'Critical' },
  active: { icon: CheckCircle2, ...TONE_EMERALD, label: 'Active' },
  inactive: { icon: CircleSlash, ...TONE_NEUTRAL, label: 'Inactive' },
  online: { icon: CheckCircle2, ...TONE_EMERALD, label: 'Online' },
  offline: { icon: XCircle, ...TONE_RED, label: 'Offline' },
  degraded: { icon: AlertTriangle, ...TONE_AMBER, label: 'Degraded' },
  down: { icon: XCircle, ...TONE_RED, label: 'Down' },
  pending: { icon: Clock, ...TONE_BLUE, label: 'Pending' },
  running: {
    icon: Loader2,
    dot: `${TONE_BLUE.dot} motion-safe:animate-pulse`,
    text: TONE_BLUE.text,
    label: 'Running',
  },
  completed: { icon: CheckCircle2, ...TONE_EMERALD, label: 'Completed' },
  confirmed: { icon: CheckCircle2, ...TONE_EMERALD, label: 'Confirmed' },
  failed: { icon: XCircle, ...TONE_RED, label: 'Failed' },
  uncertain: { icon: HelpCircle, ...TONE_UNCERTAIN, label: 'Uncertain' },
  expired: { icon: CircleSlash, ...TONE_NEUTRAL, label: 'Expired' },
};

const StatusIndicator = React.forwardRef<HTMLSpanElement, StatusIndicatorProps>(
  (
    {
      status,
      label,
      showDot = true,
      showText = true,
      announce = false,
      size = 'md',
      className,
      ...props
    },
    ref
  ) => {
    const config = statusConfig[status] || statusConfig.inactive;
    const Icon = config.icon;
    const displayLabel = label ?? config.label;
    const dotSize = size === 'sm' ? 'h-1.5 w-1.5' : 'h-2 w-2';
    const iconSize = size === 'sm' ? 'h-3.5 w-3.5' : 'h-4 w-4';
    const textSize = size === 'sm' ? 'text-xs' : 'text-sm';

    return (
      <span
        ref={ref}
        className={cn('inline-flex items-center gap-1.5', className)}
        role={announce ? 'status' : !showText ? 'img' : undefined}
        aria-label={announce || !showText ? displayLabel : undefined}
        {...props}
      >
        {showDot && (
          <span
            className={cn('rounded-full shrink-0', dotSize, config.dot)}
            aria-hidden="true"
          />
        )}
        <Icon
          className={cn(
            'shrink-0',
            iconSize,
            config.text,
            status === 'running' && 'motion-safe:animate-spin'
          )}
          aria-hidden="true"
        />
        {showText && (
          <span className={cn('font-medium', textSize, config.text)}>
            {displayLabel}
          </span>
        )}
      </span>
    );
  }
);

StatusIndicator.displayName = 'StatusIndicator';

export { StatusIndicator };
