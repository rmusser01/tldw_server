import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import { useUrlState } from '@/lib/use-url-state';
import {
  normalizeMonitoringMetricsPayload,
  historyIssueForError,
  type HistoryIssue,
  resolveMonitoringRangeParams,
  type MonitoringTimeRangeOption,
} from '@/lib/monitoring-metrics';
import { logger } from '@/lib/logger';
import type { MetricsHistoryPoint } from './types';

export type MonitoringMetricsApiClient = {
  getMonitoringMetrics: (params: {
    start: string;
    end: string;
    granularity: string;
  }) => Promise<unknown>;
};

type UseMonitoringMetricsHistoryArgs = {
  apiClient: MonitoringMetricsApiClient;
  onManualRangeLoadSuccess?: () => void;
};

const VALID_TIME_RANGES: MonitoringTimeRangeOption[] = ['1h', '6h', '24h', '7d', '30d', 'custom'];

const toDatetimeLocalInputValue = (value: Date): string => {
  const year = value.getFullYear();
  const month = String(value.getMonth() + 1).padStart(2, '0');
  const day = String(value.getDate()).padStart(2, '0');
  const hours = String(value.getHours()).padStart(2, '0');
  const minutes = String(value.getMinutes()).padStart(2, '0');
  return `${year}-${month}-${day}T${hours}:${minutes}`;
};

type HistorySelection = { range: MonitoringTimeRangeOption; start?: string; end?: string };

export const useMonitoringMetricsHistory = ({
  apiClient,
  onManualRangeLoadSuccess,
}: UseMonitoringMetricsHistoryArgs) => {
  const defaultCustomRange = useMemo(() => {
    const now = new Date();
    return {
      start: toDatetimeLocalInputValue(new Date(now.getTime() - (24 * 60 * 60 * 1000))),
      end: toDatetimeLocalInputValue(now),
    };
  }, []);

  const [metricsHistory, setMetricsHistory] = useState<MetricsHistoryPoint[]>([]);
  const [urlRange, setUrlRange] = useUrlState<MonitoringTimeRangeOption>('range', { defaultValue: '24h' });
  const incomingRange = urlRange && VALID_TIME_RANGES.includes(urlRange) ? urlRange : '24h';
  const [timeRange, setTimeRange] = useState(incomingRange);
  const [customRangeStart, setCustomRangeStart] = useState(defaultCustomRange.start);
  const [customRangeEnd, setCustomRangeEnd] = useState(defaultCustomRange.end);
  const [rangeValidationError, setRangeValidationError] = useState('');
  const [activeRangeLabel, setActiveRangeLabel] = useState<string>(incomingRange);
  const [historyIssue, setHistoryIssue] = useState<HistoryIssue | null>(null);
  const [historyLoading, setHistoryLoading] = useState(false);
  const selected = useRef(incomingRange);
  const applied = useRef<HistorySelection | null>(null);
  const previousUrl = useRef<MonitoringTimeRangeOption | null>(null);
  const owner = useRef(0);
  const mounted = useRef(false);
  const pending = useRef<{ key: string; promise: Promise<boolean> } | null>(null);

  const loadSelection = useCallback((selection: HistorySelection): Promise<boolean> => {
    const resolved = resolveMonitoringRangeParams(selection.range, selection.start, selection.end);
    if (!resolved.ok) {
      setRangeValidationError(resolved.error);
      return Promise.resolve(false);
    }
    const key = JSON.stringify(selection);
    if (pending.current?.key === key) return pending.current.promise;
    const version = ++owner.current;
    const current = () => mounted.current && owner.current === version;
    if (JSON.stringify(applied.current) !== key) setMetricsHistory([]);
    applied.current = selection;
    setRangeValidationError('');
    setActiveRangeLabel(resolved.params.rangeLabel);
    setHistoryIssue(null);
    setHistoryLoading(true);
    const { start, end, granularity } = resolved.params;
    const promise = (async () => {
      try {
        const payload = await apiClient.getMonitoringMetrics({ start, end, granularity });
        if (!current()) return false;
        const points = normalizeMonitoringMetricsPayload(payload);
        setMetricsHistory(points);
        return points.length > 0;
      } catch (err) {
        if (current()) {
          setHistoryIssue(historyIssueForError(err));
          logger.warn('Failed to load monitoring metrics history endpoint', { component: 'useMonitoringMetricsHistory', error: err instanceof Error ? err.message : String(err) });
          setMetricsHistory([]);
        }
        return false;
      } finally {
        if (current()) {
          pending.current = null;
          setHistoryLoading(false);
        }
      }
    })();
    pending.current = { key, promise };
    return promise;
  }, [apiClient]);

  useEffect(() => {
    mounted.current = true;
    if (previousUrl.current !== incomingRange) {
      const initial = previousUrl.current === null;
      previousUrl.current = incomingRange;
      if (initial || selected.current !== incomingRange) {
        selected.current = incomingRange;
        setTimeRange(incomingRange);
        void loadSelection(incomingRange === 'custom' ? { range: 'custom', ...defaultCustomRange } : { range: incomingRange });
      }
    }
    return () => { mounted.current = false; };
  }, [defaultCustomRange, incomingRange, loadSelection]);

  const refreshMetricsHistory = useCallback(() =>
    applied.current ? loadSelection(applied.current) : Promise.resolve(false), [loadSelection]);

  const handleSelectTimeRange = async (next: MonitoringTimeRangeOption) => {
    selected.current = next;
    setTimeRange(next);
    setUrlRange(next);
    if (next === 'custom') {
      ++owner.current;
      applied.current = null;
      pending.current = null;
      setHistoryLoading(false);
      setMetricsHistory([]);
      setHistoryIssue(null);
      setActiveRangeLabel('Custom range');
      setRangeValidationError('');
      return false;
    }
    const loaded = await loadSelection({ range: next });
    if (loaded) onManualRangeLoadSuccess?.();
    return loaded;
  };

  const handleApplyCustomTimeRange = async () => {
    selected.current = 'custom';
    setTimeRange('custom');
    setUrlRange('custom');
    const loaded = await loadSelection({ range: 'custom', start: customRangeStart, end: customRangeEnd });
    if (loaded) onManualRangeLoadSuccess?.();
    return loaded;
  };

  return {
    metricsHistory,
    timeRange,
    customRangeStart,
    customRangeEnd,
    rangeValidationError,
    activeRangeLabel,
    setCustomRangeStart,
    setCustomRangeEnd,
    historyLoading,
    historyIssue,
    refreshMetricsHistory,
    handleSelectTimeRange,
    handleApplyCustomTimeRange,
  };
};
