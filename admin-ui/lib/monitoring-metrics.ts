export type MonitoringTimeRangeOption = '1h' | '6h' | '24h' | '7d' | '30d' | 'custom';

export type MonitoringMetricSeriesKey =
  | 'cpu'
  | 'memory'
  | 'diskUsage'
  | 'throughput'
  | 'activeConnections'
  | 'queueDepth';

export type MonitoringMetricsSeriesVisibility = Record<MonitoringMetricSeriesKey, boolean>;

export interface MonitoringMetricsPoint {
  timestamp: string;
  label: string;
  cpu: number | null;
  memory: number | null;
  diskUsage: number | null;
  throughput: number | null;
  activeConnections: number | null;
  queueDepth: number | null;
}

export interface MonitoringRangeParams {
  start: string;
  end: string;
  granularity: string;
  rangeLabel: string;
}

export type MonitoringRangeResolution =
  | {
      ok: true;
      params: MonitoringRangeParams;
    }
  | {
      ok: false;
      error: string;
    };

const HOUR_MS = 60 * 60 * 1000;
const DAY_MS = 24 * HOUR_MS;

const clampPercent = (value: number): number => Math.min(100, Math.max(0, value));

const toFiniteNumber = (value: unknown): number | null =>
  typeof value === 'number' && Number.isFinite(value) ? value : null;

const toObject = (value: unknown): Record<string, unknown> | null =>
  typeof value === 'object' && value !== null ? (value as Record<string, unknown>) : null;

const observedMetric = (row: Record<string, unknown>, keys: string[], percent = false): number | null => {
  for (const key of keys) {
    const value = toFiniteNumber(row[key]);
    if (value !== null) return percent ? clampPercent(value) : Math.max(0, value);
  }
  return null;
};

class SnapshotOnly extends Error {}
export type HistoryIssue = 'unsupported' | 'failed';

export const historyIssueForError = (err: unknown): HistoryIssue => {
  const status = toObject(err)?.status;
  return err instanceof SnapshotOnly || status === 404 || status === 405 || status === 501 ? 'unsupported' : 'failed';
};

const toMetricPoint = (row: Record<string, unknown>): MonitoringMetricsPoint => {
  const at = row.timestamp ?? row.ts ?? row.time;
  if (typeof at !== 'string' || !Number.isFinite(Date.parse(at))) throw new Error('Missing metric observation time');
  const timestamp = new Date(at).toISOString();
  return {
    timestamp, label: formatMonitoringXAxisLabel(timestamp),
    cpu: observedMetric(row, ['cpu', 'cpu_percent', 'cpu_usage', 'cpu_usage_percent'], true),
    memory: observedMetric(row, ['memory', 'memory_percent', 'memory_usage', 'memory_usage_percent'], true),
    diskUsage: observedMetric(row, ['diskUsage', 'disk_usage', 'disk_usage_percent', 'storage_usage_percent', 'storage_percent'], true),
    throughput: observedMetric(row, ['throughput', 'request_throughput', 'requests_per_second', 'rps']),
    activeConnections: observedMetric(row, ['activeConnections', 'active_connections', 'open_connections']),
    queueDepth: observedMetric(row, ['queueDepth', 'queue_depth', 'jobs_queue_depth', 'queued_jobs']),
  };
};

const pickGranularityForDuration = (durationMs: number): string => {
  if (durationMs <= HOUR_MS) return '1m';
  if (durationMs <= 6 * HOUR_MS) return '5m';
  if (durationMs <= DAY_MS) return '15m';
  if (durationMs <= 14 * DAY_MS) return '1h';
  if (durationMs <= 60 * DAY_MS) return '6h';
  return '1d';
};

const presetDuration = (range: MonitoringTimeRangeOption): number | null => {
  switch (range) {
    case '1h':
      return HOUR_MS;
    case '6h':
      return 6 * HOUR_MS;
    case '24h':
      return DAY_MS;
    case '7d':
      return 7 * DAY_MS;
    case '30d':
      return 30 * DAY_MS;
    default:
      return null;
  }
};

export const MONITORING_DEFAULT_SERIES_VISIBILITY: MonitoringMetricsSeriesVisibility = {
  cpu: true,
  memory: true,
  diskUsage: true,
  throughput: true,
  activeConnections: true,
  queueDepth: true,
};

export const toggleMonitoringSeriesVisibility = (
  current: MonitoringMetricsSeriesVisibility,
  key: MonitoringMetricSeriesKey
): MonitoringMetricsSeriesVisibility => ({
  ...current,
  [key]: !current[key],
});

export const formatMonitoringXAxisLabel = (timestamp: string): string => {
  const date = new Date(timestamp);
  if (Number.isNaN(date.valueOf())) return timestamp;
  return date.toLocaleString([], {
    month: 'short',
    day: 'numeric',
    hour: '2-digit',
    minute: '2-digit',
  });
};

export const resolveMonitoringRangeParams = (
  range: MonitoringTimeRangeOption,
  customStart: string | undefined,
  customEnd: string | undefined,
  now: Date = new Date()
): MonitoringRangeResolution => {
  if (range !== 'custom') {
    const durationMs = presetDuration(range);
    if (durationMs === null) {
      return { ok: false, error: 'Invalid time range.' };
    }

    const granularity = pickGranularityForDuration(durationMs);
    const end = new Date(now);
    const start = new Date(end.getTime() - durationMs);
    return {
      ok: true,
      params: {
        start: start.toISOString(),
        end: end.toISOString(),
        granularity,
        rangeLabel: range,
      },
    };
  }

  if (!customStart || !customEnd) {
    return {
      ok: false,
      error: 'Custom range requires both start and end date-time values.',
    };
  }
  const start = new Date(customStart);
  const end = new Date(customEnd);
  if (Number.isNaN(start.valueOf()) || Number.isNaN(end.valueOf())) {
    return { ok: false, error: 'Custom range includes an invalid date-time value.' };
  }
  if (start.getTime() >= end.getTime()) {
    return { ok: false, error: 'Custom range start must be before end.' };
  }

  const durationMs = end.getTime() - start.getTime();
  const granularity = pickGranularityForDuration(durationMs);
  return {
    ok: true,
    params: {
      start: start.toISOString(),
      end: end.toISOString(),
      granularity,
      rangeLabel: 'Custom',
    },
  };
};

export const normalizeMonitoringMetricsPayload = (payload: unknown): MonitoringMetricsPoint[] => {
  const obj = toObject(payload);
  const rows = Array.isArray(payload) ? payload : obj?.items ?? obj?.history ?? obj?.metrics;
  if (!Array.isArray(rows)) throw new SnapshotOnly('The server did not return a historical series');
  return rows.map(row => {
    if (!toObject(row)) throw new Error('Invalid metric history point');
    return toMetricPoint(row);
  }).sort((a, b) => Date.parse(a.timestamp) - Date.parse(b.timestamp));
};
