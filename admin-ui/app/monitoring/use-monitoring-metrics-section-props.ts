import { useMemo, type ComponentProps } from 'react';
import type {
  HistoryIssue,
  MonitoringMetricSeriesKey,
  MonitoringMetricsSeriesVisibility,
  MonitoringTimeRangeOption,
} from '@/lib/monitoring-metrics';
import MonitoringMetricsSection from './components/MonitoringMetricsSection';
import type { Metric, MetricsHistoryPoint } from './types';

type TimeRangeOption = {
  value: MonitoringTimeRangeOption;
  label: string;
};

type UseMonitoringMetricsSectionPropsArgs = {
  options: TimeRangeOption[];
  timeRange: MonitoringTimeRangeOption;
  customRangeStart: string;
  customRangeEnd: string;
  rangeValidationError: string;
  onSelectTimeRange: (value: MonitoringTimeRangeOption) => Promise<boolean> | boolean | void;
  onCustomRangeStartChange: (value: string) => void;
  onCustomRangeEndChange: (value: string) => void;
  onApplyCustomRange: () => Promise<boolean> | boolean | void;
  metricsHistory: MetricsHistoryPoint[];
  rangeLabel: string;
  historyLoading?: boolean;
  historyIssue?: HistoryIssue | null;
  seriesVisibility: MonitoringMetricsSeriesVisibility;
  onToggleSeries: (seriesKey: MonitoringMetricSeriesKey) => void;
  metrics: Metric[];
  loading: boolean;
};

export const useMonitoringMetricsSectionProps = ({
  options,
  timeRange,
  customRangeStart,
  customRangeEnd,
  rangeValidationError,
  onSelectTimeRange,
  onCustomRangeStartChange,
  onCustomRangeEndChange,
  onApplyCustomRange,
  metricsHistory,
  rangeLabel,
  historyLoading,
  historyIssue,
  seriesVisibility,
  onToggleSeries,
  metrics,
  loading,
}: UseMonitoringMetricsSectionPropsArgs): ComponentProps<typeof MonitoringMetricsSection> =>
  useMemo(
    () => ({
      timeRangeControlsProps: {
        options,
        timeRange,
        customRangeStart,
        customRangeEnd,
        rangeValidationError,
        onSelectTimeRange,
        onCustomRangeStartChange,
        onCustomRangeEndChange,
        onApplyCustomRange,
      },
      metricsChartProps: {
        metricsHistory,
        rangeLabel,
        historyLoading,
        historyIssue,
        seriesVisibility,
        onToggleSeries,
      },
      metricsGridProps: {
        metrics,
        loading,
      },
    }),
    [
      customRangeEnd,
      customRangeStart,
      loading,
      metrics,
      metricsHistory,
      onApplyCustomRange,
      onCustomRangeEndChange,
      onCustomRangeStartChange,
      onSelectTimeRange,
      onToggleSeries,
      options,
      rangeLabel,
      historyLoading,
      historyIssue,
      rangeValidationError,
      seriesVisibility,
      timeRange,
    ]
  );
