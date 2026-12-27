import { useCallback, type MutableRefObject } from 'react';
import { api } from '@/lib/api-client';
import { logger } from '@/lib/logger';
import { measureTimedEndpoint } from '@/lib/monitoring-health';
import {
  fetchMonitoringSettledResults,
  monitoringLoadResultEntries,
  resolveMonitoringLoadState,
} from './load-state-utils';
import type { MonitoringNotificationSettingsStatus } from './use-monitoring-notification-state';
import type {
  AlertAssignableUser,
  AlertHistoryEntry,
  Metric,
  NotificationSettings,
  RecentNotification,
  SystemAlert,
  SystemStatusItem,
  Watchlist,
} from './types';

type UseMonitoringDataLoaderArgs = {
  alertsRef: MutableRefObject<SystemAlert[]>;
  alertHistoryRef: MutableRefObject<AlertHistoryEntry[]>;
  markMonitoringDataUpdated: () => void;
  setLoading: (value: boolean) => void;
  setError: (value: string) => void;
  setNotificationSettingsStatus: (value: MonitoringNotificationSettingsStatus) => void;
  setNotificationSettings: (value: NotificationSettings | null) => void;
  setRecentNotifications: (value: RecentNotification[]) => void;
  setMetrics: (value: Metric[]) => void;
  setWatchlists: (value: Watchlist[]) => void;
  setAlerts: (value: SystemAlert[]) => void;
  setAlertsReadError?: (value: string | null) => void;
  setAlertHistory: (value: AlertHistoryEntry[]) => void;
  setAssignableUsers: (value: AlertAssignableUser[]) => void;
  setSystemStatus: (value: SystemStatusItem[]) => void;
  metricWarningThreshold: number;
  metricCriticalThreshold: number;
};

export const useMonitoringDataLoader = ({
  alertsRef,
  alertHistoryRef,
  markMonitoringDataUpdated,
  setLoading,
  setError,
  setNotificationSettingsStatus,
  setNotificationSettings,
  setRecentNotifications,
  setMetrics,
  setWatchlists,
  setAlerts,
  setAlertsReadError,
  setAlertHistory,
  setAssignableUsers,
  setSystemStatus,
  metricWarningThreshold,
  metricCriticalThreshold,
}: UseMonitoringDataLoaderArgs) => {
  const loadData = useCallback(async () => {
    try {
      setLoading(true);
      setError('');
      setNotificationSettingsStatus('pending');

      const settledResults = await fetchMonitoringSettledResults({
        apiClient: api,
        measureTimedRequest: measureTimedEndpoint,
      });

      monitoringLoadResultEntries(settledResults).forEach(({ name, result }) => {
        if (result.status === 'rejected') {
          logger.warn(`Failed to load ${name}`, { component: 'useMonitoringDataLoader', error: result.reason instanceof Error ? result.reason.message : String(result.reason) });
        }
      });

      const resolvedState = resolveMonitoringLoadState({
        settledResults,
        previousAlerts: alertsRef.current,
        metricWarningThreshold,
        metricCriticalThreshold,
      });

      setNotificationSettingsStatus(resolvedState.notificationSettingsStatus);
      setNotificationSettings(resolvedState.notificationSettings);
      setRecentNotifications(resolvedState.recentNotifications);
      if (resolvedState.metrics) {
        setMetrics(resolvedState.metrics);
      }
      if (resolvedState.watchlists) {
        setWatchlists(resolvedState.watchlists);
      }
      if (resolvedState.alerts) {
        alertsRef.current = resolvedState.alerts;
        setAlerts(resolvedState.alerts);
      }
      setAlertsReadError?.(resolvedState.alertsReadError ?? null);
      if (resolvedState.alertHistory) {
        alertHistoryRef.current = resolvedState.alertHistory;
        setAlertHistory(resolvedState.alertHistory);
      }
      setAssignableUsers(resolvedState.assignableUsers);
      setSystemStatus(resolvedState.systemStatus);

      markMonitoringDataUpdated();
    } catch (err: unknown) {
      logger.error('Failed to load monitoring data', { component: 'useMonitoringDataLoader', error: err instanceof Error ? err.message : String(err) });
      const message = err instanceof Error && err.message ? err.message : 'Failed to load monitoring data';
      setError(message);
      setAlertsReadError?.(message);
      setNotificationSettingsStatus('rejected');
      setNotificationSettings(null);
    } finally {
      setLoading(false);
    }
  }, [
    alertHistoryRef,
    alertsRef,
    markMonitoringDataUpdated,
    metricCriticalThreshold,
    metricWarningThreshold,
    setAlertHistory,
    setAlerts,
    setAlertsReadError,
    setAssignableUsers,
    setError,
    setLoading,
    setMetrics,
    setNotificationSettings,
    setNotificationSettingsStatus,
    setRecentNotifications,
    setSystemStatus,
    setWatchlists,
  ]);

  return {
    loadData,
  };
};
