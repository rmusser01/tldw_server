import React, { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import { useRouter } from 'next/router';
import { useNotificationLifecycle } from '@web/components/notifications/NotificationLifecycleProvider';
import { useToast } from '@web/components/ui/ToastProvider';
import {
  cancelNotificationSnooze,
  dismissNotification,
  getNotificationPreferences,
  updateNotificationPreferences,
  markNotificationsRead,
  NotificationItem,
  NotificationPreferences,
  snoozeNotification,
} from '@web/lib/api/notifications';
import { formatRelativeTime } from '@web/lib/utils';
import { classifyNotificationError } from '@/services/notification-lifecycle';
import { notificationItemFromStream } from '@/services/notifications';
import { isProtectedAlertError, NEW_SIGN_IN_KIND, NEW_SIGN_IN_PROTECTED_MESSAGE } from '@/services/sign-in-alert';
import { useNotificationHistory } from './useNotificationHistory';

const DEFAULT_SNOOZE_MINUTES = 15;
type PreferenceKey = 'reminder_enabled' | 'job_completed_enabled' | 'job_failed_enabled';
type FailedMutationCommand =
  | { kind: 'mark-read'; notificationId: number }
  | { kind: 'dismiss'; notificationId: number }
  | { kind: 'snooze'; notificationId: number; minutes: number }
  | { kind: 'cancel-snooze'; notificationId: number }
  | { kind: 'preference'; key: PreferenceKey };
type FailedMutation = FailedMutationCommand & {
  message: string;
  scopeKey: string;
  generation: number;
};

const toPositiveIntString = (value: unknown): string | undefined => {
  if (typeof value === 'number' && Number.isSafeInteger(value) && value > 0) {
    return String(value);
  }
  if (typeof value === 'string') {
    const trimmed = value.trim();
    if (/^\d+$/.test(trimmed) && Number(trimmed) > 0) {
      return trimmed;
    }
  }
  return undefined;
};

function buildWatchlistsNotificationDestination(item: NotificationItem, lt: string): string {
  const meta =
    item && typeof (item as Record<string, unknown>).metadata === 'object' &&
    (item as Record<string, unknown>).metadata !== null &&
    !Array.isArray((item as Record<string, unknown>).metadata)
      ? ((item as Record<string, unknown>).metadata as Record<string, unknown>)
      : {};

  const runId =
    toPositiveIntString(meta.run_id) ??
    toPositiveIntString(item.source_task_run_id) ??
    (lt.includes('run') ? toPositiveIntString(item.link_id) : undefined);
  const jobId =
    toPositiveIntString(meta.job_id) ??
    toPositiveIntString(item.source_job_id) ??
    (lt.includes('job') || lt.includes('monitor') ? toPositiveIntString(item.link_id) : undefined);
  const watchlistId = toPositiveIntString(meta.watchlist_id);
  const outputId =
    toPositiveIntString(meta.output_id) ??
    (lt.includes('output') || lt.includes('report') ? toPositiveIntString(item.link_id) : undefined);

  const params = new URLSearchParams();
  if (watchlistId) params.set('watchlist_id', watchlistId);

  if (lt.includes('alert') || String(item.kind || '').toLowerCase().includes('alert')) {
    params.set('tab', 'alerts');
  } else if (outputId || lt.includes('output') || lt.includes('report')) {
    params.set('tab', 'outputs');
    if (outputId) {
      params.set('output_id', outputId);
      params.set('open_output', '1');
    }
    if (jobId) params.set('job_id', jobId);
  } else if (runId || jobId || lt.includes('run') || lt.includes('job')) {
    params.set('tab', 'activity');
    if (jobId) params.set('job_id', jobId);
    if (runId) {
      params.set('run_id', runId);
      params.set('open_run', '1');
    }
  }

  const query = params.toString();
  return query ? `/watchlists?${query}` : '/watchlists';
}

export function notificationDestination(item: NotificationItem): string | undefined {
  if (item.link_url) {
    try {
      const url = new URL(item.link_url, window.location.origin)
      if (url.origin === window.location.origin && !url.pathname.startsWith('//')) {
        return url.pathname + url.search + url.hash
      }
    } catch {
      return undefined
    }
    return undefined
  }
  const linkType = item.link_type || item.source_domain || item.kind || ''
  if (!linkType) return undefined
  const lt = linkType.toLowerCase()
  if (lt.includes("reading")) return "/collections"
  if (lt.includes("note") || lt.includes("document")) return "/notes"
  if (lt.includes("watchlist") || lt.includes("job")) {
    return buildWatchlistsNotificationDestination(item, lt)
  }
  return undefined
}

function LoadMoreNotifications({ history, label, disabled, onClick }: {
  history: ReturnType<typeof useNotificationHistory>['history'];
  label: string;
  disabled: boolean;
  onClick: () => void;
}) {
  if (history.offset >= history.total) return null;
  const loading = history.loading === 'more';
  return (
    <div className="mt-3">
      {history.error && <p role="alert" className="mb-2 text-sm text-danger">{history.error}</p>}
      <button
        type="button"
        className="rounded border border-border px-3 py-2 text-sm hover:bg-muted disabled:opacity-50"
        disabled={disabled}
        aria-disabled={disabled || history.loading !== null}
        aria-busy={loading}
        onClick={() => { if (!history.loading) onClick(); }}
      >
        {loading ? `Loading more ${label}…` : history.error ? `Retry loading ${label}` : `Load more ${label}`}
      </button>
    </div>
  );
}

export default function NotificationsPage() {
  const { show } = useToast();
  const router = useRouter();
  const {
    scopeKey,
    connectionVerified,
    lifecycleEpoch,
    state: lifecycleState,
    unreadCount,
    refreshUnreadCount,
    events,
    captureAuthority,
    reportRequestError,
    reportMutationError,
    tryAgain,
  } = useNotificationLifecycle();
  const isTerminal = lifecycleState === 'auth-required' || lifecycleState === 'unavailable';
  const canRequest = connectionVerified && !isTerminal;
  const { history: inbox, load: loadInbox, cancel: cancelInbox, reset: resetInbox,
    add: addInboxItem, remove: removeInboxItem, markRead: markInboxItemRead } = useNotificationHistory(false);
  const { history: snoozed, load: loadSnoozed, cancel: cancelSnoozed, reset: resetSnoozed,
    add: addSnoozedItem, remove: removeSnoozedItem } = useNotificationHistory(true);
  const items = inbox.items;
  const [loadedScopeKey, setLoadedScopeKey] = useState(scopeKey);
  const [inboxLoadedAt, setInboxLoadedAt] = useState<number | null>(null);
  const [showSnoozed, setShowSnoozed] = useState(false);
  const [isLoading, setIsLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const handledEventSequenceRef = useRef(0);
  const inboxRetryAttemptRef = useRef(0);
  const inboxRetryTimerRef = useRef<ReturnType<typeof setTimeout> | null>(null);
  const refreshInboxRef = useRef<() => Promise<void>>(async () => undefined);
  const pageGenerationRef = useRef(0);
  const inboxAbortRef = useRef<AbortController | null>(null);
  const previousScopeRef = useRef(scopeKey);
  const [showPrefs, setShowPrefs] = useState(false);
  const [prefs, setPrefs] = useState<NotificationPreferences | null>(null);
  const [prefsLoading, setPrefsLoading] = useState(false);
  const [prefsError, setPrefsError] = useState<string | null>(null);
  const [prefsSavingKey, setPrefsSavingKey] = useState<PreferenceKey | null>(null);
  const [failedMutation, setFailedMutation] = useState<FailedMutation | null>(null);
  const [retryingMutation, setRetryingMutation] = useState<FailedMutation | null>(null);
  const mutationRetryTokenRef = useRef<string | null>(null);

  const recordFailedMutation = useCallback(
    (mutationError: unknown, mutation: FailedMutationCommand, fallbackMessage: string) => {
      const classification = classifyNotificationError(mutationError, { attempt: 0 });
      if (classification.kind !== 'retry') return;
      const message = mutationError instanceof Error ? mutationError.message : fallbackMessage;
      setFailedMutation({
        ...mutation,
        message,
        scopeKey,
        generation: pageGenerationRef.current,
      });
    },
    [scopeKey]
  );

  const clearInboxRetry = useCallback(() => {
    if (inboxRetryTimerRef.current === null) return;
    clearTimeout(inboxRetryTimerRef.current);
    inboxRetryTimerRef.current = null;
  }, []);

  const refreshInbox = useCallback(async () => {
    clearInboxRetry();
    if (!canRequest) return;
    inboxAbortRef.current?.abort();
    const requestAbort = new AbortController();
    inboxAbortRef.current = requestAbort;
    const requestGeneration = pageGenerationRef.current;
    const isCurrentAuthority = captureAuthority();
    const ownsRequest = () => !requestAbort.signal.aborted && requestGeneration === pageGenerationRef.current && isCurrentAuthority();
    try {
      await Promise.all([loadInbox('refresh', ownsRequest), loadSnoozed('refresh', ownsRequest)]);
      if (!ownsRequest()) return;
      setLoadedScopeKey(scopeKey);
      setInboxLoadedAt(Date.now());
      setError(null);
      inboxRetryAttemptRef.current = 0;
    } catch (refreshError) {
      if (!ownsRequest()) return;
      reportRequestError(refreshError);
      const message = refreshError instanceof Error ? refreshError.message : 'Failed to load notifications';
      setError(message);
      const classification = classifyNotificationError(refreshError, {
        attempt: inboxRetryAttemptRef.current,
      });
      if (classification.kind === 'retry') {
        inboxRetryAttemptRef.current += 1;
        inboxRetryTimerRef.current = setTimeout(() => {
          inboxRetryTimerRef.current = null;
          void refreshInboxRef.current();
        }, classification.delayMs);
      } else {
        inboxRetryAttemptRef.current = 0;
      }
    } finally {
      if (ownsRequest()) setIsLoading(false);
    }
  }, [canRequest, captureAuthority, clearInboxRetry, loadInbox, loadSnoozed, reportRequestError, scopeKey]);

  const loadMore = async (onlySnoozed: boolean) => {
    if (!canRequest) return;
    const generation = pageGenerationRef.current;
    const isCurrentAuthority = captureAuthority();
    const ownsRequest = () => generation === pageGenerationRef.current && isCurrentAuthority();
    try {
      await (onlySnoozed ? loadSnoozed : loadInbox)('more', ownsRequest);
    } catch (pageError) {
      if (!ownsRequest()) return;
      const { kind } = classifyNotificationError(pageError);
      if (kind === 'auth-required' || kind === 'unavailable') reportRequestError(pageError);
    }
  };

  const handleSnooze = useCallback(
    async (notificationId: number, minutes: number = DEFAULT_SNOOZE_MINUTES) => {
      if (!canRequest) return;
      setFailedMutation(null);
      const requestGeneration = pageGenerationRef.current;
      const isCurrentAuthority = captureAuthority();
      try {
        const result = await snoozeNotification(notificationId, minutes);
        if (requestGeneration !== pageGenerationRef.current || !isCurrentAuthority()) return;
        const target = items.find((item) => item.id === notificationId);
        if (target) {
          const dismissedAt = new Date().toISOString();
          removeInboxItem(notificationId);
          addSnoozedItem({ ...target, dismissed_at: dismissedAt, snooze_until: result.run_at });
        }
        void refreshUnreadCount(Boolean(target && !target.read_at && !target.dismissed_at));
        show({
          title: 'Snoozed',
          description: `We will remind you again in ${minutes} minutes.`,
          variant: 'success',
        });
      } catch (snoozeError) {
        if (requestGeneration !== pageGenerationRef.current || !isCurrentAuthority()) return;
        reportMutationError(snoozeError);
        const message = snoozeError instanceof Error ? snoozeError.message : 'Failed to snooze notification';
        recordFailedMutation(
          snoozeError,
          { kind: 'snooze', notificationId, minutes },
          'Failed to snooze notification'
        );
        show({
          title: 'Snooze failed',
          description: message,
          variant: 'danger',
        });
      }
    },
    [addSnoozedItem, canRequest, captureAuthority, items, recordFailedMutation, refreshUnreadCount, removeInboxItem, reportMutationError, show]
  );

  const handleCancelSnooze = useCallback(async (notificationId: number) => {
    if (!canRequest) return;
    setFailedMutation(null);
    const requestGeneration = pageGenerationRef.current;
    const isCurrentAuthority = captureAuthority();
    try {
      await cancelNotificationSnooze(notificationId);
      if (requestGeneration !== pageGenerationRef.current || !isCurrentAuthority()) return;
      removeSnoozedItem(notificationId);
      show({
        title: 'Snooze cancelled',
        description: 'This reminder will not return.',
        variant: 'success',
      });
    } catch (cancelError) {
      if (requestGeneration !== pageGenerationRef.current || !isCurrentAuthority()) return;
      reportMutationError(cancelError);
      const message = cancelError instanceof Error ? cancelError.message : 'Failed to cancel snooze';
      recordFailedMutation(
        cancelError,
        { kind: 'cancel-snooze', notificationId },
        'Failed to cancel snooze'
      );
      show({ title: 'Cancel snooze failed', description: message, variant: 'danger' });
    }
  }, [canRequest, captureAuthority, recordFailedMutation, removeSnoozedItem, reportMutationError, show]);

  const loadPrefs = useCallback(async () => {
    if (prefsLoading || !canRequest) return;
    setPrefsLoading(true);
    setPrefsError(null);
    const requestGeneration = pageGenerationRef.current;
    try {
      const nextPrefs = await getNotificationPreferences();
      if (requestGeneration !== pageGenerationRef.current) return;
      setPrefs(nextPrefs);
    } catch (preferenceError) {
      if (requestGeneration !== pageGenerationRef.current) return;
      reportRequestError(preferenceError);
      setPrefs(null);
      setPrefsError('Notification preferences are currently unavailable.');
    } finally {
      if (requestGeneration === pageGenerationRef.current) setPrefsLoading(false);
    }
  }, [canRequest, prefsLoading, reportRequestError]);

  const togglePref = useCallback(
    async (key: PreferenceKey) => {
      if (!canRequest || !prefs || prefsSavingKey) return;
      setFailedMutation(null);
      const nextValue = !prefs[key];
      const updated =
        key === 'reminder_enabled'
          ? { reminder_enabled: nextValue }
          : key === 'job_completed_enabled'
            ? { job_completed_enabled: nextValue }
            : { job_failed_enabled: nextValue };
      setPrefsSavingKey(key);
      const requestGeneration = pageGenerationRef.current;
      try {
        const result = await updateNotificationPreferences(updated);
        if (requestGeneration !== pageGenerationRef.current) return;
        setPrefs(result);
      } catch (preferenceError) {
        if (requestGeneration !== pageGenerationRef.current) return;
        reportMutationError(preferenceError);
        recordFailedMutation(
          preferenceError,
          { kind: 'preference', key },
          'Failed to update notification preference'
        );
        show({ title: 'Failed to update preference', variant: 'danger' });
      } finally {
        if (requestGeneration === pageGenerationRef.current) setPrefsSavingKey(null);
      }
    },
    [canRequest, prefs, prefsSavingKey, recordFailedMutation, reportMutationError, show]
  );

  useEffect(() => {
    if (previousScopeRef.current === scopeKey) return;
    previousScopeRef.current = scopeKey;
    pageGenerationRef.current += 1;
    inboxAbortRef.current?.abort();
    inboxAbortRef.current = null;
    clearInboxRetry();
    handledEventSequenceRef.current = 0;
    inboxRetryAttemptRef.current = 0;
    resetInbox();
    resetSnoozed();
    setShowSnoozed(false);
    setLoadedScopeKey(scopeKey);
    setInboxLoadedAt(null);
    setPrefs(null);
    setPrefsError(null);
    setPrefsLoading(false);
    setPrefsSavingKey(null);
    setFailedMutation(null);
    setRetryingMutation(null);
    setShowPrefs(false);
    setError(null);
    setIsLoading(true);
  }, [clearInboxRetry, resetInbox, resetSnoozed, scopeKey]);

  useEffect(() => {
    refreshInboxRef.current = refreshInbox;
  }, [refreshInbox]);

  useEffect(() => {
    void refreshInbox();
  }, [refreshInbox]);

  useEffect(() => {
    if (!canRequest) {
      pageGenerationRef.current += 1;
      clearInboxRetry();
      inboxAbortRef.current?.abort();
      cancelInbox();
      cancelSnoozed();
      setIsLoading(false);
      setPrefsLoading(false);
      setPrefsSavingKey(null);
      setRetryingMutation(null);
    }
    return () => {
      pageGenerationRef.current += 1;
      clearInboxRetry();
      inboxAbortRef.current?.abort();
      cancelInbox();
      cancelSnoozed();
    };
  }, [canRequest, cancelInbox, cancelSnoozed, clearInboxRetry]);

  useEffect(() => {
    handledEventSequenceRef.current = 0;
  }, [lifecycleEpoch]);

  useEffect(() => {
    const pendingEvents = events.filter(
      ({ sequence }) => sequence > handledEventSequenceRef.current
    );
    let needsRefresh = false;
    for (const { sequence, event } of pendingEvents) {
      handledEventSequenceRef.current = sequence;
      if (event.event === 'notification') {
        const nextItem = notificationItemFromStream(event.payload);
        if (nextItem) addInboxItem(nextItem);
      } else if (event.event === 'notifications_coalesced' || event.event === 'reset_required') {
        needsRefresh = true;
      }
    }
    if (needsRefresh) void refreshInbox();
  }, [addInboxItem, events, refreshInbox]);

  const handleMarkRead = useCallback(async (notificationId: number) => {
    if (!canRequest) return;
    setFailedMutation(null);
    const requestGeneration = pageGenerationRef.current;
    const isCurrentAuthority = captureAuthority();
    try {
      const result = await markNotificationsRead([notificationId]);
      if (requestGeneration !== pageGenerationRef.current || !isCurrentAuthority()) return;
      if (result?.refused_ids?.includes(notificationId)) return;
      markInboxItemRead(notificationId);
      void refreshUnreadCount(result.updated > 0);
    } catch (markError) {
      if (requestGeneration !== pageGenerationRef.current || !isCurrentAuthority()) return;
      if (isProtectedAlertError(markError)) {
        // A refusal is an answer, not an outage: reporting it would stop the notification runtime.
        show({ title: 'Alert not marked read', description: NEW_SIGN_IN_PROTECTED_MESSAGE, variant: 'warning' });
        return;
      }
      reportMutationError(markError);
      const message = markError instanceof Error ? markError.message : 'Failed to mark notification as read';
      recordFailedMutation(
        markError,
        { kind: 'mark-read', notificationId },
        'Failed to mark notification as read'
      );
      show({ title: 'Mark read failed', description: message, variant: 'danger' });
    }
  }, [canRequest, captureAuthority, markInboxItemRead, recordFailedMutation, refreshUnreadCount, reportMutationError, show]);

  const handleDismiss = useCallback(async (notificationId: number) => {
    if (!canRequest) return;
    setFailedMutation(null);
    const requestGeneration = pageGenerationRef.current;
    const isCurrentAuthority = captureAuthority();
    try {
      const result = await dismissNotification(notificationId);
      if (requestGeneration !== pageGenerationRef.current || !isCurrentAuthority()) return;
      const target = items.find((item) => item.id === notificationId);
      removeInboxItem(notificationId);
      void refreshUnreadCount(Boolean(result.dismissed && target && !target.read_at && !target.dismissed_at));
    } catch (dismissError) {
      if (requestGeneration !== pageGenerationRef.current || !isCurrentAuthority()) return;
      if (isProtectedAlertError(dismissError)) {
        show({ title: 'Alert not dismissed', description: NEW_SIGN_IN_PROTECTED_MESSAGE, variant: 'warning' });
        return;
      }
      reportMutationError(dismissError);
      const message = dismissError instanceof Error ? dismissError.message : 'Failed to dismiss notification';
      recordFailedMutation(
        dismissError,
        { kind: 'dismiss', notificationId },
        'Failed to dismiss notification'
      );
      show({ title: 'Dismiss failed', description: message, variant: 'danger' });
    }
  }, [canRequest, captureAuthority, items, recordFailedMutation, refreshUnreadCount, removeInboxItem, reportMutationError, show]);

  const retryFailedMutation = useCallback(async () => {
    const retryToken = failedMutation
      ? `${failedMutation.scopeKey}\u0000${failedMutation.generation}`
      : null;
    if (
      !canRequest ||
      !failedMutation ||
      failedMutation.scopeKey !== scopeKey ||
      failedMutation.generation !== pageGenerationRef.current ||
      mutationRetryTokenRef.current === retryToken
    ) return;
    mutationRetryTokenRef.current = retryToken;
    const mutation = failedMutation;
    setRetryingMutation(mutation);
    setFailedMutation(null);
    try {
      switch (mutation.kind) {
        case 'mark-read':
          await handleMarkRead(mutation.notificationId);
          break;
        case 'dismiss':
          await handleDismiss(mutation.notificationId);
          break;
        case 'snooze':
          await handleSnooze(mutation.notificationId, mutation.minutes);
          break;
        case 'cancel-snooze':
          await handleCancelSnooze(mutation.notificationId);
          break;
        case 'preference':
          await togglePref(mutation.key);
          break;
      }
    } finally {
      if (mutationRetryTokenRef.current === retryToken) {
        mutationRetryTokenRef.current = null;
      }
      setRetryingMutation((current) =>
        current?.scopeKey === mutation.scopeKey && current.generation === mutation.generation
          ? null
          : current
      );
    }
  }, [
    canRequest,
    failedMutation,
    handleCancelSnooze,
    handleDismiss,
    handleMarkRead,
    handleSnooze,
    scopeKey,
    togglePref,
  ]);

  const scopedItems = loadedScopeKey === scopeKey ? items : [];
  const selectedNotificationId = useMemo(() => {
    const raw = router.query?.selected;
    const value = Array.isArray(raw) ? raw[0] : raw;
    if (!value) return null;
    const parsed = Number(value);
    return Number.isFinite(parsed) ? parsed : null;
  }, [router.query?.selected]);
  const scopedSnoozedItems = loadedScopeKey === scopeKey ? snoozed.items : [];
  const hasNotifications = scopedItems.length > 0;
  const hasAnyNotifications = hasNotifications || scopedSnoozedItems.length > 0;
  const unreadLabel = useMemo(() => `Unread: ${unreadCount}`, [unreadCount]);
  const scopedFailedMutation = failedMutation?.scopeKey === scopeKey &&
    failedMutation.generation === pageGenerationRef.current
    ? failedMutation
    : null;
  const scopedRetryingMutation = retryingMutation?.scopeKey === scopeKey &&
    retryingMutation.generation === pageGenerationRef.current
    ? retryingMutation
    : null;
  const visibleFailedMutation = scopedFailedMutation ?? scopedRetryingMutation;
  const isRetryingMutation = scopedRetryingMutation !== null;
  const inboxState = lifecycleState === 'active' && error && loadedScopeKey === scopeKey
    ? 'degraded'
    : lifecycleState;
  const lifecycleRecovery = useMemo(() => {
    switch (inboxState) {
      case 'connecting':
        return {
          title: 'Connecting to notifications',
          description: 'Recent notifications will appear when the connection is ready.',
          tone: 'neutral' as const,
        };
      case 'degraded':
        return {
          title: 'Notifications are reconnecting',
          description: 'The list may be out of date while automatic recovery continues.',
          tone: 'warning' as const,
          actionLabel: 'Try again',
          action: tryAgain,
        };
      case 'auth-required':
        return {
          title: 'Sign in again to view notifications',
          description: 'Your session must be refreshed before this inbox can update.',
          tone: 'warning' as const,
          actionLabel: 'Open sign in',
          action: () => void router.push('/login'),
        };
      case 'unavailable':
        return {
          title: 'Notifications unavailable for this account',
          description: 'This server or account does not currently allow notification access.',
          tone: 'danger' as const,
          actionLabel: 'Try again',
          action: tryAgain,
        };
      default:
        return null;
    }
  }, [inboxState, router, tryAgain]);

  return (
    <div className="mx-auto w-full max-w-4xl px-4 py-6 sm:px-6 lg:px-8">
      <section className="rounded-lg border border-border bg-card p-4 shadow-sm">
        <header className="mb-4 flex flex-col gap-2 sm:flex-row sm:items-center sm:justify-between">
          <div>
            <h1 className="text-2xl font-semibold text-foreground">Notifications</h1>
            <p className="mt-1 text-sm text-muted-foreground">{unreadLabel}</p>
            {connectionVerified && inboxState === 'degraded' && loadedScopeKey === scopeKey && inboxLoadedAt !== null ? (
              <p className="mt-1 text-xs text-muted-foreground">
                Last updated before the connection was lost ({formatRelativeTime(new Date(inboxLoadedAt).toISOString())}).
              </p>
            ) : null}
          </div>
          <div className="flex gap-2">
            <button
              type="button"
              className="rounded border border-border px-3 py-2 text-sm font-medium hover:bg-muted"
              disabled={!canRequest}
              onClick={() => {
                void refreshInbox();
                void refreshUnreadCount();
              }}
            >
              Refresh
            </button>
            <button
              type="button"
              className="rounded border border-border px-3 py-2 text-sm font-medium hover:bg-muted"
              disabled={!canRequest}
              onClick={() => {
                const nextShowPrefs = !showPrefs;
                setShowPrefs(nextShowPrefs);
                if (nextShowPrefs && !prefs && !prefsLoading) {
                  void loadPrefs();
                }
              }}
              aria-expanded={showPrefs}
            >
              {showPrefs ? 'Hide Preferences' : 'Preferences'}
            </button>
          </div>
        </header>

        {lifecycleRecovery && (
          <div
            role="status"
            aria-live="polite"
            aria-atomic="true"
            className={`mb-4 flex flex-col gap-3 rounded border px-3 py-3 text-sm sm:flex-row sm:items-center sm:justify-between ${
              lifecycleRecovery.tone === 'danger'
                ? 'border-danger/30 bg-danger/10'
                : lifecycleRecovery.tone === 'warning'
                  ? 'border-warning/40 bg-warning/10'
                  : 'border-border bg-muted/30'
            }`}
          >
            <div>
              <p className="font-medium text-foreground">{lifecycleRecovery.title}</p>
              <p className="mt-1 text-muted-foreground">{lifecycleRecovery.description}</p>
            </div>
            {lifecycleRecovery.action && lifecycleRecovery.actionLabel ? (
              <button
                type="button"
                className="shrink-0 self-start rounded border border-border bg-background px-3 py-2 font-medium text-foreground hover:bg-muted sm:self-auto"
                onClick={lifecycleRecovery.action}
              >
                {lifecycleRecovery.actionLabel}
              </button>
            ) : null}
          </div>
        )}

        {showPrefs && (
          <div className="mb-4 rounded-lg border border-border bg-muted/30 p-4">
            <h3 className="mb-3 text-sm font-semibold">Notification Preferences</h3>
            {prefsLoading ? (
              <p className="text-sm text-muted-foreground">Loading preferences...</p>
            ) : prefsError ? (
              <div className="space-y-3">
                <p className="text-sm text-muted-foreground">{prefsError}</p>
                <button
                  type="button"
                  className="rounded border border-border px-3 py-2 text-sm font-medium hover:bg-muted"
                  disabled={!canRequest}
                  onClick={() => void loadPrefs()}
                >
                  Retry
                </button>
              </div>
            ) : !prefs ? (
              <p className="text-sm text-muted-foreground">
                Notification preferences are currently unavailable.
              </p>
            ) : (
              <div className="space-y-3">
                {([
                  { key: 'job_completed_enabled' as const, label: 'Job completed notifications', desc: 'Notify when watchlist jobs finish successfully' },
                  { key: 'job_failed_enabled' as const, label: 'Job failed notifications', desc: 'Notify when watchlist jobs encounter errors' },
                  { key: 'reminder_enabled' as const, label: 'Reminder notifications', desc: 'Notify when snoozed items resurface' },
                ]).map(({ key, label, desc }) => (
                  <label key={key} className="flex cursor-pointer items-start gap-3">
                    <input
                      type="checkbox"
                      checked={prefs[key]}
                      disabled={!canRequest || isRetryingMutation || prefsSavingKey !== null}
                      onChange={() => void togglePref(key)}
                      className="mt-1 h-4 w-4 rounded border-border disabled:cursor-not-allowed disabled:opacity-50"
                    />
                    <div>
                      <span className="text-sm font-medium">{label}</span>
                      <p className="text-xs text-muted-foreground">{desc}</p>
                    </div>
                  </label>
                ))}
              </div>
            )}
          </div>
        )}

        {error && (
          <div className="mb-4 rounded border border-danger/30 bg-danger/10 px-3 py-2 text-sm text-danger">
            {error}
          </div>
        )}

        {visibleFailedMutation && (
          <div
            role="alert"
            className="mb-4 flex flex-col gap-3 rounded border border-danger/30 bg-danger/10 px-3 py-3 text-sm sm:flex-row sm:items-center sm:justify-between"
          >
            <div>
              <p className="font-medium text-foreground">Action was not completed</p>
              <p className="mt-1 text-muted-foreground">{visibleFailedMutation.message}</p>
            </div>
            <button
              type="button"
              className="shrink-0 self-start rounded border border-border bg-background px-3 py-2 font-medium text-foreground hover:bg-muted disabled:cursor-not-allowed disabled:opacity-50 sm:self-auto"
              disabled={isRetryingMutation || !canRequest}
              onClick={() => void retryFailedMutation()}
            >
              {isRetryingMutation ? 'Retrying...' : 'Retry action'}
            </button>
          </div>
        )}

        {isLoading && !hasAnyNotifications ? (
          <div className="py-8 text-center text-sm text-muted-foreground">Loading notifications...</div>
        ) : !hasAnyNotifications ? (
          <div className="py-8 text-center text-sm text-muted-foreground">No notifications yet.</div>
        ) : hasNotifications ? (
          <ul className="space-y-3">
            {scopedItems.map((item) => {
              const destination = notificationDestination(item);
              const isSelected = selectedNotificationId === item.id;
              return (
              <li
                key={item.id}
                data-selected={isSelected ? 'true' : undefined}
                className={`rounded-lg border p-3 ${
                  isSelected
                    ? 'border-primary bg-primary/5 ring-1 ring-primary/30'
                    : 'border-border/70 bg-card/80'
                }`}
              >
                <div className="flex items-start justify-between gap-3">
                  <div>
                    <h2 className="text-sm font-semibold text-foreground">{item.title}</h2>
                    <p className="mt-1 text-sm text-muted-foreground">{item.message}</p>
                  </div>
                  <span className="whitespace-nowrap text-xs text-muted-foreground">
                    {formatRelativeTime(item.created_at)}
                  </span>
                </div>
                <div className="mt-3 flex flex-wrap gap-2">
                  {destination && (
                    <button
                      type="button"
                      className="rounded border border-primary/30 bg-primary/10 px-2 py-1 text-xs font-medium text-primary hover:bg-primary/20"
                      disabled={!canRequest || isRetryingMutation}
                      onClick={async () => {
                        if (!canRequest) return;
                        const actionGeneration = pageGenerationRef.current;
                        const isCurrentAuthority = captureAuthority();
                        if (!item.read_at) {
                          try { await handleMarkRead(item.id) } catch {}
                        }
                        if (actionGeneration !== pageGenerationRef.current || !isCurrentAuthority()) return;
                        void router.push(destination);
                      }}
                    >
                      View
                    </button>
                  )}
                  {!item.read_at && (
                    <button
                      type="button"
                      className="rounded border border-border px-2 py-1 text-xs font-medium hover:bg-muted"
                      disabled={!canRequest || isRetryingMutation}
                      onClick={() => void handleMarkRead(item.id)}
                    >
                      Mark read
                    </button>
                  )}
                  {item.kind !== NEW_SIGN_IN_KIND && (
                    <button
                      type="button"
                      className="rounded border border-border px-2 py-1 text-xs font-medium hover:bg-muted"
                      disabled={!canRequest || isRetryingMutation}
                      onClick={() => void handleSnooze(item.id, DEFAULT_SNOOZE_MINUTES)}
                    >
                      Snooze {DEFAULT_SNOOZE_MINUTES}m
                    </button>
                  )}
                  <button
                    type="button"
                    className="rounded border border-border px-2 py-1 text-xs font-medium hover:bg-muted"
                    disabled={!canRequest || isRetryingMutation}
                    onClick={() => void handleDismiss(item.id)}
                  >
                    Dismiss
                  </button>
                </div>
              </li>
              );
            })}
          </ul>
        ) : null}

        {loadedScopeKey === scopeKey && (
          <LoadMoreNotifications history={inbox} label="notifications" disabled={!canRequest}
            onClick={() => void loadMore(false)} />
        )}

        {scopedSnoozedItems.length > 0 && (
          <div className="mt-6 border-t border-border pt-4">
            <button
              type="button"
              className="mb-3 text-sm font-medium text-muted-foreground hover:text-foreground"
              aria-expanded={showSnoozed}
              onClick={() => setShowSnoozed(!showSnoozed)}
            >
              {showSnoozed ? 'Hide' : 'Show'} snoozed ({snoozed.total})
            </button>
            {showSnoozed && (
              <ul className="space-y-2">
                {scopedSnoozedItems.map((item) => (
                  <li key={item.id} className="rounded border border-border/50 bg-muted/30 p-3">
                    <div className="flex items-start justify-between gap-3">
                      <div>
                        <h2 className="text-sm font-medium text-foreground">{item.title}</h2>
                        <p className="mt-1 text-xs text-muted-foreground">{item.message}</p>
                      </div>
                      <div className="text-right text-xs text-muted-foreground">
                        <div>Snoozed {item.dismissed_at ? formatRelativeTime(item.dismissed_at) : 'recently'}</div>
                        {item.snooze_until ? <div>Returns {formatRelativeTime(item.snooze_until)}</div> : null}
                      </div>
                    </div>
                    <div className="mt-3 flex flex-wrap gap-2">
                      <button
                        type="button"
                        className="rounded border border-border px-2 py-1 text-xs font-medium hover:bg-muted"
                        disabled={!canRequest || isRetryingMutation}
                        onClick={() => void handleCancelSnooze(item.id)}
                      >
                        Cancel snooze
                      </button>
                    </div>
                  </li>
                ))}
              </ul>
            )}
            {showSnoozed && (
              <LoadMoreNotifications history={snoozed} label="snoozed notifications" disabled={!canRequest}
                onClick={() => void loadMore(true)} />
            )}
          </div>
        )}
      </section>
    </div>
  );
}
