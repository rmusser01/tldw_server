import { useCallback, useEffect, useRef } from 'react';

import { useOptionalNotificationLifecycle } from '@web/components/notifications/NotificationLifecycleProvider';
import { useToast } from '@web/components/ui/ToastProvider';
import { NEW_SIGN_IN_KIND } from '@/services/sign-in-alert';
import { notificationItemFromStream, type NotificationItem } from '@/services/notifications';

const TOAST_COALESCE_MS = 800;

function severityToVariant(severity?: string): 'info' | 'success' | 'warning' | 'danger' {
  if (severity === 'error') return 'danger';
  if (severity === 'warning') return 'warning';
  return 'info';
}

export function NotificationToastBridge() {
  const { show } = useToast();
  const lifecycle = useOptionalNotificationLifecycle();
  const pendingToastCountRef = useRef(0);
  const latestToastItemRef = useRef<NotificationItem | null>(null);
  const toastTimerRef = useRef<number | null>(null);
  const handledEventSequenceRef = useRef(0);

  const flushQueuedToast = useCallback(() => {
    const burstCount = pendingToastCountRef.current;
    const latestItem = latestToastItemRef.current;
    pendingToastCountRef.current = 0;
    latestToastItemRef.current = null;
    toastTimerRef.current = null;
    if (burstCount <= 0) return;

    if (burstCount === 1 && latestItem) {
      show({
        title: latestItem.title || 'New notification',
        description: latestItem.message || 'A new notification is available.',
        variant: severityToVariant(String(latestItem.severity)),
      });
      return;
    }

    show({
      title: `${burstCount} new notifications`,
      description: 'Your inbox has been updated.',
      variant: 'info',
    });
  }, [show]);

  const queueToast = useCallback(
    (item: NotificationItem | null, incrementBy: number = 1) => {
      if (item) {
        latestToastItemRef.current = item;
      }
      pendingToastCountRef.current += Math.max(1, incrementBy);
      if (toastTimerRef.current !== null) return;
      toastTimerRef.current = window.setTimeout(() => flushQueuedToast(), TOAST_COALESCE_MS);
    },
    [flushQueuedToast]
  );

  const clearQueuedToast = useCallback(() => {
    if (toastTimerRef.current !== null) {
      window.clearTimeout(toastTimerRef.current);
    }
    toastTimerRef.current = null;
    pendingToastCountRef.current = 0;
    latestToastItemRef.current = null;
  }, []);

  useEffect(() => {
    clearQueuedToast();
    handledEventSequenceRef.current = 0;
  }, [clearQueuedToast, lifecycle?.lifecycleEpoch]);

  useEffect(() => {
    const pendingEvents = (lifecycle?.events ?? []).filter(
      ({ sequence }) => sequence > handledEventSequenceRef.current
    );
    for (const { sequence, event } of pendingEvents) {
      handledEventSequenceRef.current = sequence;
      if (event.event === 'notification') {
        const nextItem = notificationItemFromStream(event.payload);
        // The new-sign-in alert has its own banner; a toast would be a second, weaker one.
        if (nextItem && nextItem.kind !== NEW_SIGN_IN_KIND) queueToast(nextItem, 1);
        continue;
      }
      if (event.event === 'notifications_coalesced') {
        const payload = event.payload as Record<string, unknown> | undefined;
        const count = Number(payload?.count ?? 0);
        if (Number.isFinite(count) && count > 0) queueToast(null, count);
      }
    }
  }, [lifecycle?.events, queueToast]);

  useEffect(() => {
    return () => {
      clearQueuedToast();
    };
  }, [clearQueuedToast]);

  return null;
}
