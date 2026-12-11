import { useCallback, useRef, useState } from 'react';
import { listNotifications, type NotificationItem } from '@web/lib/api/notifications';
import { classifyNotificationError } from '@/services/notification-lifecycle';

const PAGE_SIZE = 100;
type Load = 'refresh' | 'more';
type History = {
  items: NotificationItem[];
  offset: number;
  total: number;
  loading: Load | null;
  error: string | null;
};
const emptyHistory = (): History => ({ items: [], offset: 0, total: 0, loading: null, error: null });
const newestFirst = (a: NotificationItem, b: NotificationItem) =>
  Date.parse(b.created_at) - Date.parse(a.created_at) || b.id - a.id;

// Each list has its own server offset. Rows the user has already seen can
// remain below the fetched prefix when new arrivals move its boundary.
export function useNotificationHistory(snoozed: boolean) {
  const [history, setHistory] = useState(emptyHistory);
  const current = useRef(history);
  const revision = useRef(0);
  const flight = useRef<{ controller: AbortController; target: number } | null>(null);
  const publish = useCallback((next: History) => {
    current.current = next;
    setHistory(next);
  }, []);

  const cancel = useCallback(() => {
    flight.current?.controller.abort();
    flight.current = null;
    if (current.current.loading) publish({ ...current.current, loading: null });
  }, [publish]);
  const reset = useCallback(() => {
    cancel();
    revision.current += 1;
    publish(emptyHistory());
  }, [cancel, publish]);

  const load = useCallback(async (mode: Load, ownsRequest: () => boolean) => {
    const previous = current.current;
    if (mode === 'more' && (flight.current || previous.offset >= previous.total)) return;
    const requestedPrefix = flight.current?.target ?? 0;
    flight.current?.controller.abort();
    const controller = new AbortController();
    const request = { controller, target: requestedPrefix };
    flight.current = request;
    const isCurrent = () => !controller.signal.aborted && ownsRequest();
    publish({ ...previous, loading: mode, error: null });
    try {
      let fromStart = mode === 'refresh';
      for (let attempt = 0; attempt < 2; attempt++) {
        if (!isCurrent()) return;
        const start = current.current;
        const version = revision.current;
        let offset = fromStart ? 0 : start.offset;
        request.target = mode === 'more' ? start.offset + PAGE_SIZE : Math.max(PAGE_SIZE, start.offset, requestedPrefix);
        const rows = new Map(start.items.slice(0, offset).map(item => [item.id, item]));
        let total = start.total;
        let verifyTotal = !fromStart;
        let shifted = false;
        do {
          let page: Awaited<ReturnType<typeof listNotifications>>;
          try {
            page = await listNotifications({
              offset, limit: Math.min(PAGE_SIZE, request.target - offset),
              include_archived: snoozed, ...(snoozed && { only_snoozed: true }), signal: controller.signal,
            });
          } catch (error) {
            if (version !== revision.current && classifyNotificationError(error).kind === 'retry') break;
            throw error;
          }
          if (!isCurrent()) return;
          if (version !== revision.current) break;
          if ((verifyTotal && page.total !== total) || page.items.some(item => rows.has(item.id))) {
            // A change on another device shifted the next page. Verify the
            // prefix the user requested before accepting its continuation.
            shifted = true;
            fromStart = true;
            break;
          }
          total = page.total;
          verifyTotal = true;
          for (const item of page.items) rows.set(item.id, item);
          offset += page.items.length;
          if (page.items.length === 0) {
            if (offset > 0 && offset < total) throw new Error('The notification list changed. Retry loading this page.');
            break;
          }
        } while (offset < Math.min(request.target, total));
        // A confirmed move, removal, or incoming event can shift the offset
        // while the server is answering. Resume from the updated local prefix.
        if (shifted || version !== revision.current) continue;
        const items = Array.from(rows.values());
        const oldest = items.at(-1);
        if (oldest && offset < total) {
          items.push(...start.items.filter(item => !rows.has(item.id) && newestFirst(item, oldest) > 0));
        }
        publish({ items, offset, total, loading: null, error: null });
        return;
      }
      throw new Error('The notification list is changing. Retry loading this page.');
    } catch (error) {
      if (!isCurrent()) return;
      const message = error instanceof Error ? error.message : 'Could not load this page.';
      publish({ ...current.current, loading: null, error: mode === 'more' ? message : null });
      throw error;
    } finally {
      if (flight.current === request) {
        flight.current = null;
        if (current.current.loading) publish({ ...current.current, loading: null });
      }
    }
  }, [publish, snoozed]);

  const add = useCallback((item: NotificationItem) => {
    const state = current.current;
    if (state.items.some(row => row.id === item.id)) return;
    const position = state.items.findIndex(row => newestFirst(item, row) < 0);
    const index = position === -1 ? state.items.length : position;
    const inPrefix = index < state.offset || state.offset === state.total;
    revision.current += 1;
    publish({ ...state, items: [...state.items.slice(0, index), item, ...state.items.slice(index)],
      offset: state.offset + Number(inPrefix), total: state.total + 1 });
  }, [publish]);

  const remove = useCallback((id: number) => {
    const state = current.current;
    const index = state.items.findIndex(row => row.id === id);
    if (index === -1) return;
    revision.current += 1;
    publish({ ...state, items: state.items.filter(item => item.id !== id),
      offset: state.offset - Number(index < state.offset), total: Math.max(0, state.total - 1) });
  }, [publish]);

  const markRead = useCallback((id: number) => {
    const state = current.current;
    revision.current += 1;
    publish({ ...state, items: state.items.map(item => item.id === id && !item.read_at
      ? { ...item, read_at: new Date().toISOString() } : item) });
  }, [publish]);

  return { history, load, cancel, reset, add, remove, markRead };
}
