import { readFileSync } from 'node:fs';
import { resolve } from 'node:path';
import { describe, it, expect, vi, beforeEach } from 'vitest';
import { act, render, screen, waitFor, within } from '@testing-library/react';
import userEvent from '@testing-library/user-event';

const mocks = vi.hoisted(() => ({
  push: vi.fn(),
  listNotifications: vi.fn(),
  getUnreadCount: vi.fn(),
  getNotificationPreferences: vi.fn(),
  updateNotificationPreferences: vi.fn(),
  markNotificationsRead: vi.fn(),
  dismissNotification: vi.fn(),
  cancelNotificationSnooze: vi.fn(),
  snoozeNotification: vi.fn(),
  subscribeNotificationsStream: vi.fn(),
  showToast: vi.fn(),
  reportMutationError: vi.fn(),
  reportRequestError: vi.fn(),
  tryAgain: vi.fn(),
  refreshPermissions: vi.fn(),
  refreshUnreadCount: vi.fn(),
  captureAuthority: vi.fn<() => () => boolean>(() => () => true),
  lifecycle: {
    scopeKey: 'notifications:server-a:user-a',
    lifecycleEpoch: 1,
    state: 'active',
    connectionVerified: true,
    unreadCount: 2,
    updatedAt: 1,
    latestEvent: null as { event: string; id?: number; payload?: unknown } | null,
    eventSequence: 0,
    events: [] as Array<{ sequence: number; event: { event: string; id?: number; payload?: unknown } }>,
  },
}));

vi.mock('next/router', () => ({
  useRouter: () => ({
    push: mocks.push,
  }),
}));

vi.mock('@web/lib/api/notifications', () => ({
  listNotifications: (...args: unknown[]) => mocks.listNotifications(...args),
  getUnreadCount: (...args: unknown[]) => mocks.getUnreadCount(...args),
  getNotificationPreferences: (...args: unknown[]) => mocks.getNotificationPreferences(...args),
  updateNotificationPreferences: (...args: unknown[]) => mocks.updateNotificationPreferences(...args),
  markNotificationsRead: (...args: unknown[]) => mocks.markNotificationsRead(...args),
  dismissNotification: (...args: unknown[]) => mocks.dismissNotification(...args),
  cancelNotificationSnooze: (...args: unknown[]) => mocks.cancelNotificationSnooze(...args),
  snoozeNotification: (...args: unknown[]) => mocks.snoozeNotification(...args),
  subscribeNotificationsStream: (...args: unknown[]) => mocks.subscribeNotificationsStream(...args),
}));

vi.mock('@web/components/ui/ToastProvider', () => ({
  useToast: () => ({ show: mocks.showToast }),
}));

vi.mock('@web/components/notifications/NotificationLifecycleProvider', () => ({
  useNotificationLifecycle: () => ({
    ...mocks.lifecycle,
    captureAuthority: mocks.captureAuthority,
    reportMutationError: mocks.reportMutationError,
    reportRequestError: mocks.reportRequestError,
    tryAgain: mocks.tryAgain,
    refreshPermissions: mocks.refreshPermissions,
    refreshUnreadCount: mocks.refreshUnreadCount,
  }),
}));

import NotificationsPage from '@web/components/notifications/NotificationsRoute';

describe('NotificationsPage', () => {
  beforeEach(() => {
    vi.clearAllMocks();
    mocks.lifecycle.state = 'active';
    mocks.lifecycle.connectionVerified = true;
    mocks.lifecycle.scopeKey = 'notifications:server-a:user-a';
    mocks.lifecycle.lifecycleEpoch = 1;
    mocks.lifecycle.unreadCount = 2;
    mocks.captureAuthority.mockImplementation(() => () => true);
    mocks.refreshUnreadCount.mockImplementation(async (decrement?: boolean) => {
      if (decrement) mocks.lifecycle.unreadCount = Math.max(0, mocks.lifecycle.unreadCount - 1);
    });
    mocks.lifecycle.updatedAt = 1;
    mocks.lifecycle.latestEvent = null;
    mocks.lifecycle.eventSequence = 0;
    mocks.lifecycle.events = [];
    mocks.getNotificationPreferences.mockResolvedValue({
      user_id: 'user-1',
      reminder_enabled: true,
      job_completed_enabled: true,
      job_failed_enabled: true,
      updated_at: '2026-04-02T00:00:00Z',
    });
    mocks.updateNotificationPreferences.mockImplementation(async (payload: Record<string, boolean>) => ({
      user_id: 'user-1',
      reminder_enabled: payload.reminder_enabled ?? true,
      job_completed_enabled: payload.job_completed_enabled ?? true,
      job_failed_enabled: payload.job_failed_enabled ?? true,
      updated_at: '2026-04-02T00:01:00Z',
    }));
    mocks.listNotifications.mockImplementation(({ only_snoozed }: { only_snoozed?: boolean } = {}) =>
      Promise.resolve({
        items: only_snoozed
          ? []
          : [
              {
                id: 101,
                kind: 'job_failed',
                title: 'Job failed',
                message: 'chatbooks/export failed.',
                severity: 'error',
                created_at: '2026-02-26T00:00:00+00:00',
                read_at: null,
                dismissed_at: null,
              },
            ],
        total: only_snoozed ? 0 : 1,
      })
    );
    mocks.getUnreadCount.mockResolvedValue({ unread_count: 2 });
    mocks.markNotificationsRead.mockResolvedValue({ updated: 1 });
    mocks.dismissNotification.mockResolvedValue({ dismissed: true });
    mocks.cancelNotificationSnooze.mockResolvedValue({ cancelled: true, deleted_tasks: 1 });
    mocks.snoozeNotification.mockResolvedValue({
      task_id: 'task-123',
      run_at: '2026-02-26T00:15:00+00:00',
    });
    mocks.subscribeNotificationsStream.mockImplementation(() => () => {});
  });

  it('keeps the Next page as an SSR-disabled thin wrapper', () => {
    const source = readFileSync(resolve(process.cwd(), 'pages/notifications.tsx'), 'utf8');

    expect(source).toContain("dynamic(() => import('@web/components/notifications/NotificationsRoute'), { ssr: false })");
    expect(source.trim().split('\n')).toHaveLength(3);
  });

  describe('paged notification history', () => {
    type PageRequest = { limit: number; offset: number; only_snoozed?: boolean; signal?: AbortSignal };
    const row = (index: number, snoozed = false) => ({
      id: (snoozed ? 3000 : 2000) - index,
      title: (snoozed ? 'Snoozed ' : 'Active ') + index,
      message: 'Fixture notification', kind: 'reminder_due', severity: 'info',
      created_at: new Date(Date.UTC(2026, 10, 29) - index * 1000).toISOString(),
      dismissed_at: snoozed ? '2026-11-29T01:00:00Z' : null, read_at: null,
    });
    const history = (activeCount: number, snoozedCount = 0) => {
      const active = Array.from({ length: activeCount }, (_, i) => row(i + 1));
      const snoozed = Array.from({ length: snoozedCount }, (_, i) => row(i + 1, true));
      const page = ({ limit, offset, only_snoozed }: PageRequest) => {
        const source = only_snoozed ? snoozed : active;
        const items = source.slice(offset, offset + limit).map(item => ({ ...item }));
        const next = offset + items.length;
        return { items, total: source.length, offset, limit, has_more: next < source.length,
          next_offset: next < source.length ? next : null };
      };
      mocks.listNotifications.mockImplementation(async request => page(request));
      return { active, snoozed, page };
    };
    const controls = (title: string) => within(screen.getByText(title, { selector: 'h2' }).closest('li')!);
    // A full page has hundreds of row actions. Check the name on the target button.
    const historyButton = (label: string | RegExp) => {
      const button = screen.getByText(label, { selector: 'button' });
      expect(button).toHaveAccessibleName(label);
      return button;
    };
    const more = (snoozed = false) => historyButton(snoozed ? 'Load more snoozed notifications' : 'Load more notifications');
    const showSnoozed = () => historyButton(/Show snoozed/);

    it('reaches and acts on row 101 in each list with independent bounded requests', async () => {
      const user = userEvent.setup();
      history(101, 101);
      render(<NotificationsPage />);
      await screen.findByText('Active 1');
      expect(screen.queryByText('Active 101')).toBeNull();
      expect(mocks.listNotifications).toHaveBeenCalledTimes(2);
      await user.click(more());
      await user.click(controls('Active 101').getByRole('button', { name: 'Mark read' }));
      expect(mocks.markNotificationsRead).toHaveBeenCalledWith([1899]);
      expect(mocks.listNotifications).toHaveBeenCalledTimes(3);
      await user.click(showSnoozed());
      expect(screen.queryByText('Snoozed 101')).toBeNull();
      await user.click(more(true));
      await user.click(controls('Snoozed 101').getByRole('button', { name: 'Cancel snooze' }));
      expect(mocks.cancelNotificationSnooze).toHaveBeenCalledWith(2899);
      expect(mocks.listNotifications.mock.calls.map(([p]) => [p.only_snoozed ?? false, p.offset, p.limit])).toEqual([
        [false, 0, 100], [true, 0, 100], [false, 100, 100], [true, 100, 100],
      ]);
    });

    it.each([false, true])('keeps a failed page local to its list and accepts a keyboard retry (snoozed %s)', async snoozed => {
      const user = userEvent.setup();
      const { page } = history(101, 101);
      let fail!: (error: Error) => void;
      let attempts = 0;
      mocks.listNotifications.mockImplementation((p: PageRequest) => {
        if (Boolean(p.only_snoozed) === snoozed && p.offset === 100 && ++attempts === 1) {
          return new Promise((_resolve, reject) => { fail = reject; });
        }
        return Promise.resolve(page(p));
      });
      render(<NotificationsPage />);
      await screen.findByText('Active 1');
      await user.click(showSnoozed());
      await user.click(more(!snoozed));
      expect(screen.getByText(snoozed ? 'Active 101' : 'Snoozed 101')).toBeInTheDocument();
      more(snoozed).focus();
      await user.keyboard('{Enter}');
      const label = snoozed ? 'snoozed notifications' : 'notifications';
      const pending = historyButton('Loading more ' + label + '…');
      expect(pending).toHaveAttribute('aria-disabled', 'true');
      await user.keyboard('{Enter}');
      expect(attempts).toBe(1);
      await act(async () => fail(new Error('Page temporarily unavailable')));
      expect(screen.getByText(/Page temporarily unavailable/)).toBeInTheDocument();
      expect(screen.getByText('Active 1')).toBeInTheDocument();
      const retry = historyButton('Retry loading ' + label);
      expect(retry).toHaveFocus();
      await user.keyboard('{Enter}');
      expect(await screen.findByText(snoozed ? 'Snoozed 101' : 'Active 101')).toBeInTheDocument();
      expect(attempts).toBe(2);
    });

    it('retains expanded history through duplicate live events and an authoritative refresh', async () => {
      const user = userEvent.setup();
      const { active } = history(205);
      const view = render(<NotificationsPage />);
      await screen.findByText('Active 1');
      await user.click(more());
      expect(screen.getByText('Active 200')).toBeInTheDocument();
      const fresh = row(0);
      active.unshift(fresh);
      const event = { event: 'notification', id: fresh.id, payload: { ...fresh, notification_id: fresh.id } };
      mocks.lifecycle.events = [{ sequence: 1, event }, { sequence: 2, event }];
      view.rerender(<NotificationsPage />);
      expect(screen.getAllByText('Active 0')).toHaveLength(1);
      expect(screen.getByText('Active 200')).toBeInTheDocument();
      mocks.lifecycle.events.push({ sequence: 3, event: { event: 'notifications_coalesced' } });
      mocks.lifecycle.events = [...mocks.lifecycle.events];
      view.rerender(<NotificationsPage />);
      await waitFor(() => expect(mocks.listNotifications.mock.calls.filter(([p]) => !p.only_snoozed && p.offset === 0)).toHaveLength(2));
      await user.click(more());
      expect(await screen.findByText('Active 205')).toBeInTheDocument();
      expect(screen.getAllByText('Active 200')).toHaveLength(1);
      expect(mocks.listNotifications.mock.calls.every(([p]) => p.limit <= 100)).toBe(true);
    });

    it('continues at the corrected offset after moving and removing loaded rows', async () => {
      const user = userEvent.setup();
      const { active, snoozed } = history(102, 101);
      mocks.snoozeNotification.mockImplementation(async (id: number) => {
        const [moved] = active.splice(active.findIndex(item => item.id === id), 1);
        snoozed.unshift({ ...moved, dismissed_at: '2026-11-29T01:00:00Z' });
        return { run_at: '2026-11-29T01:15:00Z' };
      });
      mocks.dismissNotification.mockImplementation(async (id: number) => {
        active.splice(active.findIndex(item => item.id === id), 1);
        return { dismissed: true };
      });
      render(<NotificationsPage />);
      await screen.findByText('Active 1');
      await user.click(controls('Active 1').getByRole('button', { name: 'Snooze 15m' }));
      await user.click(controls('Active 2').getByRole('button', { name: 'Dismiss' }));
      await user.click(more());
      expect(screen.getByText('Active 101')).toBeInTheDocument();
      expect(screen.getByText('Active 102')).toBeInTheDocument();
      expect(screen.queryByText('Active 2')).toBeNull();
      await user.click(showSnoozed());
      await user.click(more(true));
      expect(screen.getAllByText('Active 1')).toHaveLength(1);
      expect(screen.getByText('Snoozed 101')).toBeInTheDocument();
    });

    it('rechecks an in-flight continuation when a dismissal shifts its offset', async () => {
      const user = userEvent.setup();
      const { active, page } = history(103);
      let finish!: () => void;
      mocks.listNotifications.mockImplementation((p: PageRequest) => {
        if (!p.only_snoozed && p.offset === 100) {
          return new Promise(resolve => { finish = () => resolve(page(p)); });
        }
        return Promise.resolve(page(p));
      });
      mocks.dismissNotification.mockImplementation(async (id: number) => {
        active.splice(active.findIndex(item => item.id === id), 1);
        return { dismissed: true };
      });
      render(<NotificationsPage />);
      await screen.findByText('Active 1');
      await user.click(more());
      await user.click(controls('Active 1').getByRole('button', { name: 'Dismiss' }));
      await act(async () => finish());
      expect(await screen.findByText('Active 101')).toBeInTheDocument();
      expect(screen.getAllByText('Active 103')).toHaveLength(1);
      expect(screen.queryByText('Active 1')).toBeNull();
      expect(mocks.listNotifications).toHaveBeenCalledWith(expect.objectContaining({ offset: 99, limit: 100 }));
    });

    it('repairs the loaded prefix if another device removes a row before the next page', async () => {
      const user = userEvent.setup();
      const { active } = history(102);
      render(<NotificationsPage />);
      await screen.findByText('Active 1');
      active.shift();
      await user.click(more());
      expect(await screen.findByText('Active 101')).toBeInTheDocument();
      expect(screen.getByText('Active 102')).toBeInTheDocument();
      expect(screen.queryByText('Active 1')).toBeNull();
      expect(mocks.listNotifications.mock.calls.every(([p]) => p.limit <= 100)).toBe(true);
    });

    it('keeps previously seen IDs through a burst without fetching the whole account', async () => {
      const user = userEvent.setup();
      const { active } = history(205);
      render(<NotificationsPage />);
      await screen.findByText('Active 1');
      await user.click(more());
      active.unshift(...Array.from({ length: 250 }, (_, index) => row(index - 250)));
      const before = mocks.listNotifications.mock.calls.length;
      await user.click(historyButton('Refresh'));
      expect(await screen.findByText('Active -250')).toBeInTheDocument();
      expect(screen.getAllByText('Active 200')).toHaveLength(1);
      expect(mocks.listNotifications.mock.calls.slice(before).filter(([p]) => !p.only_snoozed)
        .map(([p]) => [p.offset, p.limit])).toEqual([[0, 100], [100, 100]]);
      await user.click(more());
      expect(screen.getByText('Active -1')).toBeInTheDocument();
      expect(screen.getAllByText('Active 1')).toHaveLength(1);
      expect(screen.getAllByText('Active 200')).toHaveLength(1);
    });

    it('refreshes expanded active and snoozed rows after another client moves and cancels them', async () => {
      const user = userEvent.setup();
      const { active, snoozed } = history(101, 101);
      render(<NotificationsPage />);
      await screen.findByText('Active 1');
      await user.click(more());
      await user.click(showSnoozed());
      await user.click(more(true));
      const moved = active.pop()!;
      snoozed.splice(1, 1);
      snoozed.push({ ...moved, dismissed_at: '2026-11-29T01:00:00Z' });
      await user.click(historyButton('Refresh'));
      await waitFor(() => expect(controls('Active 101').getByRole('button', { name: 'Cancel snooze' })).toBeInTheDocument());
      expect(screen.getAllByText('Active 101')).toHaveLength(1);
      expect(screen.getByText('Snoozed 101')).toBeInTheDocument();
      expect(screen.queryByText('Snoozed 2')).toBeNull();
    });

    it.each(['success', 'failure'])('discards an old account\'s pending next-page %s', async outcome => {
      const user = userEvent.setup();
      const { page } = history(101);
      let finish!: () => void;
      let signal!: AbortSignal;
      mocks.listNotifications.mockImplementation((p: PageRequest) => {
        if (p.offset === 0) return Promise.resolve(page(p));
        signal = p.signal!;
        return new Promise((resolve, reject) => {
          finish = () => outcome === 'success' ? resolve(page(p)) : reject(new Error('Old account failed'));
        });
      });
      const view = render(<NotificationsPage />);
      await screen.findByText('Active 1');
      await user.click(more());
      mocks.lifecycle.scopeKey = 'notifications:server-a:user-b';
      mocks.listNotifications.mockImplementation(async (p: PageRequest) => ({
        items: p.only_snoozed ? [] : [{ ...row(0), title: 'Replacement account' }], total: p.only_snoozed ? 0 : 1,
      }));
      view.rerender(<NotificationsPage />);
      await screen.findByText('Replacement account');
      expect(signal.aborted).toBe(true);
      await act(async () => finish());
      expect(screen.queryByText('Old account failed')).toBeNull();
      expect(screen.queryByText('Active 101')).toBeNull();
      expect(screen.queryByRole('button', { name: 'Retry loading notifications' })).toBeNull();
    });
  });

  it('renders unread count and marks notification read', async () => {
    const user = userEvent.setup();

    render(<NotificationsPage />);

    expect(await screen.findByText('Unread: 2')).toBeInTheDocument();
    const markReadButton = await screen.findByRole('button', { name: 'Mark read' });
    await user.click(markReadButton);

    await waitFor(() => {
      expect(mocks.markNotificationsRead).toHaveBeenCalledWith([101]);
    });
    expect(screen.getByText('Unread: 1')).toBeInTheDocument();
  });

  it.each(['Mark read', 'Dismiss', 'Snooze 15m'])('reconciles the shared unread count after %s', async (action) => {
    render(<NotificationsPage />);
    await userEvent.click(await screen.findByRole('button', { name: action }));
    expect(mocks.refreshUnreadCount).toHaveBeenCalledOnce();
    expect(mocks.refreshUnreadCount).toHaveBeenCalledWith(true);
  });

  it('refreshes both the list and the shared unread count on demand', async () => {
    render(<NotificationsPage />);
    await screen.findByText('Job failed');
    await userEvent.click(screen.getByRole('button', { name: 'Refresh' }));
    expect(mocks.refreshUnreadCount).toHaveBeenCalledOnce();
    expect(mocks.listNotifications).toHaveBeenCalledTimes(4);
  });

  it('reconciles without a decrement when the server already marked the item read', async () => {
    mocks.markNotificationsRead.mockResolvedValue({ updated: 0 });
    render(<NotificationsPage />);
    await userEvent.click(await screen.findByRole('button', { name: 'Mark read' }));
    expect(mocks.refreshUnreadCount).toHaveBeenCalledWith(false);
    expect(screen.getByText('Unread: 2')).toBeInTheDocument();
  });

  it('drops a completed mutation when its account changed before the page rerendered', async () => {
    let resolve!: (result: { updated: number }) => void;
    let current = true;
    mocks.captureAuthority.mockImplementation(() => () => current);
    mocks.markNotificationsRead.mockImplementationOnce(() => new Promise(done => { resolve = done; }));
    render(<NotificationsPage />);
    await userEvent.click(await screen.findByRole('button', { name: 'Mark read' }));
    current = false;
    await act(async () => resolve({ updated: 1 }));
    expect(mocks.refreshUnreadCount).not.toHaveBeenCalled();
    expect(screen.getByRole('button', { name: 'Mark read' })).toBeVisible();
  });

  describe.each(['live', 'fetched'] as const)('%s notification destinations', (delivery) => {
    async function deliver(fields: Record<string, unknown>) {
      const row = { id: 203, title: 'Reminder ready', message: 'Open the matching resource', ...fields };
      mocks.listNotifications.mockImplementation(async ({ only_snoozed }) => {
        const items = delivery === 'fetched' && !only_snoozed ? [row] : [];
        return { items, total: items.length };
      });
      const view = render(<NotificationsPage />);
      await waitFor(() => expect(mocks.listNotifications).toHaveBeenCalledTimes(2));
      if (delivery === 'live') {
        await screen.findByText('No notifications yet.');
        mocks.lifecycle.events = [{
          sequence: 1, event: { event: 'notification', payload: { ...row, notification_id: row.id } },
        }];
        view.rerender(<NotificationsPage />);
      }
      const title = await screen.findByRole('heading', { name: row.title });
      return within(title.closest('li')!);
    }

    it.each([
      ['note', undefined, '/notes'],
      ['document', undefined, '/notes'],
      ['watchlist', undefined, '/watchlists'],
      ['note', '/notes?id=77#entry', '/notes?id=77#entry'],
    ])('acknowledges %s with URL %s and opens %s before a refresh', async (type, url, expected) => {
      const row = await deliver({ link_type: type, link_id: '77', link_url: url });
      await userEvent.click(row.getByRole('button', { name: 'View' }));
      expect(mocks.markNotificationsRead).toHaveBeenCalledWith([203]);
      expect(mocks.push).toHaveBeenCalledWith(expected);
      expect(mocks.listNotifications).toHaveBeenCalledTimes(2);
    });

    it.each([{}, { link_type: 'unknown' }, { link_url: 'https://other.example.test/notes' }])(
      'omits View when there is no supported local destination', async (fields) => {
        const row = await deliver(fields);
        expect(row.queryByRole('button', { name: 'View' })).toBeNull();
        expect(mocks.push).not.toHaveBeenCalled();
      }
    );
  });

  it('updates the inbox from provider-owned stream events without showing a duplicate toast', async () => {
    const view = render(<NotificationsPage />);

    expect(await screen.findByText('Unread: 2')).toBeInTheDocument();

    mocks.lifecycle.latestEvent = {
      event: 'notification',
      id: 102,
      payload: {
        notification_id: 102,
        kind: 'deep_research_completed',
        title: 'Deep research completed',
        message: 'Open the report in Deep Research.',
        severity: 'info',
        created_at: '2026-03-08T01:00:00Z',
      },
    };
    mocks.lifecycle.unreadCount = 3;
    mocks.lifecycle.updatedAt = 2;
    mocks.lifecycle.eventSequence = 1;
    mocks.lifecycle.events = [{ sequence: 1, event: mocks.lifecycle.latestEvent }];
    view.rerender(<NotificationsPage />);

    expect(await screen.findByText('Open the report in Deep Research.')).toBeInTheDocument();
    expect(screen.getByText('Unread: 3')).toBeInTheDocument();
    expect(mocks.showToast).not.toHaveBeenCalled();
  });

  it('does not create an inbox poll or a second notification stream', async () => {
    vi.useFakeTimers();
    render(<NotificationsPage />);

    await act(async () => {
      await vi.advanceTimersByTimeAsync(0);
    });
    expect(mocks.listNotifications).toHaveBeenCalledTimes(2);
    expect(mocks.subscribeNotificationsStream).not.toHaveBeenCalled();

    await act(async () => {
      await vi.advanceTimersByTimeAsync(30_000);
    });
    expect(mocks.listNotifications).toHaveBeenCalledTimes(2);
    expect(mocks.subscribeNotificationsStream).not.toHaveBeenCalled();
    vi.useRealTimers();
  });

  it('refreshes page-specific lists after a provider coalescing event', async () => {
    const view = render(<NotificationsPage />);
    await waitFor(() => expect(mocks.listNotifications).toHaveBeenCalledTimes(2));

    mocks.lifecycle.latestEvent = { event: 'notifications_coalesced', id: 102 };
    mocks.lifecycle.eventSequence = 1;
    mocks.lifecycle.events = [{ sequence: 1, event: mocks.lifecycle.latestEvent }];
    view.rerender(<NotificationsPage />);

    await waitFor(() => expect(mocks.listNotifications).toHaveBeenCalledTimes(4));
  });

  it('renders every provider event delivered in one React batch', async () => {
    const view = render(<NotificationsPage />);
    await screen.findByText('Job failed');
    const first = {
      event: 'notification', id: 102,
      payload: { notification_id: 102, title: 'First event', message: 'First body' },
    };
    const second = {
      event: 'notification', id: 103,
      payload: { notification_id: 103, title: 'Second event', message: 'Second body' },
    };
    mocks.lifecycle.eventSequence = 2;
    mocks.lifecycle.events = [
      { sequence: 1, event: first },
      { sequence: 2, event: second },
    ];
    mocks.lifecycle.latestEvent = second;
    view.rerender(<NotificationsPage />);

    expect(await screen.findByText('First body')).toBeInTheDocument();
    expect(screen.getByText('Second body')).toBeInTheDocument();
  });

  it('accepts sequence one again after a same-scope lifecycle restart', async () => {
    const view = render(<NotificationsPage />);
    await screen.findByText('Job failed');
    mocks.lifecycle.eventSequence = 1;
    mocks.lifecycle.events = [{
      sequence: 1,
      event: { event: 'notification', id: 102, payload: { notification_id: 102, message: 'Before restart' } },
    }];
    view.rerender(<NotificationsPage />);
    expect(await screen.findByText('Before restart')).toBeInTheDocument();

    mocks.lifecycle.lifecycleEpoch = 2;
    mocks.lifecycle.eventSequence = 1;
    mocks.lifecycle.events = [{
      sequence: 1,
      event: { event: 'notification', id: 103, payload: { notification_id: 103, message: 'After restart' } },
    }];
    view.rerender(<NotificationsPage />);

    expect(await screen.findByText('After restart')).toBeInTheDocument();
  });

  it('clears old-account items and ignores delayed list responses after scope change', async () => {
    let resolveOldInbox: ((value: { items: unknown[]; total: number }) => void) | undefined;
    let resolveOldSnoozed: ((value: { items: unknown[]; total: number }) => void) | undefined;
    mocks.listNotifications
      .mockImplementationOnce(() => new Promise((resolve) => { resolveOldInbox = resolve; }))
      .mockImplementationOnce(() => new Promise((resolve) => { resolveOldSnoozed = resolve; }))
      .mockResolvedValue({
        items: [{
          id: 202, kind: 'notification', title: 'New account', message: 'New body',
          severity: 'info', created_at: '2026-07-11T00:00:00Z', read_at: null, dismissed_at: null,
        }],
        total: 1,
      });
    const view = render(<NotificationsPage />);
    await waitFor(() => expect(mocks.listNotifications).toHaveBeenCalledTimes(2));

    mocks.lifecycle.scopeKey = 'notifications:server-a:user-b';
    mocks.lifecycle.unreadCount = 0;
    mocks.lifecycle.updatedAt = 2;
    view.rerender(<NotificationsPage />);
    expect(screen.queryByText('Job failed')).not.toBeInTheDocument();
    expect(await screen.findAllByText('New body')).not.toHaveLength(0);

    resolveOldInbox?.({
      items: [{
        id: 101, kind: 'notification', title: 'Old account', message: 'Old body',
        severity: 'info', created_at: '2026-07-10T00:00:00Z', read_at: null, dismissed_at: null,
      }],
      total: 1,
    });
    resolveOldSnoozed?.({ items: [], total: 0 });
    await act(async () => Promise.resolve());

    expect(screen.queryByText('Old body')).not.toBeInTheDocument();
  });

  it('reports list failures to the shared lifecycle', async () => {
    const failure = Object.assign(new Error('forbidden'), { status: 403 });
    mocks.listNotifications.mockRejectedValue(failure);

    render(<NotificationsPage />);

    await waitFor(() => expect(mocks.reportRequestError).toHaveBeenCalledWith(failure));
    expect(mocks.reportRequestError).toHaveBeenCalledTimes(1);
  });

  it('retries a transient page-list bootstrap with bounded backoff', async () => {
    vi.useFakeTimers();
    const transient = Object.assign(new Error('offline'), { status: 503 });
    mocks.listNotifications
      .mockRejectedValueOnce(transient)
      .mockResolvedValue({ items: [], total: 0 });
    render(<NotificationsPage />);

    await act(async () => {
      await vi.advanceTimersByTimeAsync(0);
    });
    expect(mocks.reportRequestError).toHaveBeenCalledWith(transient);
    expect(mocks.listNotifications).toHaveBeenCalledTimes(2);

    await act(async () => {
      await vi.advanceTimersByTimeAsync(1_199);
    });
    expect(mocks.listNotifications).toHaveBeenCalledTimes(2);

    await act(async () => {
      await vi.advanceTimersByTimeAsync(1);
    });
    expect(mocks.listNotifications).toHaveBeenCalledTimes(4);
    vi.useRealTimers();
  });

  it('reports a failed mutation once without replaying it', async () => {
    const user = userEvent.setup();
    const failure = Object.assign(new Error('offline'), { status: 503 });
    mocks.markNotificationsRead.mockRejectedValue(failure);
    render(<NotificationsPage />);

    await user.click(await screen.findByRole('button', { name: 'Mark read' }));

    await waitFor(() => expect(mocks.reportMutationError).toHaveBeenCalledWith(failure));
    expect(mocks.markNotificationsRead).toHaveBeenCalledTimes(1);
    expect(mocks.reportMutationError).toHaveBeenCalledTimes(1);
    expect(mocks.refreshUnreadCount).not.toHaveBeenCalled();
  });

  it('retries a transient mutation only after one explicit user action', async () => {
    const user = userEvent.setup();
    const failure = Object.assign(new Error('offline'), { status: 503 });
    mocks.markNotificationsRead
      .mockRejectedValueOnce(failure)
      .mockResolvedValueOnce({ updated: 1 });
    render(<NotificationsPage />);

    await user.click(await screen.findByRole('button', { name: 'Mark read' }));
    const retryButton = await screen.findByRole('button', { name: 'Retry action' });

    expect(mocks.markNotificationsRead).toHaveBeenCalledTimes(1);
    await user.click(retryButton);

    await waitFor(() => expect(mocks.markNotificationsRead).toHaveBeenCalledTimes(2));
    expect(screen.queryByRole('button', { name: 'Retry action' })).not.toBeInTheDocument();
    expect(screen.getByText('Unread: 1')).toBeInTheDocument();
  });

  it('keeps retry progress visible and blocks duplicate item mutations', async () => {
    const user = userEvent.setup();
    const failure = Object.assign(new Error('offline'), { status: 503 });
    let resolveRetry: ((value: { updated: number }) => void) | undefined;
    mocks.markNotificationsRead
      .mockRejectedValueOnce(failure)
      .mockImplementationOnce(() => new Promise((resolve) => { resolveRetry = resolve; }));
    render(<NotificationsPage />);

    await user.click(await screen.findByRole('button', { name: 'Mark read' }));
    await user.click(await screen.findByRole('button', { name: 'Retry action' }));

    expect(screen.getByRole('button', { name: 'Retrying...' })).toBeDisabled();
    expect(screen.getByRole('button', { name: 'Mark read' })).toBeDisabled();
    resolveRetry?.({ updated: 1 });
    await waitFor(() => expect(screen.queryByRole('button', { name: 'Retrying...' })).not.toBeInTheDocument());
  });

  it('hides a failed mutation immediately when notification scope changes', async () => {
    const user = userEvent.setup();
    const failure = Object.assign(new Error('offline'), { status: 503 });
    mocks.markNotificationsRead.mockRejectedValueOnce(failure);
    const view = render(<NotificationsPage />);

    await user.click(await screen.findByRole('button', { name: 'Mark read' }));
    expect(await screen.findByRole('button', { name: 'Retry action' })).toBeInTheDocument();

    mocks.lifecycle.scopeKey = 'notifications:server-a:user-b';
    view.rerender(<NotificationsPage />);
    expect(screen.queryByRole('button', { name: 'Retry action' })).not.toBeInTheDocument();
  });

  it('allows a new-scope retry while an old-scope retry is still pending', async () => {
    const user = userEvent.setup();
    const oldFailure = Object.assign(new Error('old account offline'), { status: 503 });
    const newFailure = Object.assign(new Error('new account offline'), { status: 503 });
    let resolveOldRetry: ((value: { updated: number }) => void) | undefined;
    mocks.markNotificationsRead
      .mockRejectedValueOnce(oldFailure)
      .mockImplementationOnce(() => new Promise((resolve) => { resolveOldRetry = resolve; }))
      .mockRejectedValueOnce(newFailure)
      .mockResolvedValueOnce({ updated: 1 });
    const view = render(<NotificationsPage />);

    await user.click(await screen.findByRole('button', { name: 'Mark read' }));
    await user.click(await screen.findByRole('button', { name: 'Retry action' }));
    expect(mocks.markNotificationsRead).toHaveBeenCalledTimes(2);

    mocks.lifecycle.scopeKey = 'notifications:server-a:user-b';
    view.rerender(<NotificationsPage />);
    await user.click(await screen.findByRole('button', { name: 'Mark read' }));
    await user.click(await screen.findByRole('button', { name: 'Retry action' }));

    await waitFor(() => expect(mocks.markNotificationsRead).toHaveBeenCalledTimes(4));
    resolveOldRetry?.({ updated: 1 });
  });

  it('suppresses page requests and actions while lifecycle state is terminal', async () => {
    mocks.lifecycle.state = 'unavailable';
    render(<NotificationsPage />);
    await act(async () => Promise.resolve());

    expect(mocks.listNotifications).not.toHaveBeenCalled();
    expect(mocks.getUnreadCount).not.toHaveBeenCalled();
    expect(mocks.subscribeNotificationsStream).not.toHaveBeenCalled();
    expect(screen.getByRole('button', { name: 'Refresh' })).toBeDisabled();
    expect(screen.queryByText('Loading notifications...')).not.toBeInTheDocument();
  });

  it('disables cached inbox and preference actions while the connection is unverified', async () => {
    const user = userEvent.setup();
    const view = render(<NotificationsPage />);
    await screen.findByRole('button', { name: 'Mark read' });
    await user.click(screen.getByRole('button', { name: 'Preferences' }));
    await screen.findAllByRole('checkbox');

    mocks.lifecycle.state = 'degraded';
    mocks.lifecycle.connectionVerified = false;
    view.rerender(<NotificationsPage />);
    const listCalls = mocks.listNotifications.mock.calls.length;
    for (const name of ['Refresh', 'Hide Preferences', 'Mark read', 'Snooze 15m', 'Dismiss']) {
      const button = screen.getByRole('button', { name });
      expect(button).toBeDisabled();
      await user.click(button);
    }
    for (const checkbox of screen.getAllByRole('checkbox')) {
      expect(checkbox).toBeDisabled();
      await user.click(checkbox);
    }
    expect(mocks.listNotifications).toHaveBeenCalledTimes(listCalls);
    expect(mocks.getNotificationPreferences).toHaveBeenCalledTimes(1);
    expect(mocks.updateNotificationPreferences).not.toHaveBeenCalled();
    expect(mocks.markNotificationsRead).not.toHaveBeenCalled();
    expect(mocks.snoozeNotification).not.toHaveBeenCalled();
    expect(mocks.dismissNotification).not.toHaveBeenCalled();
  });

  it('ignores preferences that finish after verification is lost and permits a fresh read on recovery', async () => {
    const user = userEvent.setup();
    let resolvePreferences!: (value: Record<string, unknown>) => void;
    mocks.getNotificationPreferences.mockImplementationOnce(() => new Promise((resolve) => {
      resolvePreferences = resolve;
    }));
    const view = render(<NotificationsPage />);
    await user.click(screen.getByRole('button', { name: 'Preferences' }));
    mocks.lifecycle.state = 'degraded';
    mocks.lifecycle.connectionVerified = false;
    view.rerender(<NotificationsPage />);
    await act(async () => resolvePreferences({ reminder_enabled: false }));
    expect(screen.queryByRole('checkbox')).not.toBeInTheDocument();

    mocks.lifecycle.state = 'active';
    mocks.lifecycle.connectionVerified = true;
    view.rerender(<NotificationsPage />);
    await user.click(screen.getByRole('button', { name: 'Hide Preferences' }));
    await user.click(screen.getByRole('button', { name: 'Preferences' }));
    await screen.findAllByRole('checkbox');
    expect(mocks.getNotificationPreferences).toHaveBeenCalledTimes(2);
  });

  it('ignores a late mutation result across outage and recovery without replaying it', async () => {
    const user = userEvent.setup();
    let resolveMarkRead!: (value: { updated: number }) => void;
    mocks.markNotificationsRead.mockImplementationOnce(() => new Promise((resolve) => {
      resolveMarkRead = resolve;
    }));
    const view = render(<NotificationsPage />);
    await user.click(await screen.findByRole('button', { name: 'Mark read' }));
    mocks.lifecycle.state = 'degraded';
    mocks.lifecycle.connectionVerified = false;
    view.rerender(<NotificationsPage />);
    mocks.lifecycle.state = 'active';
    mocks.lifecycle.connectionVerified = true;
    view.rerender(<NotificationsPage />);
    await waitFor(() => expect(mocks.listNotifications).toHaveBeenCalledTimes(4));
    await act(async () => resolveMarkRead({ updated: 1 }));
    expect(screen.getByRole('button', { name: 'Mark read' })).toBeEnabled();
    expect(screen.getByText('Unread: 2')).toBeInTheDocument();
    expect(mocks.markNotificationsRead).toHaveBeenCalledTimes(1);
  });

  it.each([
    ['connecting', 'Connecting to notifications'],
    ['degraded', 'Notifications are reconnecting'],
    ['auth-required', 'Sign in again to view notifications'],
    ['unavailable', 'Notifications unavailable for this account'],
  ] as const)('renders the %s recovery state on direct navigation', async (state, copy) => {
    mocks.lifecycle.state = state;
    render(<NotificationsPage />);
    expect(await screen.findByText(copy)).toBeInTheDocument();
  });

  it('makes exactly one explicit retry from degraded inbox state', async () => {
    const user = userEvent.setup();
    mocks.lifecycle.state = 'degraded';
    render(<NotificationsPage />);

    await user.click(await screen.findByRole('button', { name: 'Try again' }));

    expect(mocks.tryAgain).toHaveBeenCalledTimes(1);
  });

  it('opens the existing sign-in flow from auth-required state', async () => {
    const user = userEvent.setup();
    mocks.lifecycle.state = 'auth-required';
    render(<NotificationsPage />);

    await user.click(await screen.findByRole('button', { name: 'Open sign in' }));

    expect(mocks.push).toHaveBeenCalledWith('/login');
    expect(mocks.refreshPermissions).not.toHaveBeenCalled();
  });

  it('marks a retained unread count as stale while notifications are degraded', async () => {
    mocks.lifecycle.state = 'degraded';
    render(<NotificationsPage />);

    expect(await screen.findByText('Unread: 2')).toBeInTheDocument();
    expect(screen.getByText(/Last updated before the connection was lost/)).toBeInTheDocument();
  });

  it('shows snoozed notifications instead of the empty state when only snoozed items remain', async () => {
    const calls: Array<{ include_archived?: boolean; only_snoozed?: boolean }> = [];
    mocks.listNotifications.mockImplementation((
      {
        include_archived,
        only_snoozed,
      }: { include_archived?: boolean; only_snoozed?: boolean } = {}
    ) => {
      calls.push({ include_archived, only_snoozed });
      return Promise.resolve({
        items: only_snoozed
          ? [
              {
                id: 201,
                kind: 'reminder_due',
                title: 'Snoozed item',
                message: 'Will return later.',
                severity: 'info',
                created_at: '2026-02-26T00:00:00+00:00',
                read_at: null,
                dismissed_at: '2026-02-26T00:05:00+00:00',
                snooze_until: '2026-02-26T00:20:00+00:00',
              },
            ]
          : [],
        total: 1,
      });
    });
    mocks.getUnreadCount.mockResolvedValue({ unread_count: 0 });
    const user = userEvent.setup();

    render(<NotificationsPage />);

    expect(await screen.findByRole('button', { name: 'Show snoozed (1)' })).toBeInTheDocument();
    expect(screen.queryByText('No notifications yet.')).not.toBeInTheDocument();

    await user.click(screen.getByRole('button', { name: 'Show snoozed (1)' }));

    expect(await screen.findByText('Snoozed item')).toBeInTheDocument();
    expect(calls).toContainEqual(expect.objectContaining({ include_archived: true, only_snoozed: true }));
  });

  it('does not treat dismissed-only archived notifications as snoozed without an active reminder', async () => {
    mocks.listNotifications.mockImplementation(({ only_snoozed }: { only_snoozed?: boolean } = {}) =>
      Promise.resolve({
        items: only_snoozed ? [] : [],
        total: 1,
      })
    );
    mocks.getUnreadCount.mockResolvedValue({ unread_count: 0 });

    render(<NotificationsPage />);

    expect(await screen.findByText('No notifications yet.')).toBeInTheDocument();
    expect(screen.queryByRole('button', { name: 'Show snoozed (1)' })).not.toBeInTheDocument();
  });

  it('moves a notification into the snoozed section immediately after snoozing', async () => {
    const user = userEvent.setup();

    render(<NotificationsPage />);

    expect(await screen.findByText('Job failed')).toBeInTheDocument();

    await user.click(screen.getByRole('button', { name: 'Snooze 15m' }));

    await waitFor(() => {
      expect(mocks.snoozeNotification).toHaveBeenCalledWith(101, 15);
    });
    expect(screen.queryByText('Job failed')).not.toBeInTheDocument();
    expect(screen.getByText('Unread: 1')).toBeInTheDocument();
    expect(screen.getByRole('button', { name: 'Show snoozed (1)' })).toBeInTheDocument();
  });

  it('cancels a snoozed reminder from the snoozed view', async () => {
    mocks.listNotifications.mockImplementation(({ only_snoozed }: { only_snoozed?: boolean } = {}) =>
      Promise.resolve({
        items: only_snoozed
          ? [
              {
                id: 401,
                kind: 'reminder_due',
                title: 'Cancel me',
                message: 'This should go away.',
                severity: 'info',
                created_at: '2026-02-26T00:00:00+00:00',
                read_at: null,
                dismissed_at: '2026-02-26T00:05:00+00:00',
                snooze_until: '2026-02-26T00:20:00+00:00',
              },
            ]
          : [],
        total: 1,
      })
    );
    mocks.getUnreadCount.mockResolvedValue({ unread_count: 0 });
    const user = userEvent.setup();

    render(<NotificationsPage />);

    await user.click(await screen.findByRole('button', { name: 'Show snoozed (1)' }));
    await user.click(await screen.findByRole('button', { name: 'Cancel snooze' }));

    await waitFor(() => {
      expect(mocks.cancelNotificationSnooze).toHaveBeenCalledWith(401);
    });
    expect(screen.queryByText('Cancel me')).not.toBeInTheDocument();
  });

  it('shows an unavailable state when notification preferences fail to load', async () => {
    const user = userEvent.setup();
    mocks.getNotificationPreferences.mockRejectedValueOnce(new Error('preferences unavailable'));

    render(<NotificationsPage />);

    expect(await screen.findByText('Unread: 2')).toBeInTheDocument();

    await user.click(screen.getByRole('button', { name: 'Preferences' }));

    expect(
      await screen.findByText('Notification preferences are currently unavailable.')
    ).toBeInTheDocument();
    expect(screen.queryByText('Loading preferences...')).not.toBeInTheDocument();
  });

  it('stops preference retries when the lifecycle becomes terminal', async () => {
    const user = userEvent.setup();
    mocks.getNotificationPreferences.mockRejectedValueOnce(new Error('preferences unavailable'));
    const view = render(<NotificationsPage />);

    await user.click(await screen.findByRole('button', { name: 'Preferences' }));
    const retryButton = await screen.findByRole('button', { name: 'Retry' });
    expect(mocks.getNotificationPreferences).toHaveBeenCalledTimes(1);

    mocks.lifecycle.state = 'unavailable';
    view.rerender(<NotificationsPage />);

    expect(retryButton).toBeDisabled();
    await user.click(retryButton);
    expect(mocks.getNotificationPreferences).toHaveBeenCalledTimes(1);
  });

  it('preserves an optimistic unread decrement across lifecycle timestamp changes', async () => {
    const user = userEvent.setup();
    const view = render(<NotificationsPage />);

    await user.click(await screen.findByRole('button', { name: 'Mark read' }));
    expect(screen.getByText('Unread: 1')).toBeInTheDocument();

    mocks.lifecycle.updatedAt = 2;
    view.rerender(<NotificationsPage />);

    expect(screen.getByText('Unread: 1')).toBeInTheDocument();
  });

  it('disables preference toggles while a save is in flight and ignores duplicate clicks', async () => {
    const user = userEvent.setup();
    let resolveUpdate:
      | ((value: {
          user_id: string;
          reminder_enabled: boolean;
          job_completed_enabled: boolean;
          job_failed_enabled: boolean;
          updated_at: string;
        }) => void)
      | null = null;

    mocks.updateNotificationPreferences.mockImplementationOnce(
      () =>
        new Promise((resolve) => {
          resolveUpdate = resolve;
        })
    );

    render(<NotificationsPage />);

    expect(await screen.findByText('Unread: 2')).toBeInTheDocument();

    await user.click(screen.getByRole('button', { name: 'Preferences' }));

    const [jobCompletedToggle] = await screen.findAllByRole('checkbox');

    await user.click(jobCompletedToggle);

    await waitFor(() => {
      expect(mocks.updateNotificationPreferences).toHaveBeenCalledTimes(1);
      expect(jobCompletedToggle).toBeDisabled();
    });

    await user.click(jobCompletedToggle);

    expect(mocks.updateNotificationPreferences).toHaveBeenCalledTimes(1);

    resolveUpdate?.({
      user_id: 'user-1',
      reminder_enabled: true,
      job_completed_enabled: false,
      job_failed_enabled: true,
      updated_at: '2026-04-02T00:01:00Z',
    });

    await waitFor(() => {
      expect(jobCompletedToggle).not.toBeDisabled();
      expect(jobCompletedToggle).not.toBeChecked();
    });
  });

  describe('new sign-in alerts', () => {
    const signIn = {
      id: 201,
      kind: 'new_sign_in',
      title: 'New sign-in to your account',
      message: 'Chrome on macOS signed in.',
      severity: 'warning',
      created_at: '2026-11-25T14:00:00+00:00',
      read_at: null,
      dismissed_at: null,
      link_url: '/settings/sessions',
    };
    const protectedError = { status: 403, errorCode: 'new_sign_in_protected', message: 'protected' };
    const useSignIn = () =>
      mocks.listNotifications.mockImplementation(({ only_snoozed }: { only_snoozed?: boolean } = {}) =>
        Promise.resolve({ items: only_snoozed ? [] : [signIn], total: 1 })
      );

    it('a refused_ids response leaves the alert unread and the unread count unchanged', async () => {
      const user = userEvent.setup();
      useSignIn();
      mocks.markNotificationsRead.mockResolvedValue({ updated: 0, refused_ids: [201] });
      render(<NotificationsPage />);
      await user.click(await screen.findByRole('button', { name: 'Mark read' }));
      await waitFor(() => expect(mocks.markNotificationsRead).toHaveBeenCalledWith([201]));
      expect(screen.getByText('Unread: 2')).toBeInTheDocument();
      expect(screen.getByRole('button', { name: 'Mark read' })).toBeInTheDocument();
    });

    it('a 403 new_sign_in_protected shows the explanation toast, leaves the item unread, does not call reportMutationError, and View still navigates', async () => {
      const user = userEvent.setup();
      useSignIn();
      mocks.markNotificationsRead.mockRejectedValue(protectedError);
      render(<NotificationsPage />);
      await user.click(await screen.findByRole('button', { name: 'View' }));
      await waitFor(() => expect(mocks.push).toHaveBeenCalledWith('/settings/sessions'));
      expect(mocks.showToast).toHaveBeenCalledWith(
        expect.objectContaining({ variant: 'warning', description: expect.stringContaining('24 hours') })
      );
      expect(mocks.reportMutationError).not.toHaveBeenCalled();
      expect(screen.getByText('Unread: 2')).toBeInTheDocument();
      expect(screen.getByRole('button', { name: 'Mark read' })).toBeInTheDocument();
      expect(screen.queryByText(/Failed to mark/)).toBeNull();
    });

    it('Dismiss answered 403 new_sign_in_protected does not call reportMutationError', async () => {
      const user = userEvent.setup();
      useSignIn();
      mocks.dismissNotification.mockRejectedValue(protectedError);
      render(<NotificationsPage />);
      await user.click(await screen.findByRole('button', { name: 'Dismiss' }));
      await waitFor(() => expect(mocks.showToast).toHaveBeenCalledWith(expect.objectContaining({ variant: 'warning' })));
      expect(mocks.reportMutationError).not.toHaveBeenCalled();
      expect(screen.getByText('New sign-in to your account')).toBeInTheDocument();
      expect(screen.queryByText(/Failed to dismiss/)).toBeNull();
    });

    it('an ordinary mark-read failure still calls reportMutationError', async () => {
      const user = userEvent.setup();
      useSignIn();
      const failure = Object.assign(new Error('offline'), { status: 503 });
      mocks.markNotificationsRead.mockRejectedValue(failure);
      render(<NotificationsPage />);
      await user.click(await screen.findByRole('button', { name: 'Mark read' }));
      await waitFor(() => expect(mocks.reportMutationError).toHaveBeenCalledWith(failure));
    });

    it('no Snooze button on a new_sign_in item', async () => {
      useSignIn();
      render(<NotificationsPage />);
      await screen.findByText('New sign-in to your account');
      expect(screen.queryByRole('button', { name: /Snooze/ })).toBeNull();
    });
  });
});
