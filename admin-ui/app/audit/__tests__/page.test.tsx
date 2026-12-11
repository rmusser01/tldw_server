/* @vitest-environment jsdom */
import type { ReactNode } from 'react';
import { describe, it, expect, vi, beforeEach, afterEach } from 'vitest';
import { act, fireEvent, render, screen, waitFor, cleanup } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import AuditPage from '../page';
import { api } from '@/lib/api-client';
import { formatAxeViolations, getCriticalAndSeriousAxeViolations } from '@/test-utils/axe';
import { getScopedItem, setScopedItem } from '@/lib/scoped-storage';

const toastSuccessMock = vi.hoisted(() => vi.fn());
const toastErrorMock = vi.hoisted(() => vi.fn());
const routerMock = vi.hoisted(() => ({ replace: vi.fn(), realUrl: false, query: '' }));
const orgContext = vi.hoisted(() => ({ selectedOrg: null as { id: number } | null }));

vi.mock('@/components/PermissionGuard', () => ({
  PermissionGuard: ({ children }: { children: ReactNode }) => <>{children}</>,
  default: ({ children }: { children: ReactNode }) => <>{children}</>,
}));

vi.mock('@/components/ResponsiveLayout', () => ({
  ResponsiveLayout: ({ children }: { children: ReactNode }) => (
    <div data-testid="layout">{children}</div>
  ),
}));

vi.mock('@/components/OrgContextSwitcher', () => ({
  useOrgContext: () => orgContext,
  OrgContextSwitcher: () => <div data-testid="org-switcher" />,
}));

vi.mock('next/navigation', () => ({
  usePathname: () => '/audit',
  useSearchParams: () => new URLSearchParams(routerMock.query),
  useRouter: () => ({
    push: vi.fn(),
    replace: routerMock.replace,
    prefetch: vi.fn(),
  }),
}));

vi.mock('@/components/ui/toast', () => ({
  useToast: () => ({
    success: toastSuccessMock,
    error: toastErrorMock,
  }),
}));

vi.mock('@/lib/use-url-state', async () => {
  const React = await import('react');
  const actual = await vi.importActual<typeof import('@/lib/use-url-state')>('@/lib/use-url-state');
  return {
    useUrlMultiState: <T extends Record<string, string>>(defaults: T) => {
      const urlState = actual.useUrlMultiState(defaults);
      const [value, setValue] = React.useState<T>(defaults);
      const update = (updates: Partial<T>) => {
        setValue((previous) => ({ ...previous, ...updates }));
      };
      const clear = () => setValue(defaults);
      return routerMock.realUrl ? urlState : [value, update, clear] as const;
    },
    useUrlPagination: () => {
      const pagination = actual.useUrlPagination();
      const [page, setPage] = React.useState(1);
      const [pageSize, setPageSize] = React.useState(20);
      return routerMock.realUrl ? pagination : {
        page,
        pageSize,
        setPage,
        setPageSize,
        resetPagination: () => setPage(1),
      };
    },
  };
});

vi.mock('@/lib/api-client', () => ({
  api: {
    getAuditLogs: vi.fn(),
    testNotification: vi.fn(),
    getUsersPage: vi.fn(),
  },
}));

type ApiMock = {
  getAuditLogs: ReturnType<typeof vi.fn>;
  testNotification: ReturnType<typeof vi.fn>;
  getUsersPage: ReturnType<typeof vi.fn>;
};

const apiMock = api as unknown as ApiMock;
let createObjectURLMock: ReturnType<typeof vi.fn>;
let revokeObjectURLMock: ReturnType<typeof vi.fn>;
let anchorClickSpy: ReturnType<typeof vi.spyOn>;

const baseEntry = {
  id: 'evt-1',
  timestamp: '2026-02-17T10:00:00Z',
  user_id: 42,
  action: 'user.create',
  resource: 'user',
  details: { username: 'alice' },
};

beforeEach(() => {
  document.cookie = 'admin_session=12345678-0000-4000-8000-000000000001; path=/';
  routerMock.realUrl = false;
  routerMock.query = '';
  orgContext.selectedOrg = null;
  window.localStorage.clear();
  toastSuccessMock.mockReset();
  toastErrorMock.mockReset();
  createObjectURLMock = vi.fn(() => 'blob:compliance-report');
  revokeObjectURLMock = vi.fn();
  Object.defineProperty(window.URL, 'createObjectURL', {
    configurable: true,
    writable: true,
    value: createObjectURLMock,
  });
  Object.defineProperty(window.URL, 'revokeObjectURL', {
    configurable: true,
    writable: true,
    value: revokeObjectURLMock,
  });
  anchorClickSpy = vi.spyOn(HTMLAnchorElement.prototype, 'click').mockImplementation(() => {});

  apiMock.getAuditLogs.mockResolvedValue({
    entries: [baseEntry],
    total: 1,
    limit: 20,
    offset: 0,
  });
  apiMock.testNotification.mockResolvedValue({});
  apiMock.getUsersPage.mockResolvedValue({
    items: [{ id: 1, username: 'admin', role: 'admin' }],
    total: 1,
    limit: 200,
    page: 1,
    pages: 1,
  });
});

afterEach(() => {
  cleanup();
  anchorClickSpy.mockRestore();
  vi.resetAllMocks();
});

describe('AuditPage', () => {
  it('has no critical/serious axe violations in the default state', async () => {
    const { container } = render(<AuditPage />);
    await screen.findByText('Audit Logs');

    const violations = await getCriticalAndSeriousAxeViolations(container);
    expect(violations, formatAxeViolations(violations)).toEqual([]);
  });

  it('supports saved search save, apply, and delete', async () => {
    const user = userEvent.setup();
    render(<AuditPage />);

    expect(await screen.findByText('Audit Logs')).toBeInTheDocument();

    await user.type(screen.getByLabelText('Action (exact or prefix*)'), 'user.create');
    await user.type(screen.getByLabelText('Saved search name'), 'Create events');
    await user.click(screen.getByRole('button', { name: 'Save Current Filters' }));

    await waitFor(() => {
      const persisted = getScopedItem('admin.audit.saved-searches.v1');
      expect(persisted).toContain('Create events');
      expect(persisted).toContain('user.create');
    });

    await user.click(screen.getByRole('button', { name: 'Clear Filters' }));
    await user.click(screen.getByRole('button', { name: 'Create events' }));

    await waitFor(() => {
      expect(apiMock.getAuditLogs).toHaveBeenLastCalledWith(
        expect.objectContaining({
          action: 'user.create',
        })
      );
    });

    await user.click(screen.getByRole('button', { name: 'Delete saved search Create events' }));
    expect(screen.queryByRole('button', { name: 'Create events' })).not.toBeInTheDocument();
  });

  it('alerts on pattern when enabled saved search finds a new event', async () => {
    const savedSearches = [
      {
        id: 'saved-1',
        name: 'Failed logins',
        filters: {
          user: '',
          action: 'login.failed',
          resource: '',
          start: '',
          end: '',
        },
        alertOnPattern: true,
        createdAt: '2026-02-17T09:00:00Z',
        updatedAt: '2026-02-17T09:00:00Z',
        lastMatchedEventId: 'evt-1',
      },
    ];
    setScopedItem('admin.audit.saved-searches.v1', JSON.stringify(savedSearches));

    apiMock.getAuditLogs.mockImplementation(async (params?: Record<string, string>) => {
      if (params?.action === 'login.failed') {
        return {
          entries: [
            {
              id: 'evt-2',
              timestamp: '2026-02-17T11:00:00Z',
              user_id: 99,
              action: 'login.failed',
              resource: 'auth',
              details: {},
            },
          ],
          total: 2,
          limit: 1,
          offset: 0,
        };
      }
      return {
        entries: [baseEntry],
        total: 1,
        limit: 20,
        offset: 0,
      };
    });

    render(<AuditPage />);

    await waitFor(() => {
      expect(toastSuccessMock).toHaveBeenCalledWith(
        'Audit pattern matched',
        'Failed logins found new matching events (2).'
      );
    });
    expect(apiMock.testNotification).toHaveBeenCalled();
  });

  it.each([
    ['Destructive Actions', { action_group: 'destructive' }],
    ['Login Events', { action_group: 'login' }],
    ['Admin Actions Only', { action_group: 'admin' }],
    ['Admin Users', { admin_users_only: 'true' }],
    ['API Key Activity', { resource: 'api_key' }],
  ])('requests the server-filtered page and count for %s', async (label, filter) => {
    orgContext.selectedOrg = { id: 41 };
    apiMock.getAuditLogs.mockResolvedValue({ entries: [baseEntry], total: 45 });
    render(<AuditPage />);
    fireEvent.click(await screen.findByRole('button', { name: String(label) }));
    await waitFor(() => expect(apiMock.getAuditLogs).toHaveBeenLastCalledWith({
      ...filter as object, limit: '20', offset: '0', org_id: '41',
    }));
    expect(await screen.findByText(/45 records found/)).toBeInTheDocument();
    fireEvent.click(screen.getByRole('button', { name: 'Go to next page' }));
    await waitFor(() => expect(apiMock.getAuditLogs).toHaveBeenLastCalledWith({
      ...filter as object, limit: '20', offset: '20', org_id: '41',
    }));
    expect(apiMock.getUsersPage).not.toHaveBeenCalled();
  });

  it('writes the preset and page reset in one real router navigation', async () => {
    routerMock.realUrl = true;
    routerMock.query = 'page=3&resource=key';
    render(<AuditPage />);
    fireEvent.click(await screen.findByRole('button', { name: 'Destructive Actions' }));
    expect(routerMock.replace).toHaveBeenCalledTimes(1);
    const [url] = routerMock.replace.mock.calls[0];
    const query = new URL(String(url), 'http://fixture.invalid').searchParams;
    expect(query.get('actionPrefix')).toBe('destructive');
    expect(query.get('resource')).toBe('key');
    expect(query.has('page')).toBe(false);
  });

  it('notifies once for a new scoped destructive match while ignoring unrelated newer events', async () => {
    orgContext.selectedOrg = { id: 41 };
    setScopedItem('admin.audit.saved-searches.v1', JSON.stringify([{
      id: 'deletions', name: 'Deletions', filters: { actionPrefix: 'destructive' },
      alertOnPattern: true, lastMatchedEventId: 'old-match', lastMatchedOrgId: 41,
    }]));
    let latest = 'old-match';
    apiMock.getAuditLogs.mockImplementation(async (params = {}) => {
      const filtered = params.org_id === '41' && params.action_group === 'destructive';
      return { total: 2, entries: [{ ...baseEntry, id: filtered ? latest : 'unrelated' }] };
    });
    const timer = vi.spyOn(window, 'setInterval');
    try {
      render(<AuditPage />);
      await waitFor(() => expect(apiMock.getAuditLogs).toHaveBeenCalledWith({
        org_id: '41', action_group: 'destructive', limit: '1', offset: '0',
      }));
      expect(apiMock.testNotification).not.toHaveBeenCalled();
      const poll = () => {
        const callback = timer.mock.calls.filter(([, interval]) => interval === 60000).at(-1)?.[0];
        if (typeof callback !== 'function') throw new Error('Missing pattern poll');
        callback();
      };
      latest = 'new-match';
      await act(async () => poll());
      await waitFor(() => expect(apiMock.testNotification).toHaveBeenCalledTimes(1));
      await act(async () => poll());
      expect(apiMock.testNotification).toHaveBeenCalledTimes(1);
    } finally {
      timer.mockRestore();
    }
  });

  it('clears rows, detail and export on organization change and ignores a stale failure', async () => {
    const user = userEvent.setup();
    orgContext.selectedOrg = { id: 11 };
    let rejectOld!: (error: Error) => void;
    let resolveNew!: (value: unknown) => void;
    apiMock.getAuditLogs.mockResolvedValueOnce({ entries: [{ ...baseEntry, username: 'former-user' }], total: 1 })
      .mockImplementationOnce(() => new Promise((_resolve, reject) => { rejectOld = reject; }))
      .mockImplementationOnce(() => new Promise((resolve) => { resolveNew = resolve; }));
    const view = render(<AuditPage />);
    await user.click(await screen.findByRole('button', { name: 'View' }));
    expect(screen.getByRole('dialog')).toBeInTheDocument();
    // A refresh can already be running when the operator changes organizations.
    fireEvent.click(screen.getByText('Refresh'));
    orgContext.selectedOrg = { id: 22 };
    view.rerender(<AuditPage />);
    expect(screen.queryByRole('dialog')).not.toBeInTheDocument();
    expect(screen.queryByText('former-user')).not.toBeInTheDocument();
    expect(screen.getByRole('button', { name: 'Export' })).toBeDisabled();
    await act(async () => resolveNew({ entries: [{ ...baseEntry, username: 'current-user' }], total: 3 }));
    await act(async () => rejectOld(new Error('Superseded failure')));
    expect(screen.queryByText('Superseded failure')).not.toBeInTheDocument();
    expect(screen.getByText('current-user')).toBeInTheDocument();
    expect(screen.getByText(/3 records found/)).toBeInTheDocument();
  });

  it('ignores a slow earlier page after the operator navigates to the next page', async () => {
    const user = userEvent.setup();
    let finish!: (value: unknown) => void;
    apiMock.getAuditLogs.mockResolvedValueOnce({ entries: [baseEntry], total: 75 })
      .mockImplementationOnce(() => new Promise((resolve) => { finish = resolve; }))
      .mockResolvedValueOnce({ entries: [{ ...baseEntry, username: 'second-page' }], total: 75 });
    render(<AuditPage />);
    await user.click(await screen.findByRole('button', { name: 'Go to next page' }));
    fireEvent.change(screen.getByLabelText('Action (exact or prefix*)'), { target: { value: 'user.update' } });
    expect(await screen.findByText('second-page')).toBeInTheDocument();
    await act(async () => finish({ entries: [{ ...baseEntry, username: 'superseded-page' }], total: 200 }));
    expect(screen.queryByText('superseded-page')).not.toBeInTheDocument();
    expect(screen.getByText('second-page')).toBeInTheDocument();
  });

  it.each([0, 1001, 5001])('reports the scoped total and cap for %i events', async (total) => {
    orgContext.selectedOrg = { id: 42 };
    apiMock.getAuditLogs.mockImplementation(async (params) => {
      const offset = Number(params.offset);
      const limit = Number(params.limit);
      if (limit > 1000) throw new Error('Page exceeds the API limit');
      return {
        total, limit, offset,
        entries: Array.from({ length: Math.min(limit, Math.max(0, total - offset)) }, (_, i) =>
          ({ ...baseEntry, id: String(offset + i), username: 'fixture-user' })),
      };
    });
    const user = userEvent.setup();
    render(<AuditPage />);
    await user.click(await screen.findByRole('button', { name: 'Generate Compliance Report' }));
    await waitFor(() => expect(createObjectURLMock).toHaveBeenCalledOnce());
    const report = createObjectURLMock.mock.calls[0][0] as Blob;
    const text = await new Promise<string>((resolve) => {
      const reader = new FileReader();
      reader.onload = () => resolve(String(reader.result));
      reader.readAsText(report);
    });
    const expected = Math.min(total, 5000);
    expect(text).toContain(`Events included: <strong>${expected}</strong> of <strong>${total}</strong>`);
    expect(text.includes('Report truncated')).toBe(total > expected);
    const pages = apiMock.getAuditLogs.mock.calls.map(([params]) => params).filter((params) => params.limit === '1000');
    expect(pages.map((page) => Number(page.offset))).toEqual(
      Array.from({ length: Math.max(1, Math.ceil(expected / 1000)) }, (_, index) => index * 1000));
    expect(pages.every((page) => page.org_id === '42')).toBe(true);
  });

  it('generates compliance report HTML download for selected date range and type', async () => {
    const user = userEvent.setup();
    render(<AuditPage />);

    expect(await screen.findByText('Compliance Reports')).toBeInTheDocument();

    await user.selectOptions(screen.getByLabelText('Report Type'), 'access_review');
    await user.clear(screen.getByLabelText('Report Start Date'));
    await user.type(screen.getByLabelText('Report Start Date'), '2026-02-01');
    await user.clear(screen.getByLabelText('Report End Date'));
    await user.type(screen.getByLabelText('Report End Date'), '2026-02-17');
    await user.click(screen.getByRole('button', { name: 'Generate Compliance Report' }));

    await waitFor(() => {
      expect(apiMock.getAuditLogs).toHaveBeenCalledWith(
        expect.objectContaining({
          start: '2026-02-01',
          end: '2026-02-17',
          limit: '1000',
          offset: '0',
        })
      );
    });
    expect(createObjectURLMock).toHaveBeenCalled();
    expect(anchorClickSpy).toHaveBeenCalled();
    expect(revokeObjectURLMock).toHaveBeenCalledWith('blob:compliance-report');
    expect(toastSuccessMock).toHaveBeenCalledWith(
      'Compliance report generated',
      expect.stringContaining('Access Review')
    );
  });
});
