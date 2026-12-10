/* @vitest-environment jsdom */
import type { ReactNode } from 'react';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { act, cleanup, fireEvent, screen, waitFor, within } from '@testing-library/react';
import { renderWithConfirmations as render } from '@/test-utils/render-with-confirmations';
import ByokDashboardPage from '../page';
import { api } from '@/lib/api-client';
import { logout } from '@/lib/auth';

const identity = vi.hoisted(() => ({ org: null as null | { id: number; name: string }, user: 1 as number | null }));
const toastSuccessMock = vi.hoisted(() => vi.fn());
const toastErrorMock = vi.hoisted(() => vi.fn());

vi.mock('@/components/PermissionGuard', () => ({
  PermissionGuard: ({ children }: { children: ReactNode }) => identity.user !== null ? <>{children}</> : null,
  usePermissions: () => ({ user: identity.user === null ? null : { id: identity.user, username: 'fixture-admin' } }),
  default: ({ children }: { children: ReactNode }) => <>{children}</>,
}));

vi.mock('@/components/ResponsiveLayout', () => ({
  ResponsiveLayout: ({ children }: { children: ReactNode }) => (
    <div data-testid="layout">{children}</div>
  ),
}));

vi.mock('@/components/OrgContextSwitcher', () => ({
  useOrgContext: () => ({ selectedOrg: identity.org }),
  OrgContextSwitcher: () => <div data-testid="org-switcher" />,
}));

vi.mock('@/components/ui/toast', () => ({
  useToast: () => ({
    success: toastSuccessMock,
    error: toastErrorMock,
  }),
}));

vi.mock('@/lib/api-client', () => ({
  ApiError: class MockApiError extends Error {
    status: number;

    constructor(status: number, message: string) {
      super(message);
      this.status = status;
    }
  },
  api: {
    getMetricsText: vi.fn(),
    getAuditLogs: vi.fn(),
    getByokUsagePage: vi.fn(),
    getSharedProviderKeys: vi.fn(),
    getUsersPage: vi.fn(),
    getAdminUserByokKeys: vi.fn(),
    getLlmUsage: vi.fn(),
    createSharedProviderKey: vi.fn(),
    deleteSharedProviderKey: vi.fn(),
    testSharedProviderKey: vi.fn(),
    getOpenAIOAuthStatus: vi.fn(),
    startOpenAIOAuth: vi.fn(),
    refreshOpenAIOAuth: vi.fn(),
    disconnectOpenAIOAuth: vi.fn(),
    switchOpenAICredentialSource: vi.fn(),
    createByokValidationRun: vi.fn(),
    getByokValidationRuns: vi.fn(),
    getByokValidationRun: vi.fn(),
  },
}));

type ApiMock = {
  getMetricsText: ReturnType<typeof vi.fn>;
  getAuditLogs: ReturnType<typeof vi.fn>;
  getByokUsagePage: ReturnType<typeof vi.fn>;
  getSharedProviderKeys: ReturnType<typeof vi.fn>;
  getUsersPage: ReturnType<typeof vi.fn>;
  getAdminUserByokKeys: ReturnType<typeof vi.fn>;
  getLlmUsage: ReturnType<typeof vi.fn>;
  createSharedProviderKey: ReturnType<typeof vi.fn>;
  deleteSharedProviderKey: ReturnType<typeof vi.fn>;
  testSharedProviderKey: ReturnType<typeof vi.fn>;
  getOpenAIOAuthStatus: ReturnType<typeof vi.fn>;
  startOpenAIOAuth: ReturnType<typeof vi.fn>;
  refreshOpenAIOAuth: ReturnType<typeof vi.fn>;
  disconnectOpenAIOAuth: ReturnType<typeof vi.fn>;
  switchOpenAICredentialSource: ReturnType<typeof vi.fn>;
  createByokValidationRun: ReturnType<typeof vi.fn>;
  getByokValidationRuns: ReturnType<typeof vi.fn>;
  getByokValidationRun: ReturnType<typeof vi.fn>;
};

const apiMock = api as unknown as ApiMock;

const completedValidationRun = {
  id: 'run-1',
  status: 'complete',
  org_id: null,
  provider: 'openai',
  keys_checked: 12,
  valid_count: 10,
  invalid_count: 1,
  error_count: 1,
  requested_by_user_id: 1,
  requested_by_label: 'alice',
  job_id: 'job-1',
  scope_summary: 'All orgs • provider=openai',
  error_message: null,
  created_at: '2026-03-12T12:00:00Z',
  started_at: '2026-03-12T12:00:05Z',
  completed_at: '2026-03-12T12:00:15Z',
} as const;

beforeEach(() => {
  identity.org = null;
  identity.user = 1;
  apiMock.getByokUsagePage.mockResolvedValue({
    items: [
      { user_id: 1, username: 'alice', provider: 'openai', requests: 2, total_tokens: 200, total_cost_usd: 0.4 },
      { user_id: 2, username: 'bob', provider: 'anthropic', requests: 1, total_tokens: 50, total_cost_usd: 0.5 },
    ], total: 2, unattributed_requests: 1,
  });
  toastSuccessMock.mockClear();
  toastErrorMock.mockClear();

  apiMock.getMetricsText.mockResolvedValue('');
  apiMock.getAuditLogs.mockResolvedValue({ entries: [], total: 0, limit: 200, offset: 0 });
  apiMock.getSharedProviderKeys.mockResolvedValue({ items: [] });
  apiMock.getOpenAIOAuthStatus.mockResolvedValue({
    provider: 'openai',
    connected: false,
    auth_source: 'none',
  });
  apiMock.startOpenAIOAuth.mockResolvedValue({
    provider: 'openai',
    auth_url: 'https://oauth.example.com/authorize',
    auth_session_id: 'session-123',
    expires_at: new Date().toISOString(),
  });
  apiMock.refreshOpenAIOAuth.mockResolvedValue({
    provider: 'openai',
    status: 'refreshed',
    updated_at: new Date().toISOString(),
  });
  apiMock.disconnectOpenAIOAuth.mockResolvedValue({});
  apiMock.switchOpenAICredentialSource.mockResolvedValue({
    provider: 'openai',
    auth_source: 'oauth',
    updated_at: new Date().toISOString(),
  });
  apiMock.createByokValidationRun.mockResolvedValue(completedValidationRun);
  apiMock.getByokValidationRuns.mockResolvedValue({
    items: [completedValidationRun],
    total: 1,
    limit: 20,
    offset: 0,
  });
  apiMock.getByokValidationRun.mockResolvedValue(completedValidationRun);

  apiMock.getUsersPage.mockResolvedValue({
    items: [
      { id: 1, username: 'alice' },
      { id: 2, username: 'bob' },
    ],
    total: 2,
    page: 1,
    pages: 1,
    limit: 100,
  });

  apiMock.getAdminUserByokKeys.mockImplementation(async (userId: string) => {
    if (userId === '1') {
      return {
        user_id: 1,
        items: [{ provider: 'openai', key_hint: 'sk-a1', allowed: true }],
      };
    }
    return {
      user_id: 2,
      items: [{ provider: 'anthropic', key_hint: 'sk-b2', allowed: true }],
    };
  });

  apiMock.getLlmUsage.mockResolvedValue({
    items: [
      { user_id: 1, provider: 'openai', total_tokens: 120, total_cost_usd: 0.24 },
      { user_id: 1, provider: 'openai', total_tokens: 80, total_cost_usd: 0.16 },
      { user_id: 2, provider: 'anthropic', total_tokens: 50, total_cost_usd: 0.5 },
      { user_id: 2, provider: 'openai', total_tokens: 999, total_cost_usd: 9.99 },
    ],
    total: 4,
    page: 1,
    limit: 500,
  });
});

afterEach(() => {
  cleanup();
  vi.useRealTimers();
  vi.unstubAllGlobals();
  vi.resetAllMocks();
});

describe('ByokDashboardPage', () => {
  const alpha = { id: 11, name: 'Fixture Alpha' };
  const beta = { id: 22, name: 'Fixture Beta' };

  const startTrackedSweep = async () => {
    apiMock.getByokValidationRuns.mockResolvedValue({ items: [] });
    apiMock.createByokValidationRun.mockResolvedValue({ ...completedValidationRun, id: 'tracked', status: 'queued' });
    const page = render(<ByokDashboardPage />);
    const button = await screen.findByRole('button', { name: /run validation sweep/i });
    await waitFor(() => expect(button).not.toBeDisabled());
    vi.useFakeTimers();
    await act(async () => { fireEvent.click(button); });
    return page;
  };

  it('retries an uncertain status and announces completion once for the original submission', async () => {
    apiMock.getByokValidationRun.mockRejectedValueOnce(new Error('temporary outage'))
      .mockResolvedValueOnce({ ...completedValidationRun, id: 'tracked', status: 'running' })
      .mockResolvedValueOnce({ ...completedValidationRun, id: 'tracked' });
    await startTrackedSweep();
    await act(() => vi.advanceTimersByTimeAsync(2000));
    expect(screen.getByText(/status unavailable.*retry/i)).toBeInTheDocument();
    expect(toastErrorMock).not.toHaveBeenCalled();
    await act(() => vi.advanceTimersByTimeAsync(3999));
    expect(apiMock.getByokValidationRun).toHaveBeenCalledTimes(1);
    await act(() => vi.advanceTimersByTimeAsync(1));
    expect(screen.getByText('Running')).toBeInTheDocument();
    await act(() => vi.advanceTimersByTimeAsync(32000));
    expect(apiMock.createByokValidationRun).toHaveBeenCalledTimes(1);
    expect(apiMock.getByokValidationRun).toHaveBeenCalledTimes(3);
    expect(toastSuccessMock).toHaveBeenCalledTimes(1);
  });

  it.each(['failed', 'logout', 'unmount'] as const)('handles a terminal status after %s', async (scenario) => {
    let finish!: () => void;
    apiMock.getByokValidationRun.mockImplementation(() => new Promise(resolve => {
      finish = () => resolve({ ...completedValidationRun, id: 'tracked', status: 'failed', error_message: 'worker stopped' });
    }));
    const page = await startTrackedSweep();
    await act(() => vi.advanceTimersByTimeAsync(2000));
    if (scenario === 'logout') {
      vi.stubGlobal('fetch', vi.fn().mockResolvedValue({ ok: true }));
      await act(() => logout());
    }
    if (scenario === 'unmount') page.unmount();
    await act(async () => { finish(); });
    await act(() => vi.advanceTimersByTimeAsync(32000));
    expect(toastErrorMock).toHaveBeenCalledTimes(scenario === 'failed' ? 1 : 0);
    if (scenario === 'failed') expect(toastErrorMock).toHaveBeenCalledWith('Validation sweep failed', 'worker stopped');
    expect(apiMock.getByokValidationRun).toHaveBeenCalledTimes(1);
  });

  it('discards an organization draft on scope change and identifies the new write target', async () => {
    identity.org = alpha;
    const page = render(<ByokDashboardPage />);
    fireEvent.click(screen.getByRole('button', { name: 'Add Key' }));
    fireEvent.change(screen.getByLabelText('API Key'), { target: { value: 'fixture-for-alpha' } });
    identity.org = beta;
    page.rerender(<ByokDashboardPage />);
    expect(screen.queryByLabelText('API Key')).not.toBeInTheDocument();
    expect(apiMock.createSharedProviderKey).not.toHaveBeenCalled();

    fireEvent.click(screen.getByRole('button', { name: 'Add Key' }));
    const form = within(screen.getByRole('group', { name: /Fixture Beta/ }));
    expect(form.getByLabelText<HTMLInputElement>('API Key').value).toBe('');
    fireEvent.change(form.getByLabelText('API Key'), { target: { value: 'fixture-for-beta' } });
    fireEvent.click(form.getByRole('button', { name: 'Add Key' }));
    await waitFor(() => expect(apiMock.createSharedProviderKey).toHaveBeenCalledTimes(1));
    expect(apiMock.createSharedProviderKey).toHaveBeenCalledWith({
      scope_type: 'org', scope_id: beta.id, provider: 'openai', api_key: 'fixture-for-beta',
    });
  });

  it('discards an unsubmitted draft on sign-out while the page is still mounted', async () => {
    identity.org = alpha;
    vi.stubGlobal('fetch', vi.fn().mockResolvedValue(new Response(null, { status: 204 })));
    render(<ByokDashboardPage />);
    fireEvent.click(screen.getByRole('button', { name: 'Add Key' }));
    fireEvent.change(screen.getByLabelText('API Key'), { target: { value: 'fixture-for-alpha' } });
    await act(async () => { await logout(); });
    expect(screen.queryByLabelText('API Key')).not.toBeInTheDocument();
    expect(apiMock.createSharedProviderKey).not.toHaveBeenCalled();
  });

  it('ignores an earlier write completion after switching organizations', async () => {
    let finishWrite!: () => void;
    apiMock.createSharedProviderKey.mockReturnValue(new Promise<void>((done) => { finishWrite = done; }));
    identity.org = alpha;
    const page = render(<ByokDashboardPage />);
    fireEvent.click(screen.getByRole('button', { name: 'Add Key' }));
    fireEvent.change(screen.getByLabelText('API Key'), { target: { value: 'fixture-for-alpha' } });
    fireEvent.click(screen.getAllByRole('button', { name: 'Add Key' }).at(-1)!);
    expect(apiMock.createSharedProviderKey).toHaveBeenCalledTimes(1);
    identity.org = beta;
    page.rerender(<ByokDashboardPage />);
    await waitFor(() => expect(apiMock.getSharedProviderKeys).toHaveBeenLastCalledWith({
      scope_type: 'org', scope_id: beta.id,
    }));
    const reads = apiMock.getSharedProviderKeys.mock.calls.length;
    await act(async () => { finishWrite(); });
    expect(apiMock.getSharedProviderKeys).toHaveBeenCalledTimes(reads);
    expect(toastSuccessMock).not.toHaveBeenCalledWith('Key added', expect.anything());
  });

  it('updates usage and audit together on org changes and cancels ownership on sign-out', async () => {
    let finishUsage!: (value: unknown) => void;
    let finishAudit!: (value: unknown) => void;
    const lateUsage = new Promise(resolve => { finishUsage = resolve; });
    const lateAudit = new Promise(resolve => { finishAudit = resolve; });
    const summary = (name: string) => ({ total: 1, unattributed_requests: 0, items: [
      { user_id: 8, username: name, provider: 'openai', requests: 1, total_tokens: 5, total_cost_usd: 0.2 },
    ] });
    const audit = (name: string) => ({ entries: [{ id: 2, action: 'byok.changed', username: name }] });
    apiMock.getByokUsagePage.mockImplementation(({ org_id }) => Number(org_id) === 1 ? lateUsage : Promise.resolve(summary('Current user')));
    apiMock.getAuditLogs.mockImplementation(({ org_id }) => Number(org_id) === 1 ? lateAudit : Promise.resolve(audit('Current actor')));
    identity.org = { id: 1, name: 'A' };
    const view = render(<ByokDashboardPage />);
    identity.org = { id: 2, name: 'B' };
    view.rerender(<ByokDashboardPage />);
    await screen.findByText('Current user');
    expect(await screen.findByText('Current actor')).toBeInTheDocument();
    await act(async () => { finishUsage(summary('Former user')); finishAudit(audit('Former actor')); });
    expect(screen.queryByText('Former user')).toBeNull();
    expect(screen.queryByText('Former actor')).toBeNull();
    identity.org = { id: 3, name: 'C' };
    apiMock.getByokUsagePage.mockReturnValue(new Promise(() => {}));
    view.rerender(<ByokDashboardPage />);
    identity.user = null;
    view.rerender(<ByokDashboardPage />);
    expect(screen.queryByText('Current user')).toBeNull();
    expect(screen.queryByText('Current actor')).toBeNull();
  });

  it('labels platform counters and ranks only providers with personal/shared key resolutions', async () => {
    apiMock.getMetricsText.mockResolvedValue(
      'byok_resolution_total{provider="server-large",source="server_default"} 1000\n'+
      'byok_resolution_total{provider="personal-small",source="user"} 2'
    );
    render(<ByokDashboardPage />);
    const card = (await screen.findByText('Top Provider')).closest('[data-slot="card"]') || screen.getByText('Top Provider').parentElement!.parentElement!;
    expect(await within(card as HTMLElement).findByText('personal-small')).toBeInTheDocument();
    expect(screen.getAllByText(/platform-wide/i).length).toBeGreaterThan(0);
  });

  it('distinguishes empty, incomplete attribution, and a failed usage source', async () => {
    apiMock.getByokUsagePage.mockRejectedValueOnce(new Error('Usage store unavailable'));
    const view = render(<ByokDashboardPage />);
    expect(await screen.findByText('Usage store unavailable')).toBeInTheDocument();
    expect(screen.queryByText('No user BYOK usage data found.')).toBeNull();
    view.unmount();
    apiMock.getByokUsagePage.mockResolvedValue({ items: [], total: 0, unattributed_requests: 5 });
    const partial = render(<ByokDashboardPage />);
    expect(await screen.findByText(/5 requests lack a recorded source/i)).toBeInTheDocument();
    partial.unmount();
    apiMock.getByokUsagePage.mockResolvedValue({ items: [], total: 0, unattributed_requests: 0 });
    render(<ByokDashboardPage />);
    expect(await screen.findByText('No user BYOK usage data found.')).toBeInTheDocument();
    expect(screen.queryByText(/Partial attribution/)).toBeNull();
  });

  it('renders per-user BYOK usage with backend-backed validation history', async () => {
    render(<ByokDashboardPage />);

    expect(await screen.findByText('Per-User BYOK Usage')).toBeInTheDocument();

    const aliceRowLabel = await screen.findByText('alice');
    const aliceRow = aliceRowLabel.closest('tr');
    expect(aliceRow).not.toBeNull();
    expect(within(aliceRow as HTMLElement).getByText('openai')).toBeInTheDocument();
    expect(screen.queryByText('sk-a1')).toBeNull();
    expect(apiMock.getByokUsagePage).toHaveBeenCalledTimes(1);
    expect(api.getUsersPage).not.toHaveBeenCalled();
    expect(api.getAdminUserByokKeys).not.toHaveBeenCalled();
    expect(api.getLlmUsage).not.toHaveBeenCalled();
    expect(within(aliceRow as HTMLElement).getByText('2')).toBeInTheDocument();
    expect(within(aliceRow as HTMLElement).getByText('200')).toBeInTheDocument();
    expect(within(aliceRow as HTMLElement).getByText(/\$0\.4/)).toBeInTheDocument();

    const bobRowLabel = screen.getByText('bob');
    const bobRow = bobRowLabel.closest('tr');
    expect(bobRow).not.toBeNull();
    expect(within(bobRow as HTMLElement).getByText('anthropic')).toBeInTheDocument();
    expect(screen.queryByText('sk-b2')).toBeNull();
    expect(within(bobRow as HTMLElement).getByText('1')).toBeInTheDocument();
    expect(within(bobRow as HTMLElement).getByText('50')).toBeInTheDocument();
    expect(within(bobRow as HTMLElement).getByText(/\$0\.5/)).toBeInTheDocument();

    expect(await screen.findByRole('button', { name: /run validation sweep/i })).toBeInTheDocument();
    expect(screen.getByText('All orgs • provider=openai')).toBeInTheDocument();
    expect(screen.getByText('12 checked')).toBeInTheDocument();
    expect(screen.getByText('10 valid')).toBeInTheDocument();
    expect(screen.getByText('1 invalid')).toBeInTheDocument();
    expect(screen.getByText('1 errors')).toBeInTheDocument();
    expect(
      screen.queryByText('Validation sweep control is hidden until backend batch validation support is available.')
    ).not.toBeInTheDocument();
    expect(screen.queryByText(/Placeholder telemetry views/)).not.toBeInTheDocument();
    expect(screen.queryByText('Key Activity (Placeholder)')).not.toBeInTheDocument();
  });

  it('starts OpenAI OAuth connect flow from the BYOK card', async () => {
    const openSpy = vi.spyOn(window, 'open').mockReturnValue({} as Window);

    render(<ByokDashboardPage />);

    const connectButton = await screen.findByRole('button', { name: 'Connect OpenAI' });
    fireEvent.click(connectButton);

    await waitFor(() => {
      expect(apiMock.startOpenAIOAuth).toHaveBeenCalledTimes(1);
      expect(openSpy).toHaveBeenCalledWith(
        'https://oauth.example.com/authorize',
        '_blank',
        'noopener,noreferrer'
      );
    });
    openSpy.mockRestore();
  });

  it('creates a validation sweep and polls until terminal state', async () => {
    apiMock.getByokValidationRuns.mockResolvedValue({
      items: [],
      total: 0,
      limit: 20,
      offset: 0,
    });
    apiMock.createByokValidationRun.mockResolvedValue({
      ...completedValidationRun,
      id: 'run-2',
      status: 'queued',
      started_at: null,
      completed_at: null,
      keys_checked: null,
      valid_count: null,
      invalid_count: null,
      error_count: null,
      job_id: null,
    });
    apiMock.getByokValidationRun
      .mockResolvedValueOnce({
        ...completedValidationRun,
        id: 'run-2',
        status: 'running',
        started_at: '2026-03-12T12:00:10Z',
        completed_at: null,
        keys_checked: null,
        valid_count: null,
        invalid_count: null,
        error_count: null,
        job_id: 'job-2',
      })
      .mockResolvedValueOnce({
        ...completedValidationRun,
        id: 'run-2',
        job_id: 'job-2',
      });

    render(<ByokDashboardPage />);

    expect(screen.getByText('BYOK Dashboards')).toBeInTheDocument();
    const runSweepButton = await screen.findByRole('button', { name: /run validation sweep/i });
    await waitFor(() => expect(runSweepButton).not.toBeDisabled());
    fireEvent.click(runSweepButton);

    await waitFor(() => {
      expect(apiMock.createByokValidationRun).toHaveBeenCalledTimes(1);
    });

    await waitFor(() => {
      expect(apiMock.getByokValidationRun).toHaveBeenCalledWith('run-2');
      expect(screen.getByText('Complete')).toBeInTheDocument();
      expect(screen.getByText('12 checked')).toBeInTheDocument();
      expect(screen.getByText('10 valid')).toBeInTheDocument();
      expect(screen.getByText('1 invalid')).toBeInTheDocument();
      expect(screen.getByText('1 errors')).toBeInTheDocument();
      expect(toastSuccessMock).toHaveBeenCalled();
    }, { timeout: 5000 });
  }, 10000);

  it('deletes a shared key through privileged action dialog', async () => {
    apiMock.deleteSharedProviderKey.mockResolvedValue({});
    apiMock.getSharedProviderKeys.mockResolvedValue({
      items: [
        {
          scope_type: 'org',
          scope_id: 11,
          provider: 'openai',
          key_hint: 'sk-abc...xyz',
          created_at: '2026-01-01T00:00:00Z',
        },
      ],
    });

    render(<ByokDashboardPage />);

    const deleteButton = await screen.findByRole('button', { name: /delete/i });
    fireEvent.click(deleteButton);

    const prompt = () => screen.findByRole('dialog', { name: 'Delete Shared Key' });
    const cancelled = within(await prompt());
    fireEvent.click(cancelled.getByRole('button', { name: 'Cancel' }));
    expect(apiMock.deleteSharedProviderKey).not.toHaveBeenCalled();
    await waitFor(() => expect(deleteButton).not.toBeDisabled());
    fireEvent.click(deleteButton);
    const dialog = within(await prompt());
    expect(dialog.getByText(/organization 11/i)).toBeInTheDocument();
    fireEvent.change(dialog.getByLabelText('Reason'), { target: { value: 'Retire fixture key' } });
    fireEvent.change(dialog.getByLabelText('Current password'), { target: { value: 'fixture-password' } });
    fireEvent.click(dialog.getByRole('button', { name: 'Delete' }));

    await waitFor(() => {
      expect(apiMock.deleteSharedProviderKey).toHaveBeenCalledWith('org', 11, 'openai', {
        reason: 'Retire fixture key', admin_password: 'fixture-password',
      });
    });
  });

  it('requires just the audit reason for a shared-key deletion in single-user mode', async () => {
    document.cookie = 'admin_auth_mode=single_user; path=/';
    try {
      apiMock.getSharedProviderKeys.mockResolvedValue({ items: [{ scope_type: 'team', scope_id: 7, provider: 'groq' }] });
      render(<ByokDashboardPage />);
      fireEvent.click(await screen.findByRole('button', { name: /delete/i }));
      const dialog = within(await screen.findByRole('dialog', { name: 'Delete Shared Key' }));
      expect(dialog.getByText(/team 7/i)).toBeInTheDocument();
      expect(dialog.queryByLabelText('Current password')).not.toBeInTheDocument();
      fireEvent.change(dialog.getByLabelText('Reason'), { target: { value: 'Retire team fixture' } });
      fireEvent.click(dialog.getByRole('button', { name: 'Delete' }));
      await waitFor(() => expect(apiMock.deleteSharedProviderKey).toHaveBeenCalledWith(
        'team', 7, 'groq', { reason: 'Retire team fixture' },
      ));
    } finally {
      document.cookie = 'admin_auth_mode=; Max-Age=0; path=/';
    }
  });

  it('discards a pending approval when the selected organization changes', async () => {
    identity.org = alpha;
    apiMock.getSharedProviderKeys.mockResolvedValue({ items: [{ scope_type: 'org', scope_id: alpha.id, provider: 'groq' }] });
    const page = render(<ByokDashboardPage />);
    fireEvent.click(await screen.findByRole('button', { name: /delete/i }));
    const dialog = within(await screen.findByRole('dialog', { name: 'Delete Shared Key' }));
    fireEvent.change(dialog.getByLabelText('Reason'), { target: { value: 'Retire scoped fixture' } });
    fireEvent.change(dialog.getByLabelText('Current password'), { target: { value: 'fixture-password' } });
    identity.org = beta;
    page.rerender(<ByokDashboardPage />);
    fireEvent.click(dialog.getByRole('button', { name: 'Delete' }));
    await waitFor(() => expect(screen.queryByRole('dialog')).not.toBeInTheDocument());
    expect(apiMock.deleteSharedProviderKey).not.toHaveBeenCalled();
  });

  it('identifies the signed-in personal account for OAuth disconnect without collecting credentials', async () => {
    apiMock.getOpenAIOAuthStatus.mockResolvedValue({ connected: true, auth_source: 'oauth' });
    render(<ByokDashboardPage />);
    const open = await screen.findByRole('button', { name: 'Disconnect' });
    await waitFor(() => expect(open).not.toBeDisabled());
    fireEvent.click(open);
    const dialog = within(await screen.findByRole('dialog', { name: 'Disconnect OpenAI OAuth' }));
    expect(dialog.getByText(/fixture-admin/)).toBeInTheDocument();
    expect(dialog.queryByLabelText('Reason')).not.toBeInTheDocument();
    expect(dialog.queryByLabelText('Current password')).not.toBeInTheDocument();
    fireEvent.click(dialog.getByRole('button', { name: 'Disconnect' }));
    await waitFor(() => expect(apiMock.disconnectOpenAIOAuth).toHaveBeenCalledExactlyOnceWith());
  });

  it('does not create fake validation history when create fails', async () => {
    apiMock.getByokValidationRuns.mockResolvedValue({
      items: [],
      total: 0,
      limit: 20,
      offset: 0,
    });
    apiMock.createByokValidationRun.mockRejectedValue(new Error('sweep failed'));

    render(<ByokDashboardPage />);

    expect(screen.getByText('BYOK Dashboards')).toBeInTheDocument();
    const runSweepButton = await screen.findByRole('button', { name: /run validation sweep/i });
    await waitFor(() => expect(runSweepButton).not.toBeDisabled());
    fireEvent.click(runSweepButton);

    await waitFor(() => {
      expect(toastErrorMock).toHaveBeenCalledWith('Validation sweep failed', 'sweep failed');
    });
    expect(screen.getByText('No validation runs yet.')).toBeInTheDocument();
    expect(toastSuccessMock).not.toHaveBeenCalled();
  });
});
