/* @vitest-environment jsdom */
import type { ReactNode } from 'react';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { cleanup, fireEvent, screen, waitFor, within } from '@testing-library/react';
import { renderWithConfirmations as render } from '@/test-utils/render-with-confirmations';
import userEvent from '@testing-library/user-event';
import ResourceGovernorPage from '../page';
import { api } from '@/lib/api-client';
import { ApiError } from '@/lib/http';

const toastSuccessMock = vi.hoisted(() => vi.fn());
const toastErrorMock = vi.hoisted(() => vi.fn());

vi.mock('@/components/PermissionGuard', () => ({
  PermissionGuard: ({ children }: { children: ReactNode }) => <>{children}</>,
}));

vi.mock('@/components/ResponsiveLayout', () => ({
  ResponsiveLayout: ({ children }: { children: ReactNode }) => (
    <div data-testid="layout">{children}</div>
  ),
}));

vi.mock('@/components/ui/toast', () => ({
  useToast: () => ({
    success: toastSuccessMock,
    error: toastErrorMock,
  }),
}));

vi.mock('@/lib/api-client', () => ({
  api: {
    getResourceGovernorPolicy: vi.fn(),
    getResourceGovernorAudiences: vi.fn(),
    updateResourceGovernorPolicy: vi.fn(),
    deleteResourceGovernorPolicy: vi.fn(),
    getUsers: vi.fn(),
    getUsersPage: vi.fn(),
    getUserOrgMemberships: vi.fn(),
    getLlmUsage: vi.fn(),
    getRateLimitEvents: vi.fn(),
    getRateLimitSummary: vi.fn(),
    getMetricsText: vi.fn(),
  },
}));

type ApiMock = {
  getResourceGovernorPolicy: ReturnType<typeof vi.fn>;
  getResourceGovernorAudiences: ReturnType<typeof vi.fn>;
  updateResourceGovernorPolicy: ReturnType<typeof vi.fn>;
  deleteResourceGovernorPolicy: ReturnType<typeof vi.fn>;
  getUsers: ReturnType<typeof vi.fn>;
  getUsersPage: ReturnType<typeof vi.fn>;
  getUserOrgMemberships: ReturnType<typeof vi.fn>;
  getLlmUsage: ReturnType<typeof vi.fn>;
  getRateLimitEvents: ReturnType<typeof vi.fn>;
  getRateLimitSummary: ReturnType<typeof vi.fn>;
  getMetricsText: ReturnType<typeof vi.fn>;
};

const apiMock = api as unknown as ApiMock;

const catalogue = (items: Array<Record<string, unknown>> = []) => ({
  store: 'db', items: items.map(({ id, ...payload }) => ({ id, payload, version: 1 })),
});

beforeEach(() => {
  toastSuccessMock.mockClear();
  toastErrorMock.mockClear();
  apiMock.getResourceGovernorPolicy.mockResolvedValue(catalogue());
  apiMock.updateResourceGovernorPolicy.mockResolvedValue({});
  apiMock.getResourceGovernorAudiences.mockImplementation(async ({ audiences, user_id }) => ({
    items: audiences.map((a: { scope: string; scope_id: string }) => ({
      ...a, users: a.scope === 'global' ? 2 : 1, requests_24h: a.scope === 'global' ? 3 : 2,
      includes_user: user_id ? a.scope === 'global' || (a.scope === 'user' && a.scope_id === String(user_id)) : null,
    })),
  }));
  apiMock.getUsers.mockResolvedValue([
    { id: 42, username: 'alice' },
    { id: 7, username: 'bob' },
  ]);
  apiMock.getUsersPage.mockResolvedValue({
    items: [
      { id: 42, username: 'alice', role: 'member' },
      { id: 7, username: 'bob', role: 'admin' },
    ],
    total: 2,
    page: 1,
    pages: 1,
    limit: 100,
  });
  apiMock.getUserOrgMemberships.mockImplementation(async (userId: string) => {
    if (userId === '42') {
      return [{ org_id: 99 }];
    }
    return [{ org_id: 1 }];
  });
  apiMock.getLlmUsage.mockResolvedValue({
    items: [{ user_id: 42 }, { user_id: 42 }, { user_id: 7 }],
    total: 3,
    page: 1,
    limit: 500,
  });
  apiMock.getRateLimitEvents.mockResolvedValue({
    items: [
      {
        user_id: 42,
        policy_id: 'chat.default',
        rejections_24h: 5,
        last_rejection_at: '2026-02-17T10:00:00Z',
      },
    ],
  });
  apiMock.getRateLimitSummary.mockResolvedValue({
    total_throttle_events: 5,
    period: '24h',
    top_throttled_entities: [],
    policy_headroom: [],
  });
  apiMock.getMetricsText.mockResolvedValue('');
});

afterEach(() => {
  cleanup();
  vi.resetAllMocks();
});

describe('ResourceGovernor policy form', () => {
  it('remembers an unsupported event stream and labels the metrics as cumulative across refreshes', async () => {
    apiMock.getRateLimitEvents.mockRejectedValue(new ApiError(404, 'Unavailable route'));
    apiMock.getMetricsText.mockResolvedValue('rg_denials_total{category="llm",policy_id="fixture.limit"} 77');
    const user = userEvent.setup();
    render(<ResourceGovernorPage />);
    expect(await screen.findByRole('columnheader', { name: 'Cumulative rejections' })).toBeInTheDocument();
    expect(screen.getByRole('cell', { name: '77' })).toBeInTheDocument();
    expect(screen.queryByRole('columnheader', { name: 'Last Rejection' })).not.toBeInTheDocument();
    for (let i = 0; i < 3; i += 1) {
      await user.click(screen.getByRole('button', { name: 'Refresh' }));
      await waitFor(() => expect(apiMock.getMetricsText).toHaveBeenCalledTimes(i + 2));
    }
    expect(apiMock.getRateLimitEvents).toHaveBeenCalledTimes(1);
  });

  it('keeps a transient event service failure visible after a successful time-windowed read', async () => {
    const user = userEvent.setup();
    render(<ResourceGovernorPage />);
    expect(await screen.findByRole('columnheader', { name: 'Rejections (24h)' })).toBeInTheDocument();
    apiMock.getRateLimitEvents.mockRejectedValueOnce(new ApiError(503, 'Event service temporarily unavailable'));
    await user.click(screen.getByRole('button', { name: 'Refresh' }));
    expect(await screen.findByText('Event service temporarily unavailable')).toBeInTheDocument();
    expect(screen.queryByText('No rate limit rejections were found for the current data source.')).not.toBeInTheDocument();
    expect(apiMock.getMetricsText).not.toHaveBeenCalled();
  });

  it('keeps a policy when the operator cancels its deletion', async () => {
    apiMock.getResourceGovernorPolicy.mockResolvedValue(catalogue([{ id: 'fixture-policy', name: 'Fixture policy', scope: 'global', resource_type: 'llm', enabled: true }]));
    const user = userEvent.setup();
    render(<ResourceGovernorPage />);
    const row = (await screen.findByText('Fixture policy')).closest('tr')!;
    await user.click(within(row).getByRole('button', { name: 'Delete policy' }));
    const dialog = within(await screen.findByRole('dialog', { name: 'Delete policy "Fixture policy"?' }));
    await user.click(dialog.getByRole('button', { name: 'Cancel' }));
    expect(apiMock.deleteResourceGovernorPolicy).not.toHaveBeenCalled();
    expect(screen.getByText('Fixture policy')).toBeInTheDocument();
  });

  it('requires an operator reason and password before deleting the displayed policy version', async () => {
    apiMock.getResourceGovernorPolicy.mockResolvedValue(catalogue([{ id: 'fixture-policy', name: 'Fixture policy', scope: 'global', resource_type: 'llm', enabled: true }]));
    apiMock.deleteResourceGovernorPolicy.mockResolvedValue({ deleted: 1 });
    const user = userEvent.setup();
    render(<ResourceGovernorPage />);
    const row = (await screen.findByText('Fixture policy')).closest('tr')!;
    await user.click(within(row).getByRole('button', { name: 'Delete policy' }));
    const dialog = within(await screen.findByRole('dialog', { name: 'Delete policy "Fixture policy"?' }));
    const confirmButton = dialog.getByRole('button', { name: 'Delete' });
    expect(confirmButton).toBeDisabled();
    await user.type(dialog.getByLabelText('Reason'), 'Retired fixture');
    expect(confirmButton).toBeDisabled();
    await user.type(dialog.getByLabelText('Current password'), 'fixture-password');
    await user.click(confirmButton);
    await waitFor(() => expect(apiMock.deleteResourceGovernorPolicy).toHaveBeenCalledWith('fixture-policy', 1));
  });

  it('edits the complete native policy with its version and reloads the saved document', async () => {
    let payload = { requests: { rpm: 4.5 }, scopes: ['user', 'api_key'], extra: { preserve: true } };
    let version = 3;
    const catalogue = () => ({ store: 'db', items: [{ id: 'chat.fixture', version, payload }] });
    apiMock.getResourceGovernorPolicy.mockImplementation(async () => catalogue());
    apiMock.updateResourceGovernorPolicy.mockImplementation(async (id, body) => {
      expect(id).toBe('chat.fixture');
      expect(body).toEqual({ payload: { ...payload, requests: { rpm: 8.5 } }, version: 3, mode: 'update' });
      payload = body.payload;
      version = 4;
      return { status: 'ok', policy_id: id };
    });
    render(<ResourceGovernorPage />);
    const user = userEvent.setup();
    const row = (await screen.findByText('chat.fixture', { selector: 'code' })).closest('tr')!;
    expect(within(row).getByText('3')).toBeInTheDocument();
    await user.click(within(row).getByRole('button', { name: /edit policy/i }));
    const editor = screen.getByLabelText('Policy document (JSON)') as HTMLTextAreaElement;
    expect(JSON.parse(editor.value)).toEqual(payload);
    fireEvent.change(editor, { target: { value: JSON.stringify({ ...payload, requests: { rpm: 8.5 } }) } });
    await user.click(screen.getByRole('button', { name: 'Save Policy' }));
    await waitFor(() => expect(apiMock.updateResourceGovernorPolicy).toHaveBeenCalledTimes(1));
    const saved = (await screen.findByText(/8.5 requests\/min/)).closest('tr')!;
    expect(within(saved).getByText('4')).toBeInTheDocument();
  });

  it('creates a keyed policy, rejects invalid JSON and keeps a conflicting draft open', async () => {
    apiMock.updateResourceGovernorPolicy.mockRejectedValue(new Error('The policy version is out of date.'));
    render(<ResourceGovernorPage />);
    const user = userEvent.setup();
    await user.click(await screen.findByRole('button', { name: 'New Policy' }));
    await user.type(screen.getByLabelText('Policy ID'), 'second.fixture');
    const editor = screen.getByLabelText('Policy document (JSON)');
    fireEvent.change(editor, { target: { value: 'not JSON' } });
    await user.click(screen.getByRole('button', { name: 'Create Policy' }));
    expect(await screen.findByText(/Enter a JSON object/)).toBeInTheDocument();
    expect(apiMock.updateResourceGovernorPolicy).not.toHaveBeenCalled();
    fireEvent.change(editor, { target: { value: '{"requests":{"rpm":3}}' } });
    await user.click(screen.getByRole('button', { name: 'Create Policy' }));
    expect(apiMock.updateResourceGovernorPolicy).toHaveBeenCalledWith('second.fixture', {
      payload: { requests: { rpm: 3 } }, mode: 'create',
    });
    expect(await screen.findByText('The policy version is out of date.')).toBeInTheDocument();
    expect((editor as HTMLTextAreaElement).value).toContain('"rpm":3');
    expect(screen.queryByRole('button', { name: /simulate/i })).not.toBeInTheDocument();
  });

  it('shows file-backed policies read-only without sending a write or a simulation', async () => {
    apiMock.getResourceGovernorPolicy.mockResolvedValue({
      store: 'file', version: 7, items: [{ id: 'file.fixture', version: null, payload: { requests: { rpm: 2 } } }],
    });
    render(<ResourceGovernorPage />);
    expect(await screen.findByText('file.fixture', { selector: 'code' })).toBeInTheDocument();
    expect(screen.getByText(/file.*read.only/i)).toBeInTheDocument();
    expect(screen.queryByRole('button', { name: /edit policy|new policy|simulate/i })).not.toBeInTheDocument();
    expect(apiMock.updateResourceGovernorPolicy).not.toHaveBeenCalled();
  });

  it('renders policy resolution chain and winner explanation', async () => {
    const user = userEvent.setup();
    apiMock.getResourceGovernorPolicy.mockResolvedValueOnce(catalogue([
        {
          id: 'p-global',
          name: 'Default LLM',
          scope: 'global',
          resource_type: 'llm',
          priority: 1,
          enabled: true,
        },
        {
          id: 'p-user',
          name: 'Power User',
          scope: 'user',
          scope_id: '42',
          resource_type: 'llm',
          priority: 10,
          enabled: true,
        },
      ]));
    render(<ResourceGovernorPage />);

    await waitFor(() => {
      expect(screen.queryByText('Loading scope context...')).not.toBeInTheDocument();
    });
    await user.type(screen.getByLabelText('User'), 'ali');
    await user.click(await screen.findByRole('button', { name: /alice/i }));
    await user.click(screen.getByRole('button', { name: 'Resolve Policy' }));

    expect(
      await screen.findByText(/Global policy "Default LLM".*Highest declared priority: Power User/i)
    ).toBeInTheDocument();
    expect(await screen.findByText('Reason')).toBeInTheDocument();
    expect(await screen.findByText('Highest declared priority')).toBeInTheDocument();
  });

  it('shows affected users count for each policy row', async () => {
    apiMock.getResourceGovernorPolicy.mockResolvedValueOnce(catalogue([
        {
          id: 'p-global',
          name: 'Global Policy',
          scope: 'global',
          resource_type: 'llm',
          enabled: true,
        },
        {
          id: 'p-org',
          name: 'Org 99 Policy',
          scope: 'org',
          scope_id: '99',
          resource_type: 'llm',
          enabled: true,
        },
        {
          id: 'p-user',
          name: 'User 42 Policy',
          scope: 'user',
          scope_id: '42',
          resource_type: 'llm',
          enabled: true,
        },
      ]));
    render(<ResourceGovernorPage />);

    const globalRow = (await screen.findByText('Global Policy')).closest('tr');
    const orgRow = (await screen.findByText('Org 99 Policy')).closest('tr');
    const userRow = (await screen.findByText('User 42 Policy')).closest('tr');

    expect(globalRow).not.toBeNull();
    expect(orgRow).not.toBeNull();
    expect(userRow).not.toBeNull();

    expect(within(globalRow as HTMLElement).getByText(/^2$/, { selector: 'span' })).toBeInTheDocument();
    expect(within(orgRow as HTMLElement).getByText(/^1$/, { selector: 'span' })).toBeInTheDocument();
    expect(within(userRow as HTMLElement).getByText(/^1$/, { selector: 'span' })).toBeInTheDocument();
  });

  it('renders rate limit events table rows', async () => {
    render(<ResourceGovernorPage />);

    expect(await screen.findByText('Rate Limit Events')).toBeInTheDocument();
    const row = (await screen.findByText('User 42')).closest('tr');
    expect(row).not.toBeNull();
    expect(within(row as HTMLElement).getByText('chat.default')).toBeInTheDocument();
    expect(within(row as HTMLElement).getByText(/^5$/)).toBeInTheDocument();
  });

  it('renders rate limit analytics section with throttle count badge', async () => {
    apiMock.getRateLimitSummary.mockResolvedValueOnce({
      total_throttle_events: 12,
      period: '24h',
      top_throttled_entities: [
        { entity: 'user:42', rejections: 8, last_rejected_at: '2026-02-17T11:00:00Z' },
      ],
      policy_headroom: [
        { policy_id: 'chat.default', resource_type: 'llm', utilization_pct: 85, total_denials: 12, total_decisions: 100 },
      ],
    });
    apiMock.getRateLimitEvents.mockResolvedValueOnce({
      items: [
        {
          user_id: 42,
          policy_id: 'chat.default',
          rejections_24h: 8,
          last_rejection_at: '2026-02-17T11:00:00Z',
        },
      ],
    });

    render(<ResourceGovernorPage />);

    const analyticsCard = await screen.findByTestId('rate-limit-analytics-card');
    expect(analyticsCard).toBeInTheDocument();
    expect(screen.getByText('Rate Limit Analytics')).toBeInTheDocument();
    expect(screen.getByTestId('total-throttle-events').textContent).toBe('12');

    // Throttle event count badge
    const badge = await screen.findByTestId('throttle-event-count');
    expect(badge).toBeInTheDocument();
    expect(badge.textContent).toContain('rejections');
  });

  it('loads batched estimates once per refresh without paging users, memberships or raw usage', async () => {
    apiMock.getResourceGovernorPolicy.mockResolvedValue(catalogue([
      { id: 'global', scope: 'global' }, { id: 'org', scope: 'org', scope_id: 10 },
    ]));
    apiMock.getResourceGovernorAudiences.mockResolvedValue({ items: [
      { scope: 'global', scope_id: '', users: 1000, requests_24h: 10000 },
      { scope: 'org', scope_id: '10', users: null, requests_24h: null },
    ] });
    const user = userEvent.setup();
    render(<ResourceGovernorPage />);
    await screen.findByText(/10000 requests in 24h/);
    expect(apiMock.getResourceGovernorAudiences).toHaveBeenCalledTimes(1);
    const row = screen.getByText('org', { selector: 'code' }).closest('tr')!;
    expect(within(row).getByText(/incomplete/i)).toBeInTheDocument();
    await user.click(screen.getByRole('button', { name: 'Refresh' }));
    await waitFor(() => expect(apiMock.getResourceGovernorAudiences).toHaveBeenCalledTimes(2));
    expect(apiMock.getUsersPage).not.toHaveBeenCalled();
    expect(apiMock.getUserOrgMemberships).not.toHaveBeenCalled();
    expect(apiMock.getLlmUsage).not.toHaveBeenCalled();
  });

  it('resolves policy scope when admins select a user by name', async () => {
    const user = userEvent.setup();
    apiMock.getResourceGovernorPolicy.mockResolvedValueOnce(catalogue([
        {
          id: 'p-global',
          name: 'Default LLM',
          scope: 'global',
          resource_type: 'llm',
          priority: 1,
          enabled: true,
        },
        {
          id: 'p-user',
          name: 'Power User',
          scope: 'user',
          scope_id: '42',
          resource_type: 'llm',
          priority: 10,
          enabled: true,
        },
      ]));
    render(<ResourceGovernorPage />);

    await waitFor(() => {
      expect(screen.queryByText('Loading scope context...')).not.toBeInTheDocument();
    });
    await user.type(screen.getByLabelText('User'), 'ali');
    await user.click(await screen.findByRole('button', { name: /alice/i }));
    await user.click(screen.getByRole('button', { name: 'Resolve Policy' }));

    expect(
      await screen.findByText(/Global policy "Default LLM".*Highest declared priority: Power User/i)
    ).toBeInTheDocument();
  });
});
