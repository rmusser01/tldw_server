/* @vitest-environment jsdom */
import type { ReactNode } from 'react';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { act, cleanup, render, screen, waitFor, within } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import ApiKeysPage from '../page';
import { api } from '@/lib/api-client';

let org: { id: number } | null = null;
const confirmMock = vi.hoisted(() => vi.fn());
const toastSuccessMock = vi.hoisted(() => vi.fn());
const toastErrorMock = vi.hoisted(() => vi.fn());
const setPageMock = vi.hoisted(() => vi.fn());
const setPageSizeMock = vi.hoisted(() => vi.fn());
const resetPaginationMock = vi.hoisted(() => vi.fn());

const createDeferred = <T,>() => {
  let resolve!: (value: T | PromiseLike<T>) => void;
  let reject!: (reason?: unknown) => void;
  const promise = new Promise<T>((res, rej) => {
    resolve = res;
    reject = rej;
  });
  return { promise, resolve, reject };
};

vi.mock('next/link', () => ({
  default: ({ href, children }: { href: string; children: ReactNode }) => <a href={href}>{children}</a>,
}));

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
  useOrgContext: () => ({ selectedOrg: org }),
  OrgContextSwitcher: () => <div data-testid="org-switcher" />,
}));

vi.mock('@/components/ui/confirm-dialog', () => ({
  useConfirm: () => confirmMock,
}));

vi.mock('@/components/ui/toast', () => ({
  useToast: () => ({
    success: toastSuccessMock,
    error: toastErrorMock,
  }),
}));

vi.mock('@/lib/use-url-state', () => ({
  useUrlState: (_key: string, options?: { defaultValue?: string }) => [options?.defaultValue ?? '', vi.fn()],
  useUrlPagination: () => ({
    page: 1,
    pageSize: 20,
    setPage: setPageMock,
    setPageSize: setPageSizeMock,
    resetPagination: resetPaginationMock,
  }),
}));

vi.mock('@/lib/api-client', () => ({
  api: {
    getUsersPage: vi.fn(),
    getUsers: vi.fn(),
    getApiKeyInventory: vi.fn(),
    getUserApiKeys: vi.fn(),
    rotateApiKey: vi.fn(),
    createApiKey: vi.fn(),
    getTopApiKeyUsage: vi.fn(),
    revokeApiKey: vi.fn(),
    getAuditLogs: vi.fn(),
  },
}));

type ApiMock = {
  getApiKeyInventory: ReturnType<typeof vi.fn>;
  getUsers: ReturnType<typeof vi.fn>;
  getUsersPage: ReturnType<typeof vi.fn>;
  getUserApiKeys: ReturnType<typeof vi.fn>;
  rotateApiKey: ReturnType<typeof vi.fn>;
  createApiKey: ReturnType<typeof vi.fn>;
  getTopApiKeyUsage: ReturnType<typeof vi.fn>;
  revokeApiKey: ReturnType<typeof vi.fn>;
  getAuditLogs: ReturnType<typeof vi.fn>;
};

const apiMock = api as unknown as ApiMock;

const inventoryPage = () => ({
  items: [
    { id: 101, key_prefix: 'sk-alice', status: 'active', created_at: '2026-02-15T00:00:00Z', owner_user_id: 1, owner_username: 'alice', owner_email: 'alice@example.com' },
    { id: 202, key_prefix: 'sk-bob', status: 'active', created_at: '2026-02-14T00:00:00Z', owner_user_id: 2, owner_username: 'bob', owner_email: 'bob@example.com' },
  ],
  total: 2, summary: { active: 2, needs_rotation: 0, expiring_soon: 0, expiring_week: 0, inactive: 0 },
});

beforeEach(() => {
  org = null;
  confirmMock.mockResolvedValue(true);
  toastSuccessMock.mockClear();
  toastErrorMock.mockClear();

  apiMock.getUsersPage.mockResolvedValue({
    items: [
      { id: 1, username: 'alice', email: 'alice@example.com' },
      { id: 2, username: 'bob', email: 'bob@example.com' },
      { id: 3, username: 'charlie', email: 'charlie@example.com' },
    ],
    total: 3,
    page: 1,
    pages: 1,
    limit: 100,
  });

  apiMock.getUsers.mockImplementation(async ({ search }) => {
    return [{ id: 3, username: 'charlie', email: 'charlie@example.com' }].filter(user => user.username.includes(search));
  });
  apiMock.getApiKeyInventory.mockResolvedValue(inventoryPage());
  apiMock.rotateApiKey.mockImplementation(async (owner, id) => ({ key: 'fixture-replacement-' + owner + '-' + id }));
  apiMock.createApiKey.mockResolvedValue({ key: 'sk-new-test-key-123' });
  apiMock.getTopApiKeyUsage.mockResolvedValue({ items: [] });
  apiMock.revokeApiKey.mockResolvedValue({ status: 'revoked' });
  apiMock.getAuditLogs.mockResolvedValue({ items: [] });
});

afterEach(() => {
  cleanup();
  vi.resetAllMocks();
});

describe('ApiKeysPage', () => {
  it('supports bulk key rotation with selection and confirmation', async () => {
    const user = userEvent.setup();

    render(<ApiKeysPage />);

    expect(await screen.findByLabelText('Select key sk-alice')).toBeInTheDocument();
    expect(screen.getByLabelText('Select key sk-bob')).toBeInTheDocument();

    await user.click(screen.getByLabelText('Select all keys'));
    expect(screen.getByRole('button', { name: 'Rotate Selected (2)' })).toBeInTheDocument();

    await user.click(screen.getByRole('button', { name: 'Rotate Selected (2)' }));

    await waitFor(() => {
      expect(confirmMock).toHaveBeenCalledWith(
        expect.objectContaining({
          title: 'Rotate selected keys',
          message: expect.stringMatching(/alice.*101.*bob.*202/i),
        })
      );
    });

    await waitFor(() => {
      expect(apiMock.rotateApiKey).toHaveBeenCalledWith('1', '101');
      expect(apiMock.rotateApiKey).toHaveBeenCalledWith('2', '202');
    });

    expect(toastSuccessMock).toHaveBeenCalledWith(
      'Bulk rotation complete',
      '2 key(s) rotated successfully.'
    );

    await waitFor(() => {
      expect(screen.getByRole('button', { name: 'Rotate Selected (0)' })).toBeDisabled();
    });
  });

  it('renders a Create Key button that opens a dialog', async () => {
    const user = userEvent.setup();
    render(<ApiKeysPage />);

    const createButton = await screen.findByRole('button', { name: /Create Key/i });
    expect(createButton).toBeInTheDocument();

    await user.click(createButton);

    await waitFor(() => {
      expect(screen.getByText('Create API Key')).toBeInTheDocument();
      expect(screen.getByText('Select a user and configure the new API key.')).toBeInTheDocument();
    });
  });

  it('shows users without existing keys in the Create Key owner list', async () => {
    const user = userEvent.setup();
    render(<ApiKeysPage />);

    await user.click(await screen.findByRole('button', { name: /Create Key/i }));

    await user.type(within(screen.getByRole('dialog')).getByPlaceholderText('Search by username or email'), 'charlie');
    const result = await screen.findByRole('button', { name: /charlie/ });
    await user.click(result);
    expect(apiMock.getUsers).toHaveBeenCalledWith({ search: 'charlie', limit: '20' });
  });

  it('keeps a pending creation open for its submitted owner until the key is saved', async () => {
    const user = userEvent.setup();
    const pending = createDeferred<{ key: string }>();
    apiMock.createApiKey.mockReturnValueOnce(pending.promise);
    render(<ApiKeysPage />);
    await user.click(await screen.findByRole('button', { name: 'Create Key' }));
    const dialog = within(screen.getByRole('dialog'));
    await user.type(dialog.getByPlaceholderText('Search by username or email'), 'charlie');
    await user.click(await dialog.findByRole('button', { name: /charlie/ }));
    await user.type(dialog.getByLabelText('Key Name'), 'Handoff');
    await user.click(dialog.getByRole('button', { name: 'Create Key' }));
    expect(apiMock.createApiKey).toHaveBeenCalledWith('3', { name: 'Handoff', scope: 'read', expires_in_days: 90 });
    expect(dialog.getByRole('button', { name: 'Clear selected user' })).toBeDisabled();
    expect(dialog.getByRole('button', { name: 'Cancel' })).toBeDisabled();
    await user.keyboard('{Escape}');
    expect(screen.getByRole('dialog')).toBeInTheDocument();
    await act(async () => { pending.resolve({ key: 'fixture-issued-charlie' }); });
    expect(await dialog.findByText(/Save.*charlie.*#3/)).toBeInTheDocument();
    expect(dialog.getByText('fixture-issued-charlie')).toBeInTheDocument();
    await user.keyboard('{Escape}');
    expect(screen.getByRole('dialog')).toBeInTheDocument();
    await user.click(dialog.getByRole('button', { name: 'Done' }));
    expect(screen.queryByRole('dialog')).toBeNull();
    expect(apiMock.createApiKey).toHaveBeenCalledTimes(1);
  });

  it('reports a completed creation with no returned value against its submitted owner', async () => {
    const user = userEvent.setup();
    apiMock.createApiKey.mockResolvedValueOnce({});
    render(<ApiKeysPage />);
    await user.click(await screen.findByRole('button', { name: 'Create Key' }));
    const dialog = within(screen.getByRole('dialog'));
    await user.type(dialog.getByPlaceholderText('Search by username or email'), 'charlie');
    await user.click(await dialog.findByRole('button', { name: /charlie/ }));
    await user.type(dialog.getByLabelText('Key Name'), 'Handoff');
    await user.click(dialog.getByRole('button', { name: 'Create Key' }));
    expect(await dialog.findByText(/charlie.*#3.*server returned no key value/i)).toBeInTheDocument();
    expect(dialog.queryByRole('button', { name: 'Create Key' })).toBeNull();
    expect(toastSuccessMock).not.toHaveBeenCalledWith('API key created', expect.anything());
  });

  it('uses scope-wide hygiene totals even when the expiring key is on another page', async () => {
    apiMock.getApiKeyInventory.mockResolvedValue({
      items: [], total: 0, summary: { active: 21, needs_rotation: 0, expiring_soon: 1, expiring_week: 1, inactive: 0 },
    });
    render(<ApiKeysPage />);
    expect(await screen.findByText(/1 key expires within 7 days/i)).toBeInTheDocument();
    expect(screen.getByRole('button', { name: /View expiring keys/i })).toBeInTheDocument();
  });

  it('reads one bounded key page for a thousand owners without any per-owner requests', async () => {
    apiMock.getApiKeyInventory.mockResolvedValue({
      items: Array.from({ length: 20 }, (_, i) => ({ id: i, owner_user_id: i + 1, owner_username: 'owner' + i,
        owner_email: 'example@invalid.test', key_prefix: 'prefix-' + i, status: 'active' })),
      total: 1000, summary: { active: 1000, needs_rotation: 0, expiring_soon: 0, expiring_week: 0, inactive: 0 },
    });
    render(<ApiKeysPage />);
    expect(await screen.findByText('1000 keys matched')).toBeInTheDocument();
    expect(screen.getAllByRole('checkbox', { name: /^Select key/ })).toHaveLength(20);
    expect(apiMock.getApiKeyInventory).toHaveBeenCalledTimes(1);
    expect(apiMock.getApiKeyInventory).toHaveBeenCalledWith(expect.objectContaining({ page: '1', limit: '20' }));
    expect(apiMock.getUserApiKeys).not.toHaveBeenCalled();
    expect(apiMock.getUsersPage).not.toHaveBeenCalled();
  });

  it('disables both bulk actions while a bulk rotation is in progress', async () => {
    const user = userEvent.setup();
    const pendingRotations = [
      createDeferred<{ status: string }>(),
      createDeferred<{ status: string }>(),
    ];
    let rotationIndex = 0;
    apiMock.rotateApiKey.mockImplementation(() => pendingRotations[rotationIndex++].promise);

    render(<ApiKeysPage />);

    expect(await screen.findByLabelText('Select key sk-alice')).toBeInTheDocument();
    await user.click(screen.getByLabelText('Select all keys'));

    const rotateButton = screen.getByRole('button', { name: 'Rotate Selected (2)' });
    const revokeButton = screen.getByRole('button', { name: 'Revoke Selected (2)' });

    await user.click(rotateButton);

    await waitFor(() => {
      expect(apiMock.rotateApiKey).toHaveBeenCalledTimes(2);
    });
    await waitFor(() => {
      expect(rotateButton).toBeDisabled();
      expect(revokeButton).toBeDisabled();
    });

    await user.click(revokeButton);
    expect(confirmMock).toHaveBeenCalledTimes(1);
    expect(apiMock.revokeApiKey).not.toHaveBeenCalled();

    await act(async () => {
      pendingRotations.forEach((deferred) => deferred.resolve({ status: 'stored' }));
      await Promise.resolve();
    });
  });
});

it.each([[0, '$0.00'], [47, '$0.12']])('renders recorded page usage and labels keys with no record', async (tokens, cost) => {
  org = { id: 7 };
  apiMock.getApiKeyInventory.mockResolvedValue({ ...inventoryPage(),
    usage: { '101': { total_tokens: tokens, estimated_cost_usd: tokens === 0 ? 0 : 0.12 } } });
  render(<ApiKeysPage />);
  const alice = (await screen.findByText('sk-alice')).closest('tr')!;
  expect(apiMock.getApiKeyInventory).toHaveBeenCalledWith(expect.objectContaining({ org_id: '7', include_usage: 'true' }));
  expect(apiMock.getTopApiKeyUsage).not.toHaveBeenCalled();
  expect(within(alice).getByText(String(tokens))).toBeInTheDocument();
  expect(within(alice).getByText(String(cost))).toBeInTheDocument();
  const bob = screen.getByText('sk-bob').closest('tr')!;
  expect(within(bob).getByText('No recorded usage')).toBeInTheDocument();
  expect(within(bob).queryByText('$0.00')).toBeNull();
});

it('retains inventory with an explicit unavailable usage status', async () => {
  apiMock.getApiKeyInventory.mockResolvedValue({ ...inventoryPage(), usage: null });
  render(<ApiKeysPage />);
  expect(await screen.findByText('sk-alice')).toBeInTheDocument();
  expect(screen.getByText(/usage attribution unavailable/i)).toBeInTheDocument();
  expect(screen.queryByText('$0.00')).toBeNull();
  expect(apiMock.getTopApiKeyUsage).not.toHaveBeenCalled();
});

it('refreshes page attribution when the selected organization changes', async () => {
  org = { id: 7 };
  apiMock.getApiKeyInventory.mockImplementation(async ({ org_id }) => {
    const row = inventoryPage().items[org_id === '7' ? 0 : 1];
    return { ...inventoryPage(), items: [row], total: 1,
      usage: { [String(row.id)]: { total_tokens: org_id === '7' ? 777 : 888, estimated_cost_usd: 0.01 } } };
  });
  const { rerender } = render(<ApiKeysPage />);
  expect(await screen.findByText('777')).toBeInTheDocument();
  org = { id: 8 };
  rerender(<ApiKeysPage />);
  expect(await screen.findByText('888')).toBeInTheDocument();
  expect(screen.queryByText('777')).toBeNull();
  expect(screen.queryByText('sk-alice')).toBeNull();
  expect(apiMock.getApiKeyInventory).toHaveBeenCalledTimes(2);
  expect(apiMock.getTopApiKeyUsage).not.toHaveBeenCalled();
});

it('labels one-time rotation results and retries only the rejected owner', async () => {
  const user = userEvent.setup();
  apiMock.rotateApiKey.mockImplementationOnce(async () => ({ key: 'temporary-test-value' }))
    .mockRejectedValueOnce(new Error('Denied')).mockResolvedValueOnce({ key: 'temporary-retry-value' });
  render(<ApiKeysPage />);
  await user.click(await screen.findByLabelText('Select all keys'));
  await user.click(screen.getByRole('button', { name: 'Rotate Selected (2)' }));
  expect(await screen.findByText(/Replacement for alice.*101/)).toBeInTheDocument();
  expect(screen.getByText(/bob.*202.*Denied/)).toBeInTheDocument();
  expect(screen.getByLabelText('Select key sk-bob')).toHaveProperty('checked', true);
  expect(screen.getByLabelText('Select key sk-alice')).toHaveProperty('checked', false);
  await user.click(screen.getByRole('button', { name: 'Rotate Selected (1)' }));
  expect(await screen.findByText(/Replacement for bob.*202/)).toBeInTheDocument();
  expect(apiMock.rotateApiKey.mock.calls).toEqual([['1','101'],['2','202'],['2','202']]);
  await user.click(screen.getByRole('button', { name: /Dismiss replacement for alice/ }));
  expect(screen.queryByText('temporary-test-value')).toBeNull();
  expect(screen.getByText('temporary-retry-value')).toBeInTheDocument();
});

it('clears selections and aborts a pending confirmation when the organization changes', async () => {
  const user = userEvent.setup();
  const approval = createDeferred<boolean>();
  confirmMock.mockReturnValue(approval.promise);
  org = { id: 1 };
  const { rerender } = render(<ApiKeysPage />);
  await user.click(await screen.findByLabelText('Select key sk-alice'));
  await user.click(screen.getByRole('button', { name: 'Rotate Selected (1)' }));
  org = { id: 2 };
  apiMock.getApiKeyInventory.mockRejectedValueOnce(new Error('Org B unavailable'));
  rerender(<ApiKeysPage />);
  await screen.findByText('Org B unavailable');
  await act(async () => { approval.resolve(true); });
  expect(apiMock.rotateApiKey).not.toHaveBeenCalled();
  expect(screen.queryByText('sk-alice')).toBeNull();
  expect(screen.queryByRole('button', { name: 'Rotate Selected (1)' })).toBeNull();
});

it('keeps suspended keys visible and independently revocable while disabling rotation', async () => {
  const user = userEvent.setup();
  apiMock.getApiKeyInventory.mockResolvedValue({ total: 1,
    items: [{ id: 42, owner_user_id: 4, owner_username: 'suspended-owner', key_prefix: 'prefix-suspended', status: 'suspended' }],
    summary: { active: 0, needs_rotation: 0, expiring_soon: 0, expiring_week: 0, inactive: 0 } });
  render(<ApiKeysPage />);
  await user.click(await screen.findByLabelText('Select key prefix-suspended'));
  expect(within(screen.getByText('prefix-suspended').closest('tr')!).getByText('Suspended')).toBeInTheDocument();
  expect(screen.getByRole('button', { name: /Rotate Selected/ })).toBeDisabled();
  await user.click(screen.getByRole('button', { name: /Revoke Selected/ }));
  await waitFor(() => expect(apiMock.revokeApiKey).toHaveBeenCalledWith('4', '42'));
});
