/* @vitest-environment jsdom */
import type { ReactNode } from 'react';
import { describe, it, expect, vi, beforeEach, afterEach } from 'vitest';
import { render, screen, waitFor, cleanup, within, act, fireEvent } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import UsersPage from '../page';
import { api } from '@/lib/api-client';
import { formatAxeViolations, getCriticalAndSeriousAxeViolations } from '@/test-utils/axe';
import { getScopedItem } from '@/lib/scoped-storage';

const orgScope = vi.hoisted(() => ({ selectedOrg: null as { id: number; name: string } | null, loading: false }));
const confirmMock = vi.hoisted(() => vi.fn());
const privilegedActionMock = vi.hoisted(() => vi.fn());
const toastSuccessMock = vi.hoisted(() => vi.fn());
const toastErrorMock = vi.hoisted(() => vi.fn());
const toastWarningMock = vi.hoisted(() => vi.fn());
const toastInfoMock = vi.hoisted(() => vi.fn());

const permissionUser = vi.hoisted(() => ({
  id: 1,
  uuid: 'user-1',
  username: 'Alice',
  email: 'alice@example.com',
  role: 'admin',
  is_active: true,
  is_verified: true,
  mfa_enabled: true,
  storage_quota_mb: 100,
  storage_used_mb: 12,
  created_at: '2024-01-01T00:00:00Z',
  updated_at: '2024-01-01T00:00:00Z',
}));

vi.mock('@/components/PermissionGuard', () => ({
  PermissionGuard: ({ children }: { children: ReactNode }) => <>{children}</>,
  default: ({ children }: { children: ReactNode }) => <>{children}</>,
  usePermissions: () => ({
    user: permissionUser,
    permissions: [],
    permissionHints: [],
    roles: ['admin'],
    loading: false,
    hasPermission: () => true,
    hasRole: () => true,
    hasAnyPermission: () => true,
    hasAllPermissions: () => true,
    isAdmin: () => true,
    isSuperAdmin: () => false,
    refresh: async () => {},
  }),
}));

vi.mock('@/components/ResponsiveLayout', () => ({
  ResponsiveLayout: ({ children }: { children: ReactNode }) => (
    <div data-testid="layout">{children}</div>
  ),
}));

vi.mock('@/components/ui/confirm-dialog', () => ({
  useConfirm: () => confirmMock,
}));

vi.mock('@/components/ui/privileged-action-dialog', () => ({
  usePrivilegedActionDialog: () => privilegedActionMock,
}));

vi.mock('@/components/ui/toast', () => ({
  useToast: () => ({
    success: toastSuccessMock,
    error: toastErrorMock,
    warning: toastWarningMock,
    info: toastInfoMock,
  }),
}));

vi.mock('next/navigation', () => ({
  useRouter: () => ({
    push: vi.fn(),
    replace: vi.fn(),
    prefetch: vi.fn(),
  }),
  usePathname: () => '/users',
  useSearchParams: () => new URLSearchParams(),
}));

vi.mock('@/components/OrgContextSwitcher', () => ({
  useOrgContext: () => orgScope,
  OrgContextSwitcher: () => <div data-testid="org-switcher" />,
}));

vi.mock('@/lib/use-url-state', async () => {
  const React = await import('react');
  return {
    useUrlMultiState: (defaults: Record<string, string | number>) => {
      const [values, setValues] = React.useState(defaults);
      return [values, (updates: Partial<typeof defaults>) => setValues((old) => ({ ...old, ...updates }))];
    },
  };
});

vi.mock('@/lib/api-client', () => ({
  api: {
    getUsersPage: vi.fn(),
    getOrganizations: vi.fn(),
    getOrgInvites: vi.fn(),
    getUserMfaStatusBulk: vi.fn(),
    deleteUser: vi.fn(),
    updateUser: vi.fn(),
    createUser: vi.fn(),
    resetUserPassword: vi.fn(),
    securityUnlockUser: vi.fn(),
    setUserMfaRequirement: vi.fn(),
    getUserMfaStatus: vi.fn(),
    inviteUser: vi.fn(),
    getInvitations: vi.fn(),
    revokeInvitation: vi.fn(),
    resendInvitation: vi.fn(),
  },
}));

const apiMock = vi.mocked(api);

const makeUser = (overrides: Partial<Record<string, unknown>> = {}) => ({
  id: 1,
  uuid: 'user-1',
  username: 'Alice',
  email: 'alice@example.com',
  role: 'admin',
  is_active: true,
  is_verified: true,
  mfa_enabled: false,
  storage_quota_mb: 100,
  storage_used_mb: 12,
  created_at: '2024-01-01T00:00:00Z',
  updated_at: '2024-01-01T00:00:00Z',
  ...overrides,
});

beforeEach(() => {
  document.cookie = 'admin_session=12345678-0000-4000-8000-000000000001; path=/';
  orgScope.selectedOrg = null;
  orgScope.loading = false;
  confirmMock.mockResolvedValue(true);
  privilegedActionMock.mockResolvedValue({
    reason: 'Customer requested this change',
    adminPassword: 'AdminPass123!',
  });
  toastSuccessMock.mockClear();
  toastErrorMock.mockClear();
  toastWarningMock.mockClear();
  toastInfoMock.mockClear();

  const defaultUsers = [
    makeUser({ id: 1, username: 'Alice', email: 'alice@example.com', role: 'admin', is_active: true, is_verified: true, mfa_enabled: true }),
    makeUser({ id: 2, uuid: 'user-2', username: 'Bob', email: 'bob@example.com', role: 'user', is_active: false, is_verified: true, mfa_enabled: false }),
    makeUser({ id: 3, uuid: 'user-3', username: 'Carol', email: 'carol@example.com', role: 'service', is_active: true, is_verified: false, mfa_enabled: true }),
  ];
  apiMock.getUsersPage.mockImplementation(async (params = {}) => {
    const matches = defaultUsers.filter((row) =>
      (!params.search || row.username.toLowerCase().includes(params.search.toLowerCase()))
      && (!params.is_active || String(row.is_active) === params.is_active)
      && (!params.is_verified || String(row.is_verified) === params.is_verified)
      && (!params.mfa_enabled || String(row.mfa_enabled) === params.mfa_enabled));
    return { items: matches, total: matches.length, page: 1, limit: 20, pages: 1 };
  });
  apiMock.getOrganizations.mockResolvedValue([
    { id: 11, name: 'Core Org', slug: 'core', owner_user_id: 1, created_at: '2026-01-01', updated_at: '2026-01-01' },
  ]);
  apiMock.getOrgInvites.mockResolvedValue({
    items: [
      {
        id: 1001,
        org_id: 11,
        org_name: 'Core Org',
        role_to_grant: 'member',
        email: 'pending@example.com',
        created_by: 1,
        created_at: '2026-02-17T10:00:00Z',
        expires_at: '2099-02-20T10:00:00Z',
        uses_count: 0,
      },
      {
        id: 1002,
        org_id: 11,
        org_name: 'Core Org',
        role_to_grant: 'admin',
        email: 'accepted@example.com',
        created_by: 1,
        created_at: '2026-02-16T10:00:00Z',
        expires_at: '2099-02-20T10:00:00Z',
        uses_count: 1,
      },
      {
        id: 1003,
        org_id: 11,
        org_name: 'Core Org',
        role_to_grant: 'member',
        email: 'expired@example.com',
        created_by: 1,
        created_at: '2026-01-01T10:00:00Z',
        expires_at: '2026-01-05T10:00:00Z',
        uses_count: 0,
      },
    ],
  });
  apiMock.getUserMfaStatus.mockImplementation(async (userId: string) => {
    if (userId === '2') return { enabled: false };
    if (userId === '3') return { enabled: true };
    return { enabled: true };
  });
  apiMock.getUserMfaStatusBulk.mockResolvedValue({
    mfa_status: { '1': true, '2': false, '3': true },
    failed_user_ids: [],
  });
  apiMock.deleteUser.mockResolvedValue({});
  apiMock.updateUser.mockResolvedValue({});
  apiMock.createUser.mockResolvedValue({});
  apiMock.resetUserPassword.mockResolvedValue({});
  apiMock.securityUnlockUser.mockResolvedValue({ unlocked: true });
  apiMock.setUserMfaRequirement.mockResolvedValue({});
  apiMock.getUserMfaStatus.mockResolvedValue({ enabled: false });
  apiMock.getInvitations.mockResolvedValue({
    items: [
      {
        id: 'inv-001',
        email: 'invited@example.com',
        role: 'user',
        status: 'pending',
        invited_by: 'Alice',
        created_at: '2026-03-20T10:00:00Z',
        expires_at: '2026-03-27T10:00:00Z',
        email_sent: true,
        email_error: null,
      },
    ],
    total: 1,
  });
  apiMock.inviteUser.mockResolvedValue({
    id: 'inv-new',
    email: 'new@example.com',
    role: 'user',
    status: 'pending',
    email_sent: true,
    email_error: null,
  });
  apiMock.revokeInvitation.mockResolvedValue({
    id: 'inv-001',
    status: 'revoked',
  });
  apiMock.resendInvitation.mockResolvedValue({
    id: 'inv-001',
    email: 'invited@example.com',
    role: 'user',
    status: 'pending',
    email_sent: true,
    email_error: null,
    resend_count: 1,
    last_resent_at: '2026-03-27T10:00:00Z',
  });
});

afterEach(() => {
  cleanup();
  document.cookie = 'admin_auth_mode=; max-age=0; path=/';
  vi.resetAllMocks();
});

describe('UsersPage', () => {
  it('has no critical/serious axe violations in the default state', async () => {
    const { container } = render(<UsersPage />);

    await screen.findByText('Organization Invitations');
    const violations = await getCriticalAndSeriousAxeViolations(container);
    expect(violations, formatAxeViolations(violations)).toEqual([]);
  });

  it('renders invitation funnel metrics and mixed invitation statuses', async () => {
    render(<UsersPage />);

    await screen.findByText('Organization Invitations');
    expect(await screen.findByText('pending@example.com')).toBeInTheDocument();
    expect(screen.getByTestId('invitation-total-sent').textContent).toContain('3');
    expect(screen.getByTestId('invitation-total-accepted').textContent).toContain('1');
    expect(screen.getByTestId('invitation-conversion-rate').textContent).toContain('33.3%');

    expect(screen.getByText('accepted@example.com')).toBeInTheDocument();
    expect(screen.getByText('expired@example.com')).toBeInTheDocument();
    expect(screen.getByText('sent')).toBeInTheDocument();
    expect(screen.getByText('accepted')).toBeInTheDocument();
    expect(screen.getByText('expired')).toBeInTheDocument();
  });

  it('disables selection and deletion for the current user', async () => {
    render(<UsersPage />);

    const checkbox = await screen.findByRole('checkbox', {
      name: /select user alice/i,
    });
    const row = checkbox.closest('tr');
    expect(row).not.toBeNull();

    const currentUserCheckbox = within(row as HTMLElement).getByRole('checkbox', {
      name: /select user alice/i,
    });
    expect(currentUserCheckbox).toBeDisabled();

    const deleteButton = within(row as HTMLElement).getByTitle('Cannot delete yourself');
    expect(deleteButton).toBeDisabled();
  });

  it('renders Users List before collapsed Pending Invitations and Organization Invitations panels with count badges', async () => {
    render(<UsersPage />);

    const usersHeading = await screen.findByText('Users List');
    const pendingHeading = await screen.findByText('Pending Invitations');
    const orgHeading = await screen.findByText('Organization Invitations');

    expect(
      usersHeading.compareDocumentPosition(pendingHeading) & Node.DOCUMENT_POSITION_FOLLOWING
    ).toBeTruthy();
    expect(
      usersHeading.compareDocumentPosition(orgHeading) & Node.DOCUMENT_POSITION_FOLLOWING
    ).toBeTruthy();

    const pendingDetails = pendingHeading.closest('details') as HTMLDetailsElement | null;
    const orgDetails = orgHeading.closest('details') as HTMLDetailsElement | null;
    expect(pendingDetails).not.toBeNull();
    expect(orgDetails).not.toBeNull();
    expect(pendingDetails?.open).toBe(false);
    expect(orgDetails?.open).toBe(false);

    expect(screen.getByTestId('pending-invitations-count').textContent).toMatch(/1/);
    expect(screen.getByTestId('org-invitations-count').textContent).toMatch(/3/);
    expect(screen.getByTestId('org-invitations-expired-count').textContent).toMatch(/1/);

    const pendingSummary = pendingDetails?.querySelector('summary') as HTMLElement;
    const orgSummary = orgDetails?.querySelector('summary') as HTMLElement;
    for (const summary of [pendingSummary, orgSummary]) {
      expect(summary.className).toContain('[&::-webkit-details-marker]:hidden');
      expect(summary.querySelector('span div')).toBeNull();
    }
  });

  it('surfaces Error loading badges inside collapsed invitation summaries when API loads fail', async () => {
    apiMock.getInvitations.mockRejectedValue(new Error('Direct invites unavailable'));
    apiMock.getOrgInvites.mockRejectedValue(new Error('Org invites unavailable'));

    render(<UsersPage />);

    const pendingPanel = await screen.findByTestId('pending-invitations-panel') as HTMLDetailsElement;
    const orgPanel = await screen.findByTestId('org-invitations-panel') as HTMLDetailsElement;
    expect(pendingPanel.open).toBe(false);
    expect(orgPanel.open).toBe(false);

    const pendingSummary = pendingPanel.querySelector('summary') as HTMLElement;
    const orgSummary = orgPanel.querySelector('summary') as HTMLElement;

    const pendingErrorBadge = await within(pendingSummary).findByTestId('pending-invitations-error-badge');
    expect(pendingErrorBadge.textContent).toBe('Error loading');
    expect(pendingErrorBadge.className).toContain('bg-destructive');

    const orgErrorBadge = await within(orgSummary).findByTestId('org-invitations-error-badge');
    expect(orgErrorBadge.textContent).toBe('Error loading');
    expect(orgErrorBadge.className).toContain('bg-destructive');
  });

  it('renders accessible MFA icons with text, secondary text-xs Dormant badge, and dark-safe bg-muted storage track', async () => {
    apiMock.getUsersPage.mockResolvedValue({
      items: [
        makeUser({ id: 1, username: 'Alice', mfa_enabled: true, last_login: new Date().toISOString() }),
        makeUser({ id: 2, uuid: 'user-2', username: 'Bob', mfa_enabled: false, last_login: '2024-01-01T00:00:00Z' }),
      ],
      total: 2,
      page: 1,
      limit: 20,
      pages: 1,
    });

    render(<UsersPage />);

    const aliceRow = (await screen.findByRole('checkbox', { name: /select user alice/i })).closest('tr') as HTMLElement;
    const bobRow = screen.getByRole('checkbox', { name: /select user bob/i }).closest('tr') as HTMLElement;

    const mfaEnabled = within(aliceRow).getByText('Enabled');
    expect(mfaEnabled).toBeInTheDocument();
    expect(mfaEnabled.parentElement?.className).toContain('text-emerald-700');
    expect(mfaEnabled.parentElement?.className).not.toContain('text-emerald-600');
    expect(mfaEnabled.parentElement?.querySelector('svg[aria-hidden="true"]')).not.toBeNull();
    expect(aliceRow.textContent).not.toContain('\u2713');

    const mfaOff = within(bobRow).getByText('Off');
    expect(mfaOff).toBeInTheDocument();
    expect(mfaOff.parentElement?.querySelector('svg[aria-hidden="true"]')).not.toBeNull();

    const dormantBadge = within(bobRow).getByText('Dormant');
    expect(dormantBadge.className).toContain('text-xs');
    expect(dormantBadge.className).toContain('bg-secondary');
    expect(dormantBadge.className).not.toContain('text-[10px]');
    expect(dormantBadge.className).not.toContain('bg-destructive');

    const progressBars = screen.getAllByRole('progressbar');
    expect(progressBars.length).toBeGreaterThan(0);
    for (const bar of progressBars) {
      expect(bar.className).toContain('bg-muted');
      expect(bar.className).not.toContain('bg-gray-200');
    }
  });

  it('marks only valid logins strictly older than 90 days as dormant', async () => {
    const now = Date.UTC(2026, 11, 10);
    const day = 86_400_000;
    const rows = [
      ['Never used', undefined], ['Invalid date', 'invalid'], ['Recent', new Date(now - day).toISOString()],
      ['Threshold', new Date(now - 90 * day).toISOString()], ['Old', new Date(now - 90 * day - 1).toISOString()],
    ].map(([username, last_login], i) => makeUser({ id: i + 1, username, last_login }));
    vi.spyOn(Date, 'now').mockReturnValue(now);
    apiMock.getUsersPage.mockResolvedValue({ items: rows, total: 5, page: 1, limit: 20, pages: 1 });
    try {
      render(<UsersPage />);
      const row = async (name: string) => within((await screen.findByRole('checkbox', { name: `Select user ${name}` })).closest('tr')!);
      expect((await row('Never used')).getByText('Never')).toBeInTheDocument();
      expect((await row('Invalid date')).getByText('Unknown')).toBeInTheDocument();
      expect((await row('Old')).getByText('Dormant')).toBeInTheDocument();
      expect(screen.getAllByText('Dormant')).toHaveLength(1);
    } finally {
      vi.restoreAllMocks();
    }
  });

  it('loads the first and final windows of a 205-user directory from the server', async () => {
    const user = userEvent.setup();
    const rows = Array.from({ length: 205 }, (_, i) => makeUser({ id: i + 1, username: `Member ${i + 1}` }));
    apiMock.getUsersPage.mockImplementation(async (params = {}) => {
      const page = Number(params.page);
      const limit = Number(params.limit);
      if (limit < 1 || limit > 100) throw new Error('Invalid page size');
      return { items: rows.slice((page - 1) * limit, page * limit), total: 205, limit, page, pages: 11 };
    });
    render(<UsersPage />);
    expect(await screen.findByText('Showing 1-20 of 205')).toBeInTheDocument();
    expect(screen.getAllByRole('checkbox', { name: /^select user member/i })).toHaveLength(20);
    await user.click(screen.getByRole('button', { name: 'Go to last page' }));
    expect(await screen.findByText('Member 205')).toBeInTheDocument();
    expect(screen.getByText('Showing 201-205 of 205')).toBeInTheDocument();
    expect(screen.getAllByRole('checkbox', { name: /^select user member/i })).toHaveLength(5);
    expect(apiMock.getUsersPage).toHaveBeenLastCalledWith(expect.objectContaining({ page: '11', limit: '20' }));
  });

  it('sends combined search and filter params to user API', async () => {
    const user = userEvent.setup();
    render(<UsersPage />);

    await screen.findByText('Bob');
    await user.type(screen.getByLabelText(/search users by username or email/i), 'bob');
    await user.selectOptions(screen.getByLabelText(/filter by user status/i), 'inactive');
    await user.selectOptions(screen.getByLabelText(/filter by verification state/i), 'verified');
    await user.selectOptions(screen.getByLabelText(/filter by mfa status/i), 'disabled');

    await waitFor(() => {
      expect(apiMock.getUsersPage).toHaveBeenLastCalledWith(
        expect.objectContaining({
          limit: '20',
          page: '1',
          search: 'bob',
          is_active: 'false',
          is_verified: 'true',
          mfa_enabled: 'false',
        })
      );
    });
  });

  it('applies search and filters together with AND logic', async () => {
    const user = userEvent.setup();
    render(<UsersPage />);

    await screen.findByText('Bob');
    await user.type(screen.getByLabelText(/search users by username or email/i), 'bob');
    await user.selectOptions(screen.getByLabelText(/filter by user status/i), 'inactive');
    await user.selectOptions(screen.getByLabelText(/filter by verification state/i), 'verified');
    await user.selectOptions(screen.getByLabelText(/filter by mfa status/i), 'disabled');

    expect(await screen.findByText('Bob')).toBeInTheDocument();
    await waitFor(() => {
      expect(screen.queryByRole('checkbox', { name: /select user alice/i })).not.toBeInTheDocument();
      expect(screen.queryByRole('checkbox', { name: /select user carol/i })).not.toBeInTheDocument();
    });
  });

  it.each(['jwt', 'single_user'])('retains each failed target and retries only that user in %s mode', async (mode) => {
    document.cookie = `admin_auth_mode=${mode}; path=/`;
    const rows = ['Adele', 'Bea', 'Cora', 'Dina', 'Ester'].map((username, i) => makeUser({ username, role: 'user', id: i + 2 }));
    apiMock.getUsersPage.mockImplementation(async () => ({ items: [...rows], total: 5, page: 1, limit: 20, pages: 1 }));
    let denied = true;
    apiMock.updateUser.mockImplementation(async (id, data) => {
      if (id === '6' && denied) throw new Error('Role change denied');
      const row = rows.find((item) => item.id === Number(id))!;
      row.role = String(data.role);
      return {};
    });
    render(<UsersPage />);
    await userEvent.click(await screen.findByRole('checkbox', { name: 'Select all visible users' }));
    await userEvent.selectOptions(screen.getByRole('combobox', { name: 'Bulk role selection' }), 'admin');
    const assign = screen.getByRole('button', { name: 'Assign Role' });
    fireEvent.click(assign);
    fireEvent.click(assign);
    expect(await screen.findByText(/Ester.*Role change denied/)).toBeInTheDocument();
    expect(apiMock.updateUser).toHaveBeenCalledTimes(5);
    expect(apiMock.updateUser).toHaveBeenCalledWith('6', {
      role: 'admin', reason: 'Customer requested this change', ...(mode === 'jwt' ? { admin_password: 'AdminPass123!' } : {}),
    });
    expect(privilegedActionMock).toHaveBeenCalledWith(expect.objectContaining({ requirePassword: mode === 'jwt' }));
    expect(await screen.findByText('1 selected')).toBeInTheDocument();
    for (const subject of rows.slice(0, 4)) {
      const check = screen.getByRole('checkbox', { name: `Select user ${subject.username}` });
      expect((check as HTMLInputElement).checked).toBe(false);
      expect(within(check.closest('tr')!).getByText('admin')).toBeInTheDocument();
    }
    expect((screen.getByRole('checkbox', { name: 'Select user Ester' }) as HTMLInputElement).checked).toBe(true);
    denied = false;
    await userEvent.click(screen.getByRole('button', { name: 'Assign Role' }));
    expect(apiMock.updateUser.mock.calls.map(([id]) => id)).toEqual(['2','3','4','5','6','6']);
    await waitFor(() => expect(screen.queryByText(/Role change denied/)).toBeNull());
  });

  it('drops an outstanding confirmation after the organization changes', async () => {
    let finish!: (value: { reason: string; adminPassword: string }) => void;
    privilegedActionMock.mockImplementation(() => new Promise((resolve) => { finish = resolve; }));
    orgScope.loading = true;
    const tree = render(<UsersPage />);
    expect(screen.queryByRole('button', { name: 'Save view' })).toBeNull();
    expect(apiMock.getUsersPage).not.toHaveBeenCalled();
    orgScope.selectedOrg = { id: 12, name: 'First' };
    orgScope.loading = false;
    tree.rerender(<UsersPage />);
    await userEvent.click(await screen.findByRole('checkbox', { name: 'Select user Bob' }));
    await userEvent.click(screen.getByRole('button', { name: 'Activate' }));
    orgScope.selectedOrg = { id: 13, name: 'Second' };
    tree.rerender(<UsersPage />);
    await act(async () => finish({ reason: 'Confirmed change', adminPassword: 'Password1!' }));
    expect(apiMock.updateUser).not.toHaveBeenCalled();
    expect(((await screen.findByRole('checkbox', { name: 'Select user Bob' })) as HTMLInputElement).checked).toBe(false);
  });

  it('preserves the selection and performs no write after a cancelled bulk action', async () => {
    privilegedActionMock.mockResolvedValue(null);
    render(<UsersPage />);
    const checkbox = await screen.findByRole('checkbox', { name: 'Select user Bob' });
    await userEvent.click(checkbox);
    await userEvent.click(screen.getByRole('button', { name: 'Activate' }));
    expect(apiMock.updateUser).not.toHaveBeenCalled();
    expect((checkbox as HTMLInputElement).checked).toBe(true);
  });

  it('supports bulk role assignment from the selected role dropdown', async () => {
    const user = userEvent.setup();
    render(<UsersPage />);

    await screen.findByText('Bob');
    await user.click(screen.getByRole('checkbox', { name: /select user bob/i }));
    await user.selectOptions(screen.getByLabelText(/bulk role selection/i), 'admin');
    await user.click(screen.getByRole('button', { name: 'Assign Role' }));

    await waitFor(() => {
      expect(privilegedActionMock).toHaveBeenCalledWith(
        expect.objectContaining({ title: 'Assign role to selected users' })
      );
    });
    await waitFor(() => {
      expect(apiMock.updateUser).toHaveBeenCalledWith('2', {
        role: 'admin',
        reason: 'Customer requested this change',
        admin_password: 'AdminPass123!',
      });
    });
  });

  it('does not offer bulk password reset from the list view', async () => {
    const user = userEvent.setup();
    render(<UsersPage />);

    await screen.findByText('Bob');
    await user.click(screen.getByRole('checkbox', { name: /select user bob/i }));

    expect(screen.queryByRole('button', { name: 'Reset Passwords' })).not.toBeInTheDocument();
  });

  it('supports bulk MFA requirement updates for selected users', async () => {
    const user = userEvent.setup();
    render(<UsersPage />);

    await screen.findByText('Bob');
    await user.click(screen.getByRole('checkbox', { name: /select user bob/i }));
    await user.click(screen.getByRole('button', { name: 'Require MFA' }));

    await waitFor(() => {
      expect(privilegedActionMock).toHaveBeenCalledWith(
        expect.objectContaining({ title: 'Require MFA for selected users' })
      );
    });
    await waitFor(() => {
      expect(apiMock.setUserMfaRequirement).toHaveBeenCalledWith('2', {
        require_mfa: true,
        reason: 'Customer requested this change',
        admin_password: 'AdminPass123!',
      });
    });
    await waitFor(() => {
      expect(apiMock.getUsersPage).toHaveBeenCalledTimes(2);
    });
  });

  it('round-trips a saved view through save, apply, and delete', async () => {
    const user = userEvent.setup();
    render(<UsersPage />);

    const searchInput = screen.getByLabelText(/search users by username or email/i) as HTMLInputElement;

    await screen.findByText('Bob');
    await user.type(searchInput, 'bob');
    await user.click(screen.getByRole('button', { name: 'Save view' }));
    await user.type(screen.getByLabelText('View name'), 'Bob only');
    await user.click(within(screen.getByRole('dialog')).getByRole('button', { name: 'Save view' }));

    await waitFor(() => {
      expect(toastSuccessMock).toHaveBeenCalledWith('Saved view', 'Bob only has been added.');
    });
    expect(getScopedItem('admin_users_saved_views')).toContain('Bob only');

    await user.clear(searchInput);
    await waitFor(() => {
      expect(searchInput.value).toBe('');
    });

    await user.selectOptions(
      screen.getByLabelText('Saved views'),
      await screen.findByRole('option', { name: 'Bob only' })
    );

    await waitFor(() => {
      expect(searchInput.value).toBe('bob');
    });
    expect(await screen.findByText('Bob')).toBeInTheDocument();

    await user.click(screen.getByRole('button', { name: 'Delete view' }));

    await waitFor(() => {
      expect(confirmMock).toHaveBeenCalledWith(
        expect.objectContaining({ title: 'Delete saved view' })
      );
    });
    await waitFor(() => {
      expect(getScopedItem('admin_users_saved_views') ?? '').not.toContain('Bob only');
    });
  });

  it('renders the Pending Invitations section with direct invitations', async () => {
    render(<UsersPage />);

    await screen.findByText('Pending Invitations');
    expect(screen.getByText('invited@example.com')).toBeInTheDocument();
    expect(screen.getByTestId('direct-invitation-row-inv-001')).toBeInTheDocument();
  });

  it('shows the Invite User button and opens the invite dialog', async () => {
    const user = userEvent.setup();
    render(<UsersPage />);

    const inviteButton = await screen.findByRole('button', { name: /invite user/i });
    expect(inviteButton).toBeInTheDocument();

    await user.click(inviteButton);
    expect(await screen.findByText('Invite user')).toBeInTheDocument();
    expect(screen.getByLabelText('Email address')).toBeInTheDocument();
    expect(screen.getByLabelText('Role')).toBeInTheDocument();
  });

  it('sends an invitation when the invite form is submitted', async () => {
    const user = userEvent.setup();
    render(<UsersPage />);

    await user.click(await screen.findByRole('button', { name: /invite user/i }));
    await user.type(screen.getByLabelText('Email address'), 'new@example.com');
    await user.click(screen.getByRole('button', { name: /send invitation/i }));

    await waitFor(() => {
      expect(apiMock.inviteUser).toHaveBeenCalledWith({
        email: 'new@example.com',
        role: 'user',
      });
    });
    await waitFor(() => {
      expect(toastSuccessMock).toHaveBeenCalled();
    });
  });

  it('revokes an invitation when the revoke button is clicked', async () => {
    const user = userEvent.setup();
    render(<UsersPage />);

    await screen.findByText('Pending Invitations');
    const row = screen.getByTestId('direct-invitation-row-inv-001');
    const revokeButton = within(row).getByTitle('Revoke invitation');

    await user.click(revokeButton);

    await waitFor(() => {
      expect(confirmMock).toHaveBeenCalledWith(
        expect.objectContaining({ title: 'Revoke invitation' })
      );
    });
    await waitFor(() => {
      expect(apiMock.revokeInvitation).toHaveBeenCalledWith('inv-001');
    });
  });

  it('shows empty state when no direct invitations exist', async () => {
    apiMock.getInvitations.mockResolvedValue({ items: [], total: 0 });
    render(<UsersPage />);

    await screen.findByText('Pending Invitations');
    expect(screen.getByText('No invitations')).toBeInTheDocument();
  });

  it('renders a resend button on pending invitation rows', async () => {
    apiMock.getInvitations.mockResolvedValue({
      items: [
        {
          id: 'inv-resend',
          email: 'resendme@example.com',
          role: 'user',
          status: 'pending',
          invited_by: 'Alice',
          created_at: '2026-03-20T10:00:00Z',
          expires_at: '2099-03-27T10:00:00Z',
          email_sent: true,
          email_error: null,
          resend_count: 0,
        },
      ],
      total: 1,
    });
    render(<UsersPage />);

    const row = await screen.findByTestId('direct-invitation-row-inv-resend');
    const resendBtn = within(row).getByLabelText('Resend invitation');
    expect(resendBtn).toBeInTheDocument();
    expect(resendBtn).not.toBeDisabled();
  });

  it('disables resend button when resend_count >= 3', async () => {
    apiMock.getInvitations.mockResolvedValue({
      items: [
        {
          id: 'inv-maxed',
          email: 'maxed@example.com',
          role: 'user',
          status: 'pending',
          invited_by: 'Alice',
          created_at: '2026-03-20T10:00:00Z',
          expires_at: '2099-03-27T10:00:00Z',
          email_sent: true,
          email_error: null,
          resend_count: 3,
        },
      ],
      total: 1,
    });
    render(<UsersPage />);

    const row = await screen.findByTestId('direct-invitation-row-inv-maxed');
    const resendBtn = within(row).getByLabelText('Resend invitation');
    expect(resendBtn).toBeDisabled();
  });

  it('calls resendInvitation API when resend button is clicked', async () => {
    const user = userEvent.setup();
    apiMock.getInvitations.mockResolvedValue({
      items: [
        {
          id: 'inv-click',
          email: 'click@example.com',
          role: 'user',
          status: 'pending',
          invited_by: 'Alice',
          created_at: '2026-03-20T10:00:00Z',
          expires_at: '2099-03-27T10:00:00Z',
          email_sent: false,
          email_error: 'delivery failed',
          resend_count: 1,
        },
      ],
      total: 1,
    });
    apiMock.resendInvitation.mockResolvedValue({
      id: 'inv-click',
      email: 'click@example.com',
      role: 'user',
      status: 'pending',
      email_sent: true,
      email_error: null,
      resend_count: 2,
      last_resent_at: '2026-03-27T12:00:00Z',
    });
    render(<UsersPage />);

    const row = await screen.findByTestId('direct-invitation-row-inv-click');
    const resendBtn = within(row).getByLabelText('Resend invitation');
    await user.click(resendBtn);

    await waitFor(() => {
      expect(apiMock.resendInvitation).toHaveBeenCalledWith('inv-click');
    });
  });

  it('emits a persistent warning toast instead of success when invite or resend email delivery fails', async () => {
    const user = userEvent.setup();
    apiMock.inviteUser.mockResolvedValueOnce({
      id: 'inv-unsent',
      email: 'unsent@example.com',
      role: 'user',
      status: 'pending',
      email_sent: false,
      email_error: 'SMTP unreachable',
    });
    apiMock.resendInvitation.mockResolvedValueOnce({
      id: 'inv-001',
      email: 'invited@example.com',
      role: 'user',
      status: 'pending',
      email_sent: false,
      email_error: 'SMTP timeout',
      resend_count: 1,
      last_resent_at: '2026-03-27T12:00:00Z',
    });

    render(<UsersPage />);

    await user.click(await screen.findByRole('button', { name: /invite user/i }));
    await user.type(screen.getByLabelText('Email address'), 'unsent@example.com');
    await user.click(screen.getByRole('button', { name: /send invitation/i }));

    await waitFor(() => {
      expect(toastWarningMock).toHaveBeenCalledWith(
        'Invitation created',
        expect.stringContaining('SMTP unreachable'),
      );
    });
    expect(toastSuccessMock).not.toHaveBeenCalled();

    toastWarningMock.mockClear();
    const row = await screen.findByTestId('direct-invitation-row-inv-001');
    await user.click(within(row).getByLabelText('Resend invitation'));

    await waitFor(() => {
      expect(toastWarningMock).toHaveBeenCalledWith(
        'Invitation renewed',
        expect.stringContaining('SMTP timeout'),
      );
    });
    expect(toastSuccessMock).not.toHaveBeenCalled();
  });

  it('passes confirmVariant destructive to privileged action dialogs for delete, bulk delete, and bulk Clear MFA', async () => {
    const user = userEvent.setup();
    render(<UsersPage />);

    const bobRow = (await screen.findByRole('checkbox', { name: /select user bob/i })).closest('tr') as HTMLElement;
    await user.click(within(bobRow).getByRole('button', { name: 'Delete user' }));

    await waitFor(() => {
      expect(privilegedActionMock).toHaveBeenCalledWith(
        expect.objectContaining({
          title: 'Delete User',
          confirmVariant: 'destructive',
        }),
      );
    });

    privilegedActionMock.mockClear();
    await user.click(screen.getByRole('checkbox', { name: /select user bob/i }));
    await user.click(screen.getByRole('button', { name: 'Clear MFA' }));

    await waitFor(() => {
      expect(privilegedActionMock).toHaveBeenCalledWith(
        expect.objectContaining({
          title: 'Clear MFA requirement for selected users',
          confirmVariant: 'destructive',
        }),
      );
    });

    privilegedActionMock.mockClear();
    await user.click(screen.getByRole('checkbox', { name: /select user bob/i }));
    await user.click(screen.getByRole('button', { name: 'Delete' }));

    await waitFor(() => {
      expect(privilegedActionMock).toHaveBeenCalledWith(
        expect.objectContaining({
          title: 'Delete selected users',
          confirmVariant: 'destructive',
        }),
      );
    });
  });

  describe('a locked account (TASK-15699)', () => {
    const withDana = () =>
      apiMock.getUsersPage.mockResolvedValue({total: 2, page: 1, limit: 20, pages: 1, items: [
        makeUser({ id: 2, uuid: 'user-2', username: 'Bob', email: 'bob@example.com', role: 'user' }),
        makeUser({
          id: 4, uuid: 'user-4', username: 'Dana', email: 'dana@example.com', role: 'user',
          security_locked_at: '2026-11-28T10:00:00Z',
        }),
      ]});
    const rowOf = async (name: string) => (await screen.findByText(name)).closest('tr') as HTMLElement;

    it.each([
      { name: 'Bob', button: 'Activate user', active: true },
      { name: 'Carol', button: 'Deactivate user', active: false },
    ])('guards $button through confirmation and enables retry after a failure', async ({ name, button, active }) => {
      let fail!: (cause: Error) => void;
      apiMock.updateUser.mockImplementationOnce(() => new Promise((_resolve, reject) => { fail = reject; }));
      render(<UsersPage />);
      const toggle = within(await rowOf(name)).getByRole('button', { name: button });

      act(() => {
        fireEvent.click(toggle);
        fireEvent.click(toggle);
      });
      await waitFor(() => expect(apiMock.updateUser).toHaveBeenCalledTimes(1));
      expect(privilegedActionMock).toHaveBeenCalledTimes(1);
      expect(toggle).toBeDisabled();
      expect(apiMock.updateUser).toHaveBeenCalledWith(expect.any(String), expect.objectContaining({ is_active: active }));
      await act(async () => fail(new Error('Update unavailable')));
      expect(toggle).not.toBeDisabled();
    });

    it('shows Locked and Unlock only on a locked account', async () => {
      withDana();
      render(<UsersPage />);

      const dana = within(await rowOf('Dana'));
      expect(dana.getByText('Locked')).toBeInTheDocument();
      expect(dana.getByLabelText('Unlock account')).toBeInTheDocument();
      const bob = within(await rowOf('Bob'));
      expect(bob.queryByText('Locked')).toBeNull();
      expect(bob.queryByLabelText('Unlock account')).toBeNull();
    });

    it('unlocks a locked account through the privileged-action dialog', async () => {
      const user = userEvent.setup();
      withDana();
      render(<UsersPage />);

      await user.click(within(await rowOf('Dana')).getByLabelText('Unlock account'));

      await waitFor(() => expect(toastSuccessMock).toHaveBeenCalledWith('Account unlocked', 'Dana is no longer locked.'));
      expect(privilegedActionMock).toHaveBeenCalledWith(
        expect.objectContaining({
          title: 'Unlock Account',
          confirmText: 'Unlock',
          message: expect.stringMatching(/may have been compromised.*existing password can be used again/i),
        }),
      );
      expect(apiMock.securityUnlockUser).toHaveBeenCalledWith('4', {
        reason: 'Customer requested this change',
        admin_password: 'AdminPass123!',
      });
      await waitFor(() => expect(apiMock.getUsersPage).toHaveBeenCalledTimes(2));
    });

    it('sends a single unlock while the row action is pending', async () => {
      withDana();
      let finish!: (value: { unlocked: boolean }) => void;
      apiMock.securityUnlockUser.mockImplementationOnce(() => new Promise(resolve => { finish = resolve; }));
      render(<UsersPage />);
      const unlock = within(await rowOf('Dana')).getByRole('button', { name: 'Unlock account' });

      act(() => {
        fireEvent.click(unlock);
        fireEvent.click(unlock);
      });
      await waitFor(() => expect(apiMock.securityUnlockUser).toHaveBeenCalledTimes(1));
      expect(unlock).toBeDisabled();
      expect(privilegedActionMock).toHaveBeenCalledTimes(1);
      await act(async () => finish({ unlocked: true }));
    });

    it('says the account was not locked when the server answers unlocked: false', async () => {
      const user = userEvent.setup();
      withDana();
      apiMock.securityUnlockUser.mockResolvedValue({ unlocked: false });
      render(<UsersPage />);

      await user.click(within(await rowOf('Dana')).getByLabelText('Unlock account'));

      await waitFor(() => expect(toastInfoMock).toHaveBeenCalledWith('Not locked', 'This account was not locked.'));
      expect(toastSuccessMock).not.toHaveBeenCalled();
      await waitFor(() => expect(apiMock.getUsersPage).toHaveBeenCalledTimes(2));
    });

    it('shows the refusal and keeps the list when the unlock fails', async () => {
      const user = userEvent.setup();
      withDana();
      apiMock.securityUnlockUser.mockRejectedValue(new Error('Reauthentication failed'));
      render(<UsersPage />);

      await user.click(within(await rowOf('Dana')).getByLabelText('Unlock account'));

      await waitFor(() => expect(toastErrorMock).toHaveBeenCalledWith('Unlock failed', 'Reauthentication failed'));
      expect(apiMock.getUsersPage).toHaveBeenCalledTimes(1);
    });

    it('sends nothing when the dialog is cancelled', async () => {
      const user = userEvent.setup();
      withDana();
      privilegedActionMock.mockResolvedValueOnce(null);
      render(<UsersPage />);

      await user.click(within(await rowOf('Dana')).getByLabelText('Unlock account'));

      await waitFor(() => expect(privilegedActionMock).toHaveBeenCalledTimes(1));
      expect(apiMock.securityUnlockUser).not.toHaveBeenCalled();
      expect(apiMock.getUsersPage).toHaveBeenCalledTimes(1);
    });
  });
});
