/* @vitest-environment jsdom */
import type { ReactNode } from 'react';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { act, cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import UserDetailPage from '../page';
import { api } from '@/lib/api-client';

const confirmMock = vi.hoisted(() => vi.fn());
const privilegedActionMock = vi.hoisted(() => vi.fn());
const toastSuccessMock = vi.hoisted(() => vi.fn());
const toastInfoMock = vi.hoisted(() => vi.fn());
const toastErrorMock = vi.hoisted(() => vi.fn());
const pushMock = vi.hoisted(() => vi.fn());

vi.mock('next/link', () => ({
  default: ({ href, children }: { href: string; children: ReactNode }) => <a href={href}>{children}</a>,
}));

vi.mock('next/navigation', () => ({
  useParams: () => ({ id: '42' }),
  useRouter: () => ({
    push: pushMock,
    replace: vi.fn(),
    prefetch: vi.fn(),
  }),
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
    info: toastInfoMock,
  }),
}));

vi.mock('@/lib/api-client', () => {
  class MockApiError extends Error {
    status?: number;

    constructor(message: string, status?: number) {
      super(message);
      this.status = status;
    }
  }

  return {
    ApiError: MockApiError,
    api: {
      getUser: vi.fn(),
      getCurrentUser: vi.fn(),
      getUserOrgMemberships: vi.fn(),
      getUserTeamMemberships: vi.fn(),
      getUserMfaStatus: vi.fn(),
      getUserSessions: vi.fn(),
      revokeAllUserSessions: vi.fn(),
      getAuditLogs: vi.fn(),
      getUserEffectivePermissions: vi.fn(),
      getUserPermissionOverrides: vi.fn(),
      getPermissions: vi.fn(),
      getUserRateLimits: vi.fn(),
      setUserRateLimits: vi.fn(),
      addUserPermissionOverride: vi.fn(),
      updateUser: vi.fn(),
      resetUserPassword: vi.fn(),
      securityUnlockUser: vi.fn(),
    },
  };
});

type ApiMock = {
  getUser: ReturnType<typeof vi.fn>;
  getCurrentUser: ReturnType<typeof vi.fn>;
  getUserOrgMemberships: ReturnType<typeof vi.fn>;
  getUserTeamMemberships: ReturnType<typeof vi.fn>;
  getUserMfaStatus: ReturnType<typeof vi.fn>;
  getUserSessions: ReturnType<typeof vi.fn>;
  revokeAllUserSessions: ReturnType<typeof vi.fn>;
  getAuditLogs: ReturnType<typeof vi.fn>;
  getUserEffectivePermissions: ReturnType<typeof vi.fn>;
  getUserPermissionOverrides: ReturnType<typeof vi.fn>;
  getPermissions: ReturnType<typeof vi.fn>;
  getUserRateLimits: ReturnType<typeof vi.fn>;
  setUserRateLimits: ReturnType<typeof vi.fn>;
  addUserPermissionOverride: ReturnType<typeof vi.fn>;
  updateUser: ReturnType<typeof vi.fn>;
  resetUserPassword: ReturnType<typeof vi.fn>;
  securityUnlockUser: ReturnType<typeof vi.fn>;
};

const apiMock = api as unknown as ApiMock;

const userDetail = {
  id: 42,
  uuid: 'user-42',
  username: 'demo-user',
  can_manage: true,
  email: 'demo@example.com',
  role: 'user',
  is_active: true,
  is_verified: true,
  storage_quota_mb: 1024,
  storage_used_mb: 32,
  created_at: '2026-01-01T00:00:00Z',
  updated_at: '2026-01-01T00:00:00Z',
  metadata: {
    force_password_change: true,
  },
};

beforeEach(() => {
  confirmMock.mockResolvedValue(true);
  privilegedActionMock.mockResolvedValue({
    reason: 'Customer requested this change',
    adminPassword: 'AdminPass123!',
  });
  toastSuccessMock.mockClear();
  toastErrorMock.mockClear();
  pushMock.mockClear();

  apiMock.getUser.mockResolvedValue(userDetail);
  apiMock.getCurrentUser.mockResolvedValue({ id: 1 });
  apiMock.getUserOrgMemberships.mockImplementation(async (requestedUserId: string) => {
    if (requestedUserId === '1') {
      return [{ org_id: 100, role: 'owner', org_name: 'Acme Org' }];
    }
    return [{ org_id: 100, role: 'member', org_name: 'Acme Org' }];
  });
  apiMock.getUserTeamMemberships.mockResolvedValue([
    {
      team_id: 200,
      team_name: 'Research Team',
      org_id: 100,
      org_name: 'Acme Org',
      role: 'lead',
    },
  ]);
  apiMock.getUserMfaStatus.mockResolvedValue({
    enabled: false,
    has_secret: false,
    has_backup_codes: false,
    method: null,
  });
  apiMock.getUserSessions.mockResolvedValue([]);
  apiMock.revokeAllUserSessions.mockResolvedValue({});
  apiMock.getAuditLogs.mockResolvedValue({
    entries: [
      {
        id: 'log-1',
        timestamp: '2026-01-02T10:00:00Z',
        user_id: 42,
        action: 'login',
        resource: 'auth',
        ip_address: '127.0.0.1',
        details: {
          user_agent: 'Chrome',
          success: true,
        },
      },
      {
        id: 'log-2',
        timestamp: '2026-01-02T09:00:00Z',
        user_id: 42,
        action: 'login',
        resource: 'auth',
        ip_address: '192.168.0.1',
        details: {
          user_agent: 'Firefox',
          success: false,
        },
      },
    ],
    total: 2,
    limit: 20,
    offset: 0,
  });
  apiMock.getUserEffectivePermissions.mockResolvedValue({
    permissions: [
      'reports.read',
      'admin.impersonate',
      {
        id: 3,
        name: 'team.manage',
        source: 'inherited',
      },
    ],
  });
  apiMock.getUserPermissionOverrides.mockResolvedValue({
    overrides: [
      {
        permission_id: 2,
        permission_name: 'admin.impersonate',
        granted: true,
      },
    ],
  });
  apiMock.getPermissions.mockResolvedValue([]);
  apiMock.getUserRateLimits.mockResolvedValue([]);
  apiMock.updateUser.mockResolvedValue({});
  apiMock.resetUserPassword.mockResolvedValue({
    force_password_change: false,
    message: 'Password reset successfully',
  });
});

afterEach(() => {
  cleanup();
  document.cookie = 'admin_auth_mode=; max-age=0; path=/';
  vi.resetAllMocks();
});

describe('UserDetailPage password reset', () => {
  it('resets a password with selected force-password-change flag', async () => {
    const user = userEvent.setup();
    render(<UserDetailPage />);

    const resetButton = await screen.findByRole('button', { name: 'Reset Password' });
    await user.type(screen.getByLabelText('Temporary Password to Set'), 'TempP@ssw0rd123');
    await user.click(screen.getByLabelText('Force Password Change on Next Login'));
    await user.click(resetButton);

    await waitFor(() => {
      expect(privilegedActionMock).toHaveBeenCalledWith(
        expect.objectContaining({ title: 'Reset Password' })
      );
    });

    await waitFor(() => {
      expect(apiMock.resetUserPassword).toHaveBeenCalledWith('42', {
        temporary_password: 'TempP@ssw0rd123',
        force_password_change: false,
        reason: 'Customer requested this change',
        admin_password: 'AdminPass123!',
      });
    });

    expect(toastSuccessMock).toHaveBeenCalledWith(
      'Password reset',
      'Temporary password updated. Share it with the user through an approved secure channel.'
    );
    expect(screen.queryByText('Temporary password (shown once)')).not.toBeInTheDocument();
    expect(screen.queryByText('TempP@ssw0rd123')).not.toBeInTheDocument();
  });

  it('revokes all sessions after privileged confirmation', async () => {
    const user = userEvent.setup();
    apiMock.getUserSessions
      .mockResolvedValueOnce([
        {
          id: 5001,
          ip_address: '127.0.0.1',
          user_agent: 'Chrome on macOS',
          created_at: '2026-03-10T00:00:00Z',
          last_activity: '2026-03-10T00:30:00Z',
          expires_at: '2026-03-10T02:00:00Z',
        },
      ])
      .mockResolvedValueOnce([]);

    render(<UserDetailPage />);

    const revokeAllButton = await screen.findByRole('button', { name: 'Revoke all' });
    await user.click(revokeAllButton);

    await waitFor(() => {
      expect(privilegedActionMock).toHaveBeenCalledWith(
        expect.objectContaining({ title: 'Revoke All Sessions' })
      );
    });
    await waitFor(() => {
      expect(apiMock.revokeAllUserSessions).toHaveBeenCalledWith('42', {
        reason: 'Customer requested this change',
        admin_password: 'AdminPass123!',
      });
    });
    await waitFor(() => {
      expect(toastSuccessMock).toHaveBeenCalledWith(
        'Sessions revoked',
        'All sessions have been revoked.'
      );
    });
    await waitFor(() => {
      expect(screen.getByText('No active sessions found.')).toBeInTheDocument();
    });
  });

  it('only exposes backend-supported platform roles in the role selector', async () => {
    render(<UserDetailPage />);

    const roleSelect = await screen.findByLabelText('Role') as HTMLSelectElement;
    expect(roleSelect.value).toBe('user');
    expect(screen.getByRole('option', { name: 'User' })).toBeInTheDocument();
    expect(screen.getByRole('option', { name: 'Admin' })).toBeInTheDocument();
    expect(screen.getByRole('option', { name: 'Service' })).toBeInTheDocument();
    expect(screen.queryByRole('option', { name: 'Member' })).not.toBeInTheDocument();
    expect(screen.queryByRole('option', { name: 'Super Admin' })).not.toBeInTheDocument();
    expect(screen.queryByRole('option', { name: 'Owner' })).not.toBeInTheDocument();
  });

  it('preserves an unsupported existing role when saving unrelated changes', async () => {
    const user = userEvent.setup();
    apiMock.getUser.mockResolvedValueOnce({
      id: 42,
      can_manage: true,
      uuid: 'user-42',
      username: 'demo-user',
      email: 'demo@example.com',
      role: 'member',
      is_active: true,
      is_verified: true,
      storage_quota_mb: 1024,
      storage_used_mb: 32,
      created_at: '2026-01-01T00:00:00Z',
      updated_at: '2026-01-01T00:00:00Z',
      metadata: {
        force_password_change: true,
      },
    });

    render(<UserDetailPage />);

    const roleSelect = await screen.findByLabelText('Role') as HTMLSelectElement;
    expect(roleSelect.value).toBe('member');

    const emailInput = screen.getByLabelText('Email');
    await user.clear(emailInput);
    await user.type(emailInput, 'legacy-updated@example.com');
    await user.click(screen.getByRole('button', { name: 'Save Changes' }));

    await waitFor(() => {
      expect(apiMock.updateUser).toHaveBeenCalledWith('42', {
        email: 'legacy-updated@example.com',
      });
    });
    expect(privilegedActionMock).not.toHaveBeenCalled();
  });

  it('renders login history with success and failure badges', async () => {
    render(<UserDetailPage />);

    expect(await screen.findByText('Login History')).toBeInTheDocument();
    expect(await screen.findByText('Chrome')).toBeInTheDocument();
    expect(await screen.findByText('Firefox')).toBeInTheDocument();
    expect(await screen.findByText('Success')).toBeInTheDocument();
    expect(await screen.findByText('Failure')).toBeInTheDocument();

    expect(apiMock.getAuditLogs).toHaveBeenCalledWith(
      expect.objectContaining({
        user_id: '42',
        action: 'login',
        limit: '20',
      })
    );
  });

  it('opens organization and team membership dialogs from quick actions', async () => {
    const user = userEvent.setup();
    render(<UserDetailPage />);

    await user.click(await screen.findByRole('button', { name: 'View Organizations' }));
    expect(await screen.findByText('User Organizations')).toBeInTheDocument();
    expect(await screen.findByText('Acme Org')).toBeInTheDocument();

    await user.click(screen.getAllByRole('button', { name: 'Close' })[0]);

    await user.click(screen.getByRole('button', { name: 'View Teams' }));
    expect(await screen.findByText('User Teams')).toBeInTheDocument();
    expect(await screen.findByText('Research Team')).toBeInTheDocument();
    expect(await screen.findByText('lead')).toBeInTheDocument();
  });

  it('annotates effective permissions with role, direct override, and inherited badges', async () => {
    const user = userEvent.setup();
    render(<UserDetailPage />);

    const summary = await screen.findByText(/View effective permissions/i);
    await user.click(summary);

    expect(await screen.findByText('Direct override')).toBeInTheDocument();
    expect((await screen.findAllByText(/Role:/i)).length).toBeGreaterThan(0);
    expect(await screen.findByText('Inherited')).toBeInTheDocument();
    expect(screen.getByLabelText('Filter permissions')).toBeInTheDocument();
  });
});

describe('user detail account lock', () => {
  const lockedAt = '2026-10-30T13:40:00Z';
  const locked = { ...userDetail, security_locked_at: lockedAt };

  it('keeps the lock visible without enabling unlock for a read-only viewer', async () => {
    apiMock.getUser.mockResolvedValue({ ...locked, can_manage: false });
    apiMock.getUserOrgMemberships.mockResolvedValue([]);
    render(<UserDetailPage />);
    expect(await screen.findByText('Locked')).toBeInTheDocument();
    const button = screen.getByRole('button', { name: 'Unlock account' });
    expect(button).toBeDisabled();
    await userEvent.click(button);
    expect(apiMock.securityUnlockUser).not.toHaveBeenCalled();
  });

  it('hides lock controls on legacy detail responses without a lock timestamp', async () => {
    render(<UserDetailPage />);
    expect(await screen.findByText('User Information')).toBeInTheDocument();
    expect(screen.queryByText('Locked')).toBeNull();
    expect(screen.queryByRole('button', { name: 'Unlock account' })).toBeNull();
  });

  it.each(['jwt', 'single_user'])('unlocks a locked user once in %s mode and refreshes their profile', async (mode) => {
    document.cookie = `admin_auth_mode=${mode}; path=/`;
    apiMock.getUser.mockResolvedValueOnce(locked).mockResolvedValue({ ...userDetail, security_locked_at: null });
    let finish!: (response: { unlocked: boolean }) => void;
    apiMock.securityUnlockUser.mockImplementation(() => new Promise((resolve) => { finish = resolve; }));
    render(<UserDetailPage />);
    const unlock = await screen.findByRole('button', { name: 'Unlock account' });
    expect(screen.getByText('Locked')).toBeInTheDocument();
    expect(document.querySelector('time')?.getAttribute('datetime')).toBe(lockedAt);
    fireEvent.click(unlock);
    fireEvent.click(unlock);
    await waitFor(() => expect(apiMock.securityUnlockUser).toHaveBeenCalledTimes(1));
    expect(privilegedActionMock).toHaveBeenCalledWith(expect.objectContaining({ requirePassword: mode === 'jwt' }));
    expect(apiMock.securityUnlockUser).toHaveBeenCalledWith('42', {
      reason: 'Customer requested this change', ...(mode === 'jwt' ? { admin_password: 'AdminPass123!' } : {}),
    });
    await act(async () => finish({ unlocked: true }));
    await waitFor(() => expect(apiMock.getUser).toHaveBeenCalledTimes(2));
    expect(await screen.findByText('User Information')).toBeInTheDocument();
    expect(screen.queryByRole('button', { name: 'Unlock account' })).toBeNull();
    expect(screen.queryByText('Locked')).toBeNull();
    expect(toastSuccessMock).toHaveBeenCalledWith('Account unlocked', expect.any(String));
  });

  it.each(['cancel', 'failure', 'already-unlocked'])('handles a %s unlock outcome', async (outcome) => {
    apiMock.getUser.mockResolvedValue(locked);
    if (outcome === 'cancel') privilegedActionMock.mockResolvedValue(null);
    else if (outcome === 'failure') apiMock.securityUnlockUser.mockRejectedValue(new Error('Permission changed'));
    else apiMock.securityUnlockUser.mockResolvedValue({ unlocked: false });
    render(<UserDetailPage />);
    await userEvent.click(await screen.findByRole('button', { name: 'Unlock account' }));
    if (outcome === 'cancel') {
      expect(apiMock.securityUnlockUser).not.toHaveBeenCalled();
    } else if (outcome === 'failure') {
      expect(toastErrorMock).toHaveBeenCalledWith('Unlock failed', 'Permission changed');
      expect(screen.getByText('Locked')).toBeInTheDocument();
    } else {
      expect(toastInfoMock).toHaveBeenCalledWith('Not locked', expect.any(String));
      expect(apiMock.getUser).toHaveBeenCalledTimes(2);
    }
  });
});

describe('target edit capability', () => {
  it('opens management on a permitted user without any shared organization', async () => {
    apiMock.getUserOrgMemberships.mockResolvedValue([]);
    render(<UserDetailPage />);
    const save = await screen.findByRole('button', { name: 'Save Changes' });
    expect(save).not.toBeDisabled();
    expect(apiMock.getUserMfaStatus).toHaveBeenCalledWith('42');
    expect(apiMock.getCurrentUser).not.toHaveBeenCalled();
  });

  it('retains the server denial if eligibility changes during a save', async () => {
    apiMock.updateUser.mockRejectedValue(Object.assign(new Error('Membership changed'), { status: 403 }));
    render(<UserDetailPage />);
    const input = await screen.findByDisplayValue('demo@example.com');
    fireEvent.change(input, { target: { value: 'updated@example.test' } });
    await userEvent.click(screen.getByRole('button', { name: 'Save Changes' }));
    expect(await screen.findByText('Membership changed')).toBeInTheDocument();
    expect(screen.getByRole('button', { name: 'Save Changes' })).toBeDisabled();
  });
});

describe('user grants and rate limits', () => {
  it.each(['allow', 'deny'] as const)('saves the documented %s effect and displays the reloaded grant', async (effect) => {
    const user = userEvent.setup();
    const rows = [
      { permission_id: 11, permission_name: 'reports.read', granted: true },
      { permission_id: 22, permission_name: 'reports.write', granted: false },
    ];
    apiMock.getPermissions.mockResolvedValue([{ id: 33, name: 'reports.export' }]);
    apiMock.getUserPermissionOverrides.mockImplementation(async () => ({ overrides: [...rows] }));
    apiMock.addUserPermissionOverride.mockImplementation(async (_target, body) => {
      if (body.effect !== effect) throw new Error('Unsupported effect');
      rows.push({ permission_id: body.permission_id, permission_name: 'reports.export', granted: body.effect === 'allow' });
    });
    render(<UserDetailPage />);
    const denied = await screen.findByRole('button', { name: 'Remove override for reports.write' });
    expect(denied.parentElement?.textContent).toContain('Deny');
    await user.click(screen.getByRole('button', { name: 'Add Override' }));
    await user.selectOptions(screen.getByLabelText('Permission', { exact: true }), '33');
    await user.selectOptions(screen.getByLabelText('Action'), effect);
    await user.click(screen.getByRole('button', { name: 'Add Override' }));
    const added = await screen.findByRole('button', { name: 'Remove override for reports.export' });
    expect(added.parentElement?.textContent).toContain(effect === 'allow' ? 'Grant' : 'Deny');
    expect(apiMock.addUserPermissionOverride).toHaveBeenCalledWith('42', { permission_id: 33, effect });
  });

  it('allows a read-only operator to inspect overrides without editing them', async () => {
    apiMock.getUser.mockResolvedValue({ ...userDetail, can_manage: false });
    render(<UserDetailPage />);
    expect(await screen.findByRole('button', { name: 'Remove override for admin.impersonate' })).toBeDisabled();
    expect(screen.getByRole('button', { name: 'Add Override' })).toBeDisabled();
    expect(screen.getByRole('button', { name: 'Save Limits' })).toBeDisabled();
    expect(apiMock.addUserPermissionOverride).not.toHaveBeenCalled();
  });

  it('marks a failed post-save reread unavailable without displaying a locally assumed rate', async () => {
    apiMock.getUserRateLimits.mockResolvedValueOnce([]).mockRejectedValue(new Error('Read unavailable'));
    render(<UserDetailPage />);
    await screen.findByText(/Inherits the role or default limits/);
    await userEvent.type(screen.getByLabelText('Requests per minute'), '43');
    await userEvent.click(screen.getByRole('button', { name: 'Save Limits' }));
    expect(await screen.findByText(/Rate limits unavailable/)).toBeInTheDocument();
    expect(screen.queryByText('Rate limits saved.')).toBeNull();
    expect((screen.getByLabelText('Requests per minute') as HTMLInputElement).value).toBe('');
  });

  it('retains a rejected grant draft and its server error', async () => {
    const user = userEvent.setup();
    apiMock.getPermissions.mockResolvedValue([{ id: 9, name: 'notes.read' }]);
    apiMock.addUserPermissionOverride.mockRejectedValue(new Error('Write permission changed'));
    render(<UserDetailPage />);
    await user.click(await screen.findByRole('button', { name: 'Add Override' }));
    await user.selectOptions(screen.getByLabelText('Permission', { exact: true }), '9');
    await user.click(screen.getByRole('button', { name: 'Add Override' }));
    expect(await screen.findByText('Write permission changed')).toBeInTheDocument();
    expect((screen.getByLabelText('Permission', { exact: true }) as HTMLSelectElement).value).toBe('9');
  });

  it('keeps working permission sections and marks a rate read unavailable', async () => {
    apiMock.getPermissions.mockResolvedValue([{ id: 9, name: 'notes.read' }]);
    apiMock.getUserRateLimits.mockRejectedValue(new Error('Rate service unavailable'));
    render(<UserDetailPage />);
    expect(await screen.findByText(/Rate limits unavailable/)).toBeInTheDocument();
    expect(screen.getByText(/View effective permissions/)).toBeInTheDocument();
    expect(screen.getByRole('button', { name: 'Remove override for admin.impersonate' })).toBeInTheDocument();
    expect(screen.getByRole('button', { name: 'Save Limits' })).toBeDisabled();
    await userEvent.click(screen.getByRole('button', { name: 'Add Override' }));
    expect(screen.getByRole('option', { name: 'notes.read' })).toBeInTheDocument();
  });

  it('retains effective permissions and a different resource when an override read fails', async () => {
    apiMock.getUserPermissionOverrides.mockRejectedValue(new Error('Unavailable'));
    apiMock.getUserRateLimits.mockResolvedValue([{ scope: 'user', id: 42, resource: 'search', limit_per_min: 7, burst: 1 }]);
    render(<UserDetailPage />);
    expect(await screen.findByText(/Permission overrides unavailable/)).toBeInTheDocument();
    expect(screen.getByText(/View effective permissions/)).toBeInTheDocument();
    expect(screen.getByText(/Inherits the role or default limits/)).toBeInTheDocument();
    expect((screen.getByLabelText('Requests per minute') as HTMLInputElement).value).toBe('');
  });

  it('saves minute and burst as entered and renders the server reread', async () => {
    const user = userEvent.setup();
    apiMock.getUserRateLimits.mockResolvedValueOnce([]).mockResolvedValue([
      { scope: 'user', id: 42, resource: 'api.default', limit_per_min: 32, burst: 8 },
    ]);
    render(<UserDetailPage />);
    await screen.findByText(/Inherits the role or default limits/);
    await user.type(screen.getByLabelText('Requests per minute'), '30');
    await user.type(screen.getByLabelText('Burst'), '6');
    await user.click(screen.getByRole('button', { name: 'Save Limits' }));
    await waitFor(() => expect((screen.getByLabelText('Burst') as HTMLInputElement).value).toBe('8'));
    expect((screen.getByLabelText('Requests per minute') as HTMLInputElement).value).toBe('32');
    expect(apiMock.setUserRateLimits).toHaveBeenCalledWith('42', { resource: 'api.default', limit_per_min: 30, burst: 6 });
  });
});
