/* @vitest-environment jsdom */
import type { ReactNode } from 'react';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import PermissionMatrixPage from '../page';
import { api } from '@/lib/api-client';

vi.mock('next/navigation', () => ({
  useRouter: () => ({
    push: vi.fn(),
    replace: vi.fn(),
    prefetch: vi.fn(),
  }),
}));

vi.mock('@/components/PermissionGuard', () => ({
  PermissionGuard: ({ children }: { children: ReactNode }) => <>{children}</>,
}));

vi.mock('@/components/ResponsiveLayout', () => ({
  ResponsiveLayout: ({ children }: { children: ReactNode }) => (
    <div data-testid="layout">{children}</div>
  ),
}));

vi.mock('@/lib/api-client', () => ({
  api: {
    getRoleMatrixPage: vi.fn(),
    getRoles: vi.fn(),
    getPermissions: vi.fn(),
    getRolePermissions: vi.fn(),
    assignPermissionToRole: vi.fn(),
    removePermissionFromRole: vi.fn(),
  },
}));

type ApiMock = {
  getRoleMatrixPage: ReturnType<typeof vi.fn>;
  getRoles: ReturnType<typeof vi.fn>;
  getPermissions: ReturnType<typeof vi.fn>;
  getRolePermissions: ReturnType<typeof vi.fn>;
  assignPermissionToRole: ReturnType<typeof vi.fn>;
  removePermissionFromRole: ReturnType<typeof vi.fn>;
};

const apiMock = api as unknown as ApiMock;

beforeEach(() => {
  apiMock.getRoleMatrixPage.mockResolvedValue({
    roles: [ { id: 1, name: 'Admin', is_system: false }, { id: 2, name: 'System', is_system: true } ],
    permissions: [{ id: 101, name: 'read:users' }, { id: 102, name: 'write:users' }],
    grants: [{ role_id: 1, permission_id: 101 }, { role_id: 2, permission_id: 101 }, { role_id: 2, permission_id: 102 }],
    total_roles: 2,
  });
  apiMock.assignPermissionToRole.mockResolvedValue({});
  apiMock.removePermissionFromRole.mockResolvedValue({});
});

afterEach(() => {
  cleanup();
  vi.resetAllMocks();
});

describe('PermissionMatrixPage', () => {
  it('tracks unsaved toggles and supports discard', async () => {
    const user = userEvent.setup();
    render(<PermissionMatrixPage />);

    const writeUsersCheckbox = await screen.findByRole('checkbox', {
      name: 'Toggle write:users for Admin',
    });

    expect(apiMock.getRoleMatrixPage.mock.calls).toEqual([[1, 100]]);
    expect(apiMock.getRolePermissions).not.toHaveBeenCalled();
    await user.click(writeUsersCheckbox);
    expect(screen.getByRole('button', { name: 'Discard (1)' })).toBeInTheDocument();
    expect(screen.getByRole('button', { name: 'Save Changes' })).toBeInTheDocument();

    await user.click(screen.getByRole('button', { name: 'Discard (1)' }));
    expect(screen.queryByRole('button', { name: 'Discard (1)' })).toBeNull();
    expect(screen.queryByRole('button', { name: 'Save Changes' })).toBeNull();
    expect(apiMock.assignPermissionToRole).not.toHaveBeenCalled();
    expect(apiMock.removePermissionFromRole).not.toHaveBeenCalled();
  });

  it('saves batched permission updates', async () => {
    const user = userEvent.setup();
    render(<PermissionMatrixPage />);

    const readUsersCheckbox = await screen.findByRole('checkbox', {
      name: 'Toggle read:users for Admin',
    });
    const writeUsersCheckbox = await screen.findByRole('checkbox', {
      name: 'Toggle write:users for Admin',
    });

    await user.click(readUsersCheckbox);
    await user.click(writeUsersCheckbox);
    await user.click(screen.getByRole('button', { name: 'Save Changes' }));

    await waitFor(() => {
      expect(apiMock.removePermissionFromRole).toHaveBeenCalledWith('1', '101');
      expect(apiMock.assignPermissionToRole).toHaveBeenCalledWith('1', '102');
    });

    expect(await screen.findByText('Saved 2 permission changes.')).toBeInTheDocument();
  });

  it('applies the single differences filter to actual permission rows', async () => {
    const user = userEvent.setup();
    render(<PermissionMatrixPage />);
    await screen.findByText('read:users');
    expect(screen.getAllByRole('textbox')).toHaveLength(1);
    const toggle = screen.getByRole('checkbox', { name: 'Show differences only' });
    await user.click(toggle);
    expect(toggle).toHaveProperty('checked', true);
    expect(screen.queryByText('read:users')).toBeNull();
    expect(screen.getByText('write:users')).toBeInTheDocument();
  });

  it('commits each successful cell once and retries only failed and unattempted grants', async () => {
    const user = userEvent.setup();
    const permissions = [11, 22, 33, 44].map(id => ({ id, name: 'read:' + id }));
    const grants: { role_id: number; permission_id: number }[] = [];
    apiMock.getRoleMatrixPage.mockImplementation(async () => ({
      roles: [{ id: 8, name: 'Reviewers', is_system: false }], permissions, grants: [...grants], total_roles: 1,
    }));
    let resume!: () => void;
    const first = new Promise<void>(resolve => { resume = resolve; });
    let refused = false;
    apiMock.assignPermissionToRole.mockImplementation(async (_role, id) => {
      if (id === '11') await first;
      if (id === '33' && !refused) { refused = true; throw new Error('Permission update denied'); }
      grants.push({ role_id: 8, permission_id: Number(id) });
    });
    render(<PermissionMatrixPage />);
    for (const { name } of permissions) {
      await user.click(await screen.findByRole('checkbox', { name: 'Toggle ' + name + ' for Reviewers' }));
    }
    const save = screen.getByRole('button', { name: 'Save Changes' });
    fireEvent.click(save);
    fireEvent.click(save);
    expect(apiMock.assignPermissionToRole).toHaveBeenCalledTimes(1);
    resume();
    expect(await screen.findByText(/Saved.*Reviewers.*read:11.*Reviewers.*read:22/)).toBeInTheDocument();
    expect(screen.getByText(/Failed.*Reviewers.*read:33.*Permission update denied/)).toBeInTheDocument();
    expect(screen.getByText(/Unattempted.*Reviewers.*read:44/)).toBeInTheDocument();
    expect(screen.getByRole('button', { name: 'Discard (2)' })).not.toBeDisabled();
    await user.click(screen.getByRole('button', { name: 'Save Changes' }));
    await screen.findByText('Saved 2 permission changes.');
    expect(apiMock.assignPermissionToRole.mock.calls.map(args => args[1])).toEqual(['11','22','33','33','44']);
    await user.click(screen.getByRole('button', { name: 'Refresh' }));
    for (const { name } of permissions) {
      expect(await screen.findByRole('checkbox', { name: 'Toggle ' + name + ' for Reviewers' })).toHaveProperty('checked', true);
    }
  });

  it('requires one successful matrix read before enabling cells, including later pages', async () => {
    const user = userEvent.setup();
    const roles = Array.from({ length: 101 }, (_, i) => ({ id: i + 12, name: 'Role ' + (i + 1), is_system: false }));
    apiMock.getRoleMatrixPage.mockRejectedValueOnce(new Error('Directory offline')).mockImplementation(async (page) => ({
      roles: roles.slice((page - 1) * 100, page * 100), total_roles: roles.length,
      permissions: [{ id: 700, name: 'catalog:read' }, { id: 800, name: 'catalog:write' }],
      grants: page === 1 ? [{ role_id: 12, permission_id: 700 }, { role_id: 13, permission_id: 800 }] : [],
    }));
    render(<PermissionMatrixPage />);
    expect(await screen.findByText(/unavailable.*Directory offline/i)).toBeInTheDocument();
    expect(screen.queryByRole('checkbox', { name: /^Toggle / })).toBeNull();
    await user.click(screen.getByRole('button', { name: 'Retry' }));
    expect(await screen.findByRole('checkbox', { name: 'Toggle catalog:read for Role 1' })).toHaveProperty('checked', true);
    expect(screen.getByRole('checkbox', { name: 'Toggle catalog:write for Role 1' })).not.toHaveProperty('checked', true);
    expect(screen.getByRole('checkbox', { name: 'Toggle catalog:write for Role 2' })).toHaveProperty('checked', true);
    await user.click(screen.getByRole('button', { name: 'Go to next page' }));
    expect(await screen.findByRole('checkbox', { name: 'Toggle catalog:read for Role 101' })).not.toHaveProperty('checked', true);
    expect(apiMock.getRoleMatrixPage.mock.calls).toEqual([[1,100],[1,100],[2,100]]);
    expect(apiMock.getRolePermissions).not.toHaveBeenCalled();
  });
});
