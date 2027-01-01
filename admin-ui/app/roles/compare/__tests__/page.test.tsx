/* @vitest-environment jsdom */
import type { ReactNode } from 'react';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { cleanup, render, screen } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import RoleComparisonPage from '../page';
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
  },
}));

type ApiMock = {
  getRoleMatrixPage: ReturnType<typeof vi.fn>;
  getRoles: ReturnType<typeof vi.fn>;
  getPermissions: ReturnType<typeof vi.fn>;
  getRolePermissions: ReturnType<typeof vi.fn>;
};

const apiMock = api as unknown as ApiMock;

beforeEach(() => {
  apiMock.getRoleMatrixPage.mockResolvedValue({
    roles: [ { id: 1, name: 'Admin', is_system: false }, { id: 2, name: 'Editor', is_system: false }, { id: 3, name: 'Viewer', is_system: false } ],
    permissions: [{ id: 101, name: 'read:users' }, { id: 102, name: 'write:users' }],
    grants: [{ role_id: 1, permission_id: 101 }, { role_id: 1, permission_id: 102 }, { role_id: 2, permission_id: 101 }],
    total_roles: 3,
  });

});

afterEach(() => {
  cleanup();
  vi.resetAllMocks();
});

describe('RoleComparisonPage', () => {
  it('highlights role diffs and matches snapshot', async () => {
    const { container } = render(<RoleComparisonPage />);

    expect(await screen.findByText('Permission Comparison')).toBeInTheDocument();

    const onlyHasCell = await screen.findByTestId('compare-cell-1-102');
    const onlyMissingCell = await screen.findByTestId('compare-cell-2-102');
    expect(onlyHasCell.className).toContain('bg-emerald-50');
    expect(onlyMissingCell.className).toContain('bg-rose-50');

    expect(container.querySelector('table')).toMatchSnapshot();
  });
  it('compares a role from the next page with an earlier role after retry', async () => {
    const user = userEvent.setup();
    const roles = Array.from({ length: 101 }, (_, i) => ({ id: i + 1, name: 'role-' + (i + 1), is_system: false }));
    apiMock.getRoleMatrixPage.mockRejectedValueOnce(new Error('Unavailable upstream')).mockImplementation(async page => ({
      roles: roles.slice((page - 1) * 100, page * 100), total_roles: roles.length,
      permissions: [{ id: 400, name: 'catalog:view' }], grants: page === 1 ? [{ role_id: 1, permission_id: 400 }] : [],
    }));
    render(<RoleComparisonPage />);
    expect(await screen.findByText(/unavailable.*Unavailable upstream/i)).toBeInTheDocument();
    expect(screen.queryByRole('table')).toBeNull();
    await user.click(screen.getByRole('button', { name: 'Retry' }));
    await screen.findByRole('checkbox', { name: 'Select role role-1', exact: true });
    await user.click(screen.getByRole('button', { name: 'Go to next page' }));
    await user.click(await screen.findByRole('checkbox', { name: 'Select role role-101', exact: true }));
    expect(screen.getByTestId('compare-cell-1-400').className).toContain('bg-emerald-50');
    expect(screen.getByTestId('compare-cell-101-400')).toBeInTheDocument();
    expect(apiMock.getRoleMatrixPage.mock.calls).toEqual([[1,100],[1,100],[2,100]]);
    expect(apiMock.getRolePermissions).not.toHaveBeenCalled();
  });
});
