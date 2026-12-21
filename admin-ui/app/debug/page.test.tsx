/* @vitest-environment jsdom */
import type { ReactNode } from 'react';
import { cleanup, render, screen } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import DebugPage from './page';
import { api } from '@/lib/api-client';

const permissionGuardMock = vi.hoisted(() => vi.fn(({ children }: { children: ReactNode }) => <>{children}</>));
const isSingleUserModeMock = vi.hoisted(() => vi.fn(() => false));

vi.mock('@/components/PermissionGuard', () => ({
  PermissionGuard: permissionGuardMock,
}));

vi.mock('@/components/ResponsiveLayout', () => ({
  ResponsiveLayout: ({ children }: { children: ReactNode }) => <div>{children}</div>,
}));

vi.mock('@/lib/api-client', () => ({
  api: {
    debugResolveApiKey: vi.fn(),
    debugGetBudgetSummary: vi.fn(),
    getUser: vi.fn(),
    debugResolvePermissions: vi.fn(),
    debugSimulateRateLimit: vi.fn(),
  },
}));

vi.mock('@/lib/auth', () => ({
  isSingleUserMode: isSingleUserModeMock,
}));

describe('DebugPage', () => {
  afterEach(cleanup);

  beforeEach(() => {
    vi.clearAllMocks();
    isSingleUserModeMock.mockReturnValue(false);
  });

  it('requires super-admin or owner access in multi-user mode', () => {
    render(<DebugPage />);

    expect(permissionGuardMock).toHaveBeenCalledWith(
      expect.objectContaining({
        variant: 'route',
        requireAuth: true,
        role: ['super_admin', 'owner'],
      }),
      undefined
    );
  });

  it('allows admin access in single-user mode', () => {
    isSingleUserModeMock.mockReturnValue(true);

    render(<DebugPage />);

    expect(permissionGuardMock).toHaveBeenCalledWith(
      expect.objectContaining({
        variant: 'route',
        requireAuth: true,
        role: ['admin', 'super_admin', 'owner'],
      }),
      undefined
    );
  });

  it('rejects non-numeric user IDs before lookup or permission resolution', async () => {
    const user = userEvent.setup();
    render(<DebugPage />);

    const inputs = screen.getAllByLabelText('User ID');
    for (const input of inputs) {
      await user.type(input, '12abc{enter}');
    }

    await user.click(screen.getByRole('button', { name: 'Simulate' }));
    expect(api.debugSimulateRateLimit).not.toHaveBeenCalled();
    expect(screen.getAllByText('Enter a valid positive user ID')).toHaveLength(inputs.length);
    expect(api.getUser).not.toHaveBeenCalled();
    expect(api.debugResolvePermissions).not.toHaveBeenCalled();
  });
});
