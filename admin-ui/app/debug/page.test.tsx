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
    debugGetKeyTarget: vi.fn(),
    getUser: vi.fn(),
    debugResolvePermissions: vi.fn(),
    debugSimulateRateLimit: vi.fn(),
    debugValidateToken: vi.fn(),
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

    const lookupInput = screen.getByLabelText('User ID', { selector: '#debug-user-id' });
    const resolveInput = screen.getByLabelText('Permission subject user ID');

    await user.type(lookupInput, '12abc{enter}');

    await user.type(resolveInput, '42xyz{enter}');

    await user.type(screen.getByLabelText('User ID', { selector: '#rl-user-id' }), '12abc');
    await user.click(screen.getByRole('button', { name: 'Simulate' }));

    expect(screen.getAllByText('Enter a valid positive user ID')).toHaveLength(3);
    expect(api.debugSimulateRateLimit).not.toHaveBeenCalled();
    expect(api.getUser).not.toHaveBeenCalled();
    expect(api.debugResolvePermissions).not.toHaveBeenCalled();
  });
  it('resolves a permitted subject once and exposes a denied lookup', async () => {
    const user = userEvent.setup();
    vi.mocked(api.debugResolvePermissions).mockResolvedValueOnce({ user_id: 17, roles: ['member'], effective_permissions: ['fixture.read'] }).mockRejectedValueOnce(new Error('Subject unavailable'));
    render(<DebugPage />);
    expect(screen.getAllByText('Permission Resolver')).toHaveLength(1);
    const input = screen.getByLabelText('Permission subject user ID');
    await user.type(input, '17{enter}');
    expect(await screen.findByText('fixture.read')).toBeTruthy();
    await user.clear(input);
    await user.type(input, '77{enter}');
    expect(await screen.findByText('Subject unavailable')).toBeTruthy();
    expect(screen.queryByText('fixture.read')).toBeNull();
  });

  it('decodes a synthetic token without implying signature verification', async () => {
    const user = userEvent.setup();
    vi.mocked(api.debugValidateToken).mockResolvedValue({ decoded: true, signature_verified: false, subject: 'fixture-user' });
    render(<DebugPage />);
    const input = screen.getByLabelText('JWT Token') as HTMLInputElement;
    await user.type(input, 'synthetic-token');
    await user.click(screen.getByRole('button', { name: 'Decode token' }));
    expect(await screen.findByText('Decoded · signature unverified')).toBeTruthy();
    expect(screen.getByText('fixture-user')).toBeTruthy();
    expect(input.value).toBe('');
  });
  it('looks up the requested key record and displays its measured budget without entering a credential', async () => {
    const user = userEvent.setup();
    vi.mocked(api.debugGetKeyTarget).mockResolvedValueOnce({ user_id: 3, api_key_id: 11, name: 'Fixture Alpha', day: { tokens: 19, usd: 0.25 }, month: { tokens: 27, usd: 0.62 }, limits: { llm_budget_day_tokens: 15 }, over_budget: true })
      .mockRejectedValueOnce(new Error('Key not found for this user'));
    render(<DebugPage />);
    expect(screen.queryByPlaceholderText('tldw_...')).toBeNull();
    const key = screen.getByLabelText('Key record ID');
    await user.type(screen.getByLabelText('Key owner user ID'), '3');
    await user.type(key, '11{enter}');
    expect(await screen.findByText('Fixture Alpha')).toBeTruthy();
    expect(screen.getByText('19 / 15 tokens')).toBeTruthy();
    expect(api.debugGetKeyTarget).toHaveBeenCalledWith(3, 11);
    await user.clear(key);
    await user.type(key, '99{enter}');
    expect(await screen.findByText('Key not found for this user')).toBeTruthy();
    expect(screen.queryByText('Fixture Alpha')).toBeNull();
  });
});
