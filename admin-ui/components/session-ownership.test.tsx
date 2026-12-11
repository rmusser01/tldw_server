/* @vitest-environment jsdom */
import { act, cleanup, render, screen, waitFor } from '@testing-library/react';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { OrgContextProvider, useOrgContext } from './OrgContextSwitcher';
import { PermissionProvider, usePermissions } from './PermissionGuard';

const api = vi.hoisted(() => ({
  getCurrentUser: vi.fn(), getCurrentUserCapabilities: vi.fn(), getUserEffectivePermissions: vi.fn(), getOrganizations: vi.fn(),
}));
vi.mock('@/lib/api-client', () => ({ api, ApiError: class extends Error {} }));
const session = vi.hoisted(() => ({ active: true }));
vi.mock('@/lib/auth', () => ({
  hasStoredAuth: () => session.active,
  subscribeAuthChange: (callback: () => void) => {
    window.addEventListener('fixture-session', callback);
    return () => window.removeEventListener('fixture-session', callback);
  },
}));
function Probe() {
  const { user, permissions } = usePermissions();
  const { selectedOrg, organizations } = useOrgContext();
  return <output>{JSON.stringify([user?.id, permissions, selectedOrg?.id, organizations.map(org => org.id)])}</output>;
}

function CatalogProbe() {
  const { hasRole, loading } = usePermissions();
  return <output>{loading ? 'Loading' : hasRole('admin') ? 'Catalog available' : 'Catalog denied'}</output>;
}

describe('session-owned admin reads', () => {
  beforeEach(() => {
    session.active = true;
    api.getCurrentUser.mockResolvedValue({ id: 1, role: 'admin' });
    api.getCurrentUserCapabilities.mockResolvedValue({ user_id: 1, can_access_admin: true });
    api.getUserEffectivePermissions.mockResolvedValue({ permissions: ['a'] });
    api.getOrganizations.mockResolvedValue([{ id: 11, name: 'A' }]);
  });
  afterEach(() => { cleanup(); vi.resetAllMocks(); });

  it.each([['super_admin', false], ['user', false], ['user', true], ['admin', true]] as const)(
    'uses the server catalog decision for display role %s and grant %s', async (role, granted) => {
      api.getCurrentUser.mockResolvedValue({ id: 1, role });
      api.getCurrentUserCapabilities.mockResolvedValue({ user_id: 1, can_access_admin: granted });
      render(<PermissionProvider><CatalogProbe /></PermissionProvider>);
      await screen.findByText(granted ? 'Catalog available' : 'Catalog denied');
      if (!granted) expect(api.getUserEffectivePermissions).not.toHaveBeenCalled();
    },
  );

  it.each(['getCurrentUser', 'getUserEffectivePermissions', 'getOrganizations'] as const)(
    'drops an outstanding %s after sign-out', async (read) => {
      let finish!: (value: unknown) => void;
      api[read].mockImplementationOnce(() => new Promise(resolve => { finish = resolve; }));
      render(<PermissionProvider><OrgContextProvider><Probe /></OrgContextProvider></PermissionProvider>);
      await waitFor(() => expect(api[read]).toHaveBeenCalled());
      session.active = false;
      await act(async () => { window.dispatchEvent(new Event('fixture-session')); });
      await act(async () => { finish({
        getCurrentUser: { id: 1, role: 'admin' }, getUserEffectivePermissions: { permissions: ['a'] },
        getOrganizations: [{ id: 11, name: 'A' }],
      }[read]); });
      expect(screen.getByRole('status').textContent).toBe('[null,[],null,[]]');
    },
  );

  it('retains the replacement operator and org when the former org list arrives', async () => {
    let finish!: (value: unknown) => void;
    api.getOrganizations.mockImplementationOnce(() => new Promise(resolve => { finish = resolve; }));
    render(<PermissionProvider><OrgContextProvider><Probe /></OrgContextProvider></PermissionProvider>);
    await waitFor(() => expect(api.getOrganizations).toHaveBeenCalled());
    api.getCurrentUser.mockResolvedValue({ id: 2, role: 'admin' });
    api.getCurrentUserCapabilities.mockResolvedValue({ user_id: 2, can_access_admin: true });
    api.getUserEffectivePermissions.mockResolvedValue({ permissions: ['b'] });
    api.getOrganizations.mockResolvedValue([{ id: 22, name: 'B' }]);
    await act(async () => { window.dispatchEvent(new Event('fixture-session')); });
    await waitFor(() => expect(screen.getByRole('status').textContent).toBe('[2,["b"],22,[22]]'));
    await act(async () => { finish([{ id: 11, name: 'A' }]); });
    expect(screen.getByRole('status').textContent).toBe('[2,["b"],22,[22]]');
  });
});
