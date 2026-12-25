/* @vitest-environment jsdom */
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { cleanup, render, screen, waitFor } from '@testing-library/react';

import { useEffect } from 'react';
import { OrgContextBanner, OrgContextProvider, OrgContextSwitcher, useOrgContext } from './OrgContextSwitcher';
import { setScopedItem } from '@/lib/scoped-storage';

const apiMock = vi.hoisted(() => ({
  getOrganizations: vi.fn(),
}));

const usePermissionsMock = vi.hoisted(() => vi.fn());
const usePathnameMock = vi.hoisted(() => vi.fn(() => '/'));

vi.mock('next/navigation', () => ({
  usePathname: () => usePathnameMock(),
}));

vi.mock('@/lib/api-client', () => ({
  api: apiMock,
}));

vi.mock('@/components/PermissionGuard', () => ({
  usePermissions: () => usePermissionsMock(),
}));

describe('OrgContextProvider', () => {
  beforeEach(() => {
    cleanup();
    localStorage.clear();
    apiMock.getOrganizations.mockReset();
    usePathnameMock.mockReturnValue('/');
  });

  afterEach(() => {
    cleanup();
  });

  it('does not fetch organizations before a user is authenticated', async () => {
    usePermissionsMock.mockReturnValue({
      isSuperAdmin: () => false,
      isAdmin: () => false,
      user: null,
      loading: false,
    });

    render(
      <OrgContextProvider>
        <div data-testid="child">ready</div>
      </OrgContextProvider>,
    );

    await waitFor(() => {
      expect(screen.getByTestId('child')).toBeInTheDocument();
    });

    expect(apiMock.getOrganizations).not.toHaveBeenCalled();
  });

  it('restores the saved organization before the directory is available to operators', async () => {
    document.cookie = 'admin_session=12345678-0000-4000-8000-000000000001; path=/';
    setScopedItem('selectedOrgId', '2');
    const readyScopes: Array<number | undefined> = [];
    function ScopeProbe() {
      const { selectedOrg, organizations, loading } = useOrgContext();
      useEffect(() => {
        if (!loading && organizations.length) readyScopes.push(selectedOrg?.id);
      }, [loading, organizations, selectedOrg]);
      return null;
    }
    try {
      usePermissionsMock.mockReturnValue({ isSuperAdmin: () => false, isAdmin: () => true, user: { id: 8 }, loading: false });
      apiMock.getOrganizations.mockResolvedValue([{ id: 1, name: 'First' }, { id: 2, name: 'Saved' }]);
      render(<OrgContextProvider><ScopeProbe /></OrgContextProvider>);
      await waitFor(() => expect(readyScopes).toContain(2));
      expect(readyScopes).not.toContain(undefined);
    } finally {
      document.cookie = 'admin_session=; Max-Age=0; path=/';
    }
  });

  it('loads organizations once an authenticated user is present', async () => {
    apiMock.getOrganizations.mockResolvedValue([{ id: 1, name: 'Admin E2E', slug: 'admin-e2e' }]);
    usePermissionsMock.mockReturnValue({
      isSuperAdmin: () => true,
      isAdmin: () => true,
      user: {
        id: 1,
        uuid: 'user-1',
        username: 'admin',
        email: 'admin@example.com',
        role: 'admin',
        is_active: true,
        is_verified: true,
        storage_quota_mb: 1024,
        storage_used_mb: 0,
        created_at: '2026-03-11T00:00:00Z',
        updated_at: '2026-03-11T00:00:00Z',
      },
      loading: false,
    });

    render(
      <OrgContextProvider>
        <div data-testid="child">ready</div>
      </OrgContextProvider>,
    );

    await waitFor(() => {
      expect(apiMock.getOrganizations).toHaveBeenCalledTimes(1);
    });
  });

  it('uses wider truncation in OrgContextSwitcher instead of cramped max-w-[120px]', async () => {
    apiMock.getOrganizations.mockResolvedValue([
      { id: 1, name: 'Enterprise Production Workspace', slug: 'enterprise-prod' },
    ]);
    usePermissionsMock.mockReturnValue({
      isSuperAdmin: () => true,
      isAdmin: () => true,
      user: { id: 1, role: 'super_admin' },
      loading: false,
    });

    render(
      <OrgContextProvider>
        <OrgContextSwitcher />
      </OrgContextProvider>,
    );

    const label = await screen.findByText('All Organizations');
    expect(label.className).toContain('truncate');
    expect(label.className).toContain('max-w-[170px]');
    expect(label.className).not.toContain('max-w-[120px]');
  });

  it('displays dashboard scope transparency note in OrgContextBanner on / and stays concise on other routes', async () => {
    apiMock.getOrganizations.mockResolvedValue([
      { id: 7, name: 'Acme Workspace', slug: 'acme' },
    ]);
    usePermissionsMock.mockReturnValue({
      isSuperAdmin: () => false,
      isAdmin: () => true,
      user: { id: 9, role: 'admin' },
      loading: false,
    });

    usePathnameMock.mockReturnValue('/');
    const { rerender } = render(
      <OrgContextProvider>
        <OrgContextBanner />
      </OrgContextProvider>,
    );

    const banner = await screen.findByTestId('org-context-banner');
    expect(banner.textContent).toContain('Viewing: Acme Workspace');
    expect(screen.getByTestId('org-context-scope-note').textContent).toBe(
      'Users, Usage, and Audit panels are scoped to this organization; platform health and system metrics remain instance-wide.',
    );

    usePathnameMock.mockReturnValue('/users');
    rerender(
      <OrgContextProvider>
        <OrgContextBanner />
      </OrgContextProvider>,
    );

    expect(screen.getByTestId('org-context-banner').textContent).toContain('Viewing: Acme Workspace');
    expect(screen.queryByTestId('org-context-scope-note')).toBeNull();
  });
});
