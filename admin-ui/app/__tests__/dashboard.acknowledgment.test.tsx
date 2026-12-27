/* @vitest-environment jsdom */
import type { ReactNode } from 'react';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { cleanup, render, screen, waitFor, within } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import DashboardPage from '../page';
import { ConfirmProvider } from '@/components/ui/confirm-dialog';
import { api } from '@/lib/api-client';

const toast = vi.hoisted(() => ({ success: vi.fn(), warning: vi.fn(), error: vi.fn() }));

vi.mock('next/link', () => ({
  default: ({ href, children, ...props }: { href: string; children: ReactNode }) => (
    <a href={href} {...props}>
      {children}
    </a>
  ),
}));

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

vi.mock('@/components/OrgContextSwitcher', () => ({
  useOrgContext: () => ({ selectedOrg: null, loading: false }),
}));

vi.mock('@/components/ui/toast', () => ({
  useToast: () => toast,
}));

vi.mock('@/components/dashboard/DashboardHeader', () => ({
  DashboardHeader: () => <section aria-label="Dashboard header">Header</section>,
}));

vi.mock('@/components/dashboard/StatsGrid', () => ({
  StatsGrid: () => <section aria-label="Dashboard stats">Stats</section>,
}));

vi.mock('@/components/dashboard/ActivitySection', () => ({
  ActivitySection: () => <section aria-label="Dashboard activity">Activity</section>,
}));

vi.mock('@/components/dashboard/RecentActivityCard', () => ({
  RecentActivityCard: () => <section aria-label="Recent activity">Recent activity</section>,
}));

vi.mock('@/components/dashboard/QuickActionsCard', () => ({
  QuickActionsCard: () => <section aria-label="Quick actions">Quick actions</section>,
}));

vi.mock('@/components/dashboard/CreateOrganizationDialog', () => ({
  CreateOrganizationDialog: () => <button type="button">Create organization</button>,
}));

vi.mock('@/components/dashboard/CreateRegistrationCodeDialog', () => ({
  CreateRegistrationCodeDialog: () => <button type="button">Create registration code</button>,
}));

vi.mock('@/components/dashboard/CreateUserDialog', () => ({
  CreateUserDialog: () => <button type="button">Create user</button>,
}));

vi.mock('@/lib/billing', () => ({
  fetchDashboardBillingStats: vi.fn(),
  isBillingEnabled: () => false,
}));

vi.mock('@/lib/api-client', () => ({
  api: {
    getDashboardStats: vi.fn(),
    getUsers: vi.fn(),
    getOrganizations: vi.fn(),
    getLLMProviders: vi.fn(),
    getAuditLogs: vi.fn(),
    getAlerts: vi.fn(),
    acknowledgeAlert: vi.fn(),
    getRealtimeStats: vi.fn(),
    getDashboardActivity: vi.fn(),
    getUsageDaily: vi.fn(),
    getLlmUsageSummary: vi.fn(),
    getJobsStats: vi.fn(),
    getMetricsText: vi.fn(),
    getRegistrationCodes: vi.fn(),
    getHealth: vi.fn(),
    getLlmHealth: vi.fn(),
    getRagHealth: vi.fn(),
    getTtsHealth: vi.fn(),
    getSttHealth: vi.fn(),
    getEmbeddingsHealth: vi.fn(),
    getSecurityHealth: vi.fn(),
    getIncidents: vi.fn(),
  },
}));

const apiMock = vi.mocked(api);

beforeEach(() => {
  apiMock.getDashboardStats.mockResolvedValue({});
  apiMock.getUsers.mockResolvedValue([]);
  apiMock.getOrganizations.mockResolvedValue([]);
  apiMock.getLLMProviders.mockResolvedValue([]);
  apiMock.getAuditLogs.mockResolvedValue({ entries: [] });
  apiMock.getAlerts.mockResolvedValue([
    { id: 1, severity: 'critical', message: 'Database unreachable' },
    { id: 2, severity: 'warning', message: 'High CPU' },
    { id: 3, severity: 'info', message: 'Scheduled backup completed' },
  ]);
  apiMock.acknowledgeAlert.mockImplementation(async (id: string) => ({
    status: 'ok',
    id: Number(id),
    item: { id: Number(id), acknowledged_at: '2026-02-17T10:00:00.000Z' },
  }));
  apiMock.getRealtimeStats.mockResolvedValue(null);
  apiMock.getDashboardActivity.mockResolvedValue([]);
  apiMock.getUsageDaily.mockResolvedValue([]);
  apiMock.getLlmUsageSummary.mockResolvedValue([]);
  apiMock.getJobsStats.mockResolvedValue([]);
  apiMock.getMetricsText.mockResolvedValue('');
  apiMock.getRegistrationCodes.mockResolvedValue([]);
  apiMock.getHealth.mockResolvedValue({ status: 'ok' });
  apiMock.getLlmHealth.mockResolvedValue({ status: 'ok' });
  apiMock.getRagHealth.mockResolvedValue({ status: 'ok' });
  apiMock.getTtsHealth.mockResolvedValue({ status: 'ok' });
  apiMock.getSttHealth.mockResolvedValue({ status: 'ok' });
  apiMock.getEmbeddingsHealth.mockResolvedValue({ status: 'ok' });
  apiMock.getSecurityHealth.mockResolvedValue({});
  apiMock.getIncidents.mockResolvedValue([]);
});

afterEach(() => {
  cleanup();
  vi.resetAllMocks();
});

describe('Dashboard Acknowledge All confirmation', () => {
  it('opens a confirmation dialog with alert count and severity breakdown and waits for confirmation', async () => {
    const user = userEvent.setup();
    render(
      <ConfirmProvider>
        <DashboardPage />
      </ConfirmProvider>
    );

    const ackButton = await screen.findByRole('button', { name: 'Acknowledge All' });
    await user.click(ackButton);

    const dialog = await screen.findByRole('dialog');
    expect(within(dialog).getByText('Acknowledge all active alerts?')).toBeInTheDocument();
    expect(
      within(dialog).getByText(
        'Acknowledge 3 active alert(s) (1 critical, 1 warning, 1 info)?'
      )
    ).toBeInTheDocument();
    expect(apiMock.acknowledgeAlert).not.toHaveBeenCalled();

    // Cancelling keeps alerts untouched
    await user.click(within(dialog).getByRole('button', { name: 'Cancel' }));
    await waitFor(() => {
      expect(screen.queryByRole('dialog')).toBeNull();
    });
    expect(apiMock.acknowledgeAlert).not.toHaveBeenCalled();

    // Re-open and confirm
    await user.click(screen.getByRole('button', { name: 'Acknowledge All' }));
    const confirmDialog = await screen.findByRole('dialog');
    await user.click(within(confirmDialog).getByRole('button', { name: 'Acknowledge All' }));

    await waitFor(() => {
      expect(apiMock.acknowledgeAlert).toHaveBeenCalledTimes(3);
    });
    expect(apiMock.acknowledgeAlert.mock.calls).toEqual([['1'], ['2'], ['3']]);
  });
});
