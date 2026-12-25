/* @vitest-environment jsdom */
import type { ReactNode } from 'react';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { cleanup, render, screen } from '@testing-library/react';
import DashboardPage from '../page';
import { api } from '@/lib/api-client';
import { formatAxeViolations, getCriticalAndSeriousAxeViolations } from '@/test-utils/axe';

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
  useOrgContext: () => ({ selectedOrg: null }),
}));

vi.mock('@/components/ui/confirm-dialog', () => ({
  useConfirm: () => vi.fn().mockResolvedValue(true),
}));

vi.mock('@/components/ui/toast', () => ({
  useToast: () => ({
    success: vi.fn(),
    error: vi.fn(),
  }),
}));

vi.mock('@/components/dashboard/DashboardHeader', () => ({
  DashboardHeader: () => <section aria-label="Dashboard header">Header</section>,
}));

vi.mock('@/components/dashboard/AlertsBanner', () => ({
  AlertsBanner: () => <section aria-label="Dashboard alerts">Alerts</section>,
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

vi.mock('@/lib/api-client', () => ({
  api: {
    getDashboardStats: vi.fn(),
    getUsers: vi.fn(),
    getOrganizations: vi.fn(),
    getLLMProviders: vi.fn(),
    getAuditLogs: vi.fn(),
    getAlerts: vi.fn(),
    getDashboardActivity: vi.fn(),
    getUsageDaily: vi.fn(),
    getLlmUsageSummary: vi.fn(),
    getJobsStats: vi.fn(),
    getMetricsText: vi.fn(),
    getRegistrationSettings: vi.fn(),
    getRegistrationCodes: vi.fn(),
    getHealth: vi.fn(),
    getLlmHealth: vi.fn(),
    getRagHealth: vi.fn(),
    getTtsHealth: vi.fn(),
    getSttHealth: vi.fn(),
    getEmbeddingsHealth: vi.fn(),
    getSecurityHealth: vi.fn(),
    getIncidents: vi.fn(),
    getRealtimeStats: vi.fn(),
    createRegistrationCode: vi.fn(),
    deleteRegistrationCode: vi.fn(),
    updateRegistrationSettings: vi.fn(),
    createUser: vi.fn(),
    createOrganization: vi.fn(),
  },
}));

type ApiMock = {
  getDashboardStats: ReturnType<typeof vi.fn>;
  getUsers: ReturnType<typeof vi.fn>;
  getOrganizations: ReturnType<typeof vi.fn>;
  getLLMProviders: ReturnType<typeof vi.fn>;
  getAuditLogs: ReturnType<typeof vi.fn>;
  getAlerts: ReturnType<typeof vi.fn>;
  getDashboardActivity: ReturnType<typeof vi.fn>;
  getUsageDaily: ReturnType<typeof vi.fn>;
  getLlmUsageSummary: ReturnType<typeof vi.fn>;
  getJobsStats: ReturnType<typeof vi.fn>;
  getMetricsText: ReturnType<typeof vi.fn>;
  getRegistrationSettings: ReturnType<typeof vi.fn>;
  getRegistrationCodes: ReturnType<typeof vi.fn>;
  getHealth: ReturnType<typeof vi.fn>;
  getLlmHealth: ReturnType<typeof vi.fn>;
  getRagHealth: ReturnType<typeof vi.fn>;
  getTtsHealth: ReturnType<typeof vi.fn>;
  getSttHealth: ReturnType<typeof vi.fn>;
  getEmbeddingsHealth: ReturnType<typeof vi.fn>;
  getSecurityHealth: ReturnType<typeof vi.fn>;
  getIncidents: ReturnType<typeof vi.fn>;
  getRealtimeStats: ReturnType<typeof vi.fn>;
  createRegistrationCode: ReturnType<typeof vi.fn>;
  deleteRegistrationCode: ReturnType<typeof vi.fn>;
  updateRegistrationSettings: ReturnType<typeof vi.fn>;
  createUser: ReturnType<typeof vi.fn>;
  createOrganization: ReturnType<typeof vi.fn>;
};

const apiMock = api as unknown as ApiMock;

beforeEach(() => {
  apiMock.getDashboardStats.mockResolvedValue({});
  apiMock.getUsers.mockResolvedValue([]);
  apiMock.getOrganizations.mockResolvedValue([]);
  apiMock.getLLMProviders.mockResolvedValue([]);
  apiMock.getAuditLogs.mockResolvedValue({ entries: [] });
  apiMock.getAlerts.mockResolvedValue([]);
  apiMock.getDashboardActivity.mockResolvedValue([]);
  apiMock.getUsageDaily.mockResolvedValue([]);
  apiMock.getLlmUsageSummary.mockResolvedValue([]);
  apiMock.getJobsStats.mockResolvedValue([]);
  apiMock.getMetricsText.mockResolvedValue('');
  apiMock.getRegistrationSettings.mockResolvedValue({
    enable_registration: false,
    require_registration_code: false,
    self_registration_allowed: true,
  });
  apiMock.getRegistrationCodes.mockResolvedValue([]);
  apiMock.getHealth.mockResolvedValue({ status: 'ok' });
  apiMock.getLlmHealth.mockResolvedValue({ status: 'ok' });
  apiMock.getRagHealth.mockResolvedValue({ status: 'ok' });
  apiMock.getTtsHealth.mockResolvedValue({ status: 'ok' });
  apiMock.getSttHealth.mockResolvedValue({ status: 'ok' });
  apiMock.getEmbeddingsHealth.mockResolvedValue({ status: 'ok' });
  apiMock.getSecurityHealth.mockResolvedValue({});
  apiMock.getIncidents.mockResolvedValue([]);
  apiMock.getRealtimeStats.mockResolvedValue({
    active_sessions: 0,
    tokens_today: { prompt: 0, completion: 0, total: 0 },
  });
  apiMock.createRegistrationCode.mockResolvedValue({});
  apiMock.deleteRegistrationCode.mockResolvedValue({});
  apiMock.updateRegistrationSettings.mockResolvedValue({});
  apiMock.createUser.mockResolvedValue({});
  apiMock.createOrganization.mockResolvedValue({});
});

afterEach(() => {
  cleanup();
});

describe('DashboardPage accessibility', () => {
  it('has no critical/serious axe violations', async () => {
    const { container } = render(<DashboardPage />);
    await screen.findByText('Security Overview');

    const violations = await getCriticalAndSeriousAxeViolations(container);
    expect(violations, formatAxeViolations(violations)).toEqual([]);
  });

  it('omits redundant bottom management summary cards while preserving core dashboard sections', async () => {
    render(<DashboardPage />);
    await screen.findByText('Security Overview');

    expect(screen.queryByText('User Registration')).toBeNull();
    expect(screen.queryByText('Organization Management')).toBeNull();
    expect(screen.queryByText('Server & Governance')).toBeNull();

    expect(screen.getByRole('region', { name: 'Dashboard alerts' })).toBeInTheDocument();
    expect(screen.getByRole('region', { name: 'Dashboard stats' })).toBeInTheDocument();
    expect(screen.getByRole('region', { name: 'Dashboard activity' })).toBeInTheDocument();
    expect(screen.getByRole('region', { name: 'Recent activity' })).toBeInTheDocument();
    expect(screen.getByRole('region', { name: 'Quick actions' })).toBeInTheDocument();
    expect(screen.getByText('Security Overview')).toBeInTheDocument();
  });

  it('uses WCAG AA text-success and text-warning tokens in Security Overview instead of text-green-500 / text-yellow-500', async () => {
    apiMock.getSecurityHealth.mockResolvedValueOnce({
      risk_score: 52,
      recent_security_events: 4,
      failed_logins_24h: 2,
      suspicious_activity: 3,
      mfa_adoption_rate: 80,
    });
    const { unmount } = render(<DashboardPage />);

    const riskWarning = await screen.findByText('52');
    expect(riskWarning.className).toContain('text-warning');
    expect(riskWarning.className).not.toContain('text-yellow-500');

    const suspiciousWarning = screen.getByText('3');
    expect(suspiciousWarning.className).toContain('text-warning');
    expect(suspiciousWarning.className).not.toContain('text-yellow-500');

    unmount();
    apiMock.getSecurityHealth.mockResolvedValueOnce({
      risk_score: 12,
      recent_security_events: 1,
      failed_logins_24h: 0,
      suspicious_activity: 0,
      mfa_adoption_rate: 95,
    });
    render(<DashboardPage />);

    const riskSuccess = await screen.findByText('12');
    expect(riskSuccess.className).toContain('text-success');
    expect(riskSuccess.className).not.toContain('text-green-500');
  });
});
