/* @vitest-environment jsdom */
import type { ReactNode } from 'react';
import { beforeEach, afterEach, expect, it, vi } from 'vitest';
import { cleanup, render, screen } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { api } from '@/lib/api-client';
import Page from '../page';

vi.mock('@/components/PermissionGuard', () => ({
  PermissionGuard: ({ children }: { children: ReactNode }) => <>{children}</>,
}));
vi.mock('@/components/ResponsiveLayout', () => ({
  ResponsiveLayout: ({ children }: { children: ReactNode }) => <>{children}</>,
}));
vi.mock('@/lib/api-client', () => ({ api: {
  getACPSessions: vi.fn(), getACPAgentUsage: vi.fn(), getLLMProviders: vi.fn(),
} }));
const client = vi.mocked(api);
beforeEach(() => {
  client.getACPSessions.mockResolvedValue({ sessions: [], total: 0 });
  client.getACPAgentUsage.mockResolvedValue({ agents: [], range_days: 7 });
  client.getLLMProviders.mockResolvedValue({ providers: [], total_configured: 0 });
});
afterEach(() => { cleanup(); vi.resetAllMocks(); });

it('shows configured provider names, then distinguishes empty from unavailable', async () => {
  client.getLLMProviders.mockResolvedValueOnce({ providers: [
    { name: 'alpha', is_configured: true, readiness_reason_code: 'ready' },
    { name: 'beta', is_configured: true, readiness_reason_code: 'ready' },
    { name: 'catalog-only', is_configured: false, readiness_reason_code: 'api_key_missing' },
    { name: 'disabled', is_configured: false, readiness_reason_code: 'provider_disabled' },
  ], default_provider: 'alpha', total_configured: 2 });
  render(<Page />);
  expect(await screen.findByText('alpha')).toBeInTheDocument();
  expect(screen.getByText('beta')).toBeInTheDocument();
  expect(screen.queryByText('catalog-only')).not.toBeInTheDocument();
  expect(screen.getByText('2')).toBeInTheDocument();
  await userEvent.click(screen.getByRole('button', { name: 'Refresh' }));
  expect(await screen.findByText(/no providers configured/i)).toBeInTheDocument();
  client.getLLMProviders.mockRejectedValueOnce(new Error('Unavailable'));
  await userEvent.click(screen.getByRole('button', { name: 'Refresh' }));
  expect(await screen.findByText(/provider inventory unavailable/i)).toBeInTheDocument();
  expect(screen.queryByText(/no providers configured/i)).not.toBeInTheDocument();
});

it('ranks priced agents before slicing and labels unknown costs', async () => {
  const agents = [1, 4, 3, 2, 6, 15, null].map((cost, index) => ({
    agent_type: `agent-${index}`, invocation_count: 1, total_tokens: 18 - index,
    prompt_tokens: 18 - index, completion_tokens: 0, estimated_cost_usd: cost,
    error_count: 0, avg_tokens_per_session: 18 - index,
  }));
  client.getACPAgentUsage.mockResolvedValue({ agents, range_days: 7 });
  render(<Page />);
  expect(await screen.findByText('agent-5')).toBeInTheDocument();
  expect(screen.getAllByRole('row').slice(1).map(row => row.firstChild?.textContent)).toEqual([
    'agent-5', 'agent-4', 'agent-1', 'agent-2', 'agent-3',
  ]);
  expect(screen.getByText(/incomplete pricing/i)).toBeInTheDocument();
  client.getACPAgentUsage.mockRejectedValueOnce(new Error('Offline'));
  await userEvent.click(screen.getByRole('button', { name: 'Refresh' }));
  expect(await screen.findByText(/agent usage unavailable/i)).toBeInTheDocument();
  expect(screen.queryByText('$0.00')).not.toBeInTheDocument();
});
