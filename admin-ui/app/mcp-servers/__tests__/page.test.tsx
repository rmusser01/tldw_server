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
vi.mock('@/lib/api-client', () => ({
  ApiError: class extends Error {},
  api: {
    getMCPStatus: vi.fn(), getMCPModules: vi.fn(), getMCPTools: vi.fn(), getMCPModulesHealth: vi.fn(),
    getMCPMetrics: vi.fn(), getMCPToolUsage: vi.fn(),
  },
}));
const client = vi.mocked(api);
beforeEach(() => {
  client.getMCPStatus.mockResolvedValue({ status: 'running' });
  client.getMCPModules.mockResolvedValue({ modules: [] });
  client.getMCPTools.mockResolvedValue({ tools: [] });
  client.getMCPMetrics.mockResolvedValue({});
  client.getMCPToolUsage.mockResolvedValue({ tools: {} });
});
afterEach(() => { cleanup(); vi.resetAllMocks(); });

it('keeps module IDs and degraded messages from the health map', async () => {
  client.getMCPModulesHealth.mockResolvedValue({ health: {
    transcription: { status: 'healthy', message: 'Ready', checks: {}, last_check: null },
    search: { status: 'degraded', message: 'Index warming', checks: {}, last_check: null },
  } });
  render(<Page />);
  expect(await screen.findByText('Index warming')).toBeInTheDocument();
  expect(screen.getByText('search')).toBeInTheDocument();
  expect(screen.getByText('transcription')).toBeInTheDocument();
  expect(screen.getByText('degraded')).toBeInTheDocument();
});

it('distinguishes empty health from a failed refresh while server status stays visible', async () => {
  client.getMCPModulesHealth.mockResolvedValueOnce({ health: {} }).mockRejectedValueOnce(new Error('Forbidden'));
  render(<Page />);
  await screen.findByText('running');
  expect(screen.getByText('No Health Data')).toBeInTheDocument();
  await userEvent.click(screen.getByRole('button', { name: 'Refresh' }));
  expect(await screen.findByText(/module health unavailable/i)).toBeInTheDocument();
  expect(screen.queryByText('No Health Data')).not.toBeInTheDocument();
  expect(screen.getByText('running')).toBeInTheDocument();
});
