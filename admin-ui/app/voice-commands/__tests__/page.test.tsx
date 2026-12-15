/* @vitest-environment jsdom */
import type { ReactNode } from 'react';
import { afterEach, beforeEach, expect, it, vi } from 'vitest';
import { act, cleanup, render, screen, within } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import VoiceCommandsPage from '../page';
import { api } from '@/lib/api-client';
import { exportVoiceCommands } from '@/lib/export';
import type { VoiceCommand } from '@/types';

vi.mock('next/navigation', async () => {
  const React = await import('react');
  const router = {
    replace: (url: string) => {
      window.history.replaceState(null, '', url);
      window.dispatchEvent(new Event('popstate'));
    },
  };
  const subscribe = (notify: () => void) => {
    window.addEventListener('popstate', notify);
    return () => window.removeEventListener('popstate', notify);
  };
  return {
    useRouter: () => router,
    usePathname: () => '/voice-commands',
    useSearchParams: () => {
      const query = React.useSyncExternalStore(subscribe, () => window.location.search);
      return React.useMemo(() => new URLSearchParams(query), [query]);
    },
  };
});

vi.mock('@/components/PermissionGuard', () => ({ PermissionGuard: ({ children }: { children: ReactNode }) => children }));
vi.mock('@/components/ResponsiveLayout', () => ({ ResponsiveLayout: ({ children }: { children: ReactNode }) => children }));
vi.mock('@/components/ui/privileged-action-dialog', () => ({ usePrivilegedActionDialog: () => vi.fn() }));
vi.mock('@/components/ui/toast', () => ({ useToast: () => ({ success: vi.fn(), error: vi.fn() }) }));
vi.mock('@/lib/export', () => ({ exportVoiceCommands: vi.fn() }));
vi.mock('@/lib/api-client', () => ({ api: { getVoiceCommands: vi.fn(), getVoiceAnalytics: vi.fn() } }));

const builtIn = {
  id: 'system', user_id: 0, name: 'Open notes', phrases: ['read my notes'], action_type: 'mcp_tool',
  action_config: {}, enabled: true, priority: 1, requires_confirmation: false,
} satisfies VoiceCommand;
const owned = { ...builtIn, id: 'owned', user_id: 9, name: 'File documents', phrases: ['file my notes'], action_type: 'workflow' } satisfies VoiceCommand;
const other = { ...owned, id: 'other', name: 'Review library', phrases: ['inspect library'] };

beforeEach(() => {
  window.history.replaceState(null, '', '/voice-commands');
  vi.mocked(api.getVoiceCommands).mockResolvedValue({ commands: [builtIn, owned, other] });
  vi.mocked(api.getVoiceAnalytics).mockRejectedValue(new Error('No analytics'));
});
afterEach(() => { cleanup(); vi.clearAllMocks(); });

it('combines action type and phrase across the table, count and export without reloading the catalog or analytics', async () => {
  window.history.replaceState(null, '', '/voice-commands?page=2');
  const user = userEvent.setup();
  render(<VoiceCommandsPage />);
  await screen.findByText('3 commands found');
  await user.selectOptions(screen.getByRole('option', { name: 'All Action Types' }).closest('select')!, 'workflow');
  expect(await screen.findByText('2 commands found')).toBeInTheDocument();
  expect(screen.queryByText('Open notes')).not.toBeInTheDocument();
  expect(window.location.search).toBe('?type=workflow');
  await user.type(screen.getByLabelText('Search voice commands'), 'notes');
  expect(await screen.findByText('1 command found')).toBeInTheDocument();
  expect(screen.getByText('File documents')).toBeInTheDocument();
  expect(screen.queryByText('Review library')).not.toBeInTheDocument();
  await user.click(screen.getByRole('button', { name: 'Export' }));
  await act(async () => { await user.click(screen.getByText('Export as CSV')); });
  expect(exportVoiceCommands).toHaveBeenCalledWith([owned], 'csv');
  await user.type(screen.getByLabelText('Search voice commands'), 'missing');
  await user.click(screen.getByRole('button', { name: 'Clear filters' }));
  expect(await screen.findByText('3 commands found')).toBeInTheDocument();
  expect(window.location.search).toBe('');
  expect(api.getVoiceCommands).toHaveBeenCalledTimes(1);
  expect(api.getVoiceCommands).toHaveBeenCalledWith({ include_disabled: 'true' });
  expect(api.getVoiceAnalytics).toHaveBeenCalledTimes(1);
});

it('offers detail and phrase testing for built-ins and mutation controls only for owned commands', async () => {
  const user = userEvent.setup();
  render(<VoiceCommandsPage />);
  const builtInRow = within((await screen.findByText('Open notes')).closest('tr')!);
  const ownedRow = within(screen.getByText('File documents').closest('tr')!);
  expect(builtInRow.getByText(/built-in.*read.only/i)).toBeInTheDocument();
  expect(builtInRow.getByRole('link').getAttribute('href')).toBe('/voice-commands/system');
  expect(builtInRow.queryByRole('button', { name: 'Delete command' })).toBeNull();
  expect(builtInRow.queryByRole('button', { name: 'Disable command' })).toBeNull();
  expect(ownedRow.getByRole('button', { name: 'Delete command' })).not.toBeDisabled();
  expect(ownedRow.getByRole('button', { name: 'Disable command' })).not.toBeDisabled();
  await user.type(screen.getByTestId('phrase-test-input'), 'read my notes');
  expect(within(screen.getByTestId('phrase-test-result')).getByRole('link').textContent).toBe('Open notes');
});
