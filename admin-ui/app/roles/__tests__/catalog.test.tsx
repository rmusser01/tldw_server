/* @vitest-environment jsdom */
import type { ReactNode } from 'react';
import { cleanup, render, screen, waitFor, within } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { afterEach, expect, it, vi } from 'vitest';
import { ToastProvider } from '@/components/ui/toast';
import { ConfirmProvider } from '@/components/ui/confirm-dialog';
import * as http from '@/lib/http';
import RolesPage from '../page';

vi.mock('@/components/PermissionGuard', () => ({ PermissionGuard: ({ children }: { children: ReactNode }) => children }));
vi.mock('@/components/ResponsiveLayout', () => ({ ResponsiveLayout: ({ children }: { children: ReactNode }) => children }));
afterEach(() => { cleanup(); vi.restoreAllMocks(); });

it('creates a general permission and limits catalog deletion to the confirmed tool name', async () => {
  const user = userEvent.setup();
  let entries = [
    { id: 1, name: 'notes.read', category: 'notes', description: 'Assigned to Research' },
    { id: 9, name: 'tools.execute:summarize', category: 'tools', description: 'Summarize' },
  ];
  const request = vi.spyOn(http, 'requestJson').mockImplementation(async (path, options) => {
    if (options?.method === 'POST' && path === '/admin/permissions') {
      const name = JSON.parse(String(options.body)).name;
      entries.push({ id: 12, name, category: 'custom', description: '' });
      return entries[entries.length - 1];
    }
    if (options?.method === 'DELETE') {
      if (path !== '/admin/permissions/tools/tools.execute%3Asummarize') throw new Error('Unsupported delete');
      entries = entries.filter((item) => item.id !== 9);
      return { message: 'Tool permission deleted' };
    }
    return path === '/admin/roles' ? [] : [...entries];
  });
  render(<ToastProvider><ConfirmProvider><RolesPage /></ConfirmProvider></ToastProvider>);
  await screen.findByText('notes.read');
  await user.click(screen.getByRole('button', { name: 'Add Permission' }));
  await user.type(screen.getByRole('textbox', { name: /Permission Name/ }), 'fixture.custom');
  await user.click(screen.getByRole('button', { name: 'Create Permission' }));
  await screen.findByText('fixture.custom');
  for (const name of ['notes.read', 'fixture.custom']) {
    const row = screen.getByRole('row', { name: new RegExp(name) });
    expect(within(row).queryByRole('button', { name: /delete/i })).toBeNull();
  }
  expect(screen.getByText(/General permissions.*permission matrix/i)).toBeInTheDocument();
  const toolDelete = screen.getByRole('button', { name: 'Delete tools.execute:summarize' });
  await user.click(toolDelete);
  await user.click(screen.getByRole('button', { name: 'Cancel' }));
  expect(request.mock.calls.filter(([, options]) => options?.method === 'DELETE')).toHaveLength(0);
  await user.click(toolDelete);
  await user.click(screen.getByRole('button', { name: 'Delete tool permission' }));
  await waitFor(() => expect(screen.queryByRole('row', { name: /tools.execute:summarize/ })).toBeNull());
  expect(screen.getByText('notes.read')).toBeInTheDocument();
  expect(request.mock.calls.filter(([, options]) => options?.method === 'DELETE')).toHaveLength(1);
});
