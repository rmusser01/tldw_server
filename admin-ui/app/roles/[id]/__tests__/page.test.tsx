/* @vitest-environment jsdom */
import type { ReactNode } from 'react';
import { cleanup, render, screen, waitFor } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { afterEach, expect, it, vi } from 'vitest';
import { ConfirmProvider } from '@/components/ui/confirm-dialog';
import * as http from '@/lib/http';
import RoleDetail from '../page';
import RoleCatalog from '../../page';
import { ToastProvider } from '@/components/ui/toast';

vi.mock('next/navigation', () => ({ useParams: () => ({ id: '7' }), useRouter: () => ({ push: vi.fn() }) }));
vi.mock('@/components/PermissionGuard', () => ({ PermissionGuard: ({ children }: { children: ReactNode }) => children }));
vi.mock('@/components/ResponsiveLayout', () => ({ ResponsiveLayout: ({ children }: { children: ReactNode }) => children }));
afterEach(() => { cleanup(); vi.restoreAllMocks(); });
const role = { id: 7, name: 'Reviewers', description: 'Initial', is_system: false };
const open = () => render(<ConfirmProvider><RoleDetail /></ConfirmProvider>);

it('reads actual role assignments and persists editable metadata', async () => {
  let description = role.description;
  const request = vi.spyOn(http, 'requestJson').mockImplementation(async (path, opts) => {
    if (path === '/admin/roles/7') {
      if (opts?.method === 'PATCH') description = JSON.parse(String(opts.body)).description;
      return { ...role, description };
    }
    if (path.includes('/users')) {
      const offset = Number(new URL(path, 'http://localhost').searchParams.get('offset'));
      return { items: [{ id: 25 + offset, username: 'member-' + offset, email: 'test@example.com' }], total: 11 };
    }
    return [];
  });
  const user = userEvent.setup();
  open();
  await screen.findByRole('heading', { name: 'Reviewers' });
  expect(await screen.findByText('member-0')).toBeInTheDocument();
  await user.click(screen.getByRole('button', { name: 'Go to next page' }));
  expect(await screen.findByText('member-10')).toBeInTheDocument();
  await user.click(screen.getByRole('button', { name: /Edit Role/i }));
  const field = screen.getByLabelText('Role description');
  await user.clear(field);
  await user.type(field, 'Updated');
  await user.click(screen.getByRole('button', { name: 'Save', exact: true }));
  expect(await screen.findByText('Updated')).toBeInTheDocument();
  expect(request.mock.calls.filter(([, o]) => o?.method === 'PATCH')).toHaveLength(1);
});

it.each([[404, 'Role not found'], [403, 'Catalog access denied'], [503, 'Catalog temporarily unavailable']] as const)(
  'distinguishes the %i role read state', async (code, message) => {
    vi.spyOn(http, 'requestJson').mockImplementation(async (path) => {
      if (path === '/admin/roles/7') throw new http.ApiError(code, message);
      return [];
    });
    open();
    await waitFor(() => expect(screen.getByRole('alert').textContent).toContain(message));
    expect(screen.queryByRole('button', { name: /Edit Role/i })).toBeNull();
  }
);

it('links to the actual role from the catalog and protects a system role', async () => {
  vi.spyOn(http, 'requestJson').mockImplementation(async (path) => {
    if (path === '/admin/roles') return [role];
    if (path === '/admin/roles/7') return { ...role, is_system: true };
    if (path.includes('/users')) return { items: [], total: 0 };
    return [];
  });
  const catalog = render(<ToastProvider><ConfirmProvider><RoleCatalog /></ConfirmProvider></ToastProvider>);
  await screen.findByText('Reviewers');
  expect(document.querySelector('a[href="/roles/7"]')).toBeTruthy();
  catalog.unmount();
  open();
  await screen.findByRole('heading', { name: 'Reviewers' });
  expect(screen.getByRole('button', { name: /Edit Role/ })).toBeDisabled();
});
