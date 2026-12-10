/* @vitest-environment jsdom */
import type { ReactNode } from 'react';
import { act, cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react';
import { afterEach, describe, expect, it, vi } from 'vitest';
import { ToastProvider } from '@/components/ui/toast';
import * as http from '@/lib/http';
import InvitationsPage from '../page';

vi.mock('@/components/PermissionGuard', () => ({ PermissionGuard: ({ children }: { children: ReactNode }) => children }));
vi.mock('@/components/ResponsiveLayout', () => ({ ResponsiveLayout: ({ children }: { children: ReactNode }) => children }));
vi.mock('@/components/ui/confirm-dialog', () => ({ useConfirm: () => vi.fn() }));

const orgs = [{ id: 1, name: 'Alpha', slug: 'alpha' }, { id: 2, name: 'Bravo', slug: 'bravo' }];
const renderInvites = () => render(<ToastProvider><InvitationsPage /></ToastProvider>);

afterEach(() => { cleanup(); vi.restoreAllMocks(); vi.useRealTimers(); });

describe('organization invitation directory', () => {
  it('renders the real wrapped options, loads selected invitations and settles an empty directory', async () => {
    const request = vi.spyOn(http, 'requestJson').mockImplementation(async (path) =>
      path.includes('/invites') ? { items: [], total: 0 } : { items: orgs, total: 2, offset: 0, limit: 100 });
    const tree = renderInvites();
    expect(await screen.findByRole('option', { name: 'Alpha (alpha)' })).toBeInTheDocument();
    expect(screen.getByRole('option', { name: 'Bravo (bravo)' })).toBeInTheDocument();
    expect(await screen.findByText('No Invitations')).toBeInTheDocument();
    tree.unmount();
    request.mockResolvedValue({ items: [], total: 0, offset: 0, limit: 100 });
    renderInvites();
    expect(await screen.findByText('No organizations available')).toBeInTheDocument();
  });

  it('shows one directory denial, leaves its read count stable and allows an explicit retry', async () => {
    vi.useFakeTimers({ toFake: ['setTimeout', 'clearTimeout'] });
    const request = vi.spyOn(http, 'requestJson').mockRejectedValueOnce(new Error('Organization access denied'))
      .mockRejectedValueOnce(new Error('Organization access denied'))
      .mockResolvedValue({ items: [], total: 0 });
    renderInvites();
    await act(async () => {});
    expect(screen.getAllByText('Organization access denied')).toHaveLength(1);
    await act(async () => { vi.advanceTimersByTime(9000); });
    expect(request).toHaveBeenCalledTimes(1);
    fireEvent.click(screen.getByRole('button', { name: 'Retry organizations' }));
    await act(async () => {});
    expect(request).toHaveBeenCalledTimes(2);
    expect(screen.queryByText('No Invitations')).toBeNull();
  });

  it('retries a failed invitation read once and loads the newly selected organization', async () => {
    let reads = 0;
    vi.spyOn(http, 'requestJson').mockImplementation(async (path) => {
      if (!path.includes('/invites')) return { items: orgs, total: 2 };
      if (path.includes('/orgs/1/')) {
        reads++;
        if (reads <= 2) throw new Error('Invitations unavailable');
      }
      return { items: [], total: 0 };
    });
    renderInvites();
    expect(await screen.findByText('Invitations unavailable')).toBeInTheDocument();
    expect(reads).toBe(1);
    fireEvent.click(screen.getByRole('button', { name: 'Retry invitations' }));
    await waitFor(() => expect(reads).toBe(2));
    fireEvent.change(screen.getByRole('combobox'), { target: { value: '2' } });
    expect(await screen.findByText('No Invitations')).toBeInTheDocument();
    expect(screen.queryByText('Invitations unavailable')).toBeNull();
  });
});
