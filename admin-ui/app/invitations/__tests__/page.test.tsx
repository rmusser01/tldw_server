/* @vitest-environment jsdom */
import type { ReactNode } from 'react';
import { act, cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react';
import { afterEach, describe, expect, it, vi } from 'vitest';
import { ToastProvider } from '@/components/ui/toast';
import * as http from '@/lib/http';
import InvitationsPage from '../page';

vi.mock('@/components/PermissionGuard', () => ({ PermissionGuard: ({ children }: { children: ReactNode }) => children }));
vi.mock('@/components/ResponsiveLayout', () => ({ ResponsiveLayout: ({ children }: { children: ReactNode }) => children }));
const confirmMock = vi.hoisted(() => vi.fn());
vi.mock('@/components/ui/confirm-dialog', () => ({ useConfirm: () => confirmMock }));

const orgs = [{ id: 1, name: 'Alpha', slug: 'alpha' }, { id: 2, name: 'Bravo', slug: 'bravo' }];
const renderInvites = () => render(<ToastProvider><InvitationsPage /></ToastProvider>);

afterEach(() => { cleanup(); confirmMock.mockReset(); vi.restoreAllMocks(); vi.useRealTimers(); });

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

const baseInvite = { id: 100, org_id: 1, code: 'fixture-code-100', team_id: 4, role_to_grant: 'lead',
  uses_count: 1, max_uses: 3, is_active: true, description: 'Restricted invitation', allowed_email_domain: 'example.test',
  created_at: '2090-01-01T10:00:00Z', expires_at: '2090-01-11T10:00:00Z' };

describe('scoped invitation rows', () => {
  it('pages 51 invites, shows real statuses and gates inactive actions', async () => {
    const rows = Array.from({ length: 51 }, (_, i) => ({ ...baseInvite, id: i + 1, code: 'fixture-' + (i + 1) }));
    rows[1].uses_count = 3;
    rows[2].expires_at = '2000-01-01T00:00:00Z';
    rows[3].is_active = false;
    const request = vi.spyOn(http, 'requestJson').mockImplementation(async (path) => {
      if (!path.includes('/invites')) return { items: orgs, total: 2 };
      const params = new URL(path, 'http://localhost').searchParams;
      const offset = Number(params.get('offset'));
      return { items: rows.slice(offset, offset + 50), total: 51, limit: 50, offset };
    });
    renderInvites();
    await screen.findByText('Exhausted');
    expect(screen.getByText('Expired')).toBeInTheDocument();
    expect(screen.getByText('Revoked')).toBeInTheDocument();
    expect(screen.getAllByText('1 / 3').length).toBeGreaterThan(0);
    expect(screen.getAllByRole('button', { name: 'Revoke invite' })).toHaveLength(47);
    fireEvent.click(screen.getByRole('button', { name: 'Go to next page' }));
    expect(await screen.findByText(/Showing 51-51 of 51/)).toBeInTheDocument();
    expect(request.mock.calls.some(([path]) => path.includes('offset=50') && path.includes('include_inactive=true'))).toBe(true);
  });

  it('retires the previous organization and cancels its pending confirmation on switch', async () => {
    let approve!: (value: boolean) => void;
    confirmMock.mockReturnValue(new Promise<boolean>((resolve) => { approve = resolve; }));
    const request = vi.spyOn(http, 'requestJson').mockImplementation(async (path) => {
      if (!path.includes('/invites')) return { items: orgs, total: 2 };
      if (path.includes('/orgs/2/')) throw new Error('Bravo denied');
      return { items: [baseInvite], total: 1 };
    });
    renderInvites();
    fireEvent.click(await screen.findByRole('button', { name: 'Revoke invite' }));
    fireEvent.change(screen.getByRole('combobox'), { target: { value: '2' } });
    expect(await screen.findByText('Bravo denied')).toBeInTheDocument();
    expect(screen.queryByRole('button', { name: 'Revoke invite' })).toBeNull();
    await act(async () => { approve(true); });
    expect(request.mock.calls.filter(([, opts]) => opts?.method === 'DELETE')).toHaveLength(0);
  });

  it('ignores a late first organization result after the second has failed', async () => {
    let done!: (rows: unknown) => void;
    const old = new Promise((resolve) => { done = resolve; });
    vi.spyOn(http, 'requestJson').mockImplementation(async (path) => {
      if (path.includes('/orgs/1/invites')) return old;
      if (path.includes('/orgs/2/invites')) throw new Error('Bravo denied');
      return { items: orgs, total: 2 };
    });
    renderInvites();
    await screen.findByRole('option', { name: 'Alpha (alpha)' });
    fireEvent.change(screen.getByRole('combobox'), { target: { value: '2' } });
    await screen.findByText('Bravo denied');
    await act(async () => { done({ items: [baseInvite], total: 1 }); });
    expect(screen.queryByRole('button', { name: 'Revoke invite' })).toBeNull();
    expect(screen.getByText('Bravo denied')).toBeInTheDocument();
  });

  it('requires confirmation and retains domain, team, role, use cap and lifetime on a single reissue', async () => {
    let approve!: (value: boolean) => void;
    confirmMock.mockResolvedValueOnce(false).mockReturnValueOnce(new Promise<boolean>((resolve) => { approve = resolve; }));
    const request = vi.spyOn(http, 'requestJson').mockImplementation(async (path, opts) => {
      if (!path.includes('/invites')) return { items: orgs, total: 2 };
      if (opts?.method === 'POST') return { ...baseInvite, id: 101, code: 'returned-code' };
      return { items: [baseInvite], total: 1 };
    });
    renderInvites();
    const reissue = await screen.findByRole('button', { name: 'Reissue invite' });
    await act(async () => { fireEvent.click(reissue); });
    expect(request.mock.calls.filter(([, opts]) => opts?.method === 'POST')).toHaveLength(0);
    fireEvent.click(reissue);
    fireEvent.click(reissue);
    expect(confirmMock).toHaveBeenCalledTimes(2);
    expect(JSON.stringify(confirmMock.mock.lastCall)).toContain('10 days');
    await act(async () => { approve(true); });
    expect(await screen.findByDisplayValue('returned-code')).toBeInTheDocument();
    const posts = request.mock.calls.filter(([, opts]) => opts?.method === 'POST');
    expect(posts).toHaveLength(1);
    expect(posts[0][0]).toBe('/orgs/1/invites');
    expect(JSON.parse(String(posts[0][1]?.body))).toEqual({
      role_to_grant: 'lead', team_id: 4, max_uses: 3, expiry_days: 10, allowed_email_domain: 'example.test', description: 'Restricted invitation',
    });
  });
});
