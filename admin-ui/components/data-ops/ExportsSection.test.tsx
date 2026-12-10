/* @vitest-environment jsdom */
import { afterEach, expect, it, vi } from 'vitest';
import { act, cleanup, fireEvent, render, screen } from '@testing-library/react';
import { ExportsSection } from './ExportsSection';

const scope = vi.hoisted(() => ({ selectedOrg: { id: 41 } as { id: number } | null, organizations: [{ id: 41 }], isOrgScoped: true, loading: false }));
vi.mock('@/components/OrgContextSwitcher', () => ({ useOrgContext: () => scope }));
vi.mock('@/components/ui/toast', () => ({ useToast: () => ({ success: vi.fn(), error: vi.fn() }) }));
afterEach(() => { cleanup(); vi.unstubAllGlobals(); scope.selectedOrg = { id: 41 }; });

it('counts the filtered scope and links directly to bounded files, including the last row', async () => {
  const response = Response.json({ total: 10001, items: [] });
  const blob = vi.spyOn(response, 'blob');
  const fetch = vi.fn().mockResolvedValue(response);
  vi.stubGlobal('fetch', fetch);
  render(<ExportsSection refreshSignal={0} />);
  fireEvent.change(screen.getByLabelText('Action', { exact: true }), { target: { value: 'retention.updated' } });
  fireEvent.click(screen.getByRole('button', { name: 'Preview audit log export' }));
  const link = await screen.findByRole('link', { name: 'Download audit logs' });
  const preview = new URL(fetch.mock.calls[0][0], 'http://localhost');
  expect(Object.fromEntries(preview.searchParams)).toMatchObject({ action: 'retention.updated', org_id: '41', limit: '1', format: 'json' });
  expect(screen.getByText(/1,000 selected.*9,001 remaining/)).toBeInTheDocument();
  for (let page = 0; page < 10; page++) fireEvent.click(screen.getByRole('button', { name: 'Next slice' }));
  const url = new URL(link.getAttribute('href')!, 'http://localhost');
  expect(url.pathname).toBe('/api/proxy/admin/audit-log/export');
  expect(Object.fromEntries(url.searchParams)).toMatchObject({ action: 'retention.updated', org_id: '41', format: 'csv', offset: '10000', limit: '1' });
  expect(screen.getByText(/1 selected.*0 remaining/)).toBeInTheDocument();
  expect(screen.getByRole('button', { name: 'Next slice' })).toBeDisabled();
  expect(fetch).toHaveBeenCalledTimes(1);
  expect(blob).not.toHaveBeenCalled();
});

it('aborts an obsolete preview and preserves the server error and current user filters', async () => {
  let resolve!: (response: Response) => void;
  const fetch = vi.fn().mockImplementationOnce(() => new Promise<Response>(r => { resolve = r; }))
    .mockResolvedValueOnce(Response.json({ detail: 'Export unavailable' }, { status: 503 }))
    .mockResolvedValueOnce(Response.json({ total: 4 }));
  vi.stubGlobal('fetch', fetch);
  const view = render(<ExportsSection refreshSignal={0} />);
  fireEvent.click(screen.getByRole('button', { name: 'Preview user export' }));
  const signal: AbortSignal = fetch.mock.calls[0][1].signal;
  scope.selectedOrg = { id: 42 };
  view.rerender(<ExportsSection refreshSignal={0} />);
  expect(signal.aborted).toBe(true);
  await act(async () => resolve(Response.json({ total: 10001 })));
  expect(screen.queryByRole('link', { name: 'Download users' })).toBeNull();
  fireEvent.change(screen.getByLabelText('Search'), { target: { value: 'case' } });
  fireEvent.change(screen.getAllByLabelText('Format')[1], { target: { value: 'json' } });
  fireEvent.click(screen.getByRole('button', { name: 'Preview user export' }));
  expect((await screen.findByRole('alert')).textContent).toBe('Export unavailable');
  fireEvent.click(screen.getByRole('button', { name: 'Preview user export' }));
  const url = new URL((await screen.findByRole('link', { name: 'Download users' })).getAttribute('href')!, 'http://localhost');
  expect(Object.fromEntries(url.searchParams)).toMatchObject({ org_id: '42', search: 'case', format: 'json', limit: '4' });
});

it('waits for the automatic organization selection before enabling a preview', () => {
  scope.selectedOrg = null;
  const page = render(<ExportsSection refreshSignal={0} />);
  expect(screen.getByRole('button', { name: 'Preview user export' })).toBeDisabled();
  scope.selectedOrg = scope.organizations[0];
  page.rerender(<ExportsSection refreshSignal={0} />);
  expect(screen.getByRole('button', { name: 'Preview user export' }).hasAttribute('disabled')).toBe(false);
});
