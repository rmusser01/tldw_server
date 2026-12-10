/* @vitest-environment jsdom */
import type { ReactNode } from 'react';
import { afterEach, beforeEach, expect, it, vi } from 'vitest';
import { act, cleanup, render, screen, waitFor, within } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import UserApiKeysPage from '../page';
import { api } from '@/lib/api-client';

let owner = '1';
const confirm = vi.hoisted(() => vi.fn());
vi.mock('next/navigation', () => ({ useParams: () => ({ id: owner }), useRouter: () => ({ push: vi.fn() }) }));
vi.mock('@/components/PermissionGuard', () => ({ PermissionGuard: ({ children }: { children: ReactNode }) => children }));
vi.mock('@/components/ResponsiveLayout', () => ({ ResponsiveLayout: ({ children }: { children: ReactNode }) => children }));
vi.mock('@/components/ui/confirm-dialog', () => ({ useConfirm: () => confirm }));
vi.mock('@/lib/api-client', () => ({ api: {
  getUser: vi.fn(), getUserApiKeys: vi.fn(), getUserVirtualKeys: vi.fn(), rotateApiKey: vi.fn(), revokeApiKey: vi.fn(),
  createApiKey: vi.fn(), createUserVirtualKey: vi.fn(),
} }));
const mock = vi.mocked(api);
beforeEach(() => {
  owner = '1';
  confirm.mockResolvedValue(true);
  mock.getUser.mockImplementation(async id => ({ id: Number(id), username: 'owner-' + id }) as never);
  mock.getUserApiKeys.mockImplementation(async id => ([
    { id: '11', name: 'active-' + id, status: 'active', key_prefix: 'prefix-a' },
    { id: '12', name: 'suspended-' + id, status: 'active', suspended_at: '2026-01-03', key_prefix: 'prefix-s' },
    { id: '13', name: 'expired-' + id, status: 'active', expires_at: '2000-01-01', key_prefix: 'prefix-e' },
    { id: '14', name: 'revoked-' + id, status: 'revoked', key_prefix: 'prefix-r' },
  ]) as never);
  mock.getUserVirtualKeys.mockImplementation(async id => ([{ id, name: 'virtual-' + id, scopes: [] }]) as never);
  mock.rotateApiKey.mockResolvedValue({ key: 'fixture-value' });
  mock.revokeApiKey.mockResolvedValue({});
});
afterEach(() => { cleanup(); vi.resetAllMocks(); });

it.each([
  ['chat.completions', 'embeddings'],
  ['embeddings', 'chat.completions'],
])('submits only the checked %s endpoint for a new virtual key', async (checked, omitted) => {
  const user = userEvent.setup();
  mock.createUserVirtualKey.mockResolvedValue({ key: 'fixture-restricted' });
  render(<UserApiKeysPage />);
  await user.click(await screen.findByRole('button', { name: 'Create Virtual Key' }));
  await user.type(screen.getByPlaceholderText('e.g., Chat-only Access'), 'Restricted');
  const submit = screen.getAllByRole('button', { name: 'Create Virtual Key' }).at(-1)!;
  expect(submit).toBeDisabled();
  const endpoints = within(screen.getByRole('group', { name: 'Allowed LLM endpoints' }));
  expect(endpoints.getAllByRole('checkbox')).toHaveLength(2);
  await user.click(endpoints.getByRole('checkbox', { name: checked }));
  await user.click(endpoints.getByRole('checkbox', { name: omitted }));
  await user.click(endpoints.getByRole('checkbox', { name: omitted }));
  await user.click(submit);
  await screen.findByText('fixture-restricted');
  expect(mock.createUserVirtualKey).toHaveBeenCalledWith('1', { name: 'Restricted', allowed_endpoints: [checked] });
});

it('displays the general scope and last use that the virtual-key list returns', async () => {
  mock.getUserVirtualKeys.mockResolvedValue([
    { id: 75, name: 'Chat access', scope: 'write', last_used_at: '2023-06-02T03:04:05Z' },
    { id: 76, name: 'Scoped access', scope: ['read', 'write'] },
  ]);
  render(<UserApiKeysPage />);
  const first = (await screen.findByText('Chat access')).closest('tr')!;
  expect(within(first).getByText('write')).toBeInTheDocument();
  expect(within(first).getByText(/2023/)).toBeInTheDocument();
  const second = screen.getByText('Scoped access').closest('tr')!;
  expect(within(second).getByText('read')).toBeInTheDocument();
  expect(within(second).getByText('write')).toBeInTheDocument();
});

it('retains each ordinary, virtual and replacement value until its own dismissal', async () => {
  const user = userEvent.setup();
  mock.createApiKey.mockResolvedValue({ key: 'fixture-ordinary' });
  mock.createUserVirtualKey.mockResolvedValueOnce({ virtual_key: 'fixture-virtual-first' })
    .mockResolvedValueOnce({ key: 'fixture-virtual-second' });
  render(<UserApiKeysPage />);
  await user.click(await screen.findByRole('button', { name: 'Create API Key' }));
  await user.type(screen.getByPlaceholderText('e.g., Production API'), 'Desk');
  await user.click(screen.getByRole('button', { name: 'Create Key' }));
  await screen.findByText('fixture-ordinary');
  for (const name of ['Chat', 'Notes']) {
    await user.click(screen.getByRole('button', { name: 'Create Virtual Key' }));
    await user.type(screen.getByPlaceholderText('e.g., Chat-only Access'), name);
    await user.click(screen.getByRole('checkbox', { name: 'chat.completions' }));
    await user.click(screen.getAllByRole('button', { name: 'Create Virtual Key' }).at(-1)!);
    await waitFor(() => expect(screen.queryByPlaceholderText('e.g., Chat-only Access')).toBeNull());
  }
  await user.click(within(screen.getByText('active-1').closest('tr')!).getByTitle('Rotate key'));
  await screen.findByText('fixture-value');
  const receipt = (value: string) => screen.getByText(value).closest('[role="alert"]') as HTMLElement;
  expect(receipt('fixture-ordinary').textContent).toMatch(/Desk.*owner-1.*#1/);
  expect(receipt('fixture-virtual-first').textContent).toMatch(/Chat.*owner-1.*#1/);
  expect(receipt('fixture-virtual-second').textContent).toMatch(/Notes.*owner-1.*#1/);
  expect(receipt('fixture-value').textContent).toMatch(/#11.*owner-1.*#1/);
  await user.click(within(receipt('fixture-virtual-first')).getByRole('button', { name: 'Dismiss' }));
  await user.click(within(receipt('fixture-virtual-first')).getByRole('button', { name: 'Yes, dismiss' }));
  expect(screen.queryByText('fixture-virtual-first')).toBeNull();
  for (const value of ['fixture-ordinary', 'fixture-virtual-second', 'fixture-value']) {
    expect(screen.getByText(value)).toBeInTheDocument();
  }
});

it('keeps an undismissed value when a subsequent rotation returns no replacement', async () => {
  const user = userEvent.setup();
  mock.rotateApiKey.mockResolvedValueOnce({ key: 'fixture-first-rotation' }).mockResolvedValueOnce({});
  render(<UserApiKeysPage />);
  const rotate = () => within(screen.getByText('active-1').closest('tr')!).getByTitle('Rotate key');
  await screen.findByText('active-1');
  await user.click(rotate());
  await screen.findByText('fixture-first-rotation');
  await user.click(rotate());
  expect(await screen.findByText(/#11.*owner-1.*#1.*server returned no replacement value/i)).toBeInTheDocument();
  expect(screen.getByText('fixture-first-rotation')).toBeInTheDocument();
});

it('preserves the submitted owner and key when its inventory refresh fails', async () => {
  const user = userEvent.setup();
  render(<UserApiKeysPage />);
  const row = (await screen.findByText('active-1')).closest('tr')!;
  mock.getUserApiKeys.mockRejectedValueOnce(new Error('Inventory offline'));
  await user.click(within(row).getByTitle('Rotate key'));
  await screen.findByText('Inventory offline');
  expect(screen.getByText('fixture-value')).toBeInTheDocument();
  expect(screen.getByText(/Save.*owner-1.*#1/)).toBeInTheDocument();
});

it('labels the replacement owner and distinguishes suspended, expired and revoked keys', async () => {
  const user = userEvent.setup();
  const { rerender } = render(<UserApiKeysPage />);
  const active = (await screen.findByText('active-1')).closest('tr')!;
  const held = screen.getByText('suspended-1').closest('tr')!;
  expect(within(held).getByText('Suspended')).toBeInTheDocument();
  expect(within(held).getByTitle('Rotate key')).toBeDisabled();
  expect(within(held).getByTitle('Revoke key')).not.toBeDisabled();
  expect(within(screen.getByText('expired-1').closest('tr')!).getByText('Expired')).toBeInTheDocument();
  expect(within(screen.getByText('revoked-1').closest('tr')!).getByText('Revoked')).toBeInTheDocument();
  await user.click(within(active).getByTitle('Rotate key'));
  expect(await screen.findByText(/Save.*owner-1.*#1/)).toBeInTheDocument();
  expect(mock.rotateApiKey).toHaveBeenCalledWith('1', '11');
  expect(screen.getByText('fixture-value')).toBeInTheDocument();
  owner = '2'; rerender(<UserApiKeysPage />);
  await screen.findByText('active-2');
  expect(screen.queryByText('fixture-value')).toBeNull();
  expect(screen.queryByText('virtual-1')).toBeNull();
});

it('never submits a previous subject confirmation or restores its virtual metadata', async () => {
  const user = userEvent.setup();
  let finish!: (allow: boolean) => void;
  let virtual!: (data: unknown) => void;
  confirm.mockReturnValue(new Promise(resolve => { finish = resolve; }));
  mock.getUserVirtualKeys.mockReturnValueOnce(new Promise(resolve => { virtual = resolve; }) as never);
  const { rerender } = render(<UserApiKeysPage />);
  const row = (await screen.findByText('active-1')).closest('tr')!;
  await user.click(within(row).getByTitle('Rotate key'));
  owner = '2';
  mock.getUserApiKeys.mockRejectedValueOnce(new Error('Target B unavailable'));
  rerender(<UserApiKeysPage />);
  await screen.findByText('Target B unavailable');
  await act(async () => { finish(true); virtual([{ id: 'hidden', name: 'previous virtual', scopes: [] }]); });
  expect(mock.rotateApiKey).not.toHaveBeenCalled();
  expect(screen.queryByText('active-1')).toBeNull();
  expect(screen.queryByText('previous virtual')).toBeNull();
});

it('ignores late metadata and a replacement delivered after a subject change', async () => {
  let finish!: (value: unknown) => void;
  mock.getUserApiKeys.mockReturnValueOnce(new Promise(resolve => { finish = resolve; }) as never);
  const { rerender } = render(<UserApiKeysPage />);
  await waitFor(() => expect(mock.getUserApiKeys).toHaveBeenCalled());
  owner = '2'; rerender(<UserApiKeysPage />);
  await screen.findByText('active-2');
  await act(async () => { finish([{ id: 'old', name: 'Old row', status: 'active' }]); });
  expect(screen.queryByText('Old row')).toBeNull();
  expect(screen.getByText('active-2')).toBeInTheDocument();
  const user = userEvent.setup();
  mock.rotateApiKey.mockReturnValueOnce(new Promise(resolve => { finish = resolve; }) as never);
  await user.click(within(screen.getByText('active-2').closest('tr')!).getByTitle('Rotate key'));
  owner = '3'; rerender(<UserApiKeysPage />);
  await screen.findByText('active-3');
  await act(async () => { finish({ key: 'old-fixture-value' }); });
  expect(screen.queryByText('old-fixture-value')).toBeNull();
});
