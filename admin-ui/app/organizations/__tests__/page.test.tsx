/* @vitest-environment jsdom */
import type { ReactNode } from 'react';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { cleanup, fireEvent, render, screen, waitFor, within } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import OrganizationsPage from '../page';
import { api } from '@/lib/api-client';

const confirmMock = vi.hoisted(() => vi.fn());
const privilegedActionMock = vi.hoisted(() => vi.fn());
const toastSuccessMock = vi.hoisted(() => vi.fn());
const toastErrorMock = vi.hoisted(() => vi.fn());
const setPageMock = vi.hoisted(() => vi.fn());
const setPageSizeMock = vi.hoisted(() => vi.fn());
const resetPaginationMock = vi.hoisted(() => vi.fn());

vi.mock('next/link', () => ({
  default: ({ href, children }: { href: string; children: ReactNode }) => <a href={href}>{children}</a>,
}));

vi.mock('@/components/PermissionGuard', () => ({
  PermissionGuard: ({ children }: { children: ReactNode }) => <>{children}</>,
  default: ({ children }: { children: ReactNode }) => <>{children}</>,
}));

vi.mock('@/components/ResponsiveLayout', () => ({
  ResponsiveLayout: ({ children }: { children: ReactNode }) => (
    <div data-testid="layout">{children}</div>
  ),
}));

vi.mock('@/components/ui/confirm-dialog', () => ({
  useConfirm: () => confirmMock,
}));

vi.mock('@/components/ui/privileged-action-dialog', () => ({
  usePrivilegedActionDialog: () => privilegedActionMock,
}));

vi.mock('@/components/ui/toast', () => ({
  useToast: () => ({
    success: toastSuccessMock,
    error: toastErrorMock,
  }),
}));

vi.mock('@/lib/use-url-state', () => ({
  useUrlState: (_key: string, options?: { defaultValue?: string }) => [options?.defaultValue ?? '', vi.fn()],
  useUrlPagination: () => ({
    page: 1,
    pageSize: 25,
    setPage: setPageMock,
    setPageSize: setPageSizeMock,
    resetPagination: resetPaginationMock,
  }),
}));

vi.mock('@/lib/api-client', () => ({
  api: {
    getOrganizationsPage: vi.fn(),
    getSubscriptions: vi.fn(),
    createOrganization: vi.fn(),
    updateOrganization: vi.fn(),
    getOrgMembers: vi.fn(),
    deleteOrganization: vi.fn(),
  },
}));

type ApiMock = {
  getOrganizationsPage: ReturnType<typeof vi.fn>;
  getSubscriptions: ReturnType<typeof vi.fn>;
  createOrganization: ReturnType<typeof vi.fn>;
  updateOrganization: ReturnType<typeof vi.fn>;
  getOrgMembers: ReturnType<typeof vi.fn>;
  deleteOrganization: ReturnType<typeof vi.fn>;
};

const apiMock = api as unknown as ApiMock;

beforeEach(() => {
  document.cookie = 'admin_session=12345678-0000-4000-8000-000000000001; path=/';
  confirmMock.mockResolvedValue(true);
  privilegedActionMock.mockResolvedValue({ reason: 'test audit reason', adminPassword: '' });
  toastSuccessMock.mockClear();
  toastErrorMock.mockClear();

  apiMock.getOrganizationsPage.mockResolvedValue({
    items: [
      {
        id: 1,
        name: 'Acme Inc',
        slug: 'acme-inc',
        created_at: '2026-01-10T00:00:00Z',
      },
    ],
    total: 1,
  });
  apiMock.getSubscriptions.mockResolvedValue([]);
  apiMock.getOrgMembers.mockResolvedValue([
    { user_id: 11 },
    { user_id: 12 },
  ]);
  apiMock.updateOrganization.mockResolvedValue({});
  apiMock.deleteOrganization.mockResolvedValue({});
});

afterEach(() => {
  cleanup();
  vi.resetAllMocks();
});

describe('OrganizationsPage critical CRUD controls', () => {
  it('shows slug guidance and blocks invalid slug updates', async () => {
    const user = userEvent.setup();
    render(<OrganizationsPage />);

    const rowLabel = await screen.findByText('Acme Inc');
    const row = rowLabel.closest('tr');
    expect(row).not.toBeNull();

    await user.click(within(row as HTMLElement).getByRole('button', { name: 'Edit' }));

    expect(screen.getByText('Slug must be unique across organizations.')).toBeInTheDocument();

    const slugInput = screen.getByLabelText('Slug');
    await user.clear(slugInput);
    await user.type(slugInput, 'Invalid Slug');
    await user.click(screen.getByRole('button', { name: 'Save Changes' }));

    expect(await screen.findByText('Slug must be lowercase letters, numbers, and hyphens.')).toBeInTheDocument();
    expect(apiMock.updateOrganization).not.toHaveBeenCalled();
  });

  it('prompts privileged dialog with exact org slug and uses owner-authorized DELETE', async () => {
    const user = userEvent.setup();
    render(<OrganizationsPage />);

    const rowLabel = await screen.findByText('Acme Inc');
    const row = rowLabel.closest('tr');
    expect(row).not.toBeNull();

    await user.click(within(row as HTMLElement).getByRole('button', { name: 'Delete' }));

    await waitFor(() => {
      expect(privilegedActionMock).toHaveBeenCalledWith(
        expect.objectContaining({
          title: 'Delete organization',
          message: expect.stringContaining('Acme Inc (#1)'),
          confirmText: 'Delete',
          confirmVariant: 'destructive',
          requirePassword: false,
          requiredConfirmationText: 'acme-inc',
        })
      );
    });
    expect(confirmMock).not.toHaveBeenCalled();

    await waitFor(() => {
      expect(apiMock.deleteOrganization).toHaveBeenCalledWith('1');
    });
  });

  it('shows per-row Deleting... loading indicator only on the target row while deleting', async () => {
    const user = userEvent.setup();
    let resolveDelete!: () => void;
    apiMock.getOrganizationsPage.mockResolvedValue({
      items: [
        { id: 1, name: 'Acme Inc', slug: 'acme-inc', created_at: '2026-01-10T00:00:00Z' },
        { id: 2, name: 'Beta Corp', slug: 'beta-corp', created_at: '2026-01-11T00:00:00Z' },
      ],
      total: 2,
    });
    apiMock.deleteOrganization.mockReturnValueOnce(
      new Promise<void>((resolve) => {
        resolveDelete = resolve;
      })
    );

    render(<OrganizationsPage />);

    const acmeRow = (await screen.findByText('Acme Inc')).closest('tr') as HTMLElement;
    const betaRow = screen.getByText('Beta Corp').closest('tr') as HTMLElement;

    await user.click(within(acmeRow).getByRole('button', { name: 'Delete' }));

    await waitFor(() => {
      expect(within(acmeRow).getByText('Deleting...')).toBeInTheDocument();
    });
    expect(within(betaRow).queryByText('Deleting...')).toBeNull();
    expect(within(betaRow).getByRole('button', { name: 'Delete' })).toBeDisabled();

    resolveDelete();
    await waitFor(() => {
      expect(within(acmeRow).queryByText('Deleting...')).toBeNull();
    });
  });

  it('renders Saved views select with accessible label and deleteFailures inside destructive Alert', async () => {
    const user = userEvent.setup();
    apiMock.deleteOrganization.mockRejectedValueOnce(new Error('Org has active billing'));

    render(<OrganizationsPage />);

    await screen.findByText('Acme Inc');
    expect(screen.getByRole('combobox', { name: 'Saved views' })).toBeInTheDocument();

    const row = screen.getByText('Acme Inc').closest('tr') as HTMLElement;
    await user.click(within(row).getByRole('button', { name: 'Delete' }));

    const alert = await screen.findByRole('alert');
    expect(alert.textContent).toMatch(/Acme Inc \(#1\): Org has active billing/);
    expect(alert.className).toContain('border-destructive');
  });

  it('cancels and retries only the named failures after overlapping bulk activation', async () => {
    const user = userEvent.setup();
    const rows = [
      { id: 1, name: 'Acme', slug: 'acme', created_at: '2026-01-10T00:00:00Z' },
      { id: 2, name: 'Beta', slug: 'beta', created_at: '2026-01-11T00:00:00Z' },
    ];
    apiMock.getOrganizationsPage.mockImplementation(async () => ({ items: rows.slice(), total: rows.length }));
    let approve!: (value: { reason: string; adminPassword: string } | null) => void;
    privilegedActionMock
      .mockResolvedValueOnce(null)
      .mockReturnValueOnce(
        new Promise<{ reason: string; adminPassword: string } | null>((resolve) => {
          approve = resolve;
        })
      );
    apiMock.deleteOrganization.mockImplementation(async (id: string) => {
      if (id === '2') throw new Error('Cancel billing before deletion');
      rows.splice(0, 1);
    });
    render(<OrganizationsPage />);
    await screen.findByText('Beta');
    await user.click(screen.getByRole('checkbox', { name: /select all/i }));
    const button = () => screen.getAllByRole('button', { name: 'Delete', exact: true }).find(item => !item.closest('tr'))!;
    await user.click(button());
    expect(apiMock.deleteOrganization).not.toHaveBeenCalled();
    const pending = button();
    fireEvent.click(pending); fireEvent.click(pending);
    expect(privilegedActionMock).toHaveBeenCalledTimes(2);
    expect(privilegedActionMock.mock.calls[1][0]).toEqual(
      expect.objectContaining({
        confirmVariant: 'destructive',
        requirePassword: false,
        requiredConfirmationText: 'DELETE 2 ORGANIZATIONS',
      })
    );
    expect(privilegedActionMock.mock.calls[1][0].message).toMatch(/Acme \(#1\).*Beta \(#2\)/);
    approve({ reason: 'cleanup unused orgs', adminPassword: '' });
    expect(await screen.findByText(/Beta \(#2\).*Cancel billing before deletion/)).toBeInTheDocument();
    expect(apiMock.deleteOrganization.mock.calls).toEqual([['1'], ['2']]);
    await user.click(button());
    await waitFor(() => expect(apiMock.deleteOrganization.mock.calls).toEqual([['1'], ['2'], ['2']]));
    expect(confirmMock).not.toHaveBeenCalled();
  });

  it('falls back to trimmed name or org-<id> for typed confirmation when slug is blank', async () => {
    const user = userEvent.setup();
    apiMock.getOrganizationsPage.mockResolvedValue({
      items: [
        { id: 7, name: '  Fallback Org  ', slug: '   ', created_at: '2026-01-10T00:00:00Z' },
        { id: 8, name: '   ', slug: '', created_at: '2026-01-11T00:00:00Z' },
      ],
      total: 2,
    });

    render(<OrganizationsPage />);

    const fallbackRow = (await screen.findByText('Fallback Org')).closest('tr') as HTMLElement;
    await user.click(within(fallbackRow).getByRole('button', { name: 'Delete' }));
    await waitFor(() => {
      expect(privilegedActionMock).toHaveBeenLastCalledWith(
        expect.objectContaining({ requiredConfirmationText: 'Fallback Org' })
      );
    });

    const idOnlyRow = screen.getByText('8').closest('tr') as HTMLElement;
    await user.click(within(idOnlyRow).getByRole('button', { name: 'Delete' }));
    await waitFor(() => {
      expect(privilegedActionMock).toHaveBeenLastCalledWith(
        expect.objectContaining({ requiredConfirmationText: 'org-8' })
      );
    });
  });

  it('does not spin the bulk Delete button during a single-row delete dialog or request', async () => {
    const user = userEvent.setup();
    let approveDialog!: (value: { reason: string; adminPassword: string } | null) => void;
    let resolveDelete!: () => void;
    apiMock.getOrganizationsPage.mockResolvedValue({
      items: [
        { id: 1, name: 'Acme Inc', slug: 'acme-inc', created_at: '2026-01-10T00:00:00Z' },
        { id: 2, name: 'Beta Corp', slug: 'beta-corp', created_at: '2026-01-11T00:00:00Z' },
      ],
      total: 2,
    });
    privilegedActionMock.mockReturnValueOnce(
      new Promise<{ reason: string; adminPassword: string } | null>((resolve) => {
        approveDialog = resolve;
      })
    );
    apiMock.deleteOrganization.mockReturnValueOnce(
      new Promise<void>((resolve) => {
        resolveDelete = resolve;
      })
    );

    render(<OrganizationsPage />);

    const acmeRow = (await screen.findByText('Acme Inc')).closest('tr') as HTMLElement;
    const betaRow = screen.getByText('Beta Corp').closest('tr') as HTMLElement;
    await user.click(screen.getByRole('checkbox', { name: 'Select organization Acme Inc' }));

    const getBulkDeleteButton = () =>
      screen.getAllByRole('button', { name: 'Delete', exact: true }).find((item) => !item.closest('tr'))!;

    await user.click(within(betaRow).getByRole('button', { name: 'Delete' }));

    // While confirmation dialog is open, bulk Delete is disabled but not spinning
    const bulkDuringDialog = getBulkDeleteButton();
    expect(bulkDuringDialog).toBeDisabled();
    expect(bulkDuringDialog.getAttribute('data-loading')).toBeNull();
    expect(bulkDuringDialog.textContent).not.toContain('Deleting...');

    // While single-row delete is in flight, only Beta's row spins; bulk Delete stays non-loading
    approveDialog({ reason: 'single delete', adminPassword: '' });
    await waitFor(() => {
      expect(within(betaRow).getByText('Deleting...')).toBeInTheDocument();
    });
    const bulkDuringRequest = getBulkDeleteButton();
    expect(bulkDuringRequest).toBeDisabled();
    expect(bulkDuringRequest.getAttribute('data-loading')).toBeNull();
    expect(within(acmeRow).queryByText('Deleting...')).toBeNull();

    resolveDelete();
    await waitFor(() => {
      expect(within(betaRow).queryByText('Deleting...')).toBeNull();
    });
  });

  it('applies destructive styling to row and bulk Delete buttons, emits create toast, and clears deleteFailures on Clear selection', async () => {
    const user = userEvent.setup();
    apiMock.createOrganization.mockResolvedValueOnce({ id: 2, name: 'Gamma Labs', slug: 'gamma-labs' });
    apiMock.deleteOrganization.mockRejectedValueOnce(new Error('Org has active billing'));

    render(<OrganizationsPage />);

    const row = (await screen.findByText('Acme Inc')).closest('tr') as HTMLElement;
    const rowDeleteBtn = within(row).getByRole('button', { name: 'Delete' });
    expect(rowDeleteBtn.className).toContain('border-red-600/50');
    expect(rowDeleteBtn.className).toContain('text-red-700');
    expect(rowDeleteBtn.className).toContain('dark:text-red-300');

    // Select org to reveal bulk bar and verify bulk Delete button styling
    await user.click(screen.getByRole('checkbox', { name: 'Select organization Acme Inc' }));
    const bulkDeleteBtn = screen
      .getAllByRole('button', { name: 'Delete', exact: true })
      .find((item) => !item.closest('tr'))!;
    expect(bulkDeleteBtn.className).toContain('border-red-600/50');
    expect(bulkDeleteBtn.className).toContain('text-red-700');
    expect(bulkDeleteBtn.className).toContain('dark:text-red-300');

    // Trigger bulk delete failure, then clear selection to clear deleteFailures alert
    await user.click(bulkDeleteBtn);
    expect((await screen.findByRole('alert')).textContent).toMatch(/Org has active billing/);
    await user.click(screen.getByRole('button', { name: 'Clear selection' }));
    expect(screen.queryByRole('alert')).toBeNull();

    // Create organization emits success toast
    await user.click(screen.getByRole('button', { name: /New Organization/i }));
    await user.type(screen.getByLabelText(/Organization Name/i), 'Gamma Labs');
    await user.click(screen.getByRole('button', { name: 'Create Organization' }));

    await waitFor(() => {
      expect(apiMock.createOrganization).toHaveBeenCalledWith({
        name: 'Gamma Labs',
        slug: 'gamma-labs',
      });
    });
    expect(toastSuccessMock).toHaveBeenCalledWith(
      'Organization created',
      'Gamma Labs has been created.',
    );
  });
});
