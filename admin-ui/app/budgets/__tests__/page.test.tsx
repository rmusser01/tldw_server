/* @vitest-environment jsdom */
import type { ReactNode } from 'react';
import { describe, it, expect, vi, beforeEach, afterEach } from 'vitest';
import { render, screen, cleanup, waitFor, act } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import BudgetsPage from '../page';
import { api } from '@/lib/api-client';

const setPaginationValuesMock = vi.hoisted(() => vi.fn());
const view = vi.hoisted(() => ({
  selectedOrg: null as { id: number } | null,
  page: 1,
}));
const clearPaginationMock = vi.hoisted(() => vi.fn());
const promptPrivilegedActionMock = vi.hoisted(() => vi.fn());
const toastSuccessMock = vi.hoisted(() => vi.fn());
const toastErrorMock = vi.hoisted(() => vi.fn());

vi.mock('@/components/PermissionGuard', () => ({
  PermissionGuard: ({ children }: { children: ReactNode }) => <>{children}</>,
  default: ({ children }: { children: ReactNode }) => <>{children}</>,
}));

vi.mock('@/components/ResponsiveLayout', () => ({
  ResponsiveLayout: ({ children }: { children: ReactNode }) => (
    <div data-testid="layout">{children}</div>
  ),
}));

vi.mock('@/components/OrgContextSwitcher', () => ({
  useOrgContext: () => ({ selectedOrg: view.selectedOrg }),
  OrgContextSwitcher: () => <div data-testid="org-switcher" />,
}));

vi.mock('@/components/ui/privileged-action-dialog', () => ({
  usePrivilegedActionDialog: () => promptPrivilegedActionMock,
}));

vi.mock('@/components/ui/toast', () => ({
  useToast: () => ({
    success: toastSuccessMock,
    error: toastErrorMock,
  }),
}));

vi.mock('@/lib/use-url-state', () => ({
  useUrlMultiState: () => ([
    { page: view.page, pageSize: 20 },
    setPaginationValuesMock,
    clearPaginationMock,
  ]),
}));

vi.mock('@/lib/api-client', () => ({
  api: {
    getBudgets: vi.fn(),
    getNotificationSettings: vi.fn(),
    updateBudget: vi.fn(),
  },
}));

type ApiMock = {
  getBudgets: ReturnType<typeof vi.fn>;
  getNotificationSettings: ReturnType<typeof vi.fn>;
  updateBudget: ReturnType<typeof vi.fn>;
};

const apiMock = api as unknown as ApiMock;

const budgetRow = {
  org_id: 11,
  org_name: 'Acme Co',
  org_slug: 'acme',
  plan_name: 'pro',
  plan_display_name: 'Pro Plan',
  budgets: {
    budget_day_usd: 100,
    budget_month_usd: 200,
    budget_day_tokens: 300,
    budget_month_tokens: 400,
    alert_thresholds: { global: [80, 95] },
    enforcement_mode: { global: 'soft' },
  },
  updated_at: '2024-01-01T00:00:00Z',
};

beforeEach(() => {
  view.selectedOrg = null;
  view.page = 1;
  promptPrivilegedActionMock.mockResolvedValue({ reason: 'test', adminPassword: '' });
  toastSuccessMock.mockClear();
  toastErrorMock.mockClear();

  apiMock.getBudgets.mockResolvedValue({
    items: [budgetRow],
    total: 1,
    page: 1,
    limit: 20,
  });
  apiMock.getNotificationSettings.mockResolvedValue({
    channels: [{ type: 'email', enabled: true, config: {} }],
    alert_threshold: 'warning',
  });
  apiMock.updateBudget.mockResolvedValue({});
});

afterEach(() => {
  cleanup();
  vi.resetAllMocks();
});

describe('BudgetsPage', () => {
  it('shows loading skeleton while fetching', async () => {
    apiMock.getBudgets.mockImplementation(() => new Promise(() => {}));

    render(<BudgetsPage />);

    expect(await screen.findByTestId('table-skeleton')).toBeTruthy();
  });

  it('renders budget rows with plan, caps, and edit actions', async () => {
    render(<BudgetsPage />);

    expect(await screen.findByText('Acme Co')).toBeTruthy();
    expect(screen.getByText('Pro Plan')).toBeTruthy();
    expect(screen.getByText('$100.00')).toBeTruthy();
    expect(screen.getByText('$200.00')).toBeTruthy();
    expect(screen.getByText('300')).toBeTruthy();
    expect(screen.getByText('400')).toBeTruthy();
    expect(screen.queryByText('Read-only')).not.toBeInTheDocument();
    expect(screen.getByRole('button', { name: /edit/i })).toBeInTheDocument();
  });

  it('shows monitoring notification channel wiring status', async () => {
    render(<BudgetsPage />);
    expect(await screen.findByText(/Budget threshold alerts are wired to monitoring notification channels/i)).toBeInTheDocument();
  });

  it('validates budget edit dialog caps and blocks invalid save', async () => {
    const user = userEvent.setup();
    render(<BudgetsPage />);

    await screen.findByText('Acme Co');
    await user.click(screen.getByRole('button', { name: /edit/i }));

    const dayUsdInput = screen.getByLabelText(/daily usd cap/i);
    await user.clear(dayUsdInput);
    await user.type(dayUsdInput, '-1');
    await user.click(screen.getByRole('button', { name: /save budget/i }));

    expect(await screen.findByText('Daily USD cap must be a positive number.')).toBeInTheDocument();
    expect(apiMock.updateBudget).not.toHaveBeenCalled();
  });

  it('allows enforcement mode selection changes in the edit dialog', async () => {
    const user = userEvent.setup();
    render(<BudgetsPage />);

    await screen.findByText('Acme Co');
    await user.click(screen.getByRole('button', { name: /edit/i }));

    const select = screen.getByTestId('budget-enforcement-budget_day_usd');
    await user.selectOptions(select, 'hard');
    expect((select as HTMLSelectElement).value).toBe('hard');
  });

  it('requires confirmation before enabling hard enforcement and saves payload on confirm', async () => {
    const user = userEvent.setup();
    render(<BudgetsPage />);

    await screen.findByText('Acme Co');
    await user.click(screen.getByRole('button', { name: /edit/i }));

    const select = screen.getByTestId('budget-enforcement-budget_day_usd');
    await user.selectOptions(select, 'hard');

    await user.click(screen.getByRole('button', { name: /save budget/i }));

    await waitFor(() => {
      expect(promptPrivilegedActionMock).toHaveBeenCalled();
    });
    await waitFor(() => {
      expect(apiMock.updateBudget).toHaveBeenCalledWith(
        '11',
        expect.objectContaining({
          budgets: expect.objectContaining({
            enforcement_mode: expect.objectContaining({
              per_metric: expect.objectContaining({
                budget_day_usd: 'hard',
              }),
            }),
          }),
        })
      );
    });
  });

  it('reads both provider caps and explicitly removes the final provider', async () => {
    const user = userEvent.setup();
    apiMock.getBudgets.mockResolvedValue({ items: [{
      ...budgetRow,
      budgets: { ...budgetRow.budgets, provider_budgets: { alpha: { month_usd: 19.25, day_usd: 2 } } },
    }], total: 1 });
    render(<BudgetsPage />);
    expect(await screen.findByText('$19.25/mo · $2/day')).toBeInTheDocument();
    await user.click(screen.getByRole('button', { name: 'Edit' }));
    const daily = screen.getByLabelText('Daily USD') as HTMLInputElement;
    expect(daily.value).toBe('2');
    expect((screen.getByLabelText('Monthly USD') as HTMLInputElement).value).toBe('19.25');
    await user.clear(daily);
    await user.type(daily, '-4');
    await user.click(screen.getByRole('button', { name: 'Save Budget' }));
    expect(screen.getByText(/alpha.*non.negative/i)).toBeInTheDocument();
    expect(apiMock.updateBudget).not.toHaveBeenCalled();
    await user.click(screen.getByRole('button', { name: 'Remove' }));
    await user.click(screen.getByRole('button', { name: 'Save Budget' }));
    expect(apiMock.updateBudget).toHaveBeenCalledWith('11', expect.objectContaining({
      budgets: expect.objectContaining({ provider_budgets: { alpha: null } }),
    }));
  });

  it('keeps the new organization visible after a later-page read finishes out of order', async () => {
    view.selectedOrg = { id: 11 };
    view.page = 3;
    let finishEarlier!: (data: unknown) => void;
    const earlier = new Promise(resolve => { finishEarlier = resolve; });
    apiMock.getBudgets.mockImplementation((params: Record<string, string>) => {
      if (params.org_id === '11') return earlier;
      return Promise.resolve({ items: [{ ...budgetRow, org_id: 22, org_name: 'Beta' }], total: 1 });
    });
    const { rerender } = render(<BudgetsPage />);
    await waitFor(() => expect(apiMock.getBudgets).toHaveBeenCalledTimes(1));
    view.selectedOrg = { id: 22 };
    rerender(<BudgetsPage />);
    await waitFor(() => expect(setPaginationValuesMock).toHaveBeenCalledWith({ page: 1 }));
    view.page = 1;
    rerender(<BudgetsPage />);
    await screen.findByText('Beta');
    await act(async () => finishEarlier({ items: [budgetRow], total: 55 }));
    expect(screen.getByText('Beta')).toBeInTheDocument();
    expect(screen.queryByText('Acme Co')).not.toBeInTheDocument();
    expect(screen.getByText('1 record found')).toBeInTheDocument();
    expect(apiMock.getBudgets.mock.calls.map(([params]) => [params.org_id, params.page])).toEqual([
      ['11', '3'], ['22', '1'],
    ]);
    expect(apiMock.getNotificationSettings).toHaveBeenCalledTimes(1);
  });

  it('closes the old editor and ignores a save that settles in another organization', async () => {
    const user = userEvent.setup();
    view.selectedOrg = { id: 11 };
    let finishSave!: (data: unknown) => void;
    apiMock.updateBudget.mockReturnValue(new Promise(resolve => { finishSave = resolve; }));
    apiMock.getBudgets.mockImplementation((params: Record<string, string>) => Promise.resolve({
      items: [params.org_id === '11' ? budgetRow : { ...budgetRow, org_id: 22, org_name: 'Beta' }], total: 1,
    }));
    const { rerender } = render(<BudgetsPage />);
    await user.click(await screen.findByRole('button', { name: 'Edit' }));
    await user.click(screen.getByRole('button', { name: 'Save Budget' }));
    view.selectedOrg = { id: 22 };
    rerender(<BudgetsPage />);
    await screen.findByText('Beta');
    expect(screen.queryByRole('dialog')).not.toBeInTheDocument();
    await user.click(screen.getByRole('button', { name: 'Edit' }));
    await act(async () => finishSave({}));
    expect(screen.getByRole('dialog')).toBeInTheDocument();
    expect(apiMock.getBudgets.mock.calls.map(([params]) => params.org_id)).toEqual(['11', '22']);
  });

  it('displays empty state when no budgets exist', async () => {
    apiMock.getBudgets.mockResolvedValue({ items: [], total: 0, page: 1, limit: 20 });

    render(<BudgetsPage />);

    expect(await screen.findByText('No budgets found for the selected scope.')).toBeTruthy();
  });

  it('displays error message on API failure', async () => {
    apiMock.getBudgets.mockRejectedValue(new Error('Network error'));

    render(<BudgetsPage />);

    expect(await screen.findByText('Network error')).toBeTruthy();
  });

  it('updates pagination controls', async () => {
    apiMock.getBudgets.mockResolvedValue({
      items: [budgetRow],
      total: 60,
      page: 1,
      limit: 20,
    });

    render(<BudgetsPage />);

    await screen.findByText('Acme Co');
    setPaginationValuesMock.mockClear();
    clearPaginationMock.mockClear();

    const user = userEvent.setup();
    await user.click(screen.getByRole('button', { name: 'Go to page 2' }));
    expect(setPaginationValuesMock).toHaveBeenCalledWith({ page: 2 });

    await user.selectOptions(screen.getByRole('combobox'), '50');
    expect(setPaginationValuesMock).toHaveBeenCalledWith({ pageSize: 50, page: 1 });
  });
});
