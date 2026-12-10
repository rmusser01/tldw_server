/* @vitest-environment jsdom */
import type { ReactNode } from 'react';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { cleanup, screen, waitFor, within } from '@testing-library/react';
import { renderWithConfirmations as render } from '@/test-utils/render-with-confirmations';
import userEvent from '@testing-library/user-event';
import PlansPage from '../page';
import { api } from '@/lib/api-client';

const toastSuccessMock = vi.hoisted(() => vi.fn());
const toastErrorMock = vi.hoisted(() => vi.fn());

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

vi.mock('@/components/ui/toast', () => ({
  useToast: () => ({
    success: toastSuccessMock,
    error: toastErrorMock,
  }),
}));

vi.mock('@/lib/api-client', () => ({
  api: {
    getPlans: vi.fn(),
    getHostedBillingCapabilities: vi.fn(),
    createPlan: vi.fn(),
    updatePlan: vi.fn(),
    deletePlan: vi.fn(),
    getSubscriptionsPage: vi.fn(),
  },
}));

let billingEnabled = true;

vi.mock('@/lib/billing', () => ({
  isBillingEnabled: () => billingEnabled,
}));

type ApiMock = {
  getPlans: ReturnType<typeof vi.fn>;
  createPlan: ReturnType<typeof vi.fn>;
  updatePlan: ReturnType<typeof vi.fn>;
  deletePlan: ReturnType<typeof vi.fn>;
  getSubscriptionsPage: ReturnType<typeof vi.fn>;
};

const apiMock = api as unknown as ApiMock;

const samplePlans = [
  {
    id: 'plan_free',
    name: 'Free',
    tier: 'free' as const,
    stripe_product_id: '',
    stripe_price_id: '',
    monthly_price_cents: 0,
    included_token_credits: 10000,
    overage_rate_per_1k_tokens_cents: 0,
    features: ['basic_search'],
    is_default: true,
    created_at: '2026-01-01T00:00:00Z',
    updated_at: '2026-01-01T00:00:00Z',
  },
  {
    id: 'plan_pro',
    name: 'Pro',
    tier: 'pro' as const,
    stripe_product_id: 'prod_abc',
    stripe_price_id: 'price_abc',
    monthly_price_cents: 2999,
    included_token_credits: 500000,
    overage_rate_per_1k_tokens_cents: 5,
    features: ['basic_search', 'advanced_rag', 'priority_support'],
    is_default: false,
    created_at: '2026-01-01T00:00:00Z',
    updated_at: '2026-01-01T00:00:00Z',
  },
  {
    id: 'plan_ent',
    name: 'Enterprise',
    tier: 'enterprise' as const,
    stripe_product_id: 'prod_xyz',
    stripe_price_id: 'price_xyz',
    monthly_price_cents: 9999,
    included_token_credits: 2000000,
    overage_rate_per_1k_tokens_cents: 3,
    features: ['basic_search', 'advanced_rag', 'priority_support', 'sso', 'custom_models'],
    is_default: false,
    created_at: '2026-01-01T00:00:00Z',
    updated_at: '2026-01-01T00:00:00Z',
  },
];

beforeEach(() => {
  billingEnabled = true;
  toastSuccessMock.mockClear();
  toastErrorMock.mockClear();
  apiMock.getPlans.mockResolvedValue(samplePlans);
  vi.mocked(api.getHostedBillingCapabilities).mockResolvedValue({ plans_read: true, plans_create: true, plans_update: true, plans_delete: true } as Awaited<ReturnType<typeof api.getHostedBillingCapabilities>>);
  apiMock.getSubscriptionsPage.mockResolvedValue({ items: [], total: 0 });
  apiMock.createPlan.mockResolvedValue(samplePlans[0]);
  apiMock.updatePlan.mockResolvedValue(samplePlans[0]);
  apiMock.deletePlan.mockResolvedValue({});
});

afterEach(() => {
  cleanup();
  vi.resetAllMocks();
});

describe('PlansPage', () => {
  it('keeps controls unavailable after a missing hosted capability or failed inventory', async () => {
    vi.mocked(api.getHostedBillingCapabilities).mockRejectedValueOnce(new Error('Capability unavailable'));
    const view = render(<PlansPage />);
    expect(await screen.findByText(/plan management unavailable/i)).toBeInTheDocument();
    expect(screen.queryByRole('button', { name: 'Create Plan' })).toBeNull();
    expect(apiMock.getPlans).not.toHaveBeenCalled();
    view.unmount();
    apiMock.getPlans.mockRejectedValue(new Error('Inventory offline'));
    render(<PlansPage />);
    expect(await screen.findByText(/plan inventory unavailable/i)).toBeInTheDocument();
    expect(screen.queryByText(/No plans found/)).toBeNull();
    expect(screen.queryByRole('button', { name: 'Create Plan' })).toBeNull();
  });

  it('preserves a read-only hosted plan catalog', async () => {
    vi.mocked(api.getHostedBillingCapabilities).mockResolvedValue({ plans_read: true } as Awaited<ReturnType<typeof api.getHostedBillingCapabilities>>);
    render(<PlansPage />);
    expect(await screen.findByText('$0.00/mo')).toBeInTheDocument();
    expect(screen.queryByRole('button', { name: 'Edit' })).toBeNull();
    expect(screen.queryByRole('button', { name: 'Delete' })).toBeNull();
    expect(screen.queryByRole('button', { name: 'Create Plan' })).toBeNull();
  });

  it('renders plan cards with names and prices', async () => {
    render(<PlansPage />);

    // "Free" appears both as card title and PlanBadge, so use getAllByText
    expect((await screen.findAllByText('Free')).length).toBeGreaterThanOrEqual(1);
    expect(screen.getAllByText('Pro').length).toBeGreaterThanOrEqual(1);
    expect(screen.getAllByText('Enterprise').length).toBeGreaterThanOrEqual(1);

    expect(screen.getByText('$0.00/mo')).toBeInTheDocument();
    expect(screen.getByText('$29.99/mo')).toBeInTheDocument();
    expect(screen.getByText('$99.99/mo')).toBeInTheDocument();
  });

  it('shows included token credits for each plan', async () => {
    render(<PlansPage />);

    expect(await screen.findByText('10,000')).toBeInTheDocument();
    expect(screen.getByText('500,000')).toBeInTheDocument();
    expect(screen.getByText('2,000,000')).toBeInTheDocument();
  });

  it('shows feature counts', async () => {
    render(<PlansPage />);

    await screen.findByText('$0.00/mo');
    const featureCells = screen.getAllByText('Features');
    expect(featureCells).toHaveLength(3);
  });

  it('shows billing not enabled message when billing is off', async () => {
    billingEnabled = false;
    render(<PlansPage />);

    expect(await screen.findByText(/Billing is not enabled/)).toBeInTheDocument();
    expect(screen.queryByText('Create Plan')).not.toBeInTheDocument();
  });

  it('opens create plan dialog with form fields', async () => {
    const user = userEvent.setup();
    render(<PlansPage />);

    await screen.findByText('$0.00/mo');

    await user.click(screen.getByRole('button', { name: /Create Plan/ }));

    expect(await screen.findByText('Add a new subscription plan.')).toBeInTheDocument();
    expect(screen.getByLabelText(/Name/)).toBeInTheDocument();
    expect(screen.getByLabelText(/Tier/)).toBeInTheDocument();
    expect(screen.getByLabelText(/Monthly Price/)).toBeInTheDocument();
    expect(screen.getByLabelText(/Included Token Credits/)).toBeInTheDocument();
    expect(screen.getByLabelText(/Overage Rate/)).toBeInTheDocument();
    expect(screen.getByLabelText(/Stripe Product ID/)).toBeInTheDocument();
    expect(screen.getByLabelText(/Stripe Price ID/)).toBeInTheDocument();
  });

  it('calls deletePlan when delete is confirmed (no subscribers)', async () => {
    apiMock.getSubscriptionsPage.mockResolvedValue({ items: [], total: 0 });
    const user = userEvent.setup();
    render(<PlansPage />);

    await screen.findByText('$0.00/mo');

    const deleteButtons = screen.getAllByRole('button', { name: /Delete/ });
    await user.click(deleteButtons[0]);

    const dialog = within(await screen.findByRole('dialog', { name: 'Delete Plan' }));
    expect(dialog.getByText(/plan "Free"/)).toBeInTheDocument();
    await user.type(dialog.getByLabelText('Reason'), 'Retire fixture plan');
    await user.type(dialog.getByLabelText('Current password'), 'fixture-password');
    await user.click(dialog.getByRole('button', { name: 'Delete' }));

    await waitFor(() => {
      expect(apiMock.deletePlan).toHaveBeenCalledWith('plan_free');
    });
  });

  it('warns about active subscribers before deletion', async () => {
    apiMock.getSubscriptionsPage.mockImplementation(async ({ plan_id, status, limit }) => {
      expect(plan_id).toBe('plan_free');
      expect(limit).toBe(1);
      return { items: [], total: status === 'active' ? 2 : 0 };
    });
    const user = userEvent.setup();
    render(<PlansPage />);

    await screen.findByText('$0.00/mo');

    const deleteButtons = screen.getAllByRole('button', { name: /Delete/ });
    await user.click(deleteButtons[0]);

    const dialog = within(await screen.findByRole('dialog', { name: 'Delete Plan' }));
    expect(dialog.getByText(/2 active subscription/)).toBeInTheDocument();
    await user.click(dialog.getByRole('button', { name: 'Cancel' }));
    expect(apiMock.deletePlan).not.toHaveBeenCalled();
  });

  it('shows warning when subscriber check fails', async () => {
    apiMock.getSubscriptionsPage.mockRejectedValue(new Error('Network error'));
    const user = userEvent.setup();
    render(<PlansPage />);

    await screen.findByText('$0.00/mo');

    const deleteButtons = screen.getAllByRole('button', { name: /Delete/ });
    await user.click(deleteButtons[0]);

    const dialog = within(await screen.findByRole('dialog', { name: 'Delete Plan' }));
    expect(dialog.getByText(/Could not verify/)).toBeInTheDocument();
    expect(apiMock.deletePlan).not.toHaveBeenCalled();
  });
});
