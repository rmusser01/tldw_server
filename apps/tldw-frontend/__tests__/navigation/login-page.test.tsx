import React from 'react';
import { render, screen, waitFor } from '@testing-library/react';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import LoginPage from '@web/pages/login';

const mockReplace = vi.fn();
const mockPrefetch = vi.fn().mockResolvedValue(undefined);
const mockTrackRouteAliasRedirect = vi.fn().mockResolvedValue(undefined);
const mockGetConfig = vi.hoisted(() => vi.fn());
const mockRouter = {
  asPath: '/login?next=%2Faccount',
  pathname: '/login',
  prefetch: mockPrefetch,
  replace: mockReplace,
};

vi.mock('next/router', () => ({
  useRouter: () => mockRouter,
}));

vi.mock('@/services/tldw/config-service', () => ({
  tldwConfigService: { getConfig: mockGetConfig },
}));
// The page resolves its target from config alone. First-run discovery is its one call that may load the API client, and these cases never reach it.
vi.mock('@/services/tldw/TldwApiClient', () => ({
  get tldwClient() {
    throw new Error('login must read its config through tldwConfigService');
  },
}));

vi.mock('next/link', () => ({
  default: ({ href, children, ...rest }: { href: string; children: React.ReactNode }) => (
    <a href={href} {...rest}>
      {children}
    </a>
  ),
}));

vi.mock('next/dynamic', async () => {
  const ReactModule = await vi.importActual<typeof import('react')>('react');

  return {
    default: () => {
      const DynamicTldwSettings = () =>
        ReactModule.createElement(
          'section',
          null,
          ReactModule.createElement('h1', null, 'Sign in'),
          ReactModule.createElement('button', { type: 'button' }, 'Sign in')
        );
      return DynamicTldwSettings;
    },
  };
});

vi.mock('@/utils/route-alias-telemetry', () => ({
  trackRouteAliasRedirect: (...args: unknown[]) => mockTrackRouteAliasRedirect(...args),
}));

describe('LoginPage deployment policy', () => {
  beforeEach(() => {
    mockReplace.mockReset();
    mockPrefetch.mockReset();
    mockPrefetch.mockResolvedValue(undefined);
    mockTrackRouteAliasRedirect.mockReset();
    mockTrackRouteAliasRedirect.mockResolvedValue(undefined);
    mockGetConfig.mockReset().mockResolvedValue(null);
    mockRouter.asPath = '/login?next=%2Faccount';
    mockRouter.pathname = '/login';
    delete process.env.NEXT_PUBLIC_TLDW_DEPLOYMENT_MODE;
  });

  afterEach(() => {
    vi.unstubAllEnvs();
  });

  it('renders an explicit redirect panel after resolving an unconfigured self-host target', async () => {
    vi.stubEnv('NEXT_PUBLIC_TLDW_DEPLOYMENT_MODE', 'self_host');

    render(<LoginPage />);

    expect(
      await screen.findByRole('heading', { level: 1, name: 'Connect a server first' })
    ).toBeVisible();
    expect(screen.getByText('/login?next=%2Faccount')).toBeVisible();
    expect(screen.getByText('/settings/tldw?next=%2Faccount')).toBeVisible();
    expect(screen.getByTestId('route-redirect-open-updated-page')).toHaveAttribute(
      'href',
      '/settings/tldw?next=%2Faccount'
    );

    await waitFor(() => {
      expect(mockReplace).toHaveBeenCalledWith('/settings/tldw?next=%2Faccount');
    });
    expect(mockGetConfig).toHaveBeenCalled();
  });

  it('keeps hosted login on the auth form', async () => {
    vi.stubEnv('NEXT_PUBLIC_TLDW_DEPLOYMENT_MODE', 'hosted');

    render(<LoginPage />);

    expect(screen.queryByTestId('route-redirect-panel')).not.toBeInTheDocument();
    expect(await screen.findByRole('heading', { level: 1, name: 'Sign in' })).toBeVisible();
    expect(screen.getByRole('button', { name: 'Sign in' })).toBeVisible();
    expect(mockReplace).not.toHaveBeenCalled();
    expect(mockTrackRouteAliasRedirect).not.toHaveBeenCalled();
  });
});
