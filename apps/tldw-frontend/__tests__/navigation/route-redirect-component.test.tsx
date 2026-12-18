import React from 'react';
import { render, screen, waitFor } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { beforeEach, describe, expect, it, vi } from 'vitest';
import { RouteRedirect } from '@web/components/navigation/RouteRedirect';
import PrivilegesRedirectPage from '@web/pages/privileges';
import MediaItemRedirectPage from '@web/pages/media/[id]/view';

const mockReplace = vi.fn();
const mockPrefetch = vi.fn().mockResolvedValue(undefined);
const mockTrackRouteAliasRedirect = vi.fn().mockResolvedValue(undefined);
const mockRouter = {
  asPath: '/search?q=rag#examples',
  pathname: '/search',
  isReady: true,
  query: {} as { id?: string | string[] },
  prefetch: mockPrefetch,
  replace: mockReplace,
};

vi.mock('next/router', () => ({
  useRouter: () => mockRouter,
}));

vi.mock('next/link', () => ({
  default: ({ href, children, ...rest }: { href: string; children: React.ReactNode }) => (
    <a href={href} {...rest}>
      {children}
    </a>
  ),
}));

vi.mock('@/utils/route-alias-telemetry', () => ({
  trackRouteAliasRedirect: (...args: unknown[]) => mockTrackRouteAliasRedirect(...args),
}));

describe('RouteRedirect telemetry', () => {
  beforeEach(() => {
    mockReplace.mockReset();
    mockPrefetch.mockReset();
    mockPrefetch.mockResolvedValue(undefined);
    mockTrackRouteAliasRedirect.mockReset();
    mockTrackRouteAliasRedirect.mockResolvedValue(undefined);
    mockRouter.isReady = true;
    mockRouter.query = {};
    mockRouter.asPath = '/search?q=rag#examples';
    mockRouter.pathname = '/search';
  });

  it('waits for the resolved legacy media ID before replacing the URL', async () => {
    mockRouter.asPath = '/media/00123/view?unused=true#old';
    mockRouter.pathname = '/media/[id]/view';
    mockRouter.isReady = false;
    const { rerender } = render(<MediaItemRedirectPage />);
    expect(mockReplace).not.toHaveBeenCalled();
    mockRouter.query = { id: '00123' };
    mockRouter.isReady = true;
    rerender(<MediaItemRedirectPage />);
    await waitFor(() => expect(mockReplace).toHaveBeenCalledWith('/media?id=123'));
    expect(screen.getByTestId('route-redirect-open-updated-page')).toHaveAttribute('href', '/media?id=123');
    expect(mockReplace).toHaveBeenCalledTimes(1);
  });

  it.each([
    { id: undefined },
    { id: '' },
    { id: 'not-an-id' },
    { id: '0' },
    { id: ['12', '13'] },
  ])('recovers to the library for an invalid legacy media ID ($id)', async ({ id }) => {
    mockRouter.query = { id };
    render(<MediaItemRedirectPage />);
    await waitFor(() => expect(mockReplace).toHaveBeenCalledWith('/media'));
    expect(mockReplace).toHaveBeenCalledTimes(1);
  });

  it('tracks alias redirect payload before navigation', async () => {
    render(<RouteRedirect to="/knowledge" preserveParams />);

    await waitFor(() => {
      expect(mockTrackRouteAliasRedirect).toHaveBeenCalledWith({
        sourcePath: '/search?q=rag#examples',
        destinationPath: '/knowledge?q=rag#examples',
        preserveParams: true,
      });
    });

    expect(mockPrefetch).toHaveBeenCalledWith('/knowledge?q=rag#examples');
    expect(mockReplace).toHaveBeenCalledWith('/knowledge?q=rag#examples');
    expect(mockPrefetch.mock.invocationCallOrder[0]).toBeLessThan(
      mockReplace.mock.invocationCallOrder[0]
    );
  });

  it('uses pathname fallback when asPath is unavailable', async () => {
    mockRouter.asPath = '';
    mockRouter.pathname = '/claims-review';

    render(<RouteRedirect to="/content-review" preserveParams={false} />);

    await waitFor(() => {
      expect(mockTrackRouteAliasRedirect).toHaveBeenCalledWith({
        sourcePath: '/claims-review',
        destinationPath: '/content-review',
        preserveParams: false,
      });
    });

    expect(mockPrefetch).toHaveBeenCalledWith('/content-review');
    expect(mockReplace).toHaveBeenCalledWith('/content-review');
  });

  it('keeps redirect recovery actions keyboard-focusable in predictable order', async () => {
    const user = userEvent.setup();
    render(<RouteRedirect to="/knowledge" preserveParams={false} />);

    const openUpdatedPage = screen.getByTestId('route-redirect-open-updated-page');
    const openHome = screen.getByTestId('route-redirect-open-home');
    const openSettings = screen.getByTestId('route-redirect-open-settings');

    await user.tab();
    expect(openUpdatedPage).toHaveFocus();

    await user.tab();
    expect(openHome).toHaveFocus();

    await user.tab();
    expect(openSettings).toHaveFocus();
  });

  it('redirects even when route prefetch does not settle', async () => {
    mockRouter.asPath = '/audio';
    mockRouter.pathname = '/audio';
    mockPrefetch.mockImplementation(() => new Promise<void>(() => {}));

    render(<RouteRedirect to="/speech" preserveParams={false} />);

    await waitFor(() => {
      expect(mockTrackRouteAliasRedirect).toHaveBeenCalledWith({
        sourcePath: '/audio',
        destinationPath: '/speech',
        preserveParams: false,
      });
    });

    expect(mockPrefetch).toHaveBeenCalledWith('/speech');

    await waitFor(() => {
      expect(mockReplace).toHaveBeenCalledWith('/speech');
    });
  });

  it('redirects even when alias telemetry storage does not settle', async () => {
    mockRouter.asPath = '/audio';
    mockRouter.pathname = '/audio';
    mockTrackRouteAliasRedirect.mockImplementation(() => new Promise<void>(() => {}));

    render(<RouteRedirect to="/speech" preserveParams={false} />);

    await waitFor(() => {
      expect(mockTrackRouteAliasRedirect).toHaveBeenCalledWith({
        sourcePath: '/audio',
        destinationPath: '/speech',
        preserveParams: false,
      });
    });

    await waitFor(() => {
      expect(mockReplace).toHaveBeenCalledWith('/speech');
    });
  });

  it('privileges route exposes a settings-specific redirect while preserving route context', async () => {
    mockRouter.asPath = '/privileges?tab=roles';
    mockRouter.pathname = '/privileges';

    render(<PrivilegesRedirectPage />);

    expect(
      screen.getByRole('heading', { level: 1, name: 'Privileges moved to settings' })
    ).toBeVisible();
    expect(screen.getByText(/role and permission controls/i)).toBeVisible();
    expect(screen.getByText('/privileges?tab=roles')).toBeVisible();
    expect(screen.getByText('/settings?tab=roles')).toBeVisible();
    expect(screen.getByTestId('route-redirect-open-updated-page')).toHaveAttribute(
      'href',
      '/settings?tab=roles'
    );

    await waitFor(() => {
      expect(mockReplace).toHaveBeenCalledWith('/settings?tab=roles');
    });
  });
});
