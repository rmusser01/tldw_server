/* @vitest-environment jsdom */
import type { ReactNode } from 'react';
import { renderToString } from 'react-dom/server';
import { hydrateRoot } from 'react-dom/client';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { act, cleanup, fireEvent, render, screen, waitFor, within } from '@testing-library/react';
import { ResponsiveLayout, resetCollapsedNavSectionsForTest } from './ResponsiveLayout';

let mockPathname = '/';
const isSingleUserModeMock = vi.hoisted(() => vi.fn(() => false));

vi.mock('next/link', () => ({
  default: ({ href, children, ...props }: { href: string; children: ReactNode }) => (
    <a href={href} {...props}>
      {children}
    </a>
  ),
}));

vi.mock('next/navigation', () => ({
  usePathname: () => mockPathname,
  useRouter: () => ({
    push: vi.fn(),
    replace: vi.fn(),
    prefetch: vi.fn(),
  }),
}));

vi.mock('@/lib/auth', () => ({
  logout: vi.fn().mockResolvedValue(undefined),
  isSingleUserMode: isSingleUserModeMock,
}));

vi.mock('@/components/PermissionGuard', () => ({
  usePermissions: () => ({
    user: {
      id: 1,
      uuid: 'user-1',
      username: 'Admin',
      email: 'admin@example.com',
      role: 'admin',
      is_active: true,
      is_verified: true,
      storage_quota_mb: 100,
      storage_used_mb: 10,
      created_at: '2025-01-01T00:00:00Z',
      updated_at: '2025-01-01T00:00:00Z',
    },
    hasPermission: () => true,
    hasRole: (role: string | string[]) => {
      const requiredRoles = Array.isArray(role) ? role : [role];
      return requiredRoles.includes('admin');
    },
    loading: false,
    refresh: async () => {},
  }),
}));

vi.mock('@/components/ui/toast', () => ({
  useToast: () => ({
    error: vi.fn(),
  }),
}));

vi.mock('@/components/ThemeToggle', () => ({
  ThemeToggle: () => <div data-testid="theme-toggle" />,
}));

vi.mock('@/components/OrgContextSwitcher', () => ({
  OrgContextSwitcher: () => <div data-testid="org-switcher" />,
  OrgContextBanner: () => null,
}));

afterEach(() => {
  cleanup();
  mockPathname = '/';
  isSingleUserModeMock.mockReturnValue(false);
  localStorage.clear();
  resetCollapsedNavSectionsForTest();
});

beforeEach(() => {
  isSingleUserModeMock.mockReturnValue(false);
});

describe('ResponsiveLayout mobile navigation', () => {
  it('renders a skip link targeting main content', () => {
    render(
      <ResponsiveLayout>
        <div>Page content</div>
      </ResponsiveLayout>
    );

    const skipLink = screen.getByRole('link', { name: 'Skip to main content' });
    expect(skipLink.getAttribute('href')).toBe('#main-content');

    const main = screen.getByRole('main');
    expect(main.getAttribute('id')).toBe('main-content');
    expect(main.getAttribute('tabindex')).toBe('-1');
  });

  it('opens as a modal dialog and closes on Escape', () => {
    render(
      <ResponsiveLayout>
        <div>Page content</div>
      </ResponsiveLayout>
    );

    fireEvent.click(screen.getByRole('button', { name: 'Open navigation menu' }));
    expect(screen.getByRole('dialog', { name: 'Main navigation' })).toBeInTheDocument();

    fireEvent.keyDown(document, { key: 'Escape' });
    expect(screen.queryByRole('dialog', { name: 'Main navigation' })).toBeNull();
  });

  it('keeps focus on the link chosen immediately after opening the mobile menu', async () => {
    render(<ResponsiveLayout>Page content</ResponsiveLayout>);
    fireEvent.click(screen.getByRole('button', { name: 'Open navigation menu' }));
    const dialog = screen.getByRole('dialog', { name: 'Main navigation' });
    const link = within(dialog).getByRole('link', { name: 'Registration Codes', exact: true });
    link.focus();
    await new Promise(resolve => window.setTimeout(resolve, 0));
    expect(document.activeElement).toBe(link);
  });

  it('shows no-results state when nav search has no match', () => {
    render(
      <ResponsiveLayout>
        <div>Page content</div>
      </ResponsiveLayout>
    );

    fireEvent.click(screen.getByRole('button', { name: 'Open navigation menu' }));
    const dialog = screen.getByRole('dialog', { name: 'Main navigation' });

    fireEvent.change(within(dialog).getByLabelText('Find navigation page'), {
      target: { value: 'no-such-admin-route' },
    });

    expect(within(dialog).getByText('No navigation matches your search.')).toBeInTheDocument();
  });

  it('renders breadcrumbs for nested routes and updates document title', () => {
    mockPathname = '/users/123';
    render(
      <ResponsiveLayout>
        <div>Page content</div>
      </ResponsiveLayout>
    );

    const breadcrumbs = screen.getByTestId('breadcrumbs-nav');
    expect(within(breadcrumbs).getByRole('link', { name: 'Users' }).getAttribute('href')).toBe('/users');
    expect(within(breadcrumbs).getByText('User 123')).toBeTruthy();
    expect(document.title).toBe('User 123 | tldw Admin');
  });

  it('moves focus to main content on route changes', async () => {
    const { rerender } = render(
      <ResponsiveLayout>
        <div>Page content</div>
      </ResponsiveLayout>
    );

    const previousFocus = document.createElement('button');
    document.body.appendChild(previousFocus);
    previousFocus.focus();

    mockPathname = '/users';
    rerender(
      <ResponsiveLayout>
        <div>Users content</div>
      </ResponsiveLayout>
    );

    await waitFor(() => {
      expect(document.activeElement).toBe(screen.getByRole('main'));
    });

    previousFocus.remove();
  });

  it('shows shortcuts tip banner once and persists dismissal', () => {
    render(
      <ResponsiveLayout>
        <div>Page content</div>
      </ResponsiveLayout>
    );

    expect(screen.getByTestId('shortcuts-tip-banner')).toBeTruthy();
    fireEvent.click(screen.getByRole('button', { name: 'Dismiss' }));
    expect(screen.queryByTestId('shortcuts-tip-banner')).toBeNull();

    cleanup();

    render(
      <ResponsiveLayout>
        <div>Page content</div>
      </ResponsiveLayout>
    );
    expect(screen.queryByTestId('shortcuts-tip-banner')).toBeNull();
  });

  it('shows sidebar keyboard hint text hidden on mobile', () => {
    render(
      <ResponsiveLayout>
        <div>Page content</div>
      </ResponsiveLayout>
    );

    const hint = screen.getByTestId('sidebar-shortcuts-hint');
    expect(hint.textContent).toContain('Press ? for shortcuts');
    expect(hint.className).toContain('hidden');
    expect(hint.className).toContain('lg:block');
  });

  it('hides debug navigation from plain admins in multi-user mode', () => {
    render(
      <ResponsiveLayout>
        <div>Page content</div>
      </ResponsiveLayout>
    );

    fireEvent.click(screen.getByRole('button', { name: 'Advanced' }));
    expect(screen.queryByRole('link', { name: 'Debug' })).toBeNull();
  });

  it('shows debug navigation for single-user admins when Advanced is expanded', () => {
    isSingleUserModeMock.mockReturnValue(true);

    render(
      <ResponsiveLayout>
        <div>Page content</div>
      </ResponsiveLayout>
    );

    fireEvent.click(screen.getByRole('button', { name: 'Advanced' }));
    expect(screen.getByRole('link', { name: 'Debug' })).toBeInTheDocument();
  });

  it('renders collapsible sections with core ops expanded by default and secondary sections collapsed', () => {
    render(
      <ResponsiveLayout>
        <div>Page content</div>
      </ResponsiveLayout>
    );

    expect(screen.getByRole('button', { name: 'Overview' }).getAttribute('aria-expanded')).toBe('true');
    expect(screen.getByRole('button', { name: 'Identity & Access' }).getAttribute('aria-expanded')).toBe('true');
    expect(screen.getByRole('button', { name: 'Operations' }).getAttribute('aria-expanded')).toBe('true');
    expect(screen.getByRole('button', { name: 'AI & Models' }).getAttribute('aria-expanded')).toBe('false');
    expect(screen.getByRole('button', { name: 'Security & Compliance' }).getAttribute('aria-expanded')).toBe('false');
    expect(screen.getByRole('button', { name: 'Cost & Usage' }).getAttribute('aria-expanded')).toBe('false');
    expect(screen.getByRole('button', { name: 'Integrations' }).getAttribute('aria-expanded')).toBe('false');
    expect(screen.getByRole('button', { name: 'Advanced' }).getAttribute('aria-expanded')).toBe('false');

    expect(screen.queryByRole('link', { name: 'Webhooks' })).toBeNull();
  });

  it('persists section collapse state in localStorage under admin_nav_collapsed_v1', () => {
    render(
      <ResponsiveLayout>
        <div>Page content</div>
      </ResponsiveLayout>
    );

    fireEvent.click(screen.getByRole('button', { name: 'Integrations' }));
    expect(screen.getByRole('button', { name: 'Integrations' }).getAttribute('aria-expanded')).toBe('true');
    expect(screen.getByRole('link', { name: 'Webhooks' })).toBeInTheDocument();
    expect(localStorage.getItem('admin_nav_collapsed_v1')).toBeTruthy();

    fireEvent.click(screen.getByRole('button', { name: 'Operations' }));
    expect(screen.getByRole('button', { name: 'Operations' }).getAttribute('aria-expanded')).toBe('false');

    cleanup();

    render(
      <ResponsiveLayout>
        <div>Page content</div>
      </ResponsiveLayout>
    );

    expect(screen.getByRole('button', { name: 'Integrations' }).getAttribute('aria-expanded')).toBe('true');
    expect(screen.getByRole('button', { name: 'Operations' }).getAttribute('aria-expanded')).toBe('false');
  });

  it('auto-expands the section owning the active route and highlights only the longest matching nav link', () => {
    mockPathname = '/security';
    const { rerender } = render(
      <ResponsiveLayout>
        <div>Security content</div>
      </ResponsiveLayout>
    );

    expect(screen.getByRole('button', { name: 'Security & Compliance' }).getAttribute('aria-expanded')).toBe('true');
    expect(screen.getByRole('link', { name: 'Security Posture' }).getAttribute('aria-current')).toBe('page');

    mockPathname = '/users/registration';
    rerender(
      <ResponsiveLayout>
        <div>Registration content</div>
      </ResponsiveLayout>
    );

    const nav = screen.getByRole('navigation', { name: 'Main navigation' });
    expect(within(nav).getByRole('link', { name: 'Registration Codes' }).getAttribute('aria-current')).toBe('page');
    expect(within(nav).getByRole('link', { name: 'Users' }).getAttribute('aria-current')).toBeNull();
  });

  it('auto-expands collapsed sections that match the sidebar search query', () => {
    render(
      <ResponsiveLayout>
        <div>Page content</div>
      </ResponsiveLayout>
    );

    expect(screen.queryByRole('link', { name: 'Webhooks' })).toBeNull();

    fireEvent.change(screen.getByLabelText('Find navigation page'), {
      target: { value: 'hooks' },
    });

    expect(screen.getByRole('button', { name: 'Integrations' }).getAttribute('aria-expanded')).toBe('true');
    expect(screen.getByRole('link', { name: 'Webhooks' })).toBeInTheDocument();
  });

  it('hydrates SSR markup cleanly without mismatch and then applies persisted collapse state without writing back', () => {
    localStorage.setItem(
      'admin_nav_collapsed_v1',
      JSON.stringify({ Integrations: false, Operations: true })
    );

    const serverHtml = renderToString(
      <ResponsiveLayout>
        <div>Page content</div>
      </ResponsiveLayout>
    );

    const container = document.createElement('div');
    container.innerHTML = serverHtml;
    document.body.appendChild(container);

    const setItemSpy = vi.spyOn(Storage.prototype, 'setItem');
    const errorSpy = vi.spyOn(console, 'error').mockImplementation(() => {});

    let root: ReturnType<typeof hydrateRoot> | null = null;
    try {
      act(() => {
        root = hydrateRoot(
          container,
          <ResponsiveLayout>
            <div>Page content</div>
          </ResponsiveLayout>
        );
      });

      expect(errorSpy).not.toHaveBeenCalled();
      expect(within(container).getByRole('button', { name: 'Integrations' }).getAttribute('aria-expanded')).toBe('true');
      expect(within(container).getByRole('button', { name: 'Operations' }).getAttribute('aria-expanded')).toBe('false');
      expect(setItemSpy).not.toHaveBeenCalled();
    } finally {
      if (root) {
        act(() => {
          root?.unmount();
        });
      }
      setItemSpy.mockRestore();
      errorSpy.mockRestore();
      container.remove();
    }
  });

  it('auto-expands a collapsed section on route navigation and lets users manually toggle the active section visually and in localStorage', () => {
    mockPathname = '/';
    const { rerender } = render(
      <ResponsiveLayout>
        <div>Dashboard content</div>
      </ResponsiveLayout>
    );

    expect(screen.getByRole('button', { name: 'Security & Compliance' }).getAttribute('aria-expanded')).toBe('false');

    // (a) Navigating to a route inside a collapsed section auto-expands it
    mockPathname = '/security';
    rerender(
      <ResponsiveLayout>
        <div>Security content</div>
      </ResponsiveLayout>
    );

    const securityToggle = screen.getByRole('button', { name: 'Security & Compliance' });
    expect(securityToggle.getAttribute('aria-expanded')).toBe('true');
    expect(screen.getByRole('link', { name: 'Security Posture' }).getAttribute('aria-current')).toBe('page');

    // (c) Clicking the active route's section header toggles visually and matches localStorage
    fireEvent.click(securityToggle);
    expect(securityToggle.getAttribute('aria-expanded')).toBe('false');
    expect(screen.queryByRole('link', { name: 'Security Posture' })).toBeNull();
    expect(JSON.parse(localStorage.getItem('admin_nav_collapsed_v1') || '{}')).toMatchObject({
      'Security & Compliance': true,
    });

    fireEvent.click(securityToggle);
    expect(securityToggle.getAttribute('aria-expanded')).toBe('true');
    expect(screen.getByRole('link', { name: 'Security Posture' })).toBeInTheDocument();
    expect(JSON.parse(localStorage.getItem('admin_nav_collapsed_v1') || '{}')).toMatchObject({
      'Security & Compliance': false,
    });
  });

  it('does not mutate localStorage when clicking section headers during active sidebar search', () => {
    render(
      <ResponsiveLayout>
        <div>Page content</div>
      </ResponsiveLayout>
    );

    expect(localStorage.getItem('admin_nav_collapsed_v1')).toBeNull();

    fireEvent.change(screen.getByLabelText('Find navigation page'), {
      target: { value: 'hooks' },
    });

    const integrationsToggle = screen.getByRole('button', { name: 'Integrations' });
    expect(integrationsToggle.getAttribute('aria-expanded')).toBe('true');

    fireEvent.click(integrationsToggle);
    expect(integrationsToggle.getAttribute('aria-expanded')).toBe('true');
    expect(localStorage.getItem('admin_nav_collapsed_v1')).toBeNull();
  });

  it('wires Quick jump Cmd+K trigger on desktop and mobile, KeyboardShortcutsButton, and calm role="note" ? tip banner', () => {
    render(
      <ResponsiveLayout>
        <div>Page content</div>
      </ResponsiveLayout>
    );

    const tipBanner = screen.getByTestId('shortcuts-tip-banner');
    expect(tipBanner.getAttribute('role')).toBe('note');
    expect(tipBanner.textContent).toContain('Press ? for help.');
    expect(tipBanner.textContent).not.toContain('Shift+?');

    expect(screen.getByRole('button', { name: /shortcuts/i })).toBeInTheDocument();

    fireEvent.click(screen.getByRole('button', { name: /quick jump/i }));
    expect(screen.getByRole('combobox', { name: 'Search pages' })).toBeInTheDocument();

    // Close palette, open mobile sidebar, and trigger Quick jump from mobile drawer
    fireEvent.keyDown(document, { key: 'Escape' });
    fireEvent.click(screen.getByRole('button', { name: 'Open navigation menu' }));
    const mobileDialog = screen.getByRole('dialog', { name: 'Main navigation' });
    fireEvent.click(within(mobileDialog).getByRole('button', { name: /quick jump/i }));
    expect(screen.queryByRole('dialog', { name: 'Main navigation' })).toBeNull();
    expect(screen.getByRole('combobox', { name: 'Search pages' })).toBeInTheDocument();
  });

  it('toggles nav sections in memory when localStorage.setItem throws QuotaExceededError while getItem succeeds', () => {
    const setItemSpy = vi.spyOn(Storage.prototype, 'setItem').mockImplementation(() => {
      throw new DOMException('Quota exceeded', 'QuotaExceededError');
    });

    try {
      render(
        <ResponsiveLayout>
          <div>Page content</div>
        </ResponsiveLayout>
      );

      const integrationsToggle = screen.getByRole('button', { name: 'Integrations' });
      expect(integrationsToggle.getAttribute('aria-expanded')).toBe('false');
      expect(screen.queryByRole('link', { name: 'Webhooks' })).toBeNull();

      fireEvent.click(integrationsToggle);
      expect(integrationsToggle.getAttribute('aria-expanded')).toBe('true');
      expect(screen.getByRole('link', { name: 'Webhooks' })).toBeInTheDocument();

      fireEvent.click(integrationsToggle);
      expect(integrationsToggle.getAttribute('aria-expanded')).toBe('false');
      expect(screen.queryByRole('link', { name: 'Webhooks' })).toBeNull();

      // Re-expand in memory, then fire a storage event to resume reading from localStorage
      fireEvent.click(integrationsToggle);
      expect(integrationsToggle.getAttribute('aria-expanded')).toBe('true');

      setItemSpy.mockRestore();
      localStorage.setItem('admin_nav_collapsed_v1', JSON.stringify({ Integrations: true }));
      act(() => {
        window.dispatchEvent(new StorageEvent('storage', { key: 'admin_nav_collapsed_v1' }));
      });
      expect(integrationsToggle.getAttribute('aria-expanded')).toBe('false');
    } finally {
      setItemSpy.mockRestore();
    }
  });
});
