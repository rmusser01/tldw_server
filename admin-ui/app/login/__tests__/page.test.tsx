/* @vitest-environment jsdom */
import { renderToString } from 'react-dom/server';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { cleanup, render, screen } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import LoginPage from '../page';

const routerPushMock = vi.hoisted(() => vi.fn());
const loginWithPasswordMock = vi.hoisted(() => vi.fn());
const loginWithApiKeyMock = vi.hoisted(() => vi.fn());
const completeMfaLoginMock = vi.hoisted(() => vi.fn());

vi.mock('next/navigation', () => ({
  useRouter: () => ({
    push: routerPushMock,
    replace: vi.fn(),
    prefetch: vi.fn(),
  }),
}));

vi.mock('@/lib/auth', () => ({
  loginWithPassword: loginWithPasswordMock,
  loginWithApiKey: loginWithApiKeyMock,
  completeMfaLogin: completeMfaLoginMock,
}));

vi.mock('@/components/ui/button', () => ({
  Button: ({
    children,
    loading,
    loadingText,
    ...props
  }: JSX.IntrinsicElements['button'] & { loading?: boolean; loadingText?: string }) => (
    <button type="button" {...props}>
      {loading ? loadingText || children : children}
    </button>
  ),
}));

describe('LoginPage', () => {
  afterEach(() => {
    cleanup();
    vi.unstubAllEnvs();
  });

  beforeEach(() => {
    routerPushMock.mockReset();
    loginWithPasswordMock.mockReset();
    loginWithApiKeyMock.mockReset();
    completeMfaLoginMock.mockReset();
    window.history.replaceState({}, '', '/login');
  });

  it('hides API key login by default for enterprise admin deployments', () => {
    render(<LoginPage />);

    expect(screen.queryByRole('tab', { name: /api key/i })).not.toBeInTheDocument();
    expect(screen.getByRole('tab', { name: /username & password/i })).toBeInTheDocument();
  });

  it('shows MFA challenge form instead of redirecting when password login requires MFA', async () => {
    loginWithPasswordMock.mockResolvedValue({
      status: 'mfa_required',
      sessionToken: 'mfa-session-token',
      expiresIn: 300,
      message: 'MFA required. Submit your TOTP or backup code.',
    });

    render(<LoginPage />);
    const user = userEvent.setup();

    await user.type(screen.getByLabelText(/username or email/i), 'admin');
    await user.type(screen.getByLabelText(/^password$/i), 'password123');
    await user.click(screen.getByRole('button', { name: /sign in/i }));

    expect(await screen.findByText(/submit your totp or backup code/i)).toBeInTheDocument();
    expect(screen.getByLabelText(/verification code/i)).toBeInTheDocument();
    expect(screen.getByLabelText(/verification code/i).closest('form')?.getAttribute('method')).toBe('post');
    expect(routerPushMock).not.toHaveBeenCalled();
  });

  const formOf = (html: string, selector: string) => {
    const template = document.createElement('template');
    template.innerHTML = html;
    return template.content.querySelector(selector)?.closest('form');
  };

  it('server-renders the sign-in form as a POST so an early click keeps the password out of the URL', () => {
    const html = renderToString(<LoginPage />);
    expect(formOf(html, 'input[name="password"]')?.getAttribute('method')).toBe('post');
  });

  it('server-renders the API key form as a POST', async () => {
    vi.stubEnv('NEXT_PUBLIC_ALLOW_ADMIN_API_KEY_LOGIN', 'true');
    vi.stubEnv('NEXT_PUBLIC_DEFAULT_AUTH_MODE', 'apikey');
    vi.resetModules();
    const { createElement: create } = await import('react');
    const { renderToString: render } = await import('react-dom/server');
    const { default: Page } = await import('../page');
    const html = render(create(Page));
    expect(formOf(html, 'input[name="apiKey"]')?.getAttribute('method')).toBe('post');
  });
});
