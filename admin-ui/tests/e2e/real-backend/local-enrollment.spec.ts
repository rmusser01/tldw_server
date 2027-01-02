import { execFileSync } from 'node:child_process';
import { getPythonCommand } from './helpers/backend-lifecycle';
import { expect, test } from './helpers/fixtures';
import { getFixturePassword } from './helpers/fixture-secrets';
import { LoginPage } from './helpers/login-page';
import { shouldManageBackend } from './helpers/project-env';

test.use({ trace: 'off', screenshot: 'off', video: 'off' });

test('a fresh browser completes the enrolled admin MFA challenge', async ({
  browser, page, projectEnv, seededSession,
}) => {
  test.skip(projectEnv.authMode !== 'multi_user' || !shouldManageBackend(projectEnv.projectName),
    'Enrollment requires the disposable multi-user backend');
  const seed = await seededSession.as('admin');
  const setup = await page.request.post('/api/proxy/auth/mfa/setup');
  expect(setup.status()).toBe(200);
  const { secret } = await setup.json();
  // Use the backend test dependency and keep fixture data out of command arguments.
  const otp = () => execFileSync(getPythonCommand(), [
    '-c', 'import sys, pyotp; print(pyotp.TOTP(sys.stdin.read()).now())',
  ], { input: secret, encoding: 'utf8' }).trim();
  // Each code signs in once, and the turn-on code counts: the sign-in uses the next time step's code.
  const nextOtp = () => execFileSync(getPythonCommand(), [
    '-c', 'import sys, time, pyotp; print(pyotp.TOTP(sys.stdin.read()).at(int(time.time()) + 30))',
  ], { input: secret, encoding: 'utf8' }).trim();
  const password = getFixturePassword('admin');
  const second = await browser.newPage({ baseURL: projectEnv.uiBaseUrl });
  const verified = await page.request.post('/api/proxy/auth/mfa/verify', {
    data: { current_password: password, token: otp() },
  });
  expect(verified.status()).toBe(200);
  try {
    await new LoginPage(second).gotoJwtLogin('/users');
    await second.getByLabel(/username or email/i).fill(seed.users.admin.username);
    await second.getByLabel(/^password$/i).fill(password);
    await second.getByRole('button', { name: /sign in/i }).click();
    await second.getByLabel(/verification code/i).fill(nextOtp());
    await second.getByRole('button', { name: /verify mfa/i }).click();
    await expect(second).toHaveURL(/\/users$/);
    const me = await second.request.get('/api/proxy/users/me');
    expect((await me.json()).id).toBe(seed.users.admin.id);
  } finally {
    const cleanup = await page.request.post('/api/proxy/auth/mfa/disable', { form: { password } });
    await second.close();
    expect(cleanup.status()).toBe(200);
  }
});
