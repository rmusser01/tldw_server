// @vitest-environment node
// Load the runner once before measuring the individual configuration cases.
import '@playwright/test';
import { afterEach, expect, it, vi } from 'vitest';

afterEach(() => {
  vi.unstubAllEnvs();
  vi.resetModules();
});

it.each([
  ['default', 'http://localhost:18139', 120_000],
  ['research-workspace', 'http://localhost:18139/research-workspace', 360_000],
] as const)('keeps page navigation separate from the %s readiness check', async (check, url, timeout) => {
  vi.stubEnv('TLDW_WEB_URL', 'http://127.0.0.1:18139');
  vi.stubEnv('TLDW_WEB_AUTOSTART', 'true');
  vi.stubEnv('TLDW_WEB_READY_CHECK', check === 'default' ? undefined : check);
  const config = (await import('../../playwright.config')).default;
  expect(config.use?.baseURL).toBe('http://localhost:18139');
  expect(config.webServer).toMatchObject({ url, timeout });
});

it('respects manually managed servers even with a readiness check selected', async () => {
  vi.stubEnv('TLDW_WEB_AUTOSTART', 'false');
  vi.stubEnv('TLDW_WEB_READY_CHECK', 'research-workspace');
  const config = (await import('../../playwright.config')).default;
  expect(config.webServer).toBeUndefined();
});
