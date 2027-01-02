// @vitest-environment node
import path from 'node:path';
import { pathToFileURL } from 'node:url';
import { afterEach, describe, expect, it, vi } from 'vitest';

let loadId = 0;
const loadConfig = async (mode: string, internalOrigin: string) => {
  vi.stubEnv('NEXT_PUBLIC_TLDW_DEPLOYMENT_MODE', mode);
  vi.stubEnv('TLDW_INTERNAL_API_ORIGIN', internalOrigin);
  vi.stubEnv('NEXT_PUBLIC_API_URL', mode === 'quickstart' ? '' : 'https://public.example.test');
  const url = pathToFileURL(path.resolve(__dirname, '../next.config.mjs'));
  url.searchParams.set('auth-referrer-test', String(++loadId));
  return (await import(/* @vite-ignore */ url.href)).default;
};

afterEach(() => vi.unstubAllEnvs());

describe('static WebUI bootstrap', () => {
  it('keeps the per-page runtime external under the hash-only inline script policy', async () => {
    const config = await loadConfig('self_host', '');
    const [global] = await config.headers();
    const csp = global.headers.find(({ key }: { key: string }) => key === 'Content-Security-Policy');
    const scripts = csp.value.split(';').find((rule: string) => rule.trim().startsWith('script-src '));
    expect(scripts).toContain("'sha256-");
    expect(scripts).not.toContain("'unsafe-inline'");
    expect(config.experimental.turbopackSharedRuntime).toBe(false);
  });
});

describe('auth pages referrer policy', () => {
  it.each([['self_host', ''], ['quickstart', 'http://app:8000']])(
    'serves /auth pages with Referrer-Policy no-referrer after the global rule (%s)',
    async (mode, origin) => {
      const headers = await (await loadConfig(mode, origin)).headers();
      expect(headers[0].source).toBe('/:path*');
      expect(headers.at(-1)).toEqual({
        source: '/auth/:path*',
        headers: [{ key: 'Referrer-Policy', value: 'no-referrer' }],
      });
    }
  );
});
