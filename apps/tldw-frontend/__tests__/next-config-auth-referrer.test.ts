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
